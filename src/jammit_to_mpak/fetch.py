"""Gets the file to align to from guitar-tab-sync-service (`--align-to-gtss`), which makes it as a job.

A GET of `/api/get` starts the job, or finds the one already made for the song. It is first asked to take the first
search result. When that is not a song of the wanted title, or its title adds a note in brackets, it is asked again
without that, which lists its matches, and the closest one of the wanted title is asked for by its ID. A title numbered within a longer work, such as
"A Mind Beside Itself II. Voices", that is not found whole is searched for again as what follows the number. When the
audio of a song does not match, the caller can ask for the artist's other versions of it (`other_versions`). The job's `status_url` is polled until
its `status` is `done` or `failed`; a done job names its file in `file` and `file_url`.
"""
from __future__ import annotations

import http.client
import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

# the full band pack: the score with the full mix, and no stems of its own
_SEARCH = "/api/get?q={}&output=band"
_SONG = "/api/get?song={}&output=band"
POLL_SECONDS = 3.0
TIMEOUT_SECONDS = 60  # of one request, not of the job
MAX_POLL_FAILURES = 10  # in a row
_SECRETS = ("token", "sig")  # query parameters that say who may ask
_SUFFIXES = (".mpak", ".gp")
_NOTES = r"(\s*(\([^()]*\)|\[[^\[\]]*\]))+\s*$"  # notes in brackets after a title


class FetchError(Exception):
    body = None  # the service's JSON answer, when it refused with one
    code = None  # and its HTTP status


class _NoMatch(FetchError):
    """The search worked but found no song of the wanted title."""


class _Unreachable(FetchError):
    """No answer, or a server error: asking again may work."""


def server_url(address: str) -> str:
    """The service's address as a URL; `host:port` means http. A path prefix (behind a proxy) is kept."""
    url = address if "://" in address else f"http://{address}"
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment:
        raise FetchError(f"not a service address: '{address}' (give host:port, such as 127.0.0.1:47810)")
    return url.rstrip("/")


def _on_server(url: str, base: str) -> str:
    """The path and query of `url` on the server of `base`. A service names itself by its public address, which need not
    be the one it was reached at, and the token must not go anywhere else."""
    parts, home = urlsplit(urljoin(base, url)), urlsplit(base)
    return urlunsplit((home.scheme, home.netloc, parts.path, parts.query, ""))


def _with_token(url: str, base: str) -> str:
    """`url` with the token of `base`, which a job's `status_url` does not carry."""
    have = {name for name, _ in parse_qsl(urlsplit(url).query)}
    add = [(n, v) for n, v in parse_qsl(urlsplit(base).query) if n == "token" and n not in have]
    if not add:
        return url
    return url + ("&" if urlsplit(url).query else "?") + urlencode(add)


def _shown(url: str) -> str:
    """An address as it may be printed."""
    p = urlsplit(url)
    query = "&".join(f"{n}=..." if n in _SECRETS else f"{n}={quote(v)}" for n, v in parse_qsl(p.query))
    return urlunsplit((p.scheme, p.netloc.rpartition("@")[2], p.path, query, ""))


def _open(url: str):
    try:
        return urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS)
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except (ValueError, OSError, http.client.HTTPException):
            body = None
        message = body.get("error") if isinstance(body, dict) else None
        kind = _Unreachable if e.code >= 500 else FetchError
        error = kind(f"{_shown(url)}: HTTP {e.code}: {message or e.reason}")
        error.code, error.body = e.code, body
        raise error from e
    except (OSError, http.client.HTTPException) as e:
        raise _Unreachable(f"{_shown(url)}: {getattr(e, 'reason', e)}") from e


def _get_job(url: str) -> dict:
    try:
        with _open(url) as response:
            job = json.loads(response.read())
    except ValueError as e:
        raise FetchError(f"{_shown(url)}: the answer is not JSON") from e
    except (OSError, http.client.HTTPException) as e:
        raise _Unreachable(f"{_shown(url)}: {e}") from e
    if not isinstance(job, dict) or not job.get("status"):
        raise FetchError(f"{_shown(url)}: the answer is not a job (it has no status)")
    return job


def name_key(text: str) -> str:
    """A name as it is compared: without case, accents, spaces or punctuation, and with "&" read as "and"."""
    plain = unicodedata.normalize("NFKD", text.casefold().replace("&", " and "))
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", plain) or "".join(text.split())


def _without_scene(title: str) -> str:
    """A title without the scene it is numbered as on a concept album, such as "Scene Two: II. " or "Scene Three - "."""
    return re.sub(r"^\s*scene\s+\w+\s*[:\-–—]\s*([ivx]+\.\s+)?(?=\S)", "", title, flags=re.I)


def _title_rank(wanted: str, found: str) -> int:
    """3 for the same title, 2 when they differ only by a scene number before it, 1 when only one of them adds notes in
    brackets after it, such as "(Remastered)", else 0."""
    if name_key(wanted) == name_key(found):
        return 3
    wanted, found = _without_scene(wanted), _without_scene(found)
    if name_key(wanted) == name_key(found):
        return 2
    bare_wanted, bare_found = re.sub(_NOTES, "", wanted), re.sub(_NOTES, "", found)
    if (bare_wanted == wanted) == (bare_found == found):  # neither has a note, or both have one and they differ
        return 0
    return 1 if name_key(bare_wanted) == name_key(bare_found) else 0


def _after_numeral(title: str) -> str | None:
    """What follows the Roman numeral in a title numbered within a longer work: "Voices" for
    "A Mind Beside Itself II. Voices". None for a title without one."""
    found = re.search(r"(?:^|\s)[IVX]+\.\s+(\S.*)$", title.strip())  # capitals only: "vi." can end a word's sentence
    return found.group(1) if found else None


def _artist_key(artist: str) -> str:
    return name_key(re.sub(r"^the\s+", "", artist.strip(), flags=re.I))


def _without_version(title: str) -> str:
    """A title without the version number after it that sets apart another tab of a song, such as " V2" or " (ver. 3)"."""
    return re.sub(r"[\s\-–—:,]*[(\[]?\b(v|ver|version)\b\.?\s*\d+\s*[)\]]?\s*$|[\s\-–—:,]+[(\[]?v\d+[)\]]?\s*$", "",
                  title, flags=re.I)


def _is_by(artist: str, match: dict) -> bool:
    return _artist_key(str(match.get("artist") or "")) == _artist_key(artist)


def _matched(job: dict) -> tuple[str, str]:
    """The artist and title of a job's song, each "" when the answer does not say."""
    matched = job.get("matched") or {}
    if matched.get("title"):
        return str(matched.get("artist") or ""), str(matched["title"])
    artist, dash, title = str(job.get("name") or "").partition(" - ")  # a job that was not started by a search
    return (artist, title) if dash else ("", "")


def _listed(url: str) -> list[dict]:
    """The service's matches for the search at `url`, which starts nothing."""
    try:
        _get_job(url)
    except FetchError as e:
        if e.code != 409 or not isinstance(e.body, dict):
            raise
        return [m for m in e.body.get("matches") or [] if isinstance(m, dict) and m.get("song")]
    raise FetchError(f"{_shown(url)}: the service did not list its matches")


def _closest(url: str, artist: str, title: str, same_artist: bool, say) -> dict:
    """The service's match for the search at `url` that has the wanted title, preferring the same artist, or with
    `same_artist` accepting no other."""
    matches = _listed(url)
    for m in matches:
        say(f"  option: {m.get('artist')} - {m.get('title')}")
    fits = [m for m in matches if _title_rank(title, str(m.get("title") or ""))
            and (not same_artist or _is_by(artist, m))]
    if not fits:
        listed = "; ".join(f"{m.get('artist')} - {m.get('title')}" for m in matches) or "none"
        by = f" by {artist}" if same_artist else ""
        raise _NoMatch(f"no match is titled '{title}'{by} (the service offered: {listed})")
    # max keeps the service's order between equals
    return max(fits, key=lambda m: (_is_by(artist, m), _title_rank(title, str(m.get("title") or ""))))


def _search(base: str, auth: str, artist: str, title: str, same_artist: bool, say) -> tuple[str, dict, dict | None]:
    """Searches for the song -> the address that asks for it, the job there, and the match that was picked from the list
    (None when it is the first result). With `same_artist`, a song by another artist is not accepted."""
    search = base + _SEARCH.format(quote(" ".join(f"{artist} {title}".split()), safe=""))
    url = search + "&first=1" + auth
    say(f"asking {_shown(url)}")
    try:
        job = _get_job(url)
    except FetchError as e:
        if str((e.body or {}).get("error") if isinstance(e.body, dict) else "").startswith("No song matches"):
            raise _NoMatch(str(e)) from e
        raise
    if not title.strip():
        return url, job, None

    def closeness(match: dict) -> tuple[bool, int]:
        return _is_by(artist, match), _title_rank(title, str(match.get("title") or ""))

    first = dict(zip(("artist", "title"), _matched(job)))
    by_artist, rank = closeness(first) if first else (False, 0)
    usable = rank > 0 and (by_artist or not same_artist)
    if usable and rank > 1:
        return url, job, None
    found = " - ".join(filter(None, _matched(job))) or "a song it does not name"
    wanted = f"{artist} - {title}" if same_artist else title
    # a note can name another performance, such as "(Live)", so a title without one is looked for
    say(f"the first result is {found}, not {'just ' if usable else ''}'{wanted}'; looking at the other matches")
    try:
        chosen = _closest(search + auth, artist, title, same_artist, say)
    except _NoMatch:
        if not usable:
            raise
        chosen = None
    if usable and (chosen is None or closeness(chosen) <= (by_artist, rank)):
        say("no closer match; taking the first result")
        return url, job, None
    url = base + _SONG.format(quote(str(chosen["song"]), safe="")) + auth
    say(f"asking {_shown(url)}")
    return url, _get_job(url), chosen


def _describe(job: dict) -> str:
    progress = job.get("progress") or {}
    if job["status"] != "running" or not progress:
        return str(job["status"])
    percent = progress.get("percent")
    # a step can have several stages, each with its own percentage: a percentage is shown with the stage it counts
    label = (progress.get("stage") if percent is not None else None) or progress.get("name") or progress.get("stage")
    text = f"step {progress.get('step')}/{progress.get('steps')}: {label or ''}"
    if percent is not None:
        text += f" ({progress['percent'] // 10 * 10:.0f}%)"  # in tens, so that a line is not printed at every poll
    return text


def _wait(job: dict, url: str, say) -> dict:
    """Polls until the job is done. There is no limit on how long a job may take."""
    last, failures = "", 0
    status_url = None
    while True:
        text = _describe(job)
        if text != last:
            say(f"  {text}")
            last = text
        if job["status"] == "done":
            return job
        if job["status"] == "failed":
            raise FetchError(f"the job failed: {job.get('error') or 'no reason given'}")
        if job["status"] not in ("queued", "running"):
            raise FetchError(f"the job has an unknown status '{job['status']}'")
        if job.get("status_url"):
            status_url = _with_token(_on_server(job["status_url"], url), url)
        if not status_url:
            raise FetchError("the job has no status_url to poll")
        time.sleep(POLL_SECONDS)
        try:
            job, failures = _get_job(status_url), 0
        except _Unreachable as e:
            failures += 1
            if failures >= MAX_POLL_FAILURES:
                raise
            say(f"  no status ({e}); asking again")
            last = ""


def _file_name(job: dict) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", str(job.get("file") or "")).lstrip(".")
    if Path(name).suffix.lower() not in _SUFFIXES:
        raise FetchError(f"the job's file is '{job.get('file')}', not an .mpak or .gp file")
    return name


def _auth(token: str | None) -> str:
    return "&" + urlencode({"token": token}) if token else ""


def other_versions(address: str, token: str | None, artist: str, title: str, used: set[str]) -> list[dict]:
    """The service's other songs by the artist under this title, with or without a version number or a note in brackets,
    the closest title first. `used` holds the IDs of the songs that have been tried, which are left out."""
    search = server_url(address) + _SEARCH.format(quote(" ".join(f"{artist} {title}".split()), safe=""))
    wanted = [t for t in (title, _after_numeral(title)) if t]

    def rank(match: dict) -> tuple[int, int]:
        """How close the title is as it stands, and without its version number and notes."""
        found = str(match.get("title") or "")
        bare = _without_version(re.sub(_NOTES, "", found))
        return tuple(max(_title_rank(t, name) for t in wanted) for name in (found, bare))

    matches = [m for m in _listed(search + _auth(token))
               if str(m["song"]) not in used and _is_by(artist, m) and any(rank(m))]
    return sorted(matches, key=rank, reverse=True)  # equals stay in the service's order


def fetch(address: str, token: str | None, artist: str, title: str, folder: Path, say=print,
          match: dict | None = None, used: set[str] | None = None) -> Path:
    """Asks the service at `address` for the song, waits for the job, and saves its file in `folder`. A song of another
    title is not accepted; without a `title` to check, the first search result is. With `match`, one of `other_versions`,
    that song is asked for instead of searching. The ID of the song asked for is added to `used`."""
    base = server_url(address)
    auth = _auth(token)
    try:
        if match:
            url, chosen = base + _SONG.format(quote(str(match["song"]), safe="")) + auth, match
            say(f"asking {_shown(url)}")
            job = _get_job(url)
        else:
            url, job, chosen = _search(base, auth, artist, title, False, say)
    except _NoMatch as e:
        part = _after_numeral(title)
        if not part:
            raise
        say(f"{e}; searching for '{part}'")
        # the part alone can be a common title, so only the same artist's song is accepted
        url, job, chosen = _search(base, auth, artist, part, bool(artist.strip()), say)
    if used is not None:
        used.update(str(song) for song in (job.get("song"), (chosen or {}).get("song")) if song)
    if job.get("purged"):  # done once, but the service has deleted the files since
        say("the files of this song's job were deleted; running it again")
        job = _get_job(url + "&force=1")
    matched = chosen or job.get("matched") or {}  # a song asked for by its ID comes back without `matched`
    name = f"{matched.get('artist')} - {matched.get('title')}" if matched else job.get("name") or "(no name given)"
    say(f"gtss matched: {name}")
    say(f"  song page: {job.get('source_url') or '(not given)'}")
    job = _wait(job, url, say)
    if not job.get("file_url"):
        raise FetchError("the job is done but it names no file")
    path = folder / _file_name(job)
    file_url = _on_server(job["file_url"], url)
    if "sig" not in dict(parse_qsl(urlsplit(file_url).query)):
        file_url = _with_token(file_url, url)
    say(f"downloading {path.name}")
    try:
        with _open(file_url) as response, open(path, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
            if response.length:  # the connection closed before the whole file came
                raise FetchError(f"the download of {path.name} was cut short")
    except (OSError, http.client.HTTPException) as e:
        raise FetchError(f"the download of {path.name} failed: {e}") from e
    return path
