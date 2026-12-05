"""Gets the file to align to from guitar-tab-sync-service (`--align-to-gtss`), which makes it as a job.

A GET of `/api/get` starts the job, or finds the one already made for the song. The job's `status_url` is polled until
its `status` is `done` or `failed`; a done job names its file in `file` and `file_url`.
"""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

# the full band pack: the score with the full mix, and no stems of its own
_GET = "/api/get?q={}&first=1&output=band"
POLL_SECONDS = 3.0
TIMEOUT_SECONDS = 60  # of one request, not of the job
MAX_POLL_FAILURES = 10  # in a row
_SECRETS = ("token", "sig")  # query parameters that say who may ask
_SUFFIXES = (".mpak", ".gp")


class FetchError(Exception):
    pass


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
        raise kind(f"{_shown(url)}: HTTP {e.code}: {message or e.reason}") from e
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


def fetch(address: str, token: str | None, search: str, folder: Path, say=print) -> Path:
    """Asks the service at `address` for `search`, waits for the job, and saves its file in `folder`."""
    url = server_url(address) + _GET.format(quote(search, safe=""))
    if token:
        url += "&" + urlencode({"token": token})
    say(f"asking {_shown(url)}")
    job = _get_job(url)
    if job.get("purged"):  # done once, but the service has deleted the files since
        say("the files of this song's job were deleted; running it again")
        job = _get_job(url + "&force=1")
    matched = job.get("matched") or {}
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
