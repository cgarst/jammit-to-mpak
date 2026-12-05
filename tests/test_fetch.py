"""--align-to-gtss: the file to align to is made by a job on guitar-tab-sync-service, which is waited for."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from jammit_to_mpak import fetch as module
from jammit_to_mpak.cli import main
from jammit_to_mpak.fetch import FetchError, fetch


@pytest.fixture
def api(monkeypatch):
    """A server that answers from `answers[path]`: a list of (code, body), the last of which repeats."""
    monkeypatch.setattr(module, "POLL_SECONDS", 0)
    answers, asked = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            queue = answers[urlsplit(self.path).path]
            code, body = queue.pop(0) if len(queue) > 1 else queue[0]
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.address = f"127.0.0.1:{server.server_port}"
    server.answers, server.asked = answers, asked
    yield server
    server.shutdown()
    server.server_close()


def job(status, **more):
    # the service names itself by its public address, which is not the one used here
    matched = {"query": "q", "artist": "A", "title": "x"}
    return {"status": status, "status_url": "http://public.invalid/api/job?id=1", "matched": matched, **more}


def test_waits_for_the_job_and_downloads_its_file(api, tmp_path):
    matched = {"query": "q", "artist": "AC/DC", "title": "T.N.T."}
    api.answers["/api/get"] = [(202, job("queued", matched=matched, source_url="https://tabs.invalid/s1"))]
    done = job("done", file="A/B - C.mpak", file_url="http://public.invalid/api/job/file?id=1&sig=x")
    api.answers["/api/job"] = [(200, job("running", progress={"step": 1, "steps": 4, "name": "Tab", "stage": "Fetching", "percent": 55})),
                               (503, {"error": "busy"}), (200, done)]
    api.answers["/api/job/file"] = [(200, b"data")]
    lines = []
    path = fetch(api.address, "SECRET", "AC/DC", "T.N.T.", tmp_path, lines.append)
    assert path == tmp_path / "A_B - C.mpak" and path.read_bytes() == b"data"
    assert urlsplit(api.asked[0]).path == "/api/get"
    assert parse_qs(urlsplit(api.asked[0]).query) == {"q": ["AC/DC T.N.T."], "first": ["1"], "output": ["band"],
                                                      "token": ["SECRET"]}
    assert api.asked[1] == "/api/job?id=1&token=SECRET"
    assert api.asked[-1] == "/api/job/file?id=1&sig=x"
    assert lines[1:3] == ["gtss matched: AC/DC - T.N.T.", "  song page: https://tabs.invalid/s1"]
    assert "  step 1/4: Fetching (50%)" in lines and not any("SECRET" in line for line in lines)


@pytest.mark.parametrize("answer, message", [
    ((200, job("failed", error="No full band: no video")), "No full band: no video"),
    ((409, {"error": "Search text matched these songs"}), "HTTP 409: Search text matched"),
    ((200, b"<html>"), "not JSON"),
    ((200, job("done")), "names no file"),
    ((200, job("done", file="x.zip", file_url="/f")), "not an .mpak or .gp"),
])
def test_errors(api, tmp_path, answer, message):
    api.answers["/api/get"] = [answer]
    with pytest.raises(FetchError, match=message) as e:
        fetch(api.address, "SECRET", "A", "x", tmp_path, lambda line: None)
    assert "SECRET" not in str(e.value)


def test_gives_up_when_the_status_cannot_be_had(api, tmp_path):
    api.answers["/api/get"] = [(202, job("queued"))]
    api.answers["/api/job"] = [(500, {"error": "broken"})]
    with pytest.raises(FetchError, match="broken"):
        fetch(api.address, None, "A", "x", tmp_path, lambda line: None)
    assert len(api.asked) == 1 + module.MAX_POLL_FAILURES


def test_a_purged_job_is_run_again(api, tmp_path):
    api.answers["/api/get"] = [(200, job("done", purged="2026-01-01T00:00:00Z")),
                               (202, job("done", file="a.mpak", file_url="/api/job/file?id=2"))]
    api.answers["/api/job/file"] = [(200, b"data")]
    assert fetch(api.address, None, "A", "x", tmp_path, lambda line: None).read_bytes() == b"data"
    assert api.asked[1].endswith("&force=1") and "token" not in api.asked[-1]


def option(song, artist, title):
    return {"song": song, "artist": artist, "title": title}


def test_another_title_is_replaced_by_the_closest_match(api, tmp_path):
    wrong = job("queued", matched={"query": "q", "artist": "Steve Lukather", "title": "It Looks Like Rain"})
    options = [option("1", "Steve Lukather", "It Looks Like Rain"), option("2", "Someone", "Can't Look Back"),
               option("3", "Steve Lukather", "Cant Look Back")]
    done = job("done", file="a.mpak", file_url="/api/job/file?id=3")
    del done["matched"]
    api.answers["/api/get"] = [(202, wrong), (409, {"error": "pick one", "matches": options}), (200, done)]
    api.answers["/api/job/file"] = [(200, b"data")]
    lines = []
    fetch(api.address, "SECRET", "Steve Lukather", "Can't Look Back", tmp_path, lines.append)
    asked = [parse_qs(urlsplit(path).query) for path in api.asked[:3]]
    assert asked[0]["first"] == ["1"] and "first" not in asked[1]
    assert asked[2] == {"song": ["3"], "output": ["band"], "token": ["SECRET"]}
    assert "gtss matched: Steve Lukather - Cant Look Back" in lines and not any("SECRET" in line for line in lines)


def test_no_match_of_the_title_is_an_error(api, tmp_path):
    api.answers["/api/get"] = [(202, job("queued")),
                               (409, {"error": "pick one", "matches": [option("1", "A", "Song (Part 2)")]})]
    with pytest.raises(FetchError, match=r"no match is titled 'Song \(Part 1\)'.*A - Song \(Part 2\)"):
        fetch(api.address, None, "A", "Song (Part 1)", tmp_path, lambda line: None)
    assert len(api.asked) == 2


@pytest.mark.parametrize("first_answer", [
    (202, job("queued", matched={"query": "q", "artist": "Dream Theater", "title": "A Mind Beside Itself"})),
    (400, {"error": 'No song matches "q".'}),
])
def test_a_numbered_title_is_searched_for_by_the_part_after_the_number(api, tmp_path, first_answer):
    other = job("queued", matched={"query": "q", "artist": "Someone", "title": "Voices"})
    options = [option("1", "Someone", "Voices"), option("2", "Dream Theater", "Voices")]
    done = job("done", file="a.mpak", file_url="/api/job/file?id=2")
    del done["matched"]
    full = [first_answer] if first_answer[0] == 400 else [first_answer, (409, {"matches": []})]
    api.answers["/api/get"] = [*full, (202, other), (409, {"matches": options}), (200, done)]
    api.answers["/api/job/file"] = [(200, b"data")]
    lines = []
    fetch(api.address, None, "Dream Theater", "A Mind Beside Itself II. Voices", tmp_path, lines.append)
    asked = [parse_qs(urlsplit(path).query) for path in api.asked]
    assert asked[len(full)]["q"] == ["Dream Theater Voices"]
    assert asked[len(full) + 2]["song"] == ["2"]
    assert "gtss matched: Dream Theater - Voices" in lines


def test_a_refused_search_is_not_tried_again(api, tmp_path):
    api.answers["/api/get"] = [(400, {"error": "Search failed: Forbidden"})]
    with pytest.raises(FetchError, match="Forbidden"):
        fetch(api.address, None, "A", "Work II. Part", tmp_path, lambda line: None)
    assert len(api.asked) == 1


@pytest.mark.parametrize("title, part", [
    ("A Mind Beside Itself II. Voices", "Voices"),
    ("A Mind Beside Itself III. The Silent Man", "The Silent Man"),
    ("II. Voices", "Voices"),
    ("Voices", None),
    ("Henry VIII", None),
    ("T.N.T.", None),
    ("Part II.", None),
])
def test_after_numeral(title, part):
    assert module._after_numeral(title) == part


@pytest.mark.parametrize("others, taken", [
    ([option("2", "A", "Song (verse)"), option("3", "Someone", "Song"), option("4", "A", "Song")], "4"),
    ([option("2", "A", "Song (verse)"), option("3", "Someone", "Song")], None),
    ([], None),
])
def test_a_title_with_a_note_gives_way_to_a_closer_one(api, tmp_path, others, taken):
    noted = job("done", matched={"query": "q", "artist": "A", "title": "Song (Live, Budokan)"},
                file="a.mpak", file_url="/api/job/file?id=1")
    options = [option("1", "A", "Song (Live, Budokan)"), *others] if others else []
    answers = [(200, noted), (409, {"matches": options})]
    api.answers["/api/get"] = answers + ([(200, noted)] if taken else [])
    api.answers["/api/job/file"] = [(200, b"data")]
    fetch(api.address, None, "A", "Song", tmp_path, lambda line: None)
    by_id = [parse_qs(urlsplit(path).query).get("song") for path in api.asked]
    assert [song for song in by_id if song] == ([[taken]] if taken else [])


def test_other_versions_of_a_song(api):
    options = [option("1", "A", "Song?"), option("2", "A", "Song? V2"), option("3", "A", "Song v3 (Live)"),
               option("4", "Someone", "Song"), option("5", "A", "Another Song"), option("6", "A", "Song (ver. 2)"),
               option("7", "A", "Song")]
    api.answers["/api/get"] = [(409, {"matches": options})]
    found = module.other_versions(api.address, None, "A", "Song?", {"1"})
    assert [m["song"] for m in found] == ["7", "6", "2", "3"]
    assert "first" not in api.asked[0]


@pytest.mark.parametrize("title, bare", [
    ("Anybody Listening? V2", "Anybody Listening?"),
    ("Anybody Listening v2", "Anybody Listening"),
    ("Song (ver. 3)", "Song"),
    ("Song - Version 2", "Song"),
    ("Rev 22", "Rev 22"),
    ("V2", "V2"),
])
def test_without_version(title, bare):
    assert module._without_version(title) == bare


def test_a_version_is_asked_for_by_its_id(api, tmp_path):
    done = job("done", song="9", file="a.mpak", file_url="/api/job/file?id=9")
    del done["matched"]
    api.answers["/api/get"] = [(200, done)]
    api.answers["/api/job/file"] = [(200, b"data")]
    used, lines = set(), []
    fetch(api.address, None, "A", "Song", tmp_path, lines.append, match=option("9", "A", "Song V2"), used=used)
    assert parse_qs(urlsplit(api.asked[0]).query)["song"] == ["9"] and used == {"9"}
    assert "gtss matched: A - Song V2" in lines


@pytest.mark.parametrize("wanted, found, rank", [
    ("Can't Look Back", "Can\u2019t Look Back", 3),
    ("T.N.T.", "TNT", 3),
    ("Rock & Roll", "Rock and Roll", 3),
    ("Song", "Song (Remastered)", 1),
    ("Hollow Years", "Hollow Years (Live at Budokan 2004) (4-string bass)", 1),
    ("Strange Déjà Vu", "Scene Two: II. Strange Déjà Vu", 2),
    ("The Spirit Carries On", "Scene Eight: The Spirit Carries On", 2),
    ("Through My Words_Fatal Tragedy", "Scene Three - Through My Words/Fatal Tragedy", 2),
    ("Fatal Tragedy", "Scene Three: II. Fatal Tragedy (4-string bass)", 1),
    ("Through My Words_Fatal Tragedy", "Scene Three: II. Fatal Tragedy", 0),
    ("The Spirit Carries On", "The Holiday Spirit Carries On", 0),
    ("Seen", "Scene Seen", 0),
    ("Song (Part 1)", "Song (Part 2)", 0),
    ("Can't Look Back", "It Looks Like Rain", 0),
    ("Song", "", 0),
])
def test_titles(wanted, found, rank):
    assert module._title_rank(wanted, found) == rank


def test_a_bad_address_is_refused(tmp_path, capsys):
    assert main([str(tmp_path), "--align-to-gtss", "ftp://x"]) == 1
    assert "not a service address" in capsys.readouterr().err
