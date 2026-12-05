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
    return {"status": status, "status_url": "http://public.invalid/api/job?id=1", **more}


def test_waits_for_the_job_and_downloads_its_file(api, tmp_path):
    matched = {"query": "q", "artist": "AC/DC", "title": "T.N.T."}
    api.answers["/api/get"] = [(202, job("queued", matched=matched, source_url="https://tabs.invalid/s1"))]
    done = job("done", file="A/B - C.mpak", file_url="http://public.invalid/api/job/file?id=1&sig=x")
    api.answers["/api/job"] = [(200, job("running", progress={"step": 1, "steps": 4, "name": "Tab", "stage": "Fetching", "percent": 55})),
                               (503, {"error": "busy"}), (200, done)]
    api.answers["/api/job/file"] = [(200, b"data")]
    lines = []
    path = fetch(api.address, "SECRET", "AC/DC T.N.T. & more", tmp_path, lines.append)
    assert path == tmp_path / "A_B - C.mpak" and path.read_bytes() == b"data"
    assert urlsplit(api.asked[0]).path == "/api/get"
    assert parse_qs(urlsplit(api.asked[0]).query) == {"q": ["AC/DC T.N.T. & more"], "first": ["1"], "output": ["band"],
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
        fetch(api.address, "SECRET", "x", tmp_path, lambda line: None)
    assert "SECRET" not in str(e.value)


def test_gives_up_when_the_status_cannot_be_had(api, tmp_path):
    api.answers["/api/get"] = [(202, job("queued"))]
    api.answers["/api/job"] = [(500, {"error": "broken"})]
    with pytest.raises(FetchError, match="broken"):
        fetch(api.address, None, "x", tmp_path, lambda line: None)
    assert len(api.asked) == 1 + module.MAX_POLL_FAILURES


def test_a_purged_job_is_run_again(api, tmp_path):
    api.answers["/api/get"] = [(200, job("done", purged="2026-01-01T00:00:00Z")),
                               (202, job("done", file="a.mpak", file_url="/api/job/file?id=2"))]
    api.answers["/api/job/file"] = [(200, b"data")]
    assert fetch(api.address, None, "x", tmp_path, lambda line: None).read_bytes() == b"data"
    assert api.asked[1].endswith("&force=1") and "token" not in api.asked[-1]


def test_a_bad_address_is_refused(tmp_path, capsys):
    assert main([str(tmp_path), "--align-to-gtss", "ftp://x"]) == 1
    assert "not a service address" in capsys.readouterr().err
