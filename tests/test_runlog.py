import sys

import pytest

from jammit_to_mpak import cli


def test_the_log_keeps_what_is_printed_across_runs(tmp_path, capsys):
    args = [str(tmp_path), "--align-to-gtss", "ftp://x"]
    assert cli.main(args) == 1
    assert cli.main(args) == 1
    printed = capsys.readouterr().err
    assert (tmp_path / "jcf2mpak.log").read_text(encoding="utf-8") == printed


def test_the_error_log_gets_only_what_goes_to_stderr(tmp_path, monkeypatch):
    def failing(args):
        print("wrote a.mpak")
        print("error: b.zip: broken", file=sys.stderr)
        return 1

    monkeypatch.setattr(cli, "_run", failing)
    assert cli.main(["song"]) == 1
    assert (tmp_path / "jcf2mpak.errors.log").read_text(encoding="utf-8") == "error: b.zip: broken\n"
    assert (tmp_path / "jcf2mpak.log").read_text(encoding="utf-8") == "wrote a.mpak\nerror: b.zip: broken\n"


def test_the_logs_get_the_traceback_of_an_interrupt(tmp_path, monkeypatch):
    def interrupted(args):
        print("queued")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["song", "--log", str(tmp_path / "logs" / "run.log"),
                  "--error-log", str(tmp_path / "errors" / "run.log")])
    log = (tmp_path / "logs" / "run.log").read_text(encoding="utf-8")
    assert log.startswith("queued\nTraceback") and log.endswith("KeyboardInterrupt\n")
    errors = (tmp_path / "errors" / "run.log").read_text(encoding="utf-8")
    assert errors.startswith("Traceback") and errors.endswith("KeyboardInterrupt\n")
