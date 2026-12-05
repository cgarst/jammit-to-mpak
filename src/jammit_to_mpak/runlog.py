"""Keeps logs of a run: what it prints to the terminal, and its errors alone, appended to files that nothing here ever
trims or deletes."""
from __future__ import annotations

import contextlib
import sys
import traceback
from pathlib import Path


class _Tee:
    """Writes to a stream and to the logs."""

    def __init__(self, stream, *logs):
        self._stream, self._logs = stream, logs

    def write(self, text: str) -> int:
        for log in self._logs:
            log.write(text)
        return self._stream.write(text)

    def flush(self) -> None:
        for log in self._logs:
            log.flush()
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _append_to(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a", encoding="utf-8", errors="replace", buffering=1)  # line by line, to be read mid-run


@contextlib.contextmanager
def logged(path: Path, error_path: Path):
    """Appends everything printed to stdout and stderr in this block to `path`, with the traceback of whatever ends it.
    What goes to stderr, and that traceback, is appended to `error_path` too."""
    with _append_to(path) as log, _append_to(error_path) as errors:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log, errors)):
            try:
                yield
            except BaseException:  # Ctrl+C too; Python prints it to the terminal only after the logs are closed
                trace = traceback.format_exc()
                log.write(trace)
                errors.write(trace)
                raise
