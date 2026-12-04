"""Keeps a log of a run: what it prints to the terminal, appended to a file that nothing here ever trims or deletes."""
from __future__ import annotations

import contextlib
import sys
import traceback
from pathlib import Path


class _Tee:
    """Writes to a stream and to the log."""

    def __init__(self, stream, log):
        self._stream, self._log = stream, log

    def write(self, text: str) -> int:
        self._log.write(text)
        return self._stream.write(text)

    def flush(self) -> None:
        self._log.flush()
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextlib.contextmanager
def logged(path: Path):
    """Appends everything printed to stdout and stderr in this block to `path`, with the traceback of whatever ends it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", errors="replace", buffering=1) as log:  # line by line, to be read mid-run
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
            try:
                yield
            except BaseException:  # Ctrl+C too; Python prints it to the terminal only after the log is closed
                log.write(traceback.format_exc())
                raise
