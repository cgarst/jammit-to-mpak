import pytest


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    """`jcf2mpak` appends its log in the current directory, which must not be the repository's."""
    monkeypatch.chdir(tmp_path)
