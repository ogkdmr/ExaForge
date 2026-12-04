"""Owner-only files and directories, whatever the umask."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from exaforge.swarm.private import private_dir, private_open, write_private


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_new_directories_are_0700_even_under_a_strict_umask(tmp_path: Path) -> None:
    old = os.umask(0o777)  # mkdir alone would give 0000
    try:
        leaf = private_dir(tmp_path / "a" / "b")
        write_private(leaf / "f", "x")
    finally:
        os.umask(old)
    assert mode(tmp_path / "a") == mode(leaf) == 0o700
    assert mode(leaf / "f") == 0o600 and (leaf / "f").read_text() == "x"


def test_existing_directory_and_file_are_tightened(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    (d / "r.jsonl").write_text("old\n")
    os.chmod(d / "r.jsonl", 0o666)
    private_dir(d)
    with private_open(d / "r.jsonl", "a") as fh:
        fh.write("new\n")
    assert mode(d) == 0o700 and mode(d / "r.jsonl") == 0o600
    assert (d / "r.jsonl").read_text() == "old\nnew\n"


def test_directory_of_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "theirs").mkdir()
    real = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real + 1)
    with pytest.raises(PermissionError, match="belongs to another user"):
        private_dir(tmp_path / "theirs")
    private_dir(tmp_path / "theirs" / "new")  # creating inside it is fine


def test_atomic_private_write_ignores_the_umask(tmp_path: Path) -> None:
    from exaforge.swarm.private import write_private_atomic

    target = tmp_path / "summary.json"
    target.write_text("old")
    old = os.umask(0o777)
    try:
        write_private_atomic(target, "new")
    finally:
        os.umask(old)
    assert mode(target) == 0o600 and target.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]  # no temp left
