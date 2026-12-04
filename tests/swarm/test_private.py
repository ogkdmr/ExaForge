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
    monkeypatch.undo()  # as ourselves again: creating inside it is fine
    private_dir(tmp_path / "theirs" / "new")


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


def test_a_link_planted_while_the_root_is_created_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review follow-up: between the symlink check and mkdir another user can
    plant a link at the predictable root; mkdir's FileExistsError was then
    swallowed and chmod followed the link to its target."""
    victim = tmp_path / "victim"
    victim.mkdir()
    os.chmod(victim, 0o755)
    root = tmp_path / "exaforge-swarm-me"
    real_mkdir = os.mkdir

    def racing_mkdir(
        path: object, mode: int = 0o777, *args: object, **kw: object
    ) -> None:
        if Path(str(path)) == root and not os.path.lexists(root):
            os.symlink(victim, root)  # the other user wins the race
        real_mkdir(path, mode, *args, **kw)

    monkeypatch.setattr(os, "mkdir", racing_mkdir)
    with pytest.raises(PermissionError, match="symbolic link"):
        private_dir(root, follow_symlinks=False)
    assert mode(victim) == 0o755


def test_an_existing_directory_is_tightened_through_a_descriptor(
    tmp_path: Path,
) -> None:
    d = tmp_path / "out"
    d.mkdir()
    os.chmod(d, 0o755)
    linked = tmp_path / "out-link"
    linked.symlink_to(d, target_is_directory=True)
    private_dir(linked)  # a user's own --out may be a link to their directory
    assert mode(d) == 0o700
    with pytest.raises(PermissionError, match="symbolic link"):
        private_dir(linked, follow_symlinks=False)
    (tmp_path / "file").write_text("x")
    with pytest.raises(PermissionError, match="not a directory"):
        private_dir(tmp_path / "file")


def _without_hanging(fifo: Path, call: object) -> object:
    """Run *call* in a thread; if it blocks on *fifo*, release it by opening
    the read end, and fail."""
    import threading

    outcome: dict[str, object] = {}

    def attempt() -> None:
        try:
            outcome["value"] = call()  # type: ignore[operator]
        except BaseException as exc:  # noqa: BLE001 - reported below
            outcome["error"] = exc

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(3)
    if worker.is_alive():
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        worker.join(5)
        os.close(reader)
        pytest.fail(f"blocked on the FIFO at {fifo}")
    return outcome.get("error")


@pytest.mark.parametrize("mode_", ["a", "w"])
def test_a_planted_fifo_is_refused_without_blocking(tmp_path: Path, mode_: str) -> None:
    """Review follow-up: opening a planted FIFO for writing blocked until a
    reader appeared, before any attempt timeout applied."""
    fifo = tmp_path / "results.jsonl"
    os.mkfifo(fifo, 0o600)
    error = _without_hanging(fifo, lambda: private_open(fifo, mode_).close())
    assert isinstance(error, PermissionError) and "not a regular file" in str(error)


def test_a_run_with_a_fifo_for_results_does_not_hang(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    import asyncio

    from exaforge.swarm.harness import OpenClaudeAdapter
    from exaforge.swarm.runner import AgentRunner, RunnerConfig
    from exaforge.swarm.scheduler import Scheduler, SwarmEndpoint
    from exaforge.swarm.task import load_bundle
    from tests.swarm.helpers import echo_item

    out = tmp_path / "out"
    out.mkdir()
    os.mkfifo(out / "results.jsonl", 0o600)
    runner = AgentRunner(
        load_bundle(echo_bundle),
        OpenClaudeAdapter(fake_harness),
        Scheduler([SwarmEndpoint("http://node1:8000", "m")]),
        out,
        config=RunnerConfig(timeout_s=30, max_retries=0),
        workdir_root=tmp_path / "work",
    )
    error = _without_hanging(
        out / "results.jsonl", lambda: asyncio.run(runner.run([echo_item("a")]))
    )
    assert isinstance(error, PermissionError) and "not a regular file" in str(error)
