"""Exclusive ownership of an output directory (review follow-up: two runs
sharing --out could duplicate work or truncate each other's records)."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import os
from pathlib import Path

import pytest

from exaforge.swarm.harness import OpenClaudeAdapter
from exaforge.swarm.runner import AgentRunner, RunnerConfig
from exaforge.swarm.scheduler import Scheduler, SwarmEndpoint
from exaforge.swarm.task import load_bundle
from tests.swarm.helpers import echo_item, read_jsonl


def runner_for(tmp_path: Path, bundle: Path, fake: str, out: Path) -> AgentRunner:
    return AgentRunner(
        load_bundle(bundle),
        OpenClaudeAdapter(fake),
        Scheduler([SwarmEndpoint("http://node1:8000", "m")]),
        out,
        config=RunnerConfig(timeout_s=30, max_retries=0),
        workdir_root=tmp_path / "work",
    )


def hold_lock(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.write(fd, b"pid 4242 on othernode\n")
    return fd


async def test_a_held_lock_stops_the_run(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    out = tmp_path / "out"
    fd = hold_lock(out)
    try:
        with pytest.raises(
            RuntimeError, match="in use by another run.*pid 4242 on othernode"
        ):
            await runner_for(tmp_path, echo_bundle, fake_harness, out).run(
                [echo_item("a")]
            )
    finally:
        os.close(fd)
    assert read_jsonl(out / "results.jsonl") == []
    # Released: the next run goes ahead, and frees the lock when it ends.
    await runner_for(tmp_path, echo_bundle, fake_harness, out).run([echo_item("a")])
    await runner_for(tmp_path, echo_bundle, fake_harness, out).run([echo_item("b")])
    assert [r["id"] for r in read_jsonl(out / "results.jsonl")] == ["a", "b"]


async def test_two_concurrent_runs_on_one_out_dir(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    out = tmp_path / "out"
    items = [echo_item(f"i{n}", mode="sleep", sleep=0.2) for n in range(3)]
    outcomes = await asyncio.gather(
        runner_for(tmp_path, echo_bundle, fake_harness, out).run(items),
        runner_for(tmp_path, echo_bundle, fake_harness, out).run(items),
        return_exceptions=True,
    )
    busy = [o for o in outcomes if type(o).__name__ == "OutputDirBusyError"]
    assert len(busy) == 1, outcomes  # without the lock both ran, each doing all
    assert sorted(r["id"] for r in read_jsonl(out / "results.jsonl")) == [
        "i0",
        "i1",
        "i2",
    ]


async def test_no_flock_support_warns_and_runs(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import exaforge.swarm.outdir as outdir

    def no_flock(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(outdir.fcntl, "flock", no_flock)
    out = tmp_path / "out"
    await runner_for(tmp_path, echo_bundle, fake_harness, out).run([echo_item("a")])
    assert [r["id"] for r in read_jsonl(out / "results.jsonl")] == ["a"]
    assert "not prevented" in caplog.text


@pytest.mark.parametrize("name", [".lock", "results.jsonl", "quarantine.jsonl"])
async def test_a_planted_symlink_is_not_followed(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, name: str
) -> None:
    """Review follow-up: an existing .lock symlink was followed and its
    target truncated; results files opened for append the same way."""
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / name).symlink_to(victim)
    with pytest.raises(PermissionError, match="symbolic link"):
        await runner_for(tmp_path, echo_bundle, fake_harness, out).run([echo_item("a")])
    assert victim.read_text() == "precious\n"


def test_a_lock_file_of_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import exaforge.swarm.outdir as outdir

    out = tmp_path / "out"
    out.mkdir()
    (out / ".lock").write_text("")
    real = os.getuid()
    monkeypatch.setattr(outdir.os, "getuid", lambda: real + 1)
    with (
        pytest.raises(PermissionError, match="not a regular file of yours"),
        outdir.OutputDirLock(out),
    ):
        pass


@pytest.mark.parametrize("failing", ["ftruncate", "pwrite"])
def test_a_failed_holder_write_releases_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Review follow-up: if writing the holder line failed (disk full), the
    descriptor leaked and kept the lock for the life of the process."""
    import exaforge.swarm.outdir as outdir

    out = tmp_path / "out"
    out.mkdir()

    def disk_full(*args: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(outdir.os, failing, disk_full)
    with pytest.raises(OSError, match="No space left"), outdir.OutputDirLock(out):
        pass
    monkeypatch.undo()
    with outdir.OutputDirLock(out):  # free again: the descriptor was closed
        pass
