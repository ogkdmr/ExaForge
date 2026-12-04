"""The swarm test helpers that guard against leaking processes."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.swarm.helpers import check_swept_child, killing_detached_child, wait_until


def test_a_failed_sweep_check_still_kills_the_child(tmp_path: Path) -> None:
    """The opt-in detached-child test fails when the child lacks the
    cleanup marker, the very case in which neither the process-group kill
    nor the marker sweep can find it: the check must kill it anyway."""
    child = subprocess.Popen(["sleep", "600"], start_new_session=True)  # as the probe
    pidfile = tmp_path / "detached.txt"
    pidfile.write_text(f"{child.pid}\n")  # what a child without the marker writes
    with pytest.raises(AssertionError, match="no marker"):
        check_swept_child(pidfile, "20261204-000000-abcdef")
    assert child.wait(timeout=10) != 0  # killed, not left sleeping


def test_a_failure_before_the_sweep_check_still_kills_the_child(
    tmp_path: Path,
) -> None:
    """Review follow-up: the detached-child test checked the run's status
    before check_swept_child, so a failed run (a harness crash with no
    marker on the child) left the child sleeping.  The whole test now runs
    inside killing_detached_child, which kills it by PID."""
    pidfile = tmp_path / "detached.txt"
    with pytest.raises(AssertionError, match="status"), killing_detached_child(pidfile):
        child = subprocess.Popen(
            ["sh", "-c", f'echo "$$" > "{pidfile}"; exec sleep 600'],
            start_new_session=True,
        )
        assert wait_until(lambda: pidfile.is_file() and pidfile.read_text())
        raise AssertionError("status: failed")  # what a failed run gives
    assert child.wait(timeout=10) != 0  # killed, not left sleeping
    with killing_detached_child(tmp_path / "never-written.txt"):
        pass  # a child that never started is fine
