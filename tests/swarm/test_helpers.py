"""The swarm test helpers that guard against leaking processes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.swarm.helpers import check_swept_child


def test_a_failed_sweep_check_still_kills_the_child(tmp_path: Path) -> None:
    """The opt-in detached-child test fails when the child lacks the
    cleanup marker, the very case in which neither the process-group kill
    nor the marker sweep can find it: the check must kill it anyway."""
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        start_new_session=True,
    )
    pidfile = tmp_path / "detached.txt"
    pidfile.write_text(f"{child.pid}\n")  # what a child without the marker writes
    with pytest.raises(AssertionError, match="no marker"):
        check_swept_child(pidfile, "20261204-000000-abcdef")
    assert child.wait(timeout=10) != 0  # killed, not left sleeping
