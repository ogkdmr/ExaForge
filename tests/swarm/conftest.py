"""Fixtures for the swarm tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.swarm.helpers import FAKE_HARNESS, write_echo_bundle


@pytest.fixture(scope="session")
def fake_harness(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An executable that runs tests/swarm/fake_harness.py with this
    interpreter (the system python3 on the login node is too old)."""
    path = tmp_path_factory.mktemp("bin") / "fake-harness"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_HARNESS}" "$@"\n')
    path.chmod(0o755)
    return str(path)


@pytest.fixture()
def echo_bundle(tmp_path: Path) -> Path:
    return write_echo_bundle(tmp_path)
