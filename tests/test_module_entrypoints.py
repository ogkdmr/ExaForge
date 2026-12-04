"""``python -m exaforge`` and ``python -m exaforge.cli`` must run the CLI.

Regression: ``python -m exaforge.cli swarm run ...`` used to import the module and
exit 0 without doing anything (no ``__main__`` guard), which made a node job report
a toy swarm as finished with zero results.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("module", ["exaforge", "exaforge.cli"])
def test_module_runs_the_cli(module):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    r = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True,
                       text=True, env=env, timeout=120)
    assert r.returncode == 0
    assert "swarm" in r.stdout
