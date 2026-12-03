"""Opt-in smoke test: the real harness CLIs, driven by ``exaforge swarm run``
on the toy example, against a loopback mock endpoint.

Skipped unless ``EXAFORGE_SWARM_REAL_HARNESS=1`` (it runs installed
binaries and binds a loopback port).  Re-run it after a harness upgrade::

    EXAFORGE_SWARM_REAL_HARNESS=1 PYTHONPATH=src python -m pytest -q \\
        tests/swarm/test_real_harness.py

It checks that the adapter's command line still works with the installed
CLI, that the Bash tool really ran (the toy check rejects a wrong
reversal), that the endpoint is reached despite a (dead) HTTPS proxy, and
that an inherited Anthropic token never reaches the endpoint.  It does not
check the real model or vLLM.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exaforge.cli import app
from tests.swarm.helpers import marked_processes, read_jsonl
from tests.swarm.mock_endpoint import MODEL, MockEndpoint

pytestmark = pytest.mark.skipif(
    os.environ.get("EXAFORGE_SWARM_REAL_HARNESS") != "1",
    reason="opt-in: set EXAFORGE_SWARM_REAL_HARNESS=1 to run the real harness CLIs",
)

TOY = Path(__file__).resolve().parents[2] / "examples" / "toy_echo"
SECRET = "inherited-token-must-not-leak"


@pytest.mark.parametrize(
    "harness, binary", [("openclaude", "openclaude"), ("claude_code", "claude")]
)
def test_real_harness_runs_the_toy_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: str, binary: str
) -> None:
    if shutil.which(binary) is None:
        pytest.skip(f"{binary} is not installed")
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        monkeypatch.setenv(
            var, "http://127.0.0.1:9"
        )  # dead: the endpoint must bypass it
    monkeypatch.setenv("no_proxy", "localhost")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", SECRET)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    bundle = tmp_path / "toy"
    shutil.copytree(TOY, bundle)
    with open(bundle / "task.yaml", "a") as fh:  # a smaller per-call max_tokens
        fh.write("harness_options:\n  claude_code: {max_output_tokens: 8192}\n")
    with MockEndpoint() as mock:
        endpoints = tmp_path / "aegis_endpoints.txt"
        endpoints.write_text(f"127.0.0.1:{mock.port}\n")
        out = tmp_path / "out"
        result = CliRunner().invoke(
            app,
            [
                "swarm",
                "run",
                "--bundle",
                str(bundle),
                "--items",
                str(TOY / "items.jsonl"),
                "--endpoints",
                str(endpoints),
                "--harness",
                harness,
                "-k",
                "4",
                "--limit",
                "4",
                "--timeout",
                "120",
                "--out",
                str(out),
                "--workdir-root",
                str(tmp_path / "work"),
            ],
        )
        requests = mock.requests
    assert result.exit_code == 0, result.output
    results = read_jsonl(out / "results.jsonl")
    assert len(results) == 4, read_jsonl(out / "quarantine.jsonl")
    assert all(r["status"] == "ok" and r["model"] == MODEL for r in results)
    calls = [r for r in requests if r["method"] == "POST"]
    assert len(calls) >= 8  # a tool call and an answer per agent
    assert all(r["model"] == MODEL and r["tools"] == ["Bash"] for r in calls)
    if harness == "claude_code":
        assert {r["max_tokens"] for r in calls} == {8192}
    assert not any(SECRET in str(r["headers"]) for r in requests)
    assert marked_processes(results[0]["run_id"]) == []
