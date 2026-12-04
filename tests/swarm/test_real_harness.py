"""Opt-in smoke test: the real harness CLIs, driven by ``exaforge swarm run``
on the toy example, against a loopback mock endpoint.

Skipped unless ``EXAFORGE_SWARM_REAL_HARNESS=1`` (it runs installed
binaries and binds loopback ports).  Re-run it after a harness upgrade::

    EXAFORGE_SWARM_REAL_HARNESS=1 PYTHONPATH=src python -m pytest -q \\
        tests/swarm/test_real_harness.py

Hermes is looked up as ``$EXAFORGE_SWARM_HERMES_BIN``, then ``hermes`` on
``PATH``, then ``~/.venvs/hermes-agent/bin/hermes`` (the documented venv).
A harness that is not installed is skipped.

For each harness it checks that the adapter's command line still works
with the installed CLI; that the shell tool really ran (the toy check
rejects a wrong reversal); that the model was offered only the expected
tools and per-call ``max_tokens``; that the endpoint is reached through
``no_proxy`` while every other request the CLI makes goes to a proxy that
refuses and records it (there must be none); that inherited tokens never
reach the endpoint; and that the agent's shell commands get the agent's
environment (a passed-through variable, the same ``PATH``, no library
paths from a login profile).  It does not check the real model or vLLM.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from exaforge.cli import app
from exaforge.swarm.harness.codex import CodexAdapter
from tests.swarm.helpers import marked_processes, read_jsonl
from tests.swarm.mock_endpoint import MODEL, DenyProxy, MockEndpoint

pytestmark = pytest.mark.skipif(
    os.environ.get("EXAFORGE_SWARM_REAL_HARNESS") != "1",
    reason="opt-in: set EXAFORGE_SWARM_REAL_HARNESS=1 to run the real harness CLIs",
)

TOY = Path(__file__).resolve().parents[2] / "examples" / "toy_echo"
SECRET = "inherited-token-must-not-leak"
MAX_OUTPUT = 8192

#: harness -> (binary, the tools its model must be offered on every call)
HARNESSES = {
    "openclaude": ("openclaude", {"Bash"}),
    "claude_code": ("claude", {"Bash"}),
    "codex": ("codex", {"exec_command", "write_stdin", "view_image"}),
    "pi": ("pi", {"bash"}),
    "hermes": ("hermes", {"terminal", "process"}),
}

#: Per-call output limits (where the adapter sets one), so prompts fit.
OPTIONS = {
    "claude_code": {"max_output_tokens": MAX_OUTPUT},
    "pi": {"max_output_tokens": MAX_OUTPUT},
    "hermes": {"max_output_tokens": MAX_OUTPUT},
}


def find_binary(harness: str) -> str | None:
    name = HARNESSES[harness][0]
    if harness == "hermes":
        venv = Path.home() / ".venvs" / "hermes-agent" / "bin" / "hermes"
        for candidate in (
            os.environ.get("EXAFORGE_SWARM_HERMES_BIN"),
            shutil.which(name),
        ):
            if candidate:
                return candidate
        return str(venv) if venv.is_file() else None
    return shutil.which(name)


def harness_options(harness: str, binary: str) -> dict:
    options = dict(OPTIONS.get(harness, {}))
    if harness == "codex" and CodexAdapter(binary).sandbox_problem(binary):
        # No unprivileged user namespaces here (Aurora): no Codex sandbox.
        options["sandbox"] = "danger-full-access"
    return {harness: options} if options else {}


def swarm_run(
    tmp_path: Path, bundle: Path, items: Path, harness: str, binary: str, port: int
):
    endpoints = tmp_path / "aegis_endpoints.txt"
    endpoints.write_text(f"127.0.0.1:{port}\n")
    return CliRunner().invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(items),
            "--endpoints",
            str(endpoints),
            "--harness",
            harness,
            "--harness-bin",
            binary,
            "-k",
            "4",
            "--limit",
            "4",
            "--timeout",
            "120",
            "--out",
            str(tmp_path / "out"),
            "--workdir-root",
            str(tmp_path / "work"),
        ],
    )


@pytest.fixture()
def hostile_env(monkeypatch: pytest.MonkeyPatch):
    """A facility proxy that refuses and records everything, and inherited
    credentials that must not reach the endpoint."""
    with DenyProxy() as proxy:
        for var in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            monkeypatch.setenv(var, proxy.url)
        monkeypatch.setenv("no_proxy", "localhost")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", SECRET)
        monkeypatch.setenv("OPENAI_API_KEY", SECRET)
        yield proxy


@pytest.mark.parametrize("harness", sorted(HARNESSES))
def test_real_harness_runs_the_toy_task(
    tmp_path: Path, hostile_env: DenyProxy, harness: str
) -> None:
    binary = find_binary(harness)
    if binary is None:
        pytest.skip(f"{harness} is not installed")
    bundle = tmp_path / "toy"
    shutil.copytree(TOY, bundle)
    manifest = yaml.safe_load((bundle / "task.yaml").read_text())
    manifest["harness_options"] = harness_options(harness, binary)
    (bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    with MockEndpoint() as mock:
        result = swarm_run(
            tmp_path, bundle, TOY / "items.jsonl", harness, binary, mock.port
        )
        requests = mock.requests
    out = tmp_path / "out"
    assert result.exit_code == 0, result.output
    results = read_jsonl(out / "results.jsonl")
    assert len(results) == 4, read_jsonl(out / "quarantine.jsonl")
    assert read_jsonl(out / "quarantine.jsonl") == []
    assert all(r["status"] == "ok" and r["model"] == MODEL for r in results)
    calls = [
        r for r in requests if r["method"] == "POST" and r["path"].startswith("/v1/")
    ]
    calls = [r for r in calls if "count_tokens" not in r["path"]]
    assert len(calls) >= 8  # a tool call and an answer per agent
    expected_tools = HARNESSES[harness][1]
    for call in calls:
        assert call["model"] == MODEL
        assert set(call["tools"]) == expected_tools, call["tools"]
        assert set(call["tool_types"]) <= {"function", None}, call["tool_types"]
        if harness in OPTIONS:
            body = call["body"]
            asked = body.get("max_tokens") or body.get("max_completion_tokens")
            assert asked == MAX_OUTPUT
    assert not any(SECRET in str(r["headers"]) for r in requests)
    assert hostile_env.requests == []  # nothing went anywhere but the endpoint
    assert marked_processes(results[0]["run_id"]) == []


# Only the declared {id} and {word} are substituted; the shell's ${...} stays.
PROBE_PROMPT = """# Environment probe
Item: {id}
Word: {word}
Run: printf '%s|%s|%s' "$EXAFORGE_TEST_PASSTHROUGH" "$PATH" "${LD_LIBRARY_PATH-unset}"
"""


@pytest.mark.parametrize("harness", sorted(HARNESSES))
def test_agent_commands_get_the_agent_environment(
    tmp_path: Path,
    hostile_env: DenyProxy,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
) -> None:
    binary = find_binary(harness)
    if binary is None:
        pytest.skip(f"{harness} is not installed")
    monkeypatch.setenv("EXAFORGE_TEST_PASSTHROUGH", "passed-through-42")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/must/not/reach/agents")
    bundle = tmp_path / "probe"
    bundle.mkdir()
    (bundle / "prompt.md").write_text(PROBE_PROMPT)
    (bundle / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "env_probe",
                "prompt": {
                    "template": "prompt.md",
                    "fields": {"id": "id", "word": "word"},
                },
                "agent": {
                    "tools": ["Bash"],
                    "timeout_s": 120,
                    "max_retries": 0,
                    "env_passthrough": ["EXAFORGE_TEST_PASSTHROUGH"],
                },
                "harness_options": harness_options(harness, binary),
            }
        )
    )
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id": "probe-1", "word": "probe"}) + "\n")
    with MockEndpoint() as mock:
        result = swarm_run(tmp_path, bundle, items, harness, binary, mock.port)
    assert result.exit_code == 0, result.output
    (record,) = read_jsonl(tmp_path / "out" / "results.jsonl")
    seen = json.loads(record["result"])["reversed"]  # the command's output
    passed, path, ld_path = seen.split("|")
    assert passed == "passed-through-42"
    # The harness may put its own helper directory first, nothing else.
    assert path.endswith(os.environ["PATH"]), path
    assert ld_path == "unset"
    assert hostile_env.requests == []
