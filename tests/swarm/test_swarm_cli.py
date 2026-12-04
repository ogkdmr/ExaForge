"""``exaforge swarm run`` wiring, end to end with the fake harness on the
shipped toy example (no endpoint is contacted: preflight is off or faked)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from exaforge.cli import app
from exaforge.config import JsonlReaderConfig
from exaforge.readers import JsonlReader
from exaforge.swarm.harness.base import AGENT_CWD
from exaforge.swarm.scheduler import SwarmEndpoint
from tests.swarm.helpers import (
    echo_item,
    marked_processes,
    read_jsonl,
    write_echo_bundle,
)

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "examples" / "toy_echo"
cli = CliRunner()


@pytest.fixture()
def endpoints_txt(tmp_path: Path) -> Path:
    path = tmp_path / "aegis_endpoints.txt"
    path.write_text("x1000c0s0b0n0.hsn.example:8000\nx1000c0s1b0n0.hsn.example:8000\n")
    return path


def swarm_run(tmp_path: Path, *args: str):
    return cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(TOY),
            "--items",
            str(TOY / "items.jsonl"),
            "--out",
            str(tmp_path / "out"),
            "--workdir-root",
            str(tmp_path / "work"),
            *args,
        ],
    )


def test_help() -> None:
    result = cli.invoke(app, ["swarm", "--help"])
    assert result.exit_code == 0 and "run" in result.output
    result = cli.invoke(app, ["swarm", "run", "--help"])
    assert result.exit_code == 0 and "--harness" in result.output


@pytest.mark.parametrize(
    "harness", ["openclaude", "claude_code", "codex", "pi", "hermes"]
)
def test_toy_example_end_to_end(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str, harness: str
) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        harness,
        "--harness-bin",
        fake_harness,
        "--model",
        "toy-model",
        "--no-preflight",
        "-k",
        "4",
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    results = read_jsonl(out / "results.jsonl")
    assert len(results) == 8 and all(r["status"] == "ok" for r in results)
    assert read_jsonl(out / "quarantine.jsonl") == []
    assert {r["endpoint"] for r in results} == {
        "http://x1000c0s0b0n0.hsn.example:8000",
        "http://x1000c0s1b0n0.hsn.example:8000",
    }
    aurora = next(r for r in results if r["id"] == "toy-001")
    assert aurora["result"] == {
        "id": "toy-001",
        "word": "aurora",
        "reversed": "arorua",
        "length": 6,
    }
    assert aurora["harness"] == harness and aurora["model"] == "toy-model"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status_counts"] == {"ok": 8}
    assert summary["config"]["timeout_s"] == 300  # from task.yaml
    (job_file,) = out.glob("job-*.yaml")
    job = yaml.safe_load(job_file.read_text())
    assert job["harness"] == harness and job["concurrency"] == 4
    assert (out / "monitor.jsonl").exists()
    assert "Swarm run" in result.output and "ok" in result.output
    assert marked_processes(summary["run_id"]) == []

    # Re-running resumes: nothing left to do.
    again = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        harness,
        "--harness-bin",
        fake_harness,
        "--model",
        "toy-model",
        "--no-preflight",
    )
    assert again.exit_code == 0, again.output
    assert len(read_jsonl(out / "results.jsonl")) == 8


def test_endpoints_yaml_with_kv_capacity(tmp_path: Path, fake_harness: str) -> None:
    spec = yaml.safe_load((TOY / "endpoints.ergo.example.yaml").read_text())
    spec["endpoints"] = ["x1000c0s0b0n0.hsn.example:8000"]
    spec["metrics"]["enabled"] = False  # nothing to scrape in a test
    spec["capacity"]["max_context_tokens"] = 131072  # no preflight to read it
    path = tmp_path / "endpoints.yaml"
    path.write_text(yaml.safe_dump(spec))
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(path),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--no-preflight",
        "--limit",
        "3",
    )
    assert result.exit_code == 0, result.output
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["status_counts"] == {"ok": 3}
    (ep,) = summary["scheduler"]["endpoints"]
    assert ep["model"] == "ergo" and ep["budget_bytes"] == int(136 * 2**30 * 0.9)


def test_overrides(tmp_path: Path, endpoints_txt: Path, fake_harness: str) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--model",
        "m",
        "--no-preflight",
        "--timeout",
        "12",
        "--max-tokens",
        "5000",
        "--max-retries",
        "0",
        "--limit",
        "1",
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "out" / "summary.json").read_text())["config"]
    assert (config["timeout_s"], config["max_tokens"], config["max_retries"]) == (
        12,
        5000,
        0,
    )


def test_env_passthrough_flag(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NCBI_API_KEY", "wanted")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "claude_code",
        "--harness-bin",
        fake_harness,
        "--model",
        "m",
        "--no-preflight",
        "--limit",
        "1",
        "--keep-workdirs",
        "--env-passthrough",
        "NCBI_API_KEY",
        "--env-passthrough",
        "NOT_SET_HERE",
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    (job_file,) = out.glob("job-*.yaml")
    job = yaml.safe_load(job_file.read_text())
    assert job["env_passthrough"] == ["NCBI_API_KEY", "NOT_SET_HERE"]
    (record,) = read_jsonl(out / "results.jsonl")
    workdir = Path(record["attempt_log"][0]["workdir"])
    env = json.loads((workdir / AGENT_CWD / "fake_invocation.json").read_text())["env"]
    assert env["NCBI_API_KEY"] == "wanted"
    assert "HF_TOKEN" not in env and "hf-secret" not in env.values()


def test_unicode_line_breaks_survive_merge_and_the_reader(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    """Review of #31, end to end: answers holding U+0085, U+2028 and U+2029
    are accepted; the run's results.jsonl must then come through `exaforge
    merge` and the JSONL reader record for record, exactly."""
    items = tmp_path / "items.jsonl"
    items.write_text(
        "".join(json.dumps(echo_item(i, mode="separators")) + "\n" for i in "ab")
    )
    out = tmp_path / "out"
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(write_echo_bundle(tmp_path)),
            "--items",
            str(items),
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "openclaude",
            "--harness-bin",
            fake_harness,
            "--model",
            "m",
            "--no-preflight",
            "--out",
            str(out),
            "--workdir-root",
            str(tmp_path / "work"),
        ],
    )
    assert result.exit_code == 0, result.output
    records = read_jsonl(out / "results.jsonl")
    expected = sorted(
        f"w-{i}" + "".join(sep + f"w-{i}" for sep in "\x85\u2028\u2029") for i in "ab"
    )
    assert sorted(r["result"]["echo"] for r in records) == expected

    merged = tmp_path / "merged.jsonl"
    result = cli.invoke(
        app, ["merge", str(out), "--pattern", "results.jsonl", "--output", str(merged)]
    )
    assert result.exit_code == 0, result.output
    assert merged.read_bytes() == (out / "results.jsonl").read_bytes()
    assert read_jsonl(merged) == records

    config = JsonlReaderConfig(input_dir=out, glob_patterns=["results.jsonl"])
    read = JsonlReader(config).read()
    assert [item.id for item in read] == [r["id"] for r in records]
    assert [item.metadata["original_record"] for item in read] == records


def test_env_passthrough_of_a_reserved_name_is_refused(
    tmp_path: Path, endpoints_txt: Path
) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--env-passthrough",
        "OPENAI_API_KEY",
    )
    assert result.exit_code == 2 and "set by the harness adapter" in result.output


@pytest.mark.parametrize(
    "placement, text", [("separate", "Phase 2"), ("colocated", "#12")]
)
def test_unimplemented_placements(
    tmp_path: Path, endpoints_txt: Path, placement: str, text: str
) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--placement",
        placement,
    )
    assert result.exit_code == 2 and text in result.output


def test_bad_placement_and_harness(tmp_path: Path, endpoints_txt: Path) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--placement",
        "cloud",
    )
    assert result.exit_code == 2
    result = swarm_run(
        tmp_path, "--endpoints", str(endpoints_txt), "--harness", "aider"
    )
    assert result.exit_code == 2 and "Unknown harness" in result.output


def test_missing_codex_binary_is_reported(tmp_path: Path, endpoints_txt: Path) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "codex",
        "--harness-bin",
        str(tmp_path / "no-codex-here"),
        "--model",
        "m",
    )
    assert result.exit_code == 2
    out = " ".join(result.output.split())  # undo the console's line wrapping
    assert "not found on PATH" in out and "(adapter status: verified:" in out
    assert not (tmp_path / "out" / "results.jsonl").exists()  # nothing started


def test_broken_codex_sandbox_stops_the_run(
    tmp_path: Path, endpoints_txt: Path
) -> None:
    """Where Codex's sandbox cannot start (no user namespaces, as on Aurora)
    every command fails while Codex exits 0, so the run must not start."""
    bundle = tmp_path / "toy"
    shutil.copytree(TOY, bundle)
    manifest = yaml.safe_load((bundle / "task.yaml").read_text())
    del manifest["harness_options"]  # the default sandbox: workspace-write
    (bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    codex = tmp_path / "codex"
    codex.write_text(
        '#!/bin/sh\ncase "$1" in --version) echo "codex-cli 0.0.0" ;;\n'
        "sandbox) echo 'bwrap: Creating new namespace failed' >&2; exit 1 ;; esac\n"
    )
    codex.chmod(0o755)
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(TOY / "items.jsonl"),
            "--out",
            str(tmp_path / "out"),
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "codex",
            "--harness-bin",
            str(codex),
            "--model",
            "m",
            "--no-preflight",
        ],
    )
    assert result.exit_code == 2
    assert "sandbox cannot run commands" in result.output
    assert not (tmp_path / "out" / "results.jsonl").exists()  # nothing started


def test_hermes_allowlist_it_would_widen_stops_the_run(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    """Hermes grants Read only with all of its `file` toolset (write_file,
    patch): such a task must not start, and says how to allow it."""
    bundle = tmp_path / "toy"
    shutil.copytree(TOY, bundle)
    manifest = yaml.safe_load((bundle / "task.yaml").read_text())
    manifest["agent"]["tools"] = ["Read"]
    (bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    args = [
        "swarm",
        "run",
        "--bundle",
        str(bundle),
        "--items",
        str(TOY / "items.jsonl"),
        "--out",
        str(tmp_path / "out"),
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "hermes",
        "--harness-bin",
        fake_harness,
        "--model",
        "m",
        "--no-preflight",
    ]
    result = cli.invoke(app, args)
    assert result.exit_code == 2
    output = " ".join(result.output.split())  # undo the console's line wrapping
    assert "write_file (Write), patch (Edit)" in output
    assert "harness_options.hermes.allow_broader_toolsets" in output
    assert not (tmp_path / "out" / "results.jsonl").exists()  # nothing started


def test_unknown_model_without_preflight(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--no-preflight",
    )
    assert result.exit_code == 2 and "--model" in result.output


def test_preflight_excludes_down_endpoints_and_discovers_the_model(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import exaforge.swarm.placement.local as local

    async def probe(endpoints: list[SwarmEndpoint], timeout: float = 10.0) -> None:
        for ep in endpoints:
            ep.healthy = "s0b0" in ep.url

    async def served(url: str, timeout: float = 10.0) -> dict[str, int | None]:
        return {"discovered-model": 65536, "other-model": 4096}

    monkeypatch.setattr(local, "probe_health", probe)
    monkeypatch.setattr(local, "fetch_served_models", served)
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--limit",
        "2",
    )
    assert result.exit_code == 0, result.output
    results = read_jsonl(tmp_path / "out" / "results.jsonl")
    assert {r["endpoint"] for r in results} == {"http://x1000c0s0b0n0.hsn.example:8000"}
    assert {r["model"] for r in results} == {"discovered-model"}
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["scheduler"]["endpoints"][0]["max_model_len"] == 65536


def _fake_endpoint_checks(monkeypatch: pytest.MonkeyPatch, served: dict) -> None:
    import exaforge.swarm.placement.local as local

    async def probe(endpoints: list[SwarmEndpoint], timeout: float = 10.0) -> None:
        for ep in endpoints:
            ep.healthy = True

    async def models(url: str, timeout: float = 10.0) -> dict[str, int | None]:
        return served

    monkeypatch.setattr(local, "probe_health", probe)
    monkeypatch.setattr(local, "fetch_served_models", models)


def _capacity_yaml(tmp_path: Path, **capacity: object) -> Path:
    spec = {
        "model": "ergo",
        "capacity": {
            "kv_pool_bytes": "136GiB",
            "kv_bytes_per_token": "64KiB",
            "per_sequence_bytes": "96MiB",
            "safety_factor": 1.0,
            **capacity,
        },
        "endpoints": ["x1000c0s0b0n0.hsn.example:8000"],
    }
    path = tmp_path / "endpoints.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_max_context_comes_from_v1_models_when_unset(
    tmp_path: Path, fake_harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exaforge.swarm.job import SwarmJob
    from exaforge.swarm.placement.local import prepare_runner

    _fake_endpoint_checks(monkeypatch, {"ergo": 131072})
    job = SwarmJob(
        bundle=TOY,
        items=TOY / "items.jsonl",
        endpoints=_capacity_yaml(tmp_path),
        harness="openclaude",
        harness_bin=fake_harness,
        out_dir=tmp_path / "out",
    )
    (ep,) = prepare_runner(job).scheduler.endpoints
    assert ep.max_model_len == 131072
    assert ep.capacity is not None and ep.capacity.max_context_tokens == 131072
    assert ep.capacity.max_agents(131072) == 16  # the Ergo number

    # A value in the endpoints file wins over max_model_len.
    job.endpoints = _capacity_yaml(tmp_path, max_context_tokens=16384)
    (ep,) = prepare_runner(job).scheduler.endpoints
    assert ep.capacity is not None and ep.capacity.max_context_tokens == 16384


def test_unknown_max_context_without_preflight(
    tmp_path: Path, fake_harness: str
) -> None:
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(_capacity_yaml(tmp_path)),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--no-preflight",
    )
    assert result.exit_code == 2
    assert "max_context_tokens is unknown" in " ".join(result.output.split())


def test_model_not_served_by_the_endpoint(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_endpoint_checks(monkeypatch, {"openai/gpt-oss-120b": 131072})
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--model",
        "ergo",
    )
    assert result.exit_code == 2
    output = " ".join(result.output.split())  # undo the console's line wrapping
    assert "serves ['openai/gpt-oss-120b'], not 'ergo'" in output


def test_preflight_with_no_live_endpoint(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import exaforge.swarm.placement.local as local

    async def probe(endpoints: list[SwarmEndpoint], timeout: float = 10.0) -> None:
        for ep in endpoints:
            ep.healthy = False

    monkeypatch.setattr(local, "probe_health", probe)
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        fake_harness,
        "--model",
        "m",
    )
    assert result.exit_code == 2 and "No endpoint answered GET /health" in result.output


def test_bad_bundle_and_items(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(tmp_path),
            "--items",
            str(TOY / "items.jsonl"),
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "openclaude",
            "--harness-bin",
            fake_harness,
        ],
    )
    assert result.exit_code == 2 and "task.yaml" in result.output
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(TOY),
            "--items",
            str(tmp_path / "missing.jsonl"),
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "openclaude",
            "--harness-bin",
            fake_harness,
        ],
    )
    assert result.exit_code == 2 and "Items file not found" in result.output


def test_output_headroom_check(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    from exaforge.swarm.harness import ClaudeCodeAdapter, OpenClaudeAdapter
    from exaforge.swarm.placement import SwarmSetupError
    from exaforge.swarm.placement.local import check_output_headroom

    ep = SwarmEndpoint("http://a:8000", "m", max_model_len=131072)
    with caplog.at_level(logging.WARNING):
        check_output_headroom(ClaudeCodeAdapter(), [ep], 65536)  # 65536 <= 99072
        assert caplog.records == []
        check_output_headroom(ClaudeCodeAdapter(), [ep], 120000)
        (warning,) = caplog.records
        assert "prompts over 99072 tokens" in warning.getMessage()
        assert "harness_options.claude_code.max_output_tokens" in warning.getMessage()
        caplog.clear()
        check_output_headroom(ClaudeCodeAdapter(max_output_tokens=8192), [ep], 120000)
        assert caplog.records == []
    small = SwarmEndpoint("http://b:8000", "m", max_model_len=16384)
    with pytest.raises(SwarmSetupError, match="max_tokens=32000 per call"):
        check_output_headroom(ClaudeCodeAdapter(), [small], None)
    check_output_headroom(OpenClaudeAdapter(), [small], None)  # per-call budget unknown
    check_output_headroom(
        ClaudeCodeAdapter(), [SwarmEndpoint("http://c:8000", "m")], None
    )


def test_pi_fits_its_output_to_the_context(caplog: pytest.LogCaptureFixture) -> None:
    """Pi lowers each call's max_tokens to the room the prompt leaves in the
    context window it is given (the endpoint's max_model_len), so its
    ceiling (16384 by default) is no fixed request: an 8192-token endpoint
    is usable."""
    import logging

    from exaforge.swarm.harness import PiAdapter
    from exaforge.swarm.placement.local import check_output_headroom

    small = SwarmEndpoint("http://b:8000", "m", max_model_len=8192)
    with caplog.at_level(logging.WARNING):
        check_output_headroom(PiAdapter(), [small], 6000)
        check_output_headroom(PiAdapter(max_output_tokens=65536), [small], None)
    assert caplog.records == []


def test_claude_code_max_tokens_beyond_the_context_stops_the_run(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_endpoint_checks(monkeypatch, {"small": 16384})
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "claude_code",
        "--harness-bin",
        fake_harness,
        "--model",
        "small",
    )
    assert result.exit_code == 2
    assert "max_output_tokens" in " ".join(result.output.split())

    # Lowering max_output_tokens in the bundle fixes it.
    bundle = tmp_path / "toy"
    shutil.copytree(TOY, bundle)
    manifest = yaml.safe_load((bundle / "task.yaml").read_text())
    manifest["harness_options"]["claude_code"] = {"max_output_tokens": 4096}
    (bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(TOY / "items.jsonl"),
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "claude_code",
            "--harness-bin",
            fake_harness,
            "--model",
            "small",
            "--limit",
            "1",
            "--keep-workdirs",
            "--out",
            str(tmp_path / "out2"),
            "--workdir-root",
            str(tmp_path / "work2"),
        ],
    )
    assert result.exit_code == 0, result.output
    (record,) = read_jsonl(tmp_path / "out2" / "results.jsonl")
    workdir = Path(record["attempt_log"][0]["workdir"])
    env = json.loads((workdir / AGENT_CWD / "fake_invocation.json").read_text())["env"]
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"


def test_harness_found_through_a_relative_path_entry(
    tmp_path: Path,
    endpoints_txt: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review follow-up: the preflight found a bare name through a relative
    PATH entry, but attempts searched PATH again from inside their workdir."""
    import os
    import shutil

    launch = tmp_path / "launch"
    (launch / "bin").mkdir(parents=True)
    shutil.copy(fake_harness, launch / "bin" / "fake-oc")
    monkeypatch.chdir(launch)
    monkeypatch.setenv("PATH", f"bin{os.pathsep}{os.environ['PATH']}")
    result = swarm_run(
        tmp_path,
        "--endpoints",
        str(endpoints_txt),
        "--harness",
        "openclaude",
        "--harness-bin",
        "fake-oc",
        "--model",
        "m",
        "--no-preflight",
        "--limit",
        "1",
        "--max-retries",
        "0",
        "--keep-workdirs",
    )
    assert result.exit_code == 0, result.output
    (record,) = read_jsonl(tmp_path / "out" / "results.jsonl")
    assert record["status"] == "ok"  # it used to fail: "could not start 'fake-oc'"


def test_cli_output_files_are_private(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    import os
    import stat

    old = os.umask(0o022)
    try:
        result = swarm_run(
            tmp_path,
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "openclaude",
            "--harness-bin",
            fake_harness,
            "--model",
            "m",
            "--no-preflight",
            "--limit",
            "1",
        )
    finally:
        os.umask(old)
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    names = sorted(p.name for p in out.iterdir())
    assert "monitor.jsonl" in names and any(n.startswith("job-") for n in names)
    for path in out.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


def test_busy_out_dir_is_refused_before_anything_is_written(
    tmp_path: Path, endpoints_txt: Path, fake_harness: str
) -> None:
    import fcntl
    import os

    out = tmp_path / "out"
    out.mkdir()
    fd = os.open(out / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        result = swarm_run(
            tmp_path,
            "--endpoints",
            str(endpoints_txt),
            "--harness",
            "openclaude",
            "--harness-bin",
            fake_harness,
            "--model",
            "m",
            "--no-preflight",
        )
    finally:
        os.close(fd)
    assert result.exit_code == 2
    assert "in use by another run" in " ".join(result.output.split())
    assert sorted(p.name for p in out.iterdir()) == [".lock"]
