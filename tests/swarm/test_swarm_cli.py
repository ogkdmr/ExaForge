"""``exaforge swarm run`` wiring, end to end with the fake harness on the
shipped toy example (no endpoint is contacted: preflight is off or faked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from exaforge.cli import app
from exaforge.swarm.scheduler import SwarmEndpoint
from tests.swarm.helpers import marked_processes, read_jsonl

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


@pytest.mark.parametrize("harness", ["openclaude", "claude_code", "codex"])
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
    env = json.loads((workdir / "fake_invocation.json").read_text())["env"]
    assert env["NCBI_API_KEY"] == "wanted"
    assert "HF_TOKEN" not in env and "hf-secret" not in env.values()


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
    result = swarm_run(tmp_path, "--endpoints", str(endpoints_txt), "--harness", "pi")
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
    assert "not found on PATH" in result.output and "unverified" in result.output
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

    async def discover(url: str, timeout: float = 10.0) -> str:
        return "discovered-model"

    monkeypatch.setattr(local, "probe_health", probe)
    monkeypatch.setattr(local, "discover_model", discover)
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
