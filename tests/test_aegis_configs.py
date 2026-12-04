"""Checks for the Ergo Aegis configs (fields of Aegis >= 2dd157e, the pyproject pin)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs" / "aegis_configs"
PRESET = REPO / "scripts" / "presets" / "ergo.env"

# Flags Aegis derives from model fields; repeating them in extra_vllm_args
# would pass them twice.
FROM_FIELDS = {
    "--served-model-name", "--tensor-parallel-size", "--pipeline-parallel-size",
    "--port", "--dtype", "--enforce-eager", "--trust-remote-code",
}


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text())


def _flags(args: list[str]) -> dict[str, str | bool]:
    """{"--flag": value, or True for a switch} from a vLLM argument list."""
    flags: dict[str, str | bool] = {}
    for i, arg in enumerate(args):
        if arg.startswith("--"):
            nxt = args[i + 1] if i + 1 < len(args) else "--"
            flags[arg] = True if nxt.startswith("--") else nxt
    return flags


class TestErgoConfig:
    def test_job_settings(self) -> None:
        cfg = _load("ergo.yaml")
        assert cfg["frameworks_module"] == "frameworks/2026.1.0"
        assert "conda_env" not in cfg
        assert cfg["queue"] == "debug"
        assert cfg["startup_timeout"] == 1800
        assert "hf_token" not in cfg

    def test_staged_over_both_tmpfs_mounts(self) -> None:
        # 626 GB does not fit one 504G tmpfs; the default stage_dirs is [/tmp].
        cfg = _load("ergo.yaml")
        assert cfg["stage_dirs"] == ["/tmp", "/dev/shm"]
        assert cfg["ram_headroom_gb"] == 200
        assert cfg["stage_streams"] == 8   # 16 exhausted the NICs (job 9159963)

    def test_one_twelve_tile_instance(self) -> None:
        (m,) = _load("ergo.yaml")["models"]
        assert m["model"] == "ergo"
        assert m["instances"] == 1
        assert m["tensor_parallel_size"] * m["pipeline_parallel_size"] == 12
        assert m["tensor_parallel_size"] == 4  # 64 query / 8 KV heads: not 12
        assert m["model_source"] == "/lus/flare/projects/ModCon/ogokdemir/models/Ergo"
        assert m["startup_timeout"] == 1800
        assert m["dtype"] is None
        assert m["trust_remote_code"] is False
        assert m["enforce_eager"] is True
        assert m["numa"] == "none"
        assert m["prewarm"] == []

    def test_plugin_environment(self) -> None:
        env = _load("ergo.yaml")["models"][0]["env"]
        assert all(isinstance(v, str) for v in env.values())
        assert env["PYTHONPATH"].endswith("/plugin")
        assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        assert env["TORCH_COMPILE_DISABLE"] == "1"
        assert env["CCL_PROCESS_LAUNCHER"] == "None"

    def test_serve_flags(self) -> None:
        args = _load("ergo.yaml")["models"][0]["extra_vllm_args"]
        assert all(isinstance(a, str) for a in args)
        flags = _flags(args)
        assert flags == {
            "--max-model-len": "65536",
            "--max-num-seqs": "64",
            "--max-num-batched-tokens": "2048",
            "--gpu-memory-utilization": "0.95",
            "--enable-auto-tool-choice": True,
            "--tool-call-parser": "ergo",
            "--reasoning-parser": "ergo",
        }
        assert not FROM_FIELDS & set(flags)

    def test_sixteen_node_variant_differs_only_in_size(self) -> None:
        one, sixteen = _load("ergo.yaml"), _load("ergo_16.yaml")
        assert sixteen["queue"] == "debug-scaling"
        assert sixteen["models"][0]["instances"] == 16
        sixteen["queue"] = one["queue"]
        sixteen["models"][0]["instances"] = one["models"][0]["instances"]
        assert sixteen == one

    def test_same_server_as_the_spike_preset(self) -> None:
        out = subprocess.run(
            ["bash", "-c", f'source "{PRESET}"; echo "$MODEL_DIR"; echo "$VLLM_ARGS"'],
            capture_output=True, text=True, timeout=30,
            env={"PATH": os.environ["PATH"]},
        ).stdout.splitlines()
        model_dir, preset = out[0], _flags(out[1].split())
        m = _load("ergo.yaml")["models"][0]
        assert model_dir == m["model_source"]
        assert preset["--tensor-parallel-size"] == str(m["tensor_parallel_size"])
        assert preset["--pipeline-parallel-size"] == str(m["pipeline_parallel_size"])
        assert ("--enforce-eager" in preset) == m["enforce_eager"]
        for flag, value in _flags(m["extra_vllm_args"]).items():
            assert preset[flag] == value, flag
