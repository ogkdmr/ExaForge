"""Dry-run tests for the multi-node vLLM spike scripts (no GPU, no PBS job).

``DRY_RUN=1`` makes ``scripts/spike_vllm_multinode.pbs`` print the run plan:
the expected endpoint count and, from ``scripts/vllm_node.sh``, one
shell-quoted ``vllm serve`` command per instance.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PBS = REPO / "scripts" / "spike_vllm_multinode.pbs"
NODE = REPO / "scripts" / "vllm_node.sh"
JOBID = "424242.aurora-pbs"
RUN = JOBID.split(".")[0]  # the run directory suffix

GPT_OSS_DIR = (
    "/flare/datasets/model-weights/hub/models--openai--gpt-oss-120b/"
    "snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
)


def _todays_gpt_oss_argv(k: int) -> list[str]:
    """The command vllm_node.sh hard-coded before presets (job 9045850)."""
    return [
        "numactl", "--cpunodebind=0", "--membind=0", "vllm", "serve", GPT_OSS_DIR,
        "--served-model-name", "openai/gpt-oss-120b", "--dtype", "bfloat16",
        "--tensor-parallel-size", "4", "--port", str(8000 + k), "--enforce-eager",
        "--distributed-executor-backend", "mp", "--trust-remote-code",
        "--max-model-len", "131072", "--enable-auto-tool-choice",
        "--tool-call-parser", "openai",
    ]


def _env(**extra: str) -> dict[str, str]:
    # A clean environment: no Lmod BASH_ENV, no stray preset variables.
    return {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), **extra}


def _dry_run(tmp_path: Path, nodes: int, **extra: str) -> subprocess.CompletedProcess:
    nodefile = tmp_path / "nodefile"
    nodefile.write_text("".join(f"x4100c0s{i}b0n0\n" for i in range(nodes)))
    env = _env(DRY_RUN="1", PBS_NODEFILE=str(nodefile), PBS_JOBID=JOBID,
               PBS_O_WORKDIR=str(REPO), **extra)
    return subprocess.run(["bash", str(PBS)], capture_output=True, text=True,
                          env=env, cwd=REPO, timeout=60)


def _header(out: str) -> dict[str, str]:
    """The job script's first dry-run line: nodes=, expect=, out= and so on."""
    return dict(kv.split("=", 1) for kv in out.splitlines()[0].split())


def _instances(out: str) -> dict[int, tuple[dict[str, str], list[str]]]:
    """{k: (instance env, vllm argv)} from the ``inst<k>:`` lines."""
    instances = {}
    for line in out.splitlines():
        m = re.match(r"inst(\d+): (.*)", line)
        if m:
            argv = shlex.split(m.group(2))
            env = dict(a.split("=", 1) for a in argv[:2])
            instances[int(m.group(1))] = (env, argv[2:])
    return instances


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


class TestGptOssDefault:
    def test_matches_todays_launch(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=16)
        assert r.returncode == 0, r.stdout + r.stderr
        header, instances = _header(r.stdout), _instances(r.stdout)
        assert header["nodes"] == "16"
        assert header["expect"] == "48"
        assert header["out"].endswith(f"local_runs/spike_c16_{RUN}")
        assert sorted(instances) == [0, 1, 2]
        masks = ["0,1,2,3", "4,5,6,7", "8,9,10,11"]
        for k, (env, argv) in instances.items():
            cache = f"/tmp/vllm_cache_{k}"
            assert env == {"ZE_AFFINITY_MASK": masks[k], "VLLM_CACHE_ROOT": cache}
            assert _flag(argv, "--port") == str(8000 + k)
            # The same words as before, only --port moved (argparse ignores order).
            assert Counter(argv) == Counter(_todays_gpt_oss_argv(k))
        assert "prewarm: harmony" in r.stdout
        assert "preflight: >= 12 XPU tiles" in r.stdout
        smoke = next(x for x in r.stdout.splitlines() if x.startswith("smoke:"))
        assert smoke.split()[-1] == "openai/gpt-oss-120b"  # no extra smoke flags

    def test_node_launcher_alone(self) -> None:
        r = subprocess.run(["bash", str(NODE), "/nonexistent/out"],
                           env=_env(DRY_RUN="1"), capture_output=True,
                           text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert len(_instances(r.stdout)) == 3

    def test_environment_overrides_preset(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=2, INSTANCES_PER_NODE="2", MODEL_DIR="/lus/x")
        assert r.returncode == 0, r.stdout + r.stderr
        header, instances = _header(r.stdout), _instances(r.stdout)
        assert header["expect"] == "4"
        masks = [env["ZE_AFFINITY_MASK"] for env, _ in instances.values()]
        assert masks == ["0,1,2,3", "4,5,6,7"]
        dirs = {argv[argv.index("serve") + 1] for _, argv in instances.values()}
        assert dirs == {"/lus/x"}

    def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        assert _dry_run(tmp_path, nodes=1).returncode == 0
        assert not (REPO / "local_runs" / f"spike_c16_{RUN}").exists()


class TestBadSettings:
    def test_layout_larger_than_a_node_fails(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=1, INSTANCES_PER_NODE="4")
        assert r.returncode == 1
        assert "FATAL: 4 instances x 4 tiles" in r.stdout

    def test_invalid_values_fail(self, tmp_path: Path) -> None:
        missing = str(tmp_path / "missing.env")
        for bad in ({"TILES_PER_INSTANCE": "0"}, {"NUMA": "socket1"},
                    {"PREWARM": "tiktoken"}, {"ENV_FILE": missing}):
            r = _dry_run(tmp_path, nodes=1, **bad)
            assert r.returncode == 1, bad
            assert "FATAL" in r.stdout + r.stderr, bad
