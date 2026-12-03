"""Dry-run tests for the multi-node vLLM spike scripts (no GPU, no PBS job).

``DRY_RUN=1`` makes ``scripts/spike_vllm_multinode.pbs`` print the run plan:
the expected endpoint count and, from ``scripts/vllm_node.sh``, one
shell-quoted ``vllm serve`` command per instance.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PBS = REPO / "scripts" / "spike_vllm_multinode.pbs"
NODE = REPO / "scripts" / "vllm_node.sh"
ERGO = REPO / "scripts" / "presets" / "ergo.env"
JOBID = "424242.aurora-pbs"
RUN = JOBID.split(".")[0]  # the run directory suffix
ERGO_DIR = "/lus/flare/projects/ModCon/ogokdemir/models/Ergo"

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

    def test_vllm_args_may_span_lines(self, tmp_path: Path) -> None:
        args = "--tensor-parallel-size 4\n--enforce-eager\n  --max-model-len 8192"
        r = _dry_run(tmp_path, nodes=1, VLLM_ARGS=args)
        assert r.returncode == 0, r.stdout + r.stderr
        _, argv = _instances(r.stdout)[0]
        assert argv[-5:] == ["--tensor-parallel-size", "4", "--enforce-eager",
                             "--max-model-len", "8192"]

    def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        assert _dry_run(tmp_path, nodes=1).returncode == 0
        assert not (REPO / "local_runs" / f"spike_c16_{RUN}").exists()


class TestErgoPreset:
    def test_one_twelve_tile_instance_per_node(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=1, ENV_FILE=str(ERGO))
        assert r.returncode == 0, r.stdout + r.stderr
        header, instances = _header(r.stdout), _instances(r.stdout)
        assert header["expect"] == "1"
        assert header["out"].endswith(f"local_runs/spike_ergo_{RUN}")
        assert list(instances) == [0]
        env, argv = instances[0]
        assert env["ZE_AFFINITY_MASK"] == ",".join(str(t) for t in range(12))
        assert argv[:3] == ["vllm", "serve", ERGO_DIR]  # no numactl
        expected = {
            "--served-model-name": "ergo", "--port": "8000",
            "--tensor-parallel-size": "4", "--pipeline-parallel-size": "3",
            "--distributed-executor-backend": "mp", "--max-model-len": "65536",
            "--max-num-seqs": "64", "--max-num-batched-tokens": "2048",
            "--gpu-memory-utilization": "0.95", "--tool-call-parser": "ergo",
            "--reasoning-parser": "ergo",
        }
        assert {k: _flag(argv, k) for k in expected} == expected
        assert "--enforce-eager" in argv and "--enable-auto-tool-choice" in argv
        for absent in ("--dtype", "--trust-remote-code", "--compilation-config"):
            assert absent not in argv
        assert "prewarm: none" in r.stdout
        assert "preflight: >= 12 XPU tiles" in r.stdout
        smoke = next(x for x in r.stdout.splitlines() if x.startswith("smoke:"))
        assert smoke.endswith("ergo --expect-reasoning")

    def test_sixteen_nodes_expect_sixteen(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=16, ENV_FILE=str(ERGO))
        assert r.returncode == 0, r.stdout + r.stderr
        assert _header(r.stdout)["expect"] == "16"

    def test_xpu_graphs(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=1, ENV_FILE=str(ERGO), ERGO_GRAPHS="1")
        assert r.returncode == 0, r.stdout + r.stderr
        _, argv = _instances(r.stdout)[0]
        assert "--enforce-eager" not in argv
        assert json.loads(_flag(argv, "--compilation-config")) == {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64],
        }

    def test_server_environment(self) -> None:
        def sourced(**extra: str) -> list[str]:
            cmd = (f"source {shlex.quote(str(ERGO))}; echo \"$PYTHONPATH|"
                   '$TORCH_COMPILE_DISABLE|${VLLM_XPU_ENABLE_XPU_GRAPH-unset}"')
            r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                               env=_env(**extra), timeout=30)
            return r.stdout.strip().split("|")

        assert sourced() == ["/home/ogokdemir/ergo/plugin", "1", "unset"]
        override = sourced(ERGO_PLUGIN="/p/plugin", PYTHONPATH="/a")
        assert override == ["/p/plugin:/a", "1", "unset"]
        assert sourced(ERGO_GRAPHS="1")[2] == "1"


class TestBadSettings:
    def test_layout_larger_than_a_node_fails(self, tmp_path: Path) -> None:
        r = _dry_run(tmp_path, nodes=1, INSTANCES_PER_NODE="4")
        assert r.returncode == 1
        assert "FATAL: 4 instances x 4 tiles" in r.stdout

    def test_tiles_must_match_parallel_layout(self, tmp_path: Path) -> None:
        ergo = str(ERGO)
        for bad in ({"TILES_PER_INSTANCE": "2"},  # gpt-oss is TP=4
                    {"INSTANCES_PER_NODE": "2", "TILES_PER_INSTANCE": "6"},
                    {"ENV_FILE": ergo, "TILES_PER_INSTANCE": "8"},  # TP=4 x PP=3
                    {"VLLM_ARGS": "--enforce-eager"},  # TP=1 on 4 tiles
                    {"VLLM_ARGS": "-tp x"}):
            r = _dry_run(tmp_path, nodes=1, **bad)
            assert r.returncode == 1, bad
            assert "FATAL: VLLM_ARGS" in r.stdout, bad
        for good in ({"VLLM_ARGS": "-tp 2 --pipeline_parallel_size=2"},
                     {"VLLM_ARGS": "--tensor-parallel-size=4 -dp 2",
                      "INSTANCES_PER_NODE": "1", "TILES_PER_INSTANCE": "8"},
                     {"VLLM_ARGS": "--enforce-eager", "TILES_PER_INSTANCE": "1"}):
            r = _dry_run(tmp_path, nodes=1, **good)
            assert r.returncode == 0, (good, r.stdout + r.stderr)

    def test_port_range_must_fit(self, tmp_path: Path) -> None:
        # gpt-oss: 3 instances, so ports PORT_START .. PORT_START+2.
        for bad in ("abc", "0", "08000", "65534", "123456", "80 00"):
            r = _dry_run(tmp_path, nodes=1, PORT_START=bad)
            assert r.returncode == 1, bad
            assert "FATAL: PORT_START" in r.stdout, bad
        r = _dry_run(tmp_path, nodes=1, PORT_START="65533")
        assert r.returncode == 0, r.stdout + r.stderr
        ports = [_flag(argv, "--port") for _, argv in _instances(r.stdout).values()]
        assert ports == ["65533", "65534", "65535"]

    def test_invalid_values_fail(self, tmp_path: Path) -> None:
        missing = str(tmp_path / "missing.env")
        for bad in ({"TILES_PER_INSTANCE": "0"}, {"NUMA": "socket1"},
                    {"PREWARM": "tiktoken"}, {"ENV_FILE": missing}):
            r = _dry_run(tmp_path, nodes=1, **bad)
            assert r.returncode == 1, bad
            assert "FATAL" in r.stdout + r.stderr, bad
