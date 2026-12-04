"""Resuming an output directory only for the same job (review follow-up:
completed IDs were reused across jobs with no identity check)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from exaforge.cli import app
from tests.swarm.helpers import read_jsonl

TOY = Path(__file__).resolve().parents[2] / "examples" / "toy_echo"
cli = CliRunner()


@pytest.fixture()
def job(tmp_path: Path, fake_harness: str):
    bundle = tmp_path / "bundle"
    shutil.copytree(TOY, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    items = tmp_path / "items.jsonl"
    items.write_text((TOY / "items.jsonl").read_text())
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("node1.hsn.example:8000\n")

    def run(*extra: str, harness: str = "openclaude", model: str = "m"):
        return cli.invoke(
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
                "--model",
                model,
                "--harness-bin",
                fake_harness,
                "--no-preflight",
                "--limit",
                "2",
                "--out",
                str(tmp_path / "out"),
                "--workdir-root",
                str(tmp_path / "work"),
                *extra,
            ],
        )

    run.bundle, run.items, run.endpoints, run.out = (
        bundle,
        items,
        endpoints,
        tmp_path / "out",
    )
    return run


def text(result) -> str:
    return " ".join(result.output.split())


def result_ids(out: Path) -> list[str]:
    return [r["id"] for r in read_jsonl(out / "results.jsonl")]


def test_same_job_resumes(job) -> None:
    assert job().exit_code == 0
    again = job()  # --limit 2: the next two pending items
    assert again.exit_code == 0, again.output
    ids = result_ids(job.out)
    assert len(ids) == len(set(ids)) == 4  # done IDs were skipped, not redone
    manifest = json.loads((job.out / "run_manifest.json").read_text())
    assert manifest["harness"] == "openclaude" and manifest["model"] == ["m"]
    assert manifest["endpoints"] == ["http://node1.hsn.example:8000"]


@pytest.mark.parametrize("change", ["bundle", "items", "harness", "model"])
def test_a_different_job_is_refused(job, change: str) -> None:
    assert job().exit_code == 0
    kwargs = {}
    if change == "bundle":
        with open(job.bundle / "prompt.md", "a") as fh:
            fh.write("\nAlso say hello.\n")
    elif change == "items":
        with open(job.items, "a") as fh:
            fh.write('{"id": "toy-009", "word": "extra"}\n')
    elif change == "harness":
        kwargs["harness"] = "claude_code"
    else:
        kwargs["model"] = "other-model"
    result = job(**kwargs)
    assert result.exit_code == 2, result.output
    assert "different job" in text(result) and "--force-resume" in text(result)
    assert sorted(result_ids(job.out)) == ["toy-001", "toy-002"]  # nothing mixed in

    forced = job("--force-resume", **kwargs)
    assert forced.exit_code == 0, forced.output
    ids = result_ids(job.out)
    assert sorted(ids[:2]) == ["toy-001", "toy-002"] and len(ids) == len(set(ids)) == 4


def test_new_endpoints_still_resume(job) -> None:
    assert job().exit_code == 0
    job.endpoints.write_text("node7.hsn.example:8000\n")  # a new allocation
    assert job().exit_code == 0
    manifest = json.loads((job.out / "run_manifest.json").read_text())
    assert manifest["endpoints"] == ["http://node7.hsn.example:8000"]


def test_results_without_a_manifest_are_refused(job) -> None:
    job.out.mkdir()
    (job.out / "results.jsonl").write_text('{"id": "toy-001", "status": "ok"}\n')
    result = job()
    assert result.exit_code == 2 and "no run_manifest.json" in text(result)
    assert job("--force-resume").exit_code == 0


def test_bundle_hash(tmp_path: Path) -> None:
    from exaforge.swarm.outdir import bundle_sha256

    b = tmp_path / "b"
    b.mkdir()
    (b / "task.yaml").write_text("name: t\n")
    (b / "prompt.md").write_text("hi")
    first = bundle_sha256(b)
    (b / "__pycache__").mkdir()
    (b / "__pycache__" / "task.cpython-312.pyc").write_bytes(b"junk")
    assert bundle_sha256(b) == first
    (b / "prompt.md").write_text("hello")
    assert bundle_sha256(b) != first
    outside = tmp_path / "template.md"
    outside.write_text("x")
    assert bundle_sha256(b, [outside]) != bundle_sha256(b)


@pytest.mark.parametrize("flag", ["--out", "--workdir-root"])
def test_out_or_scratch_inside_the_bundle_is_refused(
    tmp_path: Path, fake_harness: str, flag: str
) -> None:
    """Review follow-up: an output or scratch dir inside the bundle was left
    out of the hash, together with any task file kept there (here the
    prompt itself), so changing it reused old results."""
    bundle = tmp_path / "bundle"
    shutil.copytree(TOY, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    inside = bundle / "out"
    inside.mkdir()
    (bundle / "prompt.md").rename(inside / "prompt.md")
    manifest = (
        (bundle / "task.yaml")
        .read_text()
        .replace("template: prompt.md", "template: out/prompt.md")
    )
    (bundle / "task.yaml").write_text(manifest)
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("node1:8000\n")
    paths = {"--out": str(tmp_path / "out"), "--workdir-root": str(tmp_path / "work")}
    paths[flag] = str(inside)
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(bundle / "items.jsonl"),
            "--endpoints",
            str(endpoints),
            "--harness",
            "openclaude",
            "--model",
            "m",
            "--harness-bin",
            fake_harness,
            "--no-preflight",
            "--limit",
            "1",
            "--out",
            paths["--out"],
            "--workdir-root",
            paths["--workdir-root"],
        ],
    )
    assert result.exit_code == 2, result.output
    assert f"{flag} must lie outside the bundle directory" in text(result)


@pytest.mark.parametrize("flag", ["--out", "--workdir-root"])
@pytest.mark.parametrize("where", ["equal", "ancestor"])
def test_out_or_scratch_containing_the_bundle_is_refused(
    tmp_path: Path, fake_harness: str, flag: str, where: str
) -> None:
    """Review follow-up: such a directory is left out of the bundle hash, so
    every bundle file was skipped and task changes went unnoticed."""
    bundle = tmp_path / "proj" / "bundle"
    shutil.copytree(TOY, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("node1:8000\n")
    paths = {"--out": str(tmp_path / "out"), "--workdir-root": str(tmp_path / "work")}
    paths[flag] = str(bundle if where == "equal" else bundle.parent)
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(bundle / "items.jsonl"),
            "--endpoints",
            str(endpoints),
            "--harness",
            "openclaude",
            "--model",
            "m",
            "--harness-bin",
            fake_harness,
            "--no-preflight",
            "--limit",
            "1",
            "--out",
            paths["--out"],
            "--workdir-root",
            paths["--workdir-root"],
        ],
    )
    assert result.exit_code == 2, result.output
    assert f"{flag} must lie outside the bundle directory" in text(result)


def test_manifest_and_summary_stay_readable_under_umask_0777(
    job, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review follow-up: atomic_write's temp file took the umask, so under
    0777 the manifest landed as 0000 and the next resume could not read it."""
    import os
    import stat
    import sys

    # Python's own bytecode cache would land as a 0000 directory in the bundle.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    old = os.umask(0o777)
    try:
        first = job()
        again = job()  # a resume: reads run_manifest.json
    finally:
        os.umask(old)
    assert first.exit_code == 0, first.output
    assert again.exit_code == 0, again.output
    for name in ("run_manifest.json", "summary.json"):
        assert stat.S_IMODE((job.out / name).stat().st_mode) == 0o600, name


@pytest.mark.parametrize(
    "extra, field",
    [
        (("--max-tokens", "1000"), "max_tokens"),
        (("--timeout", "99"), "timeout_s"),
        (("--env-passthrough", "NCBI_API_KEY"), "env_passthrough"),
    ],
    ids=["max-tokens", "timeout", "env-passthrough"],
)
def test_a_different_run_configuration_is_refused(
    job, extra: tuple[str, str], field: str
) -> None:
    """Review follow-up: settings that change how agents run or how their
    answers are judged were not part of the identity."""
    assert job().exit_code == 0
    result = job(*extra)
    assert result.exit_code == 2, result.output
    assert "different job" in text(result) and field in text(result)


def test_a_different_harness_binary_is_refused(
    job, fake_harness: str, tmp_path: Path
) -> None:
    other = tmp_path / "other-install" / "fake-harness"
    other.parent.mkdir()
    shutil.copy(fake_harness, other)
    assert job().exit_code == 0
    result = job("--harness-bin", str(other))  # the last --harness-bin wins
    assert result.exit_code == 2 and "harness_binary" in text(result)


def test_a_new_harness_version_is_recorded_and_warned_not_refused(
    job, fake_harness: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A harness that updates itself (Claude Code does) must not block a
    resume: the new version is recorded and warned about.  A different
    executable is still refused (test_a_different_harness_binary_is_refused)."""
    version = tmp_path / "version.txt"
    version.write_text("1.0")
    launcher = tmp_path / "bin" / "versioned-harness"
    launcher.parent.mkdir()
    launcher.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "fake-harness $(cat '
        f'{version})"; exit 0; fi\nexec "{fake_harness}" "$@"\n'
    )
    launcher.chmod(0o755)
    assert job("--harness-bin", str(launcher)).exit_code == 0
    version.write_text("2.0")  # upgraded in place
    result = job("--harness-bin", str(launcher))
    assert result.exit_code == 0, result.output
    assert "harness version changed" in caplog.text
    assert "fake-harness 1.0" in caplog.text and "fake-harness 2.0" in caplog.text
    manifest = json.loads((job.out / "run_manifest.json").read_text())
    assert manifest["harness_version"] == "fake-harness 2.0"
    assert [h["harness_version"] for h in manifest["history"]] == [
        "fake-harness 1.0",
        "fake-harness 2.0",
    ]
    assert manifest["forced"] is False  # not a different job


@pytest.mark.parametrize(
    "harness, options",
    [
        ("codex", {"sandbox": "danger-full-access", "network_access": False}),
        ("pi", {"max_output_tokens": 4096}),
        ("pi", {"api": "openai-responses"}),
        ("hermes", {"max_output_tokens": 8192, "max_turns": 5}),
        ("hermes", {"max_output_tokens": 8192, "context_length": 32768}),
        ("hermes", {"max_output_tokens": 8192, "allow_broader_toolsets": True}),
    ],
)
def test_harness_options_are_part_of_the_job(
    job, harness: str, options: dict[str, object]
) -> None:
    """The adapters' options (harness_options in task.yaml) change what an
    agent may do and how it runs; the bundle hash covers them."""
    assert job(harness=harness).exit_code == 0
    manifest = yaml.safe_load((job.bundle / "task.yaml").read_text())
    manifest["harness_options"][harness] = options
    (job.bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    result = job(harness=harness)
    assert result.exit_code == 2, result.output
    assert "different job" in text(result) and "bundle_sha256" in text(result)


def test_scheduling_settings_do_not_change_the_job(job) -> None:
    assert job().exit_code == 0
    again = job("-k", "2", "--max-retries", "3")
    assert again.exit_code == 0, again.output


def test_a_symlinked_directory_in_the_bundle_is_refused(
    tmp_path: Path, fake_harness: str
) -> None:
    """Review follow-up: rglob does not enter directory symlinks, so task
    code loaded through one (entry_point impl.task:...) was missing from
    the bundle hash."""
    bundle = tmp_path / "bundle"
    shutil.copytree(TOY, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    elsewhere = tmp_path / "elsewhere" / "impl"
    elsewhere.mkdir(parents=True)
    (bundle / "task.py").rename(elsewhere / "task.py")
    (bundle / "impl").symlink_to(elsewhere, target_is_directory=True)
    manifest = (bundle / "task.yaml").read_text()
    (bundle / "task.yaml").write_text(
        manifest.replace(
            "entry_point: task:ToyEchoTask", "entry_point: impl.task:ToyEchoTask"
        )
    )
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("node1:8000\n")
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(bundle / "items.jsonl"),
            "--endpoints",
            str(endpoints),
            "--harness",
            "openclaude",
            "--model",
            "m",
            "--harness-bin",
            fake_harness,
            "--no-preflight",
            "--limit",
            "1",
            "--out",
            str(tmp_path / "out"),
            "--workdir-root",
            str(tmp_path / "work"),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "symlinked directory" in text(result) and "impl" in text(result)


def test_bundle_hash_refuses_symlinked_directories(tmp_path: Path) -> None:
    from exaforge.swarm.outdir import bundle_sha256

    b = tmp_path / "b"
    b.mkdir()
    (b / "task.yaml").write_text("name: t\n")
    (tmp_path / "lib").mkdir()
    (b / "lib").symlink_to(tmp_path / "lib", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked directory"):
        bundle_sha256(b)


def test_a_forced_resume_keeps_the_history(job) -> None:
    """Review follow-up: forcing B onto A's directory replaced A's manifest,
    and a later plain resume of B reset forced, hiding that A's results are
    still there."""
    from exaforge.swarm.outdir import file_sha256

    assert job().exit_code == 0  # job A
    items_a = file_sha256(job.items)
    with open(job.items, "a") as fh:
        fh.write('{"id": "toy-009", "word": "extra"}\n')
    items_b = file_sha256(job.items)
    assert job("--force-resume").exit_code == 0  # B, mixed into A's directory
    assert job().exit_code == 0  # B again, no force needed
    manifest = json.loads((job.out / "run_manifest.json").read_text())
    assert manifest["items_sha256"] == items_b  # resumes compare against B
    assert manifest["forced"] is True  # sticky: the directory stays mixed
    history = manifest["history"]
    assert [h["items_sha256"] for h in history] == [items_a, items_b]
    assert [h["forced"] for h in history] == [False, True]
    assert all(h["recorded_at"] for h in history)


def test_a_default_scratch_root_inside_the_bundle_is_refused(
    tmp_path: Path, fake_harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review follow-up: with TMPDIR inside the bundle the default scratch
    root was not checked, so scratch files changed the bundle hash."""
    import tempfile

    bundle = tmp_path / "bundle"
    shutil.copytree(TOY, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    (bundle / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(bundle / "tmp"))
    endpoints = tmp_path / "endpoints.txt"
    endpoints.write_text("node1:8000\n")
    result = cli.invoke(
        app,
        [
            "swarm",
            "run",
            "--bundle",
            str(bundle),
            "--items",
            str(bundle / "items.jsonl"),
            "--endpoints",
            str(endpoints),
            "--harness",
            "openclaude",
            "--model",
            "m",
            "--harness-bin",
            fake_harness,
            "--no-preflight",
            "--limit",
            "1",
            "--out",
            str(tmp_path / "out"),  # no --workdir-root: the default applies
        ],
    )
    assert result.exit_code == 2, result.output
    assert "default scratch root" in text(result) and "outside the bundle" in text(
        result
    )


def test_a_changed_passthrough_value_is_refused(
    job, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review follow-up: the identity held only passthrough names, so a
    changed value (an API key for another account, say) reused results."""
    flags = ("--env-passthrough", "NCBI_API_KEY")
    monkeypatch.setenv("NCBI_API_KEY", "first-secret-value")
    assert job(*flags).exit_code == 0
    monkeypatch.setenv("NCBI_API_KEY", "second-secret-value")
    result = job(*flags)
    assert result.exit_code == 2 and "env_passthrough" in text(result)
    monkeypatch.setenv("NCBI_API_KEY", "first-secret-value")
    assert job(*flags).exit_code == 0  # the same value resumes
    for path in job.out.iterdir():  # values are fingerprinted, never stored
        if path.is_file():
            content = path.read_bytes()
            assert b"first-secret-value" not in content, path.name
            assert b"second-secret-value" not in content, path.name


def test_setting_a_passthrough_variable_that_was_unset_is_refused(
    job, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags = ("--env-passthrough", "NCBI_API_KEY")
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    assert job(*flags).exit_code == 0
    monkeypatch.setenv("NCBI_API_KEY", "now-set")
    result = job(*flags)
    assert result.exit_code == 2 and "env_passthrough" in text(result)


def test_the_fingerprint_key_is_private_and_stable(
    job, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    monkeypatch.setenv("NCBI_API_KEY", "v")
    assert job("--env-passthrough", "NCBI_API_KEY").exit_code == 0
    key_file = job.out / ".identity_key"
    first = key_file.read_bytes()
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600 and len(first.strip()) == 64
    assert job("--env-passthrough", "NCBI_API_KEY").exit_code == 0
    assert key_file.read_bytes() == first
    manifest = json.loads((job.out / "run_manifest.json").read_text())
    (fingerprint,) = manifest["env_passthrough"].values()
    assert fingerprint.startswith("hmac-sha256:")


def test_output_dir_key_and_fingerprints(tmp_path: Path) -> None:
    from exaforge.swarm.outdir import fingerprint, output_dir_key

    key = output_dir_key(tmp_path)
    assert len(key) == 32 and output_dir_key(tmp_path) == key  # made once, then reused
    assert fingerprint(key, "a") != fingerprint(key, "b")
    assert fingerprint(key, None) is None and fingerprint(key, "") is not None
    other = tmp_path / "other"
    other.mkdir()
    assert fingerprint(output_dir_key(other), "a") != fingerprint(key, "a")  # per dir
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
