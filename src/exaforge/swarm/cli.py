"""``exaforge swarm``: run many headless coding agents against vLLM endpoints."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

swarm_app = typer.Typer(
    name="swarm",
    help="Run many headless coding-agent harnesses against vLLM endpoints.",
    no_args_is_help=True,
)
console = Console()

HARNESS_NAMES = ("openclaude", "claude_code", "codex", "pi", "hermes")


@swarm_app.command("run")
def run(
    bundle: Path = typer.Option(
        ..., "--bundle", "-b", help="Task bundle folder (contains task.yaml)."
    ),
    items: Path = typer.Option(
        ..., "--items", "-i", help="JSONL file, one input record per line."
    ),
    endpoints: Path = typer.Option(
        ...,
        "--endpoints",
        "-e",
        help="Aegis endpoints file (host:port per line) or an endpoints YAML.",
    ),
    harness: str = typer.Option(
        ..., "--harness", help="openclaude | claude_code | codex | pi | hermes."
    ),
    concurrency: int = typer.Option(
        8, "-k", "--concurrency", min=1, help="Concurrent agents on this node."
    ),
    out: Path = typer.Option(
        Path("swarm_out"),
        "--out",
        "-o",
        help="Output dir: results.jsonl, quarantine.jsonl, summary.json.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Served model name (default: from the endpoints YAML or GET /v1/models).",
    ),
    placement: str = typer.Option(
        "local",
        "--placement",
        help="local | separate | colocated (only local exists yet).",
    ),
    timeout: float | None = typer.Option(
        None,
        "--timeout",
        help="Per-attempt wall-clock budget, seconds (default: task.yaml).",
    ),
    max_tokens: int | None = typer.Option(
        None, "--max-tokens", help="Per-attempt token budget (default: task.yaml)."
    ),
    max_retries: int | None = typer.Option(
        None,
        "--max-retries",
        help="Retries after a timeout or crash (default: task.yaml).",
    ),
    limit: int = typer.Option(
        0, "--limit", "-n", help="Run at most N pending items (0 = all)."
    ),
    workdir_root: Path | None = typer.Option(
        None,
        "--workdir-root",
        help="Per-agent scratch root (default: node-local temp dir).",
    ),
    keep_workdirs: bool = typer.Option(
        False, "--keep-workdirs", help="Keep per-attempt workdirs."
    ),
    harness_bin: str | None = typer.Option(
        None, "--harness-bin", help="Harness executable (default: looked up on PATH)."
    ),
    env_passthrough: list[str] | None = typer.Option(
        None,
        "--env-passthrough",
        help="Also pass this environment variable to every agent (repeatable). "
        "Agents otherwise get only PATH, locale, TZ, TERM, TMPDIR, user and proxy "
        "variables.",
    ),
    force_resume: bool = typer.Option(
        False,
        "--force-resume",
        help="Reuse --out's completed items even if it holds another job's results "
        "(see run_manifest.json: bundle, items, harness executable, model, timeout, "
        "token budget, passthrough values).",
    ),
    preflight: bool = typer.Option(
        True,
        "--preflight/--no-preflight",
        help="Check GET /health (and find the model) on every endpoint first.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run one agent per input record on this node (placement: local)."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if harness not in HARNESS_NAMES:
        choices = ", ".join(HARNESS_NAMES)
        console.print(
            f"[red]Unknown harness {harness!r}; choose one of {choices}[/red]"
        )
        raise typer.Exit(2)

    from pydantic import ValidationError

    from exaforge.swarm.job import SwarmJob
    from exaforge.swarm.outdir import OutputDirError
    from exaforge.swarm.placement import SwarmSetupError, get_placement

    try:
        job = SwarmJob.model_validate(
            {
                "bundle": bundle,
                "items": items,
                "endpoints": endpoints,
                "harness": harness,
                "harness_bin": harness_bin,
                "model": model,
                "placement": placement,
                "concurrency": concurrency,
                "out_dir": out,
                "workdir_root": workdir_root,
                "timeout_s": timeout,
                "max_tokens": max_tokens,
                "max_retries": max_retries,
                "limit": limit,
                "keep_workdirs": keep_workdirs,
                "preflight": preflight,
                "env_passthrough": env_passthrough or [],
                "force_resume": force_resume,
            }
        )
    except ValidationError as exc:
        console.print(f"[red]Invalid arguments:[/red] {exc}")
        raise typer.Exit(2) from None

    try:
        summary = get_placement(job.placement).run(job)
    except (
        SwarmSetupError,
        OutputDirError,
        PermissionError,
        NotImplementedError,
    ) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from None
    except (KeyboardInterrupt, asyncio.CancelledError):
        console.print(
            f"[yellow]Interrupted. Finished items are in {out}; re-run the same "
            "command to resume.[/yellow]"
        )
        raise typer.Exit(130) from None
    _print_summary(summary)


def _print_summary(summary: dict[str, Any]) -> None:
    table = Table(title=f"Swarm run {summary['run_id']}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("items to do", str(summary["items_to_do"]))
    for status, count in sorted(summary["status_counts"].items()):
        table.add_row(f"  {status}", str(count))
    for reason, count in sorted(summary["skipped"].items()):
        table.add_row(f"skipped: {reason}", str(count))
    table.add_row("attempts", str(summary["attempts"]))
    times = summary["task_time_s"]
    table.add_row("task time p50 / p95 (s)", f"{times['p50']} / {times['p95']}")
    table.add_row("wall time (s)", str(summary["duration_s"]))
    table.add_row("output", summary["out_dir"])
    console.print(table)
