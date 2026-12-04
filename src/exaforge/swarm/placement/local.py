"""Placement ``local``: one agent runner on this node (Phase 1)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import ValidationError

from exaforge.config import MonitorConfig
from exaforge.monitor import Monitor
from exaforge.swarm.endpoints import fetch_served_models, load_endpoints, probe_health
from exaforge.swarm.harness import HarnessAdapter, get_harness
from exaforge.swarm.job import SwarmJob
from exaforge.swarm.outdir import (
    OutputDirLock,
    bundle_sha256,
    check_resume,
    file_sha256,
    fingerprint,
    output_dir_key,
)
from exaforge.swarm.placement.base import Placement, SwarmSetupError
from exaforge.swarm.private import private_dir, private_open
from exaforge.swarm.runner import (
    QUARANTINE_FILE,
    RESULTS_FILE,
    AgentRunner,
    RunnerConfig,
    default_scratch_root,
    read_items,
)
from exaforge.swarm.scheduler import Scheduler, SwarmEndpoint, VLLMMetricsSource
from exaforge.swarm.task import SwarmTask, load_bundle, resolve_bundle_path

logger = logging.getLogger(__name__)

T = TypeVar("T")


class LocalPlacement(Placement):
    name = "local"

    def run(self, job: SwarmJob) -> dict[str, Any]:
        runner = prepare_runner(job)
        private_open(Path(job.out_dir) / "monitor.jsonl", "a").close()  # 0600
        monitor = Monitor(
            MonitorConfig(
                enable_rich=False, log_file=Path(job.out_dir) / "monitor.jsonl"
            ),
            endpoint_urls=[ep.url for ep in runner.scheduler.endpoints],
        )
        runner.on_progress = monitor.on_progress
        runner.on_failure = monitor.record_failure
        try:
            return run_until_signalled(runner.run(read_items(job.items)))
        finally:
            monitor.close()


def prepare_runner(job: SwarmJob) -> AgentRunner:
    """Load the bundle, check the harness and the endpoints, and build the
    runner.  Every problem found here is a :class:`SwarmSetupError`."""
    try:
        task = load_bundle(job.bundle)
    except (OSError, ValueError, TypeError, ImportError, ValidationError) as exc:
        raise SwarmSetupError(f"Cannot load task bundle {job.bundle}: {exc}") from None
    check_layout(job, task.bundle_dir)

    options = task.manifest.harness_options.get(job.harness, {})
    try:
        harness = get_harness(job.harness, job.harness_bin, **options)
    except (ValueError, TypeError) as exc:
        raise SwarmSetupError(str(exc)) from None
    report = harness.healthcheck()
    if not report.ok:
        raise SwarmSetupError(report.message)
    # Run exactly the executable the check found, by absolute path: agents
    # start inside their workdirs, where a relative PATH entry resolves
    # differently or not at all.
    if report.binary:
        harness.binary = os.path.abspath(report.binary)
    logger.info("harness: %s", report.message)
    try:
        tool_warnings = harness.check_tools(task.manifest.agent.tools)
    except ValueError as exc:
        raise SwarmSetupError(str(exc)) from None
    for warning in tool_warnings:
        logger.warning(warning)

    if not Path(job.items).is_file():
        raise SwarmSetupError(f"Items file not found: {job.items}")

    try:
        endpoint_set = load_endpoints(job.endpoints, model=job.model)
    except (OSError, ValueError, ValidationError) as exc:
        raise SwarmSetupError(f"Cannot load endpoints {job.endpoints}: {exc}") from None
    endpoints = endpoint_set.endpoints
    if job.preflight:
        asyncio.run(preflight(endpoints))
    endpoints = [ep for ep in endpoints if ep.healthy]
    unknown = [ep.url for ep in endpoints if not ep.model]
    if unknown:
        raise SwarmSetupError(
            f"Served model name unknown for {unknown}: pass --model or set `model:` "
            "in an endpoints YAML"
        )
    fill_max_context(endpoints)

    config = job.runner_config(task.manifest)
    check_output_headroom(harness, endpoints, config.expected_context_tokens)
    for ep in endpoints:
        if ep.capacity is not None:
            logger.info(
                "%s: KV budget %.1f GiB -> %d agent(s) at %s tokens of context",
                ep.url,
                ep.capacity.budget_bytes / 2**30,
                ep.capacity.max_agents(config.expected_context_tokens),
                config.expected_context_tokens or ep.capacity.max_context_tokens,
            )
    metrics = endpoint_set.metrics
    scheduler = Scheduler(
        endpoints,
        metrics=VLLMMetricsSource() if metrics.enabled else None,
        metrics_interval_s=metrics.interval_s,
        max_kv_usage=metrics.max_kv_usage,
    )
    out = Path(job.out_dir)
    private_dir(out)
    OutputDirLock(out).check_free()  # fail before writing anything
    try:
        identity = job_identity(
            job,
            task,
            endpoints,
            harness=harness,
            harness_version=report.version,
            config=config,
            key=output_dir_key(out),
        )
    except (OSError, ValueError) as exc:
        raise SwarmSetupError(f"Cannot fingerprint the job: {exc}") from None
    runner = AgentRunner(
        task,
        harness,
        scheduler,
        job.out_dir,
        config=config,
        workdir_root=job.workdir_root,
        identity=identity,
        force_resume=job.force_resume,
    )
    unset = [name for name in runner.env_passthrough if name not in os.environ]
    if unset:
        logger.warning("env_passthrough variable(s) not set, so not passed: %s", unset)
    check_resume(
        out,
        identity,
        force=job.force_resume,
        data_files=(out / RESULTS_FILE, out / QUARANTINE_FILE),
    )
    job.write_yaml(Path(job.out_dir) / f"job-{runner.run_id}.yaml")
    return runner


def check_layout(job: SwarmJob, bundle_dir: Path) -> None:
    """``--out`` and ``--workdir-root`` must lie outside the bundle, with no
    overlap either way: everything in a bundle is part of its hash, so run
    output or scratch inside it would change the hash, and leaving them out
    could hide task files kept there."""
    bundle = Path(bundle_dir).resolve()
    scratch = (
        ("--workdir-root", job.workdir_root)
        if job.workdir_root is not None
        else ("the default scratch root ($TMPDIR)", default_scratch_root())
    )
    for flag, value in (("--out", job.out_dir), scratch):
        path = Path(value).resolve()
        if path.is_relative_to(bundle) or bundle.is_relative_to(path):
            raise SwarmSetupError(
                f"{flag} must lie outside the bundle directory ({value} overlaps "
                f"bundle {bundle})"
            )


def job_identity(
    job: SwarmJob,
    task: SwarmTask,
    endpoints: list[SwarmEndpoint],
    *,
    harness: HarnessAdapter,
    harness_version: str | None,
    config: RunnerConfig,
    key: bytes,
) -> dict[str, Any]:
    """What makes a job the same job (see
    :data:`~exaforge.swarm.outdir.IDENTITY_FIELDS`): resuming an output
    directory requires these to match.  The endpoints are recorded for
    provenance only (they change with every allocation)."""
    bundle = task.bundle_dir
    used = [resolve_bundle_path(bundle, task.manifest.prompt.template)]
    if task.manifest.output.schema_file is not None:
        used.append(resolve_bundle_path(bundle, task.manifest.output.schema_file))
    outside = [p for p in used if not p.resolve().is_relative_to(bundle)]
    return {
        "task": task.name,
        "bundle": str(bundle),
        "bundle_sha256": bundle_sha256(bundle, outside),
        "items": str(Path(job.items).resolve()),
        "items_sha256": file_sha256(Path(job.items)),
        "harness": job.harness,
        "harness_binary": harness.binary,
        "harness_version": harness_version,
        "model": sorted({ep.model for ep in endpoints}),
        "timeout_s": config.timeout_s,
        "max_tokens": config.max_tokens,
        # Each passed-through variable by a keyed fingerprint of its value
        # (None when unset): a changed value is another job, and the value
        # itself is never written down.
        "env_passthrough": {
            name: fingerprint(key, os.environ.get(name))
            for name in sorted(
                set(task.manifest.agent.env_passthrough) | set(config.env_passthrough)
            )
        },
        "endpoints": sorted(ep.url for ep in endpoints),
    }


def fill_max_context(endpoints: list[SwarmEndpoint]) -> None:
    """Give every KV capacity model a ``max_context_tokens``: the one set
    in the endpoints file, else the endpoint's ``max_model_len``."""
    for ep in endpoints:
        if ep.capacity is None or ep.capacity.max_context_tokens is not None:
            continue
        if ep.max_model_len is None:
            raise SwarmSetupError(
                f"max_context_tokens is unknown for {ep.url}: set "
                "capacity.max_context_tokens in the endpoints file, or run with "
                "preflight on so it is read from GET /v1/models (max_model_len)"
            )
        ep.capacity = ep.capacity.model_copy(
            update={"max_context_tokens": ep.max_model_len}
        )
        logger.info(
            "%s: max_context_tokens = %d (max_model_len)", ep.url, ep.max_model_len
        )


def check_output_headroom(
    harness: HarnessAdapter,
    endpoints: list[SwarmEndpoint],
    expected_context_tokens: int | None,
) -> None:
    """Make sure prompt + per-call ``max_tokens`` can stay under each
    endpoint's context limit: fail if the harness's ``max_tokens`` leaves no
    room for a prompt at all, warn if it leaves less than the expected
    context."""
    per_call = harness.output_tokens_per_call()
    if per_call is None:
        return
    hint = f"set harness_options.{harness.name}.max_output_tokens in task.yaml"
    for ep in endpoints:
        limit = ep.max_model_len or (
            ep.capacity.max_context_tokens if ep.capacity else None
        )
        if limit is None:
            continue
        room = limit - per_call
        if room <= 0:
            raise SwarmSetupError(
                f"{harness.name} asks for max_tokens={per_call} per call, but "
                f"{ep.url} allows {limit} tokens in total; {hint}"
            )
        if expected_context_tokens is not None and expected_context_tokens > room:
            logger.warning(
                "%s: with max_tokens=%d per call, prompts over %d tokens exceed the "
                "context limit (%d) and are rejected, but agents expect %d tokens "
                "of context; %s",
                ep.url,
                per_call,
                room,
                limit,
                expected_context_tokens,
                hint,
            )


async def preflight(endpoints: list[SwarmEndpoint]) -> None:
    """Drop endpoints that fail ``/health``; then read ``/v1/models`` on the
    rest for the model name (if none was given) and its ``max_model_len``."""
    await probe_health(endpoints)
    down = [ep.url for ep in endpoints if not ep.healthy]
    if down:
        logger.warning(
            "%d endpoint(s) failed GET /health and are excluded: %s", len(down), down
        )
    healthy = [ep for ep in endpoints if ep.healthy]
    if not healthy:
        raise SwarmSetupError(
            f"No endpoint answered GET /health ({len(endpoints)} tried). Are the "
            "vLLM instances up and reachable from this node? (--no-preflight "
            "skips this check)"
        )
    await asyncio.gather(*(_read_models(ep) for ep in healthy))


async def _read_models(ep: SwarmEndpoint) -> None:
    try:
        served = await fetch_served_models(ep.url)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("could not read %s/v1/models: %s", ep.url, exc)
        return
    if not ep.model and served:
        ep.model = next(iter(served))
        logger.info("served model at %s: %s", ep.url, ep.model)
    if served and ep.model not in served:
        raise SwarmSetupError(
            f"{ep.url} serves {sorted(served)}, not {ep.model!r}: check --model or "
            "`model:` in the endpoints file"
        )
    ep.max_model_len = served.get(ep.model)


def run_until_signalled(coro: Coroutine[Any, Any, T]) -> T:
    """``asyncio.run`` that turns SIGTERM (PBS walltime, ``qdel``) into a
    cancellation, so every agent's process group is killed on the way out."""

    async def main() -> T:
        loop = asyncio.get_running_loop()
        current = asyncio.current_task()
        assert current is not None
        installed = False
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(signal.SIGTERM, current.cancel)
            installed = True
        try:
            return await coro
        finally:
            if installed:
                loop.remove_signal_handler(signal.SIGTERM)

    return asyncio.run(main())
