"""Per-node agent runner.

:class:`AgentRunner` runs one agent per work item, up to K at once.  Each
agent is a harness subprocess in a fresh process group (session) with a
workdir of its own per attempt, under node-local temporary storage::

    <root>/<run id>/<item key>/attempt<N>/   the workdir (all 0700, files 0600)
        _runner/stdout.txt, stderr.txt      the runner's capture
        work/                               the agent's cwd, empty at the start
        prompt.txt, home/, <config dir>     the adapter's files

The agent's cwd holds only what the agent puts there: whatever it writes,
moves or deletes in it, the capture and the adapter's files are not
touched.  Per attempt the runner:

1. waits for the scheduler to admit the agent to an endpoint (KV budget),
2. starts the harness with the prompt on stdin,
3. enforces the wall-clock budget: on timeout SIGTERM the process group,
   then SIGKILL after a grace period,
4. parses the output with the adapter, checks the token budget against
   the harness-reported usage, and validates the answer with the task,
5. kills whatever the agent left behind: the process group, plus every
   process of ours whose environment carries the attempt's marker
   (:data:`MARKER_ENV`; catches children that called ``setsid``).

Timeouts, crashes and unparseable output are retried up to
``max_retries`` times.  Every item ends as exactly one line in
``results.jsonl`` (status ``ok``) or ``quarantine.jsonl`` (anything else,
with the raw output), so no output is ever dropped.  Re-running with the
same ``--out`` skips items already in ``results.jsonl``; a last line torn
by a crash is first moved to a ``.torn.<time>`` sidecar.
"""

from __future__ import annotations

import asyncio
import contextlib
import getpass
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from exaforge.swarm.harness.base import (
    AGENT_CWD,
    MARKER_ENV,
    AgentTask,
    HarnessAdapter,
    HarnessCommand,
    HarnessResult,
    check_env_passthrough,
)
from exaforge.swarm.harness.streams import (
    RUNNER_DIR,
    STDERR_FILE,
    STDOUT_FILE,
    capture_file,
)
from exaforge.swarm.outdir import OutputDirLock, claim_output_dir
from exaforge.swarm.private import (
    open_nofollow,
    private_dir,
    private_open,
    write_private,
    write_private_atomic,
)
from exaforge.swarm.scheduler import AdmissionError, Lease, Scheduler
from exaforge.swarm.task import SwarmTask, Validation

logger = logging.getLogger(__name__)

RESULTS_FILE = "results.jsonl"
QUARANTINE_FILE = "quarantine.jsonl"
SUMMARY_FILE = "summary.json"

#: Attempt outcomes worth another try.  ``ok``, ``invalid`` (the answer
#: failed validation) and ``budget_exceeded`` are final.
RETRYABLE = frozenset({"failed", "timeout", "malformed"})

_MAX_STDOUT = 1 << 20  # raw stdout tail kept in a quarantine record
#: The stderr a quarantine record keeps: its first and last 16 KiB.  The
#: head matters as much as the tail: a crash's first message comes first
#: (Codex 0.173's panic during a panic: the first panic's message, then
#: the second one's backtrace and the abort).
_MAX_STDERR = 16 << 10
#: The stderr kept with each attempt that did not succeed, in
#: ``attempt_log``: its first and last 4 KiB, so the crash of an attempt
#: that a retry got past is on record too.
_ATTEMPT_STDERR = 4 << 10
#: The most of a harness's stdout the runner reads: its tail, where results
#: and final events are.  Bounds the runner's memory against a chatty agent.
_READ_LIMIT = 16 << 20
#: How long to wait for a SIGKILLed process to be reaped.  A process stuck
#: in uninterruptible I/O (e.g. on a hung filesystem) only dies once the I/O
#: returns; the runner must not hang with it.
_REAP_TIMEOUT_S = 30.0
#: Raw inside a JSON string, but line breaks to str.splitlines() and other
#: Unicode-aware line readers: written as \u escapes (see jsonl_line).
_LINE_BREAK_ESCAPES = str.maketrans(
    {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}
)


@dataclass
class RunnerConfig:
    """Runner knobs (the CLI fills them from ``task.yaml`` and flags)."""

    concurrency: int = 8
    timeout_s: float = 1800.0
    max_tokens: int | None = None
    max_retries: int = 1
    expected_context_tokens: int | None = None
    kill_grace_s: float = 5.0
    keep_workdirs: bool = False
    limit: int = 0
    #: Extra variables passed to every agent, on top of the bundle's
    #: ``agent.env_passthrough``.
    env_passthrough: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_env_passthrough(self.env_passthrough)
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")


@dataclass
class BadLine:
    """An input line that is not a JSON object."""

    line_no: int
    raw: str
    error: str


def read_items(path: Path) -> Iterator[dict[str, Any] | BadLine]:
    """Yield the records of a JSONL file (``BadLine`` for broken lines)."""
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except ValueError as exc:
                yield BadLine(line_no, text[:2000], f"not JSON: {exc}")
                continue
            if not isinstance(record, dict):
                yield BadLine(line_no, text[:2000], "not a JSON object")
                continue
            yield record


def load_done_ids(path: Path) -> set[str]:
    """IDs with an ``ok`` record in a results file (torn lines ignored)."""
    done: set[str] = set()
    if not path.is_file():
        return done
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("status") == "ok":
                done.add(str(record.get("id")))
    return done


def item_key(item_id: str) -> str:
    """Filesystem- and env-safe name for an item ID: a readable prefix plus
    the ID's full SHA-256, so distinct IDs never share a workdir or a
    process marker (a short digest of a truncated ID could)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", item_id)[:48]
    return f"{safe}-{hashlib.sha256(item_id.encode()).hexdigest()}"


def default_scratch_root() -> Path:
    """Where agent workdirs go without ``--workdir-root``: a per-user
    directory in the node's temp dir (``$TMPDIR``)."""
    return Path(tempfile.gettempdir()) / f"exaforge-swarm-{getpass.getuser()}"


def new_run_id() -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


# ---------------------------------------------------------------------------
# Process cleanup
# ---------------------------------------------------------------------------


def signal_group(pgid: int, sig: int) -> None:
    """Send *sig* to a process group, ignoring a group that is gone."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def sweep_marked_processes(marker: str, sig: int = signal.SIGKILL) -> list[int]:
    """Signal every process of this user whose environment contains
    ``MARKER_ENV=<marker>`` (Linux ``/proc``; a no-op elsewhere).

    Catches descendants that left the harness's process group (``setsid``,
    daemonising) or were re-parented after the harness exited.
    """
    if not os.path.isdir("/proc"):
        return []
    needle = f"{MARKER_ENV}={marker}".encode()
    uid, me = os.getuid(), os.getpid()
    hit = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            with open(f"/proc/{entry.name}/environ", "rb") as fh:
                environ = fh.read()
        except OSError:
            continue
        if needle in environ.split(b"\0"):
            with contextlib.suppress(OSError):
                os.kill(int(entry.name), sig)
                hit.append(int(entry.name))
    return hit


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class _Outcome:
    status: str
    record: dict[str, Any]
    result: HarnessResult | None = None
    validation: Validation | None = None
    stdout: str = ""
    stdout_cut: bool = False  # stdout.txt was longer than what was read
    #: For a quarantine record: ``stderr_head``, ``stderr_tail`` and
    #: ``stderr_bytes`` (see :func:`stderr_ends`).
    stderr: dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[int, int, str, float, str], Any]
FailureCallback = Callable[[str, str], Any]


class AgentRunner:
    """Run a task's items as agents, K at a time, on one node.

    Parameters
    ----------
    task : SwarmTask
        Renders prompts and validates answers.
    harness : HarnessAdapter
        Builds and parses harness commands.
    scheduler : Scheduler
        Admits agents to endpoints.
    out_dir : Path
        Receives ``results.jsonl``, ``quarantine.jsonl``, ``summary.json``.
    config : RunnerConfig
        Concurrency, budgets, retries.
    workdir_root : Path, optional
        Where per-attempt workdirs go (default: the node's temp dir).
    on_progress, on_failure : callable, optional
        Called per finished item (``Monitor.on_progress`` /
        ``Monitor.record_failure`` fit).
    """

    def __init__(
        self,
        task: SwarmTask,
        harness: HarnessAdapter,
        scheduler: Scheduler,
        out_dir: Path,
        *,
        config: RunnerConfig | None = None,
        workdir_root: Path | None = None,
        run_id: str | None = None,
        on_progress: ProgressCallback | None = None,
        on_failure: FailureCallback | None = None,
        identity: dict[str, Any] | None = None,
        force_resume: bool = False,
    ) -> None:
        self.task = task
        self.harness = harness
        self.scheduler = scheduler
        self.out_dir = Path(out_dir)
        self.config = config or RunnerConfig()
        self.run_id = run_id or new_run_id()
        root = Path(workdir_root) if workdir_root else default_scratch_root()
        # The default root has a predictable name in a shared directory, so
        # it is checked for ownership and tightened before use.
        self._shared_root = None if workdir_root else root
        # Absolute: harnesses run inside their attempt dir (in AGENT_CWD), so a
        # relative root would make every generated path resolve beneath that.
        self.work_root = (root / self.run_id).resolve()
        self.on_progress = on_progress
        self.on_failure = on_failure
        #: The job's identity (see :mod:`exaforge.swarm.outdir`): resuming an
        #: output directory requires it to match, unless *force_resume*.
        self.identity = identity
        self.force_resume = force_resume
        self.status_counts: Counter[str] = Counter()
        self.skipped: Counter[str] = Counter()
        self._attempts = 0
        self._durations: list[float] = []
        self._total = 0
        self._results: IO[str] | None = None
        self._quarantine: IO[str] | None = None
        #: The bundle's passthrough list plus the run's extras, deduplicated.
        self.env_passthrough: tuple[str, ...] = tuple(
            dict.fromkeys(
                [*task.manifest.agent.env_passthrough, *self.config.env_passthrough]
            )
        )

    # -- main loop --------------------------------------------------------

    async def run(self, items: Iterable[dict[str, Any] | BadLine]) -> dict[str, Any]:
        """Process *items*; return (and write) the run summary.

        Raises :class:`~exaforge.swarm.outdir.OutputDirBusyError` if another
        run holds the output directory.
        """
        private_dir(self.out_dir)
        # Held from the repair and the read of the done IDs to the last
        # append, so two runs never share an output directory.
        with OutputDirLock(self.out_dir):
            return await self._run(items)

    async def _run(self, items: Iterable[dict[str, Any] | BadLine]) -> dict[str, Any]:
        if self._shared_root is not None:  # predictable name, shared directory
            private_dir(self._shared_root, follow_symlinks=False)
        private_dir(self.work_root)
        results_path = self.out_dir / RESULTS_FILE
        quarantine_path = self.out_dir / QUARANTINE_FILE
        if self.identity is not None:
            claim_output_dir(
                self.out_dir,
                self.identity,
                force=self.force_resume,
                data_files=(results_path, quarantine_path),
            )
        for path in (results_path, quarantine_path):
            repair_jsonl_tail(path)
        done = load_done_ids(results_path)
        started, started_at = time.monotonic(), _now()
        interrupted = False
        with (
            private_open(results_path, "a") as res,
            private_open(quarantine_path, "a") as qua,
        ):
            self._results, self._quarantine = res, qua
            try:
                pending = self._collect(items, done)
                self._total = len(pending)
                logger.info(
                    "run %s: %d item(s) to do (%s skipped), K=%d, harness=%s",
                    self.run_id,
                    self._total,
                    dict(self.skipped) or "none",
                    self.config.concurrency,
                    self.harness.name,
                )
                queue = iter(pending)
                async with self.scheduler:
                    workers = [
                        asyncio.create_task(self._worker(queue))
                        for _ in range(min(self.config.concurrency, len(pending)))
                    ]
                    try:
                        await asyncio.gather(*workers)
                    finally:
                        for worker in workers:
                            worker.cancel()
                        await asyncio.gather(*workers, return_exceptions=True)
            except asyncio.CancelledError:
                interrupted = True
                raise
            finally:
                self._results = self._quarantine = None
                summary = self._summary(started, started_at, interrupted)
                write_private_atomic(
                    self.out_dir / SUMMARY_FILE, json.dumps(summary, indent=2) + "\n"
                )
                if not self.config.keep_workdirs:
                    shutil.rmtree(self.work_root, ignore_errors=True)
        return summary

    def _collect(
        self, items: Iterable[dict[str, Any] | BadLine], done: set[str]
    ) -> list[tuple[str, dict[str, Any]]]:
        pending: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for entry in items:
            if isinstance(entry, BadLine):
                self._bad_input(f"line {entry.line_no}: {entry.error}", entry.raw)
                continue
            try:
                item_id = self.task.item_id(entry)
            except Exception as exc:
                self._bad_input(str(exc), json.dumps(entry, default=str)[:2000])
                continue
            if item_id in done:
                self.skipped["already_done"] += 1
            elif item_id in seen:
                self.skipped["duplicate_id"] += 1
                logger.warning("duplicate item id %r skipped", item_id)
            else:
                seen.add(item_id)
                pending.append((item_id, entry))
                if self.config.limit and len(pending) >= self.config.limit:
                    break
        return pending

    def _bad_input(self, reason: str, raw: str) -> None:
        self.skipped["bad_input"] += 1
        logger.warning("bad input record: %s", reason)
        self._write(
            self._quarantine,
            {
                "id": None,
                "status": "bad_input",
                "task": self.task.name,
                "run_id": self.run_id,
                "reason": reason,
                "raw": raw,
                "finished_at": _now(),
            },
        )

    async def _worker(self, queue: Iterator[tuple[str, dict[str, Any]]]) -> None:
        for item_id, item in queue:
            await self._process(item_id, item)

    async def _process(self, item_id: str, item: dict[str, Any]) -> None:
        start = time.monotonic()
        attempts: list[dict[str, Any]] = []
        try:
            try:
                prompt = self.task.render_prompt(item)
            except Exception as exc:
                self._finish(
                    item_id,
                    "render_error",
                    attempts,
                    start,
                    reason=f"render_prompt failed: {exc}",
                )
                return
            agent_task = AgentTask(
                task_id=item_id,
                prompt=prompt,
                tools=tuple(self.task.manifest.agent.tools),
                json_schema=self.task.harness_schema(),
                env_passthrough=self.env_passthrough,
            )
            outcome: _Outcome | None = None
            for attempt_no in range(1, self.config.max_retries + 2):
                try:
                    lease = await self.scheduler.acquire(
                        item_id, self.config.expected_context_tokens
                    )
                except AdmissionError as exc:
                    self._finish(
                        item_id, "admission_error", attempts, start, reason=str(exc)
                    )
                    return
                try:
                    outcome = await self._attempt(agent_task, item, lease, attempt_no)
                finally:
                    self.scheduler.release(lease)
                attempts.append(outcome.record)
                if outcome.status not in RETRYABLE:
                    break
                if attempt_no <= self.config.max_retries:
                    logger.warning(
                        "%s: attempt %d %s (%s); retrying",
                        item_id,
                        attempt_no,
                        outcome.status,
                        outcome.record.get("error"),
                    )
            assert outcome is not None
            self._finish(item_id, outcome.status, attempts, start, outcome=outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a bug must not lose the item silently
            logger.exception("internal error on item %s", item_id)
            self._finish(item_id, "internal_error", attempts, start, reason=repr(exc))
        finally:
            self.scheduler.forget(item_id)

    # -- one attempt ------------------------------------------------------

    async def _attempt(
        self, agent_task: AgentTask, item: dict[str, Any], lease: Lease, attempt_no: int
    ) -> _Outcome:
        ep = lease.endpoint
        key = item_key(agent_task.task_id)
        workdir = self.work_root / key / f"attempt{attempt_no}"
        assert workdir.is_absolute(), workdir
        shutil.rmtree(workdir, ignore_errors=True)
        # The capture and the agent's cwd are directories of their own, so
        # what the agent does in its cwd (./stdout.txt, rm -rf ./*) never
        # reaches the capture or the adapter's files (issue #28).
        for directory in (workdir, workdir / RUNNER_DIR, workdir / AGENT_CWD):
            private_dir(directory)
        self._attempts += 1
        start = time.monotonic()
        stdout = ""
        stdout_cut = False
        status: str
        error: str | None
        returncode: int | None = None
        result: HarnessResult | None = None
        validation: Validation | None = None
        try:
            cmd = self.harness.build_command(agent_task, ep.ref, workdir)
            marker = f"{self.run_id}/{key}/{attempt_no}"
            cmd.env[MARKER_ENV] = marker
            returncode, timed_out, start_error = await self._execute(
                cmd, workdir, marker
            )
            stdout, stdout_cut = _read_tail(
                capture_file(workdir, STDOUT_FILE), _READ_LIMIT
            )
            stderr, _ = _read_tail(capture_file(workdir, STDERR_FILE), _MAX_STDERR)
            if start_error is not None:
                status, error = "failed", start_error
            elif timed_out:
                status = "timeout"
                error = f"exceeded the {self.config.timeout_s:g}s wall-clock budget"
            else:
                assert returncode is not None  # the process ran to completion
                status, error, result, validation = self._judge(
                    returncode, stdout, stderr, workdir, item
                )
        except asyncio.CancelledError:
            if not self.config.keep_workdirs:
                shutil.rmtree(workdir, ignore_errors=True)
            raise
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"

        duration = time.monotonic() - start
        record: dict[str, Any] = {
            "attempt": attempt_no,
            "status": status,
            "endpoint": ep.url,
            "model": ep.model,
            "returncode": returncode,
            "duration_s": round(duration, 3),
            "error": error,
        }
        if result is not None and result.usage is not None:
            record["usage"] = result.usage.to_dict()
        kept_stderr: dict[str, Any] = {}
        if status != "ok":  # its stderr's start and end, before it is deleted
            stderr_path = capture_file(workdir, STDERR_FILE)
            record.update(stderr_ends(stderr_path, _ATTEMPT_STDERR))
            kept_stderr = stderr_ends(stderr_path, _MAX_STDERR)
        if self.config.keep_workdirs:
            record["workdir"] = str(workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
        logger.info(
            "%s attempt %d on %s: %s in %.1fs",
            agent_task.task_id,
            attempt_no,
            ep.url,
            status,
            duration,
        )
        return _Outcome(
            status, record, result, validation, stdout, stdout_cut, kept_stderr
        )

    async def _execute(
        self, cmd: HarnessCommand, workdir: Path, marker: str
    ) -> tuple[int | None, bool, str | None]:
        """Run *cmd*; return ``(returncode, timed_out, start_error)``."""
        stdin_path = cmd.stdin_path or Path(os.devnull)
        with (
            private_open(capture_file(workdir, STDOUT_FILE), "wb") as out,
            private_open(capture_file(workdir, STDERR_FILE), "wb") as err,
            open(stdin_path, "rb") as stdin,
        ):
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd.argv,
                    stdin=stdin,
                    stdout=out,
                    stderr=err,
                    cwd=str(workdir / AGENT_CWD),
                    env=cmd.env,
                    start_new_session=True,
                )
            except OSError as exc:
                return None, False, f"could not start {cmd.argv[0]!r}: {exc}"
        try:
            try:
                returncode = await asyncio.wait_for(proc.wait(), self.config.timeout_s)
                return returncode, False, None
            except asyncio.TimeoutError:
                await self._terminate(proc)
                return proc.returncode, True, None
        except asyncio.CancelledError:
            signal_group(proc.pid, signal.SIGKILL)
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), _REAP_TIMEOUT_S)
            raise
        finally:
            # The agent's leftovers: its process group, then anything that
            # escaped the group but still carries the attempt's marker.
            signal_group(proc.pid, signal.SIGKILL)
            sweep_marked_processes(marker)

    async def _terminate(self, proc: asyncio.subprocess.Process) -> None:
        signal_group(proc.pid, signal.SIGTERM)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), self.config.kill_grace_s)
        signal_group(proc.pid, signal.SIGKILL)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), _REAP_TIMEOUT_S)
        if proc.returncode is None:
            logger.error(
                "pid %d survived SIGKILL for %.0fs (uninterruptible I/O?); moving on",
                proc.pid,
                _REAP_TIMEOUT_S,
            )

    def _judge(
        self,
        returncode: int,
        stdout: str,
        stderr: str,
        workdir: Path,
        item: dict[str, Any],
    ) -> tuple[str, str | None, HarnessResult, Validation | None]:
        try:
            result = self.harness.parse_result(returncode, stdout, stderr, workdir)
        except Exception as exc:
            result = HarnessResult(
                ok=False, malformed=True, error=f"parse_result raised {exc!r}"
            )
        if result.malformed:
            return (
                ("malformed" if returncode == 0 else "failed"),
                result.error,
                result,
                None,
            )
        if not result.ok:
            return "failed", result.error, result, None
        budget = self.config.max_tokens
        if budget and result.usage is not None and result.usage.total > budget:
            return (
                "budget_exceeded",
                f"used {result.usage.total} tokens (budget {budget})",
                result,
                None,
            )
        raw = result.structured if result.structured is not None else result.answer
        if raw is None:
            validation = Validation.invalid("the harness returned no answer")
        else:
            try:
                validation = self.task.validate_result(raw, item)
            except Exception as exc:
                validation = Validation.invalid(f"validate_result raised {exc!r}")
        if validation.ok:
            return "ok", None, result, validation
        return "invalid", "; ".join(validation.errors)[:2000], result, validation

    # -- output -----------------------------------------------------------

    def _finish(
        self,
        item_id: str,
        status: str,
        attempts: list[dict[str, Any]],
        start: float,
        *,
        outcome: _Outcome | None = None,
        reason: str | None = None,
    ) -> None:
        duration = time.monotonic() - start
        self.status_counts[status] += 1
        self._durations.append(duration)
        last = attempts[-1] if attempts else {}
        record: dict[str, Any] = {
            "id": item_id,
            "status": status,
            "task": self.task.name,
            "harness": self.harness.name,
            "run_id": self.run_id,
            "endpoint": last.get("endpoint"),
            "model": last.get("model"),
            "attempts": len(attempts),
            "duration_s": round(duration, 3),
            "finished_at": _now(),
        }
        result = outcome.result if outcome else None
        if result is not None:
            record["usage"] = result.usage.to_dict() if result.usage else None
            record["num_turns"] = result.num_turns
            record["harness_meta"] = result.meta
        if status == "ok":
            assert outcome is not None and outcome.validation is not None
            record["result"] = outcome.validation.result
            record["attempt_log"] = attempts
            self._write(self._results, record)
        else:
            record["reason"] = reason or last.get("error")
            record["attempt_log"] = attempts
            if outcome is not None:
                record["answer"] = result.answer if result else None
                if outcome.validation is not None:
                    record["parsed"] = outcome.validation.result
                    record["errors"] = outcome.validation.errors
                kept = outcome.stdout[-_MAX_STDOUT:]
                record["stdout"] = kept
                record["stdout_truncated"] = outcome.stdout_cut or len(kept) < len(
                    outcome.stdout
                )
                record.update(outcome.stderr)
            self._write(self._quarantine, record)
            if self.on_failure is not None:
                self.on_failure(item_id, f"{status}: {record['reason']}")
        if self.on_progress is not None:
            finished = sum(self.status_counts.values())
            self.on_progress(
                finished, self._total, item_id, duration, record["endpoint"] or ""
            )

    @staticmethod
    def _write(fh: IO[str] | None, record: dict[str, Any]) -> None:
        assert fh is not None, "output files are only open during run()"
        fh.write(jsonl_line(record))
        fh.flush()

    def _summary(
        self, started: float, started_at: str, interrupted: bool
    ) -> dict[str, Any]:
        durations = sorted(self._durations)
        return {
            "run_id": self.run_id,
            "task": self.task.name,
            "harness": self.harness.name,
            "started_at": started_at,
            "finished_at": _now(),
            "duration_s": round(time.monotonic() - started, 3),
            "interrupted": interrupted,
            "items_to_do": self._total,
            "finished": sum(self.status_counts.values()),
            "status_counts": dict(self.status_counts),
            "skipped": dict(self.skipped),
            "attempts": self._attempts,
            "task_time_s": {
                "p50": _percentile(durations, 50),
                "p95": _percentile(durations, 95),
                "max": round(durations[-1], 3) if durations else None,
            },
            "config": asdict(self.config),
            "out_dir": str(self.out_dir),
            "workdir_root": str(self.work_root),
            "scheduler": self.scheduler.stats(),
        }


def jsonl_line(record: dict[str, Any]) -> str:
    """*record* as one line of ``results.jsonl`` or ``quarantine.jsonl``:
    JSON with non-ASCII characters raw, so answers stay readable, except
    U+0085, U+2028 and U+2029.  JSON allows those raw inside strings, which
    is where an answer holds them, but readers that split on every Unicode
    line break (``str.splitlines()``) cut the record there.  As ``\\u``
    escapes they are the same JSON, one record per line to every reader."""
    text = json.dumps(record, ensure_ascii=False, default=str)
    return text.translate(_LINE_BREAK_ESCAPES) + "\n"


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return round(sorted_values[rank - 1], 3)


def _read_tail(path: Path, limit: int) -> tuple[str, bool]:
    """The last *limit* bytes of *path* as text, and whether the file was
    longer (a harness's output can be arbitrarily large)."""
    try:
        with open(path, "rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            fh.seek(max(0, size - limit))
            data = fh.read(limit)
    except OSError:
        return "", False
    return data.decode("utf-8", errors="replace"), size > limit


def stderr_ends(path: Path, limit: int) -> dict[str, Any]:
    """The start and the end of a harness's stderr file, for a record.

    ``stderr_tail`` is its last *limit* bytes and ``stderr_head`` up to
    *limit* bytes before them (empty when the tail holds it all), so the
    two never overlap: together they are the whole file, unless it had
    more than ``2 * limit`` bytes (``stderr_bytes``), whose middle is then
    left out.  A missing file gives empty strings and 0.
    """
    try:
        with open(path, "rb") as fh:
            size = fh.seek(0, os.SEEK_END)
            cut = max(0, size - limit)  # where the tail starts
            fh.seek(0)
            head = fh.read(min(limit, cut))
            fh.seek(cut)
            tail = fh.read(limit)
    except OSError:
        head = tail = b""
        size = 0
    return {
        "stderr_head": head.decode("utf-8", errors="replace"),
        "stderr_tail": tail.decode("utf-8", errors="replace"),
        "stderr_bytes": size,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def repair_jsonl_tail(path: Path) -> Path | None:
    """Make an append-only JSONL file safe to append to after a crash.

    A last line without its newline is kept (the newline is added) when it
    is a complete JSON object.  Anything else is a torn write: the fragment
    is copied to ``<file>.torn.<UTC time>`` and cut off the file, so strict
    JSONL readers never meet it.  Returns the sidecar path, if one was made.
    """
    if not path.is_file():
        return None
    with os.fdopen(open_nofollow(path, os.O_RDWR), "rb+") as fh:
        size = fh.seek(0, os.SEEK_END)
        if size == 0:
            return None
        fh.seek(size - 1)
        if fh.read(1) == b"\n":
            return None
        start = _last_line_start(fh, size)
        fh.seek(start)
        tail = fh.read(size - start)
        try:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
            complete = isinstance(json.loads(tail.decode("utf-8")), dict)
        except ValueError:
            complete = False
        if complete:
            fh.seek(size)
            fh.write(b"\n")
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        sidecar = path.with_name(f"{path.name}.torn.{stamp}")
        write_private(sidecar, tail)  # archive first, then cut
        fh.truncate(start)
    logger.warning(
        "%s ended in a torn record (%d bytes); moved it to %s", path, len(tail), sidecar
    )
    return sidecar


def _last_line_start(fh: IO[bytes], size: int) -> int:
    """Offset just past the last newline before *size* (0 if there is none),
    read backwards in chunks so large files are not loaded."""
    pos = size
    while pos > 0:
        step = min(1 << 16, pos)
        pos -= step
        fh.seek(pos)
        newline = fh.read(step).rfind(b"\n")
        if newline != -1:
            return pos + newline + 1
    return 0
