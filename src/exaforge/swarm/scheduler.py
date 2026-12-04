"""Endpoint scheduling for swarm agents: sticky assignment and KV-aware
admission (issue #22).

Long-horizon agents hold long, growing contexts but are idle most of the
time (waiting on tools).  If an endpoint holds more agents than its KV
cache fits, vLLM evicts their prefixes and every later turn re-prefills
the whole context.  So agents per endpoint are capped by a KV budget:

    sum(sequence_bytes(expected_context) over admitted agents)
        <= kv_pool_bytes * safety_factor

where ``sequence_bytes(n) = per_sequence_bytes + n * kv_bytes_per_token``
(``n`` capped at ``max_context_tokens``).  An agent that does not fit
anywhere waits until one finishes, or goes to another endpoint with room
("spill").  An agent keeps its endpoint for its whole run, and a retry
goes back to the same endpoint when it has room (prefix cache).

An optional live signal from vLLM ``/metrics`` (``vllm:kv_cache_usage_perc``
and ``vllm:num_preemptions_total``) pauses admissions to an endpoint whose
usage is above ``max_kv_usage`` or which preempted since the last sample.
It only ever restricts admission; the static model is the budget.  A pause
lasts only while fresh samples keep reporting pressure: when an endpoint's
signal is unavailable the pause is lifted and the static model applies.
Waiting agents re-check at least every ``recheck_s`` and a wait longer
than ``stall_warning_s`` is logged with what blocks it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ByteSize, ConfigDict, Field, model_validator

from exaforge.swarm.harness.base import EndpointRef

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Capacity model
# ---------------------------------------------------------------------------


def dense_kv_bytes_per_token(
    num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int = 2
) -> int:
    """KV bytes per token of a plain dense transformer:
    ``layers * 2 (K and V) * kv_heads * head_dim * dtype_bytes``."""
    return num_layers * 2 * num_kv_heads * head_dim * dtype_bytes


class DenseKV(BaseModel):
    """Architecture numbers for :func:`dense_kv_bytes_per_token`."""

    model_config = ConfigDict(extra="forbid")

    num_layers: int = Field(gt=0)
    num_kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    dtype_bytes: int = Field(default=2, gt=0)

    @property
    def bytes_per_token(self) -> int:
        return dense_kv_bytes_per_token(
            self.num_layers, self.num_kv_heads, self.head_dim, self.dtype_bytes
        )


class KVCapacity(BaseModel):
    """KV capacity of one endpoint.

    Byte fields accept integers or strings with units (``136GiB``,
    ``64KiB``, ``96MiB``).  Give either ``kv_bytes_per_token`` (measured,
    model-specific: Ergo is about 64 KiB/token plus ~96 MiB per sequence)
    or ``dense`` (plain dense-attention estimate).  ``max_context_tokens``
    may be left out: preflight then fills it from the endpoint's
    ``max_model_len`` (``GET /v1/models``).
    """

    model_config = ConfigDict(extra="forbid")

    kv_pool_bytes: ByteSize
    kv_bytes_per_token: ByteSize | None = None
    dense: DenseKV | None = None
    per_sequence_bytes: ByteSize = ByteSize(0)
    max_context_tokens: int | None = Field(default=None, gt=0)
    safety_factor: float = Field(default=0.9, gt=0, le=1)

    @model_validator(mode="after")
    def _one_rate(self) -> KVCapacity:
        if (self.kv_bytes_per_token is None) == (self.dense is None):
            raise ValueError("give exactly one of kv_bytes_per_token or dense")
        return self

    @property
    def bytes_per_token(self) -> int:
        if self.kv_bytes_per_token is not None:
            return int(self.kv_bytes_per_token)
        assert self.dense is not None
        return self.dense.bytes_per_token

    @property
    def budget_bytes(self) -> int:
        """Admission budget: ``kv_pool_bytes * safety_factor``."""
        return int(int(self.kv_pool_bytes) * self.safety_factor)

    def sequence_bytes(self, context_tokens: int | None = None) -> int:
        """KV bytes one agent holds at *context_tokens* (default and cap:
        ``max_context_tokens``)."""
        limit = self.max_context_tokens
        if context_tokens is None:
            if limit is None:
                raise ValueError(
                    "max_context_tokens is unknown: set it in the endpoints file "
                    "or let preflight read max_model_len from /v1/models"
                )
            tokens = limit
        else:
            tokens = context_tokens if limit is None else min(context_tokens, limit)
        return int(self.per_sequence_bytes) + tokens * self.bytes_per_token

    def max_agents(self, context_tokens: int | None = None) -> int:
        """How many agents at *context_tokens* fit in the budget."""
        return self.budget_bytes // self.sequence_bytes(context_tokens)


# ---------------------------------------------------------------------------
# Live signal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KVSample:
    """One reading of an endpoint's KV state (``None`` = not exported)."""

    kv_cache_usage: float | None = None  # fraction, 0..1
    num_preemptions_total: float | None = None


class MetricsSource(Protocol):
    """Anything that can sample an endpoint's KV state (fake it in tests)."""

    async def sample(self, url: str) -> KVSample | None: ...


_USAGE_METRICS = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
_PREEMPTION_METRICS = ("vllm:num_preemptions_total",)


def parse_vllm_metrics(text: str) -> KVSample:
    """Read KV usage (max over engines/labels) and the preemption counter
    (sum) from vLLM's Prometheus text exposition."""
    usage: float | None = None
    preemptions: float | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        brace, space = line.find("{"), line.find(" ")
        if brace != -1 and (space == -1 or brace < space):
            name, rest = line[:brace], line[line.rfind("}") + 1 :]
        else:
            name, _, rest = line.partition(" ")
        try:
            value = float(rest.split()[0])
        except (IndexError, ValueError):
            continue
        if name in _USAGE_METRICS:
            usage = value if usage is None else max(usage, value)
        elif name in _PREEMPTION_METRICS:
            preemptions = value if preemptions is None else preemptions + value
    return KVSample(usage, preemptions)


class VLLMMetricsSource:
    """Sample ``<endpoint>/metrics``.  Proxy variables are ignored: the
    endpoints live on the machine's internal network."""

    def __init__(self, timeout: float = 5.0) -> None:
        self.timeout = timeout

    async def sample(self, url: str) -> KVSample | None:
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as client:
            resp = await client.get(f"{url}/metrics")
            resp.raise_for_status()
            return parse_vllm_metrics(resp.text)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class SwarmEndpoint:
    """An endpoint plus the scheduler's bookkeeping for it."""

    url: str
    model: str
    capacity: KVCapacity | None = None
    #: The served model's context limit, from ``GET /v1/models`` (preflight).
    max_model_len: int | None = None
    healthy: bool = True
    active: int = 0
    reserved_bytes: int = 0
    admitted: int = 0
    peak_active: int = 0
    peak_reserved_bytes: int = 0
    live: KVSample | None = None
    pressured: bool = False
    #: The last metrics sample failed (pause lifted, static model applies).
    signal_lost: bool = False
    max_live_usage: float | None = None
    first_preemptions: float | None = None

    @property
    def ref(self) -> EndpointRef:
        return EndpointRef(self.url, self.model, self.max_model_len)


@dataclass(eq=False)
class Lease:
    """An admitted agent's hold on one endpoint's KV budget."""

    agent_id: str
    endpoint: SwarmEndpoint
    reserved_bytes: int
    released: bool = False


class AdmissionError(RuntimeError):
    """The agent can never be admitted (no healthy endpoint is big enough)."""


class Scheduler:
    """Assign agents to endpoints: sticky, KV-budgeted, with spill.

    Parameters
    ----------
    endpoints : sequence of SwarmEndpoint
        The pool.  Endpoints without a ``capacity`` are not KV-limited
        (concurrency is then bounded only by the runner).
    metrics : MetricsSource, optional
        Live KV signal, sampled every *metrics_interval_s* while the
        scheduler is entered (``async with scheduler:``).
    max_kv_usage : float
        Live usage at or above which an endpoint takes no new agents.
    recheck_s : float
        Longest a waiting agent sleeps before re-checking admission (it is
        also woken by every release and metrics refresh).
    stall_warning_s : float
        Log a warning, naming what blocks it, each time an agent has waited
        this much longer for admission.
    """

    def __init__(
        self,
        endpoints: Sequence[SwarmEndpoint],
        *,
        metrics: MetricsSource | None = None,
        metrics_interval_s: float = 10.0,
        max_kv_usage: float = 0.9,
        recheck_s: float = 30.0,
        stall_warning_s: float = 600.0,
    ) -> None:
        if not endpoints:
            raise ValueError("Scheduler needs at least one endpoint")
        self.endpoints = list(endpoints)
        self.metrics = metrics
        self.metrics_interval_s = metrics_interval_s
        self.max_kv_usage = max_kv_usage
        self.recheck_s = recheck_s
        self.stall_warning_s = stall_warning_s
        self.waiting = 0
        self.longest_wait_s = 0.0
        self._order = {id(ep): i for i, ep in enumerate(self.endpoints)}
        self._affinity: dict[str, SwarmEndpoint] = {}
        self._changed = asyncio.Event()
        self._metrics_task: asyncio.Task[None] | None = None

    # -- admission ------------------------------------------------------

    def demand_bytes(self, ep: SwarmEndpoint, context_tokens: int | None) -> int:
        """KV bytes an agent with *context_tokens* would reserve on *ep*."""
        return ep.capacity.sequence_bytes(context_tokens) if ep.capacity else 0

    def _fits(self, ep: SwarmEndpoint, demand: int) -> bool:
        if not ep.healthy or ep.pressured:
            return False
        return (
            ep.capacity is None
            or ep.reserved_bytes + demand <= ep.capacity.budget_bytes
        )

    def _can_ever_fit(self, ep: SwarmEndpoint, demand: int) -> bool:
        return ep.healthy and (
            ep.capacity is None or demand <= ep.capacity.budget_bytes
        )

    def _load(self, ep: SwarmEndpoint) -> tuple[float, int, int]:
        frac = ep.reserved_bytes / ep.capacity.budget_bytes if ep.capacity else 0.0
        return (frac, ep.active, self._order[id(ep)])

    def try_acquire(
        self, agent_id: str, context_tokens: int | None = None
    ) -> Lease | None:
        """Admit *agent_id* now if some endpoint has room, else ``None``."""
        fitting = []
        for ep in self.endpoints:
            demand = self.demand_bytes(ep, context_tokens)
            if self._fits(ep, demand):
                fitting.append((ep, demand))
        if not fitting:
            return None
        sticky = self._affinity.get(agent_id)
        chosen = next(((ep, d) for ep, d in fitting if ep is sticky), None)
        if chosen is None:
            chosen = min(fitting, key=lambda pair: self._load(pair[0]))
        ep, demand = chosen
        ep.active += 1
        ep.admitted += 1
        ep.reserved_bytes += demand
        ep.peak_active = max(ep.peak_active, ep.active)
        ep.peak_reserved_bytes = max(ep.peak_reserved_bytes, ep.reserved_bytes)
        self._affinity[agent_id] = ep
        return Lease(agent_id, ep, demand)

    async def acquire(self, agent_id: str, context_tokens: int | None = None) -> Lease:
        """Wait until *agent_id* is admitted somewhere.

        Raises :class:`AdmissionError` if no healthy endpoint could ever
        hold it (its demand exceeds every budget).
        """
        started: float | None = None
        next_warning = self.stall_warning_s
        while True:
            lease = self.try_acquire(agent_id, context_tokens)
            if lease is not None:
                return lease
            if not any(
                self._can_ever_fit(ep, self.demand_bytes(ep, context_tokens))
                for ep in self.endpoints
            ):
                raise AdmissionError(
                    f"agent {agent_id!r} (expected context {context_tokens} tokens) "
                    "fits on no healthy endpoint's KV budget"
                )
            if started is None:
                started = time.monotonic()
            changed = self._changed
            self.waiting += 1
            try:
                # Bounded: a missed wake-up can delay admission, never stop it.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(changed.wait(), self.recheck_s)
            finally:
                self.waiting -= 1
            waited = time.monotonic() - started
            self.longest_wait_s = max(self.longest_wait_s, waited)
            if waited >= next_warning:
                logger.warning(
                    "agent %s has waited %.0fs for admission: %s",
                    agent_id,
                    waited,
                    self._blockers(context_tokens),
                )
                next_warning += self.stall_warning_s

    def _blockers(self, context_tokens: int | None) -> str:
        """Why no endpoint admits an agent now, for the stall warning."""
        parts = []
        for ep in self.endpoints:
            if not ep.healthy:
                why = "unhealthy"
            elif ep.pressured:
                usage = ep.live.kv_cache_usage if ep.live else None
                why = f"paused by the live KV signal (kv usage {usage})"
            else:
                demand = self.demand_bytes(ep, context_tokens)
                why = (
                    f"KV budget full ({ep.active} agent(s) hold {ep.reserved_bytes} "
                    f"of {ep.capacity.budget_bytes} bytes; one more needs {demand})"
                    if ep.capacity is not None
                    else f"{ep.active} agent(s) active"
                )
            parts.append(f"{ep.url}: {why}")
        return "; ".join(parts)

    def release(self, lease: Lease) -> None:
        """Return a lease's KV reservation (idempotent)."""
        if lease.released:
            return
        lease.released = True
        ep = lease.endpoint
        ep.active -= 1
        ep.reserved_bytes -= lease.reserved_bytes
        self._notify()

    def forget(self, agent_id: str) -> None:
        """Drop an agent's endpoint affinity once it is finished."""
        self._affinity.pop(agent_id, None)

    def _notify(self) -> None:
        event, self._changed = self._changed, asyncio.Event()
        event.set()

    # -- live metrics ---------------------------------------------------

    async def _sample(self, ep: SwarmEndpoint) -> KVSample | None:
        assert self.metrics is not None
        try:
            return await self.metrics.sample(ep.url)
        except Exception as exc:  # a missing signal is not an error
            logger.debug("metrics sample failed for %s: %s", ep.url, exc)
            return None

    async def refresh_metrics(self) -> None:
        """Sample every endpoint once and update its pressure flag."""
        if self.metrics is None:
            return
        samples = await asyncio.gather(*(self._sample(ep) for ep in self.endpoints))
        for ep, sample in zip(self.endpoints, samples, strict=True):
            if sample is None:
                # No signal, no pause: never hold agents on a stale reading.
                if not ep.signal_lost:
                    logger.warning(
                        "live KV signal from %s is unavailable; using the static "
                        "capacity model%s",
                        ep.url,
                        " and resuming admissions" if ep.pressured else "",
                    )
                ep.signal_lost = True
                ep.pressured = False
                continue
            if ep.signal_lost:
                logger.info("live KV signal from %s is back", ep.url)
                ep.signal_lost = False
            prev, ep.live = ep.live, sample
            usage, preempt = sample.kv_cache_usage, sample.num_preemptions_total
            if usage is not None:
                ep.max_live_usage = max(ep.max_live_usage or 0.0, usage)
            if preempt is not None and ep.first_preemptions is None:
                ep.first_preemptions = preempt
            preempted = (
                prev is not None
                and prev.num_preemptions_total is not None
                and preempt is not None
                and preempt > prev.num_preemptions_total
            )
            high = usage is not None and usage >= self.max_kv_usage
            if (high or preempted) and not ep.pressured:
                logger.warning(
                    "pausing admissions to %s (kv usage %s, new preemptions: %s)",
                    ep.url,
                    usage,
                    preempted,
                )
            ep.pressured = high or preempted
        self._notify()

    async def _refresh_safely(self) -> None:
        """Refresh, but never let an error leave stale pauses behind."""
        try:
            await self.refresh_metrics()
        except Exception:
            logger.exception("KV metrics refresh failed; lifting live pauses")
            for ep in self.endpoints:
                ep.pressured = False
            self._notify()

    async def _metrics_loop(self) -> None:
        while True:
            await asyncio.sleep(self.metrics_interval_s)
            await self._refresh_safely()

    async def __aenter__(self) -> Scheduler:
        if self.metrics is not None and self._metrics_task is None:
            await self._refresh_safely()
            self._metrics_task = asyncio.create_task(self._metrics_loop())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._metrics_task is not None:
            self._metrics_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._metrics_task
            self._metrics_task = None

    # -- reporting ------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        rows = []
        for ep in self.endpoints:
            row: dict[str, Any] = {
                "url": ep.url,
                "model": ep.model,
                "healthy": ep.healthy,
                "admitted": ep.admitted,
                "active": ep.active,
                "peak_active": ep.peak_active,
                "max_model_len": ep.max_model_len,
            }
            if ep.capacity is not None:
                budget = ep.capacity.budget_bytes
                row.update(
                    budget_bytes=budget,
                    peak_reserved_bytes=ep.peak_reserved_bytes,
                    peak_reserved_fraction=round(ep.peak_reserved_bytes / budget, 4),
                )
            if ep.live is not None:
                row["kv_cache_usage_last"] = ep.live.kv_cache_usage
                row["kv_cache_usage_max"] = ep.max_live_usage
                if (
                    ep.first_preemptions is not None
                    and ep.live.num_preemptions_total is not None
                ):
                    row["preemptions_during_run"] = (
                        ep.live.num_preemptions_total - ep.first_preemptions
                    )
            rows.append(row)
        return {
            "endpoints": rows,
            "waiting": self.waiting,
            "longest_wait_s": round(self.longest_wait_s, 3),
        }
