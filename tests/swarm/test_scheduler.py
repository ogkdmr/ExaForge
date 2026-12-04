"""Scheduler: KV capacity math, KV-aware admission, stickiness, spill, the
live metrics signal, and the endpoints file."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError

from exaforge.swarm.endpoints import (
    fetch_served_models,
    load_endpoints,
    normalize_url,
    parse_models,
)
from exaforge.swarm.scheduler import (
    AdmissionError,
    KVCapacity,
    KVSample,
    Scheduler,
    SwarmEndpoint,
    dense_kv_bytes_per_token,
    parse_vllm_metrics,
)

GiB, MiB, KiB = 2**30, 2**20, 2**10


def ergo(pool: str = "136GiB", safety: float = 1.0) -> KVCapacity:
    return KVCapacity(
        kv_pool_bytes=pool,
        kv_bytes_per_token="64KiB",
        per_sequence_bytes="96MiB",
        max_context_tokens=131072,
        safety_factor=safety,
    )


class TestCapacityMath:
    def test_ergo_numbers_from_issue_22(self) -> None:
        cap = ergo()
        # ~8 GiB per sequence at 128K, ~1 GiB at 16K (plus the fixed 96 MiB).
        assert cap.sequence_bytes(131072) == 8 * GiB + 96 * MiB
        assert cap.sequence_bytes(16384) == 1 * GiB + 96 * MiB
        # One node (~136 GiB of KV): about 16 agents resident at 128K.
        assert cap.max_agents(131072) == 16
        assert cap.max_agents(16384) == 124
        # A 2-node endpoint (~800 GiB): about 100 at 128K.
        assert ergo("800GiB").max_agents(131072) == 98
        # The default context is the endpoint's max context.
        assert cap.sequence_bytes() == cap.sequence_bytes(131072)
        # Expected context above max context is capped.
        assert cap.sequence_bytes(10**7) == cap.sequence_bytes(131072)

    def test_safety_factor(self) -> None:
        cap = ergo(safety=0.9)
        assert cap.budget_bytes == int(136 * GiB * 0.9)
        assert cap.max_agents(131072) == 15

    def test_fp8_kv_doubles_capacity(self) -> None:
        fp8 = KVCapacity(
            kv_pool_bytes="136GiB",
            kv_bytes_per_token="32KiB",
            per_sequence_bytes="48MiB",
            max_context_tokens=131072,
            safety_factor=1,
        )
        assert fp8.max_agents(131072) == 2 * ergo().max_agents(131072) + 1  # 33 vs 16

    def test_dense_formula(self) -> None:
        # layers * 2 * kv_heads * head_dim * dtype_bytes
        assert (
            dense_kv_bytes_per_token(32, 8, 128, 2) == 128 * KiB
        )  # Llama-3-8B-like, bf16
        assert dense_kv_bytes_per_token(80, 8, 128, 1) == 160 * KiB  # 70B-like, fp8
        cap = KVCapacity(
            kv_pool_bytes="64GiB",
            max_context_tokens=8192,
            dense={"num_layers": 32, "num_kv_heads": 8, "head_dim": 128},
        )
        assert cap.bytes_per_token == 128 * KiB
        assert cap.sequence_bytes(8192) == GiB
        assert cap.max_agents(8192) == int(64 * 0.9)

    def test_unknown_max_context(self) -> None:
        cap = KVCapacity(kv_pool_bytes="136GiB", kv_bytes_per_token="64KiB")
        assert cap.max_context_tokens is None
        assert cap.sequence_bytes(16384) == GiB  # an explicit context needs no cap
        with pytest.raises(ValueError, match="max_context_tokens is unknown"):
            cap.sequence_bytes()

    def test_exactly_one_rate(self) -> None:
        with pytest.raises(ValidationError):
            KVCapacity(kv_pool_bytes="1GiB", max_context_tokens=1)
        with pytest.raises(ValidationError):
            KVCapacity(
                kv_pool_bytes="1GiB",
                max_context_tokens=1,
                kv_bytes_per_token=1,
                dense={"num_layers": 1, "num_kv_heads": 1, "head_dim": 1},
            )
        with pytest.raises(ValidationError):
            KVCapacity(
                kv_pool_bytes="1GiB",
                max_context_tokens=1,
                kv_bytes_per_token=1,
                safety_factor=1.5,
            )


def endpoint(name: str, agents_at_1k: int | None = None) -> SwarmEndpoint:
    """An endpoint whose KV budget fits exactly *agents_at_1k* agents at 1000 tokens."""
    cap = None
    if agents_at_1k is not None:
        cap = KVCapacity(
            kv_pool_bytes=agents_at_1k * 1000,
            kv_bytes_per_token=1,
            max_context_tokens=4000,
            safety_factor=1.0,
        )
    return SwarmEndpoint(url=f"http://{name}:8000", model="m", capacity=cap)


async def pending(task: asyncio.Task) -> bool:
    for _ in range(5):
        await asyncio.sleep(0)
    return not task.done()


class TestAdmission:
    async def test_caps_and_queues(self) -> None:
        sched = Scheduler([endpoint("a", agents_at_1k=2)])
        l1 = await sched.acquire("i1", 1000)
        l2 = await sched.acquire("i2", 1000)
        third = asyncio.create_task(sched.acquire("i3", 1000))
        assert await pending(third)
        assert sched.waiting == 1
        sched.release(l1)
        l3 = await asyncio.wait_for(third, 1)
        ep = sched.endpoints[0]
        assert ep.active == 2 and ep.reserved_bytes == 2000 and ep.peak_active == 2
        sched.release(l2)
        sched.release(l3)
        sched.release(l3)  # idempotent
        assert ep.active == 0 and ep.reserved_bytes == 0 and ep.admitted == 3

    async def test_reserved_never_exceeds_budget(self) -> None:
        sched = Scheduler(
            [endpoint("a", agents_at_1k=3), endpoint("b", agents_at_1k=1)]
        )

        async def agent(i: int) -> None:
            lease = await sched.acquire(f"i{i}", 1000)
            for ep in sched.endpoints:
                assert ep.capacity is not None
                assert ep.reserved_bytes <= ep.capacity.budget_bytes
            await asyncio.sleep(0.001 * (i % 3))
            sched.release(lease)

        await asyncio.gather(*(agent(i) for i in range(40)))
        assert [ep.peak_active for ep in sched.endpoints] == [3, 1]
        assert sum(ep.admitted for ep in sched.endpoints) == 40

    async def test_spills_to_another_endpoint(self) -> None:
        sched = Scheduler(
            [endpoint("a", agents_at_1k=1), endpoint("b", agents_at_1k=1)]
        )
        first = await sched.acquire("i1", 1000)
        second = await sched.acquire("i2", 1000)
        assert {first.endpoint.url, second.endpoint.url} == {
            "http://a:8000",
            "http://b:8000",
        }

    async def test_balances_by_reserved_fraction(self) -> None:
        sched = Scheduler(
            [endpoint("a", agents_at_1k=4), endpoint("b", agents_at_1k=4)]
        )
        urls = [(await sched.acquire(f"i{i}", 1000)).endpoint.url for i in range(4)]
        assert urls.count("http://a:8000") == urls.count("http://b:8000") == 2

    async def test_sticky_across_attempts(self) -> None:
        sched = Scheduler(
            [endpoint("a", agents_at_1k=4), endpoint("b", agents_at_1k=4)]
        )
        lease = await sched.acquire("item", 1000)
        assert lease.endpoint.url == "http://a:8000"
        sched.release(lease)
        # Three new agents leave "a" the busier endpoint (2 vs 1)...
        for i in range(3):
            await sched.acquire(f"o{i}", 1000)
        a, b = sched.endpoints
        assert (a.active, b.active) == (2, 1)
        # ...but the retry still goes back to it.
        retry = await sched.acquire("item", 1000)
        assert retry.endpoint.url == "http://a:8000"
        # Once the agent is finished its affinity is forgotten.
        sched.release(retry)
        sched.forget("item")
        assert (await sched.acquire("item", 1000)).endpoint.url == "http://b:8000"

    async def test_sticky_endpoint_full_spills(self) -> None:
        sched = Scheduler(
            [endpoint("a", agents_at_1k=1), endpoint("b", agents_at_1k=1)]
        )
        lease = await sched.acquire("item", 1000)
        sched.release(lease)
        blocker = await sched.acquire("blocker", 1000)  # takes "a"
        assert blocker.endpoint.url == "http://a:8000"
        assert (await sched.acquire("item", 1000)).endpoint.url == "http://b:8000"

    async def test_never_fits(self) -> None:
        sched = Scheduler([endpoint("a", agents_at_1k=1)])
        with pytest.raises(AdmissionError):
            await sched.acquire("huge", 2000)

    async def test_unhealthy_endpoints_are_skipped(self) -> None:
        down, up = endpoint("down", agents_at_1k=10), endpoint("up", agents_at_1k=10)
        down.healthy = False
        sched = Scheduler([down, up])
        assert (await sched.acquire("i", 1000)).endpoint is up
        up.healthy = False
        with pytest.raises(AdmissionError):
            await sched.acquire("j", 1000)

    async def test_no_capacity_model_is_unbounded(self) -> None:
        sched = Scheduler([endpoint("a"), endpoint("b")])
        leases = [await sched.acquire(f"i{i}") for i in range(10)]
        assert [ep.active for ep in sched.endpoints] == [5, 5]
        assert all(lease.reserved_bytes == 0 for lease in leases)

    def test_needs_endpoints(self) -> None:
        with pytest.raises(ValueError):
            Scheduler([])


class FakeMetrics:
    def __init__(self, samples: dict[str, KVSample]) -> None:
        self.samples = samples
        self.calls = 0

    async def sample(self, url: str) -> KVSample | None:
        self.calls += 1
        if url not in self.samples:
            raise ConnectionError("no /metrics")
        return self.samples[url]


class TestLiveSignal:
    async def test_high_usage_pauses_admission(self) -> None:
        a, b = endpoint("a", agents_at_1k=10), endpoint("b", agents_at_1k=10)
        metrics = FakeMetrics({a.url: KVSample(0.95, 0), b.url: KVSample(0.10, 0)})
        sched = Scheduler([a, b], metrics=metrics, max_kv_usage=0.9)
        await sched.refresh_metrics()
        assert a.pressured and not b.pressured
        assert [(await sched.acquire(f"i{i}", 1000)).endpoint for i in range(3)] == [
            b,
            b,
            b,
        ]
        metrics.samples[a.url] = KVSample(0.5, 0)
        await sched.refresh_metrics()
        assert not a.pressured
        assert (await sched.acquire("next", 1000)).endpoint is a
        assert a.max_live_usage == 0.95

    async def test_new_preemptions_pause_until_quiet(self) -> None:
        a = endpoint("a", agents_at_1k=10)
        metrics = FakeMetrics({a.url: KVSample(0.2, 7)})
        sched = Scheduler([a], metrics=metrics)
        await sched.refresh_metrics()
        assert not a.pressured  # first sample: no baseline yet
        metrics.samples[a.url] = KVSample(0.2, 9)
        await sched.refresh_metrics()
        assert a.pressured
        waiter = asyncio.create_task(sched.acquire("i", 1000))
        assert await pending(waiter)
        await sched.refresh_metrics()  # counter unchanged: pressure clears
        assert not a.pressured
        assert (await asyncio.wait_for(waiter, 1)).endpoint is a
        assert sched.stats()["endpoints"][0]["preemptions_during_run"] == 2

    async def test_missing_signal_keeps_static_model(self) -> None:
        a = endpoint("a", agents_at_1k=1)
        sched = Scheduler([a], metrics=FakeMetrics({}))
        await sched.refresh_metrics()
        assert a.live is None and not a.pressured
        await sched.acquire("i", 1000)

    async def test_background_loop(self) -> None:
        a = endpoint("a", agents_at_1k=1)
        metrics = FakeMetrics({a.url: KVSample(0.1, 0)})
        async with Scheduler([a], metrics=metrics, metrics_interval_s=0.01) as sched:
            await asyncio.sleep(0.1)
            assert metrics.calls >= 3
        calls = metrics.calls
        await asyncio.sleep(0.05)
        assert metrics.calls == calls  # loop stopped on exit
        assert sched.stats()["endpoints"][0]["kv_cache_usage_last"] == 0.1


def test_parse_vllm_metrics() -> None:
    text = """
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="ergo"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="ergo"} 0.5
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="ergo"} 3.0
vllm:num_preemptions_total{engine="1",model_name="ergo"} 4.0
vllm:num_preemptions_created{engine="0",model_name="ergo"} 1.7e9
vllm:num_requests_running{engine="0",model_name="my model"} 12
garbage line
"""
    assert parse_vllm_metrics(text) == KVSample(0.5, 7.0)
    assert parse_vllm_metrics("vllm:gpu_cache_usage_perc 0.75\n") == KVSample(
        0.75, None
    )
    assert parse_vllm_metrics("") == KVSample(None, None)


class TestEndpointsFile:
    def test_plain_aegis_file(self, tmp_path: Path) -> None:
        path = tmp_path / "aegis_endpoints.txt"
        path.write_text("node1:8000\n\nhttp://node2:8001/v1/\n")
        eps = load_endpoints(path, model="ergo")
        assert [e.url for e in eps.endpoints] == [
            "http://node1:8000",
            "http://node2:8001",
        ]
        assert all(e.model == "ergo" and e.capacity is None for e in eps.endpoints)
        assert not eps.metrics.enabled
        assert load_endpoints(path).endpoints[0].model == ""  # resolved at preflight

    def test_yaml_with_capacity_and_overrides(self, tmp_path: Path) -> None:
        path = tmp_path / "endpoints.yaml"
        path.write_text("""
model: ergo
capacity: {kv_pool_bytes: 136GiB, kv_bytes_per_token: 64KiB, per_sequence_bytes: 96MiB,
           max_context_tokens: 131072, safety_factor: 1.0}
metrics: {enabled: true, interval_s: 5, max_kv_usage: 0.8}
endpoints:
  - node1:8000
  - url: node2:8000
    capacity: {kv_pool_bytes: 800GiB}
  - url: node3:8000
    model: other
""")
        eps = load_endpoints(path)
        one, two, three = eps.endpoints
        assert one.capacity is not None and one.capacity.max_agents(131072) == 16
        assert two.capacity is not None and two.capacity.max_agents(131072) == 98
        assert (one.model, three.model) == ("ergo", "other")
        assert load_endpoints(path, model="cli").endpoints[2].model == "cli"
        assert eps.metrics.enabled and eps.metrics.interval_s == 5

    def test_bad_capacity_names_the_endpoint(self, tmp_path: Path) -> None:
        path = tmp_path / "endpoints.yml"
        path.write_text("capacity: {kv_pool_bytes: 1GiB}\nendpoints: [node1:8000]\n")
        with pytest.raises(ValueError, match="node1"):
            load_endpoints(path)

    def test_unknown_key_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "endpoints.yaml"
        path.write_text("modle: ergo\nendpoints: [node1:8000]\n")
        with pytest.raises(ValidationError):
            load_endpoints(path)

    def test_capacity_without_max_context_loads(self, tmp_path: Path) -> None:
        path = tmp_path / "endpoints.yaml"
        path.write_text(
            "capacity: {kv_pool_bytes: 136GiB, kv_bytes_per_token: 64KiB}\n"
            "endpoints: [node1:8000]\n"
        )
        (ep,) = load_endpoints(path, model="ergo").endpoints
        assert ep.capacity is not None and ep.capacity.max_context_tokens is None

    def test_normalize_url(self) -> None:
        assert normalize_url(" host:1 ") == "http://host:1"
        assert normalize_url("https://host:1/v1") == "https://host:1"


VLLM_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "ergo",
            "object": "model",
            "owned_by": "vllm",
            "root": "/models/ergo",
            "parent": None,
            "max_model_len": 131072,
            "permission": [],
        },
        {"id": "ergo-lora", "object": "model", "parent": "ergo", "max_model_len": 0},
        {"object": "model"},
    ],
}


def test_ref_carries_max_model_len() -> None:
    """Adapters size their CLI's context window from what preflight read."""
    ep = SwarmEndpoint(url="http://node1:8000", model="ergo")
    assert ep.ref.max_model_len is None
    ep.max_model_len = 131072  # as preflight sets it from GET /v1/models
    assert (ep.ref.url, ep.ref.model, ep.ref.max_model_len) == (
        "http://node1:8000",
        "ergo",
        131072,
    )


def test_parse_models() -> None:
    assert parse_models(VLLM_MODELS) == {"ergo": 131072, "ergo-lora": None}
    assert parse_models({"data": [{"id": "m"}]}) == {"m": None}  # not vLLM
    assert parse_models({"data": [{"id": "m", "max_model_len": True}]}) == {"m": None}
    assert parse_models([]) == {} and parse_models({"data": "x"}) == {}


@respx.mock
async def test_fetch_served_models() -> None:
    respx.get("http://node1:8000/v1/models").mock(
        return_value=httpx.Response(200, json=VLLM_MODELS)
    )
    assert await fetch_served_models("http://node1:8000") == {
        "ergo": 131072,
        "ergo-lora": None,
    }
    respx.get("http://node2:8000/v1/models").mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_served_models("http://node2:8000")


class TestStalePressure:
    """Review #4793026255: a pause set by the live signal must not outlive it."""

    async def test_lost_signal_lifts_the_pause(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        a = endpoint("a", agents_at_1k=10)
        metrics = FakeMetrics({a.url: KVSample(0.95, 0)})
        sched = Scheduler([a], metrics=metrics, max_kv_usage=0.9)
        await sched.refresh_metrics()
        assert a.pressured
        del metrics.samples[a.url]  # /metrics now fails for this endpoint
        await sched.refresh_metrics()
        assert not a.pressured
        lease = await asyncio.wait_for(sched.acquire("i", 1000), 1)
        assert lease.endpoint is a  # admitted on the static capacity model
        assert "static capacity model" in caplog.text

    async def test_long_waits_are_rechecked_and_surfaced(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        a = endpoint("a", agents_at_1k=10)
        metrics = FakeMetrics({a.url: KVSample(0.95, 0)})  # stays high
        sched = Scheduler([a], metrics=metrics, recheck_s=0.01, stall_warning_s=0.05)
        await sched.refresh_metrics()
        waiter = asyncio.create_task(sched.acquire("i", 1000))
        await asyncio.sleep(0.2)
        assert not waiter.done()
        assert (
            "has waited" in caplog.text
            and "paused by the live KV signal" in caplog.text
        )
        assert sched.stats()["longest_wait_s"] >= 0.05
        # The pause lifts without any notification: the bounded wait re-checks.
        a.pressured = False
        assert (await asyncio.wait_for(waiter, 1)).endpoint is a

    async def test_metrics_loop_survives_a_failing_refresh(self) -> None:
        a = endpoint("a", agents_at_1k=10)
        sched = Scheduler([a], metrics=FakeMetrics({}), metrics_interval_s=0.01)
        calls = 0

        async def flaky_refresh() -> None:
            nonlocal calls
            calls += 1
            a.pressured = True
            if calls == 2:
                raise RuntimeError("bug while processing a sample")

        sched.refresh_metrics = flaky_refresh  # type: ignore[method-assign]
        async with sched:
            await asyncio.sleep(0.1)
        assert calls >= 4  # the loop kept going after the error
