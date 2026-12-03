"""The swarm endpoints file and endpoint preflight checks.

``--endpoints`` accepts either a plain Aegis endpoints file (one
``host:port`` per line; the served model name then comes from ``--model``
or ``/v1/models``) or a YAML file that also carries the served model name,
the KV capacity model used for admission, and the live-metrics settings::

    model: ergo                    # vLLM --served-model-name
    capacity:                      # defaults for every endpoint (issue #22)
      kv_pool_bytes: 136GiB
      kv_bytes_per_token: 64KiB    # or dense: {num_layers, num_kv_heads,
                                   #            head_dim, dtype_bytes}
      per_sequence_bytes: 96MiB
      max_context_tokens: 131072   # optional: default is max_model_len from /v1/models
      safety_factor: 0.9
    metrics: {enabled: true, interval_s: 10, max_kv_usage: 0.9}
    endpoints:
      - host1:8000
      - url: host2:8000
        capacity: {kv_pool_bytes: 800GiB}   # per-endpoint override
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from exaforge.endpoints import Endpoint, EndpointPool
from exaforge.swarm.scheduler import KVCapacity, SwarmEndpoint


class MetricsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    interval_s: float = Field(default=10.0, gt=0)
    max_kv_usage: float = Field(default=0.9, gt=0, le=1)


class EndpointEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    model: str | None = None
    capacity: dict[str, Any] | None = None


class EndpointsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    capacity: dict[str, Any] | None = None
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)
    endpoints: list[str | EndpointEntry] = Field(min_length=1)


@dataclass
class EndpointSet:
    endpoints: list[SwarmEndpoint]
    metrics: MetricsSettings


def normalize_url(raw: str) -> str:
    """``host:port`` / ``http://host:port/v1/`` -> ``http://host:port``."""
    url = raw.strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    url = url.rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url


def load_endpoints(path: Path, model: str | None = None) -> EndpointSet:
    """Load endpoints from a plain Aegis file or a YAML spec.

    *model* (``--model``) overrides any model name in the file.  Endpoints
    whose model stays unknown get ``model=""`` (resolved at preflight).
    """
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml", ".json"):
        if not path.is_file():
            raise FileNotFoundError(f"Endpoints file not found: {path}")
        spec = EndpointsFile.model_validate(yaml.safe_load(path.read_text()) or {})
    else:
        pool = EndpointPool.from_file(path)
        spec = EndpointsFile(endpoints=[ep.url for ep in pool.endpoints])

    endpoints = []
    for raw in spec.endpoints:
        entry = raw if isinstance(raw, EndpointEntry) else EndpointEntry(url=raw)
        url = normalize_url(entry.url)
        merged = {**(spec.capacity or {}), **(entry.capacity or {})}
        try:
            capacity = KVCapacity.model_validate(merged) if merged else None
        except ValidationError as exc:
            raise ValueError(f"Bad KV capacity for endpoint {url}: {exc}") from None
        endpoints.append(
            SwarmEndpoint(
                url=url,
                model=model or entry.model or spec.model or "",
                capacity=capacity,
            )
        )
    return EndpointSet(endpoints, spec.metrics)


async def probe_health(endpoints: list[SwarmEndpoint], timeout: float = 10.0) -> None:
    """Probe ``/health`` on every endpoint and set ``healthy`` (proxy
    variables ignored: the endpoints are on the internal network)."""
    pool = EndpointPool([Endpoint(url=ep.url) for ep in endpoints])
    async with httpx.AsyncClient(trust_env=False) as client:
        health = await pool.check_health(client=client, timeout=timeout)
    for ep in endpoints:
        ep.healthy = health.get(ep.url, False)


def parse_models(payload: Any) -> dict[str, int | None]:
    """A ``/v1/models`` response -> ``{model id: max_model_len}`` in the
    order served (``None`` where the server reports no context limit; vLLM
    reports ``max_model_len`` for every model)."""
    data = payload.get("data") if isinstance(payload, dict) else None
    served: dict[str, int | None] = {}
    for entry in data if isinstance(data, list) else []:
        if isinstance(entry, dict) and entry.get("id"):
            limit = entry.get("max_model_len")
            ok = isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
            served[str(entry["id"])] = limit if ok else None
    return served


async def fetch_served_models(url: str, timeout: float = 10.0) -> dict[str, int | None]:
    """``GET <url>/v1/models``, parsed by :func:`parse_models` (proxy
    variables ignored)."""
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        resp = await client.get(f"{url}/v1/models")
        resp.raise_for_status()
        return parse_models(resp.json())
