"""Harness adapters, selected by name (``--harness``)."""

from __future__ import annotations

from typing import Any

from exaforge.swarm.harness.base import (
    AgentTask,
    EndpointRef,
    HarnessAdapter,
    HarnessCommand,
    HarnessResult,
    HealthReport,
    TokenUsage,
)
from exaforge.swarm.harness.claude_code import ClaudeCodeAdapter
from exaforge.swarm.harness.codex import CodexAdapter
from exaforge.swarm.harness.hermes import HermesAdapter
from exaforge.swarm.harness.openclaude import OpenClaudeAdapter
from exaforge.swarm.harness.pi import PiAdapter

HARNESSES: dict[str, type[HarnessAdapter]] = {
    cls.name: cls
    for cls in (
        OpenClaudeAdapter,
        ClaudeCodeAdapter,
        CodexAdapter,
        PiAdapter,
        HermesAdapter,
    )
}

__all__ = [
    "HARNESSES",
    "AgentTask",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "EndpointRef",
    "HarnessAdapter",
    "HarnessCommand",
    "HarnessResult",
    "HealthReport",
    "HermesAdapter",
    "OpenClaudeAdapter",
    "PiAdapter",
    "TokenUsage",
    "get_harness",
]


def get_harness(name: str, binary: str | None = None, **options: Any) -> HarnessAdapter:
    """Instantiate the adapter registered as *name*.

    *options* are the adapter's keyword arguments (from the bundle's
    ``harness_options.<name>``); unknown ones raise ``TypeError``.
    """
    try:
        cls = HARNESSES[name]
    except KeyError:
        raise ValueError(
            f"Unknown harness {name!r}. Available: {sorted(HARNESSES)}"
        ) from None
    try:
        return cls(binary, **options)
    except TypeError as exc:
        raise TypeError(f"Bad harness_options for {name!r}: {exc}") from None
