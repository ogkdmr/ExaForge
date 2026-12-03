"""Placement ``colocated``: agent runners on the vLLM nodes (Phase 3, #12).

TODO(Phase 3, issue #12): extend the Aegis PBS job so each vLLM node also
starts an ``AgentRunner`` whose scheduler prefers that node's local
endpoints and falls back to the pool; then A/B throughput and cost
against ``separate``.
"""

from __future__ import annotations

from typing import Any

from exaforge.swarm.job import SwarmJob
from exaforge.swarm.placement.base import Placement


class ColocatedPlacement(Placement):
    name = "colocated"

    def run(self, job: SwarmJob) -> dict[str, Any]:
        raise NotImplementedError(
            "placement 'colocated' (runners on the vLLM nodes, issue #12) is Phase 3 "
            "and not implemented yet; use --placement local on one node"
        )
