"""Placement ``separate``: agent runners on their own nodes (Phase 2).

TODO(Phase 2, plans/swarm.md): launch vLLM via ``exaforge.aegis_bridge``,
then submit a second PBS job (CPU-only or low-priority) that starts one
``AgentRunner`` per node over a shard of the items, passing the endpoints
file; export the facility proxy variables in that job; flush node-local
results to the shared filesystem in bulk; add the egress gateway (#11)
before scaling past 16 nodes.
"""

from __future__ import annotations

from typing import Any

from exaforge.swarm.job import SwarmJob
from exaforge.swarm.placement.base import Placement


class SeparatePlacement(Placement):
    name = "separate"

    def run(self, job: SwarmJob) -> dict[str, Any]:
        raise NotImplementedError(
            "placement 'separate' (runners on their own nodes) is Phase 2 and not "
            "implemented yet; use --placement local on one node (see plans/swarm.md)"
        )
