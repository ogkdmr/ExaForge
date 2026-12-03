"""Placement: where the agent runners run.

Facility specifics (PBS topology, Aegis, node layout, proxies) live behind
this interface so the rest of the swarm stays portable.  ``local`` runs
one :class:`~exaforge.swarm.runner.AgentRunner` on this node; ``separate``
(runners on their own nodes, Phase 2) and ``colocated`` (runners on the
vLLM nodes, Phase 3, issue #12) are not implemented yet.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from exaforge.swarm.job import SwarmJob


class SwarmSetupError(RuntimeError):
    """The job cannot start: bad bundle, missing harness, no endpoint..."""


class Placement(ABC):
    name: ClassVar[str]

    @abstractmethod
    def run(self, job: SwarmJob) -> dict[str, Any]:
        """Run *job* to completion and return its summary.

        Raises :class:`SwarmSetupError` for problems found before any agent
        starts.
        """
