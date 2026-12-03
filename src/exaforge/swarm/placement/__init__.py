"""Placements, selected by ``--placement``."""

from __future__ import annotations

from exaforge.swarm.placement.base import Placement, SwarmSetupError
from exaforge.swarm.placement.colocated import ColocatedPlacement
from exaforge.swarm.placement.local import LocalPlacement
from exaforge.swarm.placement.separate import SeparatePlacement

PLACEMENTS: dict[str, type[Placement]] = {
    cls.name: cls for cls in (LocalPlacement, SeparatePlacement, ColocatedPlacement)
}

__all__ = ["PLACEMENTS", "Placement", "SwarmSetupError", "get_placement"]


def get_placement(name: str) -> Placement:
    try:
        return PLACEMENTS[name]()
    except KeyError:
        raise ValueError(
            f"Unknown placement {name!r}. Available: {sorted(PLACEMENTS)}"
        ) from None
