"""The swarm job: everything ``exaforge swarm run`` was asked to do.

A :class:`SwarmJob` is the contract between the CLI and a
:class:`~exaforge.swarm.placement.Placement`.  It is plain data (YAML
serialisable), so a multi-node placement can ship it to the nodes that
start the runners.  Budgets left unset here come from the bundle's
``task.yaml``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from exaforge.swarm.harness.base import check_env_passthrough
from exaforge.swarm.private import write_private
from exaforge.swarm.runner import RunnerConfig
from exaforge.swarm.task import TaskManifest

PlacementName = Literal["local", "separate", "colocated"]


class SwarmJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle: Path
    items: Path
    endpoints: Path
    harness: str
    harness_bin: str | None = None
    model: str | None = None
    placement: PlacementName = "local"
    concurrency: int = Field(default=8, ge=1)
    out_dir: Path = Path("swarm_out")
    workdir_root: Path | None = None
    timeout_s: float | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0)
    limit: int = Field(default=0, ge=0)
    keep_workdirs: bool = False
    preflight: bool = True
    #: Extra variables for every agent, on top of the bundle's list.
    env_passthrough: list[str] = Field(default_factory=list)
    #: Reuse the output directory's completed items even if it holds another
    #: job's results.
    force_resume: bool = False

    @field_validator("env_passthrough")
    @classmethod
    def _check_passthrough(cls, names: list[str]) -> list[str]:
        return check_env_passthrough(names)

    def runner_config(self, manifest: TaskManifest) -> RunnerConfig:
        """Runner settings: these flags, falling back to ``task.yaml``."""
        agent = manifest.agent
        return RunnerConfig(
            concurrency=self.concurrency,
            timeout_s=self.timeout_s or agent.timeout_s,
            max_tokens=self.max_tokens or agent.max_tokens,
            max_retries=agent.max_retries
            if self.max_retries is None
            else self.max_retries,
            expected_context_tokens=agent.expected_context_tokens,
            keep_workdirs=self.keep_workdirs,
            limit=self.limit,
            env_passthrough=tuple(self.env_passthrough),
        )

    def write_yaml(self, path: Path) -> None:
        write_private(
            path, yaml.safe_dump(json.loads(self.model_dump_json()), sort_keys=False)
        )
