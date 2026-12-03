"""ExaForge Swarm: many headless coding-agent harnesses against vLLM endpoints.

Workload-agnostic machinery (nothing here may reference a specific
workload; workloads are task bundles, see ``docs/writing-a-task.md``):

* :mod:`exaforge.swarm.task`: the public task-bundle API (``task.yaml``,
  :class:`SwarmTask`, :class:`TemplateSwarmTask`).
* :mod:`exaforge.swarm.harness`: one adapter per harness CLI.
* :mod:`exaforge.swarm.scheduler`: sticky, KV-aware endpoint admission.
* :mod:`exaforge.swarm.runner`: the per-node :class:`AgentRunner`.
* :mod:`exaforge.swarm.placement`: where runners run (``local`` today).
"""
