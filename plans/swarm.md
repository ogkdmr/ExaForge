# ExaForge Swarm: 10k-agent harness runs on Aurora

> Status: approved 2026-11-03. Tracked in GitHub epic #13 (children #8-#12). The **Journal** at the bottom is the running engineering log; read it before starting work and append to it after.

## Context
ExaForge today is a one-shot batch client: Reader -> Task -> single chat-completion -> Writer, with Aegis launching vLLM endpoints. It has no tool calling, no multi-turn loop, no live health checking, and batches are barriers. The goal is to run thousands of real agent harnesses (OpenClaude first; Pi and Hermes later) against Aegis-served vLLM endpoints, with web search and custom tools. Agent-to-agent communication and skill sharing come later.

**The swarm machinery is workload-agnostic.** The first *example* workload (not part of the machinery) is `braceal/pdb_cds_miner` (private; readable with the existing `gh` auth as `ogkdmr`; do not copy its prompt/data into this repo's issues). It holds a 13.7 KB prompt (`pdb_cds_mining_prompt.md`, parameterized by `{PDB_ID}`), `pdb_codes.json` (261,031 PDB IDs), and `case_register.json` (36 hard cases, usable as a tuning/eval set). The agent must find the real CDS for each protein entity using RCSB, UniProt, ENA, NCBI E-utilities, Europe PMC/PMC, Zenodo and DNASU, translate and align it with code, and emit a per-entity JSON with evidence tier and provenance chain. This is embarrassingly parallel, one agent per PDB entry.

## Decisions already made
- Harness for milestone 1: **OpenClaude**. Pi and Hermes each get a separate GitHub issue.
- Placement: build **both** agents-on-separate-CPU-nodes and agents-co-located-on-vLLM-nodes.
- Agent comms and skill sharing: **deferred**. Write a GitHub issue plus a design sketch (below). No Lustre-heavy design; DAOS is a candidate.
- Name: keep **ExaForge** (swarm lives under it as `exaforge swarm ...`).

## Recommendation: one repo, placement chosen at launch time
Keep a single repository. About 80% of the code is shared: Aegis launch, `EndpointPool`, YAML config, checkpoint/resume, monitor, task registry, and the Lustre I/O helpers. Placement differs only in PBS topology and where the agent runner processes start. Two repos would duplicate that core and drift. Expose it as `swarm.placement: separate | colocated` in the YAML, with one `Placement` interface and two implementations. Split a package out later only if the swarm layer grows its own release cadence.

## Architecture
```
 work queue (sharded JSONL of items)          egress gateway (per-host rate limit + cache)
           |                                               ^
  exaforge swarm run --config swarm.yaml                   |
           |                                               |
   Placement (separate|colocated) --> PBS job(s) --> N x AgentRunner per node
                                                      |-- spawns harness subprocess (OpenClaude, headless)
                                                      |-- env: OPENAI_BASE_URL -> assigned vLLM endpoint
                                                      |-- workdir on node-local /tmp, results -> node-local, flushed in bulk
```

New package `src/exaforge/swarm/`:
- `harness/base.py`: `HarnessAdapter` ABC: `build_command(task, endpoint, workdir)`, `parse_result(workdir/stdout)`, `healthcheck()`. `harness/openclaude.py` is the first implementation. Pi and Hermes slot in later with no orchestrator changes.
- `runner.py`: per-node async supervisor that pulls task IDs, runs K harness subprocesses concurrently (K tuned by CPU/RAM), enforces per-task wall-clock and token budgets, kills and retries stragglers, and appends results to a node-local JSONL.
- `placement/separate.py`: launches vLLM via the existing `aegis_bridge`, then submits a second PBS job (CPU-only or low-priority) running runners, passing the endpoints file.
- `placement/colocated.py`: extends the Aegis PBS script so each vLLM node also starts runners that prefer their node's local endpoints (falling back to the pool).
- `scheduler.py`: endpoint assignment with sticky routing (an agent keeps one endpoint for its whole conversation, which preserves vLLM prefix cache). Replaces blind round-robin for the swarm path.
- `task.py`: generic `SwarmTask` interface: `render_prompt(item) -> str` and `validate_result(raw) -> result | error`. Built-in `TemplateSwarmTask` is configured entirely from YAML: a prompt-template file (placeholders filled from input record fields, e.g. `{id}`), an optional JSON Schema file for result validation (also passed to the harness via `--json-schema`), and the input field names. Custom tasks load by import path. Malformed output is quarantined, never dropped.
- `gateway/`: an egress proxy service (see risks) so 10k agents do not hammer NCBI/RCSB/UniProt directly.

Reuse, do not rewrite: `aegis_bridge.get_endpoint_pool` and the new `resolve_hf_token`, `EndpointPool` (add a background health re-probe loop; today `check_health` is only used by `exaforge status`), `CheckpointManager`, `config.py` discriminated-union pattern, `Monitor`, `lustre.atomic_write`.

## Product goal: release this as a general swarm launcher
**The user intends to release the swarm launcher and workflow-management tool publicly. Keep this in mind in every design decision.** The PDB-CDS miner is only an example proving it works. Other people must be able to bring a folder containing their code, prompts, templates and data and run a swarm job on our infrastructure, without editing ExaForge.

Consequences:
- The task abstraction is a first-class, documented public API, designed up front, not retrofitted.
- **Task bundle** (working design): a self-contained folder with a manifest `task.yaml` (name, prompt template, input file and field mapping, output JSON Schema, allowed tools, harness and resource settings, external hosts it needs, optional entry point for custom Python) plus its own prompts, templates and data. Run with something like `exaforge swarm run --bundle ./my_task --items items.jsonl --placement separate`. A bundle never imports from or is special-cased in `src/exaforge/`.
- Write `docs/writing-a-task.md` (how to integrate a new task, with the PDB example as the worked walkthrough) alongside the first implementation, and keep it current.
- Avoid facility lock-in where cheap: Aurora/Aegis specifics sit behind the `Placement` interface; assume stack drift (see Journal).
- Existing workload-specific tasks in `src/exaforge/tasks/` (card extraction, QA generation) contradict this and are to become bundles under `examples/` (pending confirmation of scope).

## Design rule: machinery vs. examples
Nothing in `src/exaforge/` (including `exaforge.swarm`) may reference a specific workload: no PDB, CDS, or UniProt names, prompts, schemas, ID formats or API hosts. Workloads live under `examples/<name>/` as config + prompt template + JSON Schema (+ optional custom `SwarmTask` code), selected by YAML. The PDB-CDS miner is `examples/pdb_cds_miner/`. Its prompt template is *not* vendored here (it belongs to a private, unpublished repo); the example's config points at a local clone via an env var or path.

## Phases
0. **Spikes (1 node, hours):** confirm the OpenClaude headless invocation (`--print`, JSON/stream-json output, tool allowlist; third-party sources only, so verify with `openclaude --help`), confirm it can talk to a vLLM `/v1` endpoint with tool calling (gpt-oss tool-call parser flags in the Aegis vLLM args), confirm outbound access from compute nodes via the ALCF proxy (`proxy.alcf.anl.gov:3128`, per the ALCF docs), and run the prompt on 3 to 5 cases from `case_register.json`.
1. **Single-node harness runner:** `HarnessAdapter` + OpenClaude + `AgentRunner`, 1 vLLM endpoint, 8 to 32 concurrent agents, PDB-CDS task and schema validation, scored by whatever eval set the task provides (for the PDB example, its case register).
2. **Placement: separate** across 16 nodes, then 100+ nodes. Add the egress gateway with caching and per-host token buckets before scaling.
3. **Placement: colocated**, same task, then A/B throughput and cost vs. separate.
4. **Production run** (example workload: PDB-CDS) over ~261k PDB entries (the initial run; confirmed scale): dedupe by entity sequence/UniProt first (one construct often serves dozens of entries), shard the queue, checkpoint per shard, aggregate results with provenance into the publishable dataset.
5. **Hardening:** endpoint death handling, harness hang/OOM supervision, resume, metrics.

## Agent-to-agent and skill sharing (deferred; issue + sketch only)
Constraint: thousands of agents must not hammer Lustre metadata. Sketch:
- **Tiered storage:** node-local `/tmp` for scratch; DAOS (Aurora's object store) for shared skills and message mailboxes; Lustre only for final bulk outputs.
- **Skills:** immutable, content-addressed skill bundles (hash-named objects) published once, read many; per-node read-through cache so a skill is fetched once per node, not once per agent.
- **Messaging:** a small number of broker processes on service nodes (NATS or Redis), or DAOS KV-backed mailboxes, with agents addressing by role/topic rather than point-to-point at 10k scale. Aggregate and batch writes.
- **Open questions:** consistency model for skill versions, trust/provenance for agent-authored skills, and DAOS API availability from the harness environment.

## GitHub issues to file (after plan approval; needs your OK on target repo, assumed `ogkdmr/ExaForge`)
1. Epic: ExaForge Swarm (10k-agent harness runs on Aurora), linking the issues below.
2. Pi harness adapter.
3. Hermes harness adapter.
4. Agent-to-agent comms and skill sharing (DAOS-backed design, includes the sketch above).
5. Egress gateway: rate-limiting and caching for external APIs (NCBI/RCSB/UniProt/Europe PMC).
6. Colocated placement mode (if you want it tracked separately from the implementation work).
Each issue gets a short problem statement, acceptance criteria, and links back to the epic.

## Risks and open questions
- **Rate limits are the real bottleneck.** NCBI E-utilities allows about 3 req/s (10 with an API key) per client. 10k agents behind one egress IP will be throttled or blocked, so the gateway, caching and request coalescing (dedupe identical lookups across agents) are mandatory, not optional.
- **Compute-node internet** is only available through the ALCF proxy; verify throughput and any policy limits with ALCF before scale-out.
- **Model capability:** gpt-oss-120b tool-calling reliability on a long, multi-step prompt is unproven; case_register.json is the eval. A stronger model may be needed for hard cases.
- **Scale mismatch (PDB-CDS example):** you mentioned "a couple million proteins"; the repo has 261k PDB IDs. The prompt is PDB-keyed, so proteins without a PDB entry need a UniProt-keyed prompt variant (new work, not in this plan).
- **Harness footprint:** OpenClaude is a Node process per agent; measure RAM/CPU per agent in Phase 0 to size K per node.
- Per-agent web search tool choice (which search API, key management) is still open; a keyless search or a self-hosted one avoids another secret.

## Verification
- Unit tests for `HarnessAdapter`, `AgentRunner` (fake harness subprocess), placement config validation, and `TemplateSwarmTask` (template rendering and schema validation with a toy task); keep the existing 190 tests green (`PYTHONPATH=src ~/.conda/envs/exaforge-env/bin/python -m pytest -q`).
- Phase 0/1 acceptance (machinery): the runner completes N toy-task items end to end against a real endpoint with schema-valid output and no orphaned processes. Example acceptance (PDB-CDS, not machinery): on the case-register cases the agent returns schema-valid JSON and the known-recoverable cases reach the documented tier.
- Scale acceptance per phase: failure rate, p50/p95 task time, gateway hit rate and 429 rate, endpoint utilization, and cost per entry, recorded by the `Monitor`.

## Journal
Newest last. Each entry: date, what was done, what was learned, what is next. Record failed attempts and surprises, not just successes.

### 2026-11-03: groundwork
- Repo `ogkdmr/ExaForge` made **private** (it was public when the epic/issues were filed; issues #8-#13 contain no private-repo content).
- Removed the journal-card extraction task (module, config class, registry entry, configs, `prompt.yaml`). Task registry now: generation, card_extraction, qa_generation.
- `JsonlReader` now skips non-object JSON lines in both `_build_index` and `read_by_ids` (previously only guarded in the index, so the crash would have moved to batch load).
- **HF token finding (Aegis, `AI-ModCon/BaseCAF_Aegis` main):** `hf_token` is `Optional[str] = None` in its config, so the YAML key can be omitted. `scheduler.submit_job` only tests truthiness and then runs `qsub -v HF_TOKEN`, which forwards the *submitting shell's* `$HF_TOKEN`; the YAML value is never used. So `aegis_bridge.resolve_hf_token` resolves `$HF_TOKEN` > `$HUGGING_FACE_HUB_TOKEN` > YAML, **exports it to `os.environ["HF_TOKEN"]`**, and returns `None` for placeholders so Aegis skips `-v`. Note `pyproject.toml` pins Aegis at commit `21d6f73`; this reading is of current `main` and the pinned commit should be re-checked before relying on it.
- Tests: 193 passing (`PYTHONPATH=src ~/.conda/envs/exaforge-env/bin/python -m pytest -q`).
- Next: Phase 0 spikes.

### 2026-11-03: Phase 0, spike A (headless OpenClaude) done; spikes B/C staged
- Environment: this is an Aurora UAN (`aurora-uan-0011`); `openclaude` 0.1.7 (npm `@gitlawb/openclaude`), Node 24 present. Login-node egress to RCSB works (HTTP 200). The shell exports `CLAUDE_CODE_USE_OPENAI=1`, `OPENAI_BASE_URL` (a local Argo proxy), `OPENAI_MODEL`: any subprocess spawned by the runner must override these explicitly.
- **Verified headless invocation** (against a mock OpenAI server, `scratchpad/mock_openai.py`):
  `echo "<prompt>" | env CLAUDE_CODE_USE_OPENAI=1 OPENAI_BASE_URL=http://<ep>/v1 OPENAI_API_KEY=x OPENAI_MODEL=<model> openclaude -p --bare --output-format json --no-session-persistence --permission-mode bypassPermissions --tools Bash`
  Result: 2-turn tool loop (tool call -> tool result -> final text), exit 0, clean one-line JSON (`result`, `num_turns`, `usage`, `total_cost_usd`, `session_id`), ~3 s wall, **~238 MB peak RSS per agent** (so ~100 agents/node is ~24 GB; CPU and the egress gateway will bind before RAM).
- Gotchas: `--tools <tools...>` is variadic and swallows a positional prompt (error "Input must be provided..."): **feed the prompt on stdin**. Requests are streaming (`stream: true`) and send OpenAI `tools`; the vLLM endpoint must support streaming tool calls. `--bare` skips CLAUDE.md/hooks/keychain, which is what we want for a swarm. Also available: `--json-schema` (structured output, candidate for the PDB-CDS result), `--max-budget-usd`, `--tools ""`.
- Staged, **not yet submitted** (costs node-hours; awaiting approval):
  - `scripts/spike_compute_egress.pbs`: 1 node, 5 min, debug queue; probes RCSB/UniProt/NCBI/ENA/EuropePMC/Zenodo directly and via `proxy.alcf.anl.gov:3128`.
  - `configs/aegis_configs/swarm_spike_aegis.yaml`: 1 x gpt-oss-120b (TP=4) with `--enable-auto-tool-choice --tool-call-parser openai`. The parser flag must be verified against the pinned vLLM.
- Still open in Phase 0: compute-node egress result; vLLM tool-calling with gpt-oss (streaming + parallel tool calls); web-search tool choice; 3-5 `case_register.json` cases end to end.

### 2026-11-03 (later): token handling corrected, Aegis relocated, spikes submitted
- **Correction to the earlier HF-token entry.** Reading the *local* Aegis checkout (`~/phd/Aegis`, fork of `AI-ModCon/BaseCAF_Aegis`): `config_to_yaml` serialises `config.hf_token` into the PBS script and the job's `.aegis_config.yaml` under `local_runs/` (secret on disk), and inside the job `config.hf_token or $HF_TOKEN` means a config value, even the `<TOKEN>` placeholder, **shadows** the env var. The CLI also passes `hf_token=None` to `submit_job` when the config has one, so `qsub -v HF_TOKEN` is skipped. Fix in `aegis_bridge.launch_aegis`: resolve the token first, set `aegis_cfg.hf_token = None` before `generate_pbs_script`, export `$HF_TOKEN`, and pass the token only to `submit_job` (forwards via `-v HF_TOKEN`). Test `TestLaunchTokenHandling` covers it. Placeholders in configs are now harmless for the ExaForge path but should be removed (omit the key) for direct `aegis submit` use. 194 tests pass.
- **Aegis moved** from `~/Aegis` to `~/phd/Aegis`. The editable install in `exaforge-env` pointed at the old path (`import aegis` failed, so PBS jobs would fail at `aegis launch`). Repaired by rewriting `.../site-packages/__editable__.aegis-0.1.0.pth` to `/home/ogokdemir/phd/Aegis/src` (backup: `local_runs/aegis_editable.pth.bak`). Other configs under `configs/` still reference `/home/ogokdemir/Aegis/...` paths (conda pack, aegis_env) and need updating before reuse.
- **PBS limit:** the debug queue enforces a per-user cap on jobs in `Q` state (`would exceed queue generic's per-user limit of jobs in 'Q' state`), so spikes must be submitted one at a time.
- **Submitted:** egress probe job `9037231` (1 node, 5 min, debug). vLLM spike (`swarm_spike_aegis.yaml`, 1x gpt-oss-120b TP=4, tool calling on) queued behind it via a background waiter. The vLLM job runs `sleep infinity`: **`qdel` it when finished**.
- **Capacity reasoning (to be replaced by measurements):** nodes fit 3 gpt-oss-120b instances (TP=4 over 12 tiles). 10k agents / (256 nodes x 3) is about 13 agents per instance, and agents are mostly idle waiting on tools/network, so concurrent requests per instance are far below agent count. "100 agents/node" earlier was only the harness-process RAM ceiling, not a vLLM throughput claim. The real constraints are prefill load (long prompt + growing context; rely on prefix caching and sticky routing) and decode tokens/s per instance. Spike B should measure tokens/s and concurrency at which per-step latency degrades.

### 2026-11-03 (later still): spike C, compute-node egress
- Job `9037231` (node `x4219c1s1b0n0`): **208 logical CPUs, 1134 GB RAM** per node.
- **Via the ALCF proxy (`proxy.alcf.anl.gov:3128`) all six APIs returned HTTP 200** from a compute node: RCSB 0.12 s, NCBI E-utilities 0.12 s, UniProt 0.53 s, ENA 0.66 s, Europe PMC 0.69 s, Zenodo 0.41 s (single requests).
- The "direct (no proxy)" block printed nothing: **script bug** (`env -u ... probe` cannot call a shell function). Fixed to a subshell; direct access is unverified, but the proxy is the supported path and the Aegis PBS template already exports the proxy variables. Agent-runner PBS jobs must export the same variables.
- Implications: compute-node egress is viable. These were single requests; **proxy throughput and rate behaviour under thousands of concurrent agents is untested** and still motivates the egress gateway (#11). With 208 CPUs per node, CPU (not the 1.1 TB RAM) bounds harness count per node (Node processes are CPU-bursty).
- Spike B job `9037246` still queued at time of writing.

### 2026-11-03 (later): PDB-CDS miner is an example, not machinery
- Decision (user): the CDS miner is extrinsic to the swarm. Restructured the plan: generic `SwarmTask`/`TemplateSwarmTask` in `exaforge.swarm`; PDB specifics only under `examples/pdb_cds_miner/` (config, output JSON Schema, README). Prompt template not vendored (private upstream repo); referenced by path/env var. Added the "machinery vs. examples" design rule above.
- Commits so far are atomic (reader fix, journal-task removal, HF-token handling, gitignore); author `ogkdmr <ogokdemir@uchicago.edu>`, no co-author trailers (user preference).

### 2026-11-03 (later): release goal, miner vendored
- **Release goal recorded** (see "Product goal" above): the swarm launcher is to be released; the CDS miner is an example; users bring a folder (code, prompts, templates, data) and run a swarm job. Task abstraction and docs are first-class.
- Vendored the miner prompt, 261,031-ID list and 36-case register into `examples/pdb_cds_miner/` (from `braceal/pdb_cds_miner` @ `fc77bc4`).

### 2026-11-03 (later still): spike B FAILED, Aurora stack drift (job 9037246, deleted)
User context: Aurora's software stack is updated frequently and often breaks user environments; **design for drift, never assume a stack.**
- **Symptom:** the vLLM instance from the known-good Feb/April conda pack (`vllm_oss_conda_pack_01082026.tar.gz`, vLLM 0.11.1rc6, torch 2.9.1a0 + IPEX) crashed at startup: `OSError: libmkl_intel_lp64.so.2: cannot open shared object file`. Aegis then polled 600 s, timed out, **deleted the instance script, and left the job sleeping until walltime** (no fail-fast).
- **Root cause (verified on the node):** the pack ships **no MKL**; it relied on the system oneAPI libraries being on `LD_LIBRARY_PATH` via the old default stack. The April run used `/opt/aurora/25.190.0` (oneAPI 2025.2), now **removed**; `/opt/aurora` holds only `26.26.0` (oneAPI 2025.3) and `26.181.0` (oneAPI 2026.1), `default` -> 2026.1. The instance script also hard-codes `OCL_ICD_SO=/opt/aurora/25.190.0/...`, now dangling.
- **Partial fix, proven:** adding `/opt/aurora/26.26.0/oneapi/mkl/2025.3/lib` and `/opt/aurora/26.26.0/oneapi/2025.3/lib` to `LD_LIBRARY_PATH` makes `import torch` succeed and see all 12 XPU tiles.
- **Next failure:** with that, vLLM engine start failed in Triton JIT (`InductorError: OSError: .../26.181.0/spack/.../intel-oneapi-runtime-2026.1.0-.../lib/libsycl...`): the job shell loads oneAPI **2026.1** while the pack and torch/IPEX were built for **2025.x**, and my hand-patch mixed 26.26.0 libs with 26.181.0 modules. Needs one consistent stack, not a patched path.
- **Not done, needs a decision:** (a) find the module set that matches the pack (try pinning `oneapi/release/2025.3.0` / the 26.26.0 stack explicitly in the job), (b) rebuild the conda pack against the current stack, or (c) use an ALCF-provided vLLM/frameworks environment. The fix for (a)/(b) belongs in the Aegis job template (`~/phd/Aegis`, separate repo), not in ExaForge.
- **Spike B result:** tool calling against vLLM remains **unverified**. Spike A (OpenClaude headless tool loop against a mock endpoint) and spike C (egress) are unaffected.
- **Design consequences for the swarm (add to Phase 0/5):** (1) a **preflight** step that records the Aurora stack version/modules and checks the library and device environment on a node (torch import + XPU count) before any large launch; (2) **fail fast**: abort the PBS job when no instance becomes healthy instead of sleeping to walltime; (3) never hard-code `/opt/aurora/<version>` paths; (4) pin the stack explicitly in the job and log it with every run so results are reproducible.
- Cost note: two debug jobs (1 node each, ~5 and ~14 min) charged to ModCon.

### 2026-11-03 (night): core cleaned of workloads; task loader and guide; new vLLM route found
- **Core is now workload-free.** Added `CustomTaskConfig` (`name: custom`, `class_path: "module:Class"`, `search_path`, `params`) and `exaforge.tasks.loader.load_task_class` (unique module names so two folders can both ship `task.py`; folder added to `sys.path`; must subclass `BaseTask`). Moved card extraction and Q/A generation out of `src/exaforge/` into `examples/card_extraction/` and `examples/qa_generation/` (code, configs, tests; history preserved with `git mv`). Core `tasks/` now holds `base.py`, `generation.py` (generic), `loader.py`. `pytest` testpaths include `examples/`; example test files need unique names (collision lesson). 202 tests pass.
- **`docs/writing-a-task.md`** documents the folder-based task interface that exists today; the manifest-based swarm bundle (`task.yaml`) is still to be built and the guide says so.
- Leftovers to tidy: `configs/aegis_configs/model_card_aegis.yaml` belongs to the card example; the example configs still contain stale `/home/ogokdemir/ExaForge/...` absolute paths.
- **New vLLM route (instead of hand-rebuilding the pack):** `module spider frameworks` lists `frameworks/2025.3.1` and `frameworks/2026.1.0` (the latter is **not** in the default `module avail`, and `frameworks` without a version no longer loads). `frameworks/2026.1.0` (`/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0`, 17 GB conda env, Python 3.12.12) ships **vLLM 0.26.1.dev0 (XPU), vllm-xpu-kernels, torch 2.13.0a0, triton-xpu 3.7.2, openai_harmony**, built for the current oneAPI 2026.1 stack, which is what the old pack lacked. Caveat when probing: `module load ... | tail` runs in a subshell and silently drops the environment.
- **Spike B retry** (`scripts/spike_vllm_frameworks.pbs`, `scripts/vllm_probe.py`): first run (9037336) died instantly: non-login bash could not `module load`; fixed with `#!/bin/bash -l`. Resubmitted as 9037346. It preflights torch + XPU count, serves gpt-oss-120b TP=4 with `--enable-auto-tool-choice --tool-call-parser openai`, **fails fast** with a log tail, then runs the tool-call smoke test, a headless OpenClaude loop, and a concurrency benchmark (1/8/32/64 concurrent, ~3000-token prompts, 256 new tokens).
- **Conda pack decision (user asked for a new pack):** build it from this validated env only after the module route is proven on a node; staging a pack to node-local `/tmp` still matters at 100+ nodes (avoids a filesystem import storm), but a pack of a 17 GB ALCF-managed env must be tested for relocatability and still needs the matching `oneapi/release/2026.1.0` module loaded on the node. Pending the job result.

### 2026-11-04 (00:00): spike B PASSED with ALCF frameworks vLLM (job 9037346, 1 node, ~4.5 min)
- **Stack:** `module load frameworks/2026.1.0` (oneAPI 2026.1) in a login shell; preflight saw **12 XPU tiles**; vLLM 0.26.1.dev0, torch 2.13.0a0. Serving gpt-oss-120b TP=4 straight from the `/flare/datasets/...` snapshot (`b5c939de`, no staging to `/tmp`): **healthy in 100 s**. Flags: `--enforce-eager --dtype bfloat16 --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser openai --distributed-executor-backend mp`, `ZE_AFFINITY_MASK=0,1,2,3`.
- **Tool calling works** through the OpenAI API for gpt-oss: non-streaming PASS, streaming PASS (`get_weather {"city":"Paris"}`).
- **Real OpenClaude tool loop works** against the endpoint: 2 turns, result `swarm-ok`, 13.9 s wall (3.8 s API). Caveat: OpenClaude reports 0 tokens/0 cost (no usage via streaming), so token accounting must come from vLLM metrics or our own logs, not the harness JSON.
- **Throughput, one TP=4 instance, ~3000-token prompts sharing a prefix, 256 new tokens (eager mode):**

  | concurrent | completion tok/s | per-request tok/s | latency p50 / p95 |
  |---|---|---|---|
  | 1 | 26 | 26.0 | 5.3 s / 6.1 s |
  | 8 | 175 | 24.9 | 6.5 s / 8.1 s |
  | 32 | 711 | 24.5 | 6.9 s / 8.4 s |
  | 64 | 1297 | 22.8 | 7.4 s / 8.7 s |

  No errors; **throughput still scaling near-linearly at 64 and not saturated**: the knee is above 64, so rerun with 128/256/512. Per-request speed only fell about 12% from 1 to 64 concurrent. Prefix sharing across requests probably flatters prefill; real agent contexts diverge, so treat these as an upper bound for prefill-heavy work and re-measure with unique prompts.
- **Capacity read (extrapolation, NOT measured):** 3 instances/node were not tested together (shared CPU/memory). If each held ~1300 tok/s, 256 nodes x 3 gives O(10^6) tok/s aggregate. A 10k-agent swarm emitting ~300 tokens per step every ~15 s needs ~2x10^5 tok/s, so the model tier looks adequate; the likelier limits are external API rate limits, harness CPU, and prefill with long diverging contexts.
- **Conda pack:** not needed for a single node (the env loads from `/opt/aurora` and the weights from Lustre in 100 s). Open question is **startup behaviour at 16-256 nodes** (shared-filesystem import storm from `/opt/aurora/...` and 122 GB of weights from Lustre per instance); test at 16 nodes before deciding to pack/stage. If staging is needed, pack `frameworks_2026.1.0` and test relocation, with `oneapi/release/2026.1.0` still loaded.
- **Aegis integration still to do (in `~/phd/Aegis`, user's repo):** its job template stages the old conda pack and hard-codes old oneAPI paths; add a `module load frameworks/<ver>` mode (pinned, logged) and a fail-fast abort. Until then the swarm launcher can use its own PBS template with the same recipe as `scripts/spike_vllm_frameworks.pbs`.
- **Phase 0 status:** A (headless harness) done, B (vLLM + tool calling + load) done, C (compute-node egress) done. Remaining: web-search tool choice and a real prompt on a few case-register cases; both belong with the Phase 1 runner.

### 2026-11-04: end-of-day wrap-up and resume notes
- **Resume this conversation:** session id `9dfb9090-334a-4f5b-945c-636149a07f62` (`claude --resume 9dfb9090-334a-4f5b-945c-636149a07f62`, run from `~/postdoc`). The transcript lives under `~/.claude/projects/-home-ogokdemir-postdoc/`.
- **Issues filed today (all in this private repo):** epic #13; Pi #8; Hermes #9; comms/skill sharing #10; egress gateway #11; co-located placement #12; **Aegis stack/pin/fail-fast #14**; **conda pack for MPI-broadcast staging #15**. (The `ogkdmr/Aegis` fork has issues disabled and is public, so Aegis work is tracked here.)
- **Correction to the pack decision:** the entry above suggested the pack might be unnecessary. That is wrong for the target scale: Aegis stages the env to node-local `/tmp` via an MPI broadcast so thousands of nodes do not import from a shared filesystem. One node loading from `/opt/aurora` proves nothing about 256+ nodes. Issue #15 is a prerequisite for large launches.
- **State of the repo:** all work committed and pushed to `origin/main` (24 commits from `ogkdmr`, no co-author trailers). 202 tests pass. HF token is read from `$HF_TOKEN` and never persisted. No PBS jobs running; ModCon debug-queue spend so far: egress probe (~5 min), failed vLLM job (~14 min), failed frameworks job (instant), successful spike B (~4.5 min), all 1 node.
- **Next, in order:**
  1. Phase 1 single-node runner: `HarnessAdapter` + OpenClaude subprocess supervisor + generic `TemplateSwarmTask` driven from a task folder (`task.yaml` manifest), proven with `examples/pdb_cds_miner/`. Prompt on **stdin**; override `OPENAI_BASE_URL`/`OPENAI_MODEL`/`CLAUDE_CODE_USE_OPENAI` explicitly; use `--bare --output-format json --no-session-persistence`; parse token usage from vLLM, not the harness.
  2. Rerun the vLLM benchmark at 128/256/512 concurrency, with unique (non-shared-prefix) prompts, and with 3 instances per node at once, to find the real knee.
  3. #15 conda pack and 16-node staged startup test; #14 Aegis changes (user's repo).
  4. Web-search tool choice (keyless or self-hosted preferred); egress gateway (#11) before any scale-out.
  5. Move `configs/aegis_configs/model_card_aegis.yaml` into the card example and fix stale `/home/ogokdemir/ExaForge/...` paths in example configs.
- **Gotchas to remember:** system `python3` on the UAN is ancient (use `~/.conda/envs/exaforge-env/bin/python`); the debug queue allows one queued job per user; `module load X | tail` silently drops the environment; the PBS job script must be `#!/bin/bash -l`; `/tmp` on the UAN is not visible from compute nodes; two example test files may not share a basename.

### 2026-11-06: 16-node startup + tool-calling test PASSED (job 9045850, 16 nodes, ~5 min, debug-scaling)
- **Setup:** 48 instances (3 per node, TP=4, tiles 0-3/4-7/8-11, ports 8000-8002) of gpt-oss-120b from `frameworks/2026.1.0` loaded **directly from `/opt/aurora`**, weights straight from Lustre; **no conda pack, no MPI-broadcast staging** (baseline for #15). Scripts: `scripts/spike_vllm_multinode.pbs`, `scripts/vllm_node.sh`. Results were in `local_runs/spike_c16_9045850/` (git-ignored).
- **Startup:** all 16 nodes reported after 160 s; **48/48 instances healthy, time-to-healthy min 136 s / median 141 s / p90 146 s / max 151 s**, zero failures. Only ~40% slower than the single-node 100 s, so a shared-filesystem import storm did **not** appear at 16 nodes. This does not show it holds at 128-256 nodes; #15 stays a prerequisite for that scale.
- **Tool calling at scale:** smoke test (streaming + non-streaming) from the head node against **all 48 endpoints: 48/48 PASS** (also proves cross-node reachability over the HSN). A headless OpenClaude loop against a **remote** endpoint passed: 2 turns, `swarm-ok`, 15.2 s.
- **Three co-located instances busy at once (32 concurrent requests each, ~3000-token prompts, 256 new tokens, eager mode):** per instance **510-546 tok/s (median 525)**, p95 latency max 11.7 s, **0 errors**, tight spread across all 48. Versus a lone instance at the same concurrency (711 tok/s, p95 8.4 s) each instance gets ~26% less, but a node delivers ~1575 tok/s, **~2.2x one instance**, so packing 3 per node is clearly worth it. **Aggregate across 16 nodes: ~25,300 completion tok/s.**
- **Caveats:** shared-prefix prompts flatter prefill; only concurrency 32 was tested; `--enforce-eager`. The single-instance knee above 64 concurrent is still unknown.
- **Capacity read (now partly measured):** 256 nodes x 3 instances at ~525 tok/s each is ~400k tok/s if scaling stays linear (unmeasured); the earlier rough demand of ~200k tok/s for 10k agents fits with ~2x headroom, assuming agent steps of ~300 tokens every ~15 s.
- **Cost:** 16 nodes for ~5 minutes of walltime on ModCon.
- **Next:** (1) Phase 1 single-node runner as planned; (2) scale the same test to 64-128 nodes and, if startup degrades, build/stage the pack (#15); (3) benchmark higher concurrency with unique prompts; (4) Aegis changes (#14).

### 2026-12-03: Ergo as a swarm backend (#19), branch `ergo-backend` (no node jobs run)
Worktree `~/wt/exaforge-ergo`, branch `ergo-backend` off main `1a2dd19`, draft PR to main. Aegis's new per-model fields come from its `ergo-support` branch (`~/wt/aegis-ergo`, in progress in parallel); everything Aegis-facing here is written against that contract and is untested against it.
- **Done:**
  - *Client and records (src/):* `ChatResponse` gains `reasoning` (`message.reasoning_content`, or `message.reasoning` as vLLM >= 0.11 names it) and `usage` (`prompt_tokens`, `completion_tokens`, plus `reasoning_tokens` if the server reports `completion_tokens_details`). `OutputRecord` gains the same optional fields; the JSONL writer emits them only when set, and a task's metadata key of the same name wins. The orchestrator puts them on the **first** record built from a response, so fan-out tasks (Q/A example) neither repeat the reasoning nor double-count tokens. The task API is unchanged. **Behaviour change to review:** any server that returns reasoning/usage (gpt-oss through vLLM does) now adds those two keys to records; existing keys and values are untouched. An opt-out would need a config field (`config.py` was left alone on purpose).
  - *Probe:* `vllm_probe.py smoke --expect-reasoning` also asks "17*23" streaming and not, and requires the answer in `content`, non-empty reasoning in its own field, the reasoning not repeated in content, and no `<ctrl`/`<eos>`/`<bos>`/`<|` text in any response (tool-call responses included). It defaults to `--max-tokens 2048`, since the reasoning counts against it. Without the flag, smoke sends the same requests as before (checked against main's script).
  - *Spike scripts:* `vllm_node.sh` and `spike_vllm_multinode.pbs` take the model from a preset, `ENV_FILE` (`scripts/presets/gpt-oss.env` is the default; `ergo.env`): `MODEL_DIR`, `SERVED_MODEL_NAME`, `INSTANCES_PER_NODE`, `TILES_PER_INSTANCE`, `VLLM_ARGS`, optional `NUMA`/`PREWARM`/`PORT_START`/`SMOKE_ARGS`/`SPIKE_TAG`. Instance k gets tiles k*T..k*T+T-1 and port 8000+k; `EXPECT` is nodes x instances per node. `DRY_RUN=1` prints the plan; the job runs that check before `mpiexec`, fails fast on a bad layout, and saves it as `plan.txt`. The gpt-oss preset gives today's three commands word for word (only `--port` moved), plus `numactl` socket 0, the harmony pre-warm and `local_runs/spike_c16_<jobid>`. The Ergo preset is `serve_ergo.sh`'s recipe: 1 x TP=4 x PP=3, no numactl, `--dtype` or `--trust-remote-code`, `--expect-reasoning` smoke, and `ERGO_GRAPHS=1` for XPU decode graphs.
  - *Aegis configs:* `configs/aegis_configs/ergo.yaml` (1 node, debug) and `ergo_16.yaml` (16, debug-scaling). The fields used are `frameworks_module`, `pipeline_parallel_size: 3`, `env`, `dtype: null`, `trust_remote_code: false`, `enforce_eager: true`, `numa: none`, `prewarm: []`, and `startup_timeout: 1800` (global and per model), with the plain checkpoint dir as `model_source` and `model: ergo` as the served name. The serve flags go in `extra_vllm_args`. The graphs variant is commented out until the template's quoting of a JSON argument is confirmed.
  - Tests: 202 -> 240 passing. Dry-run tests check the masks, ports, EXPECT and commands for both presets, and that the Aegis config and the Ergo preset describe the same server. Also checked on the login node, not committed: the real (non-dry) launcher and job-script paths with stub `module`/`vllm`/`numactl`/`curl`/`python`/`mpiexec`. That covered launch, health polling, endpoints, the smoke `xargs` line (`ergo --expect-reasoning`), the bench and teardown, with no leftover processes. The real preflight on the UAN correctly failed fast with 0 XPU tiles.
  - An independent review (separate agent, stubbed end-to-end runs of main's and this branch's job scripts) found no defects in the scripts, probe or src. The default preset matches main apart from log wording, `plan.txt` and two extra exported variables (`ENV_FILE`, `FRAMEWORKS_MODULE`; nothing in vLLM reads them), and no-flag probe requests are byte-identical to main's. Its one real finding is the `ERGO_PLUGIN` default above, now also in the README. A follow-up commit makes `VLLM_ARGS` split on newlines too (`read -a` stopped at the first line).
- **Learned:**
  - vLLM 0.26.1.dev (frameworks/2026.1.0) chat completions return `message.reasoning` and `delta.reasoning`; `reasoning_content` survives only as a deprecated *input* alias. Chat `usage` has no `completion_tokens_details`, so **reasoning tokens are not broken out but are included in `completion_tokens`**; only the Responses API reports `output_tokens_details.reasoning_tokens`. Budgets should use `completion_tokens`.
  - **The `ergo` tokenizer and reasoning/tool parsers exist only on Ergo-Aurora-Deploy branch `chat-features` (`~/ergo-chat/plugin`).** `~/ergo/plugin` (main) registers only the model, so with these flags `vllm serve` cannot start. Both configs point at `~/ergo/plugin` (as asked) with a NOTE; the preset takes `ERGO_PLUGIN=` to override.
  - `module load frameworks/2026.1.0` sets `CCL_PROCESS_LAUNCHER=pmix` (and `ZE_FLAT_DEVICE_HIERARCHY=FLAT`). vLLM's mp workers need `None`, so it must be exported *after* the module load, and the Aegis `env` sets it explicitly. Aurora sets `BASH_ENV=/usr/share/lmod/lmod/init/bash`, which is why the non-login `bash vllm_node.sh` started by `mpiexec` can still `module load`.
  - **Compute-node `/tmp` is a DRAM-backed tmpfs of 540 GB (503 GiB, `mpol=interleave:0-1`; `/dev/shm` is another of the same size, on 1134 GB RAM), and the Ergo checkpoint is 626.1 GB.** Staging the whole directory to `/tmp/Ergo`, as the plain-directory `model_source` contract says, cannot fit. This is #18 item 1 ("fail early if it won't fit"); the Aegis staging work has to settle where Ergo goes before `ergo.yaml` can launch. (Source: node facts of job 9158521.)
  - Ergo checkpoint `config.json`: `torch_dtype: bfloat16`, no `auto_map`, 64 query / 8 KV heads, `max_position_embeddings` 1,048,576.
  - Ergo serve probe job 9158521 (Ergo-Aurora-Deploy `pbs_serve_probe.sh`; run separately, not from this branch) used the same flags as the preset (eager, loading from Lustre). It was healthy after 560 s. Content and reasoning were split, streaming and not; chat tool calls and the tool loop passed; main's `vllm_probe.py smoke` passed; OpenClaude finished 2 turns. The `chat_template_kwargs: {enable_thinking: false}` check failed (content came back null). Shared-prefix 3000-token prompts with 256 new tokens gave 10.8 / 69.5 / 182 / 297 completion tok/s at 1 / 8 / 32 / 64 concurrent, with 0 preemptions.
  - **Capacity (#19 item 5):** one Ergo instance per node gives ~182 tok/s at 32 concurrent, against ~1575 tok/s per node for 3 co-located gpt-oss-120b instances at 32 each (2026-11-06), so about 8.7x less per node. That run had no unique prompts and no long contexts; size swarm runs with #22.
- **Next (node validation, user-run; exact commands are in the PR):** (1) gpt-oss regression with the default preset on 16 nodes (compare with job 9045850); (2) the Ergo preset on 1 node, with `ERGO_PLUGIN=/home/ogokdemir/ergo-chat/plugin` until `chat-features` merges, which includes `smoke --expect-reasoning` on the endpoint; (3) once Aegis `ergo-support` lands: check that it passes `--pipeline-parallel-size` from the field, how it quotes `extra_vllm_args` (for the graphs JSON), whether its `env` overwrites or prepends `PYTHONPATH`, and the staging target (the `/tmp` size above), then launch `ergo.yaml` and `ergo_16.yaml`; (4) #19 acceptance: 16 Ergo endpoints via Aegis, the probe passing on all, and one OpenClaude task end to end.

### 2026-12-03: Phase 1 machinery built (branch `swarm-phase1`, draft PR to main)
- **Done** (worktree `~/wt/exaforge-swarm`, branch `swarm-phase1` off main `1a2dd19`; nothing submitted to PBS). New package `src/exaforge/swarm/`, single node only:
  - `task.py`: the public task-bundle API. `task.yaml` manifest (pydantic, unknown keys are errors), `SwarmTask` (`item_id`, `render_prompt`, `validate_result`, `harness_schema`), `TemplateSwarmTask`. **Only placeholders declared in `prompt.fields` are substituted**, so the PDB prompt's literal `{entity_id}` and JSON braces survive. Answers are parsed as JSON (whole text, last fenced block, or outermost span). `jsonschema` is not a dependency, so a small built-in validator covers common keywords (incl. local `$ref`) and **rejects unsupported keywords when the bundle loads**. Custom code loads via `entry_point` (reuses `tasks.loader`, split into a generic `load_class`).
  - `harness/`: `HarnessAdapter` ABC (`build_command`, `parse_result`, `healthcheck`, `check_tools`) plus `openclaude` (the verified invocation), `claude_code` (#21) and `codex` (#20). Every adapter builds its env from the parent env **minus `OPENAI_*`/`ANTHROPIC_*`/`CLAUDE*`/`CODEX_*`**, then sets its own values, adds the endpoint host to `no_proxy`/`NO_PROXY`, and (OpenClaude, Claude Code) gives each agent an empty `HOME`; Codex gets a per-agent `CODEX_HOME` with a generated `config.toml` (custom provider, `wire_api = "responses"`, `approval_policy = "never"`, `sandbox_mode = "workspace-write"` with network on).
  - `scheduler.py`, `endpoints.py` (#22): per-endpoint `KVCapacity` (pool bytes, bytes/token or a dense-attention formula, fixed per-sequence bytes, max context, safety factor). Admission keeps sum(per_sequence + expected_context x bytes/token) within pool x safety; otherwise the agent waits or spills; retries prefer the agent's previous endpoint (sticky). Optional live signal from `/metrics` behind a `MetricsSource` protocol (`VLLMMetricsSource`): admission pauses while `vllm:kv_cache_usage_perc >= max_kv_usage` or `vllm:num_preemptions_total` grew. Ergo numbers in tests: 16 agents per 136 GiB node at 128K context, 98 per 800 GiB endpoint. `--endpoints` takes a plain Aegis file or a YAML (model, capacity, metrics).
  - `runner.py`: `AgentRunner`, K concurrent harness subprocesses, each in a new session with its own workdir under node-local temp. Wall clock: SIGTERM then SIGKILL to the group. The token budget is checked on exit against harness-reported usage. Retries (bounded) for `timeout`/`failed`/`malformed`; `invalid` and `budget_exceeded` are final. Each item ends as exactly one line in `results.jsonl` (ok) or `quarantine.jsonl` (everything else, raw stdout kept), plus `summary.json`. Re-running resumes from `results.jsonl`. **Cleanup after every attempt**: kill the process group, then sweep `/proc/*/environ` for the attempt's `EXAFORGE_SWARM_AGENT` marker. That catches `setsid` children: with the sweep disabled, the orphan tests fail.
  - `placement/`: `Placement` interface; `local` works, `separate`/`colocated` raise a clear NotImplementedError (Phase 2/3). `job.py`: serialisable `SwarmJob` (written to `--out` as `job-<run_id>.yaml`). CLI `exaforge swarm run --bundle --items --endpoints --harness [-k] [--out] [--model] [--timeout] [--max-tokens] [--max-retries] [--limit] [--keep-workdirs] [--harness-bin] [--no-preflight]`. Preflight drops endpoints failing `GET /health` (httpx with `trust_env=False`) and reads the model from `/v1/models` if not given. SIGTERM cancels cleanly.
  - `examples/toy_echo/`: worked example (Bash reverses a word; the custom check rejects answers made up without running the tool) with an Ergo endpoints example. `docs/writing-a-task.md` now documents the bundle API; README has an `exaforge swarm` section.
  - Tests: 347 pass and 2 are skipped by default (202 existing + 145 new swarm tests; `tests/swarm/` uses a fake harness script that mimics both output formats and can hang, crash, be malformed, flaky, leak orphans or report huge usage). The 2 skipped form the opt-in `tests/swarm/test_real_harness.py` (`EXAFORGE_SWARM_REAL_HARNESS=1`), which runs the installed `openclaude`/`claude` through the CLI against a loopback mock endpoint.
- **Verified here (login node, no GPU, loopback mock of the Messages and chat-completions APIs):** real Claude Code 2.1.335 and OpenClaude 0.1.7 through `exaforge swarm run` on the toy bundle, 8/8 ok each, K=4/8. The Bash tool really ran (the toy check), with a dead `HTTPS_PROXY` set, and an inherited `ANTHROPIC_AUTH_TOKEN` never reached the endpoint. Codex: not installed, so only unit tests.
- **Learned:**
  1. zsh does not word-split `$VAR`, so my first `env $UNSETS claude ...` probe silently unset nothing, and Claude Code sent the inherited `ANTHROPIC_AUTH_TOKEN` as `Authorization: Bearer` to the endpoint. Build harness envs as dicts, never with shell `env -u` lists.
  2. **`--bare` (both CLIs) silently cuts the built-in tools to Bash, Edit, Read.** So the Claude Code adapter does not use `--bare` (isolation comes from the per-agent `HOME`/`CLAUDE_CONFIG_DIR`), OpenClaude keeps the verified `--bare`, and both warn when the allowlist names other tools. Without `--bare` Claude Code adds a `DeferredToolPlaceholder` tool unless `ENABLE_TOOL_SEARCH=false`.
  3. With `HTTP(S)_PROXY` set, both CLIs route the model call through the proxy unless the host is in `NO_PROXY` (dead proxy: zero requests reached the mock).
  4. What Claude Code sends: `POST /v1/messages?beta=true`, `x-api-key`, betas `claude-code-20250219,interleaved-thinking-2025-05-14,effort-2025-11-24` (`context-management` and `thinking-token-count` too unless `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`), body `thinking: {type: adaptive}`, `output_config: {effort: high}`, `max_tokens: 32000`. vLLM 0.26.1.dev0 (frameworks/2026.1.0) `AnthropicMessagesRequest` ignores unknown fields such as `thinking`, maps `output_config.effort` to `reasoning_effort` and `output_config.format` to structured output, and serves `/v1/messages/count_tokens`.
  5. OpenClaude sends no `stream_options`, hence zero usage from vLLM. vLLM 0.26.1.dev0 has `--enable-force-include-usage`, which should fix this (untested on a node). `--permission-mode dontAsk` + `--allowedTools Bash` runs Bash non-interactively in Claude Code.
- **Next:** (1) on a node, run the toy swarm against Ergo with `claude_code` and `openclaude` (README command) and record the result; (2) install Codex, run the opt-in test, then the toy against `/v1/responses`; (3) the PDB bundle (`task.yaml` + output schema) and case-register runs; (4) measure the real per-agent context (harness system prompt + tools + task) for `expected_context_tokens`, and take the pool size from vLLM (`vllm:cache_config_info` / "GPU KV cache size" log line) instead of by hand; (5) Phase 2 `separate` placement.
- **Open risks:** the token budget is post-hoc (no live metering; OpenClaude reports none, so only the wall clock binds); agents inherit the runner's environment minus harness variables, including tokens like `HF_TOKEN` (consider an allowlist); the sweep misses processes that scrub their environment; the Codex sandbox (Landlock) on Aurora kernels is unknown (fallback `sandbox: danger-full-access`); schema pass-through to harnesses is unverified (off by default); Claude Code asks for `max_tokens: 32000`, which with long prompts may exceed `--max-model-len`; an isolated `HOME` hides user-site packages from agent tools; endpoint health is not re-probed during a run (Phase 5).
- **Follow-up (same day, after review; commits f75c809, f6495ce, d820369, b35afcc on the same branch):**
  - **Agent environment is now default-deny.** A harness inherits only `PATH`, `LANG`, `LC_*`, `TZ`, `TERM`, `TMPDIR`, `USER`/`LOGNAME` and the proxy variables. The adapter adds its own endpoint/model/key/telemetry variables and an empty per-agent `HOME`, now for Codex too. Anything else (`HF_TOKEN`, `GH_TOKEN`, cloud keys, SSH agent, `LD_LIBRARY_PATH`) must be named in `agent.env_passthrough` or with `--env-passthrough NAME`. Names an adapter sets (`HOME`, `OPENAI_*`, `ANTHROPIC_*`, `CLAUDE*`, `CODEX_*`, `EXAFORGE_SWARM_*`) are refused. The real `claude` and `openclaude` still pass the opt-in mock test under this minimal env (no `SHELL`, no user `HOME`). `docs/writing-a-task.md` has a "Security model" section, including each adapter's permission mode and that agents keep the user's file-system permissions. This closes the "agents inherit the runner's environment" risk above.
  - **Context limits.** `capacity.max_context_tokens` is optional: preflight reads `GET /v1/models` (vLLM's `ModelCard.max_model_len`), fills it in, and stops if the endpoint does not serve the requested model. In vLLM 0.26.1.dev0 the renderer rejects prompt + `max_tokens` > `max_model_len` (`max_input_tokens = max_model_len - max_tokens`), and the Anthropic route passes `max_tokens` as `max_completion_tokens`. So `harness_options.claude_code.max_output_tokens` now sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS`: checked with the real CLI, requests go from 32000 to the set value. Startup refuses a per-call `max_tokens` that leaves no room for a prompt and warns when the room is below `expected_context_tokens`. This closes the 32000-`max_tokens` risk above.
  - Kept as decided and now stated plainly in the docs: token budgets are checked when the harness exits (only the wall clock stops an agent mid-run), and re-runs retry quarantined items.
  - Tests: 375 pass, 2 opt-in skipped (202 existing + 173 swarm).

### 2026-12-04: Ergo backend and Phase 1 validated on a node; merged (PRs #23, #24)
- **Review:** three GitHub Copilot review rounds on #23 and #24. 11 findings, all valid, all fixed with regression tests (7 in round 1, 3 in round 2, 0 in round 3). Details are in the PR threads.
- **Node validation** of the combined branches (`ergo-integration` = main + #24 + #23), using `scripts/spike_vllm_multinode.pbs` on 1 debug node with `ENV_FILE=scripts/presets/ergo.env SWARM_TOY=1`:
  - **Job 9158967:** Ergo healthy in 532 s; `smoke --expect-reasoning` PASS; headless OpenClaude from another node PASS; 178 tok/s at 32 concurrent.
    - **False pass:** the toy-swarm step reported `exit=0 ok=0` for both harnesses, because `python -m exaforge.cli` did nothing (no `__main__` guard).
    - **Fixed:** c0b6135 adds `exaforge/__main__.py` and a guard, with a subprocess test. The spike step now FAILs unless every item succeeds.
  - **Job 9159014: everything passes.** Healthy in 456 s, smoke PASS, OpenClaude remote PASS, 176 tok/s at 32 concurrent.
    - **Toy swarm through `exaforge swarm run` (k=4):** **openclaude 8/8 ok** (p50 20 s, p95 54 s, wall 71 s); **claude_code 8/8 ok** (p50 23 s, p95 41 s, wall 55 s). Nothing quarantined.
- **Merged:** main fast-forwarded to the validated integration branch, which carries the two spike commits for the toy-swarm step (e7c074a, 83412a1).
- **Aegis:** the Ergo configs need Aegis branch `ergo-support` (Aegis PR #7). Its 1-node Ergo launch passed (job 9158909: broadcast staging 822.6 s; healthy in 140.6 s from tmpfs). The gpt-oss module-mode regression is still pending, and the `aegis` pin in pyproject stays at 21d6f73 until PR #7 merges.
- **Next:**
  - Codex adapter verification once the CLI is installed (#20);
  - Pi and Hermes adapters (#8, #9);
  - a separate-placement run on several nodes (Phase 2);
  - KV-aware admission against a live Ergo endpoint (#22) at realistic agent context lengths.

### 2026-12-04: swarm hardening after the review of #23/#24 (branch `swarm-hardening`)
- **Why:** review findings posted as PR *conversation* comments on #23 and #24 (not inline) were missed before the merge. Lesson: read both `pulls/<n>/comments` (inline) and `issues/<n>/comments` (conversation) before merging. Fixed on a fresh branch from main `c44a595`, one commit and one regression test per finding; each test failed on the code before its fix.
- **Done:**
  1. **Cross-job resume** (9546a86): `<out>/run_manifest.json` records the job identity: the bundle hash (every file; `__pycache__`, `.pyc`, `.git`, and an `--out`/scratch dir inside the bundle skipped; plus a template or schema from outside), the items-file hash, the harness and the served model(s). A resume with a different identity, or with results but no manifest, stops before writing anything unless `--force-resume`. Endpoints are recorded but deliberately **not compared**: every allocation brings new hostnames, so comparing them would refuse every legitimate resume.
  2. **Concurrent runs on one `--out`** (b89e92d): an exclusive non-blocking `flock` on `<out>/.lock`, held by `AgentRunner.run` from the tail repair to the last append. The CLI probes it before writing anything. The error names the holder (pid, host, start time). The kernel releases it on exit, so there are no stale locks. On a file system without `flock` support the run proceeds with a warning.
  3. **Scratch confidentiality** (f05e44a): `swarm/private.py`. Workdirs, agent homes, the output dir and every file the swarm writes (results, quarantine, summary, monitor, job, manifest, lock, torn-tail sidecar, prompt, stdout, stderr) are `0700`/`0600`, set explicitly after creation. `Path.mkdir(parents=True)` ignores `mode` for parents, and a umask of `777` would otherwise give `0000`. Existing directories and files are tightened, and the default `/tmp` scratch root is refused if another user owns it. `codex.py` was left alone (PR #25 rewrites it); its files sit inside the `0700` workdir.
  4. **Relative PATH entries** (1b3d42f): after the healthcheck, the local placement pins `harness.binary` to the absolute path the check found.
  5. **Proxy exemptions** (3b08e72): `no_proxy` and `NO_PROXY` are merged, the host added, and the result written to both; `*` stays the sole value.
  6. **Attempt-path collisions** (772ca42): `item_key` ends in the ID's full SHA-256. `'x'*48+'7376'` and `'x'*48+'74403'` collided on the old 32-bit digest.
  7. **Unbounded capture** (c437d90): the runner reads at most the last 16 MiB of stdout and 16 KiB of stderr. The quarantine record keeps the stdout *tail* (1 MiB) with `stdout_truncated`. The test checks the memory bound with `tracemalloc`.
  8. **Probe** (c4e1e09, from #24): `scripts/vllm_probe.py` also JSON-decodes tool-call arguments and checks every string in them, keys included, so `<ctrl3>` no longer passes.
- **Tests:** 493 pass, 2 opt-in skipped (the real-harness opt-in run passes with Claude Code and OpenClaude).
- **Rebase notes for PR #25 (`more-harnesses`):**
  - `harness/base.py` changes are an import, the `add_no_proxy` body, and 2 lines in `base_env`/`write_prompt`; none touch PR #25's hunks.
  - `cli.py` gains a `--force-resume` option and one name in an `except` tuple.
  - `scheduler.py` is untouched.
- **Open risks / next:**
  - A chatty agent can still fill node-local disk: only reads are capped. A size watcher or `RLIMIT_FSIZE` on the harness would bound that, but the rlimit would also cap files the agent legitimately writes.
  - On Lustre, the lock protects across nodes only with the `flock` mount option (`localflock` is per node; `noflock` falls back to the warning).
  - `--force-resume` overwrites the manifest's identity; per-run history stays in `job-<run_id>.yaml`.
  - Codex's `--output-last-message` file is still read whole (the agent's answer, bounded by model output).
- **Follow-up after the review of #26** (6e0434e, 65f9065, f415a4a; each regression test failed on the code before its fix):
  - an `--out`/`--workdir-root` that *is* the bundle or contains it is refused before hashing (the exclusion would have hashed no bundle file);
  - the manifest and `summary.json` are written with `write_private_atomic`, because `mkstemp`'s `0600` is still filtered by the umask and became `0000` under `0777`, which broke the next resume;
  - the identity now also holds the resolved harness executable and its `--version`, and the effective `timeout_s`, `max_tokens` and `env_passthrough` names. A harness upgraded in place therefore needs `--force-resume`; scheduling knobs and endpoints stay out.
  - Tests: 506 pass, 2 opt-in skipped.
- **Follow-up after round 2 of the review of #26** (9440352..93b32c6; each regression test failed on the code before its fix):
  - **Layout** (9440352, e9fd1b3): `--out` and the effective scratch root, the `$TMPDIR` default included, must lie outside the bundle with no overlap either way. The hash-exclusion machinery is gone, so a task file kept under such a directory can no longer drop out of the hash.
  - **Codex accounting** (b5dc512): the adapter streams the whole stdout file line by line (`harness/streams.py`, lines over 1 MiB skipped unheld) and keeps running totals. Usage or failure events before a long output now count, with bounded memory. *Rebase note:* this touches `codex.py`'s `parse_result`, which PR #25 rewrites.
  - **Symlinks** (67d8d88, ce8fd65, 7b44b1b): output-dir files open with `O_NOFOLLOW` plus an `fstat` check for a regular file owned by the user, truncating only after the check. The lock, results, quarantine and the tail repair use this, and a symlinked manifest is refused. A bundle with a symlinked directory, and a symlinked default scratch root, are refused too.
  - **Manifest provenance** (583e234): an append-only `history` of job identities; `forced` stays true once set.
  - **Lock fd** (cf89ccc): closed, and the lock released, if writing the holder line fails.
  - **Harness version** (93b32c6, decided with the coordinator): recorded and warned about on resume, not refused, since Claude Code updates itself. A different executable is still refused.
  - **Process note:** a `$TMPDIR` in a double-quoted `git commit -m` was expanded by the shell, so e9fd1b3's message reads `/exaforge-swarm-$USER`; later messages go through `git commit -F`.
  - Tests: 522 pass, 2 opt-in skipped.
- **Follow-up after round 3 (final) of the review of #26** (4e326f1, b5d3532, 4fbfab7; each regression test failed on the code before its fix):
  - **Scratch race:** private directories are checked and tightened through a no-follow descriptor (`O_PATH | O_NOFOLLOW`, `fstat` ownership, mode via `/proc/self/fd`), so a link planted between `mkdir` and `chmod` is refused. This also works on a `0000` directory left by umask `0777`.
  - **FIFO:** private files open with `O_NONBLOCK` and must be regular files of the user, so a planted FIFO is refused instead of hanging the run.
  - **Passthrough values:** fingerprinted in the identity as HMAC-SHA256 with a per-directory key in `<out>/.identity_key` (`0600`), with null for unset. A changed value refuses the resume; values are never stored.
  - Tests: 531 pass, 2 opt-in skipped. Next: the node toy-swarm run, then merge.
### 2026-12-04 (later): Codex, Pi and Hermes adapters, checked against a mock (#20, #8, #9)
Worktree `~/wt/exaforge-harness`, branch `more-harnesses` off main `c44a595`. Login node only; nothing submitted to PBS.
- **Installed (user level, nothing system-wide):**
  - **Codex CLI 0.173.0**: `npm install -g @openai/codex@0.173.0` into nvm's Node 24.14.1. 0.174.0 was published at 02:12 UTC today without its `@openai/codex-linux-x64` build (npm E404 on `0.174.0-linux-x64`), so its launcher dies with "Missing optional dependency"; keep the pin until that build appears.
  - **Pi 1.8.0**: `npm install -g @earendil-works/pi-coding-agent@1.8.0`. The `@mariozechner/pi-coding-agent` package (0.73.1) is deprecated in favour of it (same maintainers).
  - **Hermes Agent 0.19.0**: `uv venv --seed --python 3.13.2 ~/.venvs/hermes-agent && ~/.venvs/hermes-agent/bin/pip install hermes-agent==0.19.0` (binary `~/.venvs/hermes-agent/bin/hermes`). PyPI stops at 0.19.0 (= GitHub `v2026.7.20`); the current release is v0.23.6 (2026-12-02). It needs Python 3.14 and ships only through `curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash`, Docker or Nix: its `setup.py` refuses to build wheels outside Nix, and its docs list pip installs as unsupported. A hand-installed Python 3.14 for an editable v0.23.6 checkout was blocked by this session's permission classifier, and I did not try another way round it.
- **Done:**
  - *Mock* (`tests/swarm/mock_endpoint.py`): `/v1/responses` (SSE and JSON) for Codex. The shell tool is taken from the request (`Bash`, `bash`, `exec_command`, `terminal`, ...) with arguments shaped from its schema. Tool outputs are unwrapped (JSON envelopes, Codex's `Output:` header). Like vLLM, streaming usage is sent only when `stream_options.include_usage` asks for it, and `/v1/models` reports `max_model_len` (65536, the Ergo preset's). There is also a `Run: <command>` prompt directive, and `DenyProxy`, a proxy that refuses and records every request.
  - *Machinery:* `EndpointRef.max_model_len` (from preflight). Codex, Pi and Hermes get it as their context window. `PI_*` and `HERMES_*` can no longer be passed through. `HarnessAdapter.version_env()` sets extra variables for the `--version` check.
  - *Codex* (`harness/codex.py`), checked against the real CLI:
    - `--strict-config` (an unknown key is an error, so a renamed setting cannot silently change what agents may do) and `--ephemeral`.
    - `allow_login_shell = false`; only plain function tools: no hosted `web_search`, sub-agents (`[agents] enabled = false`), goal tools, `request_user_input` or bundled skills.
    - No update check, analytics, feedback, history or plugin sync; `model_context_window`.
    - A sandbox probe in `healthcheck()`.
    - The `wire_api` option is gone: 0.173 accepts only `responses`.
  - *Pi* (`harness/pi.py`):
    - Per-agent `--agent-dir` with a generated `models.json` (one custom provider, `openai-completions` by default, the key from `$EXAFORGE_SWARM_API_KEY`). `--mode json --no-session --offline --no-approve`, and every `--no-*` resource flag.
    - Claude-style tool names are mapped (`Bash` to `bash`, `Glob` to `find`); `--no-tools` when there are none.
    - Results are judged from the JSONL events.
  - *Hermes* (`harness/hermes.py`):
    - Per-agent `HERMES_HOME` with a generated `config.yaml`: a named provider with `key_env`, `context_length`, optional `max_tokens`, toolsets mapped from `agent.tools`; memory, curator, model catalog, LSP, lazy installs and tirith off.
    - Runs `hermes chat -Q --query=<prompt> --provider exaforge -m <model> --toolsets ... --yolo --source tool --ignore-rules`.
    - Usage comes from `state.db`, found through the `session_id:` line on stderr.
  - *Other:* the toy bundle sets `codex: {sandbox: danger-full-access}` and `hermes: {max_output_tokens: 8192}`, and `scripts/spike_vllm_multinode.pbs` takes `SWARM_HARNESSES` space- or comma-separated (Hermes from `HERMES_BIN`).
  - *Docs:* the README harness table (install, version, status) and the Security model in `docs/writing-a-task.md`.
  - Tests: 460 -> 503 pass; opt-in 2 -> 10.
- **Verified here** (real CLIs, loopback mock, `PYTHONPATH=src python -m exaforge swarm run --bundle examples/toy_echo ... -k 4`):

  | harness | ok / quarantined | requests carrying a tool result | p50 / p95 (s) | peak RSS | CPU per agent |
  |---|---|---|---|---|---|
  | openclaude 0.1.7 | 8 / 0 | 8 | 1.06 / 1.11 | ~228 MB | 1.15 s |
  | claude_code | 8 / 0 | 8 | 0.48 / 0.51 | ~180 MB | 0.5 s |
  | codex 0.173.0 | 8 / 0 | 8 | 0.22 / 0.25 | 90-117 MB | 0.28 s |
  | pi 1.8.0 | 8 / 0 | 8 | 0.46 / 0.49 | ~93 MB | 0.53 s |
  | hermes 0.19.0 | 8 / 0 | 8 | 3.49 / 3.57 | ~110 MB | 2.8 s |

  Every answer passed the toy check (a reversal not produced by the tool is rejected). RSS and CPU are for one toy agent with two instant model calls, i.e. mostly start-up cost; Hermes's is Python imports. The opt-in test (`EXAFORGE_SWARM_REAL_HARNESS=1`) passes for all five harnesses. It also checks the offered tools and per-call `max_tokens`, that a refusing proxy saw no request at all, that inherited tokens never reach the endpoint, that no processes are left, and that agent commands see a passed-through variable, the agent's `PATH` and no `LD_LIBRARY_PATH`. The spike script's toy step, run outside PBS against the mock, gives `PASS 8/8` for codex, pi and hermes.
- **Learned:**
  1. **Codex's sandbox cannot run on Aurora.** `read-only` and `workspace-write` use bubblewrap. The login node has `/proc/sys/user/max_user_namespaces = 0` and no Landlock (LSMs: lockdown, capability, apparmor, bpf), so every command fails with `bwrap: Creating new namespace failed ... (ENOSPC)`, and the legacy Landlock path panics ("requires bubblewrap"). **Codex still exits 0**: the model got the bwrap error as the command's output. So `healthcheck()` runs `codex sandbox -c sandbox_mode=... -- /bin/sh -c 'echo <marker>'` and requires the marker; on this node it stops the run with an actionable message. Compute nodes are assumed to be the same (unverified).
  2. **Codex 0.173 tools.** It offers `exec_command` (a `cmd` string), `write_stdin` and `view_image`. By default it also offers a hosted `web_search`, a `namespace`-typed `multi_agent_v1`, goal tools, `request_user_input` and about 2.5 KB of OpenAI-product skills per turn. vLLM 0.26.1.dev0 (the frameworks env) would not reject them: its Responses route passes only function tools to the chat template (namespaces flattened, hosted tools dropped; read in its source). But they cannot work against vLLM, and sub-agents would bypass the scheduler's KV admission, so they are off. At start-up its plugin sync contacts api.github.com, then chatgpt.com (`features.plugins = false`). It sends `store: false`, `include: [reasoning.encrypted_content]`, `reasoning.summary: auto` and no `max_output_tokens`. **Check on a node** that Ergo's reasoning items round-trip through `/v1/responses`.
  3. **Login shells undo the default-deny environment.** Codex runs commands with `bash -lc`, and Hermes snapshots `bash -l` for its terminal tool. On Aurora `/etc/profile` (Lmod) drops the user's `~/.local/bin` and nvm entries from `PATH` and adds Lmod's `LD_LIBRARY_PATH`, `PYTHONPATH` (oneAPI advisor) and about 200 other variables; Hermes's system prompt then reported `python3=3.6.15`. Fixes: Codex `allow_login_shell = false`. Hermes gets a `terminal.shell_init_files` script that unsets everything the profile exported and re-exports the agent's environment (the endpoint key stays out of the file). Pi already uses a non-login shell.
  4. **Pi.** Tool names are case-sensitive and unknown ones are dropped silently: `--tools Bash` gave the model no tools and still exit 0. JSON mode exits 0 even when every call failed (connection refused, three retries); the failure is only in the events. It asks for `stream_options.include_usage`, so vLLM reports usage, and `max_completion_tokens` = 16384. Stdin is taken as the prompt. Model ids containing `/` or `:` work with `--provider exaforge --model <id>`.
  5. **Hermes 0.19.0:**
     - Without a provider in `config.yaml` it stops ("isn't configured yet").
     - A bare `custom` provider ignores `model.api_key` and sends `no-key-required`; a named provider with `key_env` works.
     - Without `model.context_length` it fetches model metadata from openrouter.ai. Its `custom` profile asks for `max_tokens` 65536 per call, which equals the Ergo preset's `--max-model-len 65536`: the headroom check refuses that, hence the toy's 8192.
     - Every `chat` start and every `--version` asks PyPI for updates, with no setting to turn it off. The adapter pre-fills Hermes's own 6-hour `.update_check` cache with the version from `healthcheck()`, whose `--version` run gets a closed local proxy.
     - `-t ""` means its full default toolset (17 tools), so an empty tool list is refused.
     - The tirith warning lands on stdout unless tirith is disabled.
     - It probes `/api/v1/models`, `/api/tags`, `/v1/props`, `/props` and `/version` once per process.
     - No `--query-file`: the prompt is argv, so prompts are capped at 128 KiB and visible to `ps`.
     - Exit code: 0 ok, 1 failed (the error then replaces the answer on stdout).
     - Start-up costs about 3.4 s wall and 2.8 s CPU per agent.
- **Next:**
  1. On a node, run the toy against Ergo for the new harnesses: `qsub -o local_runs/ -l select=1 -q debug -v "ENV_FILE=scripts/presets/ergo.env,SWARM_TOY=1,SWARM_HARNESSES='codex,pi,hermes'" scripts/spike_vllm_multinode.pbs`; expect `toy swarm <h> PASS exit=0 ok=8/8` per harness in `job.log`.
  2. Check Codex against Ergo's `/v1/responses` (reasoning items, streamed tool calls) and against gpt-oss.
  3. Decide the Hermes version: 0.19.0 from PyPI, or v0.23.x through Nous's installer, which adds `--query-file`, `--format stream-json` and `--usage-file`.
  4. Decide whether Codex should default to `danger-full-access`, given that its sandbox cannot run on Aurora.
  5. Measure the real per-agent context of each harness (system prompt and tools; Codex's base prompt is about 17 KB) for `expected_context_tokens`.
- **Follow-up after round 1 of the review of #25** (0388e25..de8b936; each regression test failed on the code before its fix): Hermes keeps the runner's cleanup marker through its environment restore, and its background (`bash -lic`) commands get the agent's environment too; workdirs are owner-only and Hermes's environment file is `0600`; the session id is taken from stderr only; Hermes's exit 0 without a final answer, with a cut-off answer, or with an early turn end is a retried failure; the reasoning display is off; the system prompt says what the task's tool names are called; Codex and Claude Code read no `AGENTS.md`/`CLAUDE.md` from above the workdir; Codex's sandbox probe uses the configured network policy, and `wire_api: responses` is accepted again; the real-harness test checks under `strace` that no `connect()` leaves loopback. On Ergo, Hermes failed 7/8 in node job 9159248 (an answer of reasoning only); its rerun after these fixes, 9159538, passed 8/8, and all five harnesses pass there.
- **Follow-up after round 2 of the review of #25** (a45a3c3..b022d3d; each regression test failed on the code before its fix):
  - **Answers:** Pi splits its JSONL on LF only, since U+2028/U+2029 inside a JSON string had let an earlier message become the answer (7180a90), and a last message of thinking only is a retried failure (a45a3c3). Hermes's answer is the session's saved final assistant message in `state.db`, never stdout, which carried an auto-repaired tool-name notice; a diagnostic it prints but does not save (`partial=True`, the thinking budget used up) is a failure (14c8084, 8a205db). Hermes's secret redaction is off, as it rewrote secret-looking text in that saved answer (`"ghp_ab...6789"`).
  - **Permissions:** Hermes grants tools only as whole toolsets, so a toolset is given only when `agent.tools` lists all of its tools. `[Read]` would have brought `write_file` and `patch` too, and is now refused before any agent starts unless `harness_options.hermes.allow_broader_toolsets` is set. `WebSearch` maps to `search` (521eae9).
  - **Environment:** Hermes's `SHELL` is always bash, since it starts background commands with any sh-like `$SHELL`, which does not read the restoring profile (9b830b6). Its `TMPDIR` is in the attempt's workdir, where its environment snapshot, removed only on a clean exit, now goes with the workdir after a kill (474156f).
  - **Budgets:** Pi's compaction summary calls (`compaction_end`) count (c757bf4), and so do Hermes's earlier sessions (compression continues in a child session) and auxiliary calls, which only `session_model_usage` records (57a4ad9). Pi fits each request into the context window, so the output-headroom check no longer refuses Pi on a small endpoint (a3583eb).
  - **Documented, not changed:** Hermes's `--version` runs `git fetch` in a git checkout (the PyPI install has none; d07c9b3); the `strace` check sees `connect()` only, on any loopback port (16cfd73); Codex 0.173 caps an unknown model's window at 272000 tokens, above Ergo's 131072 (b022d3d).
  - **Merged main** (a9d374e, #26). Since then the adapters write their config and environment files with #26's private helpers (12bdedb); with #26's scratch-root checks that settles the review's scratch-parent finding. Pi reads the whole stdout file line by line like Codex, as the runner now hands over only the tail; an assistant message that was not read in full fails the attempt (708ec7d). A test pins that the new adapters' options, which live in `task.yaml`, are part of the job identity through the bundle hash (d0912f7).
  - Tests: 593 pass, 44 opt-in skipped; with `EXAFORGE_SWARM_REAL_HARNESS=1` the real-harness suite passes 44/44 (all five CLIs against the loopback mock, `strace` included).
- **Follow-up after round 3 (final) of the review of #25** (157a846..6fe8103; each regression test failed on the code before its fix):
  - **Allowlists fail closed.** Hermes takes only the Claude-style names it maps and its known toolsets: `--toolsets ""` had given its default tools, and it splits on commas and expands `all` and bundles (157a846). Pi takes only exact names of its tools: `+read` had given its whole default set (99c694b). All adapters share `check_tool_names` in `AgentTask` and the manifest. Each entry is one tool name, so `default`, lists, patterns, modifiers, a leading `-` and permission rules are refused; Claude Code's `--tools default` is the whole default set (bc9a230).
  - **Hermes answers:** the saved answer keeps its whitespace (6a958cb), and the failed-file-mutation advisory, which Hermes prints after the answer but does not save, goes into `harness_meta.warnings` (bcc83c2).
  - **Tests:** the detached-child test runs entirely inside PID-based cleanup and its finished case must be `ok` (076fb48); the mock requires the background flag for Hermes and Claude Code (a1c28f5); the fake Hermes `state.db` has `cache_write_tokens`, without which Hermes usage had silently vanished from every fake run (6fe8103).
  - **Healthcheck:** the executable is reported by absolute path, as a relative PATH entry had broken Codex's sandbox probe (d982cd3).
  - Tests: 691 pass, 44 opt-in skipped; with `EXAFORGE_SWARM_REAL_HARNESS=1` the real-harness suite passes 44/44 (all five CLIs, `strace` included). Node job 9159674 (the five harnesses against Ergo, at 8fe9778) ended with exit status 0.

### 2026-12-04 (later): 16 Ergo endpoints launched by Aegis, five-harness swarm over all of them (job 9159761; #18, #19)
- **Setup:**
  - `configs/aegis_configs/ergo_16.yaml`, which needed a fix first (c1c5f19). Loaded by Aegis's own parser, the configs had `stage_dirs: [/tmp]`, the default, and 626 GB does not fit one 504G tmpfs, so they now stage over `[/tmp, /dev/shm]` as Aegis's `configs/ergo.yaml` does.
  - Aegis e8704d5 (env `aegis-ergo`), and ExaForge at this branch: `more-harnesses` abe9d36 plus the config fix.
  - The job is Ergo-Aurora-Deploy's `scripts/pbs_aegis_validate.sh` (its PR #19): parallel probes, then `SWARM=1`. 16 nodes on `debug-scaling`, 29m45s walltime.
- **Staging:**
  - 626.1 GB went to all 16 nodes in 883.9 s: `/tmp` 442.8 s (0.66 GiB/s) and `/dev/shm` 439.9 s (0.67 GiB/s), one after the other.
  - On 1 node it was 415.7 s and 415.9 s (job 9159562), so 16× the nodes cost 6% more.
  - 575.0 GB of MemAvailable was left per node (`ram_headroom_gb` 200).
- **Startup:** all 16 instances were healthy about 150 s after staging (`aegis launch` exited 0 after 1040 s).
- **Probes, all 16 endpoints at once:** Ergo's `probe_api.py` (12 checks: chat, `/v1/responses`, `/v1/messages`) and `vllm_probe.py smoke --expect-reasoning` gave 0 failures (192/192 probe_api checks).
- **Swarm:**
  - 64 toy tasks per harness (the toy words ×8 under fresh ids), `-k 32` from the head node, every endpoint a `BASE_URL`. Each endpoint got 2–6 tasks per harness.
  - Median task time: openclaude 20 s, claude_code 18 s, codex 34 s; Codex's p90 was 343 s, from its timeouts.

  | Harness | OK | Quarantined | Why |
  |---|---|---|---|
  | openclaude | 63/64 | 1 invalid | One-turn answer: a tool call's arguments came back as text (`{"command":...}}`); Ergo-Aurora-Deploy#20 |
  | claude_code | 60/64 | 4 invalid | Four one-turn answers without the Bash tool; the word was reversed wrongly in the model's head |
  | codex | 57/64 | 2 invalid, 2 no answer, 2 timeouts, 1 failed | The first wave of 32 simultaneous starts all failed: 17 aborted in about 2 s with a Rust panic, 15 printed nothing for 300 s. Retries mostly passed (#29). The 2 "no answer" tasks ran the command, then ended without a final message (Ergo-Aurora-Deploy#20) |
  | pi | 64/64 | 0 | |
  | hermes | 64/64 | 0 | |

- **Servers:** no errors in any vLLM log, and every request returned 200: 388 chat completions, 160 `/v1/responses` and 122 `/v1/messages?beta=true`.
- **Meaning:**
  - #18's acceptance is met: Ergo is broadcast-staged and served from tmpfs on 1 and 16 nodes, with staging time, headroom and startup recorded here.
  - #19's acceptance is met: 16 endpoints launched by Aegis, the probe passing on all of them, and OpenClaude tasks completing end to end.
  - The job's exit status 1 came from the script counting wrong answers as failures.
- **New issues:** #29 (Codex concurrent start-up) and Ergo-Aurora-Deploy#20 (a leaked tool call and missing final answers).
- **Next:**
  - Concurrent staging (Aegis branch `concurrent-staging`, `stage_streams`) to cut the 884 s;
  - #29;
  - Ergo-Aurora-Deploy#20;
  - a larger swarm with real tasks.

### 2026-12-04 (later still): runner capture out of the agent's cwd, LF-only Claude JSON (#28, branch `runner-capture` from `more-harnesses`)
- **Why:** issue #28, found during the review of #25. Every harness ran in its attempt's workdir, where the runner captured `stdout.txt`/`stderr.txt`, so an agent's `./stdout.txt` or `rm -rf ./*` replaced the capture, and with it the answer and the usage. And `_claude_json` split stdout with `str.splitlines()`, which also breaks at U+0085/U+2028/U+2029; Node writes those raw inside JSON strings, so such an answer ended malformed after any banner line.
- **Done** (each regression test failed on the code before its fix):
  - **Layout** (b36fa86): `attempt<N>/` holds `_runner/` (the capture), `work/` (the agent's cwd, empty at the start) and the adapter's files where they were (prompt, `home/`, config dirs). Codex and Pi read the capture through `streams.capture_file`. Traced and unchanged: bundles never see the workdir; resume and quarantine; the job identity (no layout in it); #26's cleanup and modes (both new directories are `0700`).
  - **Codex sandbox** (b641402): HOME is a `writable_roots` entry, so `workspace-write` still lets commands write it now that it is beside the cwd; the capture and `CODEX_HOME` are no longer writable to them. `--strict-config` accepts the key; the sandbox cannot run on Aurora, so this is unexercised.
  - **LF framing** (83db2e8, a85a2b8): Claude-style output and Codex's no-file fallback split on LF only, like Pi's since 7180a90. The fake and the test helpers write non-ASCII raw, as the CLIs do (deca5a2); with `\u` escapes no test could see the bug.
  - **Real harnesses** (0119fdc): a command that deletes and rewrites `./stdout.txt`/`./stderr.txt` must run in `work/` and leave an `ok` result with usage. With the old layout all five CLIs failed (Codex silently lost its usage).
- **Learned:** Codex 0.173 refuses `rm -f` from the model ("rm -f style commands are not permitted"), even with `danger-full-access`.
- **Open:** an agent that means to can still reach `../_runner`. The scheduler's metrics parser still uses `splitlines()` on vLLM's text (not harness output; `exaforge merge` and `readers/jsonl.py`: see the follow-up below).
- Tests: 745 pass, 49 opt-in skipped; with `EXAFORGE_SWARM_REAL_HARNESS=1` the real-harness suite passes 49/49. No node run yet: nothing here depends on the model, but a toy swarm of all five harnesses against Ergo at the branch head would confirm it there.
- **Follow-up after the review of #31** (Copilot; each regression test failed on the code before its fix). Node job 9159835 had passed at 7439e13: the five harnesses 8/8 against Ergo.
  - **TOML strings** (305e8be): `_toml_str` wrote Codex's `config.toml` strings with `json.dumps`, whose escape for a character beyond U+FFFF is a UTF-16 surrogate pair, which TOML refuses. With an emoji in the scratch path every `workspace-write` attempt stopped at "Error loading config.toml", as b641402 had put HOME in `writable_roots`. It now writes TOML basic strings (ASCII, `\U` beyond U+FFFF, byte for byte as before otherwise) and refuses a lone surrogate; the real Codex loads such a config under `--strict-config`.
  - **Unicode line breaks in JSONL** (45229cf, e17fce9): since 83db2e8 an accepted answer can hold U+0085/U+2028/U+2029, which the runner wrote raw. `exaforge merge` (`str.splitlines()`) cut such records into invalid fragments and the JSONL reader skipped them. The runner's writer (`jsonl_line`) now escapes the three (the same JSON, one line to every reader), and merge and the reader split on LF only (CRLF still reads). End to end, a run with such answers, merged and read back, gives its records exactly.
  - Tests: 759 pass, 50 opt-in skipped; with `EXAFORGE_SWARM_REAL_HARNESS=1` the real-harness suite passes 50/50. One run, at a login-node load average near 90, failed `test_detached_tool_children_are_swept[hermes-timed_out]`: Hermes had not reached its tool call within that case's 8 s budget. It passed on the rerun.
- **Follow-up after round 2 of the review of #31** (e7ea0ba): JSONL records without an ID are named `<stem>_<n>` after their line, and checkpoints hold those names. e17fce9's LF-only split had renumbered files whose records hold U+0085/U+2028/U+2029, so resuming from an older checkpoint could redo one record and skip another. The reader still splits on LF, but numbers lines as `str.splitlines()` did: every record the old reader parsed keeps its ID, and one it could not parse gets a number no record had. Tests: 765 pass, 50 opt-in skipped; real-harness 50/50.
