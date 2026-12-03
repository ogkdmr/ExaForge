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
