# ExaForge

Distributed LLM inference on the Aurora supercomputer, powered by
[Aegis](https://github.com/your-org/Aegis) vLLM endpoints.

ExaForge takes an embarrassingly parallel inference workload, distributes
it across vLLM instances spawned by Aegis, and writes the results as JSONL —
all with Lustre-filesystem-aware I/O and built-in checkpointing.

## Features

- **Aegis integration** — automatically launch vLLM instances via Aegis and
  consume the resulting endpoints, or point at an existing endpoints file.
- **Async HTTP client** — high-throughput `httpx`-based client with
  configurable concurrency, retries, and load balancing across endpoints.
- **Pluggable tasks** — ships with a generic text-generation task; bring
  your own workload as a folder (code, prompts, data) loaded by the
  `custom` task type. See [docs/writing-a-task.md](docs/writing-a-task.md)
  and the worked examples under `examples/`.
- **Lustre-aware I/O** — buffered JSONL writes, bulk reads, stripe tuning
  helpers, and atomic checkpointing designed for overwhelmed networked
  filesystems.
- **Preprocessing** — CLI utility to pack large directories of small files into
  batched JSONL shards before a run, drastically reducing Lustre metadata I/O.
- **Checkpointing & resume** — interrupted jobs pick up where they left off.
- **Monitoring** — Rich progress bars, throughput counters, error tracking,
  and structured JSONL log files.
- **YAML configuration** — every knob is exposed in a single YAML file.
- **Agent swarms** — `exaforge swarm run` runs one headless coding agent
  (OpenClaude, Claude Code, Codex, Pi, Hermes) per input record against the endpoints,
  with KV-aware admission, budgets, retries and quarantine. See
  [Agent swarms](#agent-swarms-exaforge-swarm).

## Installation

```bash
# Development install (tests, linting, type-checking)
pip install -e ".[dev]"

# With Aegis auto-launch support (installs Aegis directly from GitHub)
pip install -e ".[dev,aegis]"
```

> **Note:** The `aegis` extra installs the
> [Aegis HPC launcher](https://github.com/ogkdmr/Aegis) from GitHub (pinned
> to a specific commit in `pyproject.toml`) — it is not the `aegis` package on
> PyPI. To upgrade Aegis, update the commit hash in `pyproject.toml` and
> re-run the install. Auto-launch (`aegis.auto_launch: true`) is only needed
> if you want ExaForge to submit the PBS job itself; if you already have a
> running endpoints file you can skip it.

**Dependencies** (installed automatically):

| Package | Purpose |
|---------|---------|
| `httpx` | Async HTTP client for vLLM endpoints |
| `pydantic` | Configuration validation |
| `pyyaml` | YAML config loading |
| `typer` | CLI framework |
| `rich` | Progress bars and formatted output |

## Quick start

### 1. Using existing Aegis endpoints

If you already ran `aegis submit` and have an `aegis_endpoints.txt` file:

```bash
exaforge run --config configs/generic_generation.yaml
```

### 2. Letting ExaForge launch Aegis

Set `aegis.auto_launch: true` in your config and provide the path to your
Aegis YAML:

```bash
exaforge run --config configs/paper_cards.yaml
```

ExaForge will submit the PBS job, wait for endpoints to become healthy,
then start processing.

### 3. Resuming an interrupted job

Just re-run the same command. ExaForge reads the checkpoint file and
skips already-completed items:

```bash
exaforge run --config configs/paper_cards.yaml
# Output: "Resuming: 12345 already done, 47655 pending"
```

## Agent swarms (`exaforge swarm`)

`exaforge swarm run` runs one headless coding agent per input record, up to
`-k` at a time on this node, against running vLLM endpoints. The workload is a
*task bundle*: a folder with a `task.yaml` manifest, a prompt template and an
optional JSON Schema for the answer (see
[docs/writing-a-task.md](docs/writing-a-task.md) and `examples/toy_echo/`).
This is Phase 1 of `plans/swarm.md`: a single node (`--placement local`);
`separate` and `colocated` placements come later.

```bash
exaforge swarm run --bundle examples/toy_echo --items examples/toy_echo/items.jsonl \
    --endpoints aegis_endpoints.txt --model <served-model-name> \
    --harness openclaude -k 4 --out /tmp/toy_out
```

**Harnesses** (`--harness`, binary from `PATH` or `--harness-bin`):

| Harness | Endpoint API | Install (user level) | Status |
|---|---|---|---|
| `openclaude` | OpenAI chat completions (`/v1`) | `npm install -g @gitlawb/openclaude` (0.1.7) | Verified on Aurora: vLLM gpt-oss-120b, and the toy swarm against Ergo (8/8) |
| `claude_code` | Anthropic Messages (`/v1/messages`) | [Claude Code](https://docs.claude.com/en/docs/claude-code) (2.1.335) | Verified on Aurora: the toy swarm against Ergo (8/8) |
| `codex` | OpenAI Responses (`/v1/responses`) | `npm install -g @openai/codex@0.173.0` | Verified on Aurora: the toy swarm against Ergo (8/8), after a local mock of the API |
| `pi` | OpenAI chat completions (`/v1`) | `npm install -g @earendil-works/pi-coding-agent@1.8.0` | Verified on Aurora: the toy swarm against Ergo (8/8), after a local mock |
| `hermes` | OpenAI chat completions (`/v1`) | `uv venv --seed --python 3.13 ~/.venvs/hermes-agent && ~/.venvs/hermes-agent/bin/pip install hermes-agent==0.19.0`, then `--harness-bin ~/.venvs/hermes-agent/bin/hermes` | Verified on Aurora: the toy swarm against Ergo (8/8), after a local mock |

The `npm` installs go into your Node prefix (here nvm's). `@openai/codex@0.174.0`
was published without its Linux binary, hence the pin. The `@mariozechner/pi-coding-agent`
package is deprecated in favour of `@earendil-works/pi-coding-agent`. Hermes 0.19.0 is
the last release on PyPI; Nous now ships it only through its installer, Docker
or Nix, and no longer supports pip installs. Its own venv keeps its Python
packages away from the agents' `PATH`. "Verified against a mock" means the real
CLI ran through `exaforge swarm run` on `examples/toy_echo` against a loopback
stand-in for vLLM (the opt-in `EXAFORGE_SWARM_REAL_HARNESS=1` test): its shell
tool ran, it sent no request except to the endpoint and called `connect()` on
no non-loopback address, and its commands got the agent's environment. It
says nothing about the model or vLLM's API.
Codex's sandbox does not work on Aurora (no unprivileged user namespaces), so a
bundle run there needs `harness_options: {codex: {sandbox: danger-full-access}}`;
the run checks this and stops before any agent starts.

Each agent gets a default-deny environment: only `PATH`, locale, `TZ`, `TERM`,
`TMPDIR`, user and proxy variables are inherited, plus any names listed in the
bundle's `agent.env_passthrough` or with `--env-passthrough NAME`. Tokens such
as `HF_TOKEN` are never passed by default. On top of that it gets explicit
endpoint settings, its own empty home and working directory in a per-agent
workdir, the prompt on stdin, and the endpoint host added to `no_proxy`
(harnesses honour `HTTPS_PROXY`, and the facility proxy cannot reach the
endpoints). Agents still run with your file-system permissions; see the
security model in
[docs/writing-a-task.md](docs/writing-a-task.md#security-model).

**Endpoints** (`--endpoints`): a plain Aegis endpoints file (one `host:port`
per line), or a YAML file that also gives the served model name and a KV
capacity model for admission:

```yaml
model: ergo                    # vLLM --served-model-name
capacity:
  kv_pool_bytes: 136GiB        # KV pool per endpoint
  kv_bytes_per_token: 64KiB    # model-specific; or dense: {num_layers, num_kv_heads, head_dim, dtype_bytes}
  per_sequence_bytes: 96MiB    # fixed per-sequence state
  max_context_tokens: 131072   # optional: default is max_model_len from /v1/models
  safety_factor: 0.9
metrics: {enabled: true, interval_s: 10, max_kv_usage: 0.9}
endpoints:
  - host1:8000
  - {url: host2:8000, capacity: {kv_pool_bytes: 800GiB}}
```

An agent keeps one endpoint for its whole run (retries go back to it when it
has room, for the prefix cache), and is admitted to an endpoint only while the
sum of the admitted agents' `per_sequence_bytes + expected_context_tokens x
kv_bytes_per_token` stays within `kv_pool_bytes x safety_factor`. Otherwise it
waits, or goes to another endpoint with room. With `metrics.enabled`, an
endpoint whose `vllm:kv_cache_usage_perc` reaches `max_kv_usage`, or whose
`vllm:num_preemptions_total` grew since the last sample, takes no new agents
until it recovers. Without a capacity model only `-k` limits concurrency. By
default the run first checks `GET /health` on every endpoint, drops dead ones,
and reads `GET /v1/models`: the model name if none was given, and the served
model's `max_model_len`, which becomes `max_context_tokens` when the endpoints
file leaves it out. A model the endpoint does not serve stops the run
(`--no-preflight` skips these checks; then `max_context_tokens` must be set).
vLLM rejects calls whose prompt plus `max_tokens` exceeds `max_model_len`;
Claude Code asks for 32000 per call unless the bundle sets
`harness_options.claude_code.max_output_tokens`, and the run refuses to start
if that leaves no room for a prompt.

**Output** (`--out`): `results.jsonl` (validated results), `quarantine.jsonl`
(everything else, with the raw output), `summary.json`, `monitor.jsonl` and
`job-<run_id>.yaml`. Re-running the same command resumes the same
job (bundle, items, harness executable, model, timeout, token
budget and passthrough values (fingerprinted, never stored) must match, see `run_manifest.json`;
`--force-resume` overrides): finished items are
skipped and quarantined ones run again. Token budgets are checked when an
agent's harness exits; only the wall-clock budget stops an agent mid-run.

## Configuration

All configuration lives in a single YAML file. See `configs/` for
annotated examples.

### Top-level structure

```yaml
aegis:        # How to obtain vLLM endpoints
task:         # What inference task to run
reader:       # Where to read input data
writer:       # Where and how to write output
client:       # HTTP client settings
monitor:      # Progress display and logging
checkpoint:   # Resume support
```

### Aegis section

```yaml
aegis:
    config_path: /path/to/aegis_config.yaml  # Aegis YAML (required if auto_launch)
    auto_launch: true                         # Submit PBS job automatically
    wait_for_endpoints: true                  # Block until endpoints healthy
    local_runs_dir: local_runs               # Base dir for timestamped run directories
    # endpoints_file: ...                    # See below
```

**`endpoints_file` rules:**

| `auto_launch` | `endpoints_file` | Behaviour |
|---|---|---|
| `true` | omitted *(recommended)* | Endpoints written to `local_runs/<timestamp>/aegis_endpoints.txt` automatically |
| `true` | set | Used as-is; must match the `endpoints_file` in the Aegis YAML or ExaForge will error |
| `false` | set | Read from this path (Aegis already ran separately) |
| `false` | omitted | Error — ExaForge has no idea where to find the file |

When using `auto_launch: true` you should also remove `endpoints_file` from the
Aegis YAML — ExaForge overrides it to the run-specific path anyway.

### Task section

ExaForge supports pluggable tasks selected by `name`:

**Generic generation** (`name: generation`):

```yaml
task:
    name: generation
    system_prompt: "You are a helpful assistant."
    temperature: 0.7
    max_tokens: 2000
    top_p: 1.0
```

**Custom task from a folder** (`name: custom`):

```yaml
task:
    name: custom
    class_path: task:MyTask      # <module file>:<BaseTask subclass>
    search_path: my_task         # folder containing the module
    params: {mode: model_card}   # passed to your task untouched
    temperature: 0.3
    max_tokens: 4000
```

See [docs/writing-a-task.md](docs/writing-a-task.md); runnable examples live in
`examples/card_extraction/` and `examples/qa_generation/`.

### Reader section

**Text directory** (`name: text_directory`):

```yaml
reader:
    name: text_directory
    input_dir: /lus/flare/projects/MyProject/papers
    glob_patterns: ["*.txt"]
```

**JSONL** (`name: jsonl`):

```yaml
reader:
    name: jsonl
    input_dir: /lus/flare/projects/MyProject/data
    glob_patterns: ["*.jsonl"]
    text_field: text    # JSON key containing the input text
    id_field: id        # JSON key for unique item IDs
```

**ZIP archive** (`name: zip_text`):

```yaml
reader:
    name: zip_text
    input_dir: /lus/flare/projects/MyProject/preprocessed
    glob_patterns: ["*.zip"]
    stage_dir: /tmp     # Optional: extract archives here before reading
```

### Writer section

```yaml
writer:
    name: jsonl
    output_dir: /lus/flare/projects/MyProject/output
    buffer_size: 500     # Records buffered before flushing to Lustre
    base_name: results   # Output file prefix
```

Each output line is `{"id": ..., "response": ..., <metadata>}`, where `response`
is the answer (`message.content`). Two optional keys are added when the server
returns them:

- `reasoning`: the model's reasoning, which reasoning models served with a
  reasoning parser (Ergo, gpt-oss) return apart from the answer.
- `usage`: `prompt_tokens`, `completion_tokens` (which include the reasoning
  tokens), and `reasoning_tokens` if the server reports it separately (vLLM's
  chat completions do not).

They go on the first record built from a response, so a fan-out task does not
repeat them, and a task metadata key of the same name takes precedence.

### Client section

```yaml
client:
    max_concurrent_requests: 64    # Global in-flight cap across ALL endpoints.
                                    # Rule of thumb: num_endpoints × desired_queue_depth
                                    # e.g. 12 endpoints × 16 = 192. Default 64 suits small tests.
    timeout: 300                    # Per-request timeout (seconds)
    max_retries: 3                  # Retry count on failure
    retry_backoff: 2.0              # Exponential back-off base
    load_balance_strategy: round_robin  # round_robin | least_loaded
```

### Monitor section

```yaml
monitor:
    log_file: run.log          # Structured JSONL log (optional)
    progress_interval: 30      # Seconds between console reports
    enable_rich: true          # Rich progress bar
```

### Checkpoint section

```yaml
checkpoint:
    enabled: true
    checkpoint_file: checkpoint.json
```

## Model backends

ExaForge talks to any OpenAI-compatible endpoint, and Aegis launches them.
Per-model launch settings live in `configs/aegis_configs/`. For example,
`ergo.yaml` and `ergo_16.yaml` run Amazon Ergo as one TP=4 x PP=3 instance per
node, using the per-model Aegis fields (`pipeline_parallel_size`, `env`, `numa`,
`prewarm`, ...) and the multi-target, concurrent weight staging (`stage_dirs`,
`stage_streams`) of Aegis 2dd157e or later, the version pinned in `pyproject.toml`.

Without Aegis, `scripts/spike_vllm_multinode.pbs` starts the same servers from the
ALCF `frameworks` module, then checks them: time to healthy, tool calls on every
endpoint, a headless OpenClaude loop, and a load test. The model comes from a
preset, `ENV_FILE`, in `scripts/presets/` (default `gpt-oss.env`):

| Variable | Meaning |
|---|---|
| `MODEL_DIR`, `SERVED_MODEL_NAME` | Weights, and the model name clients send |
| `INSTANCES_PER_NODE`, `TILES_PER_INSTANCE` | Layout: instance *k* gets tiles *kT* to *kT+T-1* and port `PORT_START`+*k* (default 8000) |
| `VLLM_ARGS` | The rest of `vllm serve`; its TP x PP x DP must equal `TILES_PER_INSTANCE` (no argument may contain spaces) |
| `NUMA` (`socket0`/`none`), `PREWARM` (`harmony`/`none`) | As the Aegis fields of the same name |
| `SMOKE_ARGS`, `HEALTH_TIMEOUT`, `FRAMEWORKS_MODULE` | Probe flags, startup wait, software stack |
| `SPIKE_TAG` | Run directory `local_runs/spike_<tag>_<jobid>/` (`c16` for gpt-oss, `ergo`) |

Values already in the environment (`qsub -v`) override the preset.

```bash
qsub -o local_runs/ scripts/spike_vllm_multinode.pbs       # 3 x gpt-oss-120b per node, 16 nodes
qsub -o local_runs/ -l select=1 -q debug -v ENV_FILE=scripts/presets/ergo.env \
     scripts/spike_vllm_multinode.pbs                      # 1 x Ergo, 1 node
DRY_RUN=1 PBS_NODEFILE=nodes.txt bash scripts/spike_vllm_multinode.pbs   # print the plan only
```

The Ergo preset loads the Ergo vLLM plugin from `ERGO_PLUGIN` (default
`/home/ogokdemir/ergo/plugin`, a checkout of Ergo-Aurora-Deploy `main`, which has the
plugin's `ergo` tokenizer and reasoning/tool-call parsers).

`scripts/vllm_probe.py smoke URL MODEL` checks tool calls, streaming and not.
Add `--expect-reasoning` for models that always reason: `content` must be exactly
the known answer (`391`, up to whitespace and one trailing period), the reasoning
must come back in its own field (`reasoning_content` or `reasoning`), and no
control-token text may appear in any response, tool-call names and arguments
included. `bench` measures throughput under concurrency.

## CLI reference

```
exaforge run        --config <yaml>              Run a full inference pipeline
exaforge launch     --config <yaml>              Launch Aegis endpoints only
exaforge status     --config <yaml>              Show endpoint health + progress
exaforge merge      <output_dir> [--output]      Merge shard JSONL files
exaforge preprocess --input-dir --output-dir     Pack files into JSONL/ZIP shards
exaforge swarm run  --bundle --items --endpoints --harness [-k N] [--out DIR]
                                                 Run one coding agent per input record
```

### Preprocessing large input directories

When an input directory contains thousands of individual files (e.g. 58k `.mmd`
papers), opening each file separately generates enormous Lustre metadata traffic —
thousands of `stat`/`open`/`close` operations that serialise and saturate the
metadata server. Preprocessing packs those files into a small number of large
JSONL shards. At runtime, ExaForge opens ~30 shards instead of ~58 000 files,
reducing metadata I/O by orders of magnitude.

```bash
# Pack 58k .mmd files into JSONL shards of 2000 items each, using 16 writer threads
exaforge preprocess \
    --input-dir  /lus/flare/projects/MyProject/papers \
    --output-dir /lus/flare/projects/MyProject/preprocessed \
    --glob       "*.mmd" \
    --batch-size 2000 \
    --workers    16

# Then point the reader at the shards:
# reader:
#     name: jsonl
#     input_dir: /lus/flare/projects/MyProject/preprocessed
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input-dir` | `-i` | required | Source directory of text files |
| `--output-dir` | `-o` | required | Where to write the shards |
| `--format` | `-f` | `jsonl` | Output format: `jsonl` or `zip` |
| `--batch-size` | `-b` | `1000` | Files packed per shard |
| `--workers` | `-w` | `1` | Concurrent shard-writer threads |
| `--glob` | `-g` | `*.txt` | Glob pattern(s) for source files (repeatable) |
| `--base-name` | `-n` | `batch` | Shard filename prefix (`batch_0000.jsonl`) |
| `--deduplicate` | `-d` | off | Remove duplicate paths before batching |

Each JSONL shard line has the form:
```json
{"id": "<file_stem>", "text": "<file_contents>", "source_file": "<original_path>"}
```

The `jsonl` reader's `text_field` and `id_field` defaults (`text` / `id`) match
this schema directly — no extra config needed.

### Examples

```bash
# Run the card-extraction example (from the repo root)
exaforge run --config examples/card_extraction/configs/model_card_extract.yaml --verbose

# Check endpoint health
exaforge status --config configs/paper_cards.yaml

# Merge output shards
exaforge merge /lus/flare/projects/MyProject/output --output merged.jsonl
```

## Architecture

```
┌──────────────┐     ┌──────────────────────────────────────────────┐
│  YAML Config │────▶│               Orchestrator                   │
└──────────────┘     │                                              │
                     │  Reader ──▶ Task ──▶ Client ──▶ Writer       │
                     │              │         │                     │
                     │          Checkpoint  Monitor                 │
                     └──────────────────────────────────────────────┘
                                      │
                          ┌───────────┼───────────┐
                          ▼           ▼           ▼
                     vLLM :8000  vLLM :8001  vLLM :800N
                     (Aegis-spawned on Aurora compute nodes)
```

### Module overview

| Module | Responsibility |
|--------|---------------|
| `config.py` | Pydantic config models with YAML serde |
| `preprocess.py` | Batch files into JSONL/ZIP shards for efficient Lustre I/O |
| `readers/` | Bulk-load input data (text files, JSONL, ZIP archives) |
| `writers/` | Buffered JSONL output with fsync |
| `endpoints.py` | Load Aegis endpoints, health check, load balance |
| `client.py` | Async HTTP client for OpenAI chat completions |
| `tasks/` | Task interface, the generic generation task, and the custom-task loader |
| `checkpoint.py` | Atomic checkpoint persistence for resume |
| `orchestrator.py` | Main async pipeline |
| `monitor.py` | Rich progress, throughput, structured logging |
| `aegis_bridge.py` | Programmatic Aegis launch and wait |
| `cli.py` | Typer CLI entry point |
| `lustre.py` | Lustre-aware I/O utilities |
| `swarm/task.py` | Task-bundle API: `task.yaml`, `SwarmTask`, `TemplateSwarmTask` |
| `swarm/harness/` | One adapter per agent harness (OpenClaude, Claude Code, Codex) |
| `swarm/scheduler.py` | Sticky, KV-aware endpoint admission and the vLLM `/metrics` signal |
| `swarm/runner.py` | Per-node `AgentRunner`: subprocesses, budgets, retries, cleanup, output |
| `swarm/placement/` | Where runners run (`local`; `separate` and `colocated` to come) |

### Adding a custom task

Bring a folder; do not edit ExaForge. See [docs/writing-a-task.md](docs/writing-a-task.md).

## Lustre filesystem considerations

ExaForge is designed to work well on Lustre parallel filesystems like
*flare* on Aurora:

- **Bulk reads** — input directories are scanned once; file contents are
  read into memory to avoid repeated metadata operations.
- **Buffered writes** — output records are accumulated in memory (default
  500) and flushed in a single sequential write with `fsync`.
- **Atomic checkpoints** — the checkpoint file is written to a temp file
  then renamed (`os.rename` is atomic on Lustre).
- **Stripe tuning** — `lustre.set_stripe()` and `lustre.ensure_output_dir()`
  can configure Lustre striping on output directories.
- **Minimal file contention** — each output shard is a separate file;
  use `exaforge merge` to combine them.

## Development

```bash
# Run all tests
PYTHONPATH="src" pytest -v

# Run a specific test module
PYTHONPATH="src" pytest tests/test_client.py -v

# Lint
ruff check src/ tests/

# Type-check
mypy src/
```

## License

MIT
