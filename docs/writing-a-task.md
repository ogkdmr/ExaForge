# Writing a task

A *task* is the workload-specific part of a run: how one input record becomes work for a model, and how the model's answer becomes an output record. Everything else (endpoints, scheduling, concurrency, retries, budgets, output files) is shared machinery. You never edit ExaForge to add a task: you bring a folder.

ExaForge runs two kinds of tasks:

- **Swarm task bundles** (`exaforge swarm run`): one headless coding agent (OpenClaude, Claude Code, Codex) per input record, with tools, against vLLM endpoints. Most of this page.
- **Batch tasks** (`exaforge run`): one chat completion per record. See [Batch tasks](#batch-tasks-exaforge-run) at the end.

## Swarm task bundles

A bundle is a self-contained folder with a `task.yaml` manifest:

```
my_task/
  task.yaml        # the manifest (required)
  prompt.md        # the prompt template
  schema.json      # optional: JSON Schema the answer must satisfy
  task.py          # optional: a SwarmTask subclass named by entry_point
  items.jsonl      # input records (passed with --items; may live anywhere)
  ...              # anything else your task needs
```

Run it on one node against running vLLM endpoints:

```bash
exaforge swarm run --bundle my_task --items my_task/items.jsonl \
    --endpoints aegis_endpoints.txt --model <served-model-name> \
    --harness openclaude -k 16 --out /tmp/my_task_out
```

### The manifest

```yaml
name: my_task                  # required
description: One line on what an agent does.

prompt:
  template: prompt.md          # relative to the bundle; ~ and $VARS are expanded
  fields:                      # {placeholder} -> field of the input record
    PDB_ID: id

input:
  id_field: id                 # unique ID of each record (default: id)

output:
  schema: schema.json          # optional; see "Answers and validation"
  pass_schema_to_harness: false

agent:
  tools: [Bash]                # tool allowlist, in the harness's tool names
  timeout_s: 1800              # wall-clock budget per attempt
  max_tokens: 400000           # token budget per attempt (harness-reported)
  max_retries: 1               # retries after a timeout, crash or unparseable output
  expected_context_tokens: 65536   # per-agent KV estimate used for admission
  env_passthrough: [NCBI_API_KEY]  # extra environment variables agents get
                                   # (see "Security model")

egress:
  hosts: [data.rcsb.org]       # external hosts the agents call (recorded for the
                               # egress gateway; not enforced yet)

harness_options:               # per-harness adapter options (see below)
  claude_code: {permission_mode: dontAsk}

entry_point: task:MyTask       # optional custom code, "module:Class" in the bundle
params: {}                     # free-form settings for custom code
```

Unknown keys are errors, so a typo (`timout_s`) stops the run instead of being ignored. Only `name` and `prompt.template` are required. `exaforge swarm run` flags (`--timeout`, `--max-tokens`, `--max-retries`) override the `agent` values for one run.

### Prompt templates

The template is plain text. Each placeholder declared in `prompt.fields` is written `{NAME}` in the template and replaced by the record's mapped field. Strings are inserted as they are, dicts and lists as JSON, a missing or null field fails that record with `render_error`. **Nothing else in the template is interpreted**, so JSON examples and other braces need no escaping:

```
# Task: find the CDS for PDB entry {PDB_ID}
Use data.rcsb.org/rest/v1/core/polymer_entity/{PDB_ID}/{entity_id} ...
Reply with: {"pdb_id": "{PDB_ID}", "entities": [...]}
```

With `fields: {PDB_ID: id}`, both `{PDB_ID}` are filled, while `{entity_id}` and the JSON braces stay as written. A placeholder declared in `fields` but absent from the template is an error when the bundle loads. The rendered prompt goes to the harness on stdin.

### Answers and validation

The agent's final answer is the harness's final message (or its structured output, if it returned one).

- **With `output.schema`**, the answer must be JSON: the whole message, the last fenced code block that parses, or the outermost `{...}`/`[...]` span. It is validated against the schema. The JSON must be strict: `NaN`, `Infinity` and numbers that overflow (such as `1e999`), which Python's parser would otherwise accept, are rejected anywhere in the answer, including in structured output and in properties the schema leaves unconstrained.
- **Without a schema**, the answer text is the result.

Validation uses a small built-in validator, because `jsonschema` is not an ExaForge dependency. It supports `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `anyOf`, `oneOf`, `allOf`, local `$ref` (an RFC 6901 JSON Pointer after `#`, such as `#/$defs/name` or `#/anyOf/0`; every `$ref` is resolved when the bundle loads), and ignores annotations (`title`, `description`, `$schema`, `format`, ...). A schema that uses any other keyword is **rejected when the bundle loads**, so validation is never skipped silently.

`pass_schema_to_harness: true` also hands the schema to the harness (`--json-schema` for OpenClaude and Claude Code, `--output-schema` for Codex) for structured output. Whether that works against vLLM is unverified, so the default is off: ask for JSON in the prompt instead.

### Custom code

To change how prompts are built or answers checked, subclass `SwarmTask`, or `TemplateSwarmTask` to keep the template and schema handling, and name the class in `entry_point`. The module is loaded from the bundle folder under a unique name, and the folder is put on `sys.path` for sibling imports.

```python
from exaforge.swarm.task import TemplateSwarmTask, Validation

class MyTask(TemplateSwarmTask):
    def validate_result(self, raw, item):
        checked = super().validate_result(raw, item)       # JSON + schema
        if checked.ok and checked.result["pdb_id"] != item["id"]:
            return Validation.invalid("answered for the wrong entry", result=checked.result)
        return checked
```

The interface (`exaforge.swarm.task.SwarmTask`):

| Method | Default | Purpose |
|---|---|---|
| `item_id(item) -> str` | `item[input.id_field]` | Unique ID used for output and resume |
| `render_prompt(item) -> str` | (abstract) | The agent's prompt |
| `validate_result(raw, item) -> Validation` | (abstract) | `Validation.valid(result)` or `Validation.invalid(*errors, result=...)` |
| `harness_schema() -> dict \| None` | `None` | Schema handed to the harness |

`self.manifest` (the parsed `task.yaml`, including `params`) and `self.bundle_dir` are available to subclasses.

### Budgets, retries and outcomes

Each record runs as one agent: a harness process in its own process group, with its own workdir (prompt, output, an isolated home) in node-local temp space.

- **Wall clock** (`timeout_s`): on expiry the agent's process group gets SIGTERM, then SIGKILL. Every attempt ends by killing whatever the agent left behind: its process group, plus every process carrying the attempt's `EXAFORGE_SWARM_AGENT` marker in its environment (which catches `setsid` children).
- **Tokens** (`max_tokens`): checked once, when the harness exits, against the usage it reports. An attempt over budget ends as `budget_exceeded`, with its answer kept in the quarantine record. The harnesses do not stream usage to the runner, so **the wall clock is the only limit that stops an agent while it runs**. OpenClaude reports no usage against vLLM today, so for it the token budget never triggers.
- **Retries** (`max_retries`): for `timeout`, `failed` (crash, non-zero exit, harness-reported error) and `malformed` (no parseable harness output). `invalid` answers and `budget_exceeded` are final.
- **KV admission** (`expected_context_tokens`): an agent starts only when an endpoint's KV budget has room for this much context. The default is the endpoint's maximum context: `max_context_tokens` from the endpoints file, or else the served model's `max_model_len`, which preflight reads from `GET /v1/models` (see the README).
- **Context limit per call**: vLLM rejects a model call whose prompt plus requested `max_tokens` exceeds the served model's `max_model_len`. Claude Code asks for `max_tokens: 32000` on every call, so with a 131072-token model its prompts must stay under 99072 tokens. For long-context agents, lower it with `harness_options: {claude_code: {max_output_tokens: 8192}}`. Before any agent starts, the run refuses a per-call `max_tokens` that leaves no room for a prompt on an endpoint, and warns when the room left is below `expected_context_tokens`. (OpenClaude and Codex choose their own `max_tokens`; the adapters do not set it.)

Every record ends as **exactly one line** in one of two files in `--out`:

| File | Holds |
|---|---|
| `results.jsonl` | `status: ok`: the validated `result`, plus `endpoint`, `model`, `usage`, `num_turns`, `attempt_log` |
| `quarantine.jsonl` | Everything else, never dropped: `status` (`invalid`, `failed`, `timeout`, `malformed`, `budget_exceeded`, `render_error`, `admission_error`, `bad_input`), `reason`, the last 1 MiB of the raw `stdout` (`stdout_truncated` when it was longer), the `stderr_tail`, the parsed answer and validation `errors` |

`summary.json` has the counts, p50/p95 task time and per-endpoint scheduler statistics, and `job-<run_id>.yaml` records the exact job.

**Re-runs.** Re-running the same command resumes the job. A run only resumes the same job: `<out>/run_manifest.json` records the bundle's hash, the items file's hash, the harness and its resolved executable, the served model, and the effective `timeout_s`, `max_tokens` and `env_passthrough` variables, each recorded as a keyed fingerprint of its value (HMAC-SHA256 with a per-directory key in `<out>/.identity_key`), never the value itself. If any of them differs (or the directory has results but no manifest) the run stops instead of reusing the directory's completed items. Use a fresh `--out`, or `--force-resume` to reuse them anyway; the manifest keeps a `history` of every job identity that wrote to the directory, and its `forced` flag stays true once results of different jobs are mixed. Scheduling settings (`-k`, `--max-retries`, `--limit`) may change between runs, and so may the harness version: harnesses update themselves (Claude Code does), so a new version is recorded in the manifest's `history` and warned about rather than refused. Endpoints may differ too, since every allocation brings new ones; they are recorded for provenance only. `--out` and `--workdir-root` must lie outside the bundle directory: everything in a bundle is part of its hash. For the same reason a bundle may not contain a symlinked directory (copy it in instead); symlinked files are fine. Items already in `results.jsonl` are skipped; every other item, **including each one in `quarantine.jsonl`**, runs again (the quarantine file keeps the earlier records). To stop retrying an item, take it out of the items file. If a crash left a half-written last line in either file, it is moved to `<file>.torn.<time>` before anything is appended, so both files stay valid JSONL. Only one run at a time may use an output directory: a run holds an exclusive lock on `<out>/.lock` (released when it exits, even after a crash), and a second run on the same `--out` stops at once with an error naming the holder.

### Tools and harness options

`agent.tools` uses the harness's own tool names (`Bash`, `Read`, `Edit`, `WebFetch`, ...). Agents usually reach external APIs with `curl`/`python` through `Bash`.

| Harness | Tools | `harness_options` |
|---|---|---|
| `openclaude` | allowlist via `--tools`; `--bare` keeps only Bash, Edit, Read | `permission_mode` (`bypassPermissions`), `bare` (`true`), `api_key`, `extra_args` |
| `claude_code` | allowlist via `--tools` and `--allowedTools` | `permission_mode` (`dontAsk`), `bare` (`false`), `max_output_tokens` (unset: the CLI asks for 32000 per call), `api_key`, `extra_args` |
| `codex` | not applied: Codex always has its shell tool | `sandbox` (`workspace-write`), `network_access` (`true`), `wire_api` (`responses`), `api_key`, `extra_args` |

### Security model

Agents run commands the model writes, so each one gets as little as possible.

**Environment: default deny.** An agent's process inherits only `PATH`, `LANG`, `LC_*`, `TZ`, `TERM`, `TMPDIR`, `USER`, `LOGNAME` and the proxy variables (`http_proxy`, `https_proxy`, `no_proxy` and their upper-case forms). The adapter then adds its own variables, which nothing inherited can override: the endpoint URL, served model and dummy key (`OPENAI_*`, `ANTHROPIC_*`, Codex's provider key), telemetry switches, the agent's `HOME`, and the runner's `EXAFORGE_SWARM_AGENT` marker. Anything else in your shell is **not** passed, including `HF_TOKEN`, `GH_TOKEN`, cloud credentials, an SSH agent socket, `LD_LIBRARY_PATH` and `PYTHONPATH`. A task that needs a variable names it in `agent.env_passthrough`, or a run adds it with `--env-passthrough NAME` (repeatable); the two lists are merged. Names an adapter sets itself (`HOME`, `OPENAI_*`, `ANTHROPIC_*`, `CLAUDE*`, `CODEX_*`, `EXAFORGE_SWARM_*`) are refused, and a listed variable that is not set is skipped with a warning.

**Home and workdir.** Each agent runs in its own workdir under node-local temp space, with an empty `HOME` inside it (Codex also gets its own `CODEX_HOME` there). No user settings, hooks, plugins, credentials, `CLAUDE.md` or memory files reach the harness. The agent's tools see the same empty home, so user dotfiles and user-site Python packages are not visible to them either. The workdir is deleted after each attempt unless `--keep-workdirs` is given. Workdirs, agent homes and the `--out` directory are owner-only (`0700`, files `0600`) whatever your umask, since compute nodes are shared; the default scratch root (`$TMPDIR/exaforge-swarm-<user>`) must belong to you. To share results, copy them or `chmod` the output after the run.

**Permissions.** Every harness runs non-interactively, so nothing ever waits for a person:

| Harness | Permission mode |
|---|---|
| `openclaude` | `--permission-mode bypassPermissions`: every call to an allowlisted tool runs |
| `claude_code` | `--permission-mode dontAsk` with `--allowedTools <agent.tools>`: the listed tools run, anything else is denied |
| `codex` | `approval_policy = "never"` and `sandbox_mode = "workspace-write"`: writes are limited to the workdir and temp space; network access is on |

**What this is not.** Agents run as your user, with your file-system permissions. An agent with `Bash` can read anything you can read, and must be assumed able to write anywhere you can, shared file systems included. Only Codex's `workspace-write` sandbox limits writes, and only where that sandbox works on the node (unverified on Aurora). The per-agent workdir and empty `HOME` keep your settings and secrets out of the agent's environment; they are not a sandbox. Network egress is not restricted either (`egress.hosts` is recorded, not enforced). Run swarms from an account whose data you are prepared to expose to the model's commands.

### Worked example: `examples/toy_echo`

Each agent reverses one word with its Bash tool and answers in JSON. It is the smallest task that exercises the whole path: a tool call, a JSON answer, schema validation, and a custom check.

- `task.yaml` declares the `{id}` and `{word}` placeholders, `schema.json`, `tools: [Bash]`, budgets, and `entry_point: task:ToyEchoTask`.
- `prompt.md` asks the agent to run `printf '%s' '{word}' | rev` and reply with `{"id": ..., "word": ..., "reversed": ..., "length": ...}`. The JSON braces are left as they are.
- `schema.json` requires the four fields with their types.
- `task.py` subclasses `TemplateSwarmTask` and also checks that `reversed` and `length` are correct, so an answer the model made up without running the tool is quarantined as `invalid`.
- `items.jsonl` holds eight records; `endpoints.ergo.example.yaml` is an endpoints file with Ergo's KV capacity model.

```bash
exaforge swarm run --bundle examples/toy_echo --items examples/toy_echo/items.jsonl \
    --endpoints aegis_endpoints.txt --model <served-model-name> \
    --harness openclaude -k 4 --out /tmp/toy_out
jq -c '{id, result}' /tmp/toy_out/results.jsonl
```

`examples/pdb_cds_miner/` holds the prompt, inputs and evaluation cases of the first real workload; its `task.yaml` and output schema are still to be written in this format.

### Testing a bundle

Load it the way the CLI does and check rendering and validation without any model:

```python
from exaforge.swarm.task import load_bundle

task = load_bundle("my_task")
prompt = task.render_prompt({"id": "1ABC"})
assert task.validate_result('{"pdb_id": "1ABC", "entities": []}', {"id": "1ABC"}).ok
```

`examples/toy_echo/test_toy_echo.py` is such a test. Test files under `examples/` are collected by `pytest`, so give each a unique file name. Then do a small real run with `--limit 2 --keep-workdirs` and read `quarantine.jsonl`.

## Batch tasks (`exaforge run`)

For one chat completion per record, implement `exaforge.tasks.base.BaseTask` in a folder and select it with the `custom` task type:

```python
from typing import Any
from pydantic import BaseModel
from exaforge.config import CustomTaskConfig
from exaforge.readers.base import InputItem
from exaforge.tasks.base import BaseTask


class MyParams(BaseModel):          # validates the `params:` block of your YAML
    style: str = "terse"


class MyTask(BaseTask):
    def __init__(self, config: CustomTaskConfig) -> None:
        self.config = MyParams(**config.params)
        self.system_prompt = config.system_prompt or "You are helpful."

    def prepare_messages(self, item: InputItem) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"({self.config.style}) {item.text}"},
        ]

    def parse_response(self, raw: str) -> dict[str, Any]:
        return {"answer": raw.strip()}
```

```yaml
task:
    name: custom
    class_path: task:MyTask          # <module file name without .py>:<ClassName>
    search_path: my_task             # folder containing task.py (relative to the working directory)
    system_prompt: "You are helpful."
    temperature: 0.3
    max_tokens: 1000
    params:                          # passed to your task untouched
        style: terse

reader: { name: jsonl, input_dir: /path/to/data, text_field: text, id_field: id }
writer: { name: jsonl, output_dir: out }
```

Optional hooks on `BaseTask`: `extract_item_metadata(item)` copies fields from the input record into the output; `build_records(item, response_text, parsed)` fans one response out into several records; raising `ItemSkipped(reason, skip_type)` from `prepare_messages` skips an item and writes it to `<skip_type>.jsonl`. `temperature`, `max_tokens` and `top_p` are used for every request; `params` is yours. The module is loaded under a unique name (two folders may both call their file `task.py`), and the folder is put on `sys.path`. Load it in tests the way the CLI does: `get_task({"name": "custom", "class_path": "task:MyTask", "search_path": "my_task"})`. Examples: `examples/card_extraction/` and `examples/qa_generation/`.

`parse_response` and `build_records` receive the answer only (`message.content`). If the server also returns the model's reasoning or token usage, ExaForge adds them as `reasoning` and `usage` to the first record you build from that response, so your task does not need to handle them. A metadata key of the same name from your task takes precedence.

## Rules for task authors (and for ExaForge itself)

Nothing under `src/exaforge/` may depend on a specific workload: no task names, prompts, schemas, ID formats or API hosts. If you find you need to edit ExaForge to support your task, that is a gap in the task interface: open an issue.
