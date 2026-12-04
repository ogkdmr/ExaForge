# Writing a task

A *task* is the workload-specific part of a run: how one input record becomes work for a model, and how the model's answer becomes an output record. Everything else (endpoints, scheduling, concurrency, retries, budgets, output files) is shared machinery. You never edit ExaForge to add a task: you bring a folder.

ExaForge runs two kinds of tasks:

- **Swarm task bundles** (`exaforge swarm run`): one headless coding agent (OpenClaude, Claude Code, Codex, Pi, Hermes) per input record, with tools, against vLLM endpoints. Most of this page.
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

`pass_schema_to_harness: true` also hands the schema to the harness (`--json-schema` for OpenClaude and Claude Code, `--output-schema` for Codex; Pi and Hermes have no such option and ignore it) for structured output. Whether that works against vLLM is unverified, so the default is off: ask for JSON in the prompt instead.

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

Each record runs as one agent: a harness process in its own process group, with its own workdir in node-local temp space. The agent works in an empty directory of its own there, `work/`; beside it are its prompt, an isolated home and the runner's capture of its output (`_runner/`), so nothing the agent writes, moves or deletes in its working directory changes what the runner reads back.

- **Wall clock** (`timeout_s`): on expiry the agent's process group gets SIGTERM, then SIGKILL. Every attempt ends by killing whatever the agent left behind: its process group, plus every process carrying the attempt's `EXAFORGE_SWARM_AGENT` marker in its environment (which catches `setsid` children).
- **Tokens** (`max_tokens`): checked once, when the harness exits, against the usage it reports. An attempt over budget ends as `budget_exceeded`, with its answer kept in the quarantine record. The harnesses do not stream usage to the runner, so **the wall clock is the only limit that stops an agent while it runs**. OpenClaude reports no usage against vLLM today, so for it the token budget never triggers.
- **Retries** (`max_retries`): for `timeout`, `failed` (crash, non-zero exit, harness-reported error) and `malformed` (no parseable harness output). `invalid` answers and `budget_exceeded` are final.
- **KV admission** (`expected_context_tokens`): an agent starts only when an endpoint's KV budget has room for this much context. The default is the endpoint's maximum context: `max_context_tokens` from the endpoints file, or else the served model's `max_model_len`, which preflight reads from `GET /v1/models` (see the README).
- **Context limit per call**: vLLM rejects a model call whose prompt plus requested `max_tokens` exceeds the served model's `max_model_len`. Claude Code asks for `max_tokens: 32000` on every call and Hermes for 65536, so with a 131072-token model Claude Code's prompts must stay under 99072 tokens. For long-context agents, lower it with `harness_options: {claude_code: {max_output_tokens: 8192}}` (the same option exists for `hermes`). Pi asks for up to 16384 (its `max_output_tokens`) but lowers each request to the room the prompt leaves in the context window it is given (less a margin of 4096 tokens or 15% of the prompt), so its ceiling takes no room from prompts; without preflight, Pi assumes a 128000-token window. Before any agent starts, the run refuses a per-call `max_tokens` that leaves no room for a prompt on an endpoint, and warns when the room left is below `expected_context_tokens`. (OpenClaude and Codex choose their own `max_tokens`; the adapters do not set it. Pi is not checked, as it fits its requests.) The adapters also tell Codex, Pi and Hermes the endpoint's `max_model_len` as their context window, when preflight read it. Codex 0.173 caps the window of a model it has no metadata for at 272000 tokens, whatever `model_context_window` says (`model_info.rs` upstream), so behind an endpoint with a longer context it compacts earlier than it needs to; Ergo's 131072 is below that.

Every record ends as **exactly one line** in one of two files in `--out`:

| File | Holds |
|---|---|
| `results.jsonl` | `status: ok`: the validated `result`, plus `endpoint`, `model`, `usage`, `num_turns`, `attempt_log` (one entry per attempt; an attempt that did not succeed keeps the first and last 4 KiB of its stderr, as `stderr_head`, `stderr_tail` and `stderr_bytes` below, so a crash that a retry got past stays on record) |
| `quarantine.jsonl` | Everything else, never dropped: `status` (`invalid`, `failed`, `timeout`, `malformed`, `budget_exceeded`, `render_error`, `admission_error`, `bad_input`), `reason`, the last 1 MiB of the raw `stdout` (`stdout_truncated` when it was longer), the last attempt's stderr as `stderr_head` and `stderr_tail`, its first and last 16 KiB (they never overlap, so together they are all of it unless `stderr_bytes`, its size, is larger), the parsed answer and validation `errors` |

Both files are UTF-8 JSONL, one record per line. Non-ASCII text is written as it is, except U+0085, U+2028 and U+2029: valid raw inside a JSON string, but line breaks to readers that split on every Unicode line break (Python's `str.splitlines()`), so they are written as `\u` escapes.

`summary.json` has the counts, p50/p95 task time and per-endpoint scheduler statistics, and `job-<run_id>.yaml` records the exact job.

**Re-runs.** Re-running the same command resumes the job. A run only resumes the same job: `<out>/run_manifest.json` records the bundle's hash (which covers `task.yaml`, so every `harness_options` setting too), the items file's hash, the harness and its resolved executable, the served model, and the effective `timeout_s`, `max_tokens` and `env_passthrough` variables, each recorded as a keyed fingerprint of its value (HMAC-SHA256 with a per-directory key in `<out>/.identity_key`), never the value itself. If any of them differs (or the directory has results but no manifest) the run stops instead of reusing the directory's completed items. Use a fresh `--out`, or `--force-resume` to reuse them anyway; the manifest keeps a `history` of every job identity that wrote to the directory, and its `forced` flag stays true once results of different jobs are mixed. Scheduling settings (`-k`, `--max-retries`, `--limit`) may change between runs, and so may the harness version: harnesses update themselves (Claude Code does), so a new version is recorded in the manifest's `history` and warned about rather than refused. Endpoints may differ too, since every allocation brings new ones; they are recorded for provenance only. Nor is the `max_model_len` that preflight reads from them part of the identity, although Codex, Pi and Hermes get it as their context window. `--out` and `--workdir-root` must lie outside the bundle directory: everything in a bundle is part of its hash. For the same reason a bundle may not contain a symlinked directory (copy it in instead); symlinked files are fine. Items already in `results.jsonl` are skipped; every other item, **including each one in `quarantine.jsonl`**, runs again (the quarantine file keeps the earlier records). To stop retrying an item, take it out of the items file. If a crash left a half-written last line in either file, it is moved to `<file>.torn.<time>` before anything is appended, so both files stay valid JSONL. Only one run at a time may use an output directory: a run holds an exclusive lock on `<out>/.lock` (released when it exits, even after a crash), and a second run on the same `--out` stops at once with an error naming the holder.

### Tools and harness options

`agent.tools` uses the harness's own tool names (`Bash`, `Read`, `Edit`, `WebFetch`, ...). Allowlists fail closed: each entry must be one exact tool name (letters, digits and `_`), and the bundle does not load otherwise. That rules out empty entries, lists (`Bash,Read`, `Bash Read`), `*` patterns, Pi's `+name`/`-name` modifiers, a leading `-` (an option to the CLI), permission rules such as `Bash(git:*)`, and `default` and `all`, which Claude Code, OpenClaude and Hermes read as a whole set of tools. The Claude-style names (`Bash`, `Read`, `Edit`, `Write`, `Grep`, `Glob`, `LS`, `WebSearch`, `WebFetch`) also work for Pi and Hermes, which call them differently: the adapters map them. Agents usually reach external APIs with `curl`/`python` through `Bash`.

| Harness | Tools | `harness_options` |
|---|---|---|
| `openclaude` | allowlist via `--tools`; `--bare` keeps only Bash, Edit, Read | `permission_mode` (`bypassPermissions`), `bare` (`true`), `api_key`, `extra_args` |
| `claude_code` | allowlist via `--tools` and `--allowedTools` | `permission_mode` (`dontAsk`), `bare` (`false`), `max_output_tokens` (unset: the CLI asks for 32000 per call), `api_key`, `extra_args` |
| `codex` | not applied: Codex has no allowlist and always has its `exec_command` shell tool (plus `write_stdin`, `view_image`) | `sandbox` (`workspace-write`; see the Security model), `network_access` (`true`), `wire_api` (`responses`, the only value Codex 0.173 accepts), `worker_threads` (`4`: Tokio worker threads per agent, set as `TOKIO_WORKER_THREADS`, which the agent's commands inherit; `null` keeps Codex's default of one per CPU, with which 32 agents on a 208-thread node need over 7,000 threads and crashed or hung where the node refused them, issue #29), `api_key`, `extra_args` |
| `pi` | allowlist via `--tools` (`Bash` becomes `bash`, `Glob` becomes `find`, ...); no tools means `--no-tools`. Any other name is refused before any agent starts: Pi drops a name it does not know silently, reads `+name`/`-name` as changes to its default tools (`read`, `bash`, `edit`, `write`), and `*` as a pattern | `api` (`openai-completions`, or `openai-responses`), `max_output_tokens` (unset: up to 16384 per call, less if the prompt leaves less room), `api_key`, `extra_args` |
| `hermes` | toolsets via `--toolsets` (Hermes has no finer switch): `Bash` gives `terminal` (`terminal`, `process`), `Read`/`Write`/`Edit`/`Grep`/`Glob`/`LS` give `file` (`read_file`, `write_file`, `patch`, `search_files`), `WebSearch` gives `search` (`web_search`), `WebFetch` gives `web` (`web_search`, `web_extract`; both need Hermes's own search keys); Hermes toolset names (`terminal`, `file`, `todo`, ...) work too, and any other name is refused before any agent starts, since Hermes would split it at commas, take an empty one for its default tools, or expand `all` and bundles such as `coding`. A toolset is given only if `agent.tools` lists all of its tools or names it: `[Bash, Read]` is refused before any agent starts, since `file` would also let the agent write and patch files, without approval. List the rest (`Write`, `Edit`, `Grep`), or set `allow_broader_toolsets: true` to accept the whole toolset (the run then warns what it adds; next to `Bash` it adds no permission, as the shell can write files anyway). Hermes's system prompt then says what those Claude-style names are called there ("Bash is your `terminal` tool"). An empty list is refused: Hermes would read it as its full default set. When `write_file` or `patch` calls failed and nothing replaced them, Hermes prints an advisory after the answer but does not save it with the answer; the record keeps it in `harness_meta.warnings` | `allow_broader_toolsets` (`false`), `max_output_tokens` (unset: 65536 per call), `context_length` (default: the endpoint's `max_model_len`, else 131072), `max_turns`, `api_key`, `extra_args` |

### Security model

Agents run commands the model writes, so each one gets as little as possible.

**Environment: default deny.** An agent's process inherits only `PATH`, `LANG`, `LC_*`, `TZ`, `TERM`, `TMPDIR`, `USER`, `LOGNAME` and the proxy variables (`http_proxy`, `https_proxy`, `no_proxy` and their upper-case forms). The adapter then adds its own variables, which nothing inherited can override: the endpoint URL, served model and dummy key (`OPENAI_*`, `ANTHROPIC_*`, the provider key Codex, Pi and Hermes read), telemetry switches, the agent's `HOME` and harness config directory, and the runner's `EXAFORGE_SWARM_AGENT` marker. Anything else in your shell is **not** passed, including `HF_TOKEN`, `GH_TOKEN`, cloud credentials, an SSH agent socket, `LD_LIBRARY_PATH` and `PYTHONPATH`. A task that needs a variable names it in `agent.env_passthrough`, or a run adds it with `--env-passthrough NAME` (repeatable); the two lists are merged. Names an adapter sets itself or a harness reads its config from (`HOME`, `OPENAI_*`, `ANTHROPIC_*`, `CLAUDE*`, `CODEX_*`, `PI_*`, `HERMES_*`, `EXAFORGE_SWARM_*`) are refused, and a listed variable that is not set is skipped with a warning.

The agent's shell commands get the same environment: each adapter makes sure no login shell (`/etc/profile`, which on Aurora loads Lmod modules) replaces `PATH` or adds `LD_LIBRARY_PATH`/`PYTHONPATH` behind its back. Codex runs commands with `bash -c` (`allow_login_shell = false`), Pi does so anyway, and Hermes, which uses login shells for its `terminal` tool (a snapshot for foreground commands, `bash -lic` for each background one), gets a generated `~/.bash_profile` in the agent's empty home that puts the agent's environment back. Hermes's `SHELL` is always bash, even if a task passes `SHELL` through: Hermes starts background commands with any sh-like `$SHELL` (`sh`, `zsh`, ...), which would not read that file. The opt-in real-harness test checks this for all five harnesses, in the foreground and, where the shell tool has one, in the background.

**Home and workdir.** Each agent runs in its own workdir under node-local temp space. Its working directory there, `work/`, starts empty; beside it are an empty `HOME`, the harness's own config directory (`CODEX_HOME` for Codex, `--agent-dir` for Pi, `HERMES_HOME` for Hermes, each holding only the config the adapter generates) and the runner's capture of the harness's stdout and stderr (`_runner/`). No user settings, hooks, plugins, credentials, skills or memory files reach the harness, and no `AGENTS.md`/`CLAUDE.md` either, neither from your home nor from the workdir or any directory above it, even when `--workdir-root` lies inside a repository (Codex: `project_doc_max_bytes = 0`; Claude Code: `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`; OpenClaude: `--bare`; Pi: `--no-context-files`; Hermes: `--ignore-rules`). The opt-in real-harness test checks this for all five. The agent's tools see the same empty home, so user dotfiles and user-site Python packages are not visible to them either. Workdirs, agent homes and the `--out` directory are owner-only (`0700`, files `0600`) whatever your umask, since compute nodes are shared and they hold prompts, outputs and, for Hermes, a file with the agent's environment; the default scratch root (`$TMPDIR/exaforge-swarm-<user>`) must belong to you. Hermes's `TMPDIR` (also its commands') is a `tmp` directory in the attempt's workdir: Hermes snapshots the agent's environment there for its terminal and removes the snapshot only when it exits cleanly, so after a kill it goes with the workdir. The workdir is deleted after each attempt unless `--keep-workdirs` is given. To share results, copy them or `chmod` the output after the run.

**No traffic but the endpoint.** The adapters switch off what the harnesses would otherwise fetch on every start: update checks, plugin and skill syncs, model catalogs and metadata lookups (Codex would contact api.github.com and chatgpt.com, Hermes pypi.org and openrouter.ai). For Hermes this assumes the PyPI install from the README: run from a git checkout, `hermes --version` (which the run calls once) does `git fetch origin` to see whether it is behind, and an SSH remote does not go through the proxy variables. The opt-in real-harness test checks this for each harness in two ways. Behind a proxy that refuses and records every request, the proxy must see none. Under `strace`, no `connect()` of the harness or any of its children (version check, sandbox probe, agents) may go to a non-loopback IPv4/IPv6 address, so a CLI that ignored the proxy variables and connected directly would fail it too. That is as far as the check goes: it does not see datagrams sent with `sendto()` without a `connect()`, and it accepts any loopback port, not only the endpoint's and the proxy's. This is about the harnesses' own traffic: the commands an agent runs may reach any host (see below).

**Permissions.** Every harness runs non-interactively, so nothing ever waits for a person:

| Harness | Permission and sandbox mode |
|---|---|
| `openclaude` | `--permission-mode bypassPermissions`: every call to an allowlisted tool runs. No sandbox |
| `claude_code` | `--permission-mode dontAsk` with `--allowedTools <agent.tools>`: the listed tools run, anything else is denied. No sandbox |
| `codex` | `approval_policy = "never"` and `sandbox_mode = "workspace-write"` (writes limited to the agent's working directory, its home and temp space, network on), or `read-only`, or `danger-full-access` (no sandbox). The sandbox needs unprivileged user namespaces: before any agent starts, the run executes one command in the chosen sandbox and stops if it fails. **On Aurora it fails** (`/proc/sys/user/max_user_namespaces` is 0, no Landlock), so there `harness_options.codex.sandbox: danger-full-access` is needed, as in `examples/toy_echo` |
| `pi` | Pi has no approval step: every call to an allowlisted tool runs (`--tools`; `--no-tools` for none). `--no-approve` ignores project-local `.pi` files. No sandbox |
| `hermes` | `--yolo`: no command waits for approval. Only toolsets whose tools `agent.tools` all lists are enabled (unless `allow_broader_toolsets` is set; see above). No sandbox (the `local` terminal backend). Hermes's secret redaction (`security.redact_secrets`) is off: it rewrote secret-looking text (JSON fields named `token` or `api_key`, key prefixes) both in tool output and in the saved answer, which is where the adapter reads the answer, so values the agent handles reach the model unmasked, as with the other harnesses. Hermes 0.19 takes the prompt as a command-line argument, so prompts are limited to 128 KiB and **other users on the node can read them with `ps`** |

**What this is not.** Agents run as your user, with your file-system permissions. An agent with `Bash` can read anything you can read, and must be assumed able to write anywhere you can, shared file systems included. Only Codex's `workspace-write` sandbox limits writes, and only where that sandbox works (not on Aurora). The per-agent workdir and empty `HOME` keep your settings and secrets out of the agent's environment; they are not a sandbox. Keeping the runner's capture out of the agent's working directory guards against an agent that overwrites or deletes it by accident, not against one that sets out to: `../_runner` is still within its reach. Network egress of the agents' own commands is not restricted (`egress.hosts` is recorded, not enforced). Run swarms from an account whose data you are prepared to expose to the model's commands.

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
