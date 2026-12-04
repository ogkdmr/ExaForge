"""OpenAI Codex CLI adapter (Responses API endpoint), issue #20.

Status: **verified** with Codex CLI 0.173.0 (``npm install -g
@openai/codex@0.173.0``) against vLLM 0.26.1 ``/v1/responses`` with Ergo
on Aurora (toy swarm 8/8; jobs 9159674 and 9159732), after a local mock
of ``/v1/responses`` (the ``exec_command`` tool ran, the answer was right).

Each agent gets an empty ``HOME`` and its own ``CODEX_HOME`` inside its
workdir, holding a generated ``config.toml``:

* a custom model provider: ``base_url = http://<ep>/v1``,
  ``wire_api = "responses"`` (the only wire API Codex 0.173 accepts; the
  ``wire_api`` option takes only that value) and a
  dummy key read from :data:`KEY_ENV`;
* ``approval_policy = "never"`` (nothing waits for a person) and a
  configurable sandbox, ``workspace-write`` with network on by default,
  where commands may write the agent's working directory, its ``HOME``
  (named in ``writable_roots``) and temp space;
* ``model_context_window`` = the endpoint's ``max_model_len`` when
  preflight read it (for an unknown model Codex otherwise assumes one);
* ``allow_login_shell = false``: commands run with ``bash -c``, not
  ``bash -lc``, so ``/etc/profile`` (Lmod on Aurora) cannot replace
  ``PATH`` or add ``LD_LIBRARY_PATH``/``PYTHONPATH`` to the default-deny
  environment;
* only plain function tools in requests (``exec_command``,
  ``write_stdin``, ``view_image``): no hosted ``web_search`` (vLLM cannot
  run it), no sub-agents (they would bypass the scheduler's KV
  admission), no goal tools, no ``request_user_input``, no bundled
  OpenAI-product skills (about 2.5 KB of prompt per turn);
* no network calls besides the endpoint: no update check, analytics,
  feedback, history file, or the startup plugin sync (which otherwise
  contacts api.github.com and chatgpt.com).

Its environment sets ``TOKIO_WORKER_THREADS`` (:data:`WORKER_THREADS`, the
``worker_threads`` option).  Codex builds a Tokio runtime with one worker
thread per CPU, each with a 16 MiB stack, all at start-up: about 225
threads per agent on a 208-thread Aurora node, so 32 agents need over
7,000.  Where the node refuses that many (issue #29), Codex 0.173 crashes
or hangs before its first event: notify 8.2 ignores a failed thread spawn
and then panics twice (a ``SendError`` unwrap, then "panic in a destructor
during cleanup", exit -6), and Tokio leaves work it found no thread for
queued behind threads that never finish (its workers).  An agent is
I/O-bound; with 4 workers it has about 20 threads.  Commands the agent
runs inherit the variable, which caps any Tokio program among them too.

Then::

    <prompt on stdin> | codex exec --json --skip-git-repo-check --strict-config \\
        --ephemeral --output-last-message <workdir>/last_message.txt -

``--strict-config`` makes a key this Codex version does not know an error
instead of being ignored, so a renamed setting cannot silently change what
an agent may do.  ``--json`` prints JSONL events (``thread.started``,
``item.completed``, ``turn.completed`` with ``usage``, ``turn.failed``,
``error``); the answer is read from the last-message file, falling back to
the last ``agent_message`` item.  Codex has no tool allowlist, so
``agent.tools`` is not applied.

**Sandbox on Aurora.**  Codex's ``read-only`` and ``workspace-write``
sandboxes need bubblewrap, i.e. unprivileged user namespaces.  Aurora
login nodes have ``/proc/sys/user/max_user_namespaces = 0`` (and no
Landlock), so every command fails there with ``bwrap: Creating new
namespace failed`` while Codex still exits 0.  :meth:`healthcheck`
therefore runs one command through ``codex sandbox`` and refuses to start
the swarm when the sandbox cannot run; set ``sandbox: danger-full-access``
where that is so.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from exaforge.swarm.harness.base import (
    DUMMY_API_KEY,
    AgentTask,
    EndpointRef,
    HarnessAdapter,
    HarnessCommand,
    HarnessResult,
    HealthReport,
    TokenUsage,
    harness_env,
    require_absolute,
)
from exaforge.swarm.harness.streams import capture_file, iter_lines, json_event
from exaforge.swarm.private import private_dir, write_private

PROVIDER_ID = "exaforge"
KEY_ENV = "EXAFORGE_SWARM_API_KEY"
LAST_MESSAGE = "last_message.txt"
SCHEMA_FILE = "output_schema.json"

SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")
UNSANDBOXED = "danger-full-access"

#: Tokio worker threads per agent by default (Codex's own default is one
#: per CPU; see the module docstring).
WORKER_THREADS = 4

#: Printed by the sandbox probe; its absence means the sandbox failed.
_PROBE_MARK = "exaforge-codex-sandbox-ok"

#: Fixed settings for every agent (see the module docstring).
_SWARM_SETTINGS = """\
approval_policy = "never"
allow_login_shell = false
project_doc_max_bytes = 0
web_search = "disabled"
check_for_update_on_startup = false

[agents]
enabled = false

[features]
goals = false
plugins = false

[tools.experimental_request_user_input]
enabled = false

[skills.bundled]
enabled = false

[analytics]
enabled = false

[feedback]
enabled = false

[history]
persistence = "none"
"""


_MAX_ERRORS = 20  # failure messages kept per attempt


#: TOML's short escapes in basic strings.
_TOML_ESCAPES = {
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
    '"': '\\"',
    "\\": "\\\\",
}


def _toml_str(value: str) -> str:
    """*value* as a TOML basic string, in ASCII: printable ASCII as it is,
    anything else escaped, as ``\\UXXXXXXXX`` beyond U+FFFF.  JSON's escapes
    (``json.dumps``) differ there: a UTF-16 surrogate pair such as
    ``\\ud83e\\uddea`` is no Unicode scalar value, so TOML refuses it, and
    Codex would not load its config (a scratch path with an emoji in it).
    ``ValueError`` for a string that is not valid Unicode (a lone surrogate:
    a path byte that is not UTF-8), which TOML cannot hold at all."""
    out = []
    for char in value:
        code = ord(char)
        if char in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[char])
        elif 0x20 <= code < 0x7F:
            out.append(char)
        elif 0xD800 <= code <= 0xDFFF:
            raise ValueError(
                f"{value!r} is not valid Unicode, so it cannot go into config.toml"
            )
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    return '"' + "".join(out) + '"'


class CodexAdapter(HarnessAdapter):
    """Run ``codex exec`` against an OpenAI Responses-API endpoint."""

    name = "codex"
    default_binary = "codex"
    verification = (
        "verified: toy swarm 8/8 against vLLM 0.26.1 /v1/responses with Ergo "
        "on Aurora (Codex CLI 0.173.0; jobs 9159674, 9159732)"
    )
    install_hint = "Install with `npm install -g @openai/codex@0.173.0`."

    def __init__(
        self,
        binary: str | None = None,
        *,
        sandbox: str = "workspace-write",
        network_access: bool = True,
        wire_api: str = "responses",
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
        worker_threads: int | None = WORKER_THREADS,
    ) -> None:
        if sandbox not in SANDBOX_MODES:
            raise ValueError(f"sandbox must be one of {SANDBOX_MODES}, got {sandbox!r}")
        if wire_api != "responses":  # kept so existing manifests still load
            raise ValueError(
                f"wire_api: Codex 0.173 supports only 'responses', got {wire_api!r}"
            )
        if worker_threads is not None and (
            type(worker_threads) is not int or worker_threads < 1
        ):
            raise ValueError(
                "worker_threads must be a whole number >= 1, or null for Codex's "
                f"default of one per CPU; got {worker_threads!r}"
            )
        super().__init__(binary, api_key=api_key, extra_args=extra_args)
        self.sandbox = sandbox
        self.network_access = network_access
        #: ``TOKIO_WORKER_THREADS`` for every agent; ``None`` leaves it unset.
        self.worker_threads = worker_threads

    def render_config(self, endpoint: EndpointRef, *, home: Path) -> str:
        """The per-agent ``config.toml``; *home* is the agent's ``HOME``, which
        ``workspace-write`` lets its commands write."""
        lines = [
            "# Generated by ExaForge for one swarm agent (CODEX_HOME is per agent).",
            f"model = {_toml_str(endpoint.model)}",
            f"model_provider = {_toml_str(PROVIDER_ID)}",
            f"sandbox_mode = {_toml_str(self.sandbox)}",
        ]
        if endpoint.max_model_len:  # else Codex assumes a context window
            lines.append(f"model_context_window = {int(endpoint.max_model_len)}")
        lines += [
            _SWARM_SETTINGS,
            f"[model_providers.{PROVIDER_ID}]",
            'name = "ExaForge swarm endpoint"',
            f"base_url = {_toml_str(endpoint.url + '/v1')}",
            f"env_key = {_toml_str(KEY_ENV)}",
            'wire_api = "responses"',
        ]
        if self.sandbox == "workspace-write":
            lines += [
                "",
                "[sandbox_workspace_write]",
                f"network_access = {'true' if self.network_access else 'false'}",
            ]
            # The sandbox's workspace is the agent's cwd; HOME (caches and
            # dotfiles of the agent's tools) is a writable root of its own.
            lines.append(f"writable_roots = [{_toml_str(str(home))}]")
        return "\n".join(lines) + "\n"

    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        codex_home = private_dir(require_absolute(workdir) / "codex_home")
        env = self.base_env(task, endpoint, workdir)
        write_private(
            codex_home / "config.toml",
            self.render_config(endpoint, home=Path(env["HOME"])),
        )
        env["CODEX_HOME"] = str(codex_home)
        env[KEY_ENV] = self.api_key
        if self.worker_threads is not None:
            env["TOKIO_WORKER_THREADS"] = str(self.worker_threads)
        argv = [
            self.binary,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--strict-config",
            "--ephemeral",
            "--output-last-message",
            str(workdir / LAST_MESSAGE),
        ]
        if task.json_schema is not None:
            schema_path = workdir / SCHEMA_FILE
            write_private(schema_path, json.dumps(task.json_schema))
            argv += ["--output-schema", str(schema_path)]
        argv += self.extra_args
        argv.append("-")  # read the prompt from stdin
        return HarnessCommand(argv, env, stdin_path=self.write_prompt(task, workdir))

    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        # Usage and failure events are spread over the whole JSONL stream,
        # while the runner hands over only its tail: stream the full file,
        # one line at a time, keeping just the running totals.  Codex frames
        # events with LF and writes non-ASCII raw (serde_json), so both paths
        # split on LF only; str.splitlines() would also split on the U+0085,
        # U+2028 or U+2029 inside a JSON string.
        stream = capture_file(workdir)  # the runner's whole stdout
        lines: Iterable[str | None] = (
            iter_lines(stream) if stream.is_file() else stdout.split("\n")
        )

        answer: str | None = None
        last_file = workdir / LAST_MESSAGE
        if last_file.is_file():
            text = last_file.read_text(encoding="utf-8", errors="replace")
            answer = text if text.strip() else None

        last_agent_text: str | None = None
        usage: TokenUsage | None = None
        errors: list[str] = []
        meta: dict[str, Any] = {"commands": 0}
        events = skipped = 0
        for line in lines:
            event = json_event(line)
            if event is None:
                skipped += line is None
                continue
            events += 1
            kind = event["type"]
            if kind == "thread.started":
                meta["thread_id"] = event.get("thread_id")
            elif kind == "turn.completed" and isinstance(event.get("usage"), dict):
                u = event["usage"]
                usage = usage or TokenUsage()
                # cached_input_tokens is a subset of input_tokens.
                usage.input_tokens += int(u.get("input_tokens") or 0)
                usage.output_tokens += int(u.get("output_tokens") or 0)
            elif kind == "turn.failed" and len(errors) < _MAX_ERRORS:
                err = event.get("error")
                errors.append(str(err.get("message") if isinstance(err, dict) else err))
            elif kind == "error" and len(errors) < _MAX_ERRORS:
                errors.append(str(event.get("message")))
            elif kind == "item.completed":
                item = event.get("item") or {}
                if item.get("type") == "agent_message" and isinstance(
                    item.get("text"), str
                ):
                    last_agent_text = item["text"]
                elif item.get("type") == "command_execution":
                    meta["commands"] += 1
                    if item.get("exit_code") != 0:
                        meta["failed_commands"] = meta.get("failed_commands", 0) + 1

        meta["events"] = events
        if skipped:
            meta["oversized_lines_skipped"] = skipped
        if answer is None:
            answer = last_agent_text
        if not events and answer is None:
            tail = stderr.strip()[-500:]
            return HarnessResult(
                ok=False,
                malformed=True,
                error=f"no JSON events on stdout (exit {returncode})"
                + (f": {tail}" if tail else ""),
            )
        ok = returncode == 0 and not errors
        error = None
        if not ok:
            error = f"harness reported failure (exit {returncode}): " + (
                "; ".join(errors) or stderr.strip()[-500:] or "no detail"
            )
        if usage is not None and usage.total == 0:
            usage = None
        return HarnessResult(
            ok=ok,
            answer=answer,
            usage=usage,
            error=error[:1000] if error else None,
            meta=meta,
        )

    def thread_env(self) -> dict[str, str]:
        """``TOKIO_WORKER_THREADS`` for every Codex process the adapter starts:
        the agents, and the ``--version`` and sandbox checks, which would
        otherwise each need a full runtime's threads (one per CPU) on a node
        that capped agents still fit (#29)."""
        if self.worker_threads is None:
            return {}
        return {"TOKIO_WORKER_THREADS": str(self.worker_threads)}

    def version_env(self) -> dict[str, str]:
        return self.thread_env()

    def healthcheck(self, timeout: float = 30.0) -> HealthReport:
        """``codex --version``, then one command through the configured
        sandbox: a sandbox that cannot start fails every command while
        Codex itself exits 0, so it must stop the run before any agent."""
        report = super().healthcheck(timeout)
        if not report.ok or self.sandbox == UNSANDBOXED:
            return report
        problem = self.sandbox_problem(report.binary or self.binary, timeout)
        if problem is None:
            return report
        return HealthReport(
            False,
            self.name,
            report.binary,
            report.version,
            f"codex: the {self.sandbox!r} sandbox cannot run commands on this node "
            f"({problem}). Codex's Linux sandbox needs unprivileged user "
            "namespaces (see /proc/sys/user/max_user_namespaces). Set "
            "harness_options.codex.sandbox: danger-full-access to run without it, "
            "as the other harnesses do (see docs/writing-a-task.md, Security model).",
        )

    def sandbox_problem(self, binary: str, timeout: float = 30.0) -> str | None:
        """Run ``echo`` through ``codex sandbox`` with the sandbox agents get
        (mode and, for ``workspace-write``, network policy); ``None`` if it
        printed the marker, otherwise what went wrong."""
        policy = ["-c", f"sandbox_mode={_toml_str(self.sandbox)}"]
        if self.sandbox == "workspace-write":
            network = "true" if self.network_access else "false"
            policy += ["-c", f"sandbox_workspace_write.network_access={network}"]
        with tempfile.TemporaryDirectory(prefix="exaforge-codex-probe-") as tmp:
            home = private_dir(Path(tmp) / "home")
            try:
                proc = subprocess.run(
                    [
                        binary,
                        "sandbox",
                        *policy,
                        "--",
                        "/bin/sh",
                        "-c",
                        f"echo {_PROBE_MARK}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=tmp,
                    env={**harness_env(), "HOME": str(home), "CODEX_HOME": tmp,
                         **self.thread_env()},
                    stdin=subprocess.DEVNULL,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return f"`codex sandbox` failed: {exc}"
        if _PROBE_MARK in proc.stdout:
            return None
        lines = [
            line
            for line in proc.stderr.splitlines()
            if line.strip() and not line.startswith("WARNING: proceeding")
        ]
        return (lines[-1] if lines else f"exit {proc.returncode}, no output")[:300]

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        if not tools:
            return []
        return [
            f"codex has no tool allowlist; agent.tools {list(tools)} is not applied "
            f"(Codex always has its exec_command shell tool, sandbox={self.sandbox})"
        ]
