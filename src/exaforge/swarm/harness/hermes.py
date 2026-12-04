"""Hermes Agent adapter (Nous Research; OpenAI chat-completions endpoint),
issue #9.

Status: **verified** with Hermes Agent 0.19.0 against vLLM 0.26.1 chat
completions with Ergo on Aurora (toy swarm 8/8; jobs 9159674 and 9159732),
after a local chat-completions mock (the ``terminal`` tool ran, the answer
was right).  0.19.0 is the last
release on PyPI (``pip install hermes-agent==0.19.0`` into its own venv);
newer releases ship only through Nous's installer, Docker or Nix, and
upstream no longer supports pip installs.

Each agent gets an empty ``HOME`` and its own ``HERMES_HOME`` inside its
workdir, holding a generated ``config.yaml``: a named provider
(``base_url = http://<ep>/v1``, ``api_mode: chat_completions``, the key
read from :data:`KEY_ENV`), the served model, its context length and
per-call ``max_tokens``, and the toolsets from ``agent.tools``.  Then::

    hermes chat -Q --query=<prompt> --provider exaforge -m <model> \\
        --toolsets terminal --yolo --source tool --ignore-rules

What the mock showed, and why the settings are what they are:

* ``-Q`` prints the final answer on stdout, with any notices Hermes still
  prints there (an auto-repaired tool name, for one), and
  ``session_id: <id>`` on stderr (output without that stderr line is
  treated as malformed).  The answer is the session's saved final message,
  never stdout; Hermes's secret redaction is off, as it would rewrite
  secret-looking text in that message and in tool output.  The advisory
  Hermes appends to the printed answer only, when ``write_file`` or
  ``patch`` calls failed and nothing replaced them, goes into the
  result's ``warnings`` (``harness_meta`` in the output records).  The exit code is
  0 on success, 1 when the run failed (the error then replaces the answer
  on stdout).  Token usage, API calls and tool calls are summed over the
  attempt's own ``HERMES_HOME/state.db``: every session (after compressing
  the context Hermes can go on in a child session) plus the auxiliary calls
  (the compression summary, ...), which only ``session_model_usage`` holds.
* Hermes also exits 0 when its last turn gave no answer (Ergo once
  answered with reasoning only), when the answer stayed truncated after
  four continuation attempts, when the iteration budget ran out (it then
  prints a summary), and when the first response used up its thinking
  budget (it then prints a diagnostic, which it does not save as a
  message).  So a run only succeeds if the session's last saved message in
  ``state.db`` is an assistant answer (no pending tool calls, content, not
  stopped at the token limit) and the turn-end reason Hermes logs in
  ``logs/agent.log`` is a text response; anything else is a failed
  attempt, which the runner retries.
* 0.19.0 has no ``--query-file``: the prompt is a command-line argument,
  so it must stay under Linux's 128 KiB per-argument limit, and other
  users on the node can read it with ``ps``.
* ``--yolo`` runs every command without approval (no person is there).
  Tools are chosen as toolsets (:data:`TOOLSETS` maps Claude-style names),
  and Hermes 0.19 has no finer switch: ``Read`` alone would bring the whole
  ``file`` toolset, ``write_file`` and ``patch`` too.  So a toolset is only
  given when ``agent.tools`` lists every tool in it (or names the toolset),
  and anything wider is refused unless ``allow_broader_toolsets`` is set.
  The system prompt (``agent.environment_hint``) tells the model what
  the task's Claude-style names are called here ("Bash is your `terminal`
  tool"): an Ergo model once spent its last turn deliberating that.  An
  empty ``--toolsets`` would mean Hermes's full default set (17 tools), so
  an agent without tools is refused.
* Without an explicit ``model.context_length`` Hermes looks the model up
  on openrouter.ai, so it is always set: the endpoint's ``max_model_len``
  from preflight, else the ``context_length`` option, else
  :data:`DEFAULT_CONTEXT_LENGTH`.  Memory, the skill curator, the model
  catalog download, language servers, lazy installs and the tirith
  scanner (whose warning would land on stdout) are off, and so is the
  reasoning display (a box on stdout, before the answer).  The start-up
  update check (PyPI) has no setting, so its 6-hour cache is pre-filled
  with the version :meth:`healthcheck` found (whose own ``--version`` run
  has its PyPI request sent to a closed local port).  That holds for the
  PyPI install documented here: in a git checkout, ``--version`` runs
  ``git fetch origin`` instead, which over an SSH remote ignores the proxy
  variables (and a Nix build runs ``git ls-remote``).  It still probes the
  endpoint for its server type (``/api/tags``, ``/props``, ``/version``,
  ...) once per process.
* Each call asks for ``max_tokens`` = 65536 for a custom provider unless
  the ``max_output_tokens`` option is set.
* The ``terminal`` tool uses login shells: it snapshots ``bash -l`` for
  foreground commands and starts each background command with
  ``bash -lic``, so ``/etc/profile`` (Lmod on Aurora) would replace
  ``PATH`` and add ``LD_LIBRARY_PATH``/``PYTHONPATH`` and module
  functions.  The agent's generated ``~/.bash_profile`` (also named in
  ``terminal.shell_init_files``) puts back its own environment.  Hermes
  starts background commands with ``$SHELL`` instead whenever that is an
  sh-like shell (``sh``, ``dash``, ``zsh``, ...), which would not read that
  file, so ``SHELL`` is always bash, even when a task passes it through.
  The snapshot (``hermes-snap-*.sh``, the agent's environment) is written
  to ``$TMPDIR`` and removed only when Hermes exits cleanly, so ``TMPDIR``
  is the workdir's ``tmp``, deleted with the workdir after every attempt.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from exaforge.swarm.harness.base import (
    DUMMY_API_KEY,
    MARKER_ENV,
    AgentTask,
    EndpointRef,
    HarnessAdapter,
    HarnessCommand,
    HarnessResult,
    HealthReport,
    TokenUsage,
    require_absolute,
)
from exaforge.swarm.private import private_dir, write_private

PROVIDER_ID = "exaforge"
KEY_ENV = "EXAFORGE_SWARM_API_KEY"
#: The agent's login-shell profile (in its empty HOME): undoes /etc/profile.
ENV_SCRIPT = ".bash_profile"
#: Exported names the script keeps as the shell has them: set at run time
#: by the runner (its cleanup marker) or by Hermes for its commands.
KEEP_ENV_PATTERNS = ("EXAFORGE_SWARM_*", "HERMES_*", "PYTHONUNBUFFERED")

#: Claude-style tool names -> the Hermes toolset that provides them.
TOOLSETS = {
    "Bash": "terminal",
    "Read": "file",
    "Write": "file",
    "Edit": "file",
    "Grep": "file",
    "Glob": "file",
    "LS": "file",
    "WebSearch": "search",
    "WebFetch": "web",
}
#: What each of those toolsets enables in Hermes 0.19.0.  Hermes grants
#: tools by toolset only, so one is given only if the task asks for all of it.
TOOLSET_TOOLS = {
    "terminal": ("terminal", "process"),
    "file": ("read_file", "write_file", "patch", "search_files"),
    "search": ("web_search",),
    "web": ("web_search", "web_extract"),
}
#: Hermes 0.19.0 toolsets an agent may name directly.
KNOWN_TOOLSETS = frozenset(
    {
        "terminal",
        "file",
        "web",
        "search",
        "vision",
        "code_execution",
        "todo",
        "browser",
        "skills",
        "memory",
        "session_search",
        "delegation",
        "clarify",
        "image_gen",
    }
)

#: What Hermes 0.19.0's ``custom`` provider requests per call by default.
DEFAULT_MAX_OUTPUT_TOKENS = 65536
#: Used when neither preflight nor ``context_length`` gives one.
DEFAULT_CONTEXT_LENGTH = 131072
#: Linux ``MAX_ARG_STRLEN``: the longest single command-line argument.
MAX_ARG_BYTES = 131072

_SESSION_ID = re.compile(r"^session_id:\s*(\S+)\s*$", re.M)
_VERSION = re.compile(r"Hermes Agent v(\S+)")
#: The first line of the advisory Hermes appends to the printed answer, but
#: not the saved one, when write_file or patch calls failed and nothing
#: replaced them (its "file-mutation verifier").
_MUTATION_ADVISORY = re.compile(
    r"^\S*[ \t]*File-mutation verifier: \d+ file\(s\) were NOT modified", re.M
)
#: Hermes's own diagnostic at the end of each turn (logs/agent.log).
_TURN_ENDED = re.compile(
    r"Turn ended: reason=(?P<reason>.*?) model=.* session=(?P<session>\S+)\s*$", re.M
)

#: Fixed settings for every agent (see the module docstring).
_SWARM_SETTINGS: dict[str, Any] = {
    "memory": {"memory_enabled": False, "user_profile_enabled": False},
    "curator": {"enabled": False},
    "model_catalog": {"enabled": False},
    "lsp": {"enabled": False},
    # redact_secrets would rewrite secret-looking text (JSON fields named
    # token or api_key, key prefixes) in tool output and in the saved
    # answer, which is where the answer is read from.
    "security": {
        "allow_lazy_installs": False,
        "tirith_enabled": False,
        "redact_secrets": False,
    },
    # -Q still prints a "Reasoning" box for reasoning models (Ergo, gpt-oss),
    # on stdout, which must carry the answer alone.
    "display": {"show_reasoning": False},
}


#: What Hermes calls the tools behind the Claude-style names it maps.
HERMES_TOOL_NAMES = {
    "Bash": "terminal",
    "Read": "read_file",
    "Write": "write_file",
    "Edit": "patch",
    "Grep": "search_files",
    "Glob": "search_files",
    "LS": "search_files",
    "WebSearch": "web_search",
    "WebFetch": "web_extract",
}


def tool_names_hint(tools: Sequence[str]) -> str | None:
    """A note for Hermes's system prompt on what the task's Claude-style tool
    names ("Use your Bash tool") are called here; ``None`` if it uses none."""
    named = [t for t in dict.fromkeys(tools) if t in HERMES_TOOL_NAMES]
    if not named:
        return None
    pairs = "; ".join(f"{t} is your `{HERMES_TOOL_NAMES[t]}` tool" for t in named)
    return (
        "The task may name tools the way other coding agents call them. "
        f"In this environment, {pairs}."
    )


def hermes_toolsets(tools: Sequence[str]) -> list[str]:
    """``agent.tools`` as Hermes toolsets, de-duplicated, order kept."""
    return list(dict.fromkeys(TOOLSETS.get(t, t) for t in tools))


def extra_tools(tools: Sequence[str]) -> dict[str, list[str]]:
    """The tools the toolsets for *tools* would enable beyond *tools*, per
    toolset (``{"file": ["write_file", "patch", "search_files"]}`` for
    ``Read``).  A toolset named in *tools* itself is asked for whole."""
    asked: set[str] = set()
    for tool in tools:
        if tool in TOOLSET_TOOLS:  # a Hermes toolset, by its own name
            asked.update(TOOLSET_TOOLS[tool])
        elif tool == "Bash":  # and `process`, for the background commands
            asked.update(TOOLSET_TOOLS["terminal"])
        elif tool in HERMES_TOOL_NAMES:
            asked.add(HERMES_TOOL_NAMES[tool])
    extra = {}
    for toolset in hermes_toolsets(tools):
        more = [t for t in TOOLSET_TOOLS.get(toolset, ()) if t not in asked]
        if more:
            extra[toolset] = more
    return extra


def _describe(extra: dict[str, list[str]]) -> str:
    """:func:`extra_tools` as text, with each tool's Claude-style name."""
    claude: dict[str, str] = {}
    for name, tool in HERMES_TOOL_NAMES.items():
        claude.setdefault(tool, name)
    return "; ".join(
        f"`{toolset}` also has "
        + ", ".join(f"{t} ({claude[t]})" if t in claude else t for t in more)
        for toolset, more in extra.items()
    )


def restore_env_script(env: dict[str, str]) -> str:
    """A bash profile that drops what /etc/profile exported and defined,
    and re-exports *env*.

    Every login shell Hermes starts sources it right after /etc/profile:
    the one it snapshots for foreground commands (also named in
    ``terminal.shell_init_files``) and the ``bash -lic`` of each background
    command.  Names in :data:`KEEP_ENV_PATTERNS` are kept as the shell has
    them: the runner's cleanup marker (:data:`MARKER_ENV`) is set only after
    this file is written, and Hermes adds its own variables to its commands."""
    keep = "|".join(KEEP_ENV_PATTERNS)
    lines = [
        "# Written by ExaForge. Hermes starts login shells for its terminal tool,",
        "# and /etc/profile may replace PATH, add library paths and define",
        "# functions (Lmod on Aurora); put back the environment the agent was",
        f"# started with, keeping run-time names ({MARKER_ENV}, Hermes's own).",
        # Readonly variables (SUSE's PROFILEREAD) cannot be unset: unexport them.
        f"for __v in $(compgen -e); do case $__v in {keep}) ;; "
        '*) unset "$__v" 2>/dev/null || export -n "$__v" ;; esac; done',
        'for __v in $(compgen -A function); do unset -f "$__v"; done',
        "unset __v",
    ]
    lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
    return "\n".join(lines) + "\n"


class HermesAdapter(HarnessAdapter):
    """Run ``hermes chat -Q`` against an OpenAI-compatible ``/v1`` endpoint."""

    name = "hermes"
    default_binary = "hermes"
    verification = (
        "verified: toy swarm 8/8 against vLLM 0.26.1 with Ergo on Aurora "
        "(Hermes Agent 0.19.0; jobs 9159674, 9159732)"
    )
    install_hint = (
        "Install it into its own venv (`uv venv --seed --python 3.13 "
        "~/.venvs/hermes-agent && ~/.venvs/hermes-agent/bin/pip install "
        "hermes-agent==0.19.0`) and pass "
        "--harness-bin ~/.venvs/hermes-agent/bin/hermes."
    )

    def __init__(
        self,
        binary: str | None = None,
        *,
        max_output_tokens: int | None = None,
        context_length: int | None = None,
        max_turns: int | None = None,
        allow_broader_toolsets: bool = False,
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        if not isinstance(allow_broader_toolsets, bool):
            raise ValueError(
                f"allow_broader_toolsets must be true or false, got "
                f"{allow_broader_toolsets!r}"
            )
        for option, value in (
            ("max_output_tokens", max_output_tokens),
            ("context_length", context_length),
            ("max_turns", max_turns),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{option} must be a positive integer, got {value!r}")
        super().__init__(binary, api_key=api_key, extra_args=extra_args)
        self.max_output_tokens = max_output_tokens
        self.context_length = context_length
        self.max_turns = max_turns
        self.allow_broader_toolsets = allow_broader_toolsets
        #: Hermes's version, from :meth:`healthcheck` (``None`` until then).
        self.version: str | None = None

    def healthcheck(self, timeout: float = 30.0) -> HealthReport:
        report = super().healthcheck(timeout)
        match = _VERSION.search(report.version or "")
        self.version = match.group(1) if match else None
        return report

    def version_env(self) -> dict[str, str]:
        # `hermes --version` also asks PyPI for a newer release (5 s timeout);
        # a closed local port makes that fail at once, inside the node.
        closed = "http://127.0.0.1:9"
        proxies = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
        return {**{k: closed for k in proxies}, "NO_PROXY": "", "no_proxy": ""}

    def render_config(
        self,
        endpoint: EndpointRef,
        toolsets: Sequence[str],
        env_script: Path,
        tools: Sequence[str] = (),
    ) -> dict[str, Any]:
        """The per-agent ``config.yaml`` (as a dict); *tools* are the task's
        tool names, for the system-prompt hint on what they are called."""
        model: dict[str, Any] = {
            "provider": PROVIDER_ID,
            "default": endpoint.model,
            "context_length": self.context_length
            or endpoint.max_model_len
            or DEFAULT_CONTEXT_LENGTH,
        }
        if self.max_output_tokens is not None:
            model["max_tokens"] = self.max_output_tokens
        config: dict[str, Any] = {
            "model": model,
            "providers": {
                PROVIDER_ID: {
                    "name": "ExaForge swarm endpoint",
                    "base_url": f"{endpoint.url}/v1",
                    "key_env": KEY_ENV,
                    "default_model": endpoint.model,
                    "api_mode": "chat_completions",
                }
            },
            "toolsets": list(toolsets),
            "terminal": {"shell_init_files": [str(env_script)]},
            **_SWARM_SETTINGS,
        }
        hint = tool_names_hint(tools)
        if hint:  # Hermes's embedder note, in its cache-stable system prompt
            config["agent"] = {"environment_hint": hint}
        return config

    def toolsets(self, tools: Sequence[str]) -> list[str]:
        """The ``--toolsets`` for *tools*.  ``ValueError`` if Hermes would get
        more than they ask for: its full default set (no tools), or, unless
        ``allow_broader_toolsets`` is set, tools of a toolset they do not list.
        Every name must be a Claude-style name it maps or a Hermes toolset:
        Hermes splits ``--toolsets`` on commas, takes an empty value for none
        given (its default tools), and expands ``all``, ``*`` and bundles such
        as ``coding``, so anything else fails closed."""
        unknown = [t for t in tools if t not in TOOLSETS and t not in KNOWN_TOOLSETS]
        if unknown:
            raise ValueError(
                f"hermes: agent.tools {unknown!r} are not exact tool names it knows; "
                f"use Claude-style names {sorted(TOOLSETS)} or Hermes toolsets "
                f"{sorted(KNOWN_TOOLSETS)}"
            )
        toolsets = hermes_toolsets(tools)
        if not toolsets:
            raise ValueError(
                "hermes cannot run without tools: an empty --toolsets gives it "
                "its full default toolset; list at least one tool in agent.tools"
            )
        extra = extra_tools(tools)
        if extra and not self.allow_broader_toolsets:
            raise ValueError(
                f"hermes cannot grant agent.tools {list(tools)} exactly: it enables "
                f"tools only as whole toolsets, and {_describe(extra)}. List those "
                "tools too, or set harness_options.hermes.allow_broader_toolsets: "
                "true to allow them"
            )
        return toolsets

    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        toolsets = self.toolsets(task.tools)
        query = (
            f"--query={task.prompt}"  # `=`: a prompt starting with "-" stays a value
        )
        if len(query.encode("utf-8")) + 1 > MAX_ARG_BYTES:  # + the terminating NUL
            raise ValueError(
                f"the prompt is {len(task.prompt.encode('utf-8'))} bytes; Hermes 0.19 "
                "takes it as one command-line argument, which Linux limits to "
                f"{MAX_ARG_BYTES} bytes"
            )
        hermes_home = private_dir(require_absolute(workdir) / "hermes_home")
        env = self.base_env(task, endpoint, workdir)
        env["HERMES_HOME"] = str(hermes_home)
        # The bash Hermes runs foreground commands with; only bash reads the
        # profile below, and Hermes starts background ones with $SHELL.
        env["SHELL"] = shutil.which("bash", path=env.get("PATH")) or "/bin/bash"
        # Hermes keeps its terminal snapshot (the agent's environment) in
        # $TMPDIR and removes it only on a clean exit: keep it in the
        # workdir, which the runner deletes after every attempt.
        env["TMPDIR"] = str(private_dir(hermes_home.parent / "tmp"))
        env_script = Path(env["HOME"]) / ENV_SCRIPT
        write_private(env_script, restore_env_script(env))  # holds credentials
        env[KEY_ENV] = self.api_key  # in the environment only, not in a file
        write_private(
            hermes_home / "config.yaml",
            yaml.safe_dump(
                self.render_config(endpoint, toolsets, env_script, task.tools)
            ),
        )
        if self.version:
            # Hermes's own 6-hour cache: "checked just now", so no agent asks
            # PyPI for a newer version (there is no setting to turn it off).
            write_private(
                hermes_home / ".update_check",
                json.dumps(
                    {
                        "ts": time.time(),
                        "behind": None,
                        "rev": None,
                        "ver": self.version,
                    }
                ),
            )
        self.write_prompt(task, workdir)  # kept with the workdir for the record
        argv = [
            self.binary,
            "chat",
            "-Q",
            query,
            "--provider",
            PROVIDER_ID,
            "-m",
            endpoint.model,
            "--toolsets",
            ",".join(toolsets),  # never empty: toolsets() checked every name
            "--yolo",
            "--source",
            "tool",
            "--ignore-rules",
        ]
        if self.max_turns is not None:
            argv += ["--max-turns", str(self.max_turns)]
        argv += self.extra_args
        return HarnessCommand(argv, env, stdin_path=None)

    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        # -Q reports the session on stderr whether the run worked or not;
        # without it this is not a Hermes result (a crash, a usage error).
        # stdout is the answer and is never edited: a line of it that looks
        # like "session_id: ..." belongs to the answer.
        found = _SESSION_ID.findall(stderr)
        session_id = found[-1] if found else None
        text = stdout.strip()
        if session_id is None:
            tail = (stderr.strip() or text)[-500:]
            return HarnessResult(
                ok=False,
                malformed=True,
                error=f"no Hermes session_id in the output (exit {returncode})"
                + (f": {tail}" if tail else ""),
            )
        meta: dict[str, Any] = {"session_id": session_id}
        db = workdir / "hermes_home" / "state.db"
        row = _session_row(db, session_id)
        if row and row.get("end_reason"):
            meta["end_reason"] = row["end_reason"]
        usage, num_turns = None, None
        totals = _attempt_totals(db)
        if totals is not None:
            usage, num_turns, meta["tool_calls"] = totals
        if usage is not None and usage.total == 0:
            usage = None
        # Hermes exits 0 unless the run "failed": also when the last turn
        # gave no answer, the answer stayed truncated after its continuation
        # attempts, or the iteration budget ran out.  Its own records say so.
        problems: list[str] = []
        last = _last_message(db, session_id)
        reason = _turn_exit_reason(
            workdir / "hermes_home" / "logs" / "agent.log", session_id
        )
        if reason is not None:
            meta["turn_exit_reason"] = reason
        # Only a saved final assistant message is an answer: a diagnostic
        # Hermes prints instead (partial=True, e.g. the thinking budget ran
        # out) is never saved as one.
        if last is None:
            problems.append("Hermes saved no message for the session")
        elif last.get("role") != "assistant":
            problems.append(f"the session ended on a {last.get('role')} message")
        elif (last.get("tool_calls") or "[]") not in ("[]", "null"):
            problems.append("the session ended with tool calls still pending")
        elif last.get("finish_reason") == "length":
            problems.append("the answer was cut off at the output token limit")
        elif not (last.get("content") or "").strip():
            problems.append("Hermes returned no final answer")
        if reason is not None and not (
            reason.startswith("text_response(") and "finish_reason=length" not in reason
        ):
            problems.append(f"Hermes ended the turn early: {reason}")
        ok = returncode == 0 and not problems
        error = None
        if returncode != 0:
            detail = text or stderr.strip()[-500:] or "no detail"
            error = f"harness reported failure (exit {returncode}): {detail}"[:1000]
        elif problems:
            error = f"incomplete Hermes run (exit 0): {'; '.join(problems)}"[:1000]
        # The answer is the saved final message as it is, not stdout: -Q
        # still prints notices there (an auto-repaired tool name, for one).
        answer = last["content"] if ok and last is not None else None
        advisory = _mutation_advisory(stdout, (last or {}).get("content") or "")
        if advisory:
            meta["warnings"] = [advisory]
        return HarnessResult(
            ok=ok,
            answer=answer,
            usage=usage,
            num_turns=num_turns,
            error=error,
            meta=meta,
        )

    def output_tokens_per_call(self) -> int:
        return self.max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        self.toolsets(tools)  # refuses what Hermes would widen
        warnings = []
        extra = extra_tools(tools)
        if extra:
            warnings.append(
                f"hermes enables more than agent.tools {list(tools)}, as "
                f"allow_broader_toolsets is set: {_describe(extra)}"
            )
        return warnings


def _mutation_advisory(stdout: str, saved: str) -> str | None:
    """Hermes's failed-file-mutation advisory from the end of the printed
    answer (*stdout*), unless those words are the model's own (*saved*)."""
    found = list(_MUTATION_ADVISORY.finditer(stdout))
    if not found:
        return None
    advisory = stdout[found[-1].start() :].strip()
    return None if advisory in saved else advisory


def _db_rows(db: Path, sql: str, params: tuple = ()) -> list[dict[str, Any]] | None:
    """The rows of a query on Hermes's ``state.db``; ``None`` if it cannot
    be read (no database, no such table)."""
    if not db.is_file():
        return None
    try:
        # Not read-only: Hermes uses WAL mode, and a read-only open fails
        # once the -shm file is gone.  The workdir is the agent's own.
        con = sqlite3.connect(str(db), timeout=5)
        try:
            con.row_factory = sqlite3.Row
            return [dict(row) for row in con.execute(sql, params).fetchall()]
        finally:
            con.close()
    except sqlite3.Error:
        return None


def _session_row(db: Path, session_id: str) -> dict[str, Any] | None:
    """The ``sessions`` row of *session_id* in Hermes's ``state.db``."""
    rows = _db_rows(db, "SELECT * FROM sessions WHERE id = ?", (session_id,))
    return rows[0] if rows else None


def _last_message(db: Path, session_id: str) -> dict[str, Any] | None:
    """The session's last saved (active) message in Hermes's ``state.db``:
    ``role``, ``content``, ``finish_reason``, ``tool_calls``; ``None`` if
    there is none to read."""
    rows = _db_rows(
        db,
        "SELECT role, content, finish_reason, tool_calls FROM messages"
        " WHERE session_id = ? AND active = 1 ORDER BY id DESC LIMIT 1",
        (session_id,),
    )
    return rows[0] if rows else None


#: Input (with cached) and output tokens, summed over a table's rows.
_TOKENS = (
    "SUM(IFNULL(input_tokens, 0) + IFNULL(cache_read_tokens, 0)"
    " + IFNULL(cache_write_tokens, 0)) AS input,"
    " SUM(IFNULL(output_tokens, 0)) AS output"
)


def _attempt_totals(db: Path) -> tuple[TokenUsage, int | None, int] | None:
    """Tokens, model calls and tool calls of the whole attempt, from its own
    ``state.db``: every session (Hermes can go on in a child session when it
    compresses the context, and -Q names only the last), plus the auxiliary
    calls (the compression summary, a title, ...), which Hermes records only
    in ``session_model_usage``; ``None`` if there are no sessions to read."""
    rows = _db_rows(
        db,
        f"SELECT {_TOKENS}, SUM(IFNULL(api_call_count, 0)) AS calls,"
        " SUM(IFNULL(tool_call_count, 0)) AS tools FROM sessions",
    )
    if not rows or rows[0]["calls"] is None:  # SUM over no rows is NULL
        return None
    main = rows[0]
    aux = _db_rows(db, f"SELECT {_TOKENS} FROM session_model_usage WHERE task != ''")
    extra = aux[0] if aux else {}
    usage = TokenUsage(
        int(main["input"]) + int(extra.get("input") or 0),
        int(main["output"]) + int(extra.get("output") or 0),
    )
    return usage, int(main["calls"]) or None, int(main["tools"])


def _turn_exit_reason(log: Path, session_id: str) -> str | None:
    """Why Hermes says the session's (last) turn ended, from the diagnostic
    it logs (``text_response(finish_reason=stop)``,
    ``max_iterations_reached(90/90)``, ...); ``None`` if it logged none."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = [
        m.group("reason")
        for m in _TURN_ENDED.finditer(text)
        if m.group("session") == session_id
    ]
    return found[-1] if found else None
