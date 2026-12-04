"""Pi coding agent adapter (OpenAI chat-completions endpoint), issue #8.

Status: **verified** with Pi 1.8.0 (``npm install -g
@earendil-works/pi-coding-agent@1.8.0``; the older ``@mariozechner`` package
is deprecated) against vLLM 0.26.1 chat completions with Ergo on Aurora
(toy swarm 8/8; jobs 9159674 and 9159732), after a local chat-completions
mock (the ``bash`` tool ran, the answer was right).

Each agent gets an empty ``HOME`` and its own Pi config directory
(``--agent-dir``) inside its workdir, holding a generated ``models.json``
with one custom provider: ``baseUrl = http://<ep>/v1``, the chosen API
(``openai-completions`` by default; vLLM also serves ``openai-responses``),
the served model, and a dummy key read from :data:`KEY_ENV`.  Then::

    <prompt on stdin> | pi --mode json --no-session --agent-dir <workdir>/pi_agent \\
        --provider exaforge --model <model> --offline --no-approve \\
        --no-extensions --no-skills --no-prompt-templates --no-themes \\
        --no-context-files --no-mcp --tools bash

What the mock showed, and why the flags are what they are:

* Piped stdin becomes the prompt; ``--mode json`` prints LF-framed JSONL
  events (``message_end`` per message with ``usage`` and ``stopReason``,
  ``tool_execution_end``, ``agent_settled``; ``compaction_end`` with the
  usage of the summary call when Pi compacts the context).
* A last assistant message without text (only thinking blocks) is a
  failed attempt, which the runner retries.
* The runner hands adapters only the tail of a long stdout, so
  :meth:`parse_result` reads the runner's whole capture line by line
  (:func:`~exaforge.swarm.harness.streams.iter_lines`), keeping running
  totals: usage and failures anywhere in the stream count.  An assistant
  message that started but could not be read in full (a line over 1 MiB)
  fails the attempt rather than leaving an earlier message as the answer.
* **JSON mode exits 0 even when every model call failed** (connection
  refused, three retries): the failure is only in the events (an assistant
  message with ``stopReason: "error"`` and ``errorMessage``,
  ``auto_retry_end`` with ``success: false``), so :meth:`parse_result`
  judges the run from the events, never from the exit code alone.
* Pi has no permission prompts: every allowlisted tool call runs.  Tool
  names are lower case and **an unknown name is dropped silently** (with
  ``--tools Bash`` the model got no tools at all), so Claude-style names
  in ``agent.tools`` are mapped (:data:`TOOL_NAMES`).  Anything but an
  exact tool name is refused: Pi would also read ``+name``/``-name`` as
  changes to its default tools and ``*`` as a pattern.  No tools means
  ``--no-tools``.
* ``--offline`` stops the startup version check and model-catalog refresh;
  the ``--no-*`` flags keep extensions, skills, prompt templates, themes,
  AGENTS.md/CLAUDE.md and MCP servers out; ``--no-approve`` ignores
  project-local ``.pi`` files.  No requests besides the endpoint's were
  seen through a logging proxy.
* The ``bash`` tool runs a non-login shell with the agent's environment
  (plus ``PI_*`` session variables).
* Each call asks for ``max_completion_tokens`` = the model's ``maxTokens``
  (Pi's default 16384; the ``max_output_tokens`` option), lowered to the
  room the prompt leaves in ``contextWindow`` less a margin (4096 tokens, or
  15% of the prompt; ``clampMaxTokensToContext``).  ``contextWindow`` is the
  endpoint's ``max_model_len`` when known, else Pi's default 128000.  So the
  ceiling does not take room from prompts, and the run's output-headroom
  check does not apply to Pi.
  Streaming usage is requested (``stream_options.include_usage``), which
  vLLM honours, so token budgets apply.
"""

from __future__ import annotations

import json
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
    TokenUsage,
    require_absolute,
)
from exaforge.swarm.harness.streams import capture_file, iter_lines, json_event
from exaforge.swarm.private import private_dir, write_private

PROVIDER_ID = "exaforge"
KEY_ENV = "EXAFORGE_SWARM_API_KEY"
APIS = ("openai-completions", "openai-responses")

#: Claude-style tool names (as other harnesses use them) -> Pi's built-ins.
TOOL_NAMES = {
    "Bash": "bash",
    "Read": "read",
    "Edit": "edit",
    "Write": "write",
    "Grep": "grep",
    "Glob": "find",
    "LS": "ls",
}
BUILTIN_TOOLS = frozenset(TOOL_NAMES.values())

_ISOLATION_FLAGS = (
    "--offline",
    "--no-approve",
    "--no-extensions",
    "--no-skills",
    "--no-prompt-templates",
    "--no-themes",
    "--no-context-files",
    "--no-mcp",
)


def pi_tools(tools: Sequence[str]) -> list[str]:
    """``agent.tools`` in Pi's names, de-duplicated, order kept.

    ``ValueError`` for anything but an exact name of a Pi tool or a
    Claude-style name for one: Pi reads ``+name``/``-name`` entries as
    changes to its default tools (read, bash, edit, write), ``*`` as a
    pattern, and splits on commas, so such an entry could enable more than
    it names (and Pi drops a name it does not know)."""
    unknown = [t for t in tools if t not in TOOL_NAMES and t not in BUILTIN_TOOLS]
    if unknown:
        raise ValueError(
            f"pi: agent.tools {unknown!r} are not exact tool names it knows; use "
            f"Pi's tools {sorted(BUILTIN_TOOLS)} or the Claude-style names "
            f"{sorted(TOOL_NAMES)}"
        )
    return list(dict.fromkeys(TOOL_NAMES.get(t, t) for t in tools))


_MAX_ERRORS = 20  # failure messages kept per attempt


def _add_usage(usage: TokenUsage | None, u: object) -> TokenUsage | None:
    """*usage* plus a Pi ``usage`` record (``None`` if there is none yet)."""
    if not isinstance(u, dict):
        return usage
    usage = usage or TokenUsage()
    usage.input_tokens += sum(
        int(u.get(k) or 0) for k in ("input", "cacheRead", "cacheWrite")
    )
    usage.output_tokens += int(u.get("output") or 0)
    return usage


class PiAdapter(HarnessAdapter):
    """Run ``pi --mode json`` against an OpenAI-compatible ``/v1`` endpoint."""

    name = "pi"
    default_binary = "pi"
    verification = (
        "verified: toy swarm 8/8 against vLLM 0.26.1 with Ergo on Aurora "
        "(Pi 1.8.0; jobs 9159674, 9159732)"
    )
    install_hint = (
        "Install with `npm install -g @earendil-works/pi-coding-agent@1.8.0`."
    )

    def __init__(
        self,
        binary: str | None = None,
        *,
        api: str = "openai-completions",
        max_output_tokens: int | None = None,
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        if api not in APIS:
            raise ValueError(f"api must be one of {APIS}, got {api!r}")
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 1
        ):
            raise ValueError(
                "max_output_tokens must be a positive integer, "
                f"got {max_output_tokens!r}"
            )
        super().__init__(binary, api_key=api_key, extra_args=extra_args)
        self.api = api
        self.max_output_tokens = max_output_tokens

    def render_models(self, endpoint: EndpointRef) -> dict[str, Any]:
        """The per-agent ``models.json``."""
        model: dict[str, Any] = {"id": endpoint.model}
        if self.max_output_tokens is not None:
            model["maxTokens"] = self.max_output_tokens
        if endpoint.max_model_len:
            model["contextWindow"] = int(endpoint.max_model_len)
        return {
            "providers": {
                PROVIDER_ID: {
                    "name": "ExaForge swarm endpoint",
                    "baseUrl": f"{endpoint.url}/v1",
                    "api": self.api,
                    "apiKey": f"${KEY_ENV}",  # read from the environment
                    "models": [model],
                }
            }
        }

    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        agent_dir = private_dir(require_absolute(workdir) / "pi_agent")
        write_private(
            agent_dir / "models.json",
            json.dumps(self.render_models(endpoint), indent=2),
        )
        env = self.base_env(task, endpoint, workdir)
        env[KEY_ENV] = self.api_key
        argv = [
            self.binary,
            "--mode",
            "json",
            "--no-session",
            "--agent-dir",
            str(agent_dir),
            "--provider",
            PROVIDER_ID,
            "--model",
            endpoint.model,
            *_ISOLATION_FLAGS,
        ]
        tools = pi_tools(task.tools)
        argv += ["--tools", ",".join(tools)] if tools else ["--no-tools"]
        argv += self.extra_args
        return HarnessCommand(argv, env, stdin_path=self.write_prompt(task, workdir))

    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        # Usage and failure events are spread over the whole stream, while
        # the runner hands over only its tail: read the file line by line,
        # keeping running totals.  Pi frames records with LF only, as
        # iter_lines splits; str.splitlines() would also split on
        # U+2028/U+2029, which are valid inside JSON strings.
        stream = capture_file(workdir)  # the runner's whole stdout
        lines: Iterable[str | None] = (
            iter_lines(stream) if stream.is_file() else stdout.split("\n")
        )
        last: dict[str, Any] | None = None  # the last assistant message
        usage: TokenUsage | None = None
        meta: dict[str, Any] = {"tool_calls": 0}
        errors: list[str] = []
        num_turns = events = messages = skipped = 0
        started = ended = 0  # assistant messages begun, and read in full
        settled = False
        for line in lines:
            event = json_event(line)
            if event is None:
                skipped += line is None
                continue
            events += 1
            kind = event["type"]
            if kind == "session":
                meta["session_id"] = event.get("id")
            elif kind == "turn_end":
                num_turns += 1
            elif kind == "tool_execution_end":
                meta["tool_calls"] += 1
                if event.get("isError"):
                    meta["tool_errors"] = meta.get("tool_errors", 0) + 1
            elif kind == "auto_retry_end" and event.get("success") is False:
                if len(errors) < _MAX_ERRORS:
                    errors.append(f"retries exhausted: {event.get('finalError')}")
            elif kind == "agent_settled":
                settled = True
                if event.get("aborted") and len(errors) < _MAX_ERRORS:
                    errors.append("the run was aborted")
            elif kind == "compaction_end":
                # The summary call of a compaction is no message: its tokens
                # are only here.
                usage = _add_usage(usage, (event.get("result") or {}).get("usage"))
            elif kind == "message_start":
                started += (event.get("message") or {}).get("role") == "assistant"
            elif kind == "message_end":
                messages += 1
                message = event.get("message") or {}
                if message.get("role") != "assistant":
                    continue
                ended += 1
                last = message
                usage = _add_usage(usage, message.get("usage"))
        meta["events"] = events
        if skipped:
            meta["oversized_lines_skipped"] = skipped
        if not messages:
            tail = stderr.strip()[-500:]
            return HarnessResult(
                ok=False,
                malformed=True,
                error=f"no Pi message events on stdout (exit {returncode})"
                + (f": {tail}" if tail else ""),
            )

        answer = None
        if last is not None:
            meta["stop_reason"] = last.get("stopReason")
            text = "".join(
                block.get("text", "")
                for block in last.get("content") or []
                if isinstance(block, dict) and block.get("type") == "text"
            )
            answer = text or None
            stop = last.get("stopReason")
            if stop in ("error", "aborted"):
                errors.insert(0, f"{stop}: {last.get('errorMessage') or 'no detail'}")
            elif stop == "length":
                errors.insert(
                    0, "stopped at the output token limit (stopReason=length)"
                )
        if started > ended:
            # A message_end that could not be read (a line over iter_lines's
            # limit, or cut off): the last one read may not be the answer.
            errors.insert(0, "an assistant message was not read in full")
        if answer is None and not errors:
            # Thinking only, or no assistant message at all: retried, not
            # handed to the task as a missing answer (which would be final).
            errors.append("Pi returned no final answer")
        if not settled and not errors:
            errors.append("the run ended without agent_settled")
        ok = returncode == 0 and not errors
        error = None
        if not ok:
            error = f"harness reported failure (exit {returncode}): " + (
                "; ".join(dict.fromkeys(errors)) or stderr.strip()[-500:] or "no detail"
            )
        if usage is not None and usage.total == 0:
            usage = None
        return HarnessResult(
            ok=ok,
            answer=answer,
            usage=usage,
            num_turns=num_turns or None,
            error=error[:1000] if error else None,
            meta=meta,
        )

    def output_tokens_per_call(self) -> int | None:
        # No fixed request: Pi lowers each call's max_tokens to the room the
        # prompt leaves in contextWindow (the endpoint's max_model_len).
        return None

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        pi_tools(tools)  # refuses anything but exact names, before any agent
        return []
