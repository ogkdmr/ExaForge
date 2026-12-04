"""Claude Code adapter (Anthropic Messages API endpoint), issue #21.

Runs the real ``claude`` CLI headless against an endpoint that serves the
Anthropic Messages API (vLLM >= 0.26 serves ``/v1/messages``; Claude Code
appends ``/v1/messages`` to ``ANTHROPIC_BASE_URL``)::

    <prompt on stdin> | env HOME=<workdir>/home ANTHROPIC_BASE_URL=http://<ep> \\
        ANTHROPIC_API_KEY=dummy ANTHROPIC_MODEL=<model> ... \\
        claude -p --output-format json --no-session-persistence --model <model> \\
        --permission-mode dontAsk --allowedTools Bash --tools Bash

Status: **verified** against vLLM 0.26.1 ``/v1/messages`` with Ergo on
Aurora (toy swarm 8/8; jobs 9159014, 9159674 and 9159732).  Before that,
Claude Code 2.1.335 was checked against a local mock of the Messages API
(streaming ``tool_use`` -> ``tool_result`` -> text): exit 0, two turns,
the Bash tool ran under ``dontAsk``, usage reported.  What the mock saw,
and why the settings below are what they are:

* Each agent gets an empty ``HOME`` (and ``CLAUDE_CONFIG_DIR`` inside it):
  no user settings, hooks, plugins, credentials or CLAUDE.md leak in.
* Inherited ``ANTHROPIC_*``/``CLAUDE*`` variables never reach it (the env
  is allowlisted): with a parent ``ANTHROPIC_AUTH_TOKEN`` the CLI sends it
  as a Bearer token.
* ``--bare`` is off by default: it limits built-in tools to Bash, Edit and
  Read and silently drops the rest of the allowlist.
* ``ENABLE_TOOL_SEARCH=false`` exposes exactly the allowlisted tools
  (otherwise a ``DeferredToolPlaceholder`` tool is added).
* ``CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`` drops the
  ``context-management`` beta and request field.  Requests still carry
  ``thinking: {type: adaptive}`` (ignored by vLLM's request model) and
  ``output_config: {effort: high}`` (mapped by vLLM to
  ``reasoning_effort``), ``max_tokens: 32000``, and ``?beta=true``.
* ``--permission-mode dontAsk`` with ``--allowedTools`` runs the listed
  tools and denies everything else without ever prompting.
* Each model call asks for ``max_tokens: 32000`` unless
  ``CLAUDE_CODE_MAX_OUTPUT_TOKENS`` is set (``max_output_tokens`` option;
  checked against the mock).  vLLM rejects a call whose prompt plus
  ``max_tokens`` exceeds ``max_model_len``, so long-context agents need a
  smaller value.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from exaforge.swarm.harness._claude_json import parse_claude_style
from exaforge.swarm.harness.base import (
    DUMMY_API_KEY,
    AgentTask,
    EndpointRef,
    HarnessAdapter,
    HarnessCommand,
    HarnessResult,
)
from exaforge.swarm.harness.openclaude import BARE_TOOLS

#: Model-selection variables, all pointed at the one served model so no
#: request asks for a model name the endpoint does not serve.
_MODEL_VARS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)

#: What Claude Code 2.1.335 requests per call for an unrecognised model.
DEFAULT_MAX_OUTPUT_TOKENS = 32000

#: Keep the CLI from calling anything but the endpoint.
_QUIET_VARS = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "ENABLE_TOOL_SEARCH": "false",
    # No CLAUDE.md/CLAUDE.local.md from the workdir or any directory above it
    # (a workdir root inside a repository would otherwise steer every agent).
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
}


class ClaudeCodeAdapter(HarnessAdapter):
    """Run ``claude -p`` against an Anthropic-compatible endpoint."""

    name = "claude_code"
    default_binary = "claude"
    verification = (
        "verified: toy swarm 8/8 against vLLM 0.26.1 /v1/messages with Ergo "
        "on Aurora (jobs 9159014, 9159674, 9159732)"
    )
    install_hint = "Install Claude Code: https://docs.claude.com/en/docs/claude-code"

    def __init__(
        self,
        binary: str | None = None,
        *,
        permission_mode: str = "dontAsk",
        bare: bool = False,
        max_output_tokens: int | None = None,
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        super().__init__(binary, api_key=api_key, extra_args=extra_args)
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens < 1
        ):
            raise ValueError(
                "max_output_tokens must be a positive integer, "
                f"got {max_output_tokens!r}"
            )
        self.permission_mode = permission_mode
        self.bare = bare
        self.max_output_tokens = max_output_tokens

    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        env = self.base_env(task, endpoint, workdir)
        env.update({var: endpoint.model for var in _MODEL_VARS})
        env.update(_QUIET_VARS)
        if self.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.max_output_tokens)
        env.update(
            {
                "ANTHROPIC_BASE_URL": endpoint.url,
                "ANTHROPIC_API_KEY": self.api_key,
                "CLAUDE_CONFIG_DIR": str(Path(env["HOME"]) / ".claude"),
            }
        )
        argv = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--model",
            endpoint.model,
            "--permission-mode",
            self.permission_mode,
        ]
        if self.bare:
            argv.append("--bare")
        if task.json_schema is not None:
            argv += ["--json-schema", json.dumps(task.json_schema)]
        argv += self.extra_args
        tools = ",".join(task.tools)
        if tools:
            argv += ["--allowedTools", tools]
        # Variadic: must stay last, and the prompt must come on stdin.
        argv += ["--tools", tools]
        return HarnessCommand(argv, env, stdin_path=self.write_prompt(task, workdir))

    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        return parse_claude_style(returncode, stdout, stderr)

    def output_tokens_per_call(self) -> int:
        return self.max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        dropped = sorted(set(tools) - BARE_TOOLS) if self.bare else []
        if not dropped:
            return []
        return [
            f"claude --bare exposes only {sorted(BARE_TOOLS)}; these tools will "
            f"be unavailable: {dropped}"
        ]
