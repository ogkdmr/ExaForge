"""OpenClaude adapter (OpenAI chat-completions endpoint).

Verified invocation (plans/swarm.md journal, 2026-11-03/04/06)::

    <prompt on stdin> | env CLAUDE_CODE_USE_OPENAI=1 OPENAI_BASE_URL=http://<ep>/v1 \\
        OPENAI_API_KEY=x OPENAI_MODEL=<model> \\
        openclaude -p --bare --output-format json --no-session-persistence \\
        --permission-mode bypassPermissions --tools Bash

Gotchas encoded here:

* ``--tools <tools...>`` is variadic and swallows a positional prompt, so
  the prompt goes on **stdin** and ``--tools`` is the last argument.
* ``--bare`` skips CLAUDE.md, hooks and keychain reads, but also limits the
  built-in tools to Bash, Edit and Read (others are dropped silently).
* OpenClaude reports zero token usage when the stream carries none (vLLM
  sends streaming usage only on request), so token budgets cannot be
  enforced from its output; the wall-clock budget still applies.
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

#: Built-in tools that survive ``--bare`` (checked with OpenClaude 0.1.7
#: and Claude Code 2.1.335 against a mock endpoint).
BARE_TOOLS = frozenset({"Bash", "Edit", "Read"})


class OpenClaudeAdapter(HarnessAdapter):
    """Run ``openclaude -p`` against an OpenAI-compatible ``/v1`` endpoint."""

    name = "openclaude"
    default_binary = "openclaude"
    verification = (
        "verified: headless tool loop against vLLM gpt-oss-120b on Aurora "
        "(journal 2026-11-04 and 2026-11-06)"
    )
    install_hint = "Install with `npm install -g @gitlawb/openclaude`."

    def __init__(
        self,
        binary: str | None = None,
        *,
        permission_mode: str = "bypassPermissions",
        bare: bool = True,
        isolate_home: bool = True,
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        super().__init__(
            binary, isolate_home=isolate_home, api_key=api_key, extra_args=extra_args
        )
        self.permission_mode = permission_mode
        self.bare = bare

    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        env = self.base_env(endpoint, workdir)
        env.update(
            {
                "CLAUDE_CODE_USE_OPENAI": "1",
                "OPENAI_BASE_URL": f"{endpoint.url}/v1",
                "OPENAI_API_KEY": self.api_key,
                "OPENAI_MODEL": endpoint.model,
            }
        )
        argv = [self.binary, "-p"]
        if self.bare:
            argv.append("--bare")
        argv += [
            "--output-format",
            "json",
            "--no-session-persistence",
            "--permission-mode",
            self.permission_mode,
        ]
        if task.json_schema is not None:
            argv += ["--json-schema", json.dumps(task.json_schema)]
        argv += self.extra_args
        # Variadic: must stay last, and the prompt must come on stdin.
        argv += ["--tools", ",".join(task.tools)]
        return HarnessCommand(argv, env, stdin_path=self.write_prompt(task, workdir))

    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        return parse_claude_style(returncode, stdout, stderr)

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        dropped = sorted(set(tools) - BARE_TOOLS) if self.bare else []
        if not dropped:
            return []
        return [
            f"openclaude --bare exposes only {sorted(BARE_TOOLS)}; these tools "
            f"will be unavailable: {dropped} (set harness_options.openclaude.bare: "
            "false to keep them)"
        ]
