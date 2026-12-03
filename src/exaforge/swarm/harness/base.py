"""Harness adapter interface.

A *harness* is a headless coding-agent CLI (OpenClaude, Claude Code,
Codex, ...).  A :class:`HarnessAdapter` knows how to point one harness at
one endpoint: it turns ``(task, endpoint, workdir)`` into a command line,
an environment and a prompt file, and turns the process output back into
a :class:`HarnessResult`.  The runner owns the process lifetime
(timeouts, kills, retries); adapters never start agent processes.

Environment rule: the parent environment is copied **minus** every
variable that steers a harness (:data:`SCRUBBED_ENV_PREFIXES`), then the
adapter sets its own values explicitly.  On Aurora the login shell exports
an Argo-proxy ``OPENAI_BASE_URL``/``OPENAI_MODEL``/``CLAUDE_CODE_USE_OPENAI``,
and a parent Claude Code session exports ``ANTHROPIC_AUTH_TOKEN``, which
Claude Code would otherwise send to the vLLM endpoint as a Bearer token.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

#: Inherited variables removed before an adapter builds its environment
#: (``CLAUDE`` covers ``CLAUDECODE``, ``CLAUDE_CODE_*`` and
#: ``CLAUDE_CONFIG_DIR``).
SCRUBBED_ENV_PREFIXES: tuple[str, ...] = ("OPENAI_", "ANTHROPIC_", "CLAUDE", "CODEX_")

#: Placeholder API key; Aegis-launched vLLM endpoints do not check keys.
DUMMY_API_KEY = "dummy"


@dataclass(frozen=True)
class AgentTask:
    """One agent run: what the harness is asked to do.

    Attributes
    ----------
    task_id : str
        The work item's ID (used for logging only).
    prompt : str
        The full prompt, fed to the harness on stdin.
    tools : tuple[str, ...]
        Tool allowlist in the harness's own tool names (e.g. ``Bash``).
    json_schema : dict, optional
        Output schema handed to harnesses that support structured output.
    """

    task_id: str
    prompt: str
    tools: tuple[str, ...] = ()
    json_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class EndpointRef:
    """The endpoint an agent talks to: base URL without ``/v1``, and the
    served model name (vLLM ``--served-model-name``)."""

    url: str
    model: str

    @property
    def host(self) -> str:
        return urlparse(self.url).hostname or ""


@dataclass
class HarnessCommand:
    """What the runner executes: ``argv`` with ``env``, cwd = workdir,
    stdin from ``stdin_path`` (the prompt file)."""

    argv: list[str]
    env: dict[str, str]
    stdin_path: Path | None = None


@dataclass
class TokenUsage:
    """Token counts as reported by the harness, summed over the run."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total,
        }


@dataclass
class HarnessResult:
    """Parsed outcome of one harness process.

    ``malformed`` means the output could not be parsed at all (no result
    envelope).  ``ok`` means the harness itself reported success; whether
    the answer is a valid *task* result is decided later by the task.
    ``usage`` is ``None`` when the harness reported no token counts.
    """

    ok: bool
    answer: str | None = None
    structured: Any = None
    usage: TokenUsage | None = None
    num_turns: int | None = None
    error: str | None = None
    malformed: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthReport:
    """Result of :meth:`HarnessAdapter.healthcheck`."""

    ok: bool
    harness: str
    binary: str | None
    version: str | None
    message: str


class HarnessAdapter(ABC):
    """Base class for harness adapters.

    Parameters
    ----------
    binary : str, optional
        Executable name or path; defaults to :attr:`default_binary`.
    isolate_home : bool
        Give every agent its own empty ``HOME`` inside its workdir, so no
        user settings, hooks, credentials or memory files leak in.
    api_key : str
        Key passed to the endpoint (vLLM ignores it unless ``--api-key``).
    extra_args : sequence of str
        Extra CLI arguments, inserted before the tool list.
    """

    #: Registry name, e.g. ``"openclaude"``.
    name: ClassVar[str]
    #: Executable looked up on ``PATH`` when no ``binary`` is given.
    default_binary: ClassVar[str]
    #: Human-readable verification status, shown by ``healthcheck``.
    verification: ClassVar[str] = "unverified"
    #: Printed when the binary is missing.
    install_hint: ClassVar[str] = ""

    def __init__(
        self,
        binary: str | None = None,
        *,
        isolate_home: bool = True,
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.binary = binary or self.default_binary
        self.isolate_home = isolate_home
        self.api_key = api_key
        self.extra_args = list(extra_args)

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    @abstractmethod
    def build_command(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> HarnessCommand:
        """Build the command for one agent run.

        May write files into *workdir* (the prompt, an isolated home,
        harness config).  Must not start processes.
        """

    @abstractmethod
    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        """Parse a finished run's output (and any files it left in
        *workdir*) into a :class:`HarnessResult`."""

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        """Return warnings about a tool allowlist this harness cannot
        honour exactly (default: none)."""
        return []

    def healthcheck(self, timeout: float = 30.0) -> HealthReport:
        """Check that the binary exists and answers ``--version``."""
        path = shutil.which(self.binary)
        if path is None:
            hint = f" {self.install_hint}" if self.install_hint else ""
            return HealthReport(
                False,
                self.name,
                None,
                None,
                f"{self.name}: executable {self.binary!r} not found on PATH."
                f"{hint} (adapter status: {self.verification})",
            )
        try:
            proc = subprocess.run(
                [path, "--version"],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=scrubbed_env(),
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return HealthReport(
                False,
                self.name,
                path,
                None,
                f"{self.name}: `{path} --version` failed: {exc}",
            )
        output = (proc.stdout.strip() or proc.stderr.strip()).splitlines()
        version = output[0] if output else None
        if proc.returncode != 0:
            return HealthReport(
                False,
                self.name,
                path,
                version,
                f"{self.name}: `{path} --version` exited {proc.returncode}",
            )
        return HealthReport(
            True,
            self.name,
            path,
            version,
            f"{self.name} {version or '(unknown version)'} at {path} "
            f"(adapter status: {self.verification})",
        )

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------

    def base_env(self, endpoint: EndpointRef, workdir: Path) -> dict[str, str]:
        """Parent environment without harness-steering variables, with the
        endpoint host exempted from any HTTP proxy, and (optionally) an
        isolated ``HOME``."""
        env = scrubbed_env()
        if endpoint.host:
            add_no_proxy(env, endpoint.host)
        if self.isolate_home:
            home = workdir / "home"
            home.mkdir(parents=True, exist_ok=True)
            env["HOME"] = str(home)
        return env

    def write_prompt(self, task: AgentTask, workdir: Path) -> Path:
        """Write the prompt to ``workdir/prompt.txt`` (fed on stdin)."""
        path = workdir / "prompt.txt"
        path.write_text(task.prompt, encoding="utf-8")
        return path


def scrubbed_env(parent: dict[str, str] | None = None) -> dict[str, str]:
    """Copy of *parent* (default ``os.environ``) without the variables in
    :data:`SCRUBBED_ENV_PREFIXES`."""
    source = os.environ if parent is None else parent
    return {k: v for k, v in source.items() if not k.startswith(SCRUBBED_ENV_PREFIXES)}


def add_no_proxy(env: dict[str, str], host: str) -> None:
    """Append *host* to ``no_proxy``/``NO_PROXY`` in *env*.

    Compute nodes reach the internet through an HTTP proxy, and harnesses
    honour ``HTTPS_PROXY``/``HTTP_PROXY`` for their own model calls too:
    without this exemption the call to the vLLM endpoint goes to the proxy,
    which cannot reach the high-speed-network hostnames.
    """
    for key in ("no_proxy", "NO_PROXY"):
        parts = [p.strip() for p in env.get(key, "").split(",") if p.strip()]
        if host not in parts:
            parts.append(host)
        env[key] = ",".join(parts)
