"""Harness adapter interface.

A *harness* is a headless coding-agent CLI (OpenClaude, Claude Code,
Codex, ...).  A :class:`HarnessAdapter` knows how to point one harness at
one endpoint: it turns ``(task, endpoint, workdir)`` into a command line,
an environment and a prompt file, and turns the process output back into
a :class:`HarnessResult`.  The runner owns the process lifetime
(timeouts, kills, retries); adapters never start agent processes.

Environment rule (default deny): a harness inherits only the variables
in :data:`ALLOWED_ENV` (``PATH``, locale, ``TZ``, ``TERM``, ``TMPDIR``,
user name, proxy settings) plus the names a task lists in
``env_passthrough``.  The adapter then sets its own variables (endpoint,
model, key, an isolated ``HOME``), which nothing inherited can override.
Tokens such as ``HF_TOKEN`` or ``GH_TOKEN`` never reach an agent unless
passed through by name.  This also keeps out the Argo-proxy
``OPENAI_BASE_URL`` that Aurora login shells export, and a parent Claude
Code session's ``ANTHROPIC_AUTH_TOKEN``, which Claude Code would otherwise
send to the vLLM endpoint as a Bearer token.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

from exaforge.swarm.private import private_dir, write_private

#: The only inherited variables a harness sees (plus ``env_passthrough``).
ALLOWED_ENV: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "TZ",
        "TERM",
        "TMPDIR",
        "USER",
        "LOGNAME",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    }
)
#: Inherited by prefix (``LC_ALL``, ``LC_CTYPE``, ...).
ALLOWED_ENV_PREFIXES: tuple[str, ...] = ("LC_",)

#: Set only by adapters and the runner, never inherited or passed through
#: (``CLAUDE`` covers ``CLAUDECODE``, ``CLAUDE_CODE_*``, ``CLAUDE_CONFIG_DIR``;
#: ``PI_`` and ``HERMES_`` are where those CLIs look for their config).
RESERVED_ENV_PREFIXES: tuple[str, ...] = (
    "OPENAI_",
    "ANTHROPIC_",
    "CLAUDE",
    "CODEX_",
    "PI_",
    "HERMES_",
    "EXAFORGE_SWARM_",
)
RESERVED_ENV: frozenset[str] = frozenset({"HOME"})

#: Set by the runner in every harness environment, unique per attempt.
MARKER_ENV = "EXAFORGE_SWARM_AGENT"

#: The agent's working directory inside the attempt's workdir: the runner
#: creates it empty and starts the harness there.  It is the agent's, which
#: may write, move or delete anything in it, so adapters keep their files
#: (prompt, HOME, harness config) beside it in the workdir, as the runner
#: keeps its capture (:data:`~exaforge.swarm.harness.streams.RUNNER_DIR`).
AGENT_CWD = "work"

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: One exact tool name, as an allowlist entry: letters, digits and ``_``
#: (``Bash``, ``WebFetch``, ``read_file``, ``mcp__server__tool``).
_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
#: Words harnesses read as a whole set of tools: ``--tools default``
#: (Claude Code, OpenClaude) and Hermes's ``all``.
TOOL_ALIASES = frozenset({"all", "default"})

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
    env_passthrough : tuple[str, ...]
        Extra variables copied from the runner's environment (see
        :func:`check_env_passthrough`).
    """

    task_id: str
    prompt: str
    tools: tuple[str, ...] = ()
    json_schema: dict[str, Any] | None = None
    env_passthrough: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_tool_names(self.tools)  # no adapter ever sees anything else


@dataclass(frozen=True)
class EndpointRef:
    """The endpoint an agent talks to: base URL without ``/v1``, the served
    model name (vLLM ``--served-model-name``) and, when preflight read it
    from ``GET /v1/models``, the model's ``max_model_len``."""

    url: str
    model: str
    max_model_len: int | None = None

    @property
    def host(self) -> str:
        return urlparse(self.url).hostname or ""


@dataclass
class HarnessCommand:
    """What the runner executes: ``argv`` with ``env``, in the agent's
    working directory (``workdir / AGENT_CWD``), stdin from ``stdin_path``
    (the prompt file)."""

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
        Executable name (looked up on ``PATH``) or path; defaults to
        :attr:`default_binary`.  A relative path is made absolute here,
        against the launch directory, because agents run in their workdirs.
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
        api_key: str = DUMMY_API_KEY,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.binary = resolve_executable(binary or self.default_binary)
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
        harness config), but never into ``workdir / AGENT_CWD``: the harness
        runs there, and its agent may overwrite or delete anything in it.
        Must not start processes.
        """

    @abstractmethod
    def parse_result(
        self, returncode: int, stdout: str, stderr: str, workdir: Path
    ) -> HarnessResult:
        """Parse a finished run's output (and any files it left in
        *workdir*) into a :class:`HarnessResult`.  *stdout* is the tail of
        the runner's capture; the whole of it is at
        :func:`~exaforge.swarm.harness.streams.capture_file`."""

    def check_tools(self, tools: Sequence[str]) -> list[str]:
        """Return warnings about a tool allowlist this harness cannot
        honour exactly (default: none); raise ``ValueError`` for one it must
        not run with."""
        return []

    def output_tokens_per_call(self) -> int | None:
        """The ``max_tokens`` the harness requests per model call, if known.

        vLLM rejects a request whose prompt plus ``max_tokens`` exceeds the
        model's ``max_model_len``, so this bounds the usable context.
        """
        return None

    def version_env(self) -> dict[str, str]:
        """Extra variables for the ``--version`` check (default: none)."""
        return {}

    def healthcheck(self, timeout: float = 30.0) -> HealthReport:
        """Check that the binary exists and answers ``--version``; the
        report names it by its absolute path."""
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
        # A relative PATH entry (`bin`) gives a relative path, which would not
        # resolve from another directory (Codex's sandbox probe, the agents).
        path = os.path.abspath(path)
        try:
            with tempfile.TemporaryDirectory(prefix="exaforge-healthcheck-") as home:
                proc = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env={**harness_env(), "HOME": home, **self.version_env()},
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

    def base_env(
        self, task: AgentTask, endpoint: EndpointRef, workdir: Path
    ) -> dict[str, str]:
        """The allowlisted parent variables plus the task's passthrough, the
        endpoint host exempted from any HTTP proxy, and an empty ``HOME``
        inside the workdir (no user settings, hooks, credentials or memory
        files).  Adapters add their own variables on top."""
        require_absolute(workdir)
        env = harness_env(passthrough=task.env_passthrough)
        if endpoint.host:
            add_no_proxy(env, endpoint.host)
        home = private_dir(workdir / "home")
        env["HOME"] = str(home)
        return env

    def write_prompt(self, task: AgentTask, workdir: Path) -> Path:
        """Write the prompt to ``workdir/prompt.txt`` (fed on stdin)."""
        path = require_absolute(workdir) / "prompt.txt"
        write_private(path, task.prompt)
        return path


def require_absolute(workdir: Path) -> Path:
    """Refuse a relative workdir.  The harness runs in a directory below it
    (:data:`AGENT_CWD`), so every path an adapter derives from the workdir
    (HOME, CODEX_HOME, output files) must be absolute, or it would resolve
    beneath that directory instead."""
    if not Path(workdir).is_absolute():
        raise ValueError(f"workdir must be an absolute path, got {str(workdir)!r}")
    return Path(workdir)


def resolve_executable(binary: str) -> str:
    """An explicit path (``./bin/claude``, ``~/bin/claude``) becomes absolute
    now, while the working directory is still the launch directory; a bare
    name (``claude``) is left for the ``PATH`` lookup."""
    expanded = os.path.expanduser(binary)
    separators = (os.sep, os.altsep) if os.altsep else (os.sep,)
    if any(sep in expanded for sep in separators):
        return os.path.abspath(expanded)
    return expanded


def harness_env(
    parent: dict[str, str] | None = None, passthrough: Sequence[str] = ()
) -> dict[str, str]:
    """The inherited part of a harness environment: the variables of
    *parent* (default ``os.environ``) in :data:`ALLOWED_ENV` or with an
    allowed prefix, plus the *passthrough* names that are set."""
    source = os.environ if parent is None else parent
    env = {
        k: v
        for k, v in source.items()
        if k in ALLOWED_ENV or k.startswith(ALLOWED_ENV_PREFIXES)
    }
    for name in check_env_passthrough(passthrough):
        if name in source:
            env[name] = source[name]
    return env


def check_tool_names(tools: Sequence[str]) -> list[str]:
    """Validate an allowlist (``agent.tools``); return it as a list.

    Allowlists fail closed: every entry must name exactly one tool, so
    ``ValueError`` for anything a harness could read as more.  That covers
    an empty or blank entry, a ``,`` or space (both separate list items),
    ``+name``/``-name`` (Pi's changes to its default tools; a leading ``-``
    is also an option to the CLI), ``*`` patterns, permission rules such as
    ``Bash(git:*)``, and :data:`TOOL_ALIASES`.  Each adapter then accepts
    only the names it can grant exactly.
    """
    bad = [
        t
        for t in tools
        if not isinstance(t, str)
        or not _TOOL_NAME.fullmatch(t)
        or t.lower() in TOOL_ALIASES
    ]
    if bad:
        raise ValueError(
            f"agent.tools {bad!r} are not exact tool names: each entry names one "
            "tool (letters, digits and _), never a list, pattern, modifier, "
            f"permission rule or {sorted(TOOL_ALIASES)}"
        )
    return list(tools)


def check_env_passthrough(names: Sequence[str]) -> list[str]:
    """Validate ``env_passthrough`` names; return them as a list.

    Raises ``ValueError`` for a malformed name or one an adapter sets
    itself (``HOME``, ``OPENAI_*``, ``ANTHROPIC_*``, ``CLAUDE*``,
    ``CODEX_*``, ``PI_*``, ``HERMES_*``, ``EXAFORGE_SWARM_*``).
    """
    for name in names:
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"env_passthrough: {name!r} is not a variable name")
        if name in RESERVED_ENV or name.startswith(RESERVED_ENV_PREFIXES):
            raise ValueError(
                f"env_passthrough: {name} is set by the harness adapter and "
                "cannot be passed through"
            )
    return list(names)


def add_no_proxy(env: dict[str, str], host: str) -> None:
    """Exempt *host* from the HTTP proxy in *env*.

    Compute nodes reach the internet through an HTTP proxy, and harnesses
    honour ``HTTPS_PROXY``/``HTTP_PROXY`` for their own model calls too:
    without this exemption the call to the vLLM endpoint goes to the proxy,
    which cannot reach the high-speed-network hostnames.  Clients differ in
    which of ``no_proxy``/``NO_PROXY`` they read, so the two lists are
    merged, the host added, and the result written to both.  A ``*`` (no
    proxy at all) stays the sole value, since ``*,host`` is no wildcard.
    """
    entries: list[str] = []
    for key in ("no_proxy", "NO_PROXY"):
        for part in env.get(key, "").split(","):
            part = part.strip()
            if part and part not in entries:
                entries.append(part)
    if "*" not in entries and host not in entries:
        entries.append(host)
    env["no_proxy"] = env["NO_PROXY"] = "*" if "*" in entries else ",".join(entries)
