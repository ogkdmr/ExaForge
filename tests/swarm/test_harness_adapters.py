"""Harness adapters: command and environment construction, result parsing,
health checks.  No harness binary or network is used, except the fake."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib
import yaml

from exaforge.swarm.harness import (
    HARNESSES,
    AgentTask,
    ClaudeCodeAdapter,
    CodexAdapter,
    EndpointRef,
    HermesAdapter,
    OpenClaudeAdapter,
    PiAdapter,
    get_harness,
)
from exaforge.swarm.harness.base import (
    ALLOWED_ENV,
    add_no_proxy,
    check_env_passthrough,
    harness_env,
)
from exaforge.swarm.harness.codex import _toml_str
from exaforge.swarm.harness.hermes import HERMES_TOOL_NAMES, TOOLSET_TOOLS, TOOLSETS
from exaforge.swarm.harness.streams import capture_file

EP = EndpointRef("http://x1000c0s0b0n0.hsn.cm.aurora.alcf.anl.gov:8000", "ergo")
TASK = AgentTask("item-1", "Do the thing.\nWith {braces} intact.", ("Bash", "Read"))
#: For Hermes, which grants Read only with the rest of its `file` toolset.
HERMES_TASK = AgentTask(
    TASK.task_id, TASK.prompt, ("Bash", "Read", "Write", "Edit", "Grep")
)


@pytest.fixture(autouse=True)
def hostile_parent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment on an Aurora login shell inside a Claude Code session:
    an Argo proxy for OpenAI, a real Anthropic token, nested-session vars,
    and the facility proxy."""
    for key, value in {
        "OPENAI_BASE_URL": "http://argo-proxy.local:44497/v1",
        "OPENAI_MODEL": "argo-gpt",
        "OPENAI_API_KEY": "argo-secret",
        "CLAUDE_CODE_USE_OPENAI": "1",
        "ANTHROPIC_AUTH_TOKEN": "real-anthropic-secret",
        "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
        "ANTHROPIC_MODEL": "some-claude",
        "CLAUDECODE": "1",
        "CLAUDE_CONFIG_DIR": "/home/user/.claude",
        "CODEX_HOME": "/home/user/.codex",
        "HTTPS_PROXY": "http://proxy.alcf.anl.gov:3128",
        "no_proxy": "localhost,127.0.0.1",
        "HOME": "/home/user",
        "HF_TOKEN": "hf-secret",
        "GH_TOKEN": "gh-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
        "LD_LIBRARY_PATH": "/opt/aurora/lib",
        "LC_ALL": "C.UTF-8",
        "TZ": "America/Chicago",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("NO_PROXY", raising=False)


def assert_no_secret_leaks(env: dict[str, str]) -> None:
    for secret in (
        "real-anthropic-secret",
        "argo-secret",
        "hf-secret",
        "gh-secret",
        "aws-secret",
        "/tmp/ssh-agent.sock",
    ):
        assert secret not in env.values()
    for name in (
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDECODE",
        "HF_TOKEN",
        "GH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "SSH_AUTH_SOCK",
        "LD_LIBRARY_PATH",
    ):
        assert name not in env, name
    assert env.get("OPENAI_BASE_URL", "").startswith("http://argo") is False
    assert env["HOME"] != "/home/user"
    assert env["LC_ALL"] == "C.UTF-8" and env["TZ"] == "America/Chicago"


def inherited_keys(env: dict[str, str], adapter_keys: set[str]) -> set[str]:
    """Keys that are neither allowlisted nor set by the adapter."""
    return {
        k
        for k in env
        if k not in ALLOWED_ENV and not k.startswith("LC_") and k not in adapter_keys
    }


def assert_proxy_exempt(env: dict[str, str]) -> None:
    for key in ("no_proxy", "NO_PROXY"):
        assert EP.host in env[key].split(",")
    assert env["no_proxy"].startswith("localhost,127.0.0.1,")
    assert env["HTTPS_PROXY"] == "http://proxy.alcf.anl.gov:3128"  # tools still use it


class TestEnvHelpers:
    def test_allowlist_is_default_deny(self) -> None:
        parent = {
            "PATH": "/bin",
            "LANG": "C",
            "LC_CTYPE": "C",
            "TZ": "UTC",
            "TERM": "xterm",
            "TMPDIR": "/tmp",
            "USER": "u",
            "LOGNAME": "u",
            "https_proxy": "p",
            "HTTPS_PROXY": "p",
            "no_proxy": "n",
            "NO_PROXY": "n",
            "http_proxy": "p",
            "HTTP_PROXY": "p",
            "HOME": "/home/u",
            "HF_TOKEN": "t",
            "GH_TOKEN": "t",
            "OPENAI_API_KEY": "k",
            "CLAUDECODE": "1",
            "SHELL": "/bin/zsh",
            "PYTHONPATH": "/x",
            "NCBI_API_KEY": "k",
        }
        env = harness_env(parent)
        assert set(env) == ALLOWED_ENV | {"LC_CTYPE"}
        assert harness_env(parent, ["NCBI_API_KEY", "UNSET_VAR"])["NCBI_API_KEY"] == "k"
        assert "UNSET_VAR" not in harness_env(parent, ["UNSET_VAR"])

    @pytest.mark.parametrize(
        "name",
        [
            "HOME",
            "OPENAI_API_KEY",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CONFIG_DIR",
            "CLAUDECODE",
            "CODEX_HOME",
            "PI_CODING_AGENT_DIR",
            "HERMES_HOME",
            "EXAFORGE_SWARM_AGENT",
        ],
    )
    def test_reserved_names_cannot_be_passed_through(self, name: str) -> None:
        with pytest.raises(ValueError, match="set by the harness adapter"):
            check_env_passthrough([name])

    def test_bad_names(self) -> None:
        for bad in ("", "A-B", "1ABC", "A B"):
            with pytest.raises(ValueError):
                check_env_passthrough([bad])
        assert check_env_passthrough(["NCBI_API_KEY", "_X1"]) == ["NCBI_API_KEY", "_X1"]

    def test_add_no_proxy_is_idempotent(self) -> None:
        env = {"no_proxy": "a,b"}
        add_no_proxy(env, "c")
        add_no_proxy(env, "c")
        assert env["no_proxy"] == env["NO_PROXY"] == "a,b,c"

    def test_uppercase_exemptions_reach_both_forms(self) -> None:
        # Review follow-up: with only NO_PROXY set, the new lowercase no_proxy
        # held just the endpoint, so lowercase-first clients lost the rest.
        env = {"NO_PROXY": "localhost, .hsn.example"}
        add_no_proxy(env, "node1")
        assert env["no_proxy"] == env["NO_PROXY"] == "localhost,.hsn.example,node1"

    def test_both_forms_are_merged(self) -> None:
        env = {"no_proxy": "a,b", "NO_PROXY": "b,c"}
        add_no_proxy(env, "node1")
        assert env["no_proxy"] == env["NO_PROXY"] == "a,b,c,node1"

    @pytest.mark.parametrize(
        "env",
        [{"no_proxy": "*"}, {"NO_PROXY": " * "}, {"no_proxy": "a", "NO_PROXY": "*"}],
    )
    def test_wildcard_stays_a_wildcard(self, env: dict[str, str]) -> None:
        add_no_proxy(env, "node1")  # "*,node1" would stop meaning "everything"
        assert env["no_proxy"] == env["NO_PROXY"] == "*"


class TestOpenClaude:
    def test_verified_invocation(self, tmp_path: Path) -> None:
        cmd = OpenClaudeAdapter().build_command(TASK, EP, tmp_path)
        assert cmd.argv[:2] == ["openclaude", "-p"]
        for flag in ("--bare", "--no-session-persistence"):
            assert flag in cmd.argv
        assert cmd.argv[cmd.argv.index("--output-format") + 1] == "json"
        assert cmd.argv[cmd.argv.index("--permission-mode") + 1] == "bypassPermissions"
        # --tools is variadic: it must be last, and the prompt goes on stdin.
        assert cmd.argv[-2:] == ["--tools", "Bash,Read"]
        assert TASK.prompt not in cmd.argv
        assert cmd.stdin_path is not None and cmd.stdin_path.read_text() == TASK.prompt

    def test_env_overrides_argo_proxy(self, tmp_path: Path) -> None:
        env = OpenClaudeAdapter().build_command(TASK, EP, tmp_path).env
        assert env["CLAUDE_CODE_USE_OPENAI"] == "1"
        assert env["OPENAI_BASE_URL"] == f"{EP.url}/v1"
        assert env["OPENAI_MODEL"] == "ergo"
        assert env["OPENAI_API_KEY"] == "dummy"
        assert not any(k.startswith("ANTHROPIC_") for k in env)
        assert env["HOME"] == str(tmp_path / "home") and (tmp_path / "home").is_dir()
        adapter_keys = {
            "HOME",
            "CLAUDE_CODE_USE_OPENAI",
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_MODEL",
        }
        assert inherited_keys(env, adapter_keys) == set()
        assert_no_secret_leaks(env)
        assert_proxy_exempt(env)

    def test_json_schema_and_no_tools(self, tmp_path: Path) -> None:
        task = AgentTask("i", "p", (), {"type": "object"})
        argv = OpenClaudeAdapter().build_command(task, EP, tmp_path).argv
        assert json.loads(argv[argv.index("--json-schema") + 1]) == {"type": "object"}
        assert argv[-2:] == ["--tools", ""]

    def test_bare_tool_warning(self) -> None:
        assert OpenClaudeAdapter().check_tools(["Bash", "Read"]) == []
        (warning,) = OpenClaudeAdapter().check_tools(["Bash", "WebFetch"])
        assert "WebFetch" in warning
        assert OpenClaudeAdapter(bare=False).check_tools(["WebFetch"]) == []


class TestClaudeCode:
    def test_command(self, tmp_path: Path) -> None:
        argv = ClaudeCodeAdapter().build_command(TASK, EP, tmp_path).argv
        assert argv[:2] == ["claude", "-p"]
        assert argv[argv.index("--output-format") + 1] == "json"
        assert argv[argv.index("--model") + 1] == "ergo"
        assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
        assert argv[argv.index("--allowedTools") + 1] == "Bash,Read"
        assert "--no-session-persistence" in argv
        assert "--bare" not in argv  # --bare would drop tools outside Bash/Edit/Read
        assert argv[-2:] == ["--tools", "Bash,Read"]
        assert TASK.prompt not in argv

    def test_env(self, tmp_path: Path) -> None:
        env = ClaudeCodeAdapter().build_command(TASK, EP, tmp_path).env
        assert env["ANTHROPIC_BASE_URL"] == EP.url  # the CLI appends /v1/messages
        assert env["ANTHROPIC_API_KEY"] == "dummy"
        for var in (
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
        ):
            assert env[var] == "ergo", var
        for var in (
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "DISABLE_TELEMETRY",
            "DISABLE_AUTOUPDATER",
            "DISABLE_ERROR_REPORTING",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS",
        ):
            assert env[var] == "1", var
        assert env["ENABLE_TOOL_SEARCH"] == "false"
        assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"  # no CLAUDE.md above
        home = tmp_path / "home"
        assert env["HOME"] == str(home) and home.is_dir()
        assert env["CLAUDE_CONFIG_DIR"] == str(home / ".claude")
        assert "CLAUDE_CODE_USE_OPENAI" not in env
        adapter_keys = {
            "HOME",
            "CLAUDE_CONFIG_DIR",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "DISABLE_TELEMETRY",
            "DISABLE_AUTOUPDATER",
            "DISABLE_ERROR_REPORTING",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS",
            "ENABLE_TOOL_SEARCH",
            "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
        }
        assert inherited_keys(env, adapter_keys) == set()
        assert_no_secret_leaks(env)
        assert_proxy_exempt(env)

    def test_max_output_tokens(self, tmp_path: Path) -> None:
        default = ClaudeCodeAdapter()
        assert default.output_tokens_per_call() == 32000  # the CLI's own default
        assert (
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS"
            not in default.build_command(TASK, EP, tmp_path).env
        )
        adapter = get_harness("claude_code", max_output_tokens=8192)
        assert adapter.output_tokens_per_call() == 8192
        env = adapter.build_command(TASK, EP, tmp_path).env
        assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"
        for bad in (0, -1, "8k", True):
            with pytest.raises(ValueError, match="positive integer"):
                ClaudeCodeAdapter(max_output_tokens=bad)  # type: ignore[arg-type]
        assert OpenClaudeAdapter().output_tokens_per_call() is None
        assert CodexAdapter().output_tokens_per_call() is None

    def test_no_tools_means_empty_allowlist(self, tmp_path: Path) -> None:
        argv = ClaudeCodeAdapter().build_command(AgentTask("i", "p"), EP, tmp_path).argv
        assert "--allowedTools" not in argv and argv[-2:] == ["--tools", ""]

    def test_options(self, tmp_path: Path) -> None:
        adapter = get_harness(
            "claude_code",
            "/opt/claude",
            permission_mode="bypassPermissions",
            bare=True,
            extra_args=["--effort", "low"],
        )
        argv = adapter.build_command(TASK, EP, tmp_path).argv
        assert argv[0] == "/opt/claude" and "--bare" in argv
        assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
        assert argv.index("--effort") < argv.index("--tools")
        assert adapter.check_tools(["Bash", "Grep"]) and not adapter.check_tools(
            ["Bash"]
        )


class TestCodex:
    def test_config_toml(self, tmp_path: Path) -> None:
        cmd = CodexAdapter().build_command(TASK, EP, tmp_path)
        home = Path(cmd.env["CODEX_HOME"])
        assert home == tmp_path / "codex_home"
        config = tomllib.loads((home / "config.toml").read_text())
        assert config["model"] == "ergo"
        assert config["model_provider"] == "exaforge"
        assert config["approval_policy"] == "never"
        assert config["sandbox_mode"] == "workspace-write"
        # Commands may write the workspace (the cwd), temp space and HOME.
        assert config["sandbox_workspace_write"] == {
            "network_access": True,
            "writable_roots": [cmd.env["HOME"]],
        }
        provider = config["model_providers"]["exaforge"]
        assert provider["base_url"] == f"{EP.url}/v1"
        assert provider["wire_api"] == "responses"
        assert cmd.env[provider["env_key"]] == "dummy"
        # Only function tools, no network but the endpoint, no login shell.
        assert config["allow_login_shell"] is False
        assert config["web_search"] == "disabled"
        assert config["agents"] == {"enabled": False}
        assert config["features"] == {"goals": False, "plugins": False}
        assert config["tools"] == {
            "experimental_request_user_input": {"enabled": False}
        }
        assert config["skills"] == {"bundled": {"enabled": False}}
        assert config["check_for_update_on_startup"] is False
        assert config["analytics"] == config["feedback"] == {"enabled": False}
        assert config["history"] == {"persistence": "none"}
        # No AGENTS.md from the workdir or above it (Codex reads them up to
        # the repository root): 0 bytes of project instructions.
        assert config["project_doc_max_bytes"] == 0
        assert "model_context_window" not in config  # unknown without preflight

    @pytest.mark.parametrize(
        "value",
        [
            "/scratch/\U0001f9ea/home",
            "caf\u00e9",
            'q"b\\c',
            "t\tn\nr\rb\bf\f",
            "\x00\x1f\x7f",
            "\x85\u2028\u2029",
            "",
        ],
    )
    def test_toml_strings_round_trip(self, value: str) -> None:
        """Review of #31: the config's strings were written as JSON
        (json.dumps), whose escape for a character beyond U+FFFF is a UTF-16
        surrogate pair (\\ud83e\\uddea), which TOML refuses."""
        assert tomllib.loads(f"k = {_toml_str(value)}")["k"] == value

    def test_toml_refuses_invalid_unicode(self) -> None:
        with pytest.raises(ValueError, match="not valid Unicode"):
            _toml_str("/scratch/\udcff")  # a path byte that is not UTF-8

    def test_non_bmp_scratch_path(self, tmp_path: Path) -> None:
        """Review of #31: a workdir below a directory named with an emoji put
        an invalid TOML escape into writable_roots, so Codex could not load
        its config, and every workspace-write attempt failed."""
        workdir = tmp_path / "scratch-\U0001f9ea" / "attempt"
        ep = EndpointRef(EP.url, "model-\U0001f9ea")
        cmd = CodexAdapter().build_command(TASK, ep, workdir)
        text = (workdir / "codex_home" / "config.toml").read_text(encoding="utf-8")
        config = tomllib.loads(text)
        assert "\U0001f9ea" in cmd.env["HOME"]
        assert config["sandbox_workspace_write"]["writable_roots"] == [cmd.env["HOME"]]
        assert config["model"] == "model-\U0001f9ea"

    def test_context_window_from_preflight(self, tmp_path: Path) -> None:
        ep = EndpointRef(EP.url, "ergo", max_model_len=131072)
        CodexAdapter().build_command(TASK, ep, tmp_path)
        config = tomllib.loads((tmp_path / "codex_home" / "config.toml").read_text())
        assert config["model_context_window"] == 131072

    def test_command_and_env(self, tmp_path: Path) -> None:
        cmd = CodexAdapter().build_command(TASK, EP, tmp_path)
        assert cmd.argv[:3] == ["codex", "exec", "--json"]
        for flag in ("--skip-git-repo-check", "--strict-config", "--ephemeral"):
            assert flag in cmd.argv
        assert cmd.argv[cmd.argv.index("--output-last-message") + 1] == str(
            tmp_path / "last_message.txt"
        )
        assert cmd.argv[-1] == "-"  # prompt from stdin
        assert cmd.stdin_path is not None and cmd.stdin_path.read_text() == TASK.prompt
        assert not any(k.startswith("OPENAI_") for k in cmd.env)
        assert cmd.env["HOME"] == str(tmp_path / "home")
        adapter_keys = {
            "HOME",
            "CODEX_HOME",
            "EXAFORGE_SWARM_API_KEY",
            "TOKIO_WORKER_THREADS",
        }
        assert inherited_keys(cmd.env, adapter_keys) == set()
        assert_no_secret_leaks(cmd.env)
        assert_proxy_exempt(cmd.env)

    def test_worker_threads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Issue #29: Codex starts one Tokio worker per CPU (225 threads per
        agent on a 208-thread node), so 32 agents at once ran out of
        threads and crashed or hung. The adapter caps the workers."""

        def workers(adapter: CodexAdapter, task: AgentTask = TASK) -> str | None:
            return adapter.build_command(task, EP, tmp_path).env.get(
                "TOKIO_WORKER_THREADS"
            )

        assert workers(CodexAdapter()) == "4"
        assert workers(get_harness("codex", worker_threads=16)) == "16"
        # null: Codex's default (one per CPU), or a passed-through value;
        # otherwise the adapter's value wins over a passed-through one.
        monkeypatch.setenv("TOKIO_WORKER_THREADS", "7")
        passing = AgentTask("i", "p", env_passthrough=("TOKIO_WORKER_THREADS",))
        unset = get_harness("codex", worker_threads=None)
        assert workers(unset) is None
        assert workers(unset, passing) == "7"
        assert workers(CodexAdapter(), passing) == "4"
        for bad in (0, -1, "4", 2.0, True):
            with pytest.raises(ValueError, match="worker_threads"):
                CodexAdapter(worker_threads=bad)  # type: ignore[arg-type]

    def test_checks_run_with_the_thread_cap_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The --version and sandbox checks start Codex runtimes as well: left
        uncapped they need one thread per CPU each, and can fail on a busy node
        where capped agents still fit (review of #32)."""
        seen: list[dict[str, str]] = []

        def fake_run(cmd, **kw):  # type: ignore[no-untyped-def]
            seen.append(kw["env"])
            out = "codex-cli 0.173.0" if "--version" in cmd else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        adapter = CodexAdapter("/bin/true", sandbox="workspace-write")
        adapter.healthcheck()
        assert len(seen) == 2  # --version, then the sandbox probe
        assert all(env.get("TOKIO_WORKER_THREADS") == "4" for env in seen)
        seen.clear()
        get_harness("codex", binary="/bin/true", worker_threads=None,
                    sandbox="workspace-write").healthcheck()
        assert seen and all("TOKIO_WORKER_THREADS" not in env for env in seen)

    def test_schema_file_and_danger_mode(self, tmp_path: Path) -> None:
        task = AgentTask("i", "p", (), {"type": "object"})
        cmd = CodexAdapter(sandbox="danger-full-access").build_command(
            task, EP, tmp_path
        )
        schema_path = Path(cmd.argv[cmd.argv.index("--output-schema") + 1])
        assert json.loads(schema_path.read_text()) == {"type": "object"}
        config = tomllib.loads((tmp_path / "codex_home" / "config.toml").read_text())
        assert config["sandbox_mode"] == "danger-full-access"
        assert "sandbox_workspace_write" not in config

    def test_bad_options(self) -> None:
        with pytest.raises(ValueError):
            CodexAdapter(sandbox="yolo")

    def test_wire_api_option(self, tmp_path: Path) -> None:
        """Manifests written for the earlier adapter may say
        `wire_api: responses`; Codex 0.173 accepts no other value."""
        adapter = get_harness("codex", wire_api="responses")
        adapter.build_command(TASK, EP, tmp_path)
        config = tomllib.loads((tmp_path / "codex_home" / "config.toml").read_text())
        assert config["model_providers"]["exaforge"]["wire_api"] == "responses"
        with pytest.raises(ValueError, match="only 'responses'"):
            CodexAdapter(wire_api="chat")

    def test_tools_not_applied_warning(self) -> None:
        assert CodexAdapter().check_tools([]) == []
        assert "not applied" in CodexAdapter().check_tools(["Bash"])[0]


def _claude_envelope(**overrides: object) -> str:
    env = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "done",
        "num_turns": 2,
        "session_id": "s",
        "total_cost_usd": 0.0,
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 5,
            "cache_read_input_tokens": 50,
            "output_tokens": 20,
        },
        "permission_denials": [{"tool_name": "Write"}],
    }
    env.update(overrides)
    return json.dumps(env, ensure_ascii=False)  # non-ASCII raw, as JSON.stringify


class TestClaudeStyleParsing:
    @pytest.mark.parametrize("adapter", [OpenClaudeAdapter(), ClaudeCodeAdapter()])
    def test_success(self, adapter: OpenClaudeAdapter, tmp_path: Path) -> None:
        result = adapter.parse_result(
            0, "banner\n" + _claude_envelope() + "\n", "", tmp_path
        )
        assert result.ok and not result.malformed
        assert result.answer == "done" and result.num_turns == 2
        assert result.usage is not None
        assert (result.usage.input_tokens, result.usage.output_tokens) == (155, 20)
        assert (
            result.meta["session_id"] == "s" and result.meta["permission_denials"] == 1
        )

    def test_is_error(self, tmp_path: Path) -> None:
        out = _claude_envelope(
            is_error=True, subtype="success", result="API Error: 404"
        )
        result = OpenClaudeAdapter().parse_result(1, out, "", tmp_path)
        assert (
            not result.ok and not result.malformed and "API Error: 404" in result.error
        )

    def test_error_subtype(self, tmp_path: Path) -> None:
        result = ClaudeCodeAdapter().parse_result(
            0, _claude_envelope(subtype="error_max_turns"), "", tmp_path
        )
        assert not result.ok

    def test_zero_usage_is_unknown(self, tmp_path: Path) -> None:
        out = _claude_envelope(usage={"input_tokens": 0, "output_tokens": 0})
        assert OpenClaudeAdapter().parse_result(0, out, "", tmp_path).usage is None

    def test_structured_output(self, tmp_path: Path) -> None:
        out = _claude_envelope(structured_output={"a": 1})
        assert ClaudeCodeAdapter().parse_result(0, out, "", tmp_path).structured == {
            "a": 1
        }

    def test_pretty_printed(self, tmp_path: Path) -> None:
        out = json.dumps(json.loads(_claude_envelope()), indent=2)
        assert ClaudeCodeAdapter().parse_result(0, out, "", tmp_path).ok

    @pytest.mark.parametrize("eol", ["\n", "\r\n"])
    @pytest.mark.parametrize("adapter", [OpenClaudeAdapter(), ClaudeCodeAdapter()])
    def test_lf_framing(
        self, adapter: OpenClaudeAdapter, eol: str, tmp_path: Path
    ) -> None:
        """Issue #28: the CLIs end the result line with LF and write non-ASCII
        raw (JSON.stringify), so U+0085, U+2028 and U+2029 can sit inside its
        strings.  str.splitlines() broke the line at them, and with a banner
        line before it the result was unparseable.  CRLF still works."""
        answer = 'one\x85two three {"a": 1}'
        out = f"banner{eol}{_claude_envelope(result=answer)}{eol}"
        assert " " in out  # raw, as the CLIs write it
        result = adapter.parse_result(0, out, "", tmp_path)
        assert result.ok and not result.malformed and result.answer == answer

    @pytest.mark.parametrize(
        "stdout", ["", "garbage {not json", '{"type": "assistant"}']
    )
    def test_malformed(self, stdout: str, tmp_path: Path) -> None:
        result = OpenClaudeAdapter().parse_result(0, stdout, "boom on stderr", tmp_path)
        assert result.malformed and not result.ok and "boom on stderr" in result.error


class TestCodexParsing:
    def _events(self, *events: dict) -> str:
        """Codex's JSONL: one event per LF, non-ASCII raw (as serde_json)."""
        return "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n"

    def test_success_prefers_last_message_file(self, tmp_path: Path) -> None:
        (tmp_path / "last_message.txt").write_text("final from file")
        out = self._events(
            {"type": "thread.started", "thread_id": "t1"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "from events"},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10,
                    "cached_input_tokens": 8,
                    "output_tokens": 3,
                },
            },
        )
        result = CodexAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.answer == "final from file"
        assert result.usage is not None and result.usage.total == 13
        assert result.meta["thread_id"] == "t1"

    def test_falls_back_to_agent_message(self, tmp_path: Path) -> None:
        out = self._events(
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "from events"},
            }
        )
        result = CodexAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.answer == "from events" and result.usage is None

    def test_lf_framing(self, tmp_path: Path) -> None:
        """Codex frames its JSONL with LF and writes non-ASCII raw (serde_json),
        so U+0085, U+2028 and U+2029 inside a string are no line breaks.  Read
        from the stdout given (no capture file), str.splitlines() broke the
        agent_message line and the answer was lost."""
        text = 'one\x85two\u2028three\u2029{"a": 1}'
        out = self._events(
            {"type": "thread.started", "thread_id": "t1"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )
        assert "\u2028" in out  # raw, as Codex writes it
        result = CodexAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.answer == text
        assert result.usage is not None and result.usage.total == 13

    def test_turn_failed(self, tmp_path: Path) -> None:
        out = self._events(
            {"type": "turn.failed", "error": {"message": "stream error"}}
        )
        result = CodexAdapter().parse_result(1, out, "", tmp_path)
        assert not result.ok and "stream error" in result.error

    def test_malformed(self, tmp_path: Path) -> None:
        result = CodexAdapter().parse_result(
            2, "Error: unknown flag\n", "usage...", tmp_path
        )
        assert result.malformed

    def test_commands_and_warning_items(self, tmp_path: Path) -> None:
        """What Codex 0.173 printed when its sandbox could not start: a
        warning item, a failed command, exit 0.  The run is ok as far as
        Codex is concerned (the task's check judges the answer), and the
        failed command is counted."""
        out = self._events(
            {"type": "thread.started", "thread_id": "t"},
            {
                "type": "item.completed",
                "item": {"type": "error", "message": "Model metadata not found"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "aggregated_output": "bwrap: Creating new namespace failed",
                    "exit_code": 1,
                    "status": "failed",
                },
            },
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "done"},
            },
        )
        result = CodexAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.answer == "done"
        assert result.meta["commands"] == 1 and result.meta["failed_commands"] == 1


def _executable(path: Path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


class TestCodexSandboxProbe:
    BROKEN = (
        'case "$1" in\n'
        '  --version) echo "codex-cli 0.0.0" ;;\n'
        '  sandbox) echo "$@" > "$(dirname "$0")/probe_args.txt"\n'
        "    echo 'bwrap: Creating new namespace failed: nesting depth or "
        "/proc/sys/user/max_*_namespaces exceeded (ENOSPC)' >&2; exit 1 ;;\n"
        "esac\n"
    )

    def test_working_sandbox(self, fake_harness: str) -> None:
        report = CodexAdapter(fake_harness).healthcheck()  # the fake runs the probe
        assert report.ok, report.message

    def test_broken_sandbox_stops_the_run(self, tmp_path: Path) -> None:
        binary = _executable(tmp_path / "codex", self.BROKEN)
        report = CodexAdapter(binary, sandbox="read-only").healthcheck()
        assert not report.ok and report.version == "codex-cli 0.0.0"
        assert "'read-only' sandbox cannot run commands" in report.message
        assert "bwrap: Creating new namespace failed" in report.message
        assert "sandbox: danger-full-access" in report.message
        args = (tmp_path / "probe_args.txt").read_text().split()
        assert args[:3] == ["sandbox", "-c", 'sandbox_mode="read-only"']

    @pytest.mark.parametrize("network", [True, False])
    def test_probe_uses_the_configured_network_policy(
        self, tmp_path: Path, network: bool
    ) -> None:
        """The probe must test the sandbox agents get: with network on,
        Codex needs no network namespace, so a host may allow one policy and
        not the other."""
        binary = _executable(tmp_path / "codex", self.BROKEN)
        CodexAdapter(binary, network_access=network).healthcheck()  # workspace-write
        args = (tmp_path / "probe_args.txt").read_text().split()
        value = "true" if network else "false"
        assert args[:5] == [
            "sandbox",
            "-c",
            'sandbox_mode="workspace-write"',
            "-c",
            f"sandbox_workspace_write.network_access={value}",
        ]

    def test_unsandboxed_mode_is_not_probed(self, tmp_path: Path) -> None:
        binary = _executable(tmp_path / "codex", self.BROKEN)
        assert CodexAdapter(binary, sandbox="danger-full-access").healthcheck().ok
        assert not (tmp_path / "probe_args.txt").exists()

    def test_marker_not_exit_code_decides(self, tmp_path: Path) -> None:
        silent = _executable(tmp_path / "codex", "exit 0\n")  # no marker printed
        assert CodexAdapter(silent).sandbox_problem(silent) == "exit 0, no output"


class TestPi:
    def test_command(self, tmp_path: Path) -> None:
        cmd = PiAdapter().build_command(TASK, EP, tmp_path)
        argv = cmd.argv
        assert argv[:4] == ["pi", "--mode", "json", "--no-session"]
        assert argv[argv.index("--agent-dir") + 1] == str(tmp_path / "pi_agent")
        assert argv[argv.index("--provider") + 1] == "exaforge"
        assert argv[argv.index("--model") + 1] == "ergo"
        for flag in (
            "--offline",
            "--no-approve",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-context-files",
            "--no-mcp",
        ):
            assert flag in argv
        # Claude-style names are mapped to Pi's (an unknown name gives no tool).
        assert argv[argv.index("--tools") + 1] == "bash,read"
        assert TASK.prompt not in argv
        assert cmd.stdin_path is not None and cmd.stdin_path.read_text() == TASK.prompt

    def test_models_json(self, tmp_path: Path) -> None:
        PiAdapter().build_command(TASK, EP, tmp_path)
        models = json.loads((tmp_path / "pi_agent" / "models.json").read_text())
        provider = models["providers"]["exaforge"]
        assert provider["baseUrl"] == f"{EP.url}/v1"
        assert provider["api"] == "openai-completions"
        assert provider["apiKey"] == "$EXAFORGE_SWARM_API_KEY"  # from the env
        assert provider["models"] == [{"id": "ergo"}]

    def test_limits(self, tmp_path: Path) -> None:
        ep = EndpointRef(EP.url, "ergo", max_model_len=131072)
        adapter = get_harness("pi", max_output_tokens=8192, api="openai-responses")
        adapter.build_command(TASK, ep, tmp_path)
        models = json.loads((tmp_path / "pi_agent" / "models.json").read_text())
        provider = models["providers"]["exaforge"]
        assert provider["api"] == "openai-responses"
        assert provider["models"] == [
            {"id": "ergo", "maxTokens": 8192, "contextWindow": 131072}
        ]
        # Pi fits each request to the room left in contextWindow.
        assert adapter.output_tokens_per_call() is None
        assert PiAdapter().output_tokens_per_call() is None
        for bad in (0, -1, "8k", True):
            with pytest.raises(ValueError, match="positive integer"):
                PiAdapter(max_output_tokens=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="api must be"):
            PiAdapter(api="anthropic-messages")

    def test_env(self, tmp_path: Path) -> None:
        env = PiAdapter().build_command(TASK, EP, tmp_path).env
        assert env["EXAFORGE_SWARM_API_KEY"] == "dummy"
        assert env["HOME"] == str(tmp_path / "home") and (tmp_path / "home").is_dir()
        assert inherited_keys(env, {"HOME", "EXAFORGE_SWARM_API_KEY"}) == set()
        assert_no_secret_leaks(env)
        assert_proxy_exempt(env)

    def test_tools(self, tmp_path: Path) -> None:
        argv = PiAdapter().build_command(AgentTask("i", "p"), EP, tmp_path).argv
        assert "--no-tools" in argv and "--tools" not in argv
        task = AgentTask("i", "p", ("Read", "read", "Glob", "bash"))
        argv = PiAdapter().build_command(task, EP, tmp_path).argv
        assert argv[argv.index("--tools") + 1] == "read,find,bash"
        assert PiAdapter().check_tools(["Bash", "Glob", "write"]) == []

    @pytest.mark.parametrize(
        "name", ["+read", "-bash", "*", "b*", "", " ", "read,bash", "Read ", "WebFetch"]
    )
    def test_only_exact_tool_names_pass(self, tmp_path: Path, name: str) -> None:
        """Pi reads `+name`/`-name` entries as changes to its default tools
        (read, bash, edit, write), `*` as a pattern, and splits on commas;
        it drops a name it does not know.  Only an exact name of one of its
        tools (or a Claude-style name for one) may pass."""
        with pytest.raises(ValueError, match="not exact tool names"):
            PiAdapter().check_tools(["read", name])
        task = AgentTask("i", "p", ("read", "Teleport"))
        with pytest.raises(ValueError, match="not exact tool names"):
            PiAdapter().build_command(task, EP, tmp_path)


def _pi_events(*events: dict) -> str:
    """Pi's JSONL: one record per LF, non-ASCII raw (as JSON.stringify)."""
    return "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n"


SETTLED = {"type": "agent_settled", "aborted": False}


def _pi_message(text: str = "", stop: str = "stop", **extra: object) -> dict:
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}] if text else [],
        "usage": {"input": 100, "output": 20, "cacheRead": 50, "cacheWrite": 0},
        "stopReason": stop,
    }
    message.update(extra)
    return {"type": "message_end", "message": message}


class TestPiParsing:
    def test_success(self, tmp_path: Path) -> None:
        tool_call = _pi_message(
            content=[{"type": "toolCall", "name": "bash", "arguments": {}}],
            stop="toolUse",
        )
        out = _pi_events(
            {"type": "session", "id": "s1"},
            {"type": "message_end", "message": {"role": "user", "content": "p"}},
            tool_call,
            {"type": "tool_execution_end", "toolName": "bash", "isError": False},
            {"type": "turn_end"},
            _pi_message('{"a": 1}'),
            {"type": "turn_end"},
            {"type": "agent_settled", "aborted": False},
        )
        result = PiAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and not result.malformed and result.answer == '{"a": 1}'
        assert result.usage is not None
        assert (result.usage.input_tokens, result.usage.output_tokens) == (300, 40)
        assert result.num_turns == 2
        assert result.meta["tool_calls"] == 1 and result.meta["session_id"] == "s1"

    def test_lf_framing(self, tmp_path: Path) -> None:
        """Pi frames JSONL with LF only; U+2028/U+2029 inside a JSON string
        are not line breaks (str.splitlines() treats them as such, which
        dropped the final message and kept an earlier one as the answer)."""
        draft = _pi_message(
            content=[
                {"type": "text", "text": "draft"},
                {"type": "toolCall", "name": "bash", "arguments": {}},
            ],
            stop="toolUse",
        )
        final_text = 'line one\u2028line two\u2029{"a": 1}'
        out = _pi_events(draft, _pi_message(final_text), SETTLED)
        assert "\u2028" in out  # json.dumps keeps them raw, as Pi does
        result = PiAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.answer == final_text

    def test_unread_final_message_fails(self, tmp_path: Path) -> None:
        """The whole stdout file is read line by line, and a line over 1 MiB
        is skipped: if that was the final message, the earlier "draft" must
        not become the answer."""
        start = {"type": "message_start", "message": {"role": "assistant"}}
        draft = _pi_message("draft", stop="toolUse")
        huge = _pi_message("x" * (1 << 20))
        out = _pi_events(start, draft, start, huge, SETTLED)
        capture = capture_file(tmp_path)  # the runner's capture
        capture.parent.mkdir()
        capture.write_text(out)
        result = PiAdapter().parse_result(0, out[-1000:], "", tmp_path)  # a tail
        assert not result.ok and "not read in full" in result.error  # retried
        assert result.meta["oversized_lines_skipped"] == 1

    def test_compaction_counts_against_the_budget(self, tmp_path: Path) -> None:
        """Pi's summary call when it compacts the context is no message: its
        tokens come only in compaction_end's result.usage."""
        summary_usage = {"input": 9000, "output": 700, "cacheRead": 0, "cacheWrite": 0}
        out = _pi_events(
            _pi_message("", stop="toolUse"),
            {
                "type": "compaction_end",
                "reason": "threshold",
                "result": {
                    "summary": "s",
                    "tokensBefore": 9000,
                    "usage": summary_usage,
                },
                "aborted": False,
                "willRetry": False,
            },
            {"type": "compaction_end", "reason": "overflow", "result": None},
            _pi_message('{"a": 1}'),
            SETTLED,
        )
        result = PiAdapter().parse_result(0, out, "", tmp_path)
        assert result.ok and result.usage is not None
        assert result.usage.input_tokens == 2 * 150 + 9000
        assert result.usage.output_tokens == 2 * 20 + 700

    def test_thinking_only_answer_fails(self, tmp_path: Path) -> None:
        """A last message with only thinking and stopReason "stop" carries no
        answer: a failed attempt, which the runner retries (an answer the
        task rejected would be final)."""
        thinking = _pi_message(
            content=[{"type": "thinking", "thinking": "The tool is bash..."}]
        )
        out = _pi_events(thinking, SETTLED)
        result = PiAdapter().parse_result(0, out, "", tmp_path)
        assert not result.ok and not result.malformed and result.answer is None
        assert "no final answer" in result.error

    def test_failed_run_exits_zero(self, tmp_path: Path) -> None:
        """Pi's JSON mode exits 0 although every call failed (seen with a
        refused connection): only the events say so."""
        out = _pi_events(
            _pi_message(stop="error", errorMessage="Connection error.: ECONNREFUSED"),
            {
                "type": "auto_retry_end",
                "success": False,
                "finalError": "Connection error.",
            },
            {"type": "agent_settled", "aborted": False},
        )
        result = PiAdapter().parse_result(0, out, "", tmp_path)
        assert not result.ok and not result.malformed
        assert "ECONNREFUSED" in result.error and "retries exhausted" in result.error

    @pytest.mark.parametrize(
        "events, needle",
        [
            ([_pi_message("partial", stop="length"), SETTLED], "output token limit"),
            ([_pi_message("x", stop="aborted"), SETTLED], "aborted"),
            ([_pi_message("x"), {"type": "agent_settled", "aborted": True}], "aborted"),
            ([_pi_message("x")], "without agent_settled"),
        ],
    )
    def test_incomplete_runs_fail(
        self, tmp_path: Path, events: list, needle: str
    ) -> None:
        result = PiAdapter().parse_result(0, _pi_events(*events), "", tmp_path)
        assert not result.ok and needle in result.error

    @pytest.mark.parametrize(
        "stdout", ["", "Error: Unknown option: --x", '{"type": "session"}']
    )
    def test_malformed(self, tmp_path: Path, stdout: str) -> None:
        result = PiAdapter().parse_result(1, stdout, "boom on stderr", tmp_path)
        assert result.malformed and "boom on stderr" in result.error


class TestHermes:
    def test_command(self, tmp_path: Path) -> None:
        cmd = HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        argv = cmd.argv
        assert argv[:4] == ["hermes", "chat", "-Q", f"--query={HERMES_TASK.prompt}"]
        assert argv[argv.index("--provider") + 1] == "exaforge"
        assert argv[argv.index("-m") + 1] == "ergo"
        assert argv[argv.index("--toolsets") + 1] == "terminal,file"
        assert argv[argv.index("--source") + 1] == "tool"
        assert "--yolo" in argv and "--ignore-rules" in argv
        assert "--max-turns" not in argv
        assert cmd.stdin_path is None  # the prompt is an argument (no --query-file)
        assert (tmp_path / "prompt.txt").read_text() == HERMES_TASK.prompt

    def test_prompt_is_never_an_option(self, tmp_path: Path) -> None:
        cmd = HermesAdapter().build_command(
            AgentTask("i", "--yolo is not an option here", ("Bash",)), EP, tmp_path
        )
        assert "--query=--yolo is not an option here" in cmd.argv

    def test_config_yaml(self, tmp_path: Path) -> None:
        HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        home = tmp_path / "hermes_home"
        config = yaml.safe_load((home / "config.yaml").read_text())
        assert config["model"] == {
            "provider": "exaforge",
            "default": "ergo",
            "context_length": 131072,  # the default: no preflight here
        }
        assert config["providers"]["exaforge"] == {
            "name": "ExaForge swarm endpoint",
            "base_url": f"{EP.url}/v1",
            "key_env": "EXAFORGE_SWARM_API_KEY",
            "default_model": "ergo",
            "api_mode": "chat_completions",
        }
        assert config["toolsets"] == ["terminal", "file"]
        profile = tmp_path / "home" / ".bash_profile"
        assert config["terminal"] == {"shell_init_files": [str(profile)]}
        assert config["memory"] == {
            "memory_enabled": False,
            "user_profile_enabled": False,
        }
        assert config["curator"] == config["model_catalog"] == {"enabled": False}
        assert config["lsp"] == {"enabled": False}
        # No reasoning box on stdout, which carries the answer.
        assert config["display"] == {"show_reasoning": False}
        # redact_secrets would rewrite secret-looking text ("token": ...)
        # in the saved answer, which is where the answer is read from.
        assert config["security"] == {
            "allow_lazy_installs": False,
            "tirith_enabled": False,
            "redact_secrets": False,
        }

    def test_model_is_told_its_tool_names(self, tmp_path: Path) -> None:
        """Bundles name tools as other harnesses do ("Use your Bash tool");
        Hermes's system prompt says what those are called here."""
        HermesAdapter().build_command(HERMES_TASK, EP, tmp_path / "a")
        config = yaml.safe_load((tmp_path / "a/hermes_home/config.yaml").read_text())
        hint = config["agent"]["environment_hint"]
        assert "Bash is your `terminal` tool" in hint
        assert "Read is your `read_file` tool" in hint and "WebFetch" not in hint
        native = AgentTask("i", "p", ("terminal",))  # Hermes's own names: no hint
        HermesAdapter().build_command(native, EP, tmp_path / "b")
        config = yaml.safe_load((tmp_path / "b/hermes_home/config.yaml").read_text())
        assert "agent" not in config

    def test_context_and_output_limits(self, tmp_path: Path) -> None:
        ep = EndpointRef(EP.url, "ergo", max_model_len=65536)
        HermesAdapter().build_command(HERMES_TASK, ep, tmp_path / "a")
        config = yaml.safe_load((tmp_path / "a/hermes_home/config.yaml").read_text())
        assert config["model"]["context_length"] == 65536  # from preflight
        adapter = get_harness(
            "hermes", context_length=32768, max_output_tokens=4096, max_turns=12
        )
        argv = adapter.build_command(HERMES_TASK, ep, tmp_path / "b").argv
        config = yaml.safe_load((tmp_path / "b/hermes_home/config.yaml").read_text())
        assert config["model"]["context_length"] == 32768  # the option wins
        assert config["model"]["max_tokens"] == 4096
        assert argv[argv.index("--max-turns") + 1] == "12"
        assert adapter.output_tokens_per_call() == 4096
        assert HermesAdapter().output_tokens_per_call() == 65536  # Hermes's default
        for option in ("max_output_tokens", "context_length", "max_turns"):
            with pytest.raises(ValueError, match=option):
                HermesAdapter(**{option: 0})

    def test_env(self, tmp_path: Path) -> None:
        env = HermesAdapter().build_command(HERMES_TASK, EP, tmp_path).env
        assert env["HERMES_HOME"] == str(tmp_path / "hermes_home")
        assert env["EXAFORGE_SWARM_API_KEY"] == "dummy"
        assert env["HOME"] == str(tmp_path / "home")
        adapter_keys = {"HOME", "HERMES_HOME", "EXAFORGE_SWARM_API_KEY", "SHELL"}
        assert inherited_keys(env, adapter_keys) == set()
        assert_no_secret_leaks(env)
        assert_proxy_exempt(env)

    def test_temp_files_stay_in_the_workdir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hermes keeps its terminal snapshot (the agent's environment,
        passed-through secrets included) in $TMPDIR and removes it only when
        it exits cleanly, not when it is killed at the wall-clock limit.
        $TMPDIR is in the attempt's private workdir, deleted after every
        attempt."""
        monkeypatch.setenv("TMPDIR", "/tmp")
        cmd = HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        tmp = tmp_path / "tmp"
        assert cmd.env["TMPDIR"] == str(tmp)
        assert tmp.is_dir() and stat.S_IMODE(tmp.stat().st_mode) == 0o700
        profile = (tmp_path / "home" / ".bash_profile").read_text()
        assert f"export TMPDIR={tmp}" in profile  # the same for its commands

    def test_shell_is_always_bash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hermes starts background commands with `$SHELL -lic` whenever
        $SHELL is an sh-like shell (sh, dash, zsh, ...), and only bash reads
        the ~/.bash_profile that undoes /etc/profile: a SHELL passed through
        must not win."""
        monkeypatch.setenv("SHELL", "/bin/sh")
        passed = AgentTask("i", "p", ("Bash",), env_passthrough=("SHELL",))
        for i, task in enumerate([passed, AgentTask("i", "p", ("Bash",))]):
            env = HermesAdapter().build_command(task, EP, tmp_path / str(i)).env
            assert Path(env["SHELL"]).name == "bash", env["SHELL"]
            assert os.access(env["SHELL"], os.X_OK)
            profile = (tmp_path / str(i) / "home" / ".bash_profile").read_text()
            assert f"export SHELL={env['SHELL']}" in profile  # commands see it too

    def test_terminal_gets_the_agent_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The script Hermes sources after the login profile drops what the
        profile exported and restores the agent's environment exactly
        (checked by sourcing it in bash), without the endpoint key."""
        odd_value = 'it\'s $HOME `x` "q" \\ end'
        monkeypatch.setenv("ODD_VALUE", odd_value)
        task = AgentTask("i", "p", ("Bash",), env_passthrough=("ODD_VALUE",))
        cmd = HermesAdapter().build_command(task, EP, tmp_path)
        script = tmp_path / "home" / ".bash_profile"
        probe = f'export FROM_PROFILE=1 LD_LIBRARY_PATH=/opt/lib; . "{script}"; env -0'
        out = subprocess.run(
            ["/bin/bash", "-c", probe],
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            check=True,
        ).stdout
        seen = dict(v.split("=", 1) for v in out.decode().split("\0") if v and "=" in v)
        for name in ("PWD", "SHLVL", "_", "OLDPWD"):  # bash's own
            seen.pop(name, None)
        expected = {k: v for k, v in cmd.env.items() if k != "EXAFORGE_SWARM_API_KEY"}
        assert seen == expected
        assert seen["ODD_VALUE"] == odd_value
        assert "dummy" not in script.read_text()

    def test_background_shells_get_the_agent_environment(self, tmp_path: Path) -> None:
        """Hermes starts terminal(background=true) commands with `bash -lic`,
        not from its snapshot: the agent's ~/.bash_profile must undo what
        /etc/profile did (Lmod on Aurora: PATH, LD_LIBRARY_PATH, exported
        module functions), keeping what the runner and Hermes add at run time
        (the cleanup marker, HERMES_*, PYTHONUNBUFFERED)."""
        cmd = HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        runtime = {
            "EXAFORGE_SWARM_AGENT": "run/item-1-12345678/1",
            "HERMES_SESSION_ID": "s1",
            "PYTHONUNBUFFERED": "1",
        }
        start = {**cmd.env, **runtime, "LEFTOVER_FROM_PROFILE": "1"}
        out = subprocess.run(
            ["/bin/bash", "-lic", "env -0"],  # as Hermes's process registry does
            env=start,
            cwd=tmp_path,
            capture_output=True,
            check=True,
        ).stdout
        seen = dict(v.split("=", 1) for v in out.decode().split("\0") if v and "=" in v)
        for name in ("PWD", "SHLVL", "_", "OLDPWD"):  # bash's own
            seen.pop(name, None)
        assert seen == {**cmd.env, **runtime}

    def test_env_script_is_private(self, tmp_path: Path) -> None:
        """The script holds the agent's environment, passed-through
        credentials included: owner only, whatever the umask."""
        old_umask = os.umask(0o022)
        try:
            HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        finally:
            os.umask(old_umask)
        script = tmp_path / "home" / ".bash_profile"
        assert stat.S_IMODE(script.stat().st_mode) == 0o600

    def test_env_script_keeps_the_cleanup_marker(self, tmp_path: Path) -> None:
        """The runner adds EXAFORGE_SWARM_AGENT after build_command() wrote
        the script, so the script cannot list it: it must keep the value the
        shell already has, or commands started from Hermes's snapshot would
        lose the marker the runner's sweep looks for."""
        HermesAdapter().build_command(HERMES_TASK, EP, tmp_path)
        script = tmp_path / "home" / ".bash_profile"
        marker = "20261204-000000-abcdef/item-1-12345678/1"
        probe = f'. "{script}"; printf %s "$EXAFORGE_SWARM_AGENT"'
        out = subprocess.run(
            ["/bin/bash", "-c", probe],
            env={"PATH": "/usr/bin:/bin", "EXAFORGE_SWARM_AGENT": marker},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert out == marker

    def test_update_check_cache(self, tmp_path: Path) -> None:
        adapter = HermesAdapter()
        adapter.build_command(HERMES_TASK, EP, tmp_path / "a")
        assert not (tmp_path / "a/hermes_home/.update_check").exists()
        adapter.version = "0.19.0"  # as healthcheck() found it
        adapter.build_command(HERMES_TASK, EP, tmp_path / "b")
        cache = json.loads((tmp_path / "b/hermes_home/.update_check").read_text())
        assert cache["ver"] == "0.19.0" and cache["behind"] is None
        assert cache["rev"] is None and cache["ts"] > 0

    def test_healthcheck_reads_the_version_offline(self, tmp_path: Path) -> None:
        binary = _executable(
            tmp_path / "hermes",
            'env > "$(dirname "$0")/env.txt"\n'
            'echo "Hermes Agent v0.19.0 (2026.7.20)"\n',
        )
        adapter = HermesAdapter(binary)
        assert adapter.healthcheck().ok and adapter.version == "0.19.0"
        env = dict(
            line.split("=", 1)
            for line in (tmp_path / "env.txt").read_text().splitlines()
            if "=" in line
        )
        assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:9"
        assert env["NO_PROXY"] == env["no_proxy"] == ""

    def test_refusals(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="cannot run without tools"):
            HermesAdapter().build_command(AgentTask("i", "p"), EP, tmp_path)
        # "--query=" + prompt + NUL must fit Linux's 131072-byte argument limit.
        biggest = AgentTask("i", "x" * (131072 - len("--query=") - 1), ("Bash",))
        HermesAdapter().build_command(biggest, EP, tmp_path)
        with pytest.raises(ValueError, match="command-line argument"):
            HermesAdapter().build_command(
                AgentTask("i", biggest.prompt + "x", ("Bash",)), EP, tmp_path
            )
        with pytest.raises(ValueError, match="cannot run without tools"):
            HermesAdapter().check_tools([])  # refused before any agent starts
        assert HermesAdapter().check_tools(["Bash", "WebSearch", "WebFetch"]) == []
        assert HermesAdapter().check_tools(["Bash", "todo"]) == []

    @pytest.mark.parametrize(
        "name",
        ["", " ", "Bash,Read", "terminal,file", " terminal", "all", "*", "coding"],
    )
    def test_names_it_would_split_or_expand_are_refused(self, name: str) -> None:
        """Hermes splits --toolsets on commas and strips the parts, takes an
        empty value for none given (its default tools), and expands `all`,
        `*` and bundles such as `coding`: only a known name may pass."""
        for adapter in (HermesAdapter(), HermesAdapter(allow_broader_toolsets=True)):
            with pytest.raises(ValueError, match="not exact tool names"):
                adapter.check_tools([name])
            with pytest.raises(ValueError, match="not exact tool names"):
                adapter.toolsets(["Bash", name])

    def test_unknown_names_are_refused(self, tmp_path: Path) -> None:
        """A name Hermes does not know would be dropped with a warning on its
        stdout, or read as a plugin's toolset: fail closed instead."""
        with pytest.raises(ValueError, match="not exact tool names"):
            HermesAdapter().check_tools(["Bash", "Teleport"])
        task = AgentTask("i", "p", ("Bash", "Teleport"))
        with pytest.raises(ValueError, match="not exact tool names"):
            HermesAdapter().build_command(task, EP, tmp_path)

    def test_tool_tables_agree(self) -> None:
        for name, toolset in TOOLSETS.items():  # each Claude-style name's tool
            assert HERMES_TOOL_NAMES[name] in TOOLSET_TOOLS[toolset], name

    @pytest.mark.parametrize(
        "tools, toolsets",
        [
            (("Bash",), ["terminal"]),  # `process` serves its background commands
            (("Read", "Write", "Edit", "Grep"), ["file"]),
            (("Read", "Glob", "LS", "Edit", "Write"), ["file"]),
            (("WebSearch",), ["search"]),  # web_search only, no page fetching
            (("WebSearch", "WebFetch"), ["search", "web"]),
            (("file", "Read"), ["file"]),  # a toolset named whole
        ],
    )
    def test_toolsets_grant_exactly_the_tools(
        self, tmp_path: Path, tools: tuple[str, ...], toolsets: list[str]
    ) -> None:
        cmd = HermesAdapter().build_command(AgentTask("i", "p", tools), EP, tmp_path)
        assert cmd.argv[cmd.argv.index("--toolsets") + 1] == ",".join(toolsets)
        assert HermesAdapter().check_tools(tools) == []

    @pytest.mark.parametrize(
        "tools, extra",
        [
            (("Read",), "`file` also has write_file (Write), patch (Edit)"),
            (("Bash", "Grep"), "`file` also has read_file (Read), write_file"),
            (("WebFetch",), "`web` also has web_search (WebSearch)"),
        ],
    )
    def test_never_more_tools_than_asked(
        self, tmp_path: Path, tools: tuple[str, ...], extra: str
    ) -> None:
        """Hermes grants whole toolsets only: Read alone would bring
        write_file and patch, unsandboxed and unapproved.  That is refused,
        before any agent starts, unless the task allows it explicitly."""
        task = AgentTask("i", "p", tools)
        with pytest.raises(ValueError, match="allow_broader_toolsets") as refused:
            HermesAdapter().check_tools(tools)
        assert extra in str(refused.value)
        with pytest.raises(ValueError, match="exactly"):
            HermesAdapter().build_command(task, EP, tmp_path / "a")
        adapter = get_harness("hermes", allow_broader_toolsets=True)
        (warning,) = adapter.check_tools(tools)
        assert extra in warning and "allow_broader_toolsets is set" in warning
        adapter.build_command(task, EP, tmp_path / "b")
        with pytest.raises(ValueError, match="true or false"):
            HermesAdapter(allow_broader_toolsets="yes")  # type: ignore[arg-type]


def _hermes_db(
    path: Path,
    final: tuple[str, str] | None = None,
    messages: list[tuple[str, str | None, str | None, str | None]] | None = None,
    **row: object,
) -> None:
    """A Hermes state.db with session s1 and its saved messages: *messages*
    as (role, content, finish_reason, tool_calls), or the prompt followed by
    *final* (the answer's content and finish_reason)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    if final is not None:
        messages = [("user", "the prompt", None, None), ("assistant", *final, None)]
    if messages is not None:
        con.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT,"
            " role TEXT, content TEXT, finish_reason TEXT, tool_calls TEXT,"
            " active INTEGER NOT NULL DEFAULT 1)"
        )
        con.executemany(
            "INSERT INTO messages (session_id, role, content, finish_reason,"
            " tool_calls) VALUES ('s1', ?, ?, ?, ?)",
            messages,
        )
    con.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, input_tokens INT,"
        " output_tokens INT, cache_read_tokens INT, cache_write_tokens INT,"
        " api_call_count INT, tool_call_count INT, end_reason TEXT)"
    )
    con.execute(
        "INSERT INTO sessions VALUES (:id, :input_tokens, :output_tokens,"
        " :cache_read_tokens, :cache_write_tokens, :api_call_count,"
        " :tool_call_count, :end_reason)",
        {
            "id": "s1",
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_tokens": 50,
            "cache_write_tokens": 0,
            "api_call_count": 2,
            "tool_call_count": 1,
            "end_reason": None,
            **row,
        },
    )
    con.commit()
    con.close()


class TestHermesParsing:
    def test_success_with_usage_from_state_db(self, tmp_path: Path) -> None:
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=('{"a": 1}', "stop"))
        result = HermesAdapter().parse_result(
            0, '\n{"a": 1}\n', "\nsession_id: s1\n", tmp_path
        )
        assert result.ok and result.answer == '{"a": 1}'
        assert result.usage is not None
        assert (result.usage.input_tokens, result.usage.output_tokens) == (150, 20)
        assert result.num_turns == 2 and result.meta["tool_calls"] == 1
        assert result.meta["session_id"] == "s1"

    def test_usage_counts_every_model_call(self, tmp_path: Path) -> None:
        """When Hermes compresses the context it can go on in a child session
        (parent_session_id: the old one), and -Q names only the last one.
        Its auxiliary calls (the compression summary, a title, ...) are only
        in session_model_usage.  The attempt's budget counts all of them."""
        db = tmp_path / "hermes_home" / "state.db"
        _hermes_db(db, final=('{"a": 1}', "stop"))  # s1: 150 in, 20 out, 2 calls
        con = sqlite3.connect(db)
        con.execute(  # the parent, ended by the compression
            "INSERT INTO sessions VALUES ('s0', 5000, 800, 1000, 0, 7, 4, 'compressed')"
        )
        con.execute(
            "CREATE TABLE session_model_usage (session_id TEXT, model TEXT, task TEXT,"
            " input_tokens INT, output_tokens INT, cache_read_tokens INT,"
            " cache_write_tokens INT, api_call_count INT)"
        )
        con.executemany(
            "INSERT INTO session_model_usage VALUES (?, 'ergo', ?, ?, ?, 0, 0, 1)",
            [
                ("s0", "", 6000, 800),  # the main loop, also in its sessions row
                ("s0", "compression", 3000, 400),
                ("s1", "title_generation", 200, 10),
            ],
        )
        con.commit()
        con.close()
        result = HermesAdapter().parse_result(0, "", "session_id: s1\n", tmp_path)
        assert result.ok and result.usage is not None
        assert result.usage.input_tokens == 150 + 6000 + 3000 + 200
        assert result.usage.output_tokens == 20 + 800 + 400 + 10
        assert result.num_turns == 2 + 7 and result.meta["tool_calls"] == 1 + 4
        assert "end_reason" not in result.meta  # the last session's (it has none)

    def test_no_final_answer_fails(self, tmp_path: Path) -> None:
        """Hermes exits 0 when the last turn gave no answer (Ergo: only
        reasoning, shown as a box on stdout): a failure, retried."""
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=("", "stop"))
        box = "\u250c\u2500 Reasoning \u2500\u2510\nthinking\n\u2514\u2500\u2518"
        result = HermesAdapter().parse_result(0, box, "session_id: s1\n", tmp_path)
        assert not result.ok and not result.malformed and result.answer is None
        assert "no final answer" in result.error
        empty = HermesAdapter().parse_result(0, "", "session_id: s9\n", tmp_path)
        assert not empty.ok and "saved no message" in empty.error  # nothing saved

    def test_cut_off_answer_fails(self, tmp_path: Path) -> None:
        """Exhausted truncation continuations: Hermes prints the partial
        text and exits 0; its last message ended at the token limit."""
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=('{"a": ', "length"))
        result = HermesAdapter().parse_result(0, '{"a": ', "session_id: s1\n", tmp_path)
        assert not result.ok and "cut off at the output token limit" in result.error

    @pytest.mark.parametrize(
        "reason, ok",
        [
            ("text_response(finish_reason=stop)", True),
            ("max_iterations_reached(90/90)", False),
            ("empty_response_exhausted", False),
            ("local_processing_error(boom with spaces)", False),
        ],
    )
    def test_turn_exit_reason(self, tmp_path: Path, reason: str, ok: bool) -> None:
        """Hermes logs why each turn ended; anything but a text response
        (the iteration budget ran out, ...) is an incomplete run."""
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=("summary", "stop"))
        log = tmp_path / "hermes_home" / "logs" / "agent.log"
        log.parent.mkdir(parents=True)
        log.write_text(
            "2026-12-04 04:23:18,785 INFO [s0] agent.conversation_loop: Turn ended: "
            "reason=text_response(finish_reason=stop) model=m api_calls=1/90 "
            "budget=1/90 tool_turns=0 last_msg_role=assistant response_len=3 "
            "session=s0\n"
            f"2026-12-04 04:23:18,785 INFO [s1] agent.conversation_loop: Turn ended: "
            f"reason={reason} model=m api_calls=90/90 budget=90/90 tool_turns=90 "
            "last_msg_role=assistant response_len=7 session=s1\n"
        )
        result = HermesAdapter().parse_result(
            0, "summary", "session_id: s1\n", tmp_path
        )
        assert result.ok is ok and result.meta["turn_exit_reason"] == reason
        if not ok:
            assert f"ended the turn early: {reason}" in result.error

    def test_answer_is_the_saved_message_not_stdout(self, tmp_path: Path) -> None:
        """Hermes prints notices on stdout even with -Q (an auto-repaired
        tool name, for one); the answer is the saved final message."""
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=('{"a": 1}', "stop"))
        stdout = "\u26a0 Auto-repaired tool name 'TERMINAL' -> 'terminal'\n{\"a\": 1}\n"
        result = HermesAdapter().parse_result(0, stdout, "session_id: s1\n", tmp_path)
        assert result.ok and result.answer == '{"a": 1}'

    def test_answer_whitespace_is_kept(self, tmp_path: Path) -> None:
        """Leading and trailing whitespace can matter (a schema-free task
        saves the text as it is); only the emptiness check ignores it."""
        answer = "  first line\nsecond line\n"
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=(answer, "stop"))
        result = HermesAdapter().parse_result(0, answer, "session_id: s1\n", tmp_path)
        assert result.ok and result.answer == answer
        _hermes_db(
            tmp_path / "blank" / "hermes_home" / "state.db", final=(" \n", "stop")
        )
        blank = HermesAdapter().parse_result(
            0, "", "session_id: s1\n", tmp_path / "blank"
        )
        assert not blank.ok and "no final answer" in blank.error

    def test_failed_file_edits_are_surfaced_not_answered(self, tmp_path: Path) -> None:
        """When write_file or patch failed and nothing replaced it, Hermes
        appends an advisory to the printed answer but not to the saved one:
        it goes into the result's warnings, never into the answer."""
        footer = (
            "\u26a0\ufe0f File-mutation verifier: 1 file(s) were NOT modified this "
            "turn despite any wording above that may suggest otherwise. Run "
            "`git status` or `read_file` to confirm.\n"
            "  \u2022 `/w/a.py` \u2014 [patch] Could not find old_string"
        )
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=("Edited it.", "stop"))
        stdout = f"Edited it.\n\n{footer}\n"
        result = HermesAdapter().parse_result(0, stdout, "session_id: s1\n", tmp_path)
        assert result.ok and result.answer == "Edited it."
        assert result.meta["warnings"] == [footer]
        # The same words in the model's own answer are no advisory of Hermes's.
        own = tmp_path / "own"
        _hermes_db(own / "hermes_home" / "state.db", final=(footer, "stop"))
        result = HermesAdapter().parse_result(0, footer + "\n", "session_id: s1\n", own)
        assert result.ok and result.answer == footer and "warnings" not in result.meta

    def test_answer_is_never_edited(self, tmp_path: Path) -> None:
        """-Q prints the session on stderr only, so a line of the answer
        that looks like it ("session_id: ...") is part of the answer."""
        answer = "report\nsession_id: 1ABC_entity_2\nend"
        _hermes_db(tmp_path / "hermes_home" / "state.db", final=(answer, "stop"))
        result = HermesAdapter().parse_result(
            0, answer + "\n", "\nsession_id: s1\n", tmp_path
        )
        assert result.ok and result.answer == answer
        assert result.meta["session_id"] == "s1"
        # Without the stderr line there is no Hermes session, whatever stdout says.
        assert HermesAdapter().parse_result(0, answer, "", tmp_path).malformed

    @pytest.mark.parametrize(
        "messages, reason",
        [
            (None, "saved no message"),  # no state.db at all
            ([("user", "the prompt", None, None)], "ended on a user message"),
            (
                [
                    ("user", "the prompt", None, None),
                    ("assistant", "", "tool_calls", '[{"id": "c1"}]'),
                    ("tool", '{"output": "x"}', None, None),
                ],
                "ended on a tool message",
            ),
            (
                [
                    ("user", "p", None, None),
                    ("assistant", "calling", None, '[{"id": "c"}]'),
                ],
                "tool calls still pending",
            ),
        ],
    )
    def test_answer_must_be_the_saved_final_message(
        self, tmp_path: Path, messages: list | None, reason: str
    ) -> None:
        """When the first response used up its thinking budget, Hermes prints
        a diagnostic as the "answer" (partial=True, failed unset, exit 0)
        without saving it as a message. Only a saved final assistant message
        is an answer; anything else is a failed attempt."""
        if messages is not None:
            _hermes_db(tmp_path / "hermes_home" / "state.db", messages=messages)
        diagnostic = "Thinking budget exhausted before any answer was produced."
        result = HermesAdapter().parse_result(
            0, diagnostic, "session_id: s1\n", tmp_path
        )
        assert not result.ok and not result.malformed and result.answer is None
        assert reason in result.error

    def test_failure(self, tmp_path: Path) -> None:
        _hermes_db(tmp_path / "hermes_home" / "state.db", end_reason="error")
        result = HermesAdapter().parse_result(
            1,
            "API call failed after 3 retries: Connection error.\n",
            "\nsession_id: s1\n",
            tmp_path,
        )
        assert not result.ok and not result.malformed and result.answer is None
        assert "Connection error" in result.error
        assert result.meta["end_reason"] == "error"

    def test_malformed_without_session(self, tmp_path: Path) -> None:
        out = "It looks like Hermes isn't configured yet -- no API keys or providers."
        result = HermesAdapter().parse_result(1, out, "", tmp_path)
        assert result.malformed and "configured yet" in result.error


class TestHealthcheck:
    def test_missing_binary_is_reported_clearly(self) -> None:
        report = CodexAdapter("definitely-not-a-codex-binary").healthcheck()
        assert not report.ok
        assert "not found on PATH" in report.message
        assert f"(adapter status: {CodexAdapter.verification})" in report.message
        assert "npm install -g @openai/codex@0.173.0" in report.message

    def test_fake_binary(self, fake_harness: str) -> None:
        report = OpenClaudeAdapter(fake_harness).healthcheck()
        assert report.ok and report.version == "fake-harness 0.0.1"
        assert report.binary == fake_harness

    def test_relative_path_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_harness: str
    ) -> None:
        """With a relative PATH entry such as `bin`, the lookup finds
        `bin/codex`; Codex's sandbox probe runs in a temporary directory,
        where that does not resolve, so a working install was refused."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        codex = bin_dir / "codex"
        codex.write_text(f'#!/bin/sh\nexec "{fake_harness}" "$@"\n')
        codex.chmod(0o755)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", f"bin:{os.environ['PATH']}")
        report = CodexAdapter("codex").healthcheck()
        assert report.ok, report.message
        assert report.binary == str(codex)  # absolute, as every check reports it

    def test_failing_version(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad"
        bad.write_text(f"#!/bin/sh\nexec {sys.executable} -c 'raise SystemExit(5)'\n")
        bad.chmod(0o755)
        report = ClaudeCodeAdapter(str(bad)).healthcheck()
        assert not report.ok and "exited 5" in report.message


ALL_ADAPTERS = [
    OpenClaudeAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    PiAdapter,
    HermesAdapter,
]


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
def test_passthrough_reaches_the_harness(
    adapter: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NCBI_API_KEY", "wanted")
    task = AgentTask("i", "p", ("Bash",), env_passthrough=("NCBI_API_KEY", "NOT_SET"))
    env = adapter().build_command(task, EP, tmp_path).env
    assert env["NCBI_API_KEY"] == "wanted" and "NOT_SET" not in env
    assert "HF_TOKEN" not in env  # only what is named


def test_executable_paths_are_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert OpenClaudeAdapter("./bin/oc").binary == str(tmp_path / "bin" / "oc")
    assert ClaudeCodeAdapter("bin/claude").binary == str(tmp_path / "bin" / "claude")
    assert CodexAdapter("~/x/codex").binary == str(Path("~/x/codex").expanduser())
    assert CodexAdapter("/opt/codex").binary == "/opt/codex"
    assert OpenClaudeAdapter().binary == "openclaude"  # bare: found on PATH
    cmd = ClaudeCodeAdapter("./bin/claude").build_command(TASK, EP, tmp_path)
    assert cmd.argv[0] == str(tmp_path / "bin" / "claude")


#: Allowlist entries a harness could read as more than one exact tool.
NOT_ONE_TOOL = [
    "",
    " ",
    "Bash,Read",  # a list
    "Bash Read",  # Claude Code also splits --allowedTools on spaces
    "default",  # Claude Code's and OpenClaude's whole default set
    "Default",
    "all",  # Hermes: every tool
    "*",
    "Bash*",
    "+read",  # Pi: a change to its defaults
    "-bash",
    "--dangerously-skip-permissions",  # an option to the CLI
    "Bash(git:*)",  # a permission rule
    "Bash\n",
]


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
@pytest.mark.parametrize("name", NOT_ONE_TOOL)
def test_allowlists_fail_closed(adapter: type, name: str, tmp_path: Path) -> None:
    """Every adapter refuses an allowlist entry that is not one exact tool
    name, whatever it maps tools to (Codex applies no allowlist at all)."""
    with pytest.raises(ValueError, match="not exact tool names"):
        adapter().build_command(AgentTask("i", "p", ("Bash", name)), EP, tmp_path)


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
def test_generated_files_are_owner_only(adapter: type, tmp_path: Path) -> None:
    """What an adapter writes for an agent (its config with the endpoint and
    key variable, Hermes's environment profile, the schema, the prompt) is
    0600 in 0700 directories, whatever the umask, like the runner's own
    files (exaforge.swarm.private)."""
    workdir = tmp_path / "attempt"
    workdir.mkdir(mode=0o700)
    task = AgentTask("i", "p", ("Bash",), {"type": "object"})
    old = os.umask(0)
    try:
        instance = adapter()
        if isinstance(instance, HermesAdapter):
            instance.version = "0.19.0"  # so it writes its update-check cache
        instance.build_command(task, EP, workdir)
    finally:
        os.umask(old)
    loose = {
        str(p.relative_to(workdir)): oct(stat.S_IMODE(p.stat().st_mode))
        for p in workdir.rglob("*")
        if stat.S_IMODE(p.stat().st_mode) != (0o700 if p.is_dir() else 0o600)
    }
    assert loose == {}


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
def test_generated_paths_are_absolute(adapter: type, tmp_path: Path) -> None:
    task = AgentTask("i", "p", ("Bash",), {"type": "object"})
    cmd = adapter().build_command(task, EP, tmp_path)
    paths = [str(cmd.stdin_path)] if cmd.stdin_path else []
    paths += [
        cmd.env[k]
        for k in ("HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "HERMES_HOME")
        if k in cmd.env
    ]
    for flag in ("--output-last-message", "--output-schema", "--agent-dir"):
        if flag in cmd.argv:
            paths.append(cmd.argv[cmd.argv.index(flag) + 1])
    assert paths and all(Path(p).is_absolute() for p in paths), paths
    with pytest.raises(ValueError, match="absolute"):
        adapter().build_command(task, EP, Path("relative/workdir"))


def test_registry() -> None:
    assert set(HARNESSES) == {"openclaude", "claude_code", "codex", "pi", "hermes"}
    with pytest.raises(ValueError, match="Unknown harness"):
        get_harness("aider")
    with pytest.raises(TypeError, match="harness_options"):
        get_harness("openclaude", nonsense=1)
