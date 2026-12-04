"""Tests for ``scripts/vllm_probe.py smoke`` against a fake chat-completions server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

PROBE = Path(__file__).resolve().parents[1] / "scripts" / "vllm_probe.py"

CALL = {
    "id": "call_0",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
# How each served model answers the tool-call prompt ("tool") and the
# reasoning prompt ("plain"); streams are derived unless given explicitly.
ERGO = {
    "tool": {"content": None, "reasoning": "Call get_weather.", "tool_calls": [CALL]},
    "plain": {"content": "391", "reasoning": "17*23 = 340 + 51 = 391."},
}
NO_REASONING = {
    "tool": {"content": None, "tool_calls": [CALL]},
    "plain": {"content": "17*23 = 340 + 51 = 391. So: 391"},
}


def _deltas(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Stream a message the way vLLM does: role, reasoning, content, tool call."""
    deltas: list[dict[str, Any]] = [{"role": "assistant"}]
    for key in ("reasoning", "reasoning_content", "content"):
        text = message.get(key) or ""
        if text:
            deltas += [{key: text[: len(text) // 2]}, {key: text[len(text) // 2 :]}]
    for i, call in enumerate(message.get("tool_calls") or []):
        deltas.append({"tool_calls": [{"index": i, **call}]})
    return deltas


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        kind = "tool" if body.get("tools") else "plain"
        message = self.server.reply[kind]
        if body.get("stream"):
            self._sse(self.server.reply.get(f"stream_{kind}") or _deltas(message))
            return
        data = json.dumps(
            {"choices": [{"index": 0, "finish_reason": "stop",
                          "message": {"role": "assistant", **message}}]}
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, deltas: list[dict[str, Any]]) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        chunks = [{"delta": d, "finish_reason": None} for d in deltas]
        chunks.append({"delta": {}, "finish_reason": "stop"})
        for c in chunks:
            event = {"choices": [{"index": 0, **c}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class _Server(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.reply: dict[str, Any] = {}
        self.requests: list[dict[str, Any]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture()
def server() -> Iterator[_Server]:
    srv = _Server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _smoke(
    srv: _Server, reply: dict[str, Any], *flags: str
) -> subprocess.CompletedProcess:
    srv.reply = reply
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    return subprocess.run(
        [sys.executable, str(PROBE), "smoke", srv.url, "ergo", *flags],
        capture_output=True, text=True, env=env, timeout=60,
    )


def _line(out: str, label: str) -> str:
    return next(line for line in out.splitlines() if line.startswith(label))


class TestSmoke:
    def test_tool_calls_only_without_the_flag(self, server: _Server) -> None:
        r = _smoke(server, NO_REASONING)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "PASS" in _line(r.stdout, "non-streaming tool call:")
        assert "PASS" in _line(r.stdout, "streaming tool call:")
        assert "reasoning" not in r.stdout
        assert [q["max_tokens"] for q in server.requests] == [512, 512]

    def test_ergo_reasoning_passes(self, server: _Server) -> None:
        r = _smoke(server, ERGO, "--expect-reasoning")
        assert r.returncode == 0, r.stdout + r.stderr
        for label in ("non-streaming reasoning:", "streaming reasoning:",
                      "tool calls, no control-token text:"):
            assert "PASS" in _line(r.stdout, label)
        assert len(server.requests) == 4
        assert {q["max_tokens"] for q in server.requests} == {2048}
        plain = [q for q in server.requests if "tools" not in q]
        assert [q.get("stream", False) for q in plain] == [False, True]
        assert all(q["temperature"] == 0 for q in plain)

    def test_reasoning_content_field_name_accepted(self, server: _Server) -> None:
        reply = {
            "tool": ERGO["tool"],
            "plain": {"content": "391", "reasoning_content": "17*23 = 391."},
        }
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == 0, r.stdout + r.stderr

    def test_reasoning_mixed_into_content_fails(self, server: _Server) -> None:
        r = _smoke(server, NO_REASONING, "--expect-reasoning")
        assert r.returncode == 1
        assert "FAIL" in _line(r.stdout, "non-streaming reasoning:")
        assert "FAIL" in _line(r.stdout, "streaming reasoning:")

    def test_control_token_leak_fails(self, server: _Server) -> None:
        reply = {
            "tool": ERGO["tool"],
            "plain": {"content": "391<ctrl100>", "reasoning": "17*23 = 391."},
        }
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == 1
        assert "FAIL" in _line(r.stdout, "non-streaming reasoning:")

    def test_streaming_must_split_too(self, server: _Server) -> None:
        reply = {
            **ERGO,
            # Non-streaming is split correctly, but the stream sends the
            # reasoning as content.
            "stream_plain": _deltas({"content": "17*23 = 391. 391"}),
        }
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == 1
        assert "PASS" in _line(r.stdout, "non-streaming reasoning:")
        assert "FAIL" in _line(r.stdout, "streaming reasoning:")

    def test_control_token_in_tool_call_response_fails(self, server: _Server) -> None:
        reply = {**ERGO, "tool": {**ERGO["tool"], "content": "<ctrl3>"}}
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == 1
        assert "FAIL" in _line(r.stdout, "tool calls, no control-token text:")

    @pytest.mark.parametrize("corrupted", ["non-streaming", "streaming"])
    def test_control_token_in_tool_call_arguments_fails(
        self, server: _Server, corrupted: str
    ) -> None:
        # A well-formed get_weather call whose argument text carries a leak.
        bad = {**CALL, "function": {"name": "get_weather",
                                    "arguments": '{"city": "<ctrl3>Paris"}'}}
        bad_tool = {**ERGO["tool"], "tool_calls": [bad]}
        if corrupted == "non-streaming":
            reply = {**ERGO, "tool": bad_tool, "stream_tool": _deltas(ERGO["tool"])}
        else:
            reply = {**ERGO, "stream_tool": _deltas(bad_tool)}
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == 1
        assert "PASS" in _line(r.stdout, "non-streaming tool call:")
        assert "PASS" in _line(r.stdout, "streaming tool call:")
        leak = _line(r.stdout, "tool calls, no control-token text: FAIL")
        assert "<ctrl3>Paris" in leak

    @pytest.mark.parametrize(
        ("fragments", "ok"),
        [
            # A control marker split across name fragments.
            pytest.param([(0, "get_weather", ""), (0, "<ct", ""),
                          (0, "rl3>", '{"city": "Paris"}')], False, id="split-marker"),
            # A name streamed in pieces, as some servers do.
            pytest.param([(0, "get_", ""), (0, "weather", '{"city": '),
                          (0, "", '"Paris"}')], True, id="name-in-pieces"),
            # Two parallel calls, their argument fragments interleaved.
            pytest.param([(0, "get_weather", '{"city": '),
                          (1, "get_weather", '{"city": "Lyon"}'),
                          (0, "", '"Paris"}')], True, id="two-calls"),
        ],
    )
    def test_streamed_tool_calls_reassembled_by_index(
        self, server: _Server, fragments: list[tuple[int, str, str]], ok: bool
    ) -> None:
        deltas = [{"role": "assistant"}] + [
            {"tool_calls": [{"index": i, "function": {"name": n, "arguments": a}}]}
            for i, n, a in fragments
        ]
        r = _smoke(server, {**ERGO, "stream_tool": deltas}, "--expect-reasoning")
        assert r.returncode == (0 if ok else 1), r.stdout
        verdict = "PASS" if ok else "FAIL"
        assert verdict in _line(r.stdout, "streaming tool call:")
        assert verdict in _line(r.stdout, "tool calls, no control-token text:")
        if not ok:
            assert "<ctrl3>" in _line(r.stdout, "tool calls, no control-token text:")

    @pytest.mark.parametrize(
        ("content", "ok"),
        [("391", True), (" 391\n", True), ("391.", True), ("1391", False),
         ("3910", False), ("391..", False), ("The answer is 391", False)],
    )
    def test_answer_must_match_exactly(
        self, server: _Server, content: str, ok: bool
    ) -> None:
        reply = {**ERGO, "plain": {"content": content, "reasoning": "17*23 = 391."}}
        r = _smoke(server, reply, "--expect-reasoning")
        assert r.returncode == (0 if ok else 1), r.stdout
        verdict = "PASS" if ok else "FAIL"
        assert verdict in _line(r.stdout, "non-streaming reasoning:")
        assert verdict in _line(r.stdout, "streaming reasoning:")

    def test_max_tokens_flag_overrides_default(self, server: _Server) -> None:
        r = _smoke(server, ERGO, "--expect-reasoning", "--max-tokens", "4096")
        assert r.returncode == 0, r.stdout + r.stderr
        assert {q["max_tokens"] for q in server.requests} == {4096}


@pytest.mark.parametrize("corrupted", ["non-streaming", "streaming"])
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"city": "\\u003cctrl3\\u003eParis"}', id="escaped-value"),
        pytest.param(
            '{"\\u003cctrl3\\u003e": "Paris", "city": "Paris"}', id="escaped-key"
        ),
    ],
)
def test_escaped_control_token_in_arguments_fails(
    server: _Server, corrupted: str, arguments: str
) -> None:
    """Review follow-up: the leak check scanned the raw argument JSON, so a
    marker written as JSON escapes passed although the tool gets <ctrl3>."""
    assert "<ctrl3>" not in arguments and "<ctrl3>" in str(json.loads(arguments))
    bad = {**CALL, "function": {"name": "get_weather", "arguments": arguments}}
    bad_tool = {**ERGO["tool"], "tool_calls": [bad]}
    if corrupted == "non-streaming":
        reply = {**ERGO, "tool": bad_tool, "stream_tool": _deltas(ERGO["tool"])}
    else:
        reply = {**ERGO, "stream_tool": _deltas(bad_tool)}
    r = _smoke(server, reply, "--expect-reasoning")
    assert r.returncode == 1, r.stdout
    assert "<ctrl3>" in _line(r.stdout, "tool calls, no control-token text: FAIL")
