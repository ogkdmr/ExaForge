"""A loopback stand-in for a vLLM endpoint, for smoke-testing the real
harness CLIs (see test_real_harness.py).

Serves ``/health``, ``/v1/models``, ``/metrics``, the OpenAI
``/v1/chat/completions`` and Anthropic ``/v1/messages`` routes (streaming
and not).  For a toy_echo prompt (``Item:``/``Word:`` lines) it first
calls the Bash tool with the toy's command, then answers with the toy JSON
built from the tool's output, so a correct answer proves the tool ran.
Every request is recorded in :attr:`MockEndpoint.requests`.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "mock-model"


def _text_of(messages: list[dict[str, Any]]) -> str:
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts += [b.get("text", "") for b in content if isinstance(b, dict)]
    return "\n".join(parts)


def _plan(
    messages: list[dict[str, Any]], tool_output: str | None
) -> tuple[str | None, str]:
    """(Bash command to call, or None) and the final answer text."""
    text = _text_of(messages)
    word = re.search(r"^Word: (\S+)", text, re.M)
    item = re.search(r"^Item: (\S+)", text, re.M)
    if not (word and item):
        return None, "mock: no toy prompt found"
    if tool_output is None:
        return f"printf '%s' '{word.group(1)}' | rev", ""
    answer = {
        "id": item.group(1),
        "word": word.group(1),
        "reversed": tool_output.strip(),
        "length": len(word.group(1)),
    }
    return None, json.dumps(answer)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *args: Any) -> None:
        pass

    def _json(self, body: Any, code: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse_start(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, data: Any, event: str | None = None) -> None:
        head = f"event: {event}\n" if event else ""
        payload = data if isinstance(data, str) else json.dumps(data)
        self.wfile.write(f"{head}data: {payload}\n\n".encode())
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        self.server.record("GET", self.path, dict(self.headers), {})
        if self.path.startswith("/health"):
            self._json({})
        elif self.path.startswith("/v1/models"):
            self._json({"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        elif self.path.startswith("/metrics"):
            data = (
                b'vllm:kv_cache_usage_perc{engine="0"} 0.1\n'
                b"vllm:num_preemptions_total 0\n"
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(
            self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
        )
        self.server.record("POST", self.path, dict(self.headers), body)
        if self.path.startswith("/v1/messages/count_tokens"):
            self._json({"input_tokens": 100})
        elif self.path.startswith("/v1/messages"):
            self._anthropic(body)
        elif self.path.startswith("/v1/chat/completions"):
            self._openai(body)
        else:
            self._json({"error": "not found"}, 404)

    def _anthropic(self, body: dict[str, Any]) -> None:
        tool_output = None
        for message in body.get("messages", []):
            for block in (
                message.get("content")
                if isinstance(message.get("content"), list)
                else []
            ):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    content = block.get("content")
                    tool_output = (
                        content
                        if isinstance(content, str)
                        else _text_of([{"content": content or []}])
                    )
        command, answer = _plan(body.get("messages", []), tool_output)
        if command:
            blocks = [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Bash",
                    "input": {"command": command, "description": "reverse the word"},
                }
            ]
            stop = "tool_use"
        else:
            blocks, stop = [{"type": "text", "text": answer}], "end_turn"
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": body.get("model"),
            "content": blocks,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
        if not body.get("stream"):
            self._json(message)
            return
        self._sse_start()
        start = dict(
            message,
            content=[],
            stop_reason=None,
            usage={"input_tokens": 100, "output_tokens": 1},
        )
        self._sse({"type": "message_start", "message": start}, "message_start")
        for i, block in enumerate(blocks):
            if block["type"] == "tool_use":
                first, delta = (
                    dict(block, input={}),
                    {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block["input"]),
                    },
                )
            else:
                first, delta = (
                    {"type": "text", "text": ""},
                    {"type": "text_delta", "text": block["text"]},
                )
            self._sse(
                {"type": "content_block_start", "index": i, "content_block": first},
                "content_block_start",
            )
            self._sse(
                {"type": "content_block_delta", "index": i, "delta": delta},
                "content_block_delta",
            )
            self._sse({"type": "content_block_stop", "index": i}, "content_block_stop")
        self._sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop},
                "usage": {"output_tokens": 20},
            },
            "message_delta",
        )
        self._sse({"type": "message_stop"}, "message_stop")

    def _openai(self, body: dict[str, Any]) -> None:
        tool_output = None
        for message in body.get("messages", []):
            if message.get("role") == "tool":
                content = message.get("content")
                tool_output = (
                    content if isinstance(content, str) else _text_of([message])
                )
        command, answer = _plan(body.get("messages", []), tool_output)
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "Bash", "arguments": json.dumps({"command": command})},
        }
        if not body.get("stream"):
            msg = (
                {"role": "assistant", "content": None, "tool_calls": [call]}
                if command
                else {"role": "assistant", "content": answer}
            )
            self._json(
                {
                    "id": "c1",
                    "object": "chat.completion",
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if command else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                    },
                }
            )
            return
        self._sse_start()

        def chunk(delta: dict[str, Any], finish: str | None = None) -> None:
            self._sse(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "model": body.get("model"),
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )

        if command:
            chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": ""},
                        }
                    ],
                }
            )
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": call["function"]["arguments"]},
                        }
                    ]
                }
            )
            chunk({}, "tool_calls")
        else:
            chunk({"role": "assistant", "content": answer})
            chunk({}, "stop")
        self._sse("[DONE]")


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(
        self, method: str, path: str, headers: dict[str, str], body: Any
    ) -> None:
        with self._lock:
            self.requests.append(
                {
                    "method": method,
                    "path": path,
                    "headers": headers,
                    "model": body.get("model"),
                    "max_tokens": body.get("max_tokens"),
                    "tools": [
                        t.get("name") or t.get("function", {}).get("name")
                        for t in body.get("tools", [])
                    ],
                }
            )


class MockEndpoint:
    """``with MockEndpoint() as ep:`` serves on ``ep.port`` until exit."""

    def __enter__(self) -> MockEndpoint:
        self._server = _Server()
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    @property
    def requests(self) -> list[dict[str, Any]]:
        return list(self._server.requests)
