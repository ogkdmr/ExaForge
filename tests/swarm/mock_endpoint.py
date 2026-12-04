"""A loopback stand-in for a vLLM endpoint, for smoke-testing the real
harness CLIs (see test_real_harness.py).

Serves ``/health``, ``/v1/models``, ``/metrics``, and the model routes the
harnesses use, streaming and not: OpenAI ``/v1/chat/completions``
(OpenClaude, Pi, Hermes), OpenAI ``/v1/responses`` (Codex) and Anthropic
``/v1/messages`` (Claude Code).

For a toy_echo prompt (``Item:``/``Word:`` lines) it first calls the
request's shell tool (``Bash``, ``bash``, ``exec_command``, ``terminal``,
...; arguments shaped from the tool's schema) with the toy's command, then
answers with the toy JSON built from the tool's output, so a correct
answer proves the tool ran.  A ``Run: <command>`` line in the prompt
replaces the toy's command (tests use it to look inside the agent's
shell), ``Background: yes`` asks the tool to run it in the background
where it can (``Background: required``: a shell tool without a
background flag gets a text answer saying so instead of a call), and a
``Then: <command>`` line adds a second shell call
whose output becomes the answer.  ``Reasoning: yes`` adds reasoning (as
vLLM's reasoning parsers return it) to the answer, ``Final: empty`` makes
the final chat completion reasoning only, without an answer, and
``Final: truncated`` cuts it off at the token limit, and ``ToolName:
<name>`` calls the shell tool by that (wrong) name.  A request that
offers no shell tool (a harness's title or summary call) gets a short
text answer.  Like vLLM, streamed chat completions carry usage only when
``stream_options`` asks for it.  Every request is recorded in
:attr:`MockEndpoint.requests`.  :class:`DenyProxy` stands in for the
facility proxy and records whatever a harness tries to send anywhere else.
"""

from __future__ import annotations

import json
import re
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "mock-model"
#: What /v1/models reports, as vLLM does (the Ergo preset serves 65536).
MAX_MODEL_LEN = 65536

#: Shell tools of the harnesses, by the name they declare to the model.
SHELL_TOOLS = ("Bash", "bash", "exec_command", "shell", "shell_command", "terminal")
#: Their run-in-the-background arguments: Hermes's, Claude Code's.
BACKGROUND_FLAGS = ("background", "run_in_background")

USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


def _text_of(messages: list[dict[str, Any]]) -> str:
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts += [b.get("text", "") for b in content if isinstance(b, dict)]
    return "\n".join(parts)


def _output_text(raw: Any) -> str:
    """A tool result as the command's output: unwraps content-part lists,
    JSON envelopes (``{"output": ...}``) and Codex's ``Output:`` header."""
    if isinstance(raw, list):
        raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
    text = str(raw or "")
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    if isinstance(obj, dict):
        for key in ("output", "stdout", "content"):
            if isinstance(obj.get(key), str):
                return obj[key].strip()
    if "Output:\n" in text:
        text = text.split("Output:\n", 1)[1]
    return text.strip()


def _tool_spec(tool: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``(name, JSON schema)`` of a tool in any of the three API formats."""
    if isinstance(tool.get("function"), dict):  # chat completions
        fn = tool["function"]
        return fn.get("name", ""), fn.get("parameters") or {}
    schema = tool.get("parameters") or tool.get("input_schema") or {}
    return tool.get("name", ""), schema


def _shell_call(
    tools: list[dict[str, Any]], command: str, background: bool = False
) -> tuple[str, dict] | None:
    """The shell tool among *tools* and its arguments for *command* (run in
    the background if asked and the tool can: Hermes's ``background``,
    Claude Code's ``run_in_background``)."""
    for tool in tools:
        name, schema = _tool_spec(tool)
        if name not in SHELL_TOOLS:
            continue
        props = schema.get("properties") or {}
        if "cmd" in props:
            args: dict[str, Any] = {"cmd": command}
        elif props.get("command", {}).get("type") == "array":
            args = {"command": ["bash", "-lc", command]}
        else:
            args = {"command": command}
        flag = next((f for f in BACKGROUND_FLAGS if f in props), None)
        if background and flag:
            args[flag] = True
        return name, args
    return None


def _plan(
    messages: list[dict[str, Any]], tool_outputs: list[str], tools: list[dict]
) -> tuple[tuple[str, dict] | None, str]:
    """(shell tool call to make, or None) and the final answer text, given
    the tool results so far."""
    text = _text_of(messages)
    word = re.search(r"^Word: (\S+)", text, re.M)
    item = re.search(r"^Item: (\S+)", text, re.M)
    if not (word and item):
        return None, "mock: no toy prompt found"
    run = re.search(r"^Run: (.+)$", text, re.M)  # a test's own command
    then = re.search(r"^Then: (.+)$", text, re.M)  # and one to run after it
    steps = [run.group(1) if run else f"printf '%s' '{word.group(1)}' | rev"]
    steps += [then.group(1)] if then else []
    if len(tool_outputs) < len(steps):
        mode = re.search(r"^Background: (yes|required)$", text, re.M)
        background = not tool_outputs and mode is not None
        call = _shell_call(tools, steps[len(tool_outputs)], background)
        if not call:
            return None, "mock: no shell tool offered"
        if (
            background
            and mode.group(1) == "required"
            and not (set(call[1]) & set(BACKGROUND_FLAGS))
        ):
            return None, "mock: the shell tool has no background flag"
        renamed = re.search(r"^ToolName: (\S+)$", text, re.M)  # a model's typo
        return (renamed.group(1) if renamed else call[0], call[1]), ""
    answer = {
        "id": item.group(1),
        "word": word.group(1),
        "reversed": tool_outputs[-1],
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
        elif self.path == "/version":  # as vLLM answers it
            self._json({"version": "0.0.0-mock"})
        elif self.path.startswith("/v1/models"):
            card = {"id": MODEL, "object": "model", "max_model_len": MAX_MODEL_LEN}
            self._json({"object": "list", "data": [card]})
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
        elif self.path.startswith("/v1/responses"):
            self._responses(body)
        else:
            self._json({"error": "not found"}, 404)

    def _anthropic(self, body: dict[str, Any]) -> None:
        tool_outputs: list[str] = []
        for message in body.get("messages", []):
            for block in (
                message.get("content")
                if isinstance(message.get("content"), list)
                else []
            ):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_outputs.append(_output_text(block.get("content")))
        call, answer = _plan(
            body.get("messages", []), tool_outputs, body.get("tools", [])
        )
        n = len(tool_outputs) + 1  # a fresh call id per step, as models give
        if call:
            name, args = call
            blocks = [
                {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": args}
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
        tool_outputs: list[str] = []
        for message in body.get("messages", []):
            if message.get("role") == "tool":
                tool_outputs.append(_output_text(message.get("content")))
        call, answer = _plan(
            body.get("messages", []), tool_outputs, body.get("tools", [])
        )
        n = len(tool_outputs) + 1  # a fresh call id per step, as models give
        tool_call = (
            {
                "id": f"call_{n}",
                "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }
            if call
            else None
        )
        final = re.search(
            r"^Final: (empty|truncated)$", _text_of(body.get("messages", [])), re.M
        )
        finish = "tool_calls" if tool_call else "stop"
        reasoning = None
        if re.search(r"^Reasoning: yes$", _text_of(body.get("messages", [])), re.M):
            reasoning = "The answer is the toy JSON built from the tool's output."
        if final and not tool_call and final.group(1) == "empty":
            # Reasoning only, no answer (seen with Ergo), as vLLM sends it.
            answer, reasoning = "", "The expected tool is likely terminal..."
        elif final and not tool_call:  # cut off at the token limit, every time
            answer, finish = answer[: len(answer) // 2], "length"
        if not body.get("stream"):
            msg = (
                {"role": "assistant", "content": None, "tool_calls": [tool_call]}
                if tool_call
                else {"role": "assistant", "content": answer, "reasoning": reasoning}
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
                            "finish_reason": finish,
                        }
                    ],
                    "usage": USAGE,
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

        if tool_call:
            first = dict(tool_call, function={"name": call[0], "arguments": ""})
            chunk({"role": "assistant", "tool_calls": [dict(first, index=0)]})
            arguments = tool_call["function"]["arguments"]
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]})
            chunk({}, "tool_calls")
        else:
            if reasoning:
                chunk({"role": "assistant", "reasoning": reasoning})
            chunk({"role": "assistant", "content": answer})
            chunk({}, finish)
        if (body.get("stream_options") or {}).get("include_usage"):
            self._sse(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "model": body.get("model"),
                    "choices": [],
                    "usage": USAGE,
                }
            )
        self._sse("[DONE]")

    def _responses(self, body: dict[str, Any]) -> None:
        """The OpenAI Responses API, as Codex uses it (``input`` items in,
        ``output`` items out; SSE events when streaming)."""
        items = body.get("input")
        if isinstance(items, str):
            items = [{"type": "message", "role": "user", "content": items}]
        tool_outputs: list[str] = []
        for item in items or []:
            if item.get("type") == "function_call_output":
                tool_outputs.append(_output_text(item.get("output")))
        messages = [i for i in items or [] if i.get("type", "message") == "message"]
        call, answer = _plan(messages, tool_outputs, body.get("tools", []))
        n = len(tool_outputs) + 1  # a fresh call id per step, as models give
        if call:
            out: dict[str, Any] = {
                "type": "function_call",
                "id": f"fc_{n}",
                "call_id": f"call_{n}",
                "name": call[0],
                "arguments": json.dumps(call[1]),
                "status": "completed",
            }
        else:
            out = {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer, "annotations": []}],
            }
        response = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": body.get("model"),
            "status": "completed",
            "output": [out],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 20,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 120,
            },
        }
        if not body.get("stream"):
            self._json(response)
            return
        self._sse_start()
        seq = iter(range(1000))

        def event(kind: str, **fields: Any) -> None:
            self._sse({"type": kind, "sequence_number": next(seq), **fields}, kind)

        pending = dict(response, status="in_progress", output=[], usage=None)
        event("response.created", response=pending)
        event("response.in_progress", response=pending)
        where = {"item_id": out["id"], "output_index": 0}
        if call:
            event(
                "response.output_item.added",
                output_index=0,
                item=dict(out, arguments="", status="in_progress"),
            )
            event(
                "response.function_call_arguments.delta",
                **where,
                delta=out["arguments"],
            )
            event(
                "response.function_call_arguments.done",
                **where,
                arguments=out["arguments"],
            )
        else:
            part = {"type": "output_text", "text": "", "annotations": []}
            event(
                "response.output_item.added",
                output_index=0,
                item=dict(out, content=[], status="in_progress"),
            )
            event("response.content_part.added", **where, content_index=0, part=part)
            event("response.output_text.delta", **where, content_index=0, delta=answer)
            event("response.output_text.done", **where, content_index=0, text=answer)
            event(
                "response.content_part.done",
                **where,
                content_index=0,
                part=dict(part, text=answer),
            )
        event("response.output_item.done", output_index=0, item=out)
        event("response.completed", response=response)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(
        self, method: str, path: str, headers: dict[str, str], body: Any
    ) -> None:
        tools = [_tool_spec(t)[0] or t.get("type") for t in body.get("tools", [])]
        with self._lock:
            self.requests.append(
                {
                    "method": method,
                    "path": path,
                    "headers": headers,
                    "model": body.get("model"),
                    "max_tokens": body.get("max_tokens"),
                    "tools": tools,
                    "tool_types": [t.get("type") for t in body.get("tools", [])],
                    "body": body,
                }
            )


class _ProxyHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        line = self.rfile.readline(4096).decode("latin1").strip()
        with self.server.lock:  # type: ignore[attr-defined]
            self.server.lines.append(line)  # type: ignore[attr-defined]
        self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")


class DenyProxy:
    """``with DenyProxy() as proxy:`` an HTTP(S) proxy on ``proxy.url`` that
    refuses every request and records its request line (``CONNECT host:443
    ...``) in :attr:`requests`: anything a harness sends past ``no_proxy``."""

    def __enter__(self) -> DenyProxy:
        self._server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _ProxyHandler)
        self._server.daemon_threads = True
        self._server.lines = []  # type: ignore[attr-defined]
        self._server.lock = threading.Lock()  # type: ignore[attr-defined]
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    @property
    def requests(self) -> list[str]:
        with self._server.lock:  # type: ignore[attr-defined]
            return list(self._server.lines)  # type: ignore[attr-defined]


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
