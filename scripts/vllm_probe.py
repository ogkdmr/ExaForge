#!/usr/bin/env python3
"""Probe an OpenAI-compatible vLLM endpoint: tool-call smoke test + load test.

Stdlib only so it runs in any environment.

  vllm_probe.py smoke URL MODEL [--expect-reasoning] [--max-tokens 512]
  vllm_probe.py bench URL MODEL [--levels 1,8,32,64] [--max-tokens 256]
                                [--prompt-tokens 3000]

``smoke`` checks that streaming and non-streaming chat completions return a
well-formed tool call.  With ``--expect-reasoning`` (for models that always
reason, served with a reasoning parser, e.g. Ergo) it also asks a question
with a known answer, streaming and not.  It requires ``content`` to be exactly
the answer (``391``, ignoring surrounding whitespace, with at most one
trailing period), non-empty reasoning in its own field (``reasoning_content``
or ``reasoning``), never mixed, and no control-token text (``<ctrl...>``
etc.) in any response.  The reasoning counts against max_tokens, so this
mode defaults to --max-tokens 2048.

``bench`` runs closed-loop concurrent requests at each concurrency level and
reports completion tokens/s and latency percentiles, using prompts of roughly
``--prompt-tokens`` tokens that share a long prefix (like an agent re-sending
a growing context) with a unique suffix.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


# Chat-template control-token text that must never reach a client: Ergo's
# SentencePiece CONTROL pieces, and <|...|>-style special tokens.
CONTROL_MARKERS = ("<ctrl", "<eos>", "<bos>", "<|")
REASONING_PROMPT = "What is 17*23? Reply with just the number."
# The prompt asks for just the number: content must be exactly this after
# stripping whitespace, optionally with one trailing period ("391.").
REASONING_ANSWER = "391"


def _post(url: str, payload: dict, timeout: float = 600):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _stream(url: str, payload: dict):
    """Yield the first choice of each SSE chunk of a streaming request."""
    with _post(url, {**payload, "stream": True}) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            choices = json.loads(line[5:]).get("choices") or []
            if choices:
                yield choices[0]


def _reasoning(part: dict) -> str:
    """Reasoning of a message or stream delta (vLLM >= 0.11 calls it `reasoning`)."""
    return part.get("reasoning_content") or part.get("reasoning") or ""


def _leaks(*texts: str | None) -> bool:
    return any(m in (t or "") for t in texts for m in CONTROL_MARKERS)


def _decoded_strings(arguments: str | None) -> list[str]:
    """Every string a tool receives from its JSON arguments, keys included,
    with escapes decoded: raw text such as ``\\u003cctrl3\\u003e`` hides a
    marker that the tool gets as ``<ctrl3>``."""
    try:
        value = json.loads(arguments or "")
    except ValueError:
        return []
    found: list[str] = []
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            found.append(node)
        elif isinstance(node, dict):
            found += [str(key) for key in node]
            stack += list(node.values())
        elif isinstance(node, list):
            stack += node
    return found


def smoke(
    url: str, model: str, expect_reasoning: bool = False, max_tokens: int = 512
) -> int:
    msgs = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    base = {"model": model, "messages": msgs, "tools": TOOLS, "max_tokens": max_tokens}
    ok = True

    with _post(url, {**base, "stream": False}) as r:
        data = json.load(r)
    msg = data["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    good = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    if good:
        json.loads(calls[0]["function"]["arguments"])
    print(f"non-streaming tool call: {'PASS' if good else 'FAIL'}  {calls[:1]}")
    ok &= good
    # Every text a client sees, tool-call names and arguments included.
    seen = [msg.get("content"), _reasoning(msg)]
    for call in calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        seen += [fn.get("name"), args, *_decoded_strings(args)]

    # Deltas carry each tool call in fragments: reassemble them by index.
    streamed: dict[int, dict[str, str]] = {}
    content, reasoning = "", ""
    for choice in _stream(url, base):
        delta = choice.get("delta") or {}
        for tc in delta.get("tool_calls") or []:
            fn = tc.get("function") or {}
            empty = {"name": "", "arguments": ""}
            call = streamed.setdefault(tc.get("index", 0), empty)
            call["name"] += fn.get("name") or ""
            call["arguments"] += fn.get("arguments") or ""
        content += delta.get("content") or ""
        reasoning += _reasoning(delta)
    names = [streamed[i]["name"] for i in sorted(streamed)]
    args = streamed[min(streamed)]["arguments"] if streamed else ""
    good = bool(names) and names[0] == "get_weather"
    if good:
        json.loads(args)
    print(f"streaming tool call:     {'PASS' if good else 'FAIL'}  name={names} args={args!r}")
    ok &= good
    seen += [content, reasoning]
    for call in streamed.values():
        seen += [call["name"], call["arguments"], *_decoded_strings(call["arguments"])]

    if expect_reasoning:
        ok &= _check_reasoning(url, model, max_tokens)
        leaked = [t for t in seen if _leaks(t)]
        verdict = f"FAIL  {leaked[0][:80]!r}" if leaked else "PASS"
        print(f"tool calls, no control-token text: {verdict}")
        good = not leaked
        ok &= good
    return 0 if ok else 1


def _check_reasoning(url: str, model: str, max_tokens: int) -> bool:
    """Answer in `content`, reasoning in its own field, streaming and not."""
    base = {
        "model": model,
        "messages": [{"role": "user", "content": REASONING_PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    with _post(url, {**base, "stream": False}) as r:
        choice = json.load(r)["choices"][0]
    msg = choice["message"]
    ok = _report("non-streaming reasoning:", msg.get("content") or "", _reasoning(msg),
                 choice.get("finish_reason"))

    content, reasoning, finish = "", "", None
    for choice in _stream(url, base):
        delta = choice.get("delta") or {}
        content += delta.get("content") or ""
        reasoning += _reasoning(delta)
        finish = choice.get("finish_reason") or finish
    return _report("streaming reasoning:    ", content, reasoning, finish) and ok


def _report(label: str, content: str, reasoning: str, finish: str | None) -> bool:
    good = (
        bool(reasoning.strip())
        and content.strip() in (REASONING_ANSWER, REASONING_ANSWER + ".")
        and reasoning.strip() not in content
        and not _leaks(content, reasoning)
    )
    print(f"{label} {'PASS' if good else 'FAIL'}  content={content[:80]!r} "
          f"reasoning={reasoning[:80]!r} finish_reason={finish}")
    return good


_FILLER = (
    "The committee reviewed the archived records of the laboratory, noting "
    "each instrument, reagent lot and protocol revision in careful order. "
)


def _prompt(n_tokens: int, uid: int) -> str:
    # ~1.3 tokens per word is close enough for load shaping.
    words = max(1, int(n_tokens / 1.3))
    body = (_FILLER * (words // len(_FILLER.split()) + 1)).split()[:words]
    return " ".join(body) + f"\n\n[request {uid}] Summarise the above in 3 sentences."


def bench(url: str, model: str, levels: list[int], max_tokens: int, prompt_tokens: int) -> int:
    uid = 0
    lock = threading.Lock()
    for level in levels:
        n_requests = level * 3
        results: list[tuple[float, int]] = []
        errors = 0
        todo = list(range(n_requests))

        def worker() -> None:
            nonlocal uid, errors
            while True:
                with lock:
                    if not todo:
                        return
                    todo.pop()
                    uid += 1
                    my = uid
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": _prompt(prompt_tokens, my)}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                }
                t0 = time.time()
                try:
                    with _post(url, payload) as r:
                        data = json.load(r)
                    toks = data["usage"]["completion_tokens"]
                    with lock:
                        results.append((time.time() - t0, toks))
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors += 1
                    print(f"  error: {exc}", file=sys.stderr)

        t_start = time.time()
        threads = [threading.Thread(target=worker) for _ in range(level)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        wall = time.time() - t_start
        lats = sorted(x[0] for x in results)
        toks = sum(x[1] for x in results)
        if lats:
            p50 = statistics.median(lats)
            p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
        else:
            p50 = p95 = float("nan")
        print(
            json.dumps(
                {
                    "concurrency": level,
                    "requests_ok": len(results),
                    "errors": errors,
                    "wall_s": round(wall, 1),
                    "completion_tok_per_s": round(toks / wall, 1) if wall else 0,
                    "per_request_tok_per_s": round(toks / sum(lats), 1) if lats else 0,
                    "lat_p50_s": round(p50, 2),
                    "lat_p95_s": round(p95, 2),
                    "prompt_tokens_approx": prompt_tokens,
                    "max_tokens": max_tokens,
                }
            ),
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "bench"])
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("--levels", default="1,8,32,64")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="smoke: 512 (2048 with --expect-reasoning); bench: 256")
    ap.add_argument("--prompt-tokens", type=int, default=3000)
    ap.add_argument("--expect-reasoning", action="store_true",
                    help="smoke: also check the reasoning is kept apart from content")
    a = ap.parse_args()
    if a.mode == "smoke":
        max_tokens = a.max_tokens or (2048 if a.expect_reasoning else 512)
        return smoke(a.url, a.model, a.expect_reasoning, max_tokens)
    levels = [int(x) for x in a.levels.split(",")]
    return bench(a.url, a.model, levels, a.max_tokens or 256, a.prompt_tokens)


if __name__ == "__main__":
    sys.exit(main())
