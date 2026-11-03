#!/usr/bin/env python3
"""Probe an OpenAI-compatible vLLM endpoint: tool-call smoke test + load test.

Stdlib only so it runs in any environment.

  vllm_probe.py smoke URL MODEL
  vllm_probe.py bench URL MODEL [--levels 1,8,32,64] [--max-tokens 256]
                                [--prompt-tokens 3000]

``smoke`` checks that streaming and non-streaming chat completions return a
well-formed tool call.  ``bench`` runs closed-loop concurrent requests at each
concurrency level and reports completion tokens/s and latency percentiles,
using prompts of roughly ``--prompt-tokens`` tokens that share a long prefix
(like an agent re-sending a growing context) with a unique suffix.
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


def _post(url: str, payload: dict, timeout: float = 600):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def smoke(url: str, model: str) -> int:
    msgs = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    base = {"model": model, "messages": msgs, "tools": TOOLS, "max_tokens": 512}
    ok = True

    with _post(url, {**base, "stream": False}) as r:
        data = json.load(r)
    calls = data["choices"][0]["message"].get("tool_calls") or []
    good = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    if good:
        json.loads(calls[0]["function"]["arguments"])
    print(f"non-streaming tool call: {'PASS' if good else 'FAIL'}  {calls[:1]}")
    ok &= good

    names, args = [], ""
    with _post(url, {**base, "stream": True}) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            delta = json.loads(line[5:])["choices"][0]["delta"]
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name"):
                    names.append(fn["name"])
                args += fn.get("arguments") or ""
    good = "get_weather" in names
    if good:
        json.loads(args)
    print(f"streaming tool call:     {'PASS' if good else 'FAIL'}  name={names} args={args!r}")
    ok &= good
    return 0 if ok else 1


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
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-tokens", type=int, default=3000)
    a = ap.parse_args()
    if a.mode == "smoke":
        return smoke(a.url, a.model)
    return bench(a.url, a.model, [int(x) for x in a.levels.split(",")], a.max_tokens, a.prompt_tokens)


if __name__ == "__main__":
    sys.exit(main())
