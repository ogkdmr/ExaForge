"""Parse the ``--output-format json`` result of Claude-Code-style CLIs.

OpenClaude and Claude Code both print one JSON object on stdout when
they finish (``{"type": "result", "subtype": "success", "is_error": false,
"result": "...", "num_turns": 2, "usage": {...}, ...}``).  Anything else
on stdout (warnings, banners) is ignored; the last ``result`` object wins.

Lines are split on LF only.  The CLIs write non-ASCII raw (Node's
``JSON.stringify``), so U+0085, U+2028 and U+2029 can appear inside a JSON
string, and ``str.splitlines()`` would break the line at them too.
"""

from __future__ import annotations

import json
from typing import Any

from exaforge.swarm.harness.base import HarnessResult, TokenUsage

_META_KEYS = ("session_id", "subtype", "stop_reason", "duration_ms", "total_cost_usd")


def _find_envelope(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.split("\n")):  # LF only (see above)
        line = line.strip()  # also the CR of a CRLF
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            return obj
    try:  # pretty-printed JSON spanning several lines
        obj = json.loads(stdout)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and obj.get("type") == "result" else None


def usage_from_anthropic(usage: Any) -> TokenUsage | None:
    """Anthropic-style usage -> :class:`TokenUsage` (``None`` if absent or
    all zero: OpenClaude reports zeros when the stream carries no usage)."""
    if not isinstance(usage, dict):
        return None
    inp = sum(
        int(usage.get(k) or 0)
        for k in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
    )
    out = int(usage.get("output_tokens") or 0)
    if inp == 0 and out == 0:
        return None
    return TokenUsage(inp, out)


def parse_claude_style(returncode: int, stdout: str, stderr: str) -> HarnessResult:
    """Turn a Claude-style JSON result into a :class:`HarnessResult`."""
    env = _find_envelope(stdout)
    if env is None:
        tail = stderr.strip()[-500:]
        return HarnessResult(
            ok=False,
            malformed=True,
            error=f"no JSON result on stdout (exit {returncode})"
            + (f": {tail}" if tail else ""),
        )
    answer = env.get("result") if isinstance(env.get("result"), str) else None
    reported_error = (
        bool(env.get("is_error")) or env.get("subtype", "success") != "success"
    )
    ok = returncode == 0 and not reported_error
    meta = {k: env[k] for k in _META_KEYS if k in env}
    if isinstance(env.get("permission_denials"), list):
        meta["permission_denials"] = len(env["permission_denials"])
    error = None
    if not ok:
        detail = answer or env.get("subtype") or "error"
        error = f"harness reported failure (exit {returncode}): {detail}"[:1000]
    num_turns = env.get("num_turns")
    return HarnessResult(
        ok=ok,
        answer=answer,
        structured=env.get("structured_output"),
        usage=usage_from_anthropic(env.get("usage")),
        num_turns=num_turns if isinstance(num_turns, int) else None,
        error=error,
        meta=meta,
    )
