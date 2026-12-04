"""Helpers for the swarm tests: a tiny task bundle, JSONL reading, and
checks that processes are gone."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

FAKE_HARNESS = Path(__file__).with_name("fake_harness.py")

ECHO_TEMPLATE = """Echo task for item {id}.
ECHO={word}
FAKE_MODE={mode}
FAKE_SLEEP={sleep}
FAKE_NOISE={noise}
{extra}
A JSON example that must survive rendering: {"echo": "<word>"}
"""

ECHO_SCHEMA = {
    "type": "object",
    "required": ["echo"],
    "properties": {"echo": {"type": "string", "minLength": 1}},
    "additionalProperties": False,
}


def write_echo_bundle(root: Path, **manifest_overrides: object) -> Path:
    """A bundle whose prompt carries the fake-harness directives."""
    bundle = root / "echo_bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "prompt.md").write_text(ECHO_TEMPLATE)
    (bundle / "schema.json").write_text(json.dumps(ECHO_SCHEMA))
    manifest: dict[str, object] = {
        "name": "echo",
        "prompt": {
            "template": "prompt.md",
            "fields": {
                "id": "id",
                "word": "word",
                "mode": "mode",
                "sleep": "sleep",
                "noise": "noise",
                "extra": "extra",
            },
        },
        "output": {"schema": "schema.json"},
        "agent": {"tools": ["Bash"], "timeout_s": 30, "max_retries": 1},
    }
    manifest.update(manifest_overrides)
    import yaml

    (bundle / "task.yaml").write_text(yaml.safe_dump(manifest))
    return bundle


def echo_item(
    item_id: str,
    mode: str = "ok",
    sleep: float = 0,
    word: str | None = None,
    noise: int = 0,
    extra: str = "-",
) -> dict:
    return {
        "id": item_id,
        "word": word or f"w-{item_id}",
        "mode": mode,
        "sleep": sleep,
        "noise": noise,
        "extra": extra,
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_alive(pid: int) -> bool:
    """True while *pid* exists and is not a zombie."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            state = fh.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def marked_processes(marker_prefix: str) -> list[int]:
    """PIDs of our processes whose EXAFORGE_SWARM_AGENT starts with *marker_prefix*."""
    needle = f"EXAFORGE_SWARM_AGENT={marker_prefix}".encode()
    found = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/environ", "rb") as fh:
                env = fh.read()
        except OSError:
            continue
        if any(var.startswith(needle) for var in env.split(b"\0")) and is_alive(
            int(entry.name)
        ):
            found.append(int(entry.name))
    return found
