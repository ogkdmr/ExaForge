"""Helpers for the swarm tests: a tiny task bundle, JSONL reading, and
checks that processes are gone."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import time
from collections.abc import Callable, Iterator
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
    """The records of a JSONL file, split on LF only: the runner writes
    non-ASCII raw, and str.splitlines() would also break a record at the
    U+0085, U+2028 or U+2029 inside one of its strings."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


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


def _kill_detached_child(pidfile: Path) -> None:
    """SIGKILL the detached test child whose PID starts *pidfile*, if it
    wrote one and is still that child (its command line runs
    ``sleep 600``), so a recycled PID is never hit."""
    try:
        pid = int(pidfile.read_text().split()[0])
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            ours = b"sleep 600" in fh.read().replace(b"\0", b" ")
    except (OSError, ValueError, IndexError):
        return  # it never started, or is gone
    if ours:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@contextlib.contextmanager
def killing_detached_child(pidfile: Path) -> Iterator[None]:
    """Run the block, then kill the detached child that wrote its PID to
    *pidfile*, whatever the block raised.  A test of the runner's sweep
    runs the swarm, checks its status and calls :func:`check_swept_child`
    inside it, so no failure leaves the child behind."""
    try:
        yield
    finally:
        _kill_detached_child(pidfile)


def check_swept_child(pidfile: Path, run_id: str) -> None:
    """Assert that the detached child that wrote ``<pid> <marker>`` to
    *pidfile* carried run *run_id*'s cleanup marker and has been killed.
    The child is killed here in any case, so a failing check (no marker:
    the regression itself) leaves no process behind."""
    fields = pidfile.read_text().split()  # the child really started
    pid = int(fields[0])
    try:
        assert len(fields) == 2, (
            f"no marker in the detached child's environment: {fields}"
        )
        assert fields[1].startswith(f"{run_id}/"), fields[1]
        assert wait_until(lambda: not is_alive(pid)), f"detached child {pid} survived"
        assert marked_processes(run_id) == []
    finally:
        _kill_detached_child(pidfile)
