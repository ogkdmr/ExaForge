"""A harness's output files, and reading them with bounded memory.

The runner captures each attempt's stdout and stderr in files of its own
(:func:`capture_file`) and hands adapters only a bounded tail of stdout.
An adapter whose format spreads facts across the whole stream (Codex's
and Pi's JSONL usage and failure events) reads the file itself with
:func:`iter_lines`, processing one line at a time.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: The runner's directory in an attempt's workdir, holding the capture.  The
#: agent runs in another one (:data:`~exaforge.swarm.harness.base.AGENT_CWD`),
#: so nothing it writes, moves or deletes in its cwd reaches these files.
RUNNER_DIR = "_runner"
STDOUT_FILE = "stdout.txt"
STDERR_FILE = "stderr.txt"

#: Longest line :func:`iter_lines` holds; longer ones are skipped.  Events
#: that carry accounting (usage, failures) are far smaller.
MAX_LINE_BYTES = 1 << 20

_CHUNK = 1 << 16


def capture_file(workdir: Path, name: str = STDOUT_FILE) -> Path:
    """Where the runner captures *name* (:data:`STDOUT_FILE` or
    :data:`STDERR_FILE`) for the attempt whose workdir is *workdir*."""
    return Path(workdir) / RUNNER_DIR / name


def iter_lines(
    path: Path, max_line_bytes: int = MAX_LINE_BYTES
) -> Iterator[str | None]:
    """Yield the lines of *path* as text, reading it in chunks.

    A line longer than *max_line_bytes* is skipped without ever being held
    whole, and yields ``None`` in its place, so memory stays bounded by
    *max_line_bytes* however large the file or any line in it is.
    """
    with open(path, "rb") as fh:
        line = bytearray()
        skipping = False
        while chunk := fh.read(_CHUNK):
            start = 0
            while (newline := chunk.find(b"\n", start)) != -1:
                if not skipping:
                    line += chunk[start:newline]
                if skipping or len(line) > max_line_bytes:
                    yield None
                else:
                    yield line.decode("utf-8", errors="replace")
                line.clear()
                skipping = False
                start = newline + 1
            if not skipping:
                line += chunk[start:]
                if len(line) > max_line_bytes:
                    line.clear()
                    skipping = True
        if skipping:
            yield None
        elif line:
            yield line.decode("utf-8", errors="replace")


def json_event(line: str | None) -> dict[str, Any] | None:
    """One line of a JSONL event stream as an event (an object with a
    ``type``), or ``None`` for anything else: other output, or a line
    :func:`iter_lines` skipped."""
    text = (line or "").strip()
    if not text.startswith("{"):
        return None
    try:
        event = json.loads(text)
    except ValueError:
        return None
    return event if isinstance(event, dict) and "type" in event else None
