"""Bounded, incremental reading of a harness's output file."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

from exaforge.swarm.harness.streams import iter_lines


def test_lines_and_oversized_lines(tmp_path: Path) -> None:
    path = tmp_path / "stdout.txt"
    spanning = "z" * 200_000  # crosses several read chunks
    path.write_bytes(
        b"a\n" + b"x" * (3 << 20) + b"\n" + spanning.encode() + b"\n\nlast"
    )
    lines = list(iter_lines(path, max_line_bytes=1 << 20))
    assert lines == ["a", None, spanning, "", "last"]


def test_an_unterminated_oversized_tail_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "stdout.txt"
    path.write_bytes(b"ok\n" + b"x" * 5000)
    assert list(iter_lines(path, max_line_bytes=1000)) == ["ok", None]


def test_memory_stays_bounded(tmp_path: Path) -> None:
    path = tmp_path / "stdout.txt"
    with open(path, "wb") as fh:
        fh.write(b'{"type": "turn.completed"}\n')
        fh.write(b"y" * (32 << 20))
        fh.write(b'\n{"type": "turn.failed"}\n')
    tracemalloc.start()
    try:
        lines = list(iter_lines(path, max_line_bytes=1 << 20))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert lines == ['{"type": "turn.completed"}', None, '{"type": "turn.failed"}']
    assert peak < 4 << 20  # never held the 32 MiB line
