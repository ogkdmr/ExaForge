"""Reader that bulk-loads records from JSONL files.

Each line of a JSONL file is expected to be a JSON object.  The reader
extracts the ``text`` and ``id`` fields (configurable) and carries the
full original record as metadata so it can be merged back into the
output.

Supports the two-phase scan / read_by_ids workflow so the orchestrator
can discover IDs cheaply, filter via the checkpoint, and only parse the
lines that will actually be processed.

Lines are split on LF only, as JSONL is framed.  A record without the ID
field gets ``<file stem>_<n>``, with *n* its line number as this reader has
always counted lines, which checkpoints hold (see :func:`_numbered_values`).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from exaforge.config import JsonlReaderConfig

from .base import BaseReader, InputItem

if TYPE_CHECKING:
    from collections.abc import Container, Iterator

logger = logging.getLogger(__name__)

#: Where str.splitlines(), which this reader split files with before it split
#: on LF only, also breaks lines: CR (read_text() already makes CR and CRLF
#: LF), VT, FF, FS, GS, RS, U+0085, U+2028 and U+2029.
_OLD_BREAKS = re.compile("[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def _numbered_values(
    raw: str, wanted: Container[int] | None = None
) -> Iterator[tuple[int, Any]]:
    """The JSON values of a JSONL text, each with its line number as this
    reader counted lines when it split them with ``str.splitlines()``, from 1.

    Those numbers make the fallback IDs (``<stem>_<n>``) that checkpoints
    hold, so they stay: a resumed job must not take one record's checkpoint
    entry for another's.  Each LF line spans one old line plus one per old
    break in it.  A line that is one JSON value gets the old number of the
    line the value starts on.  A line that is not is read the old way, piece
    by piece, so values the old reader found between old breaks keep their
    numbers.  A record the old reader could not parse at all (an old break
    in one of its strings cut it) gets the old number of its first piece,
    which no record had.  Only a piece of a string that the old reader took
    for a record (an empty ``{}`` between two old breaks in a string) is no
    record any more; no number names another record than before.

    With *wanted*, only the lines spanning a wanted number are parsed.
    """
    first = 1  # the old number of the current LF line's first piece
    for line in raw.split("\n"):
        span = 1 + len(_OLD_BREAKS.findall(line)) - line.endswith("\r")
        if wanted is None or any(n in wanted for n in range(first, first + span)):
            yield from _line_values(line, first)
        first += span


def _line_values(line: str, first: int) -> Iterator[tuple[int, Any]]:
    """The JSON value(s) of one LF line whose first old line is *first*."""
    text = line.strip()  # also the CR of a CRLF
    if not text:
        return
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        lead = line[: len(line) - len(line.lstrip())]
        yield first + len(_OLD_BREAKS.findall(lead)), value
        return
    for offset, piece in enumerate(line.splitlines()):  # as the old reader did
        piece = piece.strip()
        if not piece:
            continue
        try:
            yield first + offset, json.loads(piece)
        except json.JSONDecodeError:
            continue


class JsonlReader(BaseReader):
    """Load JSONL files from a directory, one InputItem per JSON line.

    The reader caches a lightweight index on first access (mapping
    item IDs to ``(file_path, line_number)`` positions) so that
    :meth:`scan` is cheap and :meth:`read_by_ids` only parses the
    lines it needs.
    """

    def __init__(self, config: JsonlReaderConfig) -> None:
        self.config = config
        self._index: Optional[dict[str, tuple[Path, int]]] = None

    # ------------------------------------------------------------------
    # Discovery (cached)
    # ------------------------------------------------------------------

    def _discover_files(self) -> list[Path]:
        """Return deduplicated, sorted list of matching JSONL files."""
        input_dir = self.config.input_dir
        if not input_dir.is_dir():
            raise FileNotFoundError(
                f"Input directory does not exist: {input_dir}"
            )

        paths: list[Path] = []
        for pattern in self.config.glob_patterns:
            paths.extend(sorted(input_dir.glob(pattern)))

        seen: set[Path] = set()
        unique: list[Path] = []
        for p in paths:
            if p not in seen and p.is_file():
                seen.add(p)
                unique.append(p)
        return unique

    def _build_index(self) -> dict[str, tuple[Path, int]]:
        """Build a mapping of ``{item_id: (file_path, line_number)}``.

        This reads every file line-by-line but only parses the JSON
        enough to extract the ``id_field``.  Content is NOT retained,
        so memory stays low for large datasets.
        """
        if self._index is not None:
            return self._index

        files = self._discover_files()
        index: dict[str, tuple[Path, int]] = {}

        for p in files:
            raw = p.read_text(encoding="utf-8", errors="replace")
            for line_no, record in _numbered_values(raw):
                if not isinstance(record, dict):
                    logger.warning(
                        "%s:%d is not a JSON object — skipping", p.name, line_no
                    )
                    continue

                item_id = (
                    str(record[self.config.id_field])
                    if self.config.id_field and self.config.id_field in record
                    else f"{p.stem}_{line_no}"
                )
                index[item_id] = (p, line_no)

        logger.info("Indexed %d items from %d JSONL file(s)", len(index), len(files))
        self._index = index
        return index

    # ------------------------------------------------------------------
    # Two-phase API (preferred by the orchestrator)
    # ------------------------------------------------------------------

    def scan(self) -> list[str]:
        """Return item IDs without loading text content."""
        return list(self._build_index().keys())

    def read_by_ids(self, ids: set[str]) -> list[InputItem]:
        """Load only items whose ID is in *ids*.

        Re-reads the JSONL files but skips lines whose ID is not in the
        requested set, avoiding full deserialization of every record.
        """
        index = self._build_index()
        # Group requested IDs by file for sequential I/O
        by_file: dict[Path, set[int]] = {}
        for item_id in ids:
            entry = index.get(item_id)
            if entry is None:
                logger.warning("ID %r not found in index — skipping", item_id)
                continue
            fpath, line_no = entry
            by_file.setdefault(fpath, set()).add(line_no)

        items: list[InputItem] = []
        loaded = 0
        target = len(ids)

        for fpath, line_numbers in by_file.items():
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            for line_no, record in _numbered_values(raw, wanted=line_numbers):
                if line_no not in line_numbers or not isinstance(record, dict):
                    continue

                text = str(record.get(self.config.text_field, ""))
                item_id = (
                    str(record[self.config.id_field])
                    if self.config.id_field and self.config.id_field in record
                    else f"{fpath.stem}_{line_no}"
                )
                items.append(
                    InputItem(
                        id=item_id,
                        text=text,
                        metadata={
                            "source_file": str(fpath),
                            "line_number": line_no,
                            "original_record": record,
                        },
                    )
                )
                loaded += 1
                if loaded % 500 == 0:
                    logger.info("Loaded %d / %d items …", loaded, target)

        return items

    # ------------------------------------------------------------------
    # Legacy full-read API (BaseReader interface)
    # ------------------------------------------------------------------

    def read(self) -> list[InputItem]:
        all_ids = set(self._build_index().keys())
        return self.read_by_ids(all_ids)
