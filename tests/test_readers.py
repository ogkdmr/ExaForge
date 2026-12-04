"""Tests for the ExaForge input readers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from exaforge.config import JsonlReaderConfig, TextDirectoryReaderConfig
from exaforge.readers import (
    InputItem,
    JsonlReader,
    TextDirectoryReader,
    get_reader,
)


class TestTextDirectoryReader:
    def test_reads_all_txt_files(self, sample_texts: list[Path]) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        reader = TextDirectoryReader(cfg)
        items = reader.read()
        assert len(items) == 5
        assert all(isinstance(i, InputItem) for i in items)

    def test_ids_are_stems(self, sample_texts: list[Path]) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
        )
        items = TextDirectoryReader(cfg).read()
        ids = {i.id for i in items}
        assert "paper_000" in ids
        assert "paper_004" in ids

    def test_metadata_contains_source_file(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
        )
        items = TextDirectoryReader(cfg).read()
        for item in items:
            assert "source_file" in item.metadata

    def test_missing_dir_raises(self, tmp_dir: Path) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=tmp_dir / "nonexistent",
        )
        with pytest.raises(FileNotFoundError):
            TextDirectoryReader(cfg).read()

    def test_deduplicates_overlapping_globs(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt", "paper_*.txt"],
        )
        items = TextDirectoryReader(cfg).read()
        assert len(items) == 5

    def test_empty_dir_returns_empty_list(self, tmp_dir: Path) -> None:
        cfg = TextDirectoryReaderConfig(input_dir=tmp_dir)
        items = TextDirectoryReader(cfg).read()
        assert items == []

    def test_scan_returns_ids_only(self, sample_texts: list[Path]) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        reader = TextDirectoryReader(cfg)
        ids = reader.scan()
        assert len(ids) == 5
        assert all(isinstance(i, str) for i in ids)
        assert "paper_000" in ids

    def test_read_by_ids_loads_subset(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        reader = TextDirectoryReader(cfg)
        items = reader.read_by_ids({"paper_001", "paper_003"})
        assert len(items) == 2
        ids = {it.id for it in items}
        assert ids == {"paper_001", "paper_003"}
        assert all(it.text for it in items)
        assert all("source_file" in it.metadata for it in items)

    def test_scan_then_read_by_ids_matches_full_read(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        reader = TextDirectoryReader(cfg)
        all_ids = set(reader.scan())
        items_selective = reader.read_by_ids(all_ids)
        items_full = TextDirectoryReader(cfg).read()
        assert {it.id for it in items_selective} == {it.id for it in items_full}
        for sel in items_selective:
            full = next(f for f in items_full if f.id == sel.id)
            assert sel.text == full.text

    def test_read_by_ids_empty_set(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        items = TextDirectoryReader(cfg).read_by_ids(set())
        assert items == []

    def test_discovery_is_cached(
        self, sample_texts: list[Path]
    ) -> None:
        cfg = TextDirectoryReaderConfig(
            input_dir=sample_texts[0].parent,
            glob_patterns=["*.txt"],
        )
        reader = TextDirectoryReader(cfg)
        ids1 = reader.scan()
        ids2 = reader.scan()
        assert ids1 == ids2
        assert reader._path_map is not None


def _old_reader(path: Path, id_field: str | None = "id") -> dict[str, dict]:
    """The IDs and records the JSONL reader found in *path* before it split
    lines on LF only (its indexing loop as of abe9d36): str.splitlines()."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    found: dict[str, dict] = {}
    for line_no, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        item_id = (
            str(record[id_field])
            if id_field and id_field in record
            else f"{path.stem}_{line_no}"
        )
        found[item_id] = record
    return found


def _new_reader(input_dir: Path) -> dict[str, dict]:
    """IDs and records from both passes of the reader, which must agree."""
    reader = JsonlReader(JsonlReaderConfig(input_dir=input_dir))
    found = {i.id: i.metadata["original_record"] for i in reader.read()}
    assert sorted(reader.scan()) == sorted(found)
    return found


#: What str.splitlines() breaks at besides LF and CR, which read_text()
#: turns into LF: none is JSON whitespace, all may sit raw in a string.
_OLD_BREAKS = "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


#: Record separators that make JSONL (line ends, blank lines, an old break
#: before or after the LF), and old breaks instead of a line end.
_JSONL_SEPS = ["\n", "\r\n", "\r", "\n\n", "\n\r\n", "\u2028\n", "\n\x85"]
_OTHER_SEPS = list(_OLD_BREAKS)


def _random_jsonl(
    rng: random.Random, n: int, seps: list[str]
) -> tuple[bytes, list[dict]]:
    """A file of *n* records, some with an ID, some with old breaks in their
    strings (json.dumps escapes VT, FF, FS, GS, RS but not U+0085, U+2028,
    U+2029), joined by *seps*, with junk lines between them."""
    records = []
    for i in range(n):
        text = "".join(
            rng.choice("ab " + _OLD_BREAKS) for _ in range(rng.randint(0, 6))
        )
        record = {"text": text}
        if rng.random() < 0.3:
            record["id"] = f"id-{i}"
        records.append(record)
    parts = []
    for record in records:
        parts.append(json.dumps(record, ensure_ascii=False))
        parts.append(rng.choice(seps))
        if rng.random() < 0.1:
            parts.append(rng.choice(["not json", "[1, 2]", "42"]) + "\n")
    return "".join(parts).encode("utf-8"), records


class TestJsonlReader:
    def test_reads_all_records(self, sample_jsonl: Path) -> None:
        cfg = JsonlReaderConfig(
            input_dir=sample_jsonl.parent,
            glob_patterns=["*.jsonl"],
        )
        items = JsonlReader(cfg).read()
        assert len(items) == 10

    def test_extracts_text_field(self, sample_jsonl: Path) -> None:
        cfg = JsonlReaderConfig(
            input_dir=sample_jsonl.parent,
            text_field="text",
        )
        items = JsonlReader(cfg).read()
        assert all("Sample document text" in i.text for i in items)

    def test_extracts_id_field(self, sample_jsonl: Path) -> None:
        cfg = JsonlReaderConfig(
            input_dir=sample_jsonl.parent,
            id_field="id",
        )
        items = JsonlReader(cfg).read()
        ids = {i.id for i in items}
        assert "doc-0" in ids
        assert "doc-9" in ids

    def test_fallback_id_when_missing(self, tmp_dir: Path) -> None:
        p = tmp_dir / "no_id.jsonl"
        p.write_text(json.dumps({"text": "hello"}) + "\n")
        cfg = JsonlReaderConfig(input_dir=tmp_dir)
        items = JsonlReader(cfg).read()
        assert items[0].id == "no_id_1"

    def test_skips_blank_lines(self, tmp_dir: Path) -> None:
        p = tmp_dir / "with_blanks.jsonl"
        p.write_text(
            json.dumps({"id": "a", "text": "one"})
            + "\n\n"
            + json.dumps({"id": "b", "text": "two"})
            + "\n"
        )
        cfg = JsonlReaderConfig(input_dir=tmp_dir)
        items = JsonlReader(cfg).read()
        assert len(items) == 2

    def test_unicode_line_breaks_inside_records(self, tmp_dir: Path) -> None:
        """Review of #31: JSON allows U+0085, U+2028 and U+2029 raw inside a
        string; str.splitlines() split the record there and the pieces were
        skipped as malformed, without a word.  CRLF line ends still work.
        Line numbers are still counted the old way (a's three breaks)."""
        records = [
            {"id": "a", "text": "one\x85two\u2028three\u2029four"},
            {"id": "b", "text": "crlf"},
            {"id": "c", "text": "last"},
        ]
        (tmp_dir / "data.jsonl").write_text(
            json.dumps(records[0], ensure_ascii=False)
            + "\n"
            + json.dumps(records[1])
            + "\r\n"
            + json.dumps(records[2])
            + "\n",
            encoding="utf-8",
        )
        reader = JsonlReader(JsonlReaderConfig(input_dir=tmp_dir))
        assert reader.scan() == ["a", "b", "c"]
        items = reader.read()
        assert [i.metadata["original_record"] for i in items] == records
        assert [i.text for i in items] == [r["text"] for r in records]
        assert [i.metadata["line_number"] for i in items] == [1, 5, 6]

    def test_fallback_ids_keep_their_old_line_numbers(self, tmp_dir: Path) -> None:
        """Review of #31: records without an ID are named <stem>_<n> after
        their line, and checkpoints hold those names.  A's U+2028 cut it in
        two for the old reader, which numbered lines with str.splitlines():
        it could not parse A and named B data_3 and C data_4.  Numbered by
        LF lines, B became data_2 and C data_3, so a checkpoint saying B was
        done made a resumed job redo B and skip C."""
        path = tmp_dir / "data.jsonl"
        records = [{"text": "a\u2028b"}, {"text": "B"}, {"text": "C"}]
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        assert _old_reader(path) == {"data_3": records[1], "data_4": records[2]}
        assert _new_reader(tmp_dir) == {
            "data_1": records[0],  # the old reader's first piece of A: no record
            "data_3": records[1],
            "data_4": records[2],
        }

    def test_fallback_ids_on_a_mixed_file(self, tmp_dir: Path) -> None:
        """Every record the old reader parsed keeps its ID: CRLF and CR line
        ends, blank lines, a line that ends in U+2028 before its LF (the old
        reader saw an empty line there), two records on one LF line between
        U+2029 (the old reader read both), U+0085 in a string."""
        path = tmp_dir / "mixed.jsonl"
        a, b, c, d, e, f = (
            {"text": "crlf"},
            {"text": "ends in LS"},
            {"text": "PS-separated 1"},
            {"text": "PS-separated 2", "id": "explicit"},
            {"text": "x\x85y"},  # unparseable for the old reader
            {"text": "after a CR"},
        )
        lines = [
            json.dumps(a) + "\r\n",
            "\n",
            json.dumps(b) + "\u2028\n",
            json.dumps(c) + "\u2029" + json.dumps(d) + "\n",
            json.dumps(e, ensure_ascii=False) + "\r",
            json.dumps(f) + "\n",
        ]
        path.write_bytes("".join(lines).encode("utf-8"))
        old = _old_reader(path)
        assert old == {
            "mixed_1": a,
            "mixed_3": b,
            "mixed_5": c,  # not 4: the old reader saw an empty line after LS
            "explicit": d,
            "mixed_9": f,
        }
        new = _new_reader(tmp_dir)
        assert {k: new[k] for k in old} == old
        assert set(new) - set(old) == {"mixed_7"} and new["mixed_7"] == e

    @pytest.mark.parametrize("jsonl", [True, False], ids=["jsonl", "old-breaks"])
    def test_fallback_ids_match_the_old_reader(
        self, tmp_dir: Path, jsonl: bool
    ) -> None:
        """Generated files: every record the old reader parsed keeps its ID
        and content, and every other record is one it could not parse (an old
        break in its string), named by a number it never gave a record.  In
        JSONL every record is read; with old breaks between records on one
        line, a record that also has one inside a string stays unreadable,
        as it was."""
        rng = random.Random(31)
        seps = _JSONL_SEPS if jsonl else _JSONL_SEPS + _OTHER_SEPS
        for n in range(300):
            path = tmp_dir / f"f{n}" / "data.jsonl"
            path.parent.mkdir()
            data, records = _random_jsonl(rng, rng.randint(1, 8), seps)
            path.write_bytes(data)
            old, new = _old_reader(path), _new_reader(path.parent)
            assert {k: new.get(k) for k in old} == old, data
            for item_id in set(new) - set(old):
                assert any(ch in new[item_id]["text"] for ch in _OLD_BREAKS), data
            if jsonl:
                assert sorted(map(json.dumps, new.values())) == sorted(
                    map(json.dumps, records)
                ), data

    def test_a_string_piece_is_no_record(self, tmp_dir: Path) -> None:
        """The one record of the old reader's that is gone: an empty object
        between two old breaks inside a string, a piece of that string."""
        path = tmp_dir / "data.jsonl"
        record = {"text": "a\u2028{}\u2028b"}
        path.write_text(json.dumps(record, ensure_ascii=False) + "\n", "utf-8")
        assert _old_reader(path) == {"data_2": {}}
        assert _new_reader(tmp_dir) == {"data_1": record}

    def test_skips_malformed_json(self, tmp_dir: Path) -> None:
        p = tmp_dir / "bad.jsonl"
        p.write_text('{"id":"ok","text":"valid"}\nnot json\n')
        cfg = JsonlReaderConfig(input_dir=tmp_dir)
        items = JsonlReader(cfg).read()
        assert len(items) == 1

    def test_skips_non_object_records(self, tmp_dir: Path) -> None:
        """Bare ints/strings/lists are valid JSON but not records."""
        p = tmp_dir / "mixed.jsonl"
        p.write_text(
            '42\n"a string"\n[1, 2]\n'
            + json.dumps({"id": "ok", "text": "valid"})
            + "\n"
        )
        reader = JsonlReader(JsonlReaderConfig(input_dir=tmp_dir))
        assert reader.scan() == ["ok"]
        items = reader.read_by_ids(set(reader.scan()))
        assert [i.id for i in items] == ["ok"]

    def test_metadata_has_original_record(
        self, sample_jsonl: Path
    ) -> None:
        cfg = JsonlReaderConfig(input_dir=sample_jsonl.parent)
        items = JsonlReader(cfg).read()
        for item in items:
            assert "original_record" in item.metadata
            assert isinstance(item.metadata["original_record"], dict)


class TestReaderRegistry:
    def test_get_reader_text_directory(self, tmp_dir: Path) -> None:
        reader = get_reader(
            {"name": "text_directory", "input_dir": str(tmp_dir)}
        )
        assert isinstance(reader, TextDirectoryReader)

    def test_get_reader_jsonl(self, tmp_dir: Path) -> None:
        reader = get_reader(
            {"name": "jsonl", "input_dir": str(tmp_dir)}
        )
        assert isinstance(reader, JsonlReader)

    def test_get_reader_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown reader"):
            get_reader({"name": "parquet"})

    def test_get_reader_from_config_object(self, tmp_dir: Path) -> None:
        cfg = TextDirectoryReaderConfig(input_dir=tmp_dir)
        reader = get_reader(cfg)
        assert isinstance(reader, TextDirectoryReader)
