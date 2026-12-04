"""Task bundles: manifest, template rendering, answer parsing, and the
built-in JSON Schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from exaforge.swarm.task import (
    TaskInputError,
    TaskManifest,
    Validation,
    check_schema_supported,
    extract_json,
    load_bundle,
    validate_json_schema,
)
from tests.swarm.helpers import echo_item


def bundle(
    tmp_path: Path,
    manifest: dict,
    template: str = "Hi {name}",
    schema: dict | None = None,
    files: dict[str, str] | None = None,
) -> Path:
    d = tmp_path / "b"
    d.mkdir(exist_ok=True)
    (d / "prompt.md").write_text(template)
    if schema is not None:
        (d / "schema.json").write_text(json.dumps(schema))
    for name, text in (files or {}).items():
        (d / name).write_text(text)
    (d / "task.yaml").write_text(yaml.safe_dump(manifest))
    return d


BASE = {"name": "t", "prompt": {"template": "prompt.md", "fields": {"name": "who"}}}


class TestManifest:
    def test_defaults(self, tmp_path: Path) -> None:
        m = TaskManifest.from_bundle(bundle(tmp_path, BASE))
        assert m.input.id_field == "id"
        assert (
            m.agent.tools == []
            and m.agent.max_retries == 1
            and m.agent.timeout_s == 1800
        )
        assert m.output.schema_file is None and m.entry_point is None

    def test_typos_are_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            TaskManifest.from_bundle(bundle(tmp_path, {**BASE, "agnet": {}}))
        with pytest.raises(ValidationError):
            TaskManifest.from_bundle(
                bundle(tmp_path, {**BASE, "agent": {"timout_s": 3}})
            )

    def test_env_passthrough(self, tmp_path: Path) -> None:
        agent = {"env_passthrough": ["NCBI_API_KEY", "HF_TOKEN"]}  # explicit is fine
        m = TaskManifest.from_bundle(bundle(tmp_path, {**BASE, "agent": agent}))
        assert m.agent.env_passthrough == ["NCBI_API_KEY", "HF_TOKEN"]
        for reserved in ("HOME", "OPENAI_API_KEY", "CLAUDE_CODE_USE_OPENAI"):
            agent = {"env_passthrough": [reserved]}
            with pytest.raises(ValidationError, match="set by the harness adapter"):
                TaskManifest.from_bundle(bundle(tmp_path, {**BASE, "agent": agent}))

    def test_tools_must_be_exact_names(self, tmp_path: Path) -> None:
        agent = {"tools": ["Bash", "WebFetch", "mcp__docs__search", "read_file"]}
        m = TaskManifest.from_bundle(bundle(tmp_path, {**BASE, "agent": agent}))
        assert m.agent.tools == ["Bash", "WebFetch", "mcp__docs__search", "read_file"]
        for bad in ("", "default", "Bash,Read", "+read", "*", "Bash(git:*)"):
            agent = {"tools": ["Bash", bad]}
            with pytest.raises(ValidationError, match="not exact tool names"):
                TaskManifest.from_bundle(bundle(tmp_path, {**BASE, "agent": agent}))

    def test_missing_manifest(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_bundle(tmp_path)

    def test_template_path_env_expansion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside = tmp_path / "private_clone"
        outside.mkdir()
        (outside / "p.md").write_text("Entry {X}")
        monkeypatch.setenv("MY_TASK_HOME", str(outside))
        manifest = {
            "name": "t",
            "prompt": {"template": "${MY_TASK_HOME}/p.md", "fields": {"X": "id"}},
        }
        task = load_bundle(bundle(tmp_path, manifest))
        assert task.render_prompt({"id": "1ABC"}) == "Entry 1ABC"


class TestRendering:
    def test_only_declared_placeholders_are_filled(self, tmp_path: Path) -> None:
        template = (
            "Task for {PDB_ID}: GET /entry/{PDB_ID}/{entity_id}\n"
            '{"name": "", "taxid": 0}\n{{not escaped}}'
        )
        manifest = {
            "name": "t",
            "prompt": {"template": "prompt.md", "fields": {"PDB_ID": "id"}},
        }
        task = load_bundle(bundle(tmp_path, manifest, template))
        assert task.render_prompt({"id": "1ABC"}) == (
            "Task for 1ABC: GET /entry/1ABC/{entity_id}\n"
            '{"name": "", "taxid": 0}\n{{not escaped}}'
        )

    def test_values_are_not_re_expanded(self, tmp_path: Path) -> None:
        manifest = {
            "name": "t",
            "prompt": {"template": "prompt.md", "fields": {"a": "a", "b": "b"}},
        }
        task = load_bundle(bundle(tmp_path, manifest, "{a}|{b}"))
        assert task.render_prompt({"a": "{b}", "b": "x"}) == "{b}|x"

    def test_value_types(self, tmp_path: Path) -> None:
        task = load_bundle(bundle(tmp_path, BASE))
        assert task.render_prompt({"who": 7}) == "Hi 7"
        assert task.render_prompt({"who": {"k": [1]}}) == 'Hi {"k": [1]}'
        with pytest.raises(TaskInputError, match="null"):
            task.render_prompt({"who": None})

    def test_missing_field(self, tmp_path: Path) -> None:
        task = load_bundle(bundle(tmp_path, BASE))
        with pytest.raises(TaskInputError, match="'who'"):
            task.render_prompt({"id": "x"})

    def test_declared_placeholder_must_appear(self, tmp_path: Path) -> None:
        manifest = {
            "name": "t",
            "prompt": {"template": "prompt.md", "fields": {"nmae": "who"}},
        }
        with pytest.raises(ValueError, match="nmae"):
            load_bundle(bundle(tmp_path, manifest))

    def test_no_fields_renders_verbatim(self, tmp_path: Path) -> None:
        manifest = {"name": "t", "prompt": {"template": "prompt.md"}}
        assert load_bundle(bundle(tmp_path, manifest, "{x}")).render_prompt({}) == "{x}"

    def test_item_id(self, tmp_path: Path) -> None:
        task = load_bundle(bundle(tmp_path, {**BASE, "input": {"id_field": "pdb"}}))
        assert task.item_id({"pdb": 101}) == "101"
        with pytest.raises(TaskInputError):
            task.item_id({"id": "x"})


SCHEMA = {
    "type": "object",
    "required": ["id", "tier"],
    "properties": {
        "id": {"type": "string", "pattern": "^[0-9A-Z]{4}$"},
        "tier": {"enum": ["A", "B", "C"]},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "n": {"type": "integer", "exclusiveMinimum": 0},
        "tags": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "maxItems": 2,
        },
        "ref": {"$ref": "#/$defs/evidence"},
        "either": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "flag": {"type": "boolean"},
    },
    "additionalProperties": False,
    "$defs": {
        "evidence": {
            "type": "object",
            "required": ["url"],
            "properties": {"url": {"type": "string"}},
        }
    },
}


class TestSchemaValidation:
    def test_valid(self) -> None:
        good = {
            "id": "1ABC",
            "tier": "B",
            "score": 0.5,
            "n": 2.0,
            "tags": ["x"],
            "ref": {"url": "u"},
            "either": None,
            "flag": False,
        }
        assert validate_json_schema(good, SCHEMA) == []

    @pytest.mark.parametrize(
        "bad, fragment",
        [
            ({"tier": "A"}, "missing required property 'id'"),
            ({"id": "1abc", "tier": "A"}, "does not match pattern"),
            ({"id": "1ABC", "tier": "D"}, "is not one of"),
            ({"id": "1ABC", "tier": "A", "score": 2}, "maximum"),
            ({"id": "1ABC", "tier": "A", "n": 0}, "exclusiveMinimum"),
            ({"id": "1ABC", "tier": "A", "n": True}, "expected integer, got boolean"),
            ({"id": "1ABC", "tier": "A", "tags": ["a", "b", "c"]}, "at most 2"),
            ({"id": "1ABC", "tier": "A", "tags": [""]}, "shorter than"),
            (
                {"id": "1ABC", "tier": "A", "ref": {}},
                "$.ref: missing required property 'url'",
            ),
            ({"id": "1ABC", "tier": "A", "either": 3}, "anyOf"),
            ({"id": "1ABC", "tier": "A", "extra": 1}, "unexpected property 'extra'"),
            ({"id": "1ABC", "tier": "A", "flag": 0}, "expected boolean"),
            (["not", "an", "object"], "expected object, got array"),
        ],
    )
    def test_invalid(self, bad: object, fragment: str) -> None:
        errors = validate_json_schema(bad, SCHEMA)
        assert any(fragment in e for e in errors), errors

    def test_one_of_and_const(self) -> None:
        schema = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
        assert validate_json_schema(1.5, schema) == []
        assert "matches 2 of oneOf" in validate_json_schema(1, schema)[0]
        assert validate_json_schema(True, {"const": 1})  # true is not 1 in JSON

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": "object", "patternProperties": {"^x": {}}},
            {"properties": {"a": {"if": {}}}},
            {"items": [{"type": "string"}]},
            {"$ref": "https://example.org/schema.json"},
            {"not": {"type": "string"}},
        ],
    )
    def test_unsupported_keywords_are_rejected(self, schema: dict) -> None:
        with pytest.raises(ValueError):
            check_schema_supported(schema)

    def test_supported_schema_passes_check(self) -> None:
        check_schema_supported(SCHEMA)

    def test_bundle_with_unsupported_schema_fails_to_load(self, tmp_path: Path) -> None:
        manifest = {**BASE, "output": {"schema": "schema.json"}}
        with pytest.raises(ValueError, match="unsupported"):
            load_bundle(bundle(tmp_path, manifest, schema={"uniqueItems": True}))


class TestAnswers:
    @pytest.mark.parametrize(
        "text",
        [
            '{"a": 1}',
            '  {"a": 1}\n',
            'Done.\n```json\n{"a": 1}\n```\nBye',
            'Here: {"a": 1} (that is all)',
            '```\n{"a": 1}\n```',
        ],
    )
    def test_extract_json(self, text: str) -> None:
        assert extract_json(text) == {"a": 1}

    def test_extract_json_prefers_last_parsable_fence(self) -> None:
        text = '```json\n{"draft": 1}\n```\nfinal:\n```json\n{"a": 1}\n```'
        assert extract_json(text) == {"a": 1}

    def test_extract_json_failure(self) -> None:
        with pytest.raises(ValueError):
            extract_json("no json here")

    def test_validate_result_with_schema(self, tmp_path: Path) -> None:
        schema = {
            "type": "object",
            "required": ["echo"],
            "properties": {"echo": {"type": "string"}},
        }
        task = load_bundle(
            bundle(
                tmp_path, {**BASE, "output": {"schema": "schema.json"}}, schema=schema
            )
        )
        assert task.validate_result(
            '```json\n{"echo": "x"}\n```', {}
        ) == Validation.valid({"echo": "x"})
        assert task.validate_result({"echo": "x"}, {}).ok  # structured output
        bad = task.validate_result('{"echo": 1}', {})
        assert not bad.ok and bad.result == {"echo": 1}
        assert "not JSON" in task.validate_result("nope", {}).errors[0]
        assert task.harness_schema() is None

    def test_pass_schema_to_harness(self, tmp_path: Path) -> None:
        manifest = {
            **BASE,
            "output": {"schema": "schema.json", "pass_schema_to_harness": True},
        }
        task = load_bundle(bundle(tmp_path, manifest, schema={"type": "object"}))
        assert task.harness_schema() == {"type": "object"}

    def test_text_task_without_schema(self, tmp_path: Path) -> None:
        task = load_bundle(bundle(tmp_path, BASE))
        assert task.validate_result("free text", {}) == Validation.valid("free text")


CUSTOM = """
from exaforge.swarm.task import TemplateSwarmTask, Validation

class Upper(TemplateSwarmTask):
    def render_prompt(self, item):
        return super().render_prompt(item).upper() + self.manifest.params["suffix"]

    def validate_result(self, raw, item):
        if not raw:
            return Validation.invalid("empty")
        return Validation.valid({"len": len(raw)})
"""


class TestEntryPoint:
    def test_custom_task_class(self, tmp_path: Path) -> None:
        manifest = {**BASE, "entry_point": "task:Upper", "params": {"suffix": "!"}}
        task = load_bundle(bundle(tmp_path, manifest, files={"task.py": CUSTOM}))
        assert type(task).__name__ == "Upper"
        assert task.render_prompt({"who": "x"}) == "HI X!"
        assert task.validate_result("abc", {}).result == {"len": 3}

    def test_entry_point_must_be_a_swarm_task(self, tmp_path: Path) -> None:
        manifest = {**BASE, "entry_point": "task:NotATask"}
        files = {"task.py": "class NotATask:\n    pass\n"}
        with pytest.raises(TypeError, match="SwarmTask"):
            load_bundle(bundle(tmp_path, manifest, files=files))


def test_echo_helper_bundle(echo_bundle: Path) -> None:
    task = load_bundle(echo_bundle)
    prompt = task.render_prompt(echo_item("a", mode="hang"))
    assert "FAKE_MODE=hang" in prompt and '{"echo": "<word>"}' in prompt


class TestNonFiniteNumbers:
    """Review #4793275765: NaN and Infinity are not JSON and must not pass."""

    SCHEMA = {
        "type": "object",
        "properties": {"score": {"type": "number", "minimum": 0, "maximum": 1}},
    }

    @pytest.mark.parametrize(
        "text",
        [
            '{"score": NaN}',
            '{"score": 0.5, "free": Infinity}',
            '{"score": 0.5, "free": [1, {"deep": -Infinity}]}',
            '{"score": 1e999}',  # overflows to inf in Python
            'Answer:\n```json\n{"score": NaN}\n```',
        ],
    )
    def test_decoded_answers(self, tmp_path: Path, text: str) -> None:
        manifest = {**BASE, "output": {"schema": "schema.json"}}
        task = load_bundle(bundle(tmp_path, manifest, schema=self.SCHEMA))
        result = task.validate_result(text, {})
        assert not result.ok and result.result is None
        assert task.validate_result('{"score": 0.5}', {}).ok

    def test_structured_output_including_unconstrained_properties(
        self, tmp_path: Path
    ) -> None:
        manifest = {**BASE, "output": {"schema": "schema.json"}}
        task = load_bundle(bundle(tmp_path, manifest, schema=self.SCHEMA))
        bad = task.validate_result({"score": 0.5, "free": [1.0, float("nan")]}, {})
        assert not bad.ok and "$.free[1]" in bad.errors[0]
        assert not task.validate_result({"score": float("inf")}, {}).ok
        # Without a schema too: the value would otherwise reach results.jsonl.
        (tmp_path / "t").mkdir()
        text_task = load_bundle(bundle(tmp_path / "t", BASE))
        assert not text_task.validate_result({"x": float("-inf")}, {}).ok

    def test_validator_and_decoder(self) -> None:
        assert validate_json_schema({"score": float("nan")}, self.SCHEMA)
        assert validate_json_schema({"other": float("inf")}, self.SCHEMA)
        with pytest.raises(ValueError, match="NaN"):
            extract_json('{"score": NaN}')


class TestRefPointers:
    """Review #4793275826: a local ``$ref`` is an RFC 6901 JSON Pointer."""

    def test_reviewers_example(self) -> None:
        schema = {"allOf": [{"type": "string"}], "$ref": "#/allOf/0"}
        check_schema_supported(schema)
        assert validate_json_schema("x", schema) == []
        assert validate_json_schema(1, schema)

    def test_pointer_tokens(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "idx": {"$ref": "#/$defs/choices/anyOf/1"},  # array index
                "empty": {"$ref": "#/$defs/"},  # the "" key, not $defs itself
                "slash": {"$ref": "#/$defs/a~1b"},  # ~1 is "/"
                "tilde": {"$ref": "#/$defs/m~0n"},  # ~0 is "~"
                "tilde_one": {"$ref": "#/$defs/~01"},  # "~1", not "/"
                "pct": {"$ref": "#/$defs/sp%20ace"},  # URI fragment encoding
                "tree": {"$ref": "#/$defs/tree"},  # recursive
                "again": {"$ref": "#"},  # the whole schema
            },
            "$defs": {
                "choices": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "": {"type": "integer"},
                "a/b": {"type": "boolean"},
                "m~n": {"type": "null"},
                "~1": {"const": "tilde-one"},
                "/": {"const": "slash"},
                "sp ace": {"type": "number"},
                "tree": {
                    "type": "object",
                    "properties": {
                        "kids": {"type": "array", "items": {"$ref": "#/$defs/tree"}}
                    },
                },
            },
        }
        check_schema_supported(schema)
        good = {
            "idx": 3,
            "empty": 4,
            "slash": True,
            "tilde": None,
            "tilde_one": "tilde-one",
            "pct": 1.5,
            "tree": {"kids": [{"kids": []}]},
            "again": {"idx": 1},
        }
        assert validate_json_schema(good, schema) == []
        bad = {
            "idx": "x",
            "empty": "x",
            "slash": 1,
            "tilde": 0,
            "tilde_one": "slash",
            "pct": "x",
            "tree": {"kids": [{"kids": 3}]},
            "again": {"idx": "x"},
        }
        errors = validate_json_schema(bad, schema)
        for key in (
            "idx",
            "empty",
            "slash",
            "tilde",
            "tilde_one",
            "pct",
            "tree",
            "again",
        ):
            assert any(e.startswith(f"$.{key}") for e in errors), (key, errors)

    @pytest.mark.parametrize(
        "ref, message",
        [
            ("#/$defs/missing", "no 'missing'"),
            ("#/$defs/choices/anyOf/2", "no index '2'"),
            ("#/$defs/choices/anyOf/01", "no index '01'"),
            ("#/$defs/choices/anyOf/-", "no index '-'"),
            ("#/$defs/choices/type/x", "cannot descend into"),
            ("#anchor", "not a JSON Pointer"),
            ("#/$defs/bad~2escape", "invalid escape"),
            ("#/$defs", "not a supported schema"),
        ],
    )
    def test_bad_pointers_fail_when_the_schema_loads(
        self, tmp_path: Path, ref: str, message: str
    ) -> None:
        schema = {
            "properties": {"p": {"$ref": ref}},
            "$defs": {
                "choices": {
                    "type": "number",
                    "anyOf": [{"type": "string"}, {"type": "integer"}],
                }
            },
        }
        with pytest.raises(ValueError, match=message):
            check_schema_supported(schema)
        manifest = {**BASE, "output": {"schema": "schema.json"}}
        with pytest.raises(ValueError, match=r"#/properties/p: .*\$ref"):
            load_bundle(bundle(tmp_path, manifest, schema=schema))
