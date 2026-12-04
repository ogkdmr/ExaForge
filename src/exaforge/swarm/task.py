"""Swarm tasks: the public task-bundle API.

A *task bundle* is a folder with a ``task.yaml`` manifest plus whatever
prompts, schemas, data and code the workload needs.  ExaForge never
imports from or special-cases a bundle; everything it needs is declared
in the manifest (see ``docs/writing-a-task.md``)::

    name: toy_echo
    prompt:
      template: prompt.md            # relative to the bundle (env vars expanded)
      fields: {word: word, id: id}   # {placeholder} -> input-record field
    input:
      id_field: id
    output:
      schema: schema.json            # optional JSON Schema for the answer
      pass_schema_to_harness: false
    agent:
      tools: [Bash]
      timeout_s: 600
      max_tokens: 200000
      max_retries: 1
      expected_context_tokens: 16384 # KV admission estimate per agent
      env_passthrough: []            # extra environment variables for agents
    egress:
      hosts: []                      # external hosts the task calls
    harness_options: {}              # per-harness adapter options
    entry_point: null                # optional "module:Class" (a SwarmTask)
    params: {}                       # free-form, for custom tasks

:class:`SwarmTask` is the interface (``render_prompt``/``validate_result``);
:class:`TemplateSwarmTask` implements it from the manifest alone.

Schema validation uses a small built-in validator (``jsonschema`` is not
an ExaForge dependency).  It supports the keywords in
:data:`SUPPORTED_KEYWORDS`; a schema using anything else is rejected when
the bundle loads, so validation is never silently skipped.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from exaforge.swarm.harness.base import check_env_passthrough, check_tool_names
from exaforge.tasks.loader import load_class

logger = logging.getLogger(__name__)

MANIFEST_NAME = "task.yaml"


class TaskInputError(ValueError):
    """An input record cannot be turned into a prompt (missing field...)."""


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    # Unknown keys are errors: a typo in task.yaml must not be ignored.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class PromptSpec(_Strict):
    template: Path
    fields: dict[str, str] = Field(default_factory=dict)


class InputSpec(_Strict):
    id_field: str = "id"


class OutputSpec(_Strict):
    schema_file: Path | None = Field(default=None, alias="schema")
    pass_schema_to_harness: bool = False


class AgentSpec(_Strict):
    tools: list[str] = Field(default_factory=list)
    timeout_s: float = Field(default=1800.0, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_retries: int = Field(default=1, ge=0)
    expected_context_tokens: int | None = Field(default=None, gt=0)
    #: Variables copied from the runner's environment into every agent's
    #: (the harness environment is otherwise allowlisted).
    env_passthrough: list[str] = Field(default_factory=list)

    @field_validator("tools")
    @classmethod
    def _check_tools(cls, names: list[str]) -> list[str]:
        return check_tool_names(names)

    @field_validator("env_passthrough")
    @classmethod
    def _check_passthrough(cls, names: list[str]) -> list[str]:
        return check_env_passthrough(names)


class EgressSpec(_Strict):
    hosts: list[str] = Field(default_factory=list)


class TaskManifest(_Strict):
    """The parsed ``task.yaml``."""

    name: str
    description: str = ""
    prompt: PromptSpec
    input: InputSpec = Field(default_factory=InputSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)
    agent: AgentSpec = Field(default_factory=AgentSpec)
    egress: EgressSpec = Field(default_factory=EgressSpec)
    harness_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    entry_point: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_bundle(cls, bundle_dir: Path) -> TaskManifest:
        path = Path(bundle_dir) / MANIFEST_NAME
        if not path.is_file():
            raise FileNotFoundError(f"No {MANIFEST_NAME} in task bundle {bundle_dir}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)


def resolve_bundle_path(bundle_dir: Path, value: Path) -> Path:
    """Resolve a manifest path: ``~`` and ``$VARS`` expanded, relative paths
    taken from the bundle folder."""
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return expanded if expanded.is_absolute() else Path(bundle_dir) / expanded


# ---------------------------------------------------------------------------
# Task interface
# ---------------------------------------------------------------------------


@dataclass
class Validation:
    """Outcome of :meth:`SwarmTask.validate_result`.

    ``result`` is what gets written for a valid answer; for an invalid one
    it holds whatever could be parsed (kept in the quarantine record).
    """

    ok: bool
    result: Any = None
    errors: list[str] = field(default_factory=list)

    @classmethod
    def valid(cls, result: Any) -> Validation:
        return cls(True, result)

    @classmethod
    def invalid(cls, *errors: str, result: Any = None) -> Validation:
        return cls(False, result, list(errors))


class SwarmTask(ABC):
    """One workload: how an input record becomes an agent prompt, and how
    the agent's final answer becomes a validated result.

    Subclass this (or :class:`TemplateSwarmTask`) and name the class in the
    manifest's ``entry_point`` to customise either step.
    """

    def __init__(self, manifest: TaskManifest, bundle_dir: Path) -> None:
        self.manifest = manifest
        self.bundle_dir = Path(bundle_dir).resolve()

    @property
    def name(self) -> str:
        return self.manifest.name

    def item_id(self, item: dict[str, Any]) -> str:
        """The record's unique ID (``input.id_field``)."""
        key = self.manifest.input.id_field
        value = item.get(key)
        if value is None or value == "":
            raise TaskInputError(f"input record has no {key!r} field")
        return str(value)

    @abstractmethod
    def render_prompt(self, item: dict[str, Any]) -> str:
        """Build the agent's prompt for one input record."""

    @abstractmethod
    def validate_result(self, raw: Any, item: dict[str, Any]) -> Validation:
        """Check the agent's final answer (text, or structured output if the
        harness returned one) and turn it into a result."""

    def harness_schema(self) -> dict[str, Any] | None:
        """JSON Schema to hand to the harness for structured output."""
        return None


class TemplateSwarmTask(SwarmTask):
    """A task defined entirely by its manifest.

    The prompt template is plain text.  ``prompt.fields`` maps placeholder
    names to input-record fields; each ``{placeholder}`` is replaced by the
    field's value (dicts and lists as JSON).  Nothing else in the template
    is interpreted, so JSON examples and other braces are passed through.

    With ``output.schema`` the answer must be JSON (bare, or in a fenced
    block) that validates against the schema; without one, the answer text
    is the result.
    """

    def __init__(self, manifest: TaskManifest, bundle_dir: Path) -> None:
        super().__init__(manifest, bundle_dir)
        path = resolve_bundle_path(self.bundle_dir, manifest.prompt.template)
        self.template = path.read_text(encoding="utf-8")
        self.fields = dict(manifest.prompt.fields)
        for placeholder in self.fields:
            if not placeholder or "{" in placeholder or "}" in placeholder:
                raise ValueError(
                    f"Bad placeholder name in prompt.fields: {placeholder!r}"
                )
            if "{" + placeholder + "}" not in self.template:
                raise ValueError(
                    f"prompt.fields declares {{{placeholder}}}, which does not "
                    f"appear in the template {path}"
                )
        if not self.fields:
            logger.warning(
                "Task %r declares no prompt.fields: every agent gets the same prompt",
                manifest.name,
            )
        self._pattern = (
            re.compile("|".join(re.escape("{" + p + "}") for p in self.fields))
            if self.fields
            else None
        )
        self.schema: dict[str, Any] | None = None
        if manifest.output.schema_file is not None:
            schema_path = resolve_bundle_path(
                self.bundle_dir, manifest.output.schema_file
            )
            self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
            check_schema_supported(self.schema)

    def render_prompt(self, item: dict[str, Any]) -> str:
        if self._pattern is None:
            return self.template
        values = {}
        for placeholder, key in self.fields.items():
            if key not in item:
                raise TaskInputError(
                    f"input record has no field {key!r} (needed for {{{placeholder}}})"
                )
            values["{" + placeholder + "}"] = _as_text(item[key], key)
        return self._pattern.sub(lambda m: values[m.group(0)], self.template)

    def validate_result(self, raw: Any, item: dict[str, Any]) -> Validation:
        if isinstance(raw, str):
            if self.schema is None:
                return Validation.valid(raw)
            try:  # the decoder already refuses NaN and Infinity
                value = extract_json(raw)
            except ValueError as exc:
                return Validation.invalid(f"answer is not JSON: {exc}")
        else:  # structured output from the harness
            value = raw
            bad = non_finite_numbers(value)
            if bad:
                return Validation.invalid(*(f"{p}: {_NON_FINITE}" for p in bad))
        if self.schema is None:
            return Validation.valid(value)
        errors = validate_json_schema(value, self.schema)
        if errors:
            return Validation.invalid(*errors, result=value)
        return Validation.valid(value)

    def harness_schema(self) -> dict[str, Any] | None:
        return self.schema if self.manifest.output.pass_schema_to_harness else None


def _as_text(value: Any, key: str) -> str:
    if value is None:
        raise TaskInputError(f"input field {key!r} is null")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def load_bundle(bundle_dir: Path) -> SwarmTask:
    """Load a task bundle: its manifest and, if ``entry_point`` is set, the
    bundle's own :class:`SwarmTask` subclass (else :class:`TemplateSwarmTask`)."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest = TaskManifest.from_bundle(bundle_dir)
    cls: type[SwarmTask] = TemplateSwarmTask
    if manifest.entry_point:
        loaded = load_class(manifest.entry_point, bundle_dir)
        if not (isinstance(loaded, type) and issubclass(loaded, SwarmTask)):
            raise TypeError(
                f"entry_point {manifest.entry_point!r} is not a SwarmTask subclass"
            )
        cls = loaded
    return cls(manifest, bundle_dir)


# ---------------------------------------------------------------------------
# Answer parsing
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n(.*?)```", re.DOTALL)


_NON_FINITE = "NaN and Infinity are not JSON numbers"


class _NonFiniteNumberError(ValueError):
    pass


def _reject_constant(name: str) -> Any:
    raise _NonFiniteNumberError(f"{name} is not valid JSON ({_NON_FINITE})")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # e.g. 1e999
        raise _NonFiniteNumberError(f"{text} overflows to infinity ({_NON_FINITE})")
    return value


def loads_strict(text: str) -> Any:
    """``json.loads`` without Python's extensions: ``NaN``, ``Infinity`` and
    numbers that overflow to infinity raise ``ValueError``."""
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def non_finite_numbers(value: Any, path: str = "$") -> list[str]:
    """Paths of every NaN or infinite float in a decoded value, anywhere in
    it (including properties no schema constrains)."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [path]
    if isinstance(value, dict):
        return [
            p for k, v in value.items() for p in non_finite_numbers(v, f"{path}.{k}")
        ]
    if isinstance(value, list):
        return [
            p
            for i, v in enumerate(value)
            for p in non_finite_numbers(v, f"{path}[{i}]")
        ]
    return []


def extract_json(text: str) -> Any:
    """Parse a JSON value from an agent's answer: the whole text, else the
    last fenced code block that parses, else the outermost ``{...}`` or
    ``[...]`` span.  Strict JSON: ``NaN`` and ``Infinity`` are refused."""
    stripped = text.strip()
    candidates = [stripped, *reversed(_FENCE.findall(text))]
    for open_, close in (("{", "}"), ("[", "]")):
        start, end = stripped.find(open_), stripped.rfind(close)
        if 0 <= start < end:
            candidates.append(stripped[start : end + 1])
    non_finite: _NonFiniteNumberError | None = None
    for candidate in candidates:
        try:
            return loads_strict(candidate)
        except _NonFiniteNumberError as exc:
            non_finite = exc
        except ValueError:
            continue
    if non_finite is not None:
        raise ValueError(str(non_finite))
    raise ValueError("no JSON value found")


# ---------------------------------------------------------------------------
# Minimal JSON Schema validation
# ---------------------------------------------------------------------------

#: Keywords the built-in validator checks.
SUPPORTED_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "anyOf",
        "oneOf",
        "allOf",
        "$ref",
        "$defs",
        "definitions",
    }
)

#: Keywords that carry no validation and are ignored.
ANNOTATION_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$comment",
        "title",
        "description",
        "default",
        "examples",
        "format",
        "deprecated",
        "readOnly",
        "writeOnly",
    }
)

_MAX_ERRORS = 20


def check_schema_supported(schema: Any, where: str = "#", root: Any = None) -> None:
    """Raise ``ValueError`` if *schema* uses keywords the built-in
    validator does not implement (instead of silently ignoring them), or a
    ``$ref`` that does not resolve to a supported schema.  Runs when the
    bundle loads, so a bad schema never fails on each validation."""
    root = schema if root is None else root
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError(f"{where}: a schema must be an object or a boolean")
    unknown = set(schema) - SUPPORTED_KEYWORDS - ANNOTATION_KEYWORDS
    if unknown:
        raise ValueError(
            f"{where}: unsupported JSON Schema keyword(s) {sorted(unknown)}; the "
            f"built-in validator supports {sorted(SUPPORTED_KEYWORDS)}"
        )
    if "$ref" in schema:
        ref = schema["$ref"]
        try:
            if not isinstance(ref, str):
                raise ValueError(f"$ref must be a string, got {ref!r}")
            target = _resolve_ref(root, ref)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        if not isinstance(target, bool) and (
            not isinstance(target, dict)
            or set(target) - SUPPORTED_KEYWORDS - ANNOTATION_KEYWORDS
        ):
            raise ValueError(
                f"{where}: $ref {ref!r} points at something that is not a "
                "supported schema"
            )
    for key in ("properties", "$defs", "definitions"):
        for name, sub in (schema.get(key) or {}).items():
            check_schema_supported(sub, f"{where}/{key}/{name}", root)
    for key in ("items", "additionalProperties"):
        if key in schema:
            if isinstance(schema[key], list):
                raise ValueError(f"{where}/{key}: tuple-form 'items' is not supported")
            check_schema_supported(schema[key], f"{where}/{key}", root)
    for key in ("anyOf", "oneOf", "allOf"):
        for i, sub in enumerate(schema.get(key) or []):
            check_schema_supported(sub, f"{where}/{key}/{i}", root)


def validate_json_schema(instance: Any, schema: Any) -> list[str]:
    """Validate *instance* against *schema*; return error messages (empty
    when valid).  NaN and infinite numbers are errors wherever they occur."""
    errors = [f"{p}: {_NON_FINITE}" for p in non_finite_numbers(instance)]
    _validate(instance, schema, schema, "$", errors)
    return errors[:_MAX_ERRORS]


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_type(value: Any, name: str) -> bool:
    actual = _json_type(value)
    if name == "number":
        return actual in ("integer", "number")
    if name == "integer":
        return actual == "integer" or (actual == "number" and float(value).is_integer())
    return actual == name


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")


def _resolve_ref(root: Any, ref: str) -> Any:
    """Resolve a local ``$ref``: ``#`` followed by an RFC 6901 JSON Pointer
    in URI-fragment form.  The pointer is percent-decoded and split on
    ``/`` keeping empty segments (``#/`` is the ``""`` key); in each token
    ``~1`` becomes ``/``, then ``~0`` becomes ``~``; array indices are
    decimal without leading zeros."""
    if not ref.startswith("#"):
        raise ValueError(f"only local $ref ('#/...') is supported, got {ref!r}")
    pointer = unquote(ref[1:])
    if pointer == "":
        return root
    if not pointer.startswith("/"):
        raise ValueError(
            f"$ref {ref!r} is not a JSON Pointer (local refs start with '#/')"
        )
    node = root
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise ValueError(
                f"$ref {ref!r}: invalid escape in {raw!r} ('~' is written '~0')"
            )
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            if token not in node:
                raise ValueError(f"$ref {ref!r} cannot be resolved: no {token!r}")
            node = node[token]
        elif isinstance(node, list):
            if not _ARRAY_INDEX.fullmatch(token) or int(token) >= len(node):
                raise ValueError(
                    f"$ref {ref!r} cannot be resolved: no index {token!r} in an "
                    f"array of {len(node)}"
                )
            node = node[int(token)]
        else:
            raise ValueError(
                f"$ref {ref!r} cannot be resolved: cannot descend into a "
                f"{_json_type(node)} at {token!r}"
            )
    return node


def _validate(x: Any, s: Any, root: Any, path: str, errors: list[str]) -> None:
    if len(errors) >= _MAX_ERRORS or s is True:
        return
    if s is False:
        errors.append(f"{path}: no value is allowed here")
        return
    if "$ref" in s:
        _validate(x, _resolve_ref(root, s["$ref"]), root, path, errors)
    if "type" in s:
        types = [s["type"]] if isinstance(s["type"], str) else list(s["type"])
        if not any(_is_type(x, t) for t in types):
            errors.append(f"{path}: expected {' or '.join(types)}, got {_json_type(x)}")
            return
    if "enum" in s and not any(_equal(x, e) for e in s["enum"]):
        errors.append(f"{path}: {x!r} is not one of {s['enum']!r}")
    if "const" in s and not _equal(x, s["const"]):
        errors.append(f"{path}: must equal {s['const']!r}")

    if isinstance(x, dict):
        for key in s.get("required", []):
            if key not in x:
                errors.append(f"{path}: missing required property {key!r}")
        props = s.get("properties", {})
        for key, value in x.items():
            if key in props:
                _validate(value, props[key], root, f"{path}.{key}", errors)
            elif "additionalProperties" in s:
                extra = s["additionalProperties"]
                if extra is False:
                    errors.append(f"{path}: unexpected property {key!r}")
                elif isinstance(extra, dict):
                    _validate(value, extra, root, f"{path}.{key}", errors)
    if isinstance(x, list):
        if "minItems" in s and len(x) < s["minItems"]:
            errors.append(f"{path}: needs at least {s['minItems']} items, has {len(x)}")
        if "maxItems" in s and len(x) > s["maxItems"]:
            errors.append(f"{path}: allows at most {s['maxItems']} items, has {len(x)}")
        if isinstance(s.get("items"), (dict, bool)):
            for i, value in enumerate(x):
                _validate(value, s["items"], root, f"{path}[{i}]", errors)
    if isinstance(x, str):
        if "minLength" in s and len(x) < s["minLength"]:
            errors.append(f"{path}: shorter than {s['minLength']} characters")
        if "maxLength" in s and len(x) > s["maxLength"]:
            errors.append(f"{path}: longer than {s['maxLength']} characters")
        if "pattern" in s and re.search(s["pattern"], x) is None:
            errors.append(f"{path}: does not match pattern {s['pattern']!r}")
    if _json_type(x) in ("integer", "number"):
        if "minimum" in s and x < s["minimum"]:
            errors.append(f"{path}: {x} < minimum {s['minimum']}")
        if "maximum" in s and x > s["maximum"]:
            errors.append(f"{path}: {x} > maximum {s['maximum']}")
        if "exclusiveMinimum" in s and x <= s["exclusiveMinimum"]:
            errors.append(f"{path}: {x} <= exclusiveMinimum {s['exclusiveMinimum']}")
        if "exclusiveMaximum" in s and x >= s["exclusiveMaximum"]:
            errors.append(f"{path}: {x} >= exclusiveMaximum {s['exclusiveMaximum']}")

    for sub in s.get("allOf", []):
        _validate(x, sub, root, path, errors)
    if "anyOf" in s and not any(_passes(x, sub, root) for sub in s["anyOf"]):
        errors.append(f"{path}: matches none of anyOf")
    if "oneOf" in s:
        matches = sum(_passes(x, sub, root) for sub in s["oneOf"])
        if matches != 1:
            errors.append(f"{path}: matches {matches} of oneOf (need exactly 1)")


def _passes(x: Any, s: Any, root: Any) -> bool:
    errors: list[str] = []
    _validate(x, s, root, "$", errors)
    return not errors
