"""The toy_echo example bundle loads, renders and checks answers."""

import json
from pathlib import Path

from exaforge.swarm.task import TemplateSwarmTask, check_schema_supported, load_bundle

HERE = Path(__file__).parent


def test_bundle_renders_and_validates() -> None:
    task = load_bundle(HERE)
    assert isinstance(task, TemplateSwarmTask) and type(task).__name__ == "ToyEchoTask"
    item = {"id": "toy-001", "word": "aurora"}
    prompt = task.render_prompt(item)
    assert "printf '%s' 'aurora' | rev" in prompt and '{"id": "toy-001"' in prompt
    good = {"id": "toy-001", "word": "aurora", "reversed": "arorua", "length": 6}
    assert task.validate_result(json.dumps(good), item).ok
    wrong = task.validate_result(json.dumps({**good, "reversed": "aurora"}), item)
    assert not wrong.ok and "expected 'arorua'" in wrong.errors[0]
    assert not task.validate_result('{"id": "toy-001"}', item).ok  # schema


def test_schema_uses_supported_keywords_only() -> None:
    check_schema_supported(json.loads((HERE / "schema.json").read_text()))


def test_items_render() -> None:
    task = load_bundle(HERE)
    lines = (HERE / "items.jsonl").read_text().splitlines()
    for line in lines:
        assert "Word: " in task.render_prompt(json.loads(line))
    assert len(lines) == 8
