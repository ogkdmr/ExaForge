"""Tests for the card-extraction example task.

Loaded through the same ``custom`` task mechanism a user's folder would use.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from exaforge.readers.base import InputItem
from exaforge.tasks import get_task

HERE = Path(__file__).parent


def _task(**params):  # type: ignore[no-untyped-def]
    system_prompt = params.pop("system_prompt", "")
    return get_task(
        {
            "name": "custom",
            "class_path": "task:CardExtractionTask",
            "search_path": str(HERE),
            "system_prompt": system_prompt,
            "params": params,
        }
    )


def _item(text: str = "Sample paper text.") -> InputItem:
    return InputItem(id="test-1", text=text)


@pytest.mark.parametrize("mode", ["model_card", "agent_card", "data_card"])
def test_prepare_messages_structure(mode: str) -> None:
    msgs = _task(mode=mode).prepare_messages(_item())
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "Sample paper text." in msgs[1]["content"]


def test_each_mode_has_its_own_prompt() -> None:
    prompts = {
        m: _task(mode=m).prepare_messages(_item())[1]["content"]
        for m in ("model_card", "agent_card", "data_card")
    }
    assert len(set(prompts.values())) == 3


@pytest.mark.parametrize(
    "mode,sentinel",
    [
        ("model_card", "NO_MODEL_FOUND"),
        ("agent_card", "NO_AGENT_FOUND"),
        ("data_card", "NO_DATASET_FOUND"),
    ],
)
def test_parse_response_detects_negative_sentinel(mode: str, sentinel: str) -> None:
    task = _task(mode=mode)
    assert task.parse_response("A real card.")["card_detected"] is True
    assert task.parse_response(sentinel)["card_detected"] is False
    assert task.parse_response("x")["mode"] == mode


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError):
        _task(mode="unknown_card")


def test_system_prompt_customisable() -> None:
    msgs = _task(system_prompt="Custom system prompt.").prepare_messages(_item())
    assert msgs[0]["content"] == "Custom system prompt."


def test_default_system_prompt_used_when_empty() -> None:
    msgs = _task().prepare_messages(_item())
    assert "bioinformatics" in msgs[0]["content"]
