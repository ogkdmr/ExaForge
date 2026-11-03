"""Tests for the ExaForge task system."""

from __future__ import annotations

import pytest

from exaforge.config import GenerationTaskConfig
from exaforge.readers.base import InputItem
from exaforge.tasks import (
    GenerationTask,
    get_task,
)


def _item(text: str = "Sample paper text.") -> InputItem:
    return InputItem(id="test-1", text=text)


class TestGenerationTask:
    def test_prepare_messages(self) -> None:
        cfg = GenerationTaskConfig(system_prompt="Be helpful.")
        task = GenerationTask(cfg)
        msgs = task.prepare_messages(_item("Hello"))
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be helpful."
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Hello"

    def test_parse_response(self) -> None:
        cfg = GenerationTaskConfig()
        task = GenerationTask(cfg)
        result = task.parse_response("Generated text here.")
        assert result["generated_text"] == "Generated text here."


class TestTaskRegistry:
    def test_get_generation_task(self) -> None:
        task = get_task({"name": "generation"})
        assert isinstance(task, GenerationTask)

    def test_get_task_from_config(self) -> None:
        cfg = GenerationTaskConfig(max_tokens=100)
        task = get_task(cfg)
        assert isinstance(task, GenerationTask)

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task"):
            get_task({"name": "summarize"})
