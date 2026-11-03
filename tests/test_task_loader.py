"""Tests for loading user-provided (custom) tasks from a folder."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from exaforge.config import CustomTaskConfig, ExaForgeConfig
from exaforge.readers.base import InputItem
from exaforge.tasks import get_task, load_task_class
from exaforge.tasks.base import BaseTask

_TASK_SRC = '''
from exaforge.tasks.base import BaseTask


class EchoTask(BaseTask):
    def __init__(self, config):
        self.config = config
        self.suffix = config.params.get("suffix", "")

    def prepare_messages(self, item):
        return [{"role": "user", "content": item.text + self.suffix}]

    def parse_response(self, raw):
        return {"echo": raw}
'''


def _bundle(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir()
    (d / "task.py").write_text(_TASK_SRC)
    return d


class TestLoadTaskClass:
    def test_loads_from_folder(self, tmp_dir: Path) -> None:
        d = _bundle(tmp_dir, "a")
        cls = load_task_class("task:EchoTask", d)
        assert issubclass(cls, BaseTask)
        assert cls.__name__ == "EchoTask"

    def test_same_filename_in_two_folders_does_not_collide(
        self, tmp_dir: Path
    ) -> None:
        a = load_task_class("task:EchoTask", _bundle(tmp_dir, "a"))
        b = load_task_class("task:EchoTask", _bundle(tmp_dir, "b"))
        assert a is not b

    def test_repeated_load_is_cached(self, tmp_dir: Path) -> None:
        d = _bundle(tmp_dir, "a")
        assert load_task_class("task:EchoTask", d) is load_task_class(
            "task:EchoTask", d
        )

    @pytest.mark.parametrize("bad", ["task", ":EchoTask", "task:"])
    def test_bad_class_path(self, bad: str, tmp_dir: Path) -> None:
        with pytest.raises(ValueError, match="module:ClassName"):
            load_task_class(bad, tmp_dir)

    def test_missing_module(self, tmp_dir: Path) -> None:
        with pytest.raises(FileNotFoundError, match="nope"):
            load_task_class("nope:X", tmp_dir)

    def test_missing_class(self, tmp_dir: Path) -> None:
        d = _bundle(tmp_dir, "a")
        with pytest.raises(ImportError, match="no class"):
            load_task_class("task:Missing", d)

    def test_not_a_task_subclass(self, tmp_dir: Path) -> None:
        d = tmp_dir / "c"
        d.mkdir()
        (d / "task.py").write_text("class NotATask:\n    pass\n")
        with pytest.raises(TypeError, match="BaseTask"):
            load_task_class("task:NotATask", d)


class TestCustomTaskViaRegistry:
    def test_get_task_custom_dict(self, tmp_dir: Path) -> None:
        d = _bundle(tmp_dir, "a")
        task = get_task(
            {
                "name": "custom",
                "class_path": "task:EchoTask",
                "search_path": str(d),
                "params": {"suffix": "!"},
            }
        )
        msgs = task.prepare_messages(InputItem(id="1", text="hi"))
        assert msgs[0]["content"] == "hi!"
        assert task.parse_response("x") == {"echo": "x"}

    def test_custom_task_in_full_config(self, tmp_dir: Path) -> None:
        d = _bundle(tmp_dir, "a")
        data = {
            "task": {
                "name": "custom",
                "class_path": "task:EchoTask",
                "search_path": str(d),
                "max_tokens": 123,
            },
            "reader": {"name": "text_directory", "input_dir": str(tmp_dir)},
        }
        p = tmp_dir / "cfg.yaml"
        p.write_text(yaml.dump(data))
        cfg = ExaForgeConfig.from_yaml(p)
        assert isinstance(cfg.task, CustomTaskConfig)
        assert cfg.task.max_tokens == 123
        assert get_task(cfg.task).parse_response("y") == {"echo": "y"}
