# Writing a task

A *task* is the workload-specific part of an ExaForge run: how one input item becomes a prompt, and how the model's answer becomes an output record. Everything else (endpoints, concurrency, retries, checkpointing, output) is shared machinery. You do not edit ExaForge to add a task: you bring a folder.

> Status: this page documents the task interface that exists today (the `custom` task type, used by `exaforge run`). A manifest-based task *bundle* for the agent-swarm launcher (prompt template, JSON Schema, tools and resource settings declared in a `task.yaml`) is planned; see `plans/swarm.md`. The folder layout below is designed to grow into it.

## A task folder

```
my_task/
  task.py            # your BaseTask subclass
  configs/run.yaml   # an ExaForge config that points at it
  test_my_task.py    # optional tests (pytest)
  prompts/, data/    # anything else your task needs
```

## 1. Implement `BaseTask`

```python
from typing import Any
from pydantic import BaseModel
from exaforge.config import CustomTaskConfig
from exaforge.readers.base import InputItem
from exaforge.tasks.base import BaseTask


class MyParams(BaseModel):          # validates the `params:` block of your YAML
    style: str = "terse"


class MyTask(BaseTask):
    def __init__(self, config: CustomTaskConfig) -> None:
        self.config = MyParams(**config.params)
        self.system_prompt = config.system_prompt or "You are helpful."

    def prepare_messages(self, item: InputItem) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"({self.config.style}) {item.text}"},
        ]

    def parse_response(self, raw: str) -> dict[str, Any]:
        return {"answer": raw.strip()}
```

Optional hooks on `BaseTask`:
- `extract_item_metadata(item)`: copy fields from the input record into the output.
- `build_records(item, response_text, parsed)`: fan one response out into several output records.
- Raise `ItemSkipped(reason, skip_type)` from `prepare_messages` to skip an item (for example too long); skipped items are written to `<skip_type>.jsonl` and counted.

`parse_response` and `build_records` receive the answer only (`message.content`). If the server also returns the model's reasoning or token usage, ExaForge adds them as `reasoning` and `usage` to the first record you build from that response, so your task does not need to handle them. A metadata key of the same name from your task takes precedence.

## 2. Point a config at it

```yaml
task:
    name: custom
    class_path: task:MyTask          # <module file name without .py>:<ClassName>
    search_path: my_task             # folder containing task.py (relative to the working directory)
    system_prompt: "You are helpful."
    temperature: 0.3
    max_tokens: 1000
    params:                          # passed to your task untouched
        style: terse

reader: { name: jsonl, input_dir: /path/to/data, text_field: text, id_field: id }
writer: { name: jsonl, output_dir: out }
```

`temperature`, `max_tokens` and `top_p` are used by the orchestrator for every request. `params` is yours.

Notes:
- The module is loaded under a unique name, so two task folders may both call their file `task.py`.
- The folder is put on `sys.path`, so `task.py` can import sibling modules.
- Run from the directory that `search_path` is relative to (the repo root for the shipped examples).

## 3. Test it the way users will run it

Load it through the same mechanism as the CLI:

```python
from exaforge.tasks import get_task

task = get_task({"name": "custom", "class_path": "task:MyTask",
                 "search_path": "my_task", "params": {"style": "terse"}})
```

Test files next to a task (under `examples/`) are collected by `pytest`; give each a unique file name.

## Worked examples
- `examples/card_extraction/`: structured extraction from papers (three prompt modes).
- `examples/qa_generation/`: fan-out task that skips too-short/too-long inputs and emits many records per item.
- `examples/pdb_cds_miner/`: prompt, data and evaluation set for an agentic workload (skeleton; the agent-swarm task format is in progress).

## Rules for task authors (and for ExaForge itself)
Nothing under `src/exaforge/` may depend on a specific workload. If you find yourself wanting to edit ExaForge to support your task, that is a gap in the task interface: open an issue.
