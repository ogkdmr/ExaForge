"""AgentRunner with a fake harness: concurrency, budgets, retries, process
cleanup, quarantine, resume, and KV admission."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from exaforge.swarm.harness import (
    ClaudeCodeAdapter,
    CodexAdapter,
    HarnessAdapter,
    HermesAdapter,
    OpenClaudeAdapter,
    PiAdapter,
)
from exaforge.swarm.harness.base import AGENT_CWD
from exaforge.swarm.harness.streams import (
    RUNNER_DIR,
    STDERR_FILE,
    STDOUT_FILE,
    capture_file,
)
from exaforge.swarm.runner import (
    MARKER_ENV,
    AgentRunner,
    BadLine,
    RunnerConfig,
    item_key,
    jsonl_line,
    load_done_ids,
    read_items,
    stderr_ends,
)
from exaforge.swarm.scheduler import KVCapacity, Scheduler, SwarmEndpoint
from exaforge.swarm.task import load_bundle
from tests.swarm.helpers import (
    echo_item,
    is_alive,
    marked_processes,
    read_jsonl,
    wait_until,
    write_echo_bundle,
)

ENDPOINT = "http://node1.hsn.example:8000"
ALL_ADAPTERS = [
    OpenClaudeAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    PiAdapter,
    HermesAdapter,
]


def make_runner(
    tmp_path: Path,
    bundle: Path,
    harness: HarnessAdapter,
    endpoints: list[SwarmEndpoint] | None = None,
    **config: Any,
) -> AgentRunner:
    settings = {"concurrency": 4, "timeout_s": 30.0, "kill_grace_s": 0.3, **config}
    return AgentRunner(
        load_bundle(bundle),
        harness,
        Scheduler(endpoints or [SwarmEndpoint(ENDPOINT, "toy-model")]),
        tmp_path / "out",
        config=RunnerConfig(**settings),
        workdir_root=tmp_path / "work",
    )


def outputs(runner: AgentRunner) -> tuple[list[dict], list[dict]]:
    return (
        read_jsonl(runner.out_dir / "results.jsonl"),
        read_jsonl(runner.out_dir / "quarantine.jsonl"),
    )


def max_overlap(log: Path) -> int:
    events = []
    for line in log.read_text().splitlines():
        kind, ts, _ = line.split()
        events.append((float(ts), 1 if kind == "start" else -1))
    running = peak = 0
    for _, delta in sorted(events):
        running += delta
        peak = max(peak, running)
    return peak


def pids_left_by_fake(runner: AgentRunner) -> list[int]:
    pids = []
    for path in runner.work_root.rglob("fake_pids.txt"):
        pids += [int(p) for p in path.read_text().split()]
    return pids


async def test_end_to_end(tmp_path: Path, echo_bundle: Path, fake_harness: str) -> None:
    runner = make_runner(tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness))
    summary = await runner.run([echo_item(f"i{n}") for n in range(5)])
    results, quarantine = outputs(runner)
    assert quarantine == []
    assert sorted(r["id"] for r in results) == [f"i{n}" for n in range(5)]
    first = next(r for r in results if r["id"] == "i0")
    assert first["status"] == "ok" and first["result"] == {"echo": "w-i0"}
    assert first["endpoint"] == ENDPOINT and first["model"] == "toy-model"
    assert first["harness"] == "openclaude" and first["attempts"] == 1
    assert first["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 34,
        "total_tokens": 1234,
    }
    assert (
        first["num_turns"] == 2
        and first["harness_meta"]["session_id"] == "fake-session"
    )
    assert summary["status_counts"] == {"ok": 5} and summary["attempts"] == 5
    assert (
        json.loads((runner.out_dir / "summary.json").read_text())["run_id"]
        == runner.run_id
    )
    assert summary["task_time_s"]["p95"] is not None
    assert not runner.work_root.exists()  # workdirs cleaned up
    assert marked_processes(runner.run_id) == []


async def test_concurrency_is_bounded_by_k(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = tmp_path / "fake.log"
    monkeypatch.setenv("FAKE_HARNESS_LOG", str(log))
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        concurrency=3,
        env_passthrough=("FAKE_HARNESS_LOG",),
    )
    start = time.monotonic()
    summary = await runner.run(
        [echo_item(f"i{n}", mode="sleep", sleep=0.5) for n in range(9)]
    )
    elapsed = time.monotonic() - start
    assert summary["status_counts"] == {"ok": 9}
    assert max_overlap(log) == 3
    assert 1.5 <= elapsed < 4.5  # three waves of 0.5 s, not nine


async def test_timeout_kills_the_process_tree_and_retries(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        timeout_s=1.0,
        max_retries=1,
        keep_workdirs=True,
    )
    start = time.monotonic()
    summary = await runner.run([echo_item("stuck", mode="hang"), echo_item("fine")])
    assert time.monotonic() - start < 10
    results, quarantine = outputs(runner)
    assert [r["id"] for r in results] == ["fine"]
    (record,) = quarantine
    assert record["status"] == "timeout" and record["attempts"] == 2
    assert [a["status"] for a in record["attempt_log"]] == ["timeout", "timeout"]
    assert all(0.9 < a["duration_s"] < 5 for a in record["attempt_log"])
    assert "wall-clock budget" in record["reason"]
    pids = pids_left_by_fake(runner)
    assert len(pids) == 4  # a same-group child and a setsid child per attempt
    assert wait_until(lambda: not any(is_alive(p) for p in pids))
    assert marked_processes(runner.run_id) == []
    assert summary["status_counts"] == {"timeout": 1, "ok": 1}


async def test_cancel_kills_every_agent(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        concurrency=2,
        keep_workdirs=True,
    )
    run = asyncio.create_task(
        runner.run([echo_item(f"h{n}", mode="hang") for n in range(3)])
    )
    for _ in range(200):
        await asyncio.sleep(0.05)
        if len(pids_left_by_fake(runner)) == 4:
            break
    assert len(marked_processes(runner.run_id)) >= 4  # 2 fakes + their children
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    pids = pids_left_by_fake(runner)
    assert wait_until(lambda: not any(is_alive(p) for p in pids))
    assert marked_processes(runner.run_id) == []
    results, quarantine = outputs(runner)
    assert results == [] and quarantine == []  # unfinished items are redone on resume
    summary = json.loads((runner.out_dir / "summary.json").read_text())
    assert summary["interrupted"] is True


async def test_hermes_without_a_final_answer_is_retried(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    """Seen with Ergo: Hermes's last turn was reasoning only, so stdout held
    the reasoning box and no answer, and Hermes exited 0. That is a failed
    attempt, retried, not an answer to validate (which would be final)."""
    runner = make_runner(
        tmp_path, echo_bundle, HermesAdapter(fake_harness), max_retries=1
    )
    await runner.run([echo_item("r1", mode="reasoning_only")])
    results, quarantined = outputs(runner)
    assert results == []
    (record,) = quarantined
    assert record["status"] == "failed" and record["attempts"] == 2, record
    assert "no final answer" in record["reason"]


async def test_workdirs_are_private(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    """Workdirs hold prompts, outputs and (for Hermes) a file with the
    agent's environment: the run's root and every attempt directory are
    the owner's only, whatever the umask."""
    old_umask = os.umask(0o022)
    try:
        runner = make_runner(
            tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), keep_workdirs=True
        )
        await runner.run([echo_item("p1")])
    finally:
        os.umask(old_umask)
    (result,), _ = outputs(runner)
    workdir = Path(result["attempt_log"][0]["workdir"])
    assert stat.S_IMODE(runner.work_root.stat().st_mode) == 0o700
    assert stat.S_IMODE(workdir.stat().st_mode) == 0o700


async def test_leftovers_of_a_finished_agent_are_killed(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), keep_workdirs=True
    )
    await runner.run([echo_item("o1", mode="orphan")])
    results, _ = outputs(runner)
    assert results[0]["status"] == "ok"
    pids = pids_left_by_fake(runner)
    assert len(pids) == 2
    assert wait_until(lambda: not any(is_alive(p) for p in pids))


async def test_flaky_harness_succeeds_on_retry(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_HARNESS_STATE", str(tmp_path))
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        max_retries=2,
        env_passthrough=("FAKE_HARNESS_STATE",),
    )
    await runner.run([echo_item("f1", mode="flaky")])
    (record,), quarantine = outputs(runner)
    assert quarantine == []
    assert record["status"] == "ok" and record["attempts"] == 2
    assert [a["status"] for a in record["attempt_log"]] == ["failed", "ok"]
    failed, ok = record["attempt_log"]
    assert failed["returncode"] == 4
    # The crash a retry got past stays on record (issue #29), the success
    # carries no stderr.
    assert failed["stderr_head"] == ""
    assert failed["stderr_tail"] == "fake harness: first call fails\n"
    assert failed["stderr_bytes"] == len(failed["stderr_tail"])
    assert not [key for key in ok if key.startswith("stderr")]


async def test_stderr_head_and_tail_are_kept(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    """Issue #29: a crashing Codex wrote its first panic's message first and
    a second panic's backtrace last, and only the tail was kept. Each failed
    attempt keeps its stderr's first and last 4 KiB in ``attempt_log``, and
    a quarantine record the last attempt's first and last 16 KiB, with the
    size."""
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), max_retries=1
    )
    await runner.run([echo_item("x", mode="crash", extra="FAKE_STDERR=100000")])
    _, (record,) = outputs(runner)
    assert record["stderr_bytes"] > 100_000
    attempts = record["attempt_log"]
    assert len(attempts) == 2
    for kept, limit in [(record, 16 << 10), *((a, 4 << 10) for a in attempts)]:
        assert kept["stderr_head"].startswith("fake harness: first panic\n")
        assert kept["stderr_tail"].endswith("\nfake harness: simulated crash\n")
        assert len(kept["stderr_head"]) == len(kept["stderr_tail"]) == limit
        assert kept["stderr_bytes"] == record["stderr_bytes"]


def test_stderr_ends(tmp_path: Path) -> None:
    """Head and tail never overlap: together they are the whole file unless
    it is longer than both."""
    path = tmp_path / "stderr.txt"
    assert stderr_ends(path, 4) == {
        "stderr_head": "",
        "stderr_tail": "",
        "stderr_bytes": 0,
    }
    for text, head, tail in [
        ("abc", "", "abc"),
        ("abcd", "", "abcd"),
        ("abcdef", "ab", "cdef"),
        ("abcdefgh", "abcd", "efgh"),
        ("abcdefghij", "abcd", "ghij"),  # "ef" is left out
    ]:
        path.write_text(text)
        assert stderr_ends(path, 4) == {
            "stderr_head": head,
            "stderr_tail": tail,
            "stderr_bytes": len(text),
        }
    path.write_bytes("é".encode() * 3)  # a cut inside a character is replaced
    ends = stderr_ends(path, 3)
    assert ends["stderr_head"] == "é\ufffd" and ends["stderr_tail"] == "\ufffdé"


@pytest.mark.parametrize(
    "mode, status, attempts, evidence",
    [
        ("crash", "failed", 2, ("stderr_tail", "simulated crash")),
        ("malformed", "malformed", 2, ("stdout", "this is {not json")),
        ("is_error", "failed", 2, ("reason", "API Error: 500")),
        ("invalid", "invalid", 1, ("errors", "unexpected property 'unexpected'")),
    ],
)
async def test_failures_are_quarantined_never_dropped(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    mode: str,
    status: str,
    attempts: int,
    evidence: tuple[str, str],
) -> None:
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), max_retries=1
    )
    summary = await runner.run([echo_item("x", mode=mode)])
    results, (record,) = outputs(runner)
    assert results == []
    assert record["id"] == "x" and record["status"] == status
    assert record["attempts"] == attempts and len(record["attempt_log"]) == attempts
    field, text = evidence
    assert text in str(record[field])
    assert summary["status_counts"] == {status: 1}


async def test_invalid_answer_keeps_what_was_parsed(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness))
    await runner.run([echo_item("x", mode="invalid")])
    _, (record,) = outputs(runner)
    assert record["parsed"] == {"unexpected": True}
    assert record["answer"] == '{"unexpected": true}'


@pytest.mark.parametrize(
    "adapter",
    [OpenClaudeAdapter, ClaudeCodeAdapter, CodexAdapter, PiAdapter, HermesAdapter],
)
async def test_token_budget(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, adapter: type
) -> None:
    """Each adapter's usage reaches the budget check (Hermes's from the
    fake's state.db, whose sessions table has the columns Hermes's has)."""
    runner = make_runner(
        tmp_path,
        echo_bundle,
        adapter(fake_harness),
        max_tokens=10_000,
        max_retries=2,
    )
    await runner.run([echo_item("big", mode="big_usage"), echo_item("small")])
    results, (record,) = outputs(runner)
    assert [r["id"] for r in results] == ["small"]
    assert (
        record["status"] == "budget_exceeded" and record["attempts"] == 1
    )  # not retried
    assert "1100000 tokens (budget 10000)" in record["reason"]
    assert record["answer"] == '{"echo": "w-big"}'  # the answer is kept


async def test_resume_skips_finished_items(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    harness = OpenClaudeAdapter(fake_harness)
    first = make_runner(tmp_path, echo_bundle, harness)
    await first.run([echo_item("a"), echo_item("b"), echo_item("bad", mode="invalid")])
    second = make_runner(tmp_path, echo_bundle, harness)
    summary = await second.run(
        [echo_item("a"), echo_item("b"), echo_item("bad"), echo_item("c")]
    )
    assert summary["skipped"] == {"already_done": 2}
    assert summary["status_counts"] == {"ok": 2}  # "bad" (now fine) and "c"
    results, quarantine = outputs(second)
    assert sorted(r["id"] for r in results) == ["a", "b", "bad", "c"]
    assert [q["id"] for q in quarantine] == ["bad"]  # the history stays
    assert load_done_ids(second.out_dir / "results.jsonl") == {"a", "b", "bad", "c"}


def parse_every_line(path: Path) -> list[dict]:
    """Strict JSONL read: every line must be a JSON object."""
    return [json.loads(line) for line in path.read_text().split("\n") if line]


@pytest.mark.parametrize("name", ["results.jsonl", "quarantine.jsonl"])
async def test_torn_fragment_is_archived_not_kept(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, name: str
) -> None:
    """Review #4793026435: after a crash mid-write, the torn fragment must not
    stay in the file as a malformed record."""
    out = tmp_path / "out"
    out.mkdir()
    kept = json.dumps(
        {"id": "a", "status": "ok" if name == "results.jsonl" else "failed"}
    )
    fragment = '{"id": "b", "sta'
    (out / name).write_text(kept + "\n" + fragment)
    runner = make_runner(tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness))
    await runner.run([echo_item("a"), echo_item("b"), echo_item("c", mode="invalid")])
    records = parse_every_line(out / name)  # a strict reader no longer fails
    assert records[0] == json.loads(kept)
    (sidecar,) = out.glob(f"{name}.torn.*")
    assert sidecar.read_text() == fragment  # archived, not dropped
    assert not list(out.glob("*.torn.*.tmp"))


def test_repair_jsonl_tail_edge_cases(tmp_path: Path) -> None:
    from exaforge.swarm.runner import repair_jsonl_tail

    path = tmp_path / "r.jsonl"
    assert repair_jsonl_tail(path) is None  # missing
    path.write_bytes(b"")
    assert repair_jsonl_tail(path) is None and path.read_bytes() == b""
    path.write_bytes(b'{"a": 1}\n')
    assert repair_jsonl_tail(path) is None and path.read_bytes() == b'{"a": 1}\n'

    cases = {
        b'{"id": "x", "st': b"",  # fragment only: the file becomes empty
        b'{"a": 1}\n42': b'{"a": 1}\n',  # JSON, but not a record
        b'{"a": 1}\n{"s": "\xc3': b'{"a": 1}\n',  # cut mid UTF-8 character
        b'{"a": 1}\n' + b'{"big": "' + b"y" * 200_000: b'{"a": 1}\n',  # > one chunk
    }
    for content, remains in cases.items():
        path.write_bytes(content)
        for old in tmp_path.glob("r.jsonl.torn.*"):
            old.unlink()
        sidecar = repair_jsonl_tail(path)
        assert sidecar is not None and path.read_bytes() == remains
        assert sidecar.read_bytes() == content[len(remains) :]

    big = b'{"long": "' + b"z" * 200_000 + b'"}'
    path.write_bytes(b'{"a": 1}\n' + big)  # complete, only the newline is missing
    assert repair_jsonl_tail(path) is None
    assert path.read_bytes() == b'{"a": 1}\n' + big + b"\n"


async def test_complete_record_without_newline_is_kept(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.jsonl").write_text(json.dumps({"id": "a", "status": "ok"}))
    runner = make_runner(tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness))
    summary = await runner.run([echo_item("a"), echo_item("b")])
    assert summary["skipped"] == {"already_done": 1}
    assert [r["id"] for r in parse_every_line(out / "results.jsonl")] == ["a", "b"]
    assert not list(out.glob("*.torn.*"))


async def test_bad_input_duplicates_and_render_errors(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness))
    items: list[Any] = [
        echo_item("a"),
        BadLine(2, "{oops", "not JSON"),
        {"word": "no id"},
        echo_item("a"),
        {"id": "missing-fields"},
    ]
    summary = await runner.run(items)
    results, quarantine = outputs(runner)
    assert [r["id"] for r in results] == ["a"]
    assert summary["skipped"] == {"bad_input": 2, "duplicate_id": 1}
    statuses = sorted((q["id"] or "", q["status"]) for q in quarantine)
    assert statuses == [
        ("", "bad_input"),
        ("", "bad_input"),
        ("missing-fields", "render_error"),
    ]


async def test_limit(tmp_path: Path, echo_bundle: Path, fake_harness: str) -> None:
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), limit=2
    )
    summary = await runner.run([echo_item(f"i{n}") for n in range(5)])
    assert summary["items_to_do"] == 2 and summary["status_counts"] == {"ok": 2}


async def test_kv_admission_bounds_concurrency(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = tmp_path / "fake.log"
    monkeypatch.setenv("FAKE_HARNESS_LOG", str(log))
    capacity = KVCapacity(
        kv_pool_bytes=2 * 4096,
        kv_bytes_per_token=1,
        max_context_tokens=4096,
        safety_factor=1.0,
    )
    endpoint = SwarmEndpoint(ENDPOINT, "toy-model", capacity=capacity)
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        endpoints=[endpoint],
        concurrency=6,
        env_passthrough=("FAKE_HARNESS_LOG",),
    )
    summary = await runner.run(
        [echo_item(f"i{n}", mode="sleep", sleep=0.3) for n in range(6)]
    )
    assert summary["status_counts"] == {"ok": 6}
    assert max_overlap(log) == 2  # the KV budget, not K, is the limit
    (stats,) = summary["scheduler"]["endpoints"]
    assert stats["peak_active"] == 2 and stats["peak_reserved_fraction"] == 1.0


async def test_admission_error_when_nothing_fits(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    capacity = KVCapacity(
        kv_pool_bytes=1000,
        kv_bytes_per_token=1,
        max_context_tokens=4096,
        safety_factor=1.0,
    )
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        endpoints=[SwarmEndpoint(ENDPOINT, "m", capacity=capacity)],
        expected_context_tokens=2000,
    )
    await runner.run([echo_item("a")])
    _, (record,) = outputs(runner)
    assert record["status"] == "admission_error" and record["attempts"] == 0


async def test_codex_output_through_the_runner(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    runner = make_runner(tmp_path, echo_bundle, CodexAdapter(fake_harness))
    await runner.run([echo_item("c1")])
    (record,), quarantine = outputs(runner)
    assert quarantine == []
    assert record["result"] == {"echo": "w-c1"} and record["harness"] == "codex"
    assert record["usage"]["total_tokens"] == 1234


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
async def test_the_agent_cannot_clobber_the_capture(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, adapter: type
) -> None:
    """Issue #28: the agent's cwd was the attempt's workdir, where the runner
    captured stdout.txt and stderr.txt and the adapters kept their files.
    An agent that cleared its cwd and wrote its own stdout.txt and
    stderr.txt there left the runner nothing of the harness's output: every
    attempt ended malformed.  Its own files are left alone too."""
    runner = make_runner(
        tmp_path, echo_bundle, adapter(fake_harness), max_retries=0, keep_workdirs=True
    )
    await runner.run([echo_item("c1", mode="clobber")])
    results, quarantine = outputs(runner)
    assert quarantine == [], quarantine[0]["reason"] if quarantine else None
    (record,) = results
    assert record["result"] == {"echo": "w-c1"}
    assert record["usage"]["total_tokens"] == 1234  # the accounting is intact
    workdir = Path(record["attempt_log"][0]["workdir"])
    cwd = workdir / AGENT_CWD
    assert sorted(p.name for p in cwd.iterdir()) == ["stderr.txt", "stdout.txt"]
    assert (cwd / "stdout.txt").read_text() == "the agent's own stdout.txt\n"
    assert "the agent's own" not in capture_file(workdir).read_text()


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
async def test_line_separators_in_the_answer(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, adapter: type
) -> None:
    """Issue #28: the CLIs write non-ASCII raw in their JSON, so an answer
    can carry U+0085, U+2028 and U+2029, which str.splitlines() takes for
    line breaks.  Claude-style output (OpenClaude, Claude Code) was then
    unparseable, and every attempt ended malformed."""
    runner = make_runner(tmp_path, echo_bundle, adapter(fake_harness), max_retries=0)
    await runner.run([echo_item("s1", mode="separators")])
    results, quarantine = outputs(runner)
    assert quarantine == [], quarantine[0]["reason"] if quarantine else None
    word = "w-s1"
    expected = word + "".join(sep + word for sep in "\x85\u2028\u2029")
    assert results[0]["result"] == {"echo": expected}
    # Review of #31: one record, one line, also to str.splitlines().
    text = (runner.out_dir / "results.jsonl").read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1


def test_jsonl_lines_escape_unicode_line_breaks() -> None:
    """Review of #31: the runner wrote U+0085, U+2028 and U+2029 raw, valid
    inside JSON strings but line breaks to str.splitlines(), so readers that
    split that way (exaforge merge did) cut the record into fragments."""
    record = {
        "answer": "a\x85b\u2028c\u2029d",
        "key\u2028": ["\u2029"],
        "other": "caf\u00e9 \U0001f9ea",
    }
    line = jsonl_line(record)
    assert line.endswith("\n") and len(line.splitlines()) == 1
    assert not set("\x85\u2028\u2029") & set(line)
    assert json.loads(line) == record
    assert "caf\u00e9 \U0001f9ea" in line  # the rest stays readable


async def test_quarantine_lines_escape_unicode_line_breaks(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    """A quarantined record also carries the raw stdout tail and the answer:
    one line to str.splitlines() too, and the same record once decoded."""
    runner = make_runner(
        tmp_path,
        echo_bundle,
        OpenClaudeAdapter(fake_harness),
        max_tokens=1000,  # the fake reports 1234
    )
    await runner.run([echo_item("q1", mode="separators")])
    text = (runner.out_dir / "quarantine.jsonl").read_text(encoding="utf-8")
    (line,) = text.splitlines()
    record = json.loads(line)
    assert record["status"] == "budget_exceeded"
    word = "w-q1"
    separated = word + "".join(sep + word for sep in "\x85\u2028\u2029")
    assert json.loads(record["answer"]) == {"echo": separated}
    assert separated in record["stdout"]  # the harness's own JSON, raw


SECRETS = {
    "HF_TOKEN": "hf_secret_value",
    "GH_TOKEN": "ghp_secret_value",
    "AWS_SECRET_ACCESS_KEY": "aws_secret_value",
    "MY_SERVICE_API_KEY": "service_secret_value",
    "ANTHROPIC_AUTH_TOKEN": "anthropic_secret_value",
    "OPENAI_API_KEY": "openai_secret_value",
}


def seen_by_fake(record: dict) -> dict:
    """What the fake recorded at its start, in its cwd (the agent's)."""
    workdir = Path(record["attempt_log"][0]["workdir"])
    return json.loads((workdir / AGENT_CWD / "fake_invocation.json").read_text())


@pytest.mark.parametrize(
    "adapter", [OpenClaudeAdapter, ClaudeCodeAdapter, CodexAdapter]
)
async def test_secrets_in_the_runner_env_do_not_reach_the_harness(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
    adapter: type[HarnessAdapter],
) -> None:
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("NCBI_API_KEY", "wanted-by-the-task")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    runner = make_runner(
        tmp_path,
        echo_bundle,
        adapter(fake_harness),
        keep_workdirs=True,
        env_passthrough=("NCBI_API_KEY",),
    )
    await runner.run([echo_item("e1")])
    (record,), _ = outputs(runner)
    assert record["status"] == "ok"
    env = seen_by_fake(record)["env"]
    for name, value in SECRETS.items():
        assert value not in env.values(), name
    assert "HF_TOKEN" not in env and "GH_TOKEN" not in env
    assert env["NCBI_API_KEY"] == "wanted-by-the-task"  # passed through by name
    assert env["LC_ALL"] == "C.UTF-8" and env["PATH"]
    assert env["HOME"].startswith(str(runner.work_root))  # isolated


async def test_the_process_sees_the_adapter_env(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "real-secret")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("CLAUDECODE", "1")
    runner = make_runner(
        tmp_path, echo_bundle, ClaudeCodeAdapter(fake_harness), keep_workdirs=True
    )
    await runner.run([echo_item("e1")])
    (record,), _ = outputs(runner)
    assert record["status"] == "ok"
    workdir = Path(record["attempt_log"][0]["workdir"])
    seen = seen_by_fake(record)
    env = seen["env"]
    assert (
        env["ANTHROPIC_BASE_URL"] == ENDPOINT and env["ANTHROPIC_MODEL"] == "toy-model"
    )
    assert "ANTHROPIC_AUTH_TOKEN" not in env and "CLAUDECODE" not in env
    assert env["HOME"] == str(workdir / "home")
    assert env[MARKER_ENV] == f"{runner.run_id}/{item_key('e1')}/1"
    assert "node1.hsn.example" in env["no_proxy"].split(",")
    assert seen["cwd"] == str(workdir / AGENT_CWD)
    assert "ECHO=w-e1" in seen["prompt"]  # delivered on stdin
    assert seen["argv"][-2:] == ["--tools", "Bash"]


@pytest.mark.parametrize("adapter", ALL_ADAPTERS)
async def test_the_agent_starts_in_an_empty_cwd_of_its_own(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, adapter: type
) -> None:
    """The harness starts in the attempt's work/, empty: the runner's capture
    and every file the adapter hands the harness (prompt, HOME, its config
    directory, output files) lie beside it in the workdir, out of reach of
    what the agent writes or deletes in its cwd."""
    runner = make_runner(
        tmp_path, echo_bundle, adapter(fake_harness), keep_workdirs=True
    )
    await runner.run([echo_item("e1")])
    (record,), _ = outputs(runner)
    assert record["status"] == "ok"
    workdir = Path(record["attempt_log"][0]["workdir"])
    seen = seen_by_fake(record)
    assert seen["cwd"] == str(workdir / AGENT_CWD) and seen["cwd_entries"] == []
    assert capture_file(workdir, STDOUT_FILE).stat().st_size > 0
    assert capture_file(workdir, STDERR_FILE).is_file()
    handed = [
        v
        for v in (*seen["env"].values(), *seen["argv"])
        if Path(v).is_absolute() and Path(v).is_relative_to(workdir)
    ]
    assert seen["env"]["HOME"] in handed  # the check below sees the paths
    cwd = workdir / AGENT_CWD  # itself handed as PWD, by the fake's /bin/sh
    inside = [v for v in handed if Path(v).is_relative_to(cwd) and Path(v) != cwd]
    assert inside == []


async def test_bundle_and_run_passthrough_are_merged(
    tmp_path: Path, fake_harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = write_echo_bundle(
        tmp_path,
        agent={"tools": ["Bash"], "timeout_s": 30, "env_passthrough": ["FROM_BUNDLE"]},
    )
    monkeypatch.setenv("FROM_BUNDLE", "1")
    monkeypatch.setenv("FROM_RUN", "2")
    monkeypatch.setenv("NOT_LISTED", "3")
    runner = make_runner(
        tmp_path,
        bundle,
        OpenClaudeAdapter(fake_harness),
        keep_workdirs=True,
        env_passthrough=("FROM_RUN", "FROM_BUNDLE"),
    )
    assert runner.env_passthrough == ("FROM_BUNDLE", "FROM_RUN")
    await runner.run([echo_item("p1")])
    (record,), _ = outputs(runner)
    env = seen_by_fake(record)["env"]
    assert (env["FROM_BUNDLE"], env["FROM_RUN"]) == ("1", "2")
    assert "NOT_LISTED" not in env


async def test_missing_binary_fails_cleanly(tmp_path: Path, echo_bundle: Path) -> None:
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(str(tmp_path / "nope")), max_retries=0
    )
    await runner.run([echo_item("a")])
    _, (record,) = outputs(runner)
    assert record["status"] == "failed" and "could not start" in record["reason"]


def test_read_items(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text('{"id": "a"}\n\n[1, 2]\nnot json\n{"id": "b"}\n')
    items = list(read_items(path))
    assert items[0] == {"id": "a"} and items[3] == {"id": "b"}
    assert isinstance(items[1], BadLine) and items[1].line_no == 3
    assert isinstance(items[2], BadLine) and "not JSON" in items[2].error


def test_item_key_is_safe_and_unique() -> None:
    assert item_key("a/b c") != item_key("a_b_c")
    assert "/" not in item_key("../../etc/passwd") and " " not in item_key("a b")


def test_runner_config_validation() -> None:
    with pytest.raises(ValueError):
        RunnerConfig(concurrency=0)
    with pytest.raises(ValueError):
        RunnerConfig(timeout_s=0)
    with pytest.raises(ValueError):
        RunnerConfig(max_retries=-1)
    for reserved in ("HOME", "OPENAI_API_KEY", "CLAUDE_CONFIG_DIR", "EXAFORGE_SWARM_X"):
        with pytest.raises(ValueError, match="set by the harness adapter"):
            RunnerConfig(env_passthrough=(reserved,))
    with pytest.raises(ValueError, match="not a variable name"):
        RunnerConfig(env_passthrough=("BAD-NAME",))


async def test_relative_harness_path_survives_the_cwd_change(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #4793026320: ``--harness-bin ./bin/x`` must still start once the
    runner runs the harness inside its workdir."""
    import shutil

    launch = tmp_path / "launch"
    (launch / "bin").mkdir(parents=True)
    shutil.copy(fake_harness, launch / "bin" / "fake")
    monkeypatch.chdir(launch)
    adapter = OpenClaudeAdapter("./bin/fake")
    assert adapter.healthcheck().ok
    runner = make_runner(tmp_path, echo_bundle, adapter, max_retries=0)
    await runner.run([echo_item("r1")])
    results, quarantine = outputs(runner)
    assert quarantine == [], quarantine[0]["reason"] if quarantine else None
    assert results[0]["status"] == "ok"


@pytest.mark.parametrize(
    "adapter", [OpenClaudeAdapter, ClaudeCodeAdapter, CodexAdapter]
)
async def test_relative_workdir_root_is_resolved(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
    adapter: type[HarnessAdapter],
) -> None:
    """Review #4793026382: with ``--workdir-root work`` the generated HOME,
    CODEX_HOME and Codex output paths must not resolve under the attempt
    directory once the harness runs there."""
    import os

    monkeypatch.chdir(tmp_path)
    runner = AgentRunner(
        load_bundle(echo_bundle),
        adapter(fake_harness),
        Scheduler([SwarmEndpoint(ENDPOINT, "toy-model")]),
        Path("out"),
        config=RunnerConfig(timeout_s=30, max_retries=0, keep_workdirs=True),
        workdir_root=Path("work"),
    )
    assert runner.work_root.is_absolute()
    await runner.run([echo_item("w1")])
    results, quarantine = outputs(runner)
    assert quarantine == [], quarantine[0]["stderr_tail"] if quarantine else None
    seen = seen_by_fake(results[0])
    work = str(tmp_path / "work")
    for key in ("HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR"):
        if key in seen["env"]:
            assert os.path.isabs(seen["env"][key]) and seen["env"][key].startswith(work)
    for flag in ("--output-last-message", "--output-schema"):
        if flag in seen["argv"]:
            assert os.path.isabs(seen["argv"][seen["argv"].index(flag) + 1])


def test_item_keys_of_colliding_ids_differ() -> None:
    """Review follow-up: these IDs share their 48-character prefix and the
    first 32 bits of their SHA-1, so the old key gave them one workdir and
    one process marker."""
    import hashlib

    a, b = "x" * 48 + "7376", "x" * 48 + "74403"
    assert item_key(a) != item_key(b)
    assert item_key(a).endswith(hashlib.sha256(a.encode()).hexdigest())


async def test_colliding_ids_get_separate_workdirs(
    tmp_path: Path, echo_bundle: Path, fake_harness: str
) -> None:
    a, b = "x" * 48 + "7376", "x" * 48 + "74403"
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), keep_workdirs=True
    )
    await runner.run(
        [echo_item(a, mode="sleep", sleep=0.3), echo_item(b, mode="sleep", sleep=0.3)]
    )
    results, quarantine = outputs(runner)
    assert quarantine == [] and len(results) == 2
    workdirs = {r["attempt_log"][0]["workdir"] for r in results}
    assert len(workdirs) == 2


async def test_output_reads_are_capped(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review follow-up: the runner read a chatty agent's whole stdout into
    memory before cutting the quarantine copy."""
    import tracemalloc

    import exaforge.swarm.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_READ_LIMIT", 64 << 10, raising=False)
    monkeypatch.setattr(runner_mod, "_MAX_STDOUT", 16 << 10)
    noise = 8 << 20
    runner = make_runner(
        tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), max_retries=0
    )
    tracemalloc.start()
    try:
        await runner.run(
            [
                echo_item("ok-noisy", noise=noise),
                echo_item("bad-noisy", mode="malformed", noise=noise),
            ]
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    results, (quarantined,) = outputs(runner)
    assert [r["id"] for r in results] == ["ok-noisy"]  # the result is in the tail
    assert quarantined["id"] == "bad-noisy" and quarantined["stdout_truncated"]
    kept = quarantined["stdout"]
    assert len(kept) <= 16 << 10
    assert kept.rstrip().endswith("this is {not json")  # the tail, not the head
    assert peak < noise // 4  # the runner never held the 8 MiB outputs


def _mode(path: Path) -> int:
    import stat

    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize("umask", [0o022, 0o000, 0o077])
async def test_scratch_and_output_are_private(
    tmp_path: Path, echo_bundle: Path, fake_harness: str, umask: int
) -> None:
    """Review follow-up: under umask 022, other users of the node could read
    prompts, outputs and agent homes."""
    import os

    out = tmp_path / "out"
    out.mkdir(mode=0o755)  # pre-existing and too open
    (out / "results.jsonl").write_text("")
    os.chmod(out / "results.jsonl", 0o644)
    (out / "quarantine.jsonl").write_text('{"id": "t", "sta')  # torn tail
    old = os.umask(umask)
    try:
        runner = make_runner(
            tmp_path, echo_bundle, OpenClaudeAdapter(fake_harness), keep_workdirs=True
        )
        await runner.run([echo_item("p1"), echo_item("p2", mode="invalid")])
    finally:
        os.umask(old)
    assert _mode(out) == 0o700
    for name in ("results.jsonl", "quarantine.jsonl", "summary.json"):
        assert _mode(out / name) == 0o600, name
    (sidecar,) = out.glob("quarantine.jsonl.torn.*")
    assert _mode(sidecar) == 0o600
    (record,) = outputs(runner)[0]
    workdir = Path(record["attempt_log"][0]["workdir"])
    for d in (
        runner.work_root.parent,
        runner.work_root,
        workdir.parent,
        workdir,
        workdir / RUNNER_DIR,
        workdir / AGENT_CWD,
        workdir / "home",
    ):
        assert _mode(d) == 0o700, d
    for path in (
        workdir / "prompt.txt",
        capture_file(workdir, STDOUT_FILE),
        capture_file(workdir, STDERR_FILE),
    ):
        assert _mode(path) == 0o600, path


@pytest.mark.parametrize(
    "early, status",
    [("FAKE_EARLY_USAGE=10000", "budget_exceeded"), ("FAKE_EARLY_FAILURE=1", "failed")],
    ids=["usage", "failure"],
)
@pytest.mark.parametrize("adapter", [CodexAdapter, PiAdapter])
async def test_events_before_a_long_output_still_count(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
    early: str,
    status: str,
    adapter: type[HarnessAdapter],
) -> None:
    """Review follow-up: the runner keeps only the tail of stdout, and the
    usage and failure events before it were dropped with the rest (Codex's
    turn.completed and turn.failed, Pi's message_end and auto_retry_end)."""
    import exaforge.swarm.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_READ_LIMIT", 64 << 10)
    runner = make_runner(
        tmp_path,
        echo_bundle,
        adapter(fake_harness),
        max_tokens=5000,
        max_retries=0,
    )
    await runner.run([echo_item("c1", noise=256 << 10, extra=early)])
    results, quarantine = outputs(runner)
    assert results == [], "the early event was ignored"
    assert quarantine[0]["status"] == status


async def test_a_symlinked_default_scratch_root_is_refused(
    tmp_path: Path,
    echo_bundle: Path,
    fake_harness: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review follow-up: a link planted at the predictable default scratch
    root was followed, and its target chmodded to 0700."""
    import getpass
    import os
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    target = tmp_path / "somewhere-of-mine"
    target.mkdir()
    os.chmod(target, 0o755)
    (tmp_path / f"exaforge-swarm-{getpass.getuser()}").symlink_to(
        target, target_is_directory=True
    )
    runner = AgentRunner(
        load_bundle(echo_bundle),
        OpenClaudeAdapter(fake_harness),
        Scheduler([SwarmEndpoint(ENDPOINT, "toy-model")]),
        tmp_path / "out",
        config=RunnerConfig(timeout_s=30, max_retries=0),
    )  # default scratch root
    with pytest.raises(PermissionError, match="symbolic link"):
        await runner.run([echo_item("a")])
    assert _mode(target) == 0o755 and list(target.iterdir()) == []
