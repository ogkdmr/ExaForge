"""A fake headless harness for the swarm tests (no model, no network).

Mimics the output of the real CLIs, chosen by its arguments:

* ``<fake> exec ... -``: Codex-style JSONL events, and the answer written
  to ``--output-last-message``;
* ``<fake> --mode json ...``: Pi-style JSONL events (which, like Pi's,
  exit 0 even when the run failed);
* ``<fake> chat -Q --query=<prompt> ...``: Hermes-style output: the answer
  on stdout, ``session_id: ...`` on stderr, usage in
  ``$HERMES_HOME/state.db``;
* otherwise: one Claude-style ``{"type": "result", ...}`` object.

``--version`` prints a version line; ``<fake> sandbox ... -- <cmd>`` runs
``<cmd>`` (Codex's sandbox probe).  Like the CLIs it writes UTF-8 and puts
non-ASCII characters in its JSON raw, never as ``\\u`` escapes.

Behaviour comes from the prompt (stdin, or ``--query=``):
``FAKE_MODE=<mode>`` with mode one of ``ok`` (default), ``sleep``
(``FAKE_SLEEP=<seconds>`` first), ``hang``, ``crash``, ``malformed``,
``is_error``, ``invalid``, ``flaky`` (crash on the first call for this
prompt; needs ``$FAKE_HARNESS_STATE``), ``orphan`` (leave a same-group
child and a setsid child behind, then answer), ``big_usage``,
``separators`` (the answer's string holds U+0085, U+2028 and U+2029, which
``str.splitlines()`` takes for line breaks), ``clobber`` (once it has
printed its output, clear its working directory and leave its own
``stdout.txt`` and ``stderr.txt`` there, as a careless agent might) and,
for Hermes, ``reasoning_only`` (a reasoning box on stdout, no final answer).
``hang`` and ``orphan`` write their children's PIDs to ``fake_pids.txt``
in the working directory.  With ``FAKE_NOISE=<bytes>`` it first writes
that much junk to stdout; Codex- and Pi-style, ``FAKE_EARLY_USAGE=<n>``
and ``FAKE_EARLY_FAILURE=1`` print a usage or failure event before it.
With ``FAKE_STDERR=<bytes>`` it first writes that much to stderr, starting
with a ``fake harness: first panic`` line (as a crash's first message).

The answer: for a prompt with ``Item: X`` and ``Word: Y`` lines (the toy
example) the correct toy JSON; for ``ECHO=<w>`` the JSON ``{"echo": "<w>"}``.
Like the real CLIs it fails without a usable ``HOME`` directory, and
without its generated config (``$CODEX_HOME/config.toml``,
``<--agent-dir>/models.json``, ``$HERMES_HOME/config.yaml``).
Every call writes ``fake_invocation.json`` (argv, cwd and what was in it
at the start, prompt, and the whole environment it got) to the working
directory, and appends start/end lines to ``$FAKE_HARNESS_LOG`` if set.
The harness environment is allowlisted, so tests pass
``FAKE_HARNESS_LOG``/``FAKE_HARNESS_STATE`` through with
``env_passthrough``.
"""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time


def log(event):
    path = os.environ.get("FAKE_HARNESS_LOG")
    if path:
        with open(path, "a") as fh:
            fh.write(f"{event} {time.time():.6f} {os.getpid()}\n")


def print_json(obj):
    """One JSON line on stdout, as the real CLIs write it: non-ASCII raw
    (Node's JSON.stringify, Rust's serde_json), never as \\u escapes."""
    print(json.dumps(obj, ensure_ascii=False))


def style_of(argv):
    if len(argv) > 1 and argv[1] == "exec":
        return "codex"
    if len(argv) > 1 and argv[1] == "chat":
        return "hermes"
    if "--mode" in argv and argv[argv.index("--mode") + 1 :][:1] == ["json"]:
        return "pi"
    return "claude"


def prompt_of(argv, style):
    if style == "hermes":
        query = [a for a in argv if a.startswith("--query=")]
        return query[0][len("--query=") :] if query else ""
    return sys.stdin.read()


def config_problem(argv, style):
    if style == "codex":
        path = os.path.join(os.environ.get("CODEX_HOME", ""), "config.toml")
    elif style == "pi":
        path = os.path.join(argv[argv.index("--agent-dir") + 1], "models.json")
    elif style == "hermes":
        path = os.path.join(os.environ.get("HERMES_HOME", ""), "config.yaml")
    else:
        return None
    return None if os.path.isfile(path) else f"no config at {path!r}"


#: Plain characters inside a JSON string, but line breaks to str.splitlines().
SEPARATORS = "\x85\u2028\u2029"


def answer_for(prompt):
    item, word = (
        re.search(r"^Item: (\S+)", prompt, re.M),
        re.search(r"^Word: (\S+)", prompt, re.M),
    )
    if item and word:
        w = word.group(1)
        return {"id": item.group(1), "word": w, "reversed": w[::-1], "length": len(w)}
    echo = re.search(r"ECHO=(\S+)", prompt)
    return {"echo": echo.group(1) if echo else ""}


def sleeper(new_session):
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        start_new_session=new_session,
    ).pid


def emit_codex(argv, text, usage, is_error):
    out = argv[argv.index("--output-last-message") + 1]
    print_json({"type": "thread.started", "thread_id": "fake-thread"})
    print_json({"type": "turn.started"})
    if is_error:
        print_json({"type": "turn.failed", "error": {"message": text}})
        return 1
    item = {"id": "item_0", "type": "agent_message", "text": text}
    print_json({"type": "item.completed", "item": item})
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    u = {"input_tokens": usage[0], "cached_input_tokens": 0, "output_tokens": usage[1]}
    print_json({"type": "turn.completed", "usage": u})
    return 0


def emit_pi(text, usage, is_error):
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": "" if is_error else text}],
        "usage": {
            "input": usage[0],
            "output": usage[1],
            "cacheRead": 0,
            "cacheWrite": 0,
        },
        "stopReason": "error" if is_error else "stop",
    }
    if is_error:
        message["errorMessage"] = text
    for event in (
        {"type": "session", "version": 3, "id": "fake-session", "cwd": os.getcwd()},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "message_end", "message": message},
        {"type": "turn_end", "message": message, "toolResults": []},
        {"type": "agent_end", "messages": [message], "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ):
        print_json(event)
    return 0  # like Pi: JSON mode exits 0 even when the run failed


REASONING_BOX = (
    "\u250c\u2500 Reasoning \u2500\u2500\u2510\n"
    "The expected tool is likely terminal, not a literal Bash namespace...\n"
    "\u2514\u2500\u2500\u2500\u2500\u2518"
)


def emit_hermes(
    text, usage, is_error, final=None, turn_end="text_response(finish_reason=stop)"
):
    """Like Hermes -Q: *text* on stdout, the session on stderr, and in
    HERMES_HOME the session's usage and last assistant message (*final*:
    content and finish_reason) in state.db and its turn-end diagnostic in
    logs/agent.log."""
    home = os.environ["HERMES_HOME"]
    content, finish = final if final is not None else (text, "stop")
    con = sqlite3.connect(os.path.join(home, "state.db"))
    con.execute(  # the sessions columns of Hermes 0.19 that the adapter reads
        "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, input_tokens INT,"
        " output_tokens INT, cache_read_tokens INT, cache_write_tokens INT,"
        " api_call_count INT, tool_call_count INT, end_reason TEXT)"
    )
    con.execute(  # the columns Hermes 0.19's messages table has and the adapter reads
        "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id TEXT,"
        " role TEXT, content TEXT, finish_reason TEXT, tool_calls TEXT,"
        " active INTEGER NOT NULL DEFAULT 1)"
    )
    con.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, 0, 0, 2, 1, NULL)",
        ("fake-session", usage[0], usage[1]),
    )
    con.execute(
        "INSERT INTO messages (session_id, role, content, finish_reason)"
        " VALUES ('fake-session', 'user', 'the prompt', NULL),"
        " ('fake-session', 'assistant', ?, ?)",
        (content, finish),
    )
    con.commit()
    con.close()
    if turn_end:
        os.makedirs(os.path.join(home, "logs"), exist_ok=True)
        with open(os.path.join(home, "logs", "agent.log"), "a") as fh:
            fh.write(
                f"INFO agent.conversation_loop: Turn ended: reason={turn_end} "
                "model=m api_calls=2/90 budget=2/90 tool_turns=1 "
                "last_msg_role=assistant response_len=1 session=fake-session\n"
            )
    print(text)
    sys.stderr.write("\nsession_id: fake-session\n")
    return 1 if is_error else 0


def emit_claude(text, usage, is_error):
    print("some banner line that is not JSON")
    envelope = {
        "type": "result",
        "subtype": "success",
        "is_error": is_error,
        "result": text,
        "num_turns": 2,
        "session_id": "fake-session",
        "usage": {
            "input_tokens": usage[0],
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": usage[1],
        },
    }
    print_json(envelope)
    return 1 if is_error else 0


def clobber():
    """A careless agent, after the harness printed its output: it clears its
    working directory (``rm -rf ./*``) and leaves files of its own named like
    the runner's capture.  Had the runner kept its capture there, nothing of
    the harness's output would be left in it."""
    for entry in os.scandir("."):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.unlink(entry.path)
    for name in ("stdout.txt", "stderr.txt"):
        with open(name, "w") as fh:
            fh.write(f"the agent's own {name}\n")


def emit(argv, style, text, usage, is_error=False, then=None):
    if style == "codex":
        code = emit_codex(argv, text, usage, is_error)
    elif style == "pi":
        code = emit_pi(text, usage, is_error)
    elif style == "hermes":
        code = emit_hermes(text, usage, is_error)
    else:
        code = emit_claude(text, usage, is_error)
    sys.stdout.flush()
    sys.stderr.flush()
    if then is not None:
        then()  # after the output is in the files
    sys.exit(code)


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # as the CLIs, whatever the locale
    argv = sys.argv
    if "--version" in argv:
        print("fake-harness 0.0.1")
        return
    if len(argv) > 1 and argv[1] == "sandbox":  # Codex's sandbox probe
        command = argv[argv.index("--") + 1 :]
        os.execvp(command[0], command)
    style = style_of(argv)
    prompt = prompt_of(argv, style)
    log("start")
    cwd_entries = sorted(os.listdir("."))
    with open("fake_invocation.json", "w") as fh:
        json.dump(
            {
                "argv": argv,
                "cwd": os.getcwd(),
                "cwd_entries": cwd_entries,
                "prompt": prompt,
                "env": dict(os.environ),
            },
            fh,
        )
    # Like the real CLIs, fail without a usable home or generated config.
    home = os.environ.get("HOME", "")
    if not os.path.isdir(home):
        sys.stderr.write(f"fake harness: HOME {home!r} is not a directory\n")
        sys.exit(5)
    problem = config_problem(argv, style)
    if problem:
        sys.stderr.write(f"fake harness: {problem}\n")
        sys.exit(6)
    early = re.search(r"FAKE_EARLY_USAGE=(\d+)", prompt)
    if early and style in ("codex", "pi"):  # accounting events before the noise
        n = int(early.group(1))
        if style == "codex":
            u = {"input_tokens": n, "cached_input_tokens": 0, "output_tokens": n}
            print_json({"type": "turn.completed", "usage": u})
        else:
            u = {"input": n, "output": n, "cacheRead": 0, "cacheWrite": 0}
            message = {"role": "assistant", "content": [], "usage": u}
            print_json({"type": "message_end", "message": message})
    if "FAKE_EARLY_FAILURE=1" in prompt and style == "codex":
        failed = {"type": "turn.failed", "error": {"message": "early failure"}}
        print_json(failed)
    elif "FAKE_EARLY_FAILURE=1" in prompt and style == "pi":
        failed = {"type": "auto_retry_end", "success": False, "finalError": "early"}
        print_json(failed)
    chatter = int((re.search(r"FAKE_STDERR=(\d+)", prompt) or [None, "0"])[1])
    if chatter:  # a first message, then a backtrace's worth of lines
        first = "fake harness: first panic\n"
        line = "  backtrace frame\n"
        sys.stderr.write(first + line * ((chatter - len(first)) // len(line) + 1))
        sys.stderr.flush()
    noise = int((re.search(r"FAKE_NOISE=(\d+)", prompt) or [None, "0"])[1])
    if noise:  # a chatty agent: this many bytes of stdout before the result
        line = "noise from a chatty agent\n"
        sys.stdout.write(line * (noise // len(line) + 1))
        sys.stdout.flush()
    mode = (re.search(r"FAKE_MODE=(\w+)", prompt) or [None, "ok"])[1]
    answer = json.dumps(answer_for(prompt))
    usage = (1200, 34)
    try:
        if mode == "sleep":
            time.sleep(float(re.search(r"FAKE_SLEEP=([\d.]+)", prompt).group(1)))
        elif mode == "hang":
            pids = [sleeper(False), sleeper(True)]
            with open("fake_pids.txt", "w") as fh:
                fh.write(" ".join(map(str, pids)))
            time.sleep(600)
        elif mode == "crash":
            sys.stderr.write("fake harness: simulated crash\n")
            sys.exit(3)
        elif mode == "malformed":
            print("this is {not json")
            return
        elif mode == "is_error":
            emit(argv, style, "API Error: 500 simulated", usage, is_error=True)
        elif mode == "invalid":
            answer = json.dumps({"unexpected": True})
        elif mode == "separators":
            echo = answer_for(prompt).get("echo", "")
            separated = echo + "".join(sep + echo for sep in SEPARATORS)
            answer = json.dumps({"echo": separated}, ensure_ascii=False)
        elif mode == "flaky":
            state = os.environ["FAKE_HARNESS_STATE"]
            marker = os.path.join(state, hashlib.sha1(prompt.encode()).hexdigest())
            if not os.path.exists(marker):
                open(marker, "w").close()
                sys.stderr.write("fake harness: first call fails\n")
                sys.exit(4)
        elif mode == "orphan":
            pids = [sleeper(False), sleeper(True)]
            with open("fake_pids.txt", "w") as fh:
                fh.write(" ".join(map(str, pids)))
        elif mode == "big_usage":
            usage = (900_000, 200_000)
        elif mode == "reasoning_only" and style == "hermes":
            # Seen with Ergo: the last turn was reasoning only, no answer.
            sys.exit(emit_hermes(REASONING_BOX, usage, False, final=("", "stop")))
        emit(argv, style, answer, usage, then=clobber if mode == "clobber" else None)
    finally:
        log("end")


if __name__ == "__main__":
    main()
