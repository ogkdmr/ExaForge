"""A fake headless harness for the swarm tests (no model, no network).

Mimics the output of the real CLIs: called as ``<fake> exec ... -`` it
prints Codex-style JSONL events and writes ``--output-last-message``;
otherwise it prints one Claude-style ``{"type": "result", ...}`` object.
``--version`` prints a version line.

Behaviour comes from the prompt (stdin): ``FAKE_MODE=<mode>`` with mode
one of ``ok`` (default), ``sleep`` (``FAKE_SLEEP=<seconds>`` first),
``hang``, ``crash``, ``malformed``, ``is_error``, ``invalid``, ``flaky``
(crash on the first call for this prompt; needs ``$FAKE_HARNESS_STATE``),
``orphan`` (leave a same-group child and a setsid child behind, then
answer) and ``big_usage``.  ``hang`` and ``orphan`` write their
children's PIDs to ``fake_pids.txt`` in the working directory.  With
``FAKE_NOISE=<bytes>`` it first writes that much junk to stdout; in
``exec`` mode ``FAKE_EARLY_USAGE=<n>`` and ``FAKE_EARLY_FAILURE=1`` print
a usage or failure event before that junk.

The answer: for a prompt with ``Item: X`` and ``Word: Y`` lines (the toy
example) the correct toy JSON; for ``ECHO=<w>`` the JSON ``{"echo": "<w>"}``.
Like the real CLIs it fails without a usable ``HOME`` directory, and in
``exec`` mode without ``$CODEX_HOME/config.toml``.
Every call writes ``fake_invocation.json`` (argv, cwd, prompt and the
whole environment it got) to the working directory, and appends start/end
lines to ``$FAKE_HARNESS_LOG`` if set.  The harness environment is
allowlisted, so tests pass ``FAKE_HARNESS_LOG``/``FAKE_HARNESS_STATE``
through with ``env_passthrough``.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time


def log(event):
    path = os.environ.get("FAKE_HARNESS_LOG")
    if path:
        with open(path, "a") as fh:
            fh.write(f"{event} {time.time():.6f} {os.getpid()}\n")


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


def emit(argv, text, usage, is_error=False, exit_code=0):
    if len(argv) > 1 and argv[1] == "exec":
        out = argv[argv.index("--output-last-message") + 1]
        print(json.dumps({"type": "thread.started", "thread_id": "fake-thread"}))
        print(json.dumps({"type": "turn.started"}))
        if is_error:
            print(json.dumps({"type": "turn.failed", "error": {"message": text}}))
        else:
            print(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"id": "item_0", "type": "agent_message", "text": text},
                    }
                )
            )
            with open(out, "w") as fh:
                fh.write(text)
            print(
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": usage[0],
                            "cached_input_tokens": 0,
                            "output_tokens": usage[1],
                        },
                    }
                )
            )
    else:
        print("some banner line that is not JSON")
        print(
            json.dumps(
                {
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
            )
        )
    sys.stdout.flush()
    sys.exit(exit_code)


def main():
    argv = sys.argv
    if "--version" in argv:
        print("fake-harness 0.0.1")
        return
    prompt = sys.stdin.read()
    log("start")
    with open("fake_invocation.json", "w") as fh:
        json.dump(
            {
                "argv": argv,
                "cwd": os.getcwd(),
                "prompt": prompt,
                "env": dict(os.environ),
            },
            fh,
        )
    # Like the real CLIs, fail without a usable home or (Codex) config.
    home = os.environ.get("HOME", "")
    if not os.path.isdir(home):
        sys.stderr.write(f"fake harness: HOME {home!r} is not a directory\n")
        sys.exit(5)
    if len(argv) > 1 and argv[1] == "exec":
        config = os.path.join(os.environ.get("CODEX_HOME", ""), "config.toml")
        if not os.path.isfile(config):
            sys.stderr.write(f"fake harness: no Codex config at {config!r}\n")
            sys.exit(6)
    if len(argv) > 1 and argv[1] == "exec":  # Codex events before the noise
        early = re.search(r"FAKE_EARLY_USAGE=(\d+)", prompt)
        if early:
            n = int(early.group(1))
            usage_event = {
                "input_tokens": n,
                "cached_input_tokens": 0,
                "output_tokens": n,
            }
            print(json.dumps({"type": "turn.completed", "usage": usage_event}))
        if "FAKE_EARLY_FAILURE=1" in prompt:
            print(
                json.dumps(
                    {"type": "turn.failed", "error": {"message": "early failure"}}
                )
            )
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
            emit(argv, "API Error: 500 simulated", usage, is_error=True, exit_code=1)
        elif mode == "invalid":
            answer = json.dumps({"unexpected": True})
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
        emit(argv, answer, usage)
    finally:
        log("end")


if __name__ == "__main__":
    main()
