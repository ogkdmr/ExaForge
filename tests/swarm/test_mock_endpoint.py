"""The loopback mock's own behaviour, where a real-harness test relies on it."""

from __future__ import annotations

from tests.swarm.mock_endpoint import _plan

PROMPT = "Item: i\nWord: w\nRun: env\nBackground: required\n"


def _terminal(**extra: object) -> dict:
    """A chat-completions shell tool like Hermes's, with *extra* properties."""
    props = {"command": {"type": "string"}, **extra}
    return {
        "type": "function",
        "function": {"name": "terminal", "parameters": {"properties": props}},
    }


def test_a_required_background_flag_must_be_there() -> None:
    """Review follow-up: when a CLI's shell tool lost its background flag,
    the mock ran the command in the foreground and the background
    environment test passed on a foreground shell."""
    messages = [{"role": "user", "content": PROMPT}]
    call, text = _plan(messages, [], [_terminal(background={"type": "boolean"})])
    assert call == ("terminal", {"command": "env", "background": True})
    call, text = _plan(messages, [], [_terminal()])
    assert call is None and "no background flag" in text
    optional = [{"role": "user", "content": PROMPT.replace("required", "yes")}]
    call, _ = _plan(optional, [], [_terminal()])  # where the tool has none: foreground
    assert call == ("terminal", {"command": "env"})
