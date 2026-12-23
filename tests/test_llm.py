import json
import stat
import sys
import threading

import pytest

from llm import BackendError, ClaudeCli


def fake_cli(tmp_path, lines, exit_code=0, delay=0.0):
    """A stand-in `claude` executable that prints stream-json lines."""
    script = tmp_path / "claude"
    payload = json.dumps([json.dumps(line) for line in lines])
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys, time, json\n"
        "sys.stdin.read()\n"
        f"for line in json.loads({payload!r}):\n"
        "    print(line, flush=True)\n"
        f"    time.sleep({delay})\n"
        f"sys.exit({exit_code})\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def delta(text):
    return {"type": "stream_event", "event": {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": text}}}


RESULT = {"type": "result", "is_error": False, "result": "Hello there. Bye."}


def test_cli_streams_text_and_resumes_session(tmp_path):
    cli = ClaudeCli(executable=fake_cli(tmp_path, [
        {"type": "system", "subtype": "init"},
        delta("Hello"), delta(" there. Bye."), RESULT]))
    assert "--session-id" in cli.command()
    assert list(cli.stream_reply("hi")) == ["Hello", " there. Bye."]
    assert "--resume" in cli.command()
    assert cli.session_id in cli.command()


def test_cli_command_is_a_bare_chat():
    cmd = ClaudeCli(model="claude-opus-5-5", effort="low").command()
    for flag in ("--strict-mcp-config", "--disable-slash-commands",
                 "--setting-sources", "--system-prompt"):
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--effort") + 1] == "low"
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5"


def test_cli_falls_back_to_result_text(tmp_path):
    cli = ClaudeCli(executable=fake_cli(tmp_path, [RESULT]))
    assert list(cli.stream_reply("hi")) == ["Hello there. Bye."]


def test_cli_reports_errors(tmp_path):
    cli = ClaudeCli(executable=fake_cli(
        tmp_path, [{"type": "result", "is_error": True, "result": "boom"}],
        exit_code=1))
    with pytest.raises(BackendError, match="boom"):
        list(cli.stream_reply("hi"))
    assert "--session-id" in cli.command()     # nothing to resume yet


def test_cli_cancel_stops_the_process(tmp_path):
    cli = ClaudeCli(executable=fake_cli(
        tmp_path, [delta(f"word{i} ") for i in range(50)], delay=0.05))
    received = []
    timer = threading.Timer(0.3, cli.cancel)
    timer.start()
    for piece in cli.stream_reply("hi"):     # must end early, without raising
        received.append(piece)
    timer.join()
    assert 0 < len(received) < 50


def test_text_before_a_tool_call_is_spoken_right_away(tmp_path):
    from tts import SentenceSplitter
    stop = {"type": "stream_event", "event": {"type": "content_block_stop", "index": 0}}
    tool = {"type": "stream_event", "event": {
        "type": "content_block_start", "index": 1,
        "content_block": {"type": "tool_use", "name": "WebSearch"}}}
    cli = ClaudeCli(executable=fake_cli(tmp_path, [
        delta("Moment, ich schaue nach."), stop, tool,
        delta("Es ist kalt."), stop, RESULT]))
    events = []
    cli.on_tool = lambda name: events.append(("tool", name))
    splitter = SentenceSplitter()
    for piece in cli.stream_reply("Wetter?"):
        events += [("say", s) for s in splitter.feed(piece)]
    # the first sentence is complete before the tool runs
    assert events == [("say", "Moment, ich schaue nach."), ("tool", "WebSearch"),
                      ("say", "Es ist kalt.")]
