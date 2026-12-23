import importlib
import json
from datetime import datetime

import pytest

import actions
import mac_apps
from llm import ClaudeCli, make_backend
from tts import clean_for_speech
from voice_loop import describe_tool, parse_tools


@pytest.fixture(autouse=True)
def fresh_state(tmp_path, monkeypatch):
    monkeypatch.setattr(actions, "STATE_DIR", tmp_path)


# ------------------------------------------------------ confirmation gate

def test_action_needs_a_later_user_turn():
    actions.bump_turn()
    action_id = actions.propose("shortcut", {"name": "Timer"}, "run Timer")
    with pytest.raises(PermissionError, match="not answered"):
        actions.take(action_id)          # same turn: refused
    actions.bump_turn()                  # the user spoke
    assert actions.take(action_id)["params"] == {"name": "Timer"}
    with pytest.raises(PermissionError):
        actions.take(action_id)          # only once


def test_action_expires_when_the_user_moves_on():
    action_id = actions.propose("shortcut", {}, "x")
    for _ in range(actions.ACTION_TTL_TURNS + 1):
        actions.bump_turn()
    with pytest.raises(PermissionError, match="expired"):
        actions.take(action_id)


def test_cancel_and_reset():
    a, b = actions.propose("x", {}, "a"), actions.propose("x", {}, "b")
    assert actions.cancel(a) and not actions.cancel(a)
    actions.reset()
    actions.bump_turn()
    with pytest.raises(PermissionError):
        actions.take(b)


# ------------------------------------------------------------ tool server

@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setenv("TALK_TOOLS", "calendar,shortcuts")
    monkeypatch.setenv("TALK_SHORTCUTS", "Timer\nLicht an")
    import talk_tools
    return importlib.reload(talk_tools)


def test_calendar_listing(tools, monkeypatch):
    seen = {}

    def fake_list(start, end):
        seen["range"] = (start, end)
        return [mac_apps.Event(datetime(2026, 11, 24, 15), datetime(2026, 11, 24, 16),
                               "Zahnarzt", "Privat", "Praxis")], ""
    monkeypatch.setattr(mac_apps, "list_events", fake_list)
    out = tools.calendar_events("2026-11-24", days=2)
    assert out == "Tue 2026-11-24 15:00–16:00 | Zahnarzt @ Praxis [Privat]"
    assert seen["range"] == (datetime(2026, 11, 24), datetime(2026, 11, 26))


def test_event_is_only_created_after_confirmation(tools, monkeypatch):
    created = []
    monkeypatch.setattr(mac_apps, "create_event",
                        lambda *a: created.append(a) or "Privat")
    reply = tools.propose_calendar_event("Zahnarzt", "2026-11-24T15:00",
                                         "2026-11-24T16:00")
    action_id = reply.split("id ")[-1].rstrip(".")
    assert "Not done" in tools.confirm_action(action_id) and not created
    actions.bump_turn()
    assert tools.confirm_action(action_id).startswith("Done")
    assert created[0][0] == "Zahnarzt"


def test_only_allowed_shortcuts(tools, monkeypatch):
    monkeypatch.setattr(mac_apps, "list_shortcuts", lambda: ["Timer", "Secret"])
    assert tools.list_shortcuts() == "Timer\n(allowed but not found: Licht an)"
    assert tools.propose_shortcut("Secret").startswith("Error")
    ran = []
    monkeypatch.setattr(mac_apps, "run_shortcut", lambda n, i: ran.append(n) or "")
    action_id = tools.propose_shortcut("Timer").split("id ")[-1].rstrip(".")
    actions.bump_turn()
    assert tools.confirm_action(action_id) == "Done: ran 'Timer'."
    assert ran == ["Timer"]


def test_bad_times_are_rejected(tools):
    with pytest.raises(ValueError):
        tools.propose_calendar_event("x", "tomorrow", "later")
    assert tools.propose_calendar_event(
        "x", "2026-11-24T16:00", "2026-11-24T15:00").startswith("Error")


def test_applescript_output_parsing():
    text = ("2026-11-24T15:00\t2026-11-24T16:00\tZahnarzt\tPrivat\t\tfalse\n"
            "2026-11-25T00:00\t2026-11-26T00:00\tUrlaub\tFamilie\tSylt\ttrue\n")
    events = mac_apps._parse_applescript_events(text)
    assert [e.title for e in events] == ["Zahnarzt", "Urlaub"]
    assert events[1].all_day and events[1].location == "Sylt"


# ------------------------------------------------------- CLI integration

def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_no_tools_by_default():
    cmd = ClaudeCli().command()
    assert flag(cmd, "--tools") == ""
    assert "--mcp-config" not in cmd and "--allowedTools" not in cmd


def test_tool_flags(tmp_path):
    cli = ClaudeCli(tools={"web", "files", "calendar", "shortcuts"},
                    file_dirs=[str(tmp_path)], allowed_shortcuts=["Timer"])
    cmd = cli.command()
    assert set(flag(cmd, "--tools").split(",")) == {
        "WebSearch", "WebFetch", "Read", "Grep", "Glob"}
    assert flag(cmd, "--add-dir") == str(tmp_path.resolve())
    # files are readable only via --add-dir, never through a blanket allow
    assert set(flag(cmd, "--allowedTools").split(",")) == {
        "WebSearch", "WebFetch", "mcp__talk"}
    server = json.loads(flag(cmd, "--mcp-config"))["mcpServers"]["talk"]
    assert server["env"]["TALK_TOOLS"] == "calendar,shortcuts"
    assert server["env"]["TALK_SHORTCUTS"] == "Timer"
    assert "Current local time" in flag(cmd, "--system-prompt")
    assert "Bash" not in flag(cmd, "--tools")


def test_tools_force_the_cli_backend():
    assert make_backend("auto", None, "low", tools={"web"}).name == "cli"
    with pytest.raises(SystemExit):
        make_backend("api", None, "low", tools={"web"})


def test_parse_tools():
    assert parse_tools("web, files") == {"web", "files"}
    assert parse_tools("all") == {"web", "files", "calendar", "shortcuts",
                                  "whatsapp", "telegram", "mail", "code"}
    with pytest.raises(Exception):
        parse_tools("web,bash")


def test_tool_labels():
    assert describe_tool("mcp__talk__calendar_events") == "checking the calendar"
    assert describe_tool("WebSearch") == "searching the web"


def test_urls_and_source_lists_are_not_spoken():
    text = "Es wird kalt (https://yr.no/x).\nQuellen: [Yr](https://yr.no)"
    assert clean_for_speech(text) == "Es wird kalt."
    assert clean_for_speech("Siehe https://a.b/c?d=1, dann") == "Siehe, dann"
