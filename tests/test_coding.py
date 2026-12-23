import importlib
import json
import stat

import pytest

import actions
import coding


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    """A stand-in `claude` that records its calls and serves agents.json."""
    log, agents = tmp_path / "calls.txt", tmp_path / "agents.json"
    agents.write_text("[]")
    exe = tmp_path / "claude"
    exe.write_text(f"""#!/bin/sh
printf '%s\\n' "$PWD $*" >> {log}
case "$1" in
  agents) cat {agents} ;;
  --bg) echo "Starting background service…"; echo "backgrounded · 7f3a91c2 · x" ;;
  stop) echo "stopped $2" ;;
esac
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(coding, "CLAUDE", str(exe))
    monkeypatch.setattr(coding, "open_view", lambda agent: None)
    monkeypatch.setattr(coding, "PROJECTS_DIR", tmp_path / "projects")

    def set_agents(items):
        agents.write_text(json.dumps(items))
    return log, set_agents


def agent_json(id, name, state, cwd="/p", session="sess-1", **extra):
    return {"pid": 1, "id": id, "cwd": cwd, "kind": "background", "startedAt": 1,
            "sessionId": session, "name": name, "state": state, **extra}


def test_start_runs_claude_bg_in_the_project(fake_claude, tmp_path):
    log, _ = fake_claude
    agent = coding.start("Add a dark mode toggle", str(tmp_path), "dark mode")
    assert agent.id == "7f3a91c2" and agent.name == "talk: dark mode"
    call = log.read_text()
    assert call.startswith(f"{tmp_path} --bg --name talk: dark mode "
                           "--permission-mode acceptEdits Add a dark mode toggle")
    assert "--worktree" not in call
    coding.start("x", str(tmp_path), "Second Task!", separate_copy=True)
    assert "--worktree talk-second-task" in log.read_text()


def test_agents_only_lists_talk_sessions(fake_claude):
    _, set_agents = fake_claude
    set_agents([
        {"pid": 9, "kind": "interactive", "name": "talk: x", "sessionId": "i"},
        agent_json("aaa", "someone else's", "working"),
        agent_json("bbb", "talk: tests", "blocked", waitingFor="permission prompt"),
    ])
    [agent] = coding.agents()
    assert (agent.id, agent.title, agent.state, agent.waiting_for) == (
        "bbb", "tests", "needs you", "permission prompt")
    assert coding.find("TES").id == "bbb"
    with pytest.raises(coding.CodingError):
        coding.find("nope")


def test_watcher_reports_finished_and_blocked(fake_claude):
    _, set_agents = fake_claude
    w = coding.Watcher()
    set_agents([agent_json("old", "talk: old", "idle")])
    assert w.changes() == []                    # state at startup isn't news
    set_agents([agent_json("old", "talk: old", "idle"),
                agent_json("new", "talk: new", "working")])
    assert w.changes() == []
    set_agents([agent_json("new", "talk: new", "blocked", waitingFor="permission prompt")])
    assert [(a.id, s) for a, s in w.changes()] == [("new", "needs you")]
    set_agents([agent_json("new", "talk: new", "idle")])
    assert [(a.id, s) for a, s in w.changes()] == [("new", "done")]
    assert w.changes() == []


def test_last_message_reads_the_transcript(fake_claude, tmp_path):
    folder = tmp_path / "projects" / "-p"
    folder.mkdir(parents=True)
    lines = [
        {"type": "user", "message": {"content": "do it"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Working."}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Edit"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done: added it."}]}},
    ]
    (folder / "sess-1.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    agent = coding.Agent("a", "talk: a", "/p", "done", session_id="sess-1")
    assert coding.last_message(agent) == "Done: added it."


@pytest.fixture
def tools(monkeypatch, tmp_path, fake_claude):
    monkeypatch.setattr(actions, "STATE_DIR", tmp_path)
    monkeypatch.setenv("TALK_TOOLS", "code")
    monkeypatch.setenv("TALK_CODE_DIRS", f"{tmp_path}/app\n{tmp_path}/site")
    (tmp_path / "app").mkdir()
    (tmp_path / "site").mkdir()
    import talk_tools
    return importlib.reload(talk_tools)


def test_coding_task_needs_a_spoken_yes(tools, fake_claude, tmp_path):
    log, _ = fake_claude
    reply = tools.propose_coding_task("Fix the login bug", "login bug", "site")
    assert "site" in reply
    action_id = reply.split("id ")[-1].rstrip(".")
    assert tools.confirm_action(action_id).startswith("Not done")
    assert not log.exists()
    actions.bump_turn()
    assert tools.confirm_action(action_id).startswith("Done: coding agent 7f3a91c2")
    assert f"{tmp_path}/site --bg" in log.read_text()


def test_only_allowed_projects(tools):
    assert tools.propose_coding_task("x", "y", "/etc").startswith("Error")
    assert "app" in tools.propose_coding_task("x", "y")     # default: first folder
