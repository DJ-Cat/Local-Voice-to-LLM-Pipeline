"""Coding tasks handed from the voice assistant to Claude Code background agents.

A task becomes a normal Claude Code session started with `claude --bg`:
your usual settings, CLAUDE.md, model and permission prompts. It gets its
own Terminal window (`claude attach`), where you can watch it, answer its
questions or type to it, while ./talk keeps talking about other things.
`claude agents` lists every session.

Sessions started from ./talk are named "talk: …" so they can be told apart.
"""

import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

PREFIX = "talk: "
CLAUDE = os.environ.get("TALK_CLAUDE_EXECUTABLE", "claude")
PROJECTS_DIR = Path.home() / ".claude" / "projects"

TASK_NOTE = (
    "\n\n(This task was spoken to a voice assistant and transcribed, so names "
    "of files, functions or libraries may be misheard: match them against the "
    "code. The user may not be watching: finish the task as far as you can on "
    "your own. End with a two-sentence summary of what you did and anything "
    "the user must do or decide.)")


class CodingError(RuntimeError):
    pass


@dataclass
class Agent:
    id: str
    name: str
    cwd: str
    state: str              # "working", "needs you", "done"
    waiting_for: str = ""
    session_id: str = ""
    alive: bool = True

    @property
    def title(self) -> str:
        return self.name.removeprefix(PREFIX)

    def describe(self) -> str:
        state = self.state + (f" ({self.waiting_for})" if self.waiting_for else "")
        return f"{self.id} | {self.title} | {state} | {self.cwd}"


def _run(args: list[str], cwd: str | None = None, timeout: int = 60) -> str:
    try:
        result = subprocess.run([CLAUDE, *args], cwd=cwd, capture_output=True,
                                text=True, timeout=timeout)
    except FileNotFoundError:
        raise CodingError("The claude command wasn't found.")
    except subprocess.TimeoutExpired:
        raise CodingError(f"`claude {args[0]}` didn't answer in time.")
    if result.returncode != 0:
        raise CodingError((result.stderr or result.stdout).strip()
                          or f"`claude {args[0]}` failed")
    return result.stdout


def _state(raw: dict) -> tuple[str, str]:
    state = raw.get("state") or raw.get("status") or ""
    if state in ("working", "busy"):
        return "working", ""
    if state == "blocked" or raw.get("waitingFor"):
        return "needs you", raw.get("waitingFor", "")
    return "done", ""


def agents(include_finished: bool = True) -> list[Agent]:
    """The background sessions started from ./talk, newest first."""
    args = ["agents", "--json"] + (["--all"] if include_finished else [])
    try:
        raw = json.loads(_run(args) or "[]")
    except json.JSONDecodeError:
        raise CodingError("Couldn't read `claude agents --json`.")
    found = []
    for a in sorted(raw, key=lambda a: a.get("startedAt", 0), reverse=True):
        if a.get("kind") != "background" or not str(a.get("name", "")).startswith(PREFIX):
            continue
        state, waiting = _state(a)
        found.append(Agent(str(a.get("id") or a.get("sessionId", "")[:8]),
                           a["name"], a.get("cwd", ""), state, waiting,
                           a.get("sessionId", ""), bool(a.get("pid"))))
    return found


def find(agent_id: str) -> Agent:
    wanted = agent_id.strip().casefold()
    every = agents()
    for a in every:
        if a.id.casefold() == wanted:
            return a
    matches = [a for a in every if wanted in a.title.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise CodingError(f"No coding task {agent_id!r}." if not matches else
                      f"Several tasks match {agent_id!r}; use the id.")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")[:40] or "task"


def start(task: str, project: str, name: str, separate_copy: bool = False,
          permission_mode: str = "acceptEdits", open_window: bool = True) -> Agent:
    """Start a background Claude Code session on `task` in `project`."""
    project_dir = Path(project).expanduser().resolve()
    if not project_dir.is_dir():
        raise CodingError(f"No folder {project_dir}.")
    title = PREFIX + (name.strip() or task.strip()[:50])
    args = ["--bg", "--name", title, "--permission-mode", permission_mode]
    if separate_copy:
        args += ["--worktree", "talk-" + _slug(name or task)]
    out = _run(args + [task.strip() + TASK_NOTE], cwd=str(project_dir))
    match = re.search(r"backgrounded\s*·\s*([0-9a-f]+)", out)
    if not match:
        raise CodingError(f"Unexpected answer from claude --bg: {out.strip()[:200]}")
    agent = Agent(match.group(1), title, str(project_dir), "working")
    if open_window:
        try:
            open_view(agent)
        except CodingError:
            pass        # the task runs anyway; `claude attach` opens it later
    return agent


def open_view(agent: Agent) -> None:
    """Open a terminal window showing the session (`claude attach`).

    Uses a .command file, which macOS opens in Terminal (or iTerm) without
    the automation permission AppleScript would need."""
    import actions
    script = actions.STATE_DIR / "attach" / f"{agent.id}.command"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "#!/bin/sh\n"
        f"cd {shlex.quote(agent.cwd or str(Path.home()))} || exit 1\n"
        f"exec {shlex.quote(CLAUDE)} attach {shlex.quote(agent.id)}\n")
    script.chmod(0o700)
    app = "iTerm" if os.environ.get("TERM_PROGRAM") == "iTerm.app" else "Terminal"
    try:
        result = subprocess.run(["open", "-a", app, str(script)],
                                capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        result = None
    if result is None or result.returncode != 0:
        raise CodingError(f"Couldn't open a window. Run: claude attach {agent.id}")


def stop(agent: Agent) -> None:
    _run(["stop", agent.id])


def last_message(agent: Agent, limit: int = 1200) -> str:
    """The session's latest text reply (its summary once it is done)."""
    if not agent.session_id:
        return ""
    for path in PROJECTS_DIR.glob(f"*/{agent.session_id}.jsonl"):
        text = ""
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"assistant"' not in line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("type") != "assistant":
                    continue
                parts = [c.get("text", "") for c in entry.get("message", {}).get("content", [])
                         if isinstance(c, dict) and c.get("type") == "text"]
                if any(p.strip() for p in parts):
                    text = "\n".join(parts).strip()
        return text if len(text) <= limit else "[…] " + text[-limit:]
    return ""


class Watcher:
    """Reports state changes of ./talk's coding sessions (for spoken notices)."""

    def __init__(self):
        self.seen: dict[str, str] = {}
        self.primed = False

    def changes(self) -> list[tuple[Agent, str]]:
        try:
            current = agents(include_finished=True)
        except CodingError:
            return []
        out = []
        for a in current:
            before = self.seen.get(a.id)
            self.seen[a.id] = a.state
            if self.primed and before != a.state and a.state in ("needs you", "done") \
                    and not (before is None and a.state == "done"):
                out.append((a, a.state))
        self.primed = True
        return out
