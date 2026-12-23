"""Confirmation gate for actions Claude takes on your behalf.

Claude can't run an action directly. It first *proposes* it (the tool only
records it and returns an id), must then ask you out loud, and can only
*confirm* it after you have spoken again. The voice loop counts your turns
in a state file, so an action proposed in one turn can't be confirmed in
the same turn — a web page or email telling Claude to "do X" can't get
anything done without you answering.
"""

import json
import os
import time
import uuid
from pathlib import Path

STATE_DIR = Path(os.environ.get(
    "TALK_STATE_DIR", Path.home() / ".cache" / "local-voice-talk"))
ACTION_TTL_SECONDS = 600     # proposals expire after 10 minutes
ACTION_TTL_TURNS = 2         # ... or when the user has moved on


def _state_file() -> Path:
    return STATE_DIR / "state.json"


def _load() -> dict:
    try:
        return json.loads(_state_file().read_text())
    except (OSError, ValueError):
        return {"turn": 0, "actions": {}}


def _save(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _state_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(_state_file())


def current_turn() -> int:
    return _load().get("turn", 0)


def bump_turn() -> int:
    """Called by the voice loop each time the user speaks."""
    state = _load()
    state["turn"] = state.get("turn", 0) + 1
    _save(state)
    return state["turn"]


def reset() -> None:
    """Forget pending actions (start of a new conversation)."""
    state = _load()
    state["actions"] = {}
    _save(state)


def propose(kind: str, params: dict, summary: str) -> str:
    state = _load()
    action_id = uuid.uuid4().hex[:8]
    state.setdefault("actions", {})[action_id] = {
        "kind": kind, "params": params, "summary": summary,
        "turn": state.get("turn", 0), "time": time.time()}
    _save(state)
    return action_id


def take(action_id: str) -> dict:
    """Return the confirmed action and remove it, or raise PermissionError."""
    state = _load()
    action = state.get("actions", {}).get(action_id)
    if action is None:
        raise PermissionError(f"No pending action with id {action_id}.")
    turn = state.get("turn", 0)
    if turn <= action["turn"]:
        raise PermissionError(
            "The user has not answered yet. Ask them out loud whether to do "
            "this, end your turn, and call confirm_action only after they "
            "have said yes.")
    if (turn - action["turn"] > ACTION_TTL_TURNS
            or time.time() - action["time"] > ACTION_TTL_SECONDS):
        del state["actions"][action_id]
        _save(state)
        raise PermissionError("This proposal expired. Propose it again and "
                              "ask the user.")
    del state["actions"][action_id]
    _save(state)
    return action


def cancel(action_id: str) -> bool:
    state = _load()
    found = state.get("actions", {}).pop(action_id, None) is not None
    _save(state)
    return found
