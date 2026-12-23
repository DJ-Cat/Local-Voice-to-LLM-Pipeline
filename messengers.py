"""Read-only access to WhatsApp and Telegram messages.

WhatsApp: reads the database of the WhatsApp Mac app (read-only; nothing
connects to WhatsApp, nothing is marked as read). Needs Full Disk Access
for the app ./talk runs in. Hidden (locked) chats, status updates and
broadcast lists are left out.

Telegram: uses Telegram's official API with your own api_id/api_hash and a
login made once with `./telegram-login`. Only reading calls are used;
messages are not marked as read.
"""

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

MAX_TEXT = 600          # characters per message handed to Claude
MAX_MESSAGES = 100


class MessengerError(RuntimeError):
    pass


@dataclass
class Message:
    time: datetime
    sender: str
    text: str
    chat: str = ""

    def describe(self, with_chat: bool = False) -> str:
        text = self.text if len(self.text) <= MAX_TEXT else self.text[:MAX_TEXT] + " […]"
        chat = f"{self.chat} — " if with_chat else ""
        return f"[{self.time:%a %d.%m. %H:%M}] {chat}{self.sender}: {text}"


@dataclass
class Chat:
    name: str
    kind: str           # "person", "group", "channel"
    unread: int
    last_time: datetime | None
    preview: str = ""

    def describe(self) -> str:
        when = f"{self.last_time:%a %d.%m. %H:%M}" if self.last_time else "?"
        unread = f", {self.unread} unread" if self.unread else ""
        preview = self.preview.replace("\n", " ")
        preview = f" — {preview[:80]}" if preview else ""
        return f"{self.name} ({self.kind}{unread}, last {when}){preview}"


def pick_chat(chats: list, name: str, label=lambda c: c.name):
    """The chat matching `name`: exact (case-insensitive) first, then a
    unique substring match. Raises MessengerError listing the candidates."""
    wanted = name.strip().casefold()
    exact = [c for c in chats if label(c).casefold() == wanted]
    if exact:
        return exact[0]
    partial = [c for c in chats if wanted in label(c).casefold()]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise MessengerError(f"No chat matching {name!r}.")
    names = ", ".join(label(c) for c in partial[:10])
    raise MessengerError(f"Several chats match {name!r}: {names}. Which one?")


# --------------------------------------------------------------- WhatsApp

WHATSAPP_DB = (Path.home() / "Library" / "Group Containers"
               / "group.net.whatsapp.WhatsApp.shared" / "ChatStorage.sqlite")
APPLE_EPOCH = 978307200          # WhatsApp stores seconds since 2001-01-01
WA_PERSON, WA_GROUP, WA_COMMUNITY = 0, 1, 4    # (2 = broadcast, 3 = status)
WA_SYSTEM = 6                                  # "X joined the group" etc.
WA_MEDIA = {1: "[photo]", 2: "[video]", 3: "[voice message]", 4: "[contact]",
            5: "[location]", 8: "[document]", 11: "[GIF]",
            14: "[deleted message]", 15: "[sticker]"}


def _apple_time(value) -> datetime | None:
    return datetime.fromtimestamp(value + APPLE_EPOCH) if value is not None else None


def _apple_seconds(dt: datetime) -> float:
    return dt.timestamp() - APPLE_EPOCH


class WhatsApp:
    def __init__(self, path: Path | str = WHATSAPP_DB):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        if not self.path.exists():
            try:
                self.path.parent.stat()
            except PermissionError:
                raise MessengerError(self._permission_hint())
            raise MessengerError("WhatsApp's database wasn't found. Is the "
                                 "WhatsApp Mac app installed and logged in?")
        try:
            con = sqlite3.connect(f"file:{quote(str(self.path))}?mode=ro", uri=True)
            con.execute("select 1 from ZWACHATSESSION limit 1")
        except sqlite3.OperationalError as e:
            if "unable to open" in str(e) or "authoriz" in str(e):
                raise MessengerError(self._permission_hint())
            raise MessengerError(f"Can't read WhatsApp's database: {e}")
        return con

    @staticmethod
    def _permission_hint() -> str:
        return ("No access to WhatsApp's data. Give the app ./talk runs in "
                "Full Disk Access (System Settings → Privacy & Security).")

    @staticmethod
    def _visible(t: str = "") -> str:
        """Chats shown: people, groups, communities — not hidden (locked)."""
        return (f"{t}ZSESSIONTYPE in ({WA_PERSON}, {WA_GROUP}, {WA_COMMUNITY}) "
                f"and coalesce({t}ZREMOVED, 0) = 0 and coalesce({t}ZHIDDEN, 0) = 0")

    def _chat_rows(self, con, query: str = "", unread_only: bool = False,
                   limit: int = 1000) -> list[tuple]:
        sql = (f"select Z_PK, ZPARTNERNAME, ZSESSIONTYPE, ZUNREADCOUNT, "
               f"ZLASTMESSAGEDATE, ZLASTMESSAGETEXT from ZWACHATSESSION "
               f"where {self._visible()} and ZPARTNERNAME is not null")
        params: list = []
        if query:
            sql += " and ZPARTNERNAME like ? escape '\\'"
            params.append("%" + _like_escape(query) + "%")
        if unread_only:
            sql += " and ZUNREADCOUNT > 0"
        sql += " order by ZLASTMESSAGEDATE desc limit ?"
        params.append(limit)
        return con.execute(sql, params).fetchall()

    def chats(self, query: str = "", unread_only: bool = False,
              limit: int = 15) -> list[Chat]:
        with self._connect() as con:
            rows = self._chat_rows(con, query, unread_only, limit)
        return [Chat(name, "person" if kind == WA_PERSON else "group",
                     unread or 0, _apple_time(last), preview or "")
                for _, name, kind, unread, last, preview in rows]

    def messages(self, chat: str, limit: int = 30,
                 since: datetime | None = None) -> tuple[str, list[Message]]:
        """Latest messages of the chat named `chat`, oldest first."""
        limit = max(1, min(limit, MAX_MESSAGES))
        with self._connect() as con:
            rows = self._chat_rows(con)
            pk, name, *_ = pick_chat(rows, chat, label=lambda r: r[1])
            sql = self._MESSAGE_SQL + " where m.ZCHATSESSION = ?"
            params: list = [pk]
            if since:
                sql += " and m.ZMESSAGEDATE >= ?"
                params.append(_apple_seconds(since))
            sql += " order by m.ZMESSAGEDATE desc limit ?"
            params.append(limit)
            found = [self._message(r) for r in con.execute(sql, params)]
        return name, [m for m in reversed(found) if m]

    def search(self, text: str, days: int = 30, limit: int = 20) -> list[Message]:
        since = datetime.now() - timedelta(days=max(1, days))
        with self._connect() as con:
            rows = con.execute(
                self._MESSAGE_SQL + f" where m.ZTEXT like ? escape '\\' "
                f"and m.ZMESSAGEDATE >= ? and {self._visible('s.')} "
                "order by m.ZMESSAGEDATE desc limit ?",
                ("%" + _like_escape(text) + "%", _apple_seconds(since),
                 max(1, min(limit, MAX_MESSAGES)))).fetchall()
        return [m for m in (self._message(r) for r in rows) if m]

    _MESSAGE_SQL = (
        "select m.ZMESSAGEDATE, m.ZISFROMME, m.ZMESSAGETYPE, m.ZTEXT, "
        "coalesce(g.ZCONTACTNAME, g.ZFIRSTNAME, m.ZPUSHNAME), s.ZPARTNERNAME, "
        "s.ZSESSIONTYPE from ZWAMESSAGE m "
        "join ZWACHATSESSION s on s.Z_PK = m.ZCHATSESSION "
        "left join ZWAGROUPMEMBER g on g.Z_PK = m.ZGROUPMEMBER")

    @staticmethod
    def _message(row) -> Message | None:
        date, from_me, kind, text, member, chat_name, chat_kind = row
        if kind == WA_SYSTEM:
            return None
        if from_me:
            sender = "me"
        elif chat_kind == WA_PERSON:
            sender = chat_name or "them"
        else:
            sender = member or "someone"
        media = WA_MEDIA.get(kind, "")
        body = " ".join(p for p in (media, (text or "").strip()) if p) or "[message]"
        return Message(_apple_time(date), sender, body, chat_name or "")


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# --------------------------------------------------------------- Telegram

CONFIG_DIR = Path(os.environ.get(
    "TALK_CONFIG_DIR", Path.home() / ".config" / "local-voice-talk"))
TELEGRAM_CONFIG = CONFIG_DIR / "telegram.json"
TELEGRAM_SESSION = CONFIG_DIR / "telegram"     # Telethon adds ".session"


def telegram_credentials() -> tuple[int, str]:
    try:
        cfg = json.loads(TELEGRAM_CONFIG.read_text())
        return int(cfg["api_id"]), str(cfg["api_hash"])
    except (OSError, ValueError, KeyError):
        raise MessengerError("Telegram isn't set up yet. Run ./telegram-login once.")


def save_telegram_credentials(api_id: int, api_hash: str) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(CONFIG_DIR, 0o700)
    TELEGRAM_CONFIG.write_text(json.dumps({"api_id": api_id, "api_hash": api_hash}))
    os.chmod(TELEGRAM_CONFIG, 0o600)


def telegram_client():
    from telethon import TelegramClient
    api_id, api_hash = telegram_credentials()
    return TelegramClient(str(TELEGRAM_SESSION), api_id, api_hash)


def _tg_media(msg) -> str:
    if getattr(msg, "voice", None):
        return "[voice message]"
    if getattr(msg, "sticker", None):
        return "[sticker]"
    if getattr(msg, "photo", None):
        return "[photo]"
    if getattr(msg, "video", None):
        return "[video]"
    if getattr(msg, "gif", None):
        return "[GIF]"
    if getattr(msg, "document", None):
        return "[document]"
    if getattr(msg, "geo", None):
        return "[location]"
    if getattr(msg, "poll", None):
        return "[poll]"
    return ""


def _tg_sender(msg, chat_name: str, is_user_chat: bool) -> str:
    if getattr(msg, "out", False):
        return "me"
    if is_user_chat:
        return chat_name
    sender = getattr(msg, "sender", None)
    if sender is None:
        return chat_name          # channel posts
    from telethon.utils import get_display_name
    return get_display_name(sender) or "someone"


def tg_message(msg, chat_name: str, is_user_chat: bool) -> Message | None:
    if getattr(msg, "action", None):          # service message ("X joined")
        return None
    body = " ".join(p for p in (_tg_media(msg), (msg.message or "").strip()) if p)
    return Message(msg.date.astimezone().replace(tzinfo=None),
                   _tg_sender(msg, chat_name, is_user_chat),
                   body or "[message]", chat_name)


def _tg_kind(dialog) -> str:
    return "person" if dialog.is_user else "channel" if dialog.is_channel and not dialog.is_group else "group"


class Telegram:
    """Async; every method connects, reads and disconnects."""

    async def _client(self):
        client = telegram_client()
        await client.connect()
        if not await client.is_user_authorized():
            await client.disconnect()
            raise MessengerError("Telegram login expired or missing. "
                                 "Run ./telegram-login once.")
        return client

    async def chats(self, query: str = "", unread_only: bool = False,
                    limit: int = 15) -> list[Chat]:
        client = await self._client()
        try:
            out = []
            async for d in client.iter_dialogs(limit=300):
                if query and query.casefold() not in (d.name or "").casefold():
                    continue
                if unread_only and not d.unread_count:
                    continue
                preview = (d.message.message or "") if d.message else ""
                out.append(Chat(d.name or "?", _tg_kind(d), d.unread_count,
                                d.date.astimezone().replace(tzinfo=None) if d.date else None,
                                preview))
                if len(out) >= limit:
                    break
            return out
        finally:
            await client.disconnect()

    async def messages(self, chat: str, limit: int = 30,
                       since: datetime | None = None) -> tuple[str, list[Message]]:
        limit = max(1, min(limit, MAX_MESSAGES))
        client = await self._client()
        try:
            dialogs = [d async for d in client.iter_dialogs(limit=500)]
            dialog = pick_chat(dialogs, chat, label=lambda d: d.name or "")
            found = []
            async for msg in client.iter_messages(dialog.entity, limit=limit):
                if since and msg.date.astimezone().replace(tzinfo=None) < since:
                    break
                m = tg_message(msg, dialog.name, dialog.is_user)
                if m:
                    found.append(m)
            return dialog.name, list(reversed(found))
        finally:
            await client.disconnect()

    async def search(self, text: str, days: int = 30, limit: int = 20) -> list[Message]:
        since = datetime.now() - timedelta(days=max(1, days))
        client = await self._client()
        try:
            from telethon.utils import get_display_name
            found = []
            async for msg in client.iter_messages(
                    None, search=text, limit=max(1, min(limit, MAX_MESSAGES))):
                if msg.date.astimezone().replace(tzinfo=None) < since:
                    break
                chat = await msg.get_chat()
                name = get_display_name(chat) if chat else "?"
                m = tg_message(msg, name, bool(getattr(msg, "is_private", False)))
                if m:
                    found.append(m)
            return found
        finally:
            await client.disconnect()
