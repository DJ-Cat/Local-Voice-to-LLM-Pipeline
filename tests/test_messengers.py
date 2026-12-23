import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import messengers
from messengers import APPLE_EPOCH, MessengerError, WhatsApp, pick_chat, tg_message

NOW = datetime(2026, 11, 21, 12, 0)


def apple(dt: datetime) -> float:
    return dt.timestamp() - APPLE_EPOCH


@pytest.fixture
def wa(tmp_path):
    """A tiny database with the WhatsApp Mac app's schema."""
    path = tmp_path / "ChatStorage.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        create table ZWACHATSESSION (Z_PK integer primary key, ZPARTNERNAME text,
            ZSESSIONTYPE int, ZUNREADCOUNT int, ZLASTMESSAGEDATE real,
            ZLASTMESSAGETEXT text, ZREMOVED int, ZHIDDEN int);
        create table ZWAMESSAGE (Z_PK integer primary key, ZCHATSESSION int,
            ZMESSAGEDATE real, ZISFROMME int, ZMESSAGETYPE int, ZTEXT text,
            ZGROUPMEMBER int, ZPUSHNAME text);
        create table ZWAGROUPMEMBER (Z_PK integer primary key, ZCONTACTNAME text,
            ZFIRSTNAME text);
    """)
    t = lambda minutes: apple(NOW + timedelta(minutes=minutes))
    con.executemany("insert into ZWACHATSESSION values (?,?,?,?,?,?,?,?)", [
        (1, "Anna", 0, 2, t(5), "Kommst du?", 0, 0),
        (2, "Uni Gruppe", 1, 0, t(3), "Abgabe ist Freitag", 0, 0),
        (3, "Geheim", 0, 1, t(9), "locked", 0, 1),          # hidden (locked) chat
        (4, "Status", 3, 0, t(8), "story", 0, 0),           # status updates
        (5, "Annabell", 0, 0, t(1), "Hi", 0, 0),
    ])
    con.executemany("insert into ZWAGROUPMEMBER values (?,?,?)", [(1, "Ben K.", "Ben")])
    con.executemany("insert into ZWAMESSAGE values (?,?,?,?,?,?,?,?)", [
        (1, 1, t(1), 1, 0, "Treffen wir uns?", None, None),
        (2, 1, t(4), 0, 0, "Ja, um 18 Uhr", None, None),
        (3, 1, t(5), 0, 3, None, None, None),                # voice message
        (4, 2, t(2), 0, 6, "Ben joined", None, None),        # system message
        (5, 2, t(3), 0, 0, "Abgabe ist Freitag", 1, "benny"),
        (6, 2, t(3.5), 0, 1, "Folie 3", None, "Carla"),      # photo with caption
        (7, 3, t(9), 0, 0, "geheim Freitag", None, None),
    ])
    con.commit()
    return WhatsApp(path)


def test_chats_hide_locked_chats_and_status(wa):
    names = [c.name for c in wa.chats()]
    assert names == ["Anna", "Uni Gruppe", "Annabell"]
    assert [c.name for c in wa.chats(unread_only=True)] == ["Anna"]
    assert wa.chats(query="gruppe")[0].kind == "group"


def test_messages_in_order_with_senders(wa):
    name, msgs = wa.messages("Anna")              # exact match beats "Annabell"
    assert name == "Anna"
    assert [(m.sender, m.text) for m in msgs] == [
        ("me", "Treffen wir uns?"), ("Anna", "Ja, um 18 Uhr"),
        ("Anna", "[voice message]")]
    _, group = wa.messages("uni")
    assert [(m.sender, m.text) for m in group] == [
        ("Ben K.", "Abgabe ist Freitag"), ("Carla", "[photo] Folie 3")]


def test_messages_limit_and_since(wa):
    _, msgs = wa.messages("Anna", limit=1)
    assert [m.text for m in msgs] == ["[voice message]"]
    _, msgs = wa.messages("Anna", since=NOW + timedelta(minutes=3))
    assert len(msgs) == 2


def test_ambiguous_or_unknown_chat(wa):
    with pytest.raises(MessengerError, match="Several chats"):
        wa.messages("ann")
    with pytest.raises(MessengerError, match="No chat"):
        wa.messages("Geheim")                     # locked chats stay invisible


def test_search_skips_locked_chats(wa, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW + timedelta(hours=1)
    monkeypatch.setattr(messengers, "datetime", Clock)
    found = wa.search("freitag", days=7)
    assert [(m.chat, m.text) for m in found] == [("Uni Gruppe", "Abgabe ist Freitag")]
    assert wa.search("50%") == []                 # LIKE wildcards are escaped


def test_missing_database(tmp_path):
    with pytest.raises(MessengerError, match="wasn't found"):
        WhatsApp(tmp_path / "nope.sqlite").chats()


def test_long_messages_are_cut():
    m = messengers.Message(NOW, "Anna", "x" * 2000, "Anna")
    assert m.describe().endswith("[…]") and len(m.describe()) < 700


def test_pick_chat():
    chats = [SimpleNamespace(name=n) for n in ("Mama", "Mamas Geburtstag", "Papa")]
    assert pick_chat(chats, "mama").name == "Mama"
    assert pick_chat(chats, "geburt").name == "Mamas Geburtstag"


def test_telegram_message_formatting():
    utc = datetime(2026, 11, 21, 11, 0, tzinfo=timezone.utc)
    base = dict(date=utc, out=False, action=None, voice=None, sticker=None,
                photo=None, video=None, gif=None, document=None, geo=None, poll=None)
    voice = SimpleNamespace(**{**base, "message": "", "voice": object()})
    assert tg_message(voice, "Anna", True).text == "[voice message]"
    mine = SimpleNamespace(**{**base, "message": "Hi", "out": True})
    assert tg_message(mine, "Anna", True).sender == "me"
    service = SimpleNamespace(**{**base, "message": "", "action": object()})
    assert tg_message(service, "Gruppe", False) is None


def test_telegram_needs_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(messengers, "TELEGRAM_CONFIG", tmp_path / "none.json")
    with pytest.raises(MessengerError, match="telegram-login"):
        messengers.telegram_credentials()


def test_telegram_credentials_are_private(tmp_path, monkeypatch):
    monkeypatch.setattr(messengers, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(messengers, "TELEGRAM_CONFIG", tmp_path / "cfg" / "t.json")
    messengers.save_telegram_credentials(123, "abc")
    assert messengers.telegram_credentials() == (123, "abc")
    assert oct((tmp_path / "cfg" / "t.json").stat().st_mode & 0o777) == "0o600"


def test_messenger_tools_are_registered(monkeypatch):
    import importlib
    monkeypatch.setenv("TALK_TOOLS", "whatsapp,telegram")
    import talk_tools
    talk_tools = importlib.reload(talk_tools)
    assert callable(talk_tools.whatsapp_messages)
    assert callable(talk_tools.telegram_messages)
