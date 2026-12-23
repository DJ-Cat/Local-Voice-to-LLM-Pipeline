import importlib
import sqlite3
from datetime import datetime, timedelta

import pytest

import apple_mail
from apple_mail import AppleMail, MailError, html_to_text, parse_emlx, strip_quoted

NOW = datetime.now().replace(microsecond=0)
ACCOUNT = "1A2B-ACCOUNT"


def emlx(message: str) -> bytes:
    raw = message.replace("\n", "\r\n").encode()
    return f"{len(raw)}\n".encode() + raw + b"<?xml version=\"1.0\"?><plist/>"


@pytest.fixture
def mail(tmp_path):
    """A Mail folder with the Envelope Index schema and one .emlx file."""
    data = tmp_path / "V10" / "MailData"
    data.mkdir(parents=True)
    con = sqlite3.connect(data / "Envelope Index")
    con.executescript("""
        create table messages (ROWID integer primary key, sender int, subject int,
            summary int, date_received int, mailbox int, read int, deleted int);
        create table addresses (ROWID integer primary key, address text, comment text);
        create table subjects (ROWID integer primary key, subject text);
        create table summaries (ROWID integer primary key, summary text);
        create table mailboxes (ROWID integer primary key, url text);
    """)
    con.executemany("insert into mailboxes values (?,?)", [
        (1, f"imap://{ACCOUNT}/INBOX"), (2, f"imap://{ACCOUNT}/Trash"),
        (3, f"imap://{ACCOUNT}/Uni/Kurse"), (4, f"imap://{ACCOUNT}/Sent%20Messages")])
    con.executemany("insert into addresses values (?,?,?)", [
        (1, "anna@example.org", "Anna Berg"), (2, "news@shop.example", ""),
        (3, "prof@uni.example", "Prof. Klein")])
    con.executemany("insert into subjects values (?,?)", [
        (1, "Treffen am Freitag"), (2, "50% Rabatt"), (3, "Abgabe Übung 3"),
        (4, "Alte Rechnung")])
    con.executemany("insert into summaries values (?,?)", [
        (1, "Hast du Freitag Zeit?"), (2, "Nur heute"), (3, "Bitte bis Montag")])
    ts = lambda hours: int((NOW - timedelta(hours=hours)).timestamp())
    con.executemany("insert into messages values (?,?,?,?,?,?,?,?)", [
        (101, 1, 1, 1, ts(1), 1, 0, 0),
        (102, 2, 2, 2, ts(2), 1, 1, 0),
        (103, 3, 3, 3, ts(3), 3, 0, 0),
        (104, 2, 4, None, ts(4), 2, 1, 0),       # in the trash
        (105, 1, 1, None, ts(5), 1, 0, 1),       # deleted
        (106, 1, 1, None, ts(400), 4, 1, 0),     # sent, two weeks old
    ])
    con.commit()
    messages = (tmp_path / "V10" / ACCOUNT / "INBOX.mbox" / "STORE-UUID" / "Data"
                / "Messages")
    messages.mkdir(parents=True)
    (messages / "101.emlx").write_bytes(emlx(
        "From: Anna Berg <anna@example.org>\nSubject: Treffen am Freitag\n"
        "Content-Type: text/plain; charset=utf-8\n\n"
        "Hast du Freitag Zeit? Wir könnten um 18 Uhr essen.\n\n"
        "Am 20.11.2026 schrieb Ich <me@example.org>:\n> alte Nachricht\n"))
    return AppleMail(tmp_path)


def test_inbox_lists_all_inboxes_newest_first(mail):
    found = mail.inbox()
    assert [m.id for m in found] == [101, 102]
    assert found[0].sender == "Anna Berg <anna@example.org>"
    assert found[0].unread and not found[1].unread
    assert [m.id for m in mail.inbox(unread_only=True)] == [101]
    assert [m.id for m in mail.inbox(mailbox="kurse")] == [103]


def test_describe(mail):
    line = mail.inbox(limit=1)[0].describe()
    assert line.startswith("#101 [")
    assert "(unread) Anna Berg <anna@example.org>: Treffen am Freitag [INBOX]" in line
    assert line.endswith("— Hast du Freitag Zeit?")


def test_search_skips_trash_sent_and_deleted(mail):
    assert [m.id for m in mail.search("freitag")] == [101]
    assert [m.id for m in mail.search(sender="klein")] == [103]
    assert [m.id for m in mail.search("50%")] == [102]       # % is literal
    assert mail.search("rechnung") == []
    assert [m.id for m in mail.search(sender="anna", days=30)] == [101]
    with pytest.raises(MailError):
        mail.search()


def test_read_finds_the_file_and_drops_quotes(mail):
    found, body = mail.read(101)
    assert found.subject == "Treffen am Freitag"
    assert body == "Hast du Freitag Zeit? Wir könnten um 18 Uhr essen."
    _, body = mail.read(103)                       # no file: falls back to preview
    assert body == "Bitte bis Montag"
    with pytest.raises(MailError, match="No mail"):
        mail.read(999)


def test_missing_mail_data(tmp_path):
    with pytest.raises(MailError, match="wasn't found"):
        AppleMail(tmp_path).inbox()


def test_html_mail():
    data = emlx("Subject: x\nContent-Type: text/html; charset=utf-8\n\n"
                "<html><head><style>p{}</style></head><body><p>Hallo&nbsp;Welt</p>"
                "<p>Zweite<br>Zeile</p></body></html>\n")
    assert parse_emlx(data) == "Hallo Welt\nZweite\nZeile"
    assert html_to_text("<b>a</b> &amp; b") == "a & b"


def test_strip_quoted_keeps_text_without_quotes():
    assert strip_quoted("> only a quote") == "> only a quote"
    assert strip_quoted("Ja.\nOn Mon, Anna wrote:\n> x") == "Ja."


def test_mail_tools(mail, monkeypatch):
    monkeypatch.setenv("TALK_TOOLS", "mail")
    monkeypatch.setattr(apple_mail, "MAIL_DIR", mail.root)
    import talk_tools
    tools = importlib.reload(talk_tools)
    assert tools.mail_inbox().startswith("#101")
    assert "Bitte bis Montag" in tools.mail_read(103)
    assert tools.mail_read(999) == "Error: No mail #999."
    assert tools.mail_search("nichts") == "No matching emails."
