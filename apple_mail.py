"""Read-only access to the mail in Apple's Mail app.

Reads Mail's own index database ("Envelope Index") and message files under
~/Library/Mail, so it covers every account added to Mail.app and never logs
in anywhere or stores a password. Nothing is changed: messages are not
marked as read, moved or deleted. Needs Full Disk Access for the app ./talk
runs in.
"""

import email
import email.policy
import html
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

MAIL_DIR = Path.home() / "Library" / "Mail"
MAX_LIST = 50
MAX_BODY = 4000          # characters of one email handed to Claude
PREVIEW = 160

# mailboxes left out unless asked for by name
_SKIPPED = ("trash", "junk", "spam", "deleted", "papierkorb", "werbung",
            "gelöscht", "drafts", "entwürfe", "outbox")
_INBOX = ("inbox", "posteingang")


class MailError(RuntimeError):
    pass


@dataclass
class Mail:
    id: int
    time: datetime
    sender: str
    subject: str
    mailbox: str
    unread: bool
    preview: str = ""

    def describe(self) -> str:
        flag = " (unread)" if self.unread else ""
        preview = " ".join(self.preview.split())
        preview = f" — {preview[:PREVIEW]}" if preview else ""
        return (f"#{self.id} [{self.time:%a %d.%m. %H:%M}]{flag} {self.sender}: "
                f"{self.subject or '(no subject)'} [{self.mailbox}]{preview}")


def _mailbox_name(url: str) -> str:
    """'imap://UUID/INBOX' -> 'INBOX', 'imap://UUID/Work/Projects' -> 'Work/Projects'."""
    return unquote(urlparse(url).path.strip("/")) or url


def _is_skipped(url: str) -> bool:
    name = _mailbox_name(url).casefold()
    return any(word in name for word in _SKIPPED) or "sent" in name.split("/")[-1] \
        or "gesendet" in name


def _is_inbox(url: str) -> bool:
    return _mailbox_name(url).split("/")[-1].casefold() in _INBOX


def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def html_to_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_emlx(data: bytes) -> str:
    """Plain text of an .emlx file (byte count line, RFC 822 message, plist)."""
    first, _, rest = data.partition(b"\n")
    try:
        raw = rest[:int(first.strip())]
    except ValueError:
        raw = data
    msg = email.message_from_bytes(raw, policy=email.policy.default)
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        text = part.get_content()
    except (LookupError, ValueError):
        text = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
    return html_to_text(text) if part.get_content_type() == "text/html" else text.strip()


def strip_quoted(text: str) -> str:
    """Drop the quoted earlier conversation below a reply."""
    lines = []
    for line in text.splitlines():
        if line.startswith(">") or re.match(
                r"^(On .+ wrote:|Am .+ schrieb .+:|-{2,} ?(Original|Ursprüngliche) "
                r"(Message|Nachricht) ?-{2,})\s*$", line.strip()):
            break
        lines.append(line)
    return "\n".join(lines).strip() or text.strip()


class AppleMail:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or MAIL_DIR)

    # ------------------------------------------------------------ database

    def _version_dir(self) -> Path:
        try:
            versions = sorted((p for p in self.root.glob("V*")
                               if (p / "MailData" / "Envelope Index").exists()),
                              key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 0)
        except PermissionError:
            raise MailError(self._permission_hint())
        if not versions:
            try:
                next(self.root.iterdir(), None)
            except PermissionError:
                raise MailError(self._permission_hint())
            except FileNotFoundError:
                pass
            raise MailError("Apple Mail's data wasn't found. Is Mail.app set up "
                            "with your accounts?")
        return versions[-1]

    @staticmethod
    def _permission_hint() -> str:
        return ("No access to Apple Mail's data. Give the app ./talk runs in "
                "Full Disk Access (System Settings → Privacy & Security).")

    def _connect(self) -> sqlite3.Connection:
        path = self._version_dir() / "MailData" / "Envelope Index"
        try:
            con = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
            con.execute("select 1 from messages limit 1")
        except sqlite3.OperationalError as e:
            if "unable to open" in str(e) or "authoriz" in str(e):
                raise MailError(self._permission_hint())
            raise MailError(f"Can't read Apple Mail's database: {e}")
        return con

    _SELECT = (
        "select m.ROWID, m.date_received, a.address, a.comment, s.subject, "
        "mb.url, m.read, su.summary from messages m "
        "left join addresses a on a.ROWID = m.sender "
        "left join subjects s on s.ROWID = m.subject "
        "left join summaries su on su.ROWID = m.summary "
        "join mailboxes mb on mb.ROWID = m.mailbox "
        "where coalesce(m.deleted, 0) = 0")

    @staticmethod
    def _mail(row) -> Mail:
        rowid, received, address, name, subject, url, read, summary = row
        sender = (f"{name} <{address}>" if name and address
                  else name or address or "unknown sender")
        return Mail(rowid, datetime.fromtimestamp(received or 0), sender,
                    subject or "", _mailbox_name(url), not read, summary or "")

    def _query(self, where: str, params: list, limit: int,
               mailbox_filter=None) -> list[Mail]:
        limit = max(1, min(limit, MAX_LIST))
        with self._connect() as con:
            rows = con.execute(self._SELECT + where + " order by m.date_received desc",
                               params)
            found = []
            for row in rows:
                if mailbox_filter and not mailbox_filter(row[5]):
                    continue
                found.append(self._mail(row))
                if len(found) >= limit:
                    break
        return found

    # ------------------------------------------------------------- reading

    def inbox(self, unread_only: bool = False, limit: int = 15,
              days: int = 0, mailbox: str = "") -> list[Mail]:
        """Newest mails in the inboxes of all accounts (or in `mailbox`)."""
        where, params = "", []
        if unread_only:
            where += " and coalesce(m.read, 0) = 0"
        if days:
            where += " and m.date_received >= ?"
            params.append((datetime.now() - timedelta(days=days)).timestamp())
        wanted = mailbox.strip().casefold()
        keep = ((lambda url: wanted in _mailbox_name(url).casefold()) if wanted
                else _is_inbox)
        return self._query(where, params, limit, keep)

    def search(self, text: str = "", sender: str = "", days: int = 30,
               limit: int = 20) -> list[Mail]:
        """Mails whose sender, subject or preview contains the words given."""
        where, params = " and m.date_received >= ?", [
            (datetime.now() - timedelta(days=max(1, days))).timestamp()]
        if text:
            where += (" and (s.subject like ? escape '\\' or su.summary like ? "
                      "escape '\\' or a.address like ? escape '\\' or "
                      "a.comment like ? escape '\\')")
            params += [_like(text)] * 4
        if sender:
            where += " and (a.address like ? escape '\\' or a.comment like ? escape '\\')"
            params += [_like(sender)] * 2
        if not (text or sender):
            raise MailError("Say what to search for (words or a sender).")
        return self._query(where, params, limit, lambda url: not _is_skipped(url))

    def read(self, mail_id: int) -> tuple[Mail, str]:
        """One mail and its text (quoted replies removed, shortened)."""
        with self._connect() as con:
            row = con.execute(self._SELECT + " and m.ROWID = ?", [mail_id]).fetchone()
        if row is None:
            raise MailError(f"No mail #{mail_id}.")
        mail = self._mail(row)
        path = self._find_file(mail_id, row[5])
        body = strip_quoted(parse_emlx(path.read_bytes())) if path else ""
        if not body:
            body = mail.preview or "(The text of this mail isn't downloaded to this Mac.)"
        if len(body) > MAX_BODY:
            body = body[:MAX_BODY] + " […]"
        return mail, body

    def _find_file(self, mail_id: int, url: str) -> Path | None:
        """The .emlx file of a mail, looked for in its mailbox's folder first."""
        base = self._version_dir()
        parsed = urlparse(url)
        names = [p for p in unquote(parsed.path).strip("/").split("/") if p]
        folders = []
        if names:
            folders.append(base.joinpath(parsed.netloc, *(n + ".mbox" for n in names)))
        folders.append(base)
        patterns = (f"{mail_id}.emlx", f"{mail_id}.partial.emlx")
        for folder in folders:
            if not folder.is_dir():
                continue
            for pattern in patterns:
                for path in folder.rglob(pattern):
                    return path
        return None
