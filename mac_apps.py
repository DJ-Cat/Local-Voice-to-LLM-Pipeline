"""macOS Calendar and Shortcuts access for the voice assistant's tools.

Calendar uses EventKit (fast, includes repeating events) when the terminal
has calendar access, and falls back to AppleScript, which needs the
"control Calendar" automation permission instead but doesn't expand
repeating events.
"""

import subprocess
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

OSASCRIPT_TIMEOUT = 30


class AppError(RuntimeError):
    pass


@dataclass
class Event:
    start: datetime
    end: datetime
    title: str
    calendar: str
    location: str = ""
    all_day: bool = False

    def describe(self) -> str:
        if self.all_day:
            when = f"{self.start:%a %Y-%m-%d} (all day)"
        else:
            when = f"{self.start:%a %Y-%m-%d %H:%M}–{self.end:%H:%M}"
        where = f" @ {self.location}" if self.location else ""
        return f"{when} | {self.title}{where} [{self.calendar}]"


# ------------------------------------------------------------- EventKit

_EK_NOT_DETERMINED = 0
_EK_FULL_ACCESS = 3      # EKAuthorizationStatusFullAccess (was "Authorized")
_EK_WRITE_ONLY = 4       # "Add Events Only" in System Settings

FULL_ACCESS_HINT = (
    "To read events, set your terminal app to 'Full Access' under System "
    "Settings → Privacy & Security → Calendars (it is currently '{level}').")


def eventkit_status() -> int | None:
    try:
        import EventKit
    except ImportError:
        return None
    return int(EventKit.EKEventStore.authorizationStatusForEntityType_(
        EventKit.EKEntityTypeEvent))


def _eventkit_store(write: bool = False):
    """An EKEventStore with enough access (reading needs full access, creating
    events works with 'Add Events Only'), or None."""
    status = eventkit_status()
    if status is None:
        return None
    import EventKit
    store = EventKit.EKEventStore.alloc().init()
    if status == _EK_FULL_ACCESS or (write and status == _EK_WRITE_ONLY):
        return store
    if status != _EK_NOT_DETERMINED:   # denied, restricted or write-only
        return None
    done, result = threading.Event(), {}

    def callback(granted, error):
        result["granted"] = bool(granted)
        done.set()

    store.requestFullAccessToEventsWithCompletion_(callback)
    done.wait(60)
    return store if result.get("granted") else None


def _nsdate(dt: datetime):
    from Foundation import NSDate
    return NSDate.dateWithTimeIntervalSince1970_(dt.timestamp())


def _pydate(nsdate) -> datetime:
    return datetime.fromtimestamp(nsdate.timeIntervalSince1970())


# ---------------------------------------------------------- AppleScript

_AS_HELPERS = '''
on mkdate(isoText)
    set dt to current date
    set day of dt to 1
    set year of dt to (text 1 thru 4 of isoText) as integer
    set month of dt to (text 6 thru 7 of isoText) as integer
    set day of dt to (text 9 thru 10 of isoText) as integer
    set hours of dt to (text 12 thru 13 of isoText) as integer
    set minutes of dt to (text 15 thru 16 of isoText) as integer
    set seconds of dt to 0
    return dt
end mkdate
on pad(n)
    return text -2 thru -1 of ("0" & (n as integer as string))
end pad
on iso(dt)
    return (year of dt as string) & "-" & my pad(month of dt as integer) & "-" & ¬
        my pad(day of dt) & "T" & my pad(hours of dt) & ":" & my pad(minutes of dt)
end iso
'''

_AS_LIST = _AS_HELPERS + '''
on run argv
    set d0 to my mkdate(item 1 of argv)
    set d1 to my mkdate(item 2 of argv)
    set out to ""
    tell application "Calendar"
        repeat with c in calendars
            set cname to name of c
            repeat with e in (every event of c whose start date < d1 and end date > d0)
                set loc to ""
                try
                    set loc to location of e
                    if loc is missing value then set loc to ""
                end try
                set out to out & my iso(start date of e) & tab & my iso(end date of e) & ¬
                    tab & (summary of e) & tab & cname & tab & loc & tab & ¬
                    (allday event of e as string) & linefeed
            end repeat
        end repeat
    end tell
    return out
end run
'''

_AS_CREATE = _AS_HELPERS + '''
on run argv
    set {theTitle, s, e, calName, loc} to argv
    tell application "Calendar"
        if calName is "" then
            set cal to first calendar whose writable is true
        else
            set cal to calendar calName
        end if
        tell cal to make new event with properties ¬
            {summary:theTitle, start date:my mkdate(s), end date:my mkdate(e), location:loc}
        return name of cal
    end tell
end run
'''


def _osascript(script: str, *args: str) -> str:
    try:
        result = subprocess.run(["osascript", "-", *args], input=script,
                                capture_output=True, text=True,
                                timeout=OSASCRIPT_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise AppError(
            "Calendar did not respond. macOS may be waiting for permission: "
            "allow your terminal under System Settings → Privacy & Security → "
            "Automation (Calendar) or → Calendars.")
    if result.returncode != 0:
        raise AppError(result.stderr.strip() or "osascript failed")
    return result.stdout


def _parse_applescript_events(text: str) -> list[Event]:
    events = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        start, end, title, cal, loc, all_day = parts[:6]
        events.append(Event(datetime.fromisoformat(start), datetime.fromisoformat(end),
                            title, cal, loc, all_day == "true"))
    return events


# ---------------------------------------------------------- calendar API

def list_events(start: datetime, end: datetime) -> tuple[list[Event], str]:
    """Events overlapping [start, end); returns (events, note on the source)."""
    store = _eventkit_store()
    if store is not None:
        pred = store.predicateForEventsWithStartDate_endDate_calendars_(
            _nsdate(start), _nsdate(end), None)
        events = [Event(_pydate(e.startDate()), _pydate(e.endDate()),
                        str(e.title() or ""), str(e.calendar().title()),
                        str(e.location() or ""), bool(e.isAllDay()))
                  for e in store.eventsMatchingPredicate_(pred) or []]
        note = ""
    else:
        status = eventkit_status()
        level = {_EK_WRITE_ONLY: "Add Events Only", 1: "restricted",
                 2: "No Access"}.get(status)
        try:
            events = _parse_applescript_events(_osascript(
                _AS_LIST, f"{start:%Y-%m-%dT%H:%M}", f"{end:%Y-%m-%dT%H:%M}"))
        except AppError as e:
            if level:
                raise AppError(FULL_ACCESS_HINT.format(level=level)) from e
            raise
        note = ("(Read via AppleScript: repeating events only show on their "
                "first date. Give the terminal Calendar access for full results.)")
    events.sort(key=lambda e: e.start)
    return events, note


def create_event(title: str, start: datetime, end: datetime,
                 calendar: str = "", location: str = "") -> str:
    """Create an event; returns the calendar it was added to."""
    store = _eventkit_store(write=True)
    if store is not None:
        import EventKit
        cal = None
        if calendar:
            cal = next((c for c in store.calendarsForEntityType_(
                EventKit.EKEntityTypeEvent) if c.title() == calendar), None)
            if cal is None:
                raise AppError(f"No calendar named {calendar!r}.")
        event = EventKit.EKEvent.eventWithEventStore_(store)
        event.setTitle_(title)
        event.setStartDate_(_nsdate(start))
        event.setEndDate_(_nsdate(end))
        if location:
            event.setLocation_(location)
        event.setCalendar_(cal or store.defaultCalendarForNewEvents())
        ok, error = store.saveEvent_span_error_(event, 0, None)
        if not ok:
            raise AppError(str(error))
        return str(event.calendar().title())
    return _osascript(_AS_CREATE, title, f"{start:%Y-%m-%dT%H:%M}",
                      f"{end:%Y-%m-%dT%H:%M}", calendar, location).strip()


# ------------------------------------------------------------ Shortcuts

def list_shortcuts() -> list[str]:
    result = subprocess.run(["shortcuts", "list"], capture_output=True,
                            text=True, timeout=30)
    if result.returncode != 0:
        raise AppError(result.stderr.strip() or "shortcuts list failed")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def run_shortcut(name: str, input_text: str = "") -> str:
    """Run a shortcut (optionally with text input); returns its text output."""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "output.txt"
        cmd = ["shortcuts", "run", name, "--output-path", str(output),
               "--output-type", "public.plain-text"]
        if input_text:
            input_file = Path(tmp) / "input.txt"
            input_file.write_text(input_text)
            cmd += ["--input-path", str(input_file)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise AppError(f"Shortcut {name!r} took longer than 2 minutes.")
        if result.returncode != 0:
            raise AppError(result.stderr.strip() or f"Shortcut {name!r} failed")
        return output.read_text().strip() if output.exists() else ""
