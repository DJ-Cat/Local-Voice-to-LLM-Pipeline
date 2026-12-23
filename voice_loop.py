#!/usr/bin/env python3
"""Voice conversation with Claude: microphone -> Whisper -> Claude -> Piper.

Speak into the microphone; when you pause, your words are transcribed and
sent to Claude, and the answer is spoken back. The reply streams sentence
by sentence and the next sentence is synthesized while the current one
plays, so Claude starts talking early and without gaps. With --barge-in
you can interrupt Claude by talking (use headphones).

Speech recognition and speech synthesis run locally; only the conversation
text goes to Claude — either through the Claude API (credentials needed)
or through the logged-in `claude` CLI. Picked automatically, or force one
with --backend.

Usage:
    python voice_loop.py                 # start a conversation
    python voice_loop.py -l de           # lock the transcription language
    python voice_loop.py --barge-in      # interrupt Claude by speaking
    python voice_loop.py --tools web,calendar   # let Claude search and check your calendar
    python voice_loop.py --tools code --code-dir ~/Projects/app  # coding agents
    python voice_loop.py --text "Hallo"  # one typed exchange, no microphone
"""

import argparse
import contextlib
import collections
import queue
import sys
import threading
import time

from audio import (BLOCK_SECONDS, Microphone, VoiceDetector, calibrate,
                   parse_device, record_utterance)
from llm import (DEFAULT_EFFORT, DEFAULT_FILE_DIRS, DEFAULT_MODEL, EFFORTS,
                 TOOL_NAMES, BackendError, make_backend)
from stt import ENGINES, MODEL_SIZES
from tts import DEFAULT_VOICES, SentenceSplitter, SpeechPipeline, VoiceBank

BARGE_IN_SECONDS = 0.3        # this much continuous speech interrupts Claude
BARGE_IN_KEEP_SECONDS = 1.0   # audio kept from before the interruption
ECHO_TAIL_SECONDS = 0.15      # ignore the mic briefly after Claude stops


class BargeInWatcher(threading.Thread):
    """While Claude speaks, listens for the user talking over it."""

    def __init__(self, mic: Microphone, detector: VoiceDetector, on_barge_in):
        super().__init__(daemon=True)
        self.mic = mic
        self.detector = detector
        self.on_barge_in = on_barge_in
        self.stop_event = threading.Event()
        self.triggered = threading.Event()
        self.recent: collections.deque = collections.deque(
            maxlen=int(BARGE_IN_KEEP_SECONDS / BLOCK_SECONDS))

    def run(self) -> None:
        self.mic.drain()
        self.detector.reset()
        needed = max(1, round(BARGE_IN_SECONDS / BLOCK_SECONDS))
        run = 0
        while not self.stop_event.is_set():
            block = self.mic.read(timeout=0.1)
            if block is None:
                continue
            self.recent.append(block)
            run = run + 1 if self.detector.is_speech(block) else 0
            if run >= needed:
                self.triggered.set()
                self.on_barge_in()
                return

    def stop(self) -> list:
        self.stop_event.set()
        self.join(timeout=1)
        return list(self.recent) if self.triggered.is_set() else []


def exchange(user_text: str, language: str | None, backend,
             speech: SpeechPipeline, mic: Microphone | None = None,
             detector: VoiceDetector | None = None, barge_in: bool = False) -> list:
    """Send one user turn to Claude and speak the reply.

    Returns audio blocks the user spoke while interrupting (empty if not).
    """
    print("Claude:")
    watcher = None
    if barge_in and mic is not None:
        def interrupt():
            speech.interrupt()
            backend.cancel()
        watcher = BargeInWatcher(mic, detector, interrupt)
        watcher.start()

    splitter = SentenceSplitter()
    try:
        for piece in backend.stream_reply(user_text, language):
            if watcher is not None and watcher.triggered.is_set():
                break
            for sentence in splitter.feed(piece):
                speech.say(sentence, language)
        for sentence in splitter.flush():
            speech.say(sentence, language)
    except BackendError as e:
        print(f"  ({backend.name} error: {e} — try again)")
    finally:
        # wait for playback to finish — or for the user to interrupt it
        while not speech.wait(timeout=0.05):
            if watcher is not None and watcher.triggered.is_set():
                break

    if watcher is not None:
        preroll = watcher.stop()
        if preroll:
            speech.interrupt()
            print("  (interrupted)")
            return preroll
    if mic is not None:
        time.sleep(ECHO_TAIL_SECONDS)
        mic.drain()   # don't transcribe Claude's own voice
    return []


TOOL_LABELS = {
    "WebSearch": "searching the web", "WebFetch": "reading a web page",
    "Read": "reading a file", "Grep": "searching files", "Glob": "looking for files",
    "calendar_events": "checking the calendar",
    "propose_calendar_event": "preparing a calendar event",
    "list_shortcuts": "listing shortcuts", "propose_shortcut": "preparing a shortcut",
    "confirm_action": "carrying it out", "cancel_action": "cancelling",
    "whatsapp_chats": "looking at WhatsApp", "whatsapp_messages": "reading WhatsApp",
    "whatsapp_search": "searching WhatsApp", "telegram_chats": "looking at Telegram",
    "telegram_messages": "reading Telegram", "telegram_search": "searching Telegram",
    "mail_inbox": "checking mail", "mail_search": "searching mail",
    "mail_read": "reading an email",
    "coding_projects": "looking at your projects",
    "propose_coding_task": "preparing a coding task",
    "coding_tasks": "checking the coding tasks",
    "coding_task_result": "reading a coding result",
    "open_coding_task": "opening the coding window",
    "stop_coding_task": "stopping a coding task",
}


def describe_tool(name: str) -> str:
    return TOOL_LABELS.get(name.removeprefix("mcp__talk__"), f"using {name}")


CODING_NOTICES = {
    "de": {"done": "Die Coding-Aufgabe „{}“ ist fertig.",
           "needs you": "Die Coding-Aufgabe „{}“ braucht dich in ihrem Fenster."},
    "en": {"done": "The coding task “{}” is done.",
           "needs you": "The coding task “{}” needs you in its window."},
}


class CodingMonitor:
    """Polls ./talk's coding agents in the background and queues a notice
    whenever one finishes or waits for the user."""

    def __init__(self, interval: float = 5.0):
        import coding
        self.watcher = coding.Watcher()
        self.interval = interval
        self.notices: queue.Queue = queue.Queue()
        self.notes: list[str] = []       # told to Claude with the next turn
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            for agent, state in self.watcher.changes():
                self.notices.put((agent.title, state))
            self._stop.wait(self.interval)

    def pending(self) -> bool:
        return not self.notices.empty()

    def take(self, language: str | None) -> list[str]:
        texts = CODING_NOTICES.get(language or "", CODING_NOTICES["en"])
        out = []
        while not self.notices.empty():
            title, state = self.notices.get_nowait()
            out.append(texts[state].format(title))
            self.notes.append(f"coding task '{title}' is now {state}")
        return out

    def note_for_claude(self) -> str:
        if not self.notes:
            return ""
        note = "(Meanwhile: " + "; ".join(self.notes) + ".) "
        self.notes.clear()
        return note


def parse_tools(value: str) -> set[str]:
    names = {t.strip() for t in value.split(",") if t.strip()}
    if "all" in names:
        return set(TOOL_NAMES)
    unknown = names - set(TOOL_NAMES)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown tool(s): {', '.join(sorted(unknown))} "
            f"(choose from {', '.join(TOOL_NAMES)}, all)")
    return names


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Talk with Claude by voice (Whisper + Claude + Piper).")
    parser.add_argument("-m", "--model", default="base", choices=MODEL_SIZES,
                        help="Whisper model size (default: base)")
    parser.add_argument("--engine", default="auto", choices=ENGINES,
                        help="speech recognition engine (default: auto — mlx "
                             "on Apple Silicon, otherwise faster-whisper)")
    parser.add_argument("-l", "--language", choices=sorted(DEFAULT_VOICES),
                        help="lock transcription and voice language "
                             "(default: auto-detect)")
    parser.add_argument("--backend", choices=["auto", "api", "cli"], default="auto",
                        help="'api' uses Anthropic API credentials, 'cli' the "
                             "logged-in claude CLI (default: api if "
                             "credentials exist, otherwise cli)")
    parser.add_argument("--claude-model", default=None,
                        help=f"Claude model (default: {DEFAULT_MODEL} on the api "
                             "backend, your CLI default on the cli backend; "
                             "or set TALK_CLAUDE_MODEL)")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS,
                        help=f"how hard Claude thinks; lower answers sooner "
                             f"(default: {DEFAULT_EFFORT})")
    parser.add_argument("-r", "--rate", type=float, default=1.0,
                        help="speaking speed, higher is faster (default: 1.0)")
    parser.add_argument("-d", "--device", default=None,
                        help="input device name or index (default: system default)")
    parser.add_argument("--output-device", default=None,
                        help="output device name or index (default: system default)")
    parser.add_argument("--vad", choices=["silero", "rms"], default="silero",
                        help="speech detection: 'silero' neural VAD (robust to "
                             "noise) or 'rms' loudness gate (default: silero)")
    parser.add_argument("--gate", type=float, default=None,
                        help="loudness threshold for --vad rms (default: "
                             "measured from room noise at startup)")
    parser.add_argument("--pause", type=float, default=0.9,
                        help="seconds of silence that end your turn (default: 0.9)")
    parser.add_argument("--barge-in", action="store_true",
                        help="interrupt Claude by speaking (use headphones, "
                             "or Claude's voice will interrupt itself)")
    parser.add_argument("--tools", type=parse_tools, default=set(),
                        help="let Claude use tools, comma-separated: "
                             f"{', '.join(TOOL_NAMES)} or 'all' (cli backend; "
                             "default: none)")
    parser.add_argument("--files-dir", action="append", default=None,
                        metavar="DIR",
                        help="folder the 'files' tool may read (repeatable; "
                             f"default: {', '.join(DEFAULT_FILE_DIRS)})")
    parser.add_argument("--allow-shortcut", action="append", default=[],
                        metavar="NAME",
                        help="a macOS Shortcut Claude may run after you agree "
                             "(repeatable; for --tools shortcuts)")
    parser.add_argument("--code-dir", action="append", default=[], metavar="DIR",
                        help="project folder coding agents may work in "
                             "(repeatable; the first is the default; for "
                             "--tools code)")
    parser.add_argument("--code-permission-mode", default="acceptEdits",
                        choices=["default", "acceptEdits", "auto", "plan"],
                        help="permission mode of coding agents (default: "
                             "acceptEdits — edits run, commands ask in the "
                             "agent's window)")
    parser.add_argument("--text", default=None,
                        help="send one typed message instead of using the mic "
                             "(for testing)")
    args = parser.parse_args()
    if "code" in args.tools and not args.code_dir:
        parser.error("--tools code needs at least one --code-dir PROJECT_FOLDER")

    import sounddevice as sd
    from piper.config import SynthesisConfig

    backend = make_backend(args.backend, args.claude_model, args.effort,
                           tools=args.tools, file_dirs=args.files_dir,
                           allowed_shortcuts=args.allow_shortcut,
                           code_dirs=args.code_dir,
                           code_permission_mode=args.code_permission_mode)
    if backend.name == "cli":
        print("(using the claude CLI)")
    if args.tools:
        print(f"(tools: {', '.join(sorted(args.tools))})")
        backend.on_tool = lambda name: print(f"  ({describe_tool(name)}…)", flush=True)

    voices = VoiceBank(language=args.language)
    for lang in [args.language] if args.language else DEFAULT_VOICES:
        voices.voice_for("", lang)   # load now, not in the middle of a reply
    speech = SpeechPipeline(
        sd, voices, SynthesisConfig(length_scale=1.0 / args.rate),
        device=parse_device(args.output_device),
        on_sentence=lambda text: print(f"  {text}", flush=True))

    with speech:
        if args.text:
            print(f"You: {args.text}")
            exchange(args.text, args.language, backend, speech)
            return 0

        from stt import Transcriber
        print(f"Loading Whisper model '{args.model}'...")
        transcriber = Transcriber(args.model, args.engine)
        detector = VoiceDetector(args.vad, gate=args.gate)
        language = args.language

        monitor = CodingMonitor() if "code" in args.tools else None
        with Microphone(sd, parse_device(args.device)) as mic, \
                (monitor or contextlib.nullcontext()):
            calibrate(mic, detector)
            print(f"Speech recognition: {transcriber.name}. "
                  "Say something — Claude answers out loud. Ctrl+C to stop.\n")
            preroll: list = []
            try:
                while True:
                    print("🎤 listening...", end="\r", flush=True)
                    audio = record_utterance(
                        mic, detector, args.pause, preroll,
                        should_yield=monitor.pending if monitor else None)
                    if audio is None:            # a coding task changed state
                        for notice in monitor.take(language):
                            print(f"\033[K  🛠  {notice}")
                            speech.say(notice, language)
                        speech.wait()
                        time.sleep(ECHO_TAIL_SECONDS)
                        mic.drain()
                        continue
                    user_text, detected = transcriber.transcribe(audio, language)
                    preroll = []
                    if not user_text:
                        continue
                    if language is None and detected in DEFAULT_VOICES:
                        language = detected   # lock: no detection lag from now on
                    print(f"\033[KYou: {user_text}")
                    if monitor:
                        user_text = monitor.note_for_claude() + user_text
                    preroll = exchange(user_text, language or detected, backend,
                                       speech, mic, detector, args.barge_in)
                    print()
            except KeyboardInterrupt:
                speech.interrupt()
                backend.cancel()
                print("\nBye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
