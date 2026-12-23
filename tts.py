"""Text-to-speech with Piper: voices, sentence splitting and a playback
pipeline that synthesizes the next sentence while the current one plays."""

import queue
import re
import sys
import threading
from pathlib import Path

import numpy as np

VOICES_DIR = Path(__file__).parent / "voices"
DEFAULT_VOICES = {"de": "de_DE-thorsten-high", "en": "en_US-lessac-medium"}
PLAYBACK_SLICE_SECONDS = 0.1   # how quickly an interruption silences playback

# Crude but effective: German text contains these far more often than English.
GERMAN_HINTS = re.compile(
    r"[äöüßÄÖÜ]|\b(und|nicht|ich|das|die|der|ist|ein|eine|mit|für|wie|aber)\b",
    re.IGNORECASE)


# ---------------------------------------------------------------- voices

def list_voices() -> list[str]:
    return sorted(p.stem for p in VOICES_DIR.glob("*.onnx"))


def guess_language(text: str) -> str:
    return "de" if len(GERMAN_HINTS.findall(text)) >= 2 else "en"


def resolve_voice(name: str) -> Path:
    path = Path(name)
    if path.suffix == ".onnx" and path.exists():
        return path
    path = VOICES_DIR / f"{name}.onnx"
    if path.exists():
        return path
    available = ", ".join(list_voices()) or "none downloaded"
    raise SystemExit(
        f"Voice '{name}' not found in {VOICES_DIR} (available: {available}).\n"
        f"Download more with: .venv/bin/python -m piper.download_voices "
        f"NAME --download-dir voices")


def load_voice(name: str):
    from piper import PiperVoice
    return PiperVoice.load(resolve_voice(name))


class VoiceBank:
    """Loads Piper voices lazily and picks one per language."""

    def __init__(self, voice: str | None = None, language: str | None = None):
        self.fixed_voice = voice        # always use this voice
        self.fixed_language = language  # always use this language's voice
        self._cache: dict[str, object] = {}

    def language_for(self, text: str, hint: str | None = None) -> str:
        lang = self.fixed_language or hint
        if lang not in DEFAULT_VOICES:
            lang = guess_language(text)
        return lang

    def voice_for(self, text: str, hint: str | None = None):
        name = self.fixed_voice or DEFAULT_VOICES[self.language_for(text, hint)]
        if name not in self._cache:
            self._cache[name] = load_voice(name)
        return self._cache[name]


# ------------------------------------------------------- text preparation

# Words ending in "." that don't end a sentence (lowercased, without the dot).
ABBREVIATIONS = {
    # German
    "z", "b", "zb", "bzw", "usw", "ca", "dr", "prof", "nr", "str", "evtl",
    "ggf", "inkl", "bspw", "vgl", "sog", "u", "a", "d", "h", "s", "o", "etc",
    "jan", "feb", "mär", "apr", "jun", "jul", "aug", "sep", "sept", "okt",
    "nov", "dez", "mio", "mrd", "hr", "fr", "st",
    # English
    "mr", "mrs", "ms", "vs", "e", "g", "i", "eg", "ie", "approx", "no",
    "jr", "sr", "dept", "est", "fig", "mt",
}

_BOUNDARY = re.compile(r"[.!?…]+[\"'”’»)]*\s+|\n+")
_WORD_BEFORE_DOT = re.compile(r"(\S+)\.\s*$")


def _is_real_boundary(text: str, match: re.Match) -> bool:
    """False when the '.' at a boundary belongs to an abbreviation or an
    ordinal number ('z. B.', 'Dr.', 'am 3. Mai')."""
    token = match.group(0)
    if "\n" in token or not token.lstrip().startswith("."):
        return True
    if token.strip(" \t\"'”’»)") != ".":
        return True              # '...', '?!' etc. always end a sentence
    m = _WORD_BEFORE_DOT.search(text[:match.start() + 1])
    if not m:
        return True
    word = m.group(1).lower().strip("(\"'„“")
    last = word.split(".")[-1]   # 'z.b' -> 'b', 'e.g' -> 'g'
    if last in ABBREVIATIONS or word.replace(".", "") in ABBREVIATIONS:
        return False
    if last.isdigit() and len(last) <= 2:
        return False             # German ordinals / list numbers
    return True


def split_complete(text: str) -> tuple[list[str], str]:
    """Split off complete sentences; returns (sentences, unfinished rest)."""
    sentences = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if not _is_real_boundary(text, match):
            continue
        sentence = text[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    return sentences, text[start:]


def split_sentences(text: str) -> list[str]:
    sentences, rest = split_complete(text)
    return sentences + ([rest.strip()] if rest.strip() else [])


class SentenceSplitter:
    """Feed streamed text; get sentences as soon as they are complete."""

    def __init__(self):
        self.buffer = ""

    def feed(self, text: str) -> list[str]:
        self.buffer += text
        sentences, self.buffer = split_complete(self.buffer)
        return sentences

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer.strip(), ""
        return [rest] if rest else []


_MARKDOWN = [
    (re.compile(r"^\s*(sources?|quellen)\s*:.*$", re.IGNORECASE | re.MULTILINE), ""),
    (re.compile(r"```.*?```", re.DOTALL), " "),       # code blocks
    (re.compile(r"`([^`]*)`"), r"\1"),                 # inline code
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),     # links
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE), ""),  # headings
    (re.compile(r"^\s*[-*+]\s+", re.MULTILINE), ""),   # bullets
    (re.compile(r"(\*\*|__|\*|_)(\S.*?\S|\S)\1"), r"\2"),  # bold/italic
    # bare URLs (keeping punctuation that follows them)
    (re.compile(r"\(?<?https?://[^\s<>()\]]*[^\s<>()\].,;:!?]>?\)?"), ""),
    (re.compile(r"\s+([.,;:!?])"), r"\1"),           # space left before punctuation
]


def clean_for_speech(text: str) -> str:
    """Strip markdown so the voice doesn't read out asterisks and hashes."""
    for pattern, repl in _MARKDOWN:
        text = pattern.sub(repl, text)
    return re.sub(r"[ \t]+", " ", text).strip()


# ------------------------------------------------------------- playback

def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n = int(round(len(audio) * dst_rate / src_rate))
    x_new = np.linspace(0, len(audio) - 1, n)
    return np.interp(x_new, np.arange(len(audio)), audio).astype(np.float32)


class _Start:
    def __init__(self, text):
        self.text = text


class _End:
    pass


class SpeechPipeline:
    """Speaks sentences in order, without gaps between them.

    One thread synthesizes upcoming sentences while another plays the
    current one, so Piper's work overlaps with playback. `interrupt()`
    drops everything queued and silences playback within ~0.1 s.
    """

    def __init__(self, sd, voices: VoiceBank, syn_config=None, device=None,
                 sample_rate: int | None = None, on_sentence=None):
        self.sd = sd
        self.voices = voices
        self.syn_config = syn_config
        self.device = device
        self.sample_rate = sample_rate
        self.on_sentence = on_sentence or (lambda text: None)
        self._text_q: queue.Queue = queue.Queue()
        self._audio_q: queue.Queue = queue.Queue(maxsize=64)
        self._generation = 0
        self._pending = 0
        self._cond = threading.Condition()
        self._closed = False
        self._stream = None
        self._threads: list[threading.Thread] = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self) -> None:
        if self.sample_rate is None:
            self.sample_rate = self.voices.voice_for("", "en").config.sample_rate
        self._stream = self.sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            device=self.device)
        self._stream.start()
        for target in (self._synth_loop, self._play_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

    def close(self) -> None:
        self.wait()
        self._closed = True
        self._text_q.put(None)
        for t in self._threads:
            t.join(timeout=2)
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    # -- public API

    def say(self, text: str, language: str | None = None) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        with self._cond:
            self._pending += 1
            gen = self._generation
        self._text_q.put((gen, text, language))

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._pending > 0

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until everything said so far has been played."""
        with self._cond:
            return self._cond.wait_for(lambda: self._pending == 0, timeout)

    def interrupt(self) -> None:
        with self._cond:
            self._generation += 1
            self._pending = 0
            self._cond.notify_all()
        for q in (self._text_q, self._audio_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    # -- worker threads

    def _current(self, gen: int) -> bool:
        return gen == self._generation

    def _synth_loop(self) -> None:
        while True:
            item = self._text_q.get()
            if item is None:
                self._audio_q.put(None)
                return
            gen, text, language = item
            if not self._current(gen):
                continue
            try:
                voice = self.voices.voice_for(text, language)
                self._audio_q.put((gen, _Start(text)))
                for chunk in voice.synthesize(text, syn_config=self.syn_config):
                    if not self._current(gen):
                        break
                    audio = resample(chunk.audio_float_array,
                                     voice.config.sample_rate, self.sample_rate)
                    self._audio_q.put((gen, audio))
            except Exception as exc:  # keep talking even if one sentence fails
                print(f"  (speech error: {exc})", file=sys.stderr)
            self._audio_q.put((gen, _End()))

    def _play_loop(self) -> None:
        slice_len = int(self.sample_rate * PLAYBACK_SLICE_SECONDS)
        while True:
            item = self._audio_q.get()
            if item is None:
                return
            gen, payload = item
            if not self._current(gen):
                continue
            if isinstance(payload, _Start):
                self.on_sentence(payload.text)
            elif isinstance(payload, _End):
                with self._cond:
                    if self._current(gen) and self._pending > 0:
                        self._pending -= 1
                    self._cond.notify_all()
            else:
                for i in range(0, len(payload), slice_len):
                    if not self._current(gen):
                        break
                    self._stream.write(payload[i:i + slice_len].reshape(-1, 1))
