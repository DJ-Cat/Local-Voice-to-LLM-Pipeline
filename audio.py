"""Microphone input, speech detection and utterance endpointing.

Shared by ./live and ./talk. Audio is mono float32 at 16 kHz (Whisper's
native rate), delivered in blocks of three Silero VAD frames (96 ms).
"""

import queue
import time

import numpy as np

SAMPLE_RATE = 16000              # Whisper's native sample rate
VAD_FRAME = 512                  # Silero VAD works on 512-sample frames at 16 kHz
BLOCK_SIZE = 3 * VAD_FRAME       # 96 ms per mic block
BLOCK_SECONDS = BLOCK_SIZE / SAMPLE_RATE
LEAD_SILENCE_KEEP = 0.5          # seconds of audio kept before speech starts
MAX_UTTERANCE_SECONDS = 28.0     # stay under Whisper's 30 s window
VAD_WINDOW_FRAMES = 16           # ~0.5 s of context for each Silero call


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block ** 2))) if block.size else 0.0


def parse_device(value: str | None) -> str | int | None:
    """sounddevice accepts a device index or (part of) a device name."""
    if value is not None and value.isdigit():
        return int(value)
    return value


class Microphone:
    """A mic stream that stays open; blocks pile up in a queue until read."""

    def __init__(self, sd, device=None):
        self.blocks: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=BLOCK_SIZE, device=device, callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        self.blocks.put(indata[:, 0].copy())

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        try:
            return self.blocks.get(timeout=timeout)
        except queue.Empty:
            return None

    def read_available(self) -> list[np.ndarray]:
        """Everything queued right now, without waiting (at least one block)."""
        out = [self.blocks.get()]
        while True:
            try:
                out.append(self.blocks.get_nowait())
            except queue.Empty:
                return out

    def drain(self) -> None:
        """Throw away whatever was recorded so far (e.g. our own speech)."""
        while True:
            try:
                self.blocks.get_nowait()
            except queue.Empty:
                return


class VoiceDetector:
    """Decides whether a mic block contains speech.

    mode 'silero': a small neural VAD (bundled with faster-whisper) that
    ignores fans, typing and other steady noise. mode 'rms': a plain loudness
    threshold; without an explicit `gate` it is set from the room's noise
    level by `calibrate()`.
    """

    def __init__(self, mode: str = "silero", gate: float | None = None,
                 threshold: float = 0.5):
        self.mode = mode
        self.gate = gate
        self.threshold = threshold
        self._model = None
        self._window = np.zeros(0, dtype=np.float32)
        if mode == "silero":
            from faster_whisper.vad import get_vad_model
            self._model = get_vad_model()

    def calibrate(self, noise: np.ndarray) -> None:
        """Set the RMS gate from a stretch of room noise (rms mode only)."""
        if self.mode == "rms" and self.gate is None:
            self.gate = max(0.004, rms(noise) * 3.0)

    def reset(self) -> None:
        self._window = np.zeros(0, dtype=np.float32)

    def speech_probability(self, block: np.ndarray) -> float:
        n = len(block) - len(block) % VAD_FRAME
        if n == 0:
            return 0.0
        window = np.concatenate([self._window, block[-n:]])
        self._window = window[-VAD_WINDOW_FRAMES * VAD_FRAME:]
        probs = self._model(self._window).ravel()
        return float(probs[-(n // VAD_FRAME):].max())

    def is_speech(self, block: np.ndarray) -> bool:
        if self.mode == "silero":
            return self.speech_probability(block) >= self.threshold
        return rms(block) >= (self.gate if self.gate is not None else 0.006)


class Utterance:
    """Collects mic blocks into one utterance: starts at speech, ends after
    `pause` seconds of silence (or at the length limit)."""

    def __init__(self, pause: float, max_seconds: float = MAX_UTTERANCE_SECONDS,
                 lead_seconds: float = LEAD_SILENCE_KEEP):
        self.pause = pause
        self.max_samples = int(SAMPLE_RATE * max_seconds)
        self.lead_samples = int(SAMPLE_RATE * lead_seconds)
        self.reset()

    def reset(self) -> None:
        self.audio = np.zeros(0, dtype=np.float32)
        self.has_speech = False
        self.trailing_silence = 0.0

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    def add(self, block: np.ndarray, speech: bool) -> bool:
        """Add a block; returns True once the utterance is complete."""
        self.audio = np.concatenate([self.audio, block])
        if speech:
            self.has_speech = True
            self.trailing_silence = 0.0
        else:
            self.trailing_silence += len(block) / SAMPLE_RATE
        if not self.has_speech:
            # keep only a short lead-in so silence never accumulates
            self.audio = self.audio[-self.lead_samples:]
            return False
        return (self.trailing_silence >= self.pause
                or len(self.audio) >= self.max_samples)


def calibrate(mic: Microphone, detector: VoiceDetector, seconds: float = 0.5) -> None:
    """Listen to the room briefly so the detector knows the noise floor."""
    if detector.mode != "rms" or detector.gate is not None:
        return
    blocks = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        block = mic.read(timeout=seconds)
        if block is not None:
            blocks.append(block)
    if blocks:
        detector.calibrate(np.concatenate(blocks))


def record_utterance(mic: Microphone, detector: VoiceDetector, pause: float,
                     preroll: list[np.ndarray] | None = None,
                     should_yield=None) -> np.ndarray | None:
    """Block until one complete utterance has been spoken and return it.

    `preroll` is audio captured earlier that already contains speech (for
    example when the user interrupted the assistant). `should_yield()` is
    checked while nobody speaks; when it returns True, None is returned so
    the caller can say something first.
    """
    utt = Utterance(pause)
    detector.reset()
    for block in preroll or []:
        utt.add(block, True)
    while True:
        block = mic.read()
        if utt.add(block, detector.is_speech(block)):
            return utt.audio
        if should_yield is not None and not utt.has_speech and should_yield():
            return None
