"""Speech-to-text engines behind one interface.

- 'mlx': mlx-whisper on the Apple Silicon GPU (several times faster).
- 'faster-whisper': CTranslate2 on the CPU, works everywhere.
- 'auto': mlx when it is installed and usable, otherwise faster-whisper.
"""

import platform
from dataclasses import dataclass

import numpy as np

from audio import SAMPLE_RATE

MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3", "turbo"]
ENGINES = ["auto", "mlx", "faster-whisper"]

MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "turbo": "mlx-community/whisper-large-v3-turbo",
}


@dataclass
class Segment:
    start: float
    end: float
    text: str


def mlx_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_engine(engine: str) -> str:
    if engine == "auto":
        return "mlx" if mlx_available() else "faster-whisper"
    if engine == "mlx" and not mlx_available():
        raise SystemExit("mlx-whisper is not available (needs Apple Silicon and "
                         "`pip install mlx-whisper`). Use --engine faster-whisper.")
    return engine


class Transcriber:
    """Loads one Whisper model; `transcribe` is tuned for short live clips."""

    def __init__(self, model_size: str = "base", engine: str = "auto"):
        self.engine = resolve_engine(engine)
        self.model_size = model_size
        if self.engine == "mlx":
            # no "Fetching 4 files" bar on every start (first download is slow
            # but announced by the callers' "Loading Whisper model" line)
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
            import mlx_whisper
            self._mlx = mlx_whisper
            self._repo = MLX_REPOS[model_size]
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            self._vad_options = VadOptions(min_silence_duration_ms=500)
            self._speech_timestamps = get_speech_timestamps
            # load (and on first use download) the weights now, not mid-sentence
            self._mlx_transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "en")
        else:
            from faster_whisper import WhisperModel
            self._fw = WhisperModel(model_size, device="cpu", compute_type="int8")

    @property
    def name(self) -> str:
        return f"{self.model_size} via {self.engine}"

    def _mlx_transcribe(self, audio: np.ndarray, language: str | None, **kw) -> dict:
        return self._mlx.transcribe(
            audio, path_or_hf_repo=self._repo, language=language, verbose=None,
            condition_on_previous_text=False, **kw)

    def _trim_to_speech(self, audio: np.ndarray) -> np.ndarray | None:
        """Cut leading/trailing non-speech so Whisper doesn't hallucinate on it
        (faster-whisper does this itself via vad_filter)."""
        spans = self._speech_timestamps(audio, self._vad_options)
        if not spans:
            return None
        pad = int(0.2 * SAMPLE_RATE)
        return audio[max(0, spans[0]["start"] - pad):spans[-1]["end"] + pad]

    def transcribe(self, audio: np.ndarray, language: str | None = None
                   ) -> tuple[str, str | None]:
        """Transcribe a short clip; returns (text, detected language)."""
        if self.engine == "mlx":
            audio = self._trim_to_speech(audio)
            if audio is None:
                return "", language
            result = self._mlx_transcribe(audio, language, without_timestamps=True)
            return result["text"].strip(), result.get("language") or language
        segments, info = self._fw.transcribe(
            audio, language=language, beam_size=1,
            condition_on_previous_text=False, without_timestamps=True,
            vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language

    def transcribe_long(self, audio: np.ndarray, language: str | None = None):
        """Transcribe a whole recording with timestamps.

        Returns (segments iterator, language, language probability or None).
        """
        if self.engine == "mlx":
            result = self._mlx_transcribe(audio, language)
            segments = (Segment(s["start"], s["end"], s["text"])
                        for s in result["segments"])
            return segments, result.get("language"), None
        segments, info = self._fw.transcribe(audio, language=language, vad_filter=True)
        segments = (Segment(s.start, s.end, s.text) for s in segments)
        return segments, info.language, info.language_probability


def decode_audio(path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32."""
    from faster_whisper.audio import decode_audio as _decode
    return _decode(str(path), sampling_rate=SAMPLE_RATE)
