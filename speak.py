#!/usr/bin/env python3
"""Text-to-speech using Piper (runs locally) — the voice counterpart to ./live.

Reads text from arguments or stdin and speaks it through the speakers.
When reading from a pipe, each line is spoken as soon as it arrives, so a
program (e.g. an AI) can stream its answer and be heard while still "typing".

Usage:
    python speak.py "Hallo, wie geht es dir?"      # speak one sentence (auto voice)
    python speak.py -l en "Hello there"            # force the English voice
    echo "Guten Morgen" | python speak.py          # read from a pipe
    some_ai_program | python speak.py              # speak an AI's answer live
    python speak.py -o answer.wav "Hallo"          # write a .wav instead of playing
    python speak.py --list-voices                  # show downloaded voices
"""

import argparse
import re
import sys
import wave
from pathlib import Path

VOICES_DIR = Path(__file__).parent / "voices"
DEFAULT_VOICES = {"de": "de_DE-thorsten-high", "en": "en_US-lessac-medium"}

# Crude but effective: German text contains these far more often than English.
GERMAN_HINTS = re.compile(
    r"[äöüßÄÖÜ]|\b(und|nicht|ich|das|die|der|ist|ein|eine|mit|für|wie|aber)\b",
    re.IGNORECASE)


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
    sys.exit(f"Voice '{name}' not found in {VOICES_DIR} (available: {available}).\n"
             f"Download more with: .venv/bin/python -m piper.download_voices "
             f"NAME --download-dir voices")


def load_voice(name: str):
    from piper import PiperVoice
    return PiperVoice.load(resolve_voice(name))


def speak(voice, text: str, syn_config, stream) -> None:
    for chunk in voice.synthesize(text, syn_config=syn_config):
        stream.write(chunk.audio_float_array.reshape(-1, 1))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local text-to-speech with Piper. Text comes from "
                    "arguments or stdin (one line at a time when piped).")
    parser.add_argument("text", nargs="*", help="text to speak (default: read stdin)")
    parser.add_argument("-v", "--voice", default=None,
                        help="voice name from ./voices or path to a .onnx model "
                             "(default: pick by language)")
    parser.add_argument("-l", "--language", choices=sorted(DEFAULT_VOICES),
                        help="pick the default voice for this language "
                             "(default: guess from the text)")
    parser.add_argument("-r", "--rate", type=float, default=1.0,
                        help="speaking speed, higher is faster (default: 1.0)")
    parser.add_argument("--volume", type=float, default=1.0,
                        help="output volume 0.0-1.0 (default: 1.0)")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="write a .wav file instead of playing audio")
    parser.add_argument("-d", "--device", default=None,
                        help="output device name or index (default: system default)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="don't echo the spoken text")
    parser.add_argument("--list-voices", action="store_true",
                        help="list downloaded voices and exit")
    args = parser.parse_args()

    if args.list_voices:
        for name in list_voices():
            print(name)
        return 0

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    text = " ".join(args.text).strip()
    if not text and sys.stdin.isatty():
        parser.error("no text given (pass it as arguments or pipe it in)")

    from piper.config import SynthesisConfig
    syn_config = SynthesisConfig(length_scale=1.0 / args.rate, volume=args.volume)

    language = args.language or guess_language(text or "")
    voice_name = args.voice or DEFAULT_VOICES[language]
    voice = load_voice(voice_name)
    sample_rate = voice.config.sample_rate

    if args.output:
        with wave.open(str(args.output), "wb") as wav_file:
            voice.synthesize_wav(text or sys.stdin.read(), wav_file,
                                 syn_config=syn_config)
        print(f"Saved to {args.output}")
        return 0

    import sounddevice as sd

    with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32",
                         device=device) as stream:
        if text:
            if not args.quiet:
                print(text)
            speak(voice, text, syn_config, stream)
        else:
            # Pipe mode: speak each line as it arrives.
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                if not args.quiet:
                    print(line)
                if args.voice is None and args.language is None:
                    detected = guess_language(line)
                    if detected != language:
                        language = detected
                        voice = load_voice(DEFAULT_VOICES[language])
                speak(voice, line, syn_config, stream)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
