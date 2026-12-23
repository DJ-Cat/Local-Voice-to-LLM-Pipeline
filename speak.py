#!/usr/bin/env python3
"""Text-to-speech using Piper (runs locally) — the voice counterpart to ./live.

Reads text from arguments or stdin and speaks it through the speakers.
When reading from a pipe, each line is spoken as soon as it arrives (and the
next line is prepared while the current one plays), so a program (e.g. an
AI) can stream its answer and be heard while still "typing".

Usage:
    python speak.py "Hallo, wie geht es dir?"      # speak one sentence (auto voice)
    python speak.py -l en "Hello there"            # force the English voice
    echo "Guten Morgen" | python speak.py          # read from a pipe
    some_ai_program | python speak.py              # speak an AI's answer live
    python speak.py -o answer.wav "Hallo"          # write a .wav instead of playing
    python speak.py --list-voices                  # show downloaded voices
"""

import argparse
import sys
import wave
from pathlib import Path

from audio import parse_device
from tts import (DEFAULT_VOICES, SpeechPipeline, VoiceBank, clean_for_speech,
                 list_voices, split_sentences)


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

    text = " ".join(args.text).strip()
    if not text and sys.stdin.isatty():
        parser.error("no text given (pass it as arguments or pipe it in)")

    from piper.config import SynthesisConfig
    syn_config = SynthesisConfig(length_scale=1.0 / args.rate, volume=args.volume)
    voices = VoiceBank(voice=args.voice, language=args.language)

    if args.output:
        text = clean_for_speech(text or sys.stdin.read())
        voice = voices.voice_for(text)
        with wave.open(str(args.output), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file, syn_config=syn_config)
        print(f"Saved to {args.output}")
        return 0

    import sounddevice as sd

    echo = (lambda t: None) if args.quiet else (lambda t: print(t, flush=True))
    with SpeechPipeline(sd, voices, syn_config, device=parse_device(args.device),
                        on_sentence=echo) as speech:
        if text:
            for sentence in split_sentences(text):
                speech.say(sentence)
        else:
            # Pipe mode: speak each line as it arrives.
            for line in sys.stdin:
                if line.strip():
                    speech.say(line.strip())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
