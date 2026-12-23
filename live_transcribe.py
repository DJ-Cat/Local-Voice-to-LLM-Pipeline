#!/usr/bin/env python3
"""Live microphone transcription using Whisper (runs locally).

Speaks-as-you-go: shows a grey "partial" line that updates while you talk,
then finalizes the line as soon as you pause.

Usage:
    python live_transcribe.py                  # auto-detect language, base model
    python live_transcribe.py -l de            # lock language (lower lag)
    python live_transcribe.py -m tiny          # lowest lag, less accurate
    python live_transcribe.py -o notes.txt     # also append finalized lines to a file
    python live_transcribe.py --list-devices   # show input devices
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from audio import Microphone, Utterance, VoiceDetector, calibrate, parse_device
from stt import ENGINES, MODEL_SIZES, Transcriber


class LivePrinter:
    """Renders one updating partial line; finalized lines scroll normally."""

    def show_partial(self, text: str) -> None:
        width = shutil.get_terminal_size().columns
        line = "… " + text
        if len(line) > width - 1:
            line = "… " + text[-(width - 4):]
        print(f"\r\033[K\033[90m{line}\033[0m", end="", flush=True)

    def finalize(self, text: str) -> None:
        print(f"\r\033[K{text}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live microphone transcription using Whisper (fully local).")
    parser.add_argument("-m", "--model", default="base", choices=MODEL_SIZES,
                        help="model size (default: base; use 'tiny' for lowest lag)")
    parser.add_argument("--engine", default="auto", choices=ENGINES,
                        help="speech recognition engine (default: auto — mlx "
                             "on Apple Silicon, otherwise faster-whisper)")
    parser.add_argument("-l", "--language", default=None,
                        help="language code like 'en' or 'de' "
                             "(default: auto-detect, then lock)")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="append finalized lines to this .txt file")
    parser.add_argument("-t", "--timestamps", action="store_true",
                        help="prefix finalized lines with [MM:SS] since start")
    parser.add_argument("-d", "--device", default=None,
                        help="input device name or index (default: system default)")
    parser.add_argument("--vad", choices=["silero", "rms"], default="silero",
                        help="speech detection: 'silero' neural VAD (robust to "
                             "noise) or 'rms' loudness gate (default: silero)")
    parser.add_argument("--gate", type=float, default=None,
                        help="loudness threshold for --vad rms (default: "
                             "measured from room noise at startup)")
    parser.add_argument("--pause", type=float, default=0.7,
                        help="seconds of silence that finalize a line (default: 0.7)")
    parser.add_argument("--refresh", type=float, default=0.7,
                        help="seconds between partial-line updates (default: 0.7)")
    parser.add_argument("--list-devices", action="store_true",
                        help="list audio input devices and exit")
    args = parser.parse_args()

    import sounddevice as sd

    if args.list_devices:
        print(sd.query_devices())
        return 0

    print(f"Loading Whisper model '{args.model}'...")
    transcriber = Transcriber(args.model, args.engine)
    detector = VoiceDetector(args.vad, gate=args.gate)

    printer = LivePrinter()
    language = args.language
    utt = Utterance(args.pause)
    last_refresh = 0.0
    start_time = time.monotonic()
    out_file = args.output.open("a", encoding="utf-8") if args.output else None

    def finalize(audio: np.ndarray) -> None:
        nonlocal language
        text, detected = transcriber.transcribe(audio, language)
        if language is None and text and detected:
            language = detected  # lock after first detection: no per-chunk lag
            print(f"\r\033[K(language locked: {language})", flush=True)
        if not text:
            printer.show_partial("")
            return
        if args.timestamps:
            elapsed = int(time.monotonic() - start_time)
            text = f"[{elapsed // 60:02d}:{elapsed % 60:02d}] {text}"
        printer.finalize(text)
        if out_file:
            out_file.write(text + "\n")
            out_file.flush()

    try:
        with Microphone(sd, parse_device(args.device)) as mic:
            calibrate(mic, detector)
            print(f"Listening ({transcriber.name}) — speak into the microphone. "
                  "Ctrl+C to stop.\n")
            while True:
                # take everything that queued up while we were transcribing
                done = False
                for block in mic.read_available():
                    done = utt.add(block, detector.is_speech(block)) or done
                if not utt.has_speech:
                    continue
                if done:
                    finalize(utt.audio)
                    utt.reset()
                elif time.monotonic() - last_refresh >= args.refresh:
                    text, _ = transcriber.transcribe(utt.audio, language)
                    printer.show_partial(text)
                    last_refresh = time.monotonic()
    except KeyboardInterrupt:
        if utt.has_speech and utt.audio.size:
            finalize(utt.audio)
        print("\nStopped.")
    finally:
        if out_file:
            out_file.close()
            print(f"Transcript saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
