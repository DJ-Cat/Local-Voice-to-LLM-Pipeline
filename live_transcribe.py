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
import queue
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000          # Whisper's native sample rate
BLOCK_SECONDS = 0.1          # mic callback granularity
MAX_SEGMENT_SECONDS = 28.0   # force-finalize before hitting Whisper's 30s window
LEAD_SILENCE_KEEP = 0.5      # seconds of audio kept before speech starts


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block ** 2))) if block.size else 0.0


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


def transcribe_buffer(model, audio: np.ndarray, language: str | None):
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=1,                      # greedy: fastest
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=True,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live microphone transcription using Whisper (fully local).")
    parser.add_argument("-m", "--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v3", "turbo"],
                        help="model size (default: base; use 'tiny' for lowest lag)")
    parser.add_argument("-l", "--language", default=None,
                        help="language code like 'en' or 'de' "
                             "(default: auto-detect, then lock)")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="append finalized lines to this .txt file")
    parser.add_argument("-t", "--timestamps", action="store_true",
                        help="prefix finalized lines with [MM:SS] since start")
    parser.add_argument("-d", "--device", default=None,
                        help="input device name or index (default: system default)")
    parser.add_argument("--gate", type=float, default=0.006,
                        help="silence threshold (RMS); raise in noisy rooms "
                             "(default: 0.006)")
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

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    print(f"Loading Whisper model '{args.model}'...")
    from faster_whisper import WhisperModel
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"\r\033[K audio warning: {status}", file=sys.stderr)
        blocks.put(indata[:, 0].copy())

    printer = LivePrinter()
    language = args.language
    audio = np.zeros(0, dtype=np.float32)
    has_speech = False
    trailing_silence = 0.0
    last_refresh = 0.0
    start_time = time.monotonic()
    out_file = args.output.open("a", encoding="utf-8") if args.output else None

    def finalize(buf: np.ndarray) -> None:
        nonlocal language
        text, detected = transcribe_buffer(model, buf, language)
        if language is None:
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

    print("Listening — speak into the microphone. Ctrl+C to stop.\n")
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=int(SAMPLE_RATE * BLOCK_SECONDS),
                            device=device, callback=callback):
            while True:
                block = blocks.get()
                # drain anything that queued up while we were transcribing
                while True:
                    audio = np.concatenate([audio, block])
                    if rms(block) >= args.gate:
                        has_speech = True
                        trailing_silence = 0.0
                    else:
                        trailing_silence += len(block) / SAMPLE_RATE
                    try:
                        block = blocks.get_nowait()
                    except queue.Empty:
                        break

                if not has_speech:
                    # keep only a short lead-in so silence never accumulates
                    keep = int(SAMPLE_RATE * LEAD_SILENCE_KEEP)
                    audio = audio[-keep:]
                    continue

                buffer_seconds = len(audio) / SAMPLE_RATE
                if trailing_silence >= args.pause or buffer_seconds >= MAX_SEGMENT_SECONDS:
                    finalize(audio)
                    audio = np.zeros(0, dtype=np.float32)
                    has_speech = False
                    trailing_silence = 0.0
                elif time.monotonic() - last_refresh >= args.refresh:
                    text, _ = transcribe_buffer(model, audio, language)
                    printer.show_partial(text)
                    last_refresh = time.monotonic()
    except KeyboardInterrupt:
        if has_speech and audio.size:
            finalize(audio)
        print("\nStopped.")
    finally:
        if out_file:
            out_file.close()
            print(f"Transcript saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
