#!/usr/bin/env python3
"""Transcribe .mp3 and .opus audio files to .txt using Whisper (runs locally).

Usage:
    python transcribe.py recording.mp3
    python transcribe.py voice_note.opus interview.mp3
    python transcribe.py ./my_audio_folder            # transcribes every mp3/opus inside
    python transcribe.py recording.mp3 -m small -l de -o ./transcripts
"""

import argparse
import sys
import time
from pathlib import Path

from stt import ENGINES, MODEL_SIZES, Transcriber, decode_audio

SUPPORTED_EXTENSIONS = {".mp3", ".opus"}


def collect_audio_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            found = sorted(
                p for p in path.rglob("*")
                if p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if not found:
                print(f"warning: no .mp3/.opus files found in {path}", file=sys.stderr)
            files.extend(found)
        elif path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                print(f"warning: skipping {path} (only .mp3 and .opus are supported)",
                      file=sys.stderr)
                continue
            files.append(path)
        else:
            print(f"warning: {path} does not exist, skipping", file=sys.stderr)
    return files


def format_timestamp(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def transcribe_file(transcriber: Transcriber, audio_path: Path, output_path: Path,
                    language: str | None, timestamps: bool) -> None:
    audio = decode_audio(audio_path)
    segments, detected, probability = transcriber.transcribe_long(audio, language)

    duration = format_timestamp(len(audio) / 16000)
    confidence = f" (probability {probability:.0%})" if probability is not None else ""
    print(f"  language: {detected}{confidence}, length: {duration}")

    lines: list[str] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if timestamps:
            lines.append(f"[{format_timestamp(segment.start)}] {text}")
        else:
            lines.append(text)
        # show live progress on one line
        print(f"\r  progress: {format_timestamp(segment.end)} / {duration}",
              end="", flush=True)
    print()

    separator = "\n" if timestamps else " "
    output_path.write_text(separator.join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe .mp3 and .opus files to .txt using Whisper (fully local).")
    parser.add_argument("inputs", nargs="+",
                        help="audio files (.mp3/.opus) or folders containing them")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="directory for .txt files (default: next to each audio file)")
    parser.add_argument("-m", "--model", default="base", choices=MODEL_SIZES,
                        help="Whisper model size (default: base; bigger = more accurate, slower)")
    parser.add_argument("--engine", default="auto", choices=ENGINES,
                        help="speech recognition engine (default: auto — mlx "
                             "on Apple Silicon, otherwise faster-whisper)")
    parser.add_argument("-l", "--language", default=None,
                        help="language code like 'en' or 'de' (default: auto-detect)")
    parser.add_argument("-t", "--timestamps", action="store_true",
                        help="include [HH:MM:SS] timestamps, one segment per line")
    parser.add_argument("-f", "--force", action="store_true",
                        help="overwrite existing .txt files (default: skip)")
    args = parser.parse_args()

    files = collect_audio_files(args.inputs)
    if not files:
        print("error: no audio files to transcribe", file=sys.stderr)
        return 1

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Whisper model '{args.model}' "
          f"(first run downloads it, then it's cached)...")
    transcriber = Transcriber(args.model, args.engine)
    print(f"  using {transcriber.name}")

    failures = 0
    for i, audio_path in enumerate(files, 1):
        output_dir = args.output_dir or audio_path.parent
        output_path = output_dir / (audio_path.stem + ".txt")

        print(f"[{i}/{len(files)}] {audio_path.name}")
        if output_path.exists() and not args.force:
            print(f"  skipped: {output_path} already exists (use --force to overwrite)")
            continue

        start = time.monotonic()
        try:
            transcribe_file(transcriber, audio_path, output_path,
                            args.language, args.timestamps)
        except Exception as exc:
            failures += 1
            print(f"  error: {exc}", file=sys.stderr)
            continue
        elapsed = time.monotonic() - start
        print(f"  done in {elapsed:.1f}s -> {output_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
