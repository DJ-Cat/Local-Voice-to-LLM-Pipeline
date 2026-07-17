#!/usr/bin/env python3
"""Voice conversation with Claude: microphone -> Whisper -> Claude -> Piper.

Speak into the microphone; when you pause, your words are transcribed and
sent to Claude, and the answer is spoken back through the speakers. The
reply streams sentence by sentence, so Claude starts talking while it is
still "thinking of" the rest.

Speech recognition and speech synthesis run locally; only the conversation
text goes to Claude — either through the Claude API (ANTHROPIC_API_KEY) or
through the logged-in `claude` CLI (no key needed). Picked automatically,
or force one with --backend.

Usage:
    python voice_loop.py                 # start a conversation
    python voice_loop.py -l de           # lock the transcription language
    python voice_loop.py --text "Hallo"  # one typed exchange, no microphone
"""

import argparse
import queue
import re
import shutil
import subprocess
import sys
import uuid

import numpy as np

from speak import DEFAULT_VOICES, guess_language, load_voice

SAMPLE_RATE = 16000          # Whisper's native sample rate
BLOCK_SECONDS = 0.1
LEAD_SILENCE_KEEP = 0.5      # seconds of audio kept before speech starts
MAX_UTTERANCE_SECONDS = 28.0

SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")

SYSTEM_PROMPT = (
    "You are a friendly voice assistant. Your replies are spoken aloud by a "
    "text-to-speech engine, so answer briefly and conversationally — usually "
    "one to three sentences — in plain prose: no markdown, no lists, no code, "
    "no emoji. Always reply in the language the user spoke (German or "
    "English). Give only your final answer, without meta-commentary."
)


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block ** 2))) if block.size else 0.0


def listen(sd, device, gate: float, pause: float) -> np.ndarray:
    """Record one utterance: wait for speech, stop after `pause` s of silence."""
    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    audio = np.zeros(0, dtype=np.float32)
    has_speech = False
    trailing_silence = 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=int(SAMPLE_RATE * BLOCK_SECONDS),
                        device=device, callback=callback):
        while True:
            block = blocks.get()
            audio = np.concatenate([audio, block])
            if rms(block) >= gate:
                has_speech = True
                trailing_silence = 0.0
            else:
                trailing_silence += len(block) / SAMPLE_RATE
            if not has_speech:
                audio = audio[-int(SAMPLE_RATE * LEAD_SILENCE_KEEP):]
            elif (trailing_silence >= pause
                  or len(audio) / SAMPLE_RATE >= MAX_UTTERANCE_SECONDS):
                return audio


class Speaker:
    """Speaks text with the Piper voice matching the text's language."""

    def __init__(self, sd, device, rate: float, override_lang: str | None):
        from piper.config import SynthesisConfig
        self.sd = sd
        self.device = device
        self.syn_config = SynthesisConfig(length_scale=1.0 / rate)
        self.override_lang = override_lang
        self.voices: dict[str, object] = {}

    def voice_for(self, text: str):
        lang = self.override_lang or guess_language(text)
        if lang not in self.voices:
            self.voices[lang] = load_voice(DEFAULT_VOICES[lang])
        return self.voices[lang]

    def say(self, text: str, stream) -> None:
        for chunk in self.voice_for(text).synthesize(text, syn_config=self.syn_config):
            stream.write(chunk.audio_float_array.reshape(-1, 1))

    def output_stream(self, text: str):
        return self.sd.OutputStream(
            samplerate=self.voice_for(text).config.sample_rate,
            channels=1, dtype="float32", device=self.device)


class ClaudeCli:
    """Chat via the logged-in `claude` CLI — no API key needed.

    The CLI keeps the conversation itself: the first call creates a session,
    later calls resume it.
    """

    def __init__(self, model: str | None):
        self.model = model
        self.session_id = str(uuid.uuid4())
        self.started = False

    def ask(self, text: str) -> str:
        cmd = ["claude", "-p", "--tools", "",
               "--append-system-prompt", SYSTEM_PROMPT]
        cmd += ["--resume" if self.started else "--session-id", self.session_id]
        if self.model:
            cmd += ["--model", self.model]
        cmd.append(text)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "claude CLI failed")
        self.started = True
        return result.stdout.strip()


def speak_text(text: str, speaker: Speaker) -> None:
    """Print and speak a complete reply, sentence by sentence."""
    sentences = [s.strip() for s in SENTENCE_END.split(text) if s.strip()]
    if not sentences:
        return
    out = speaker.output_stream(sentences[0])
    out.start()
    try:
        for sentence in sentences:
            print(f"  {sentence}")
            speaker.say(sentence, out)
    finally:
        out.stop()
        out.close()


def respond(client, model: str, history: list, speaker: Speaker) -> str:
    """Stream Claude's reply, speaking each sentence as soon as it's complete."""
    reply_parts: list[str] = []
    buffer = ""
    out = None
    try:
        with client.messages.stream(model=model, max_tokens=1024,
                                    system=SYSTEM_PROMPT,
                                    messages=history) as stream:
            for text in stream.text_stream:
                buffer += text
                *done, buffer = SENTENCE_END.split(buffer)
                for sentence in done:
                    if not sentence.strip():
                        continue
                    if out is None:
                        out = speaker.output_stream(sentence)
                        out.start()
                    print(f"  {sentence.strip()}")
                    reply_parts.append(sentence.strip())
                    speaker.say(sentence.strip(), out)
        if buffer.strip():
            if out is None:
                out = speaker.output_stream(buffer)
                out.start()
            print(f"  {buffer.strip()}")
            reply_parts.append(buffer.strip())
            speaker.say(buffer.strip(), out)
    finally:
        if out is not None:
            out.stop()
            out.close()
    return " ".join(reply_parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Talk with Claude by voice (Whisper + Claude API + Piper).")
    parser.add_argument("-m", "--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v3", "turbo"],
                        help="Whisper model size (default: base)")
    parser.add_argument("-l", "--language", choices=sorted(DEFAULT_VOICES),
                        help="lock transcription and voice language "
                             "(default: auto-detect)")
    parser.add_argument("--backend", choices=["auto", "api", "cli"], default="auto",
                        help="'api' uses ANTHROPIC_API_KEY, 'cli' uses the "
                             "logged-in claude CLI (default: auto — api if a "
                             "key is set, otherwise cli)")
    parser.add_argument("--claude-model", default=None,
                        help="Claude model (default: claude-opus-4-8 on the "
                             "api backend, your CLI default on the cli backend)")
    parser.add_argument("-r", "--rate", type=float, default=1.0,
                        help="speaking speed, higher is faster (default: 1.0)")
    parser.add_argument("-d", "--device", default=None,
                        help="audio device name or index (default: system default)")
    parser.add_argument("--gate", type=float, default=0.006,
                        help="mic silence threshold (RMS, default: 0.006)")
    parser.add_argument("--pause", type=float, default=0.9,
                        help="seconds of silence that end your turn (default: 0.9)")
    parser.add_argument("--text", default=None,
                        help="send one typed message instead of using the mic "
                             "(for testing)")
    args = parser.parse_args()

    import sounddevice as sd

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    backend = args.backend
    client = None
    if backend in ("auto", "api"):
        import anthropic
        client = anthropic.Anthropic()
        has_creds = not (client.api_key is None and client.auth_token is None
                         and client.credentials is None)
        if backend == "auto":
            backend = "api" if has_creds else "cli"
        elif not has_creds:
            sys.exit("No Claude API credentials found. Set ANTHROPIC_API_KEY, "
                     "or use --backend cli to go through the claude CLI.")
    if backend == "cli":
        if not shutil.which("claude"):
            sys.exit("Neither ANTHROPIC_API_KEY is set nor the claude CLI "
                     "installed — one of the two is needed to reach Claude.")
        cli = ClaudeCli(args.claude_model)
        print("(using the claude CLI — replies take a few extra seconds)")

    speaker = Speaker(sd, device, args.rate, args.language)
    history: list[dict] = []

    def exchange(user_text: str) -> None:
        print("Claude:")
        if backend == "cli":
            try:
                speak_text(cli.ask(user_text), speaker)
            except RuntimeError as e:
                print(f"  (claude CLI error: {e} — try again)")
            return
        history.append({"role": "user", "content": user_text})
        try:
            reply = respond(client, args.claude_model or "claude-opus-4-8",
                            history, speaker)
        except anthropic.AuthenticationError:
            sys.exit("No valid API key. Set ANTHROPIC_API_KEY in your shell "
                     "(get one at https://platform.claude.com).")
        except anthropic.APIError as e:
            print(f"  (API error: {e.message} — try again)")
            history.pop()
            return
        history.append({"role": "assistant", "content": reply})
        del history[:-40]  # bound the conversation we resend each turn

    if args.text:
        print(f"You: {args.text}")
        exchange(args.text)
        return 0

    print(f"Loading Whisper model '{args.model}'...")
    from faster_whisper import WhisperModel
    whisper = WhisperModel(args.model, device="cpu", compute_type="int8")
    language = args.language

    print("Say something — Claude answers out loud. Ctrl+C to stop.\n")
    try:
        while True:
            print("🎤 listening...", end="\r", flush=True)
            audio = listen(sd, device, args.gate, args.pause)
            segments, info = whisper.transcribe(
                audio, language=language, beam_size=1,
                condition_on_previous_text=False, without_timestamps=True,
                vad_filter=True)
            user_text = " ".join(s.text.strip() for s in segments).strip()
            if not user_text:
                continue
            if language is None:
                language = info.language if info.language in DEFAULT_VOICES else "en"
            print(f"\033[KYou: {user_text}")
            exchange(user_text)
            print()
    except KeyboardInterrupt:
        print("\nBye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
