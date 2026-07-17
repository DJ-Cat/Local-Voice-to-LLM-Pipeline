# Audio Transcript

Transcribes `.mp3` and `.opus` audio files to `.txt` using OpenAI's Whisper model,
running fully locally on your machine (no API key, no internet needed after the
first model download). Also includes live microphone transcription and
text-to-speech (`./speak`).

## Live transcription

```bash
./live                       # transcribe the microphone in real time
./live -l de                 # lock the language (lower lag than auto-detect)
./live -m tiny               # lowest possible lag, less accurate
./live -o notes.txt -t       # also append finalized lines to notes.txt with [MM:SS]
./live --list-devices        # pick a mic with -d NAME_OR_INDEX
```

While you speak, a grey partial line updates roughly every 0.7s; as soon as you
pause (~0.7s of silence) the line is finalized and printed for good. Stop with
Ctrl+C. On first run, macOS will ask for microphone permission for your
terminal app.

Tips for minimal lag:

- `-m tiny` is the fastest model; `base` (default) keeps up fine for normal speech.
- Pass `-l en` / `-l de` so no time is spent on language detection (without it,
  the language is auto-detected once and then locked).
- If lines finalize too eagerly or never finalize, tune `--pause` (silence
  length) and `--gate` (mic noise threshold, raise it in noisy rooms).

## Text-to-speech

The reverse direction: `./speak` turns text into voice using
[Piper](https://github.com/OHF-Voice/piper1-gpl), also fully local.

```bash
./speak "Hallo, wie geht es dir?"          # speaks through your speakers
./speak -l en "Hello there"                # force the English voice
echo "Guten Morgen" | ./speak              # read from a pipe
claude -p "Erkläre kurz Photosynthese" | ./speak   # let an AI answer in voice
./speak -o answer.wav "Hallo"              # write a .wav instead of playing
./speak --list-voices                      # show downloaded voices
```

The language (German/English) is guessed from the text; override with `-l de`
or `-l en`. In pipe mode each line is spoken as soon as it arrives, so a
streaming program is heard while it is still generating. Useful flags:
`-r 1.2` speaks faster, `--volume 0.5` quieter, `-q` doesn't echo the text,
`-d NAME_OR_INDEX` picks an output device.

Voices live in `./voices` (`de_DE-thorsten-high` and `en_US-lessac-medium`
are included). More voices — other languages, speakers, quality levels — are
listed at https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md and
can be added with:

```bash
.venv/bin/python -m piper.download_voices de_DE-eva_k-x_low --download-dir voices
./speak -v de_DE-eva_k-x_low "Hallo"
```

## Voice conversation with Claude

`./talk` ties everything together: microphone → Whisper → Claude → Piper.
Speak, pause, and Claude answers out loud. The reply streams sentence by
sentence, so speech starts before the full answer is generated.

```bash
./talk                        # start a conversation (Ctrl+C to stop)
./talk -l de                  # lock language (lower lag than auto-detect)
./talk -r 1.2 --pause 1.2     # faster speech, more patience before answering
./talk --text "Hallo"         # one typed exchange, no mic (for testing)
```

Speech recognition and synthesis stay local; only the conversation text goes
to Claude. Two backends, picked automatically:

- **cli** (default if no API key is set): goes through your logged-in
  `claude` CLI — no API key needed. Replies take a few extra seconds
  because the CLI starts fresh each turn; the conversation itself is kept
  in a CLI session, so Claude remembers earlier turns.
- **api**: used when `ANTHROPIC_API_KEY` is set. Faster, and the reply is
  spoken sentence-by-sentence *while* it streams in.

Force one with `--backend cli` / `--backend api`. Claude is instructed to
answer briefly in the language you speak. Use `--claude-model` to switch
models, and the same `--gate`/`--pause` tuning as `./live` if your turn
ends too eagerly or never ends.

## Usage

```bash
./transcribe recording.mp3                 # writes recording.txt next to it
./transcribe note.opus interview.mp3       # multiple files at once
./transcribe ./my_audio_folder             # every .mp3/.opus in the folder (recursive)
```

### Options

| Flag | What it does |
|------|--------------|
| `-o DIR`, `--output-dir DIR` | Put all `.txt` files in one directory |
| `-m SIZE`, `--model SIZE` | Model size: `tiny`, `base` (default), `small`, `medium`, `large-v3`, `turbo` |
| `-l CODE`, `--language CODE` | Force a language, e.g. `-l de` or `-l en` (default: auto-detect) |
| `-t`, `--timestamps` | Include `[HH:MM:SS]` timestamps, one segment per line |
| `-f`, `--force` | Overwrite existing `.txt` files (default: skip them) |

### Examples

```bash
# German voice notes, with timestamps, into a transcripts folder
./transcribe ~/Downloads/voicenotes -l de -t -o ./transcripts

# Higher accuracy for a difficult recording
./transcribe interview.mp3 -m small
```

## Model sizes

`base` is a good speed/accuracy tradeoff for clear speech. Use `small` or
`medium` for noisy audio, heavy accents, or mixed languages. The first use of
each size downloads the model (~75 MB for base, ~500 MB for small) and caches
it in `~/.cache/huggingface`.

## Setup (already done)

The project uses a Python 3.13 virtualenv in `.venv` with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). To recreate it:

```bash
python3.13 -m venv .venv
.venv/bin/pip install faster-whisper piper-tts anthropic
```
