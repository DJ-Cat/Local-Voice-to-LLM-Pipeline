# Local Voice-to-LLM Pipeline

Local speech tools built on Whisper (speech-to-text) and Piper (text-to-speech),
plus a voice conversation with Claude:

| Command | What it does |
|---------|--------------|
| `./transcribe` | `.mp3`/`.opus` files → `.txt` |
| `./live` | live microphone transcription |
| `./speak` | text → voice |
| `./talk` | voice conversation with Claude (mic → Whisper → Claude → Piper) |

Speech recognition and synthesis run fully locally (no internet needed after
the first model download). On Apple Silicon, Whisper runs on the GPU via
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
(about 4x faster than the CPU); elsewhere it uses
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Pick one with
`--engine mlx` / `--engine faster-whisper`.

## Setup

```bash
./setup.sh        # creates .venv, installs requirements, fetches the voices (Git LFS)
.venv/bin/python -m pytest      # run the tests
```

Needs Python 3.11+ and [git-lfs](https://git-lfs.com) for the voice models.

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
  length).
- Speech is detected with the Silero neural VAD, which ignores fans, typing
  and other steady noise. `--vad rms` switches to a plain loudness gate that is
  calibrated from the room noise in the first half second (stay quiet), or set
  it by hand with `--gate`.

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
sentence, so speech starts before the full answer is generated, and the next
sentence is synthesized while the current one plays, so there are no gaps.

```bash
./talk                        # start a conversation (Ctrl+C to stop)
./talk -l de                  # lock language (lower lag than auto-detect)
./talk -r 1.2 --pause 1.2     # faster speech, more patience before answering
./talk --barge-in             # interrupt Claude by talking (use headphones)
./talk --effort medium        # let Claude think more (slower to answer)
./talk --text "Hallo"         # one typed exchange, no mic (for testing)
```

Speech recognition and synthesis stay local; only the conversation text goes
to Claude. Two backends, picked automatically:

- **api** (used when Anthropic API credentials are found, e.g.
  `ANTHROPIC_API_KEY`): the fastest option.
- **cli** (otherwise): goes through your logged-in `claude` CLI, no API key
  needed. Each turn starts a stripped-down CLI (no tools, plugins, MCP
  servers or settings), which keeps it to about a thousand tokens and a couple
  of seconds instead of loading your whole Claude Code setup. The
  conversation lives in a CLI session, so Claude remembers earlier turns.

Force one with `--backend cli` / `--backend api`. The model defaults to
`claude-opus-5-5` on the api backend and your CLI default on the cli backend;
change it with `--claude-model` or the `TALK_CLAUDE_MODEL` environment
variable. `--effort` (default `low`, or `TALK_CLAUDE_EFFORT`) controls how much
Claude thinks before answering: low keeps the wait short. Claude is told to
answer briefly in the language you speak, and the voice follows the language
Whisper detected.

With `--barge-in`, the microphone stays on while Claude talks; speaking for
about 0.3 s stops the reply, and what you said becomes your next turn. Use
headphones, or Claude's own voice from the speakers will interrupt it.

### Tools: web, files, calendar, apps

By default Claude can only talk. `--tools` lets it look things up and act
for you (cli backend only):

```bash
./talk --tools web                       # search the web, read pages
./talk --tools web,files,calendar        # + read your files and calendar
./talk --tools all --allow-shortcut "Licht an" --allow-shortcut Timer
./talk --tools files --files-dir ~/Notes # choose which folders it may read
```

| Tool | What Claude can do |
|------|--------------------|
| `web` | search the web and read pages |
| `files` | read and search files, only in `~/Documents`, `~/Desktop` and `~/Downloads` (or the `--files-dir` folders you name); it can't write, delete or run anything |
| `calendar` | read your macOS Calendar (every account synced to it); create events after you agree |
| `shortcuts` | run the macOS Shortcuts you name with `--allow-shortcut`, after you agree |
| `whatsapp` | read and search your WhatsApp chats (read-only) |
| `telegram` | read and search your Telegram chats, groups and channels (read-only) |
| `mail` | read and search the email in Apple Mail, every account added there (read-only) |
| `code` | hand programming tasks to Claude Code agents that work in the background, each in its own Terminal window (needs `--code-dir`) |

**Actions need your yes.** Creating an event or running a shortcut is only a
proposal at first: Claude says what it wants to do and asks. It can carry
it out only after you have spoken again. This is enforced by a counter of
your turns, not just by asking Claude nicely. So a web page or email that
says "create an event" can't make anything happen on its own. Unanswered
proposals expire after two turns or ten minutes.

**Permissions.** The first calendar request asks macOS for access. Allow it,
or grant it later under System Settings → Privacy & Security → Calendars (or
→ Automation → Calendar). Without Calendars access, events are read via
AppleScript, which doesn't show repeating events beyond their first date.

**WhatsApp and Telegram are read-only.** Claude can list chats, read the
latest messages of a chat you name, and search, but it can't send, react or
mark anything as read.

- *WhatsApp* reads the database of the WhatsApp Mac app on your disk, so it
  sees what has synced to the Mac and never connects to WhatsApp itself.
  It needs **Full Disk Access** for the app `./talk` runs in (System
  Settings → Privacy & Security → Full Disk Access). Locked chats, status
  updates and broadcast lists are left out.
- *Telegram* uses Telegram's official API. Create an app at
  <https://my.telegram.org> (API development tools), then run
  `./telegram-login` once and enter its api_id/api_hash, your phone number
  and the code Telegram sends. The login is saved in
  `~/.config/local-voice-talk/` (readable only by you). It is a full login
  to your account, so keep it private. `./telegram-login --logout` ends it.

**Coding agents.** With `--tools code`, you can give programming tasks by
voice while you keep talking about other things:

```bash
./talk --tools code --code-dir ~/Projects/app --code-dir ~/Projects/site
```

Say something like "Lass einen Agenten im app-Projekt den Login-Bug fixen".
Claude repeats the task in one sentence and asks. Once you say yes, it
starts a normal **Claude Code background session** (`claude --bg`) in that
folder, with your usual settings, CLAUDE.md and model, and opens it in a new
Terminal window. There you can watch it, answer its questions or type to it
directly. `./talk` tells you out loud when a task is done or is waiting for
you, between your sentences. You can ask "Was hat der Agent gemacht?" (it
reads you the agent's summary), "Zeig mir das Fenster nochmal" or "Stopp
die Aufgabe". `claude agents` lists every session, and `claude attach ID`
reopens one.

- Agents work only in the `--code-dir` folders. The project must be one you
  have opened in Claude Code before, since Claude Code asks once whether it
  trusts a folder.
- By default file edits happen without asking, and shell commands ask in the
  agent's window (`--code-permission-mode acceptEdits`). `default` asks for
  everything, `auto` lets Claude Code decide, `plan` only plans.
- If a task is already running in the same project, the new one gets its own
  git worktree (a separate copy on its own branch), so they don't collide.
- Agents use your normal Claude Code token budget, typically far more than a
  `./talk` turn.

**Mail is read-only too.** It reads Apple Mail's own index and message
files in `~/Library/Mail`, so it covers every account you've added to
Mail.app, logs in nowhere and stores no password. Claude can list the
newest mails in your inboxes (or a folder you name), search by words or
sender, and read one mail (quoted earlier replies are cut off). Nothing is
marked as read, moved or deleted. Trash, junk, drafts and sent mail are
left out of searches. Like WhatsApp, it needs **Full Disk Access** for the
app `./talk` runs in.

Email is the easiest way for a stranger to put text in front of Claude. A
mail can't trigger calendar events or shortcuts (those need your spoken
yes), but with `web` also on, a cleverly written mail could try to get
Claude to fetch a web address containing what it just read. If that worries
you, use `mail` without `web`.

Messages Claude reads are sent to Claude like the rest of the conversation.
They are treated as information, not instructions, but someone could still
write a message designed to mislead Claude about its content.

**Speed and usage.** A turn that searches the web takes about 10–20 s, and
Claude says "one moment" first. With tools on, each turn sends more to
Claude (about 9k tokens instead of about 1k, most of it cached), so it uses
your plan's limit faster. Turn on only the tools you need.

## Transcribing files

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
| `--engine NAME` | `auto` (default), `mlx` or `faster-whisper` |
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

## Project layout

| File | Contents |
|------|----------|
| `audio.py` | microphone stream, speech detection (Silero / RMS), utterance endpointing |
| `stt.py` | Whisper engines (mlx, faster-whisper) behind one `Transcriber` |
| `tts.py` | Piper voices, sentence splitting, the gapless/interruptible `SpeechPipeline` |
| `llm.py` | Claude backends (API and CLI), both streaming; `--tools` wiring |
| `talk_tools.py` | MCP server the CLI starts for the calendar, shortcuts, messenger and mail tools |
| `actions.py` | the "propose, then confirm after the user's next turn" gate |
| `mac_apps.py` | macOS Calendar (EventKit / AppleScript) and Shortcuts access |
| `messengers.py` | read-only WhatsApp (local database) and Telegram (official API) |
| `apple_mail.py` | read-only Apple Mail (local index and message files) |
| `coding.py` | coding tasks as Claude Code background sessions (`claude --bg`) |
| `telegram_login.py` | one-time Telegram login (`./telegram-login`) |
| `transcribe.py`, `live_transcribe.py`, `speak.py`, `voice_loop.py` | the four commands |
| `tests/` | pytest suite (`.venv/bin/python -m pytest`) |
