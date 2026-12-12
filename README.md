# pipecat-yonder

The Pipecat voice plugin of [Yonder](https://github.com/heyyonder/yonder),
built on [Pipecat](https://github.com/pipecat-ai/pipecat) 1.17. Pick it in
Yonder, and the call button of your phone talks with the sound on your
computer:

```
the microphone of the phone -> the Yonder bridge -> this bot:
    Silero VAD and Smart Turn v3 -> speech to text (/dictate of the bridge, streamed)
    -> the brain of Yonder (/brain of the bridge, with the tools of Yonder)
    -> Kokoro -> the bridge -> the speaker of the phone
```

- **Hear:** the `/dictate` endpoint of the bridge, so each speech to text
  model of Yonder works: Parakeet, the speech model of Apple, whisper.cpp,
  or a cloud model with your key.
- **Think:** the brain of Yonder: a Claude Code session on your Claude
  plan, with the tools of Yonder. The Brain row of the plugin picks Haiku,
  Sonnet or Opus.
- **Speak:** Kokoro-82M on the CPU, with the model files of Yonder's Kokoro
  tool (`~/.local/share/kokoro`). With no files, Pipecat downloads them.
- **Hear fast:** the sound of a turn goes to `/dictate` in parts of 100 ms
  while you talk, so the text is ready about 0.3 s after you stop. A cloud
  model such as Deepgram reads a stream at the speed of speech, so a turn
  sent whole at the end waited as long as the turn itself.
- **Turns:** Silero VAD starts a turn, and Smart Turn v3 decides from the
  sound when you finished. Talk over the bot to stop it.
- **Music and noise:** music can keep the VAD on "speaking", so Smart Turn
  never runs. When no new word comes for 2 s while the VAD still hears
  sound, the turn ends with its words. With a model that gives the words
  while you talk (Parakeet, Apple, Deepgram, Soniox), a turn also starts
  with the first word, not with the VAD, so music alone does not open a
  turn or stop the bot.
- **News:** a note of Yonder, such as "Agent 12 needs your attention",
  waits for a natural pause. The bot never speaks over you.

## Install

In Yonder, open Settings › Tools, and tap Install on the Pipecat row. Then
pick Pipecat in Settings › Voice › Model.

By hand, with [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/heyyonder/pipecat-yonder ~/.config/yonder/plugins/pipecat
uv sync --frozen --project ~/.config/yonder/plugins/pipecat
```

## Settings

In Yonder, open Settings › Plugins › Pipecat. The next call uses a change.

| Row | What it sets | Default |
|---|---|---|
| Voice | The voice of Kokoro | Heart (`af_heart`) |
| Text to speech | Kokoro on this computer, or Grok, the voice of xAI, with `XAI_API_KEY` in `.env` | Kokoro |
| Brain | The model that thinks: Haiku, Sonnet or Opus | Sonnet |
| Speech to text | The speech to text of the bridge: `parakeet-v3`, `parakeet`, `apple`, `whisper`, or a cloud model with its key in `.env`, such as `deepgram` | `parakeet-v3` |
| Kokoro files | The folder with `kokoro-v1.0.onnx` and `voices-v1.0.bin` | `~/.local/share/kokoro` |

The rows are in `settings.json` of this folder. The bridge gives each
value to the bot as a variable: `PIPECAT_VOICE`, `PIPECAT_TTS`,
`PIPECAT_BRAIN`, `PIPECAT_STT` and `PIPECAT_KOKORO_DIR`. A line with that name in `~/.config/yonder/.env`
also works, and the row of the Settings wins.

An install from before the page has no rows. Tap Update on the page.

These settings have no row. Put them in `~/.config/yonder/.env`:

| Line | What it does | Default |
|---|---|---|
| `PIPECAT_CAPTURE=1` | Records each call for a review, in `~/.config/yonder/pipecat-captures/<time>-<call>/`: `mic.wav`, the sound that the bot hears, and `events.jsonl`, each VAD, Smart Turn, transcript and bot event with its time. `reply` is the time from the end of your turn to the first sound of the bot. The 30 newest calls stay. Nothing leaves the computer. | off |
| `PIPECAT_STALL=2.0` | The seconds with no new word, while the VAD still hears sound, after which a turn ends. `0` turns it off. | `2.0` |
| `PIPECAT_VAD_CONFIDENCE`, `PIPECAT_VAD_MIN_VOLUME`, `PIPECAT_VAD_START_SECS`, `PIPECAT_VAD_STOP_SECS` | The Silero VAD. A higher confidence or minimum volume hears less of the room, and also less of a soft voice. | Pipecat: 0.7, 0.6, 0.2, 0.2 |

The log of the bot is `~/.config/yonder/pipecat.log`.

## Change it

`bot.py` is yours. The pipeline is one list in `main`. Each part is a
Pipecat 1.17 service, so you can put in another one, such as
`WhisperSTTServiceMLX`, `PiperTTSService` or a realtime model. Use the 1.17
names (`PipelineWorker`, `WorkerRunner`), not the old names of most
examples on the web.

To check a change in a real call, run `bun bridge/voice-plugin-check.ts`
in a checkout of Yonder. It speaks a question, sends news while you
speak, and fails when the bot speaks over you.

## How it plugs in

`voice.json` makes this folder a voice plugin of Yonder: the bridge runs
its `start` command for each call. `settings.json` gives the rows of its
page in the Settings. The
[voice plugins](https://github.com/heyyonder/yonder/blob/dev/plugins/README.md#voice-plugins)
section of Yonder tells the format, so you can write your own with any
framework. That file is the
[guide for people who build plugins](https://github.com/heyyonder/yonder/blob/dev/plugins/README.md). The folder is also a Claude Code plugin with one skill, so the
agents of Yonder know how to change the bot.

## Limits

- The bridge runs one call at a time, as it runs one brain.
- The phone sends the sound in HTTP requests, also through the relay. The
  delay through the relay is not measured.
- Pipecat has no noise filter here. Krisp VIVA and ai-coustics need a
  key, and a filter before Deepgram can cost words.
- Music with words: the speech to text can hear the words of a song as
  new words. Then the turn waits for the song to pause, or a few words of
  the song go to the brain as a turn. A word that loud noise seems to say
  can hold an answer for about 4 s.
- In music, the news of the agents waits for a quiet moment.
- Pipecat has no echo cancellation on the server. The phone uses the echo
  cancellation of the call, and while the bot speaks, a soft frame of the
  microphone goes as silence.
- Parakeet and the speech model of Apple run only on a Mac. On Linux, the
  bridge hears with Voxtype, or with a cloud model that `PIPECAT_STT`
  names.
