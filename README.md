# pipecat-yonder

Local voice calls for [Yonder](https://github.com/heyyonder/yonder), built on
[Pipecat](https://github.com/pipecat-ai/pipecat). The sound stays on your
computer:

```
microphone -> Silero VAD + Smart Turn v3 -> speech to text of the bridge (Parakeet)
           -> the Claude brain of the bridge, with all the Yonder tools
           -> Kokoro -> speaker
```

- **Hear:** the `/dictate` endpoint of the Yonder bridge, so each speech to
  text model of Yonder works: Parakeet, the speech model of Apple,
  whisper.cpp, or a cloud model with your key.
- **Think:** the brain of the Claude call of Yonder (`/brain`): a Claude Code
  session on your Claude plan, with the tools of Yonder.
- **Speak:** Kokoro-82M on the CPU, with the model files of Yonder's Kokoro
  tool (`~/.local/share/kokoro`). With no files, Pipecat downloads them.
- **Turns:** Pipecat's Silero VAD starts a turn, and Smart Turn v3 decides
  from the sound when you finished. Talk over the bot to stop it.

The plan for local voice in Yonder is
[heyyonder/yonder#32](https://github.com/heyyonder/yonder/issues/32).

## Run it

You need macOS with the Yonder bridge running, and
[uv](https://docs.astral.sh/uv/).

1. Run `uv run bot.py`. The first run installs Python 3.12 and Pipecat
   (about 400 MB).
2. Open <http://localhost:7860/client>.
3. Click Connect, and allow the microphone.

## Change it

`bot.py` is yours. The settings at its top cover the common changes:

| Variable | What it sets | Default |
|---|---|---|
| `YONDER_STT` | The speech to text model of the bridge: `parakeet-v3`, `parakeet`, `apple`, `whisper`, `deepgram`, `soniox` | `parakeet-v3` |
| `KOKORO_VOICE` | The voice of Kokoro, such as `af_bella`, `am_michael` or `bf_emma` | `af_heart` |
| `KOKORO_DIR` | The folder with `kokoro-v1.0.onnx` and `voices-v1.0.bin` | `~/.local/share/kokoro` |

Example: `YONDER_STT=apple KOKORO_VOICE=bf_emma uv run bot.py`.

For a bigger change, edit the pipeline in `run_bot`. Each part is a Pipecat
1.17 service, so you can put in another one, such as `WhisperSTTServiceMLX`,
`PiperTTSService` or a local LLM with `OpenAILLMService(base_url=...)`.

## As a Yonder plugin

This folder is also a Claude Code plugin with one skill, so the agents of
Yonder know how to start the bot and change it. Put the folder in
`~/.config/yonder/plugins/pipecat/` (a clone or a link). Each new agent
loads it.

## Limits

- The bot uses the one brain of the bridge. A call from the phone at the
  same time takes it over.
- The call runs in the browser of this computer. The phone app does not
  use it yet (step 5 of the plan).
- Parakeet and the speech model of Apple run only on a Mac. On Linux, the
  bridge hears with Voxtype, or with a cloud model that `YONDER_STT` names.
