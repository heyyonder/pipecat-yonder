---
name: pipecat
description: Change or check the Pipecat voice plugin of Yonder (the call with local speech). Use when the user wants to change its speech to text model, its voice, its turn taking or its pipeline, or asks why a Pipecat call fails.
---

# Pipecat voice plugin

The bot is `bot.py` in the folder of this plugin (`${CLAUDE_PLUGIN_ROOT}`). The Yonder bridge starts it for each call with the `start` command of `voice.json`. The user picks it in Settings › Voice › Model, and the model of its brain in Settings › Voice › Brain.

- Change the speech to text model with `PIPECAT_STT` in `~/.config/yonder/.env`: `parakeet-v3` (default), `parakeet`, `apple`, `whisper`, or a cloud model with its key in `.env`, such as `deepgram`.
- Change the voice with `PIPECAT_VOICE` in `.env`, such as `af_heart` (default), `af_bella`, `am_michael` or `bf_emma`.
- The next call uses a change. No restart of the bridge is needed.
- For any other change, edit `bot.py`: the pipeline is one list in `main`. Pipecat 1.17 services can replace each part, such as `WhisperSTTServiceMLX` or `PiperTTSService`. Use the 1.17 names (`PipelineWorker`, `WorkerRunner`), not the old names of the examples on the web.
- After a change of `pyproject.toml`, run `uv lock` and `uv sync --project ${CLAUDE_PLUGIN_ROOT}`.
- The log is `~/.config/yonder/pipecat.log`. It shows `Heard:` for each turn of the user and `Brain text:` for each answer.
- To check a change in a real call, run `bun bridge/voice-plugin-check.ts` in a checkout of Yonder.
