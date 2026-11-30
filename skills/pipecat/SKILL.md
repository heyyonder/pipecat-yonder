---
name: pipecat
description: Start, stop or change the local voice call of Yonder (the pipecat-yonder bot). Use when the user wants to talk to Yonder with local speech, test the Pipecat voice, or change its speech to text model, its voice or its turn taking.
---

# Pipecat voice call

The bot is `bot.py` in the folder of this plugin (`${CLAUDE_PLUGIN_ROOT}`). It hears and speaks on this computer, and the brain of the Yonder bridge thinks.

- Start it in a new session, so it keeps running: `cd ${CLAUDE_PLUGIN_ROOT} && uv run bot.py`. Then give the user http://localhost:7860/client. They click Connect and allow the microphone.
- Stop it: `pkill -f "uv run bot.py"`. Only one bot runs on port 7860.
- Change the speech to text model with `YONDER_STT`: `parakeet-v3` (default), `parakeet`, `apple`, `whisper`, or a cloud model with its key in `~/.config/yonder/.env`, such as `deepgram`.
- Change the voice with `KOKORO_VOICE`, such as `af_heart` (default), `af_bella`, `am_michael` or `bf_emma`.
- For any other change, edit `bot.py`: the pipeline is one list in `run_bot`. Pipecat 1.17 services can replace each part, such as `WhisperSTTServiceMLX` or `PiperTTSService`. Use the 1.17 names (`PipelineWorker`, `WorkerRunner`), not the old names of the examples on the web.
- The log shows `Heard:` for each turn of the user and `Brain text:` for each answer.
