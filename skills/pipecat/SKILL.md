---
name: pipecat
description: Change or check the Pipecat voice plugin of Yonder (the call with local speech). Use when the user wants to change its speech to text model, its voice, its turn taking or its pipeline, or asks why a Pipecat call fails.
---

# Pipecat voice plugin

The bot is `bot.py` in the folder of this plugin (`${CLAUDE_PLUGIN_ROOT}`). The Yonder bridge starts it for each call with the `start` command of `voice.json`. The user picks it in Settings › Voice › Model.

- The user changes the voice, the model of the brain, the speech to text model and the folder of the Kokoro files in Settings › Plugins › Pipecat. The rows are in `settings.json` of this folder, and the values are in `~/.config/yonder/config.json` under `plugins.pipecat`: `voice` (such as `af_heart`, the default, or `bf_emma`), `brain` (`haiku`, `sonnet`, the default, or `opus`), `stt` (`parakeet-v3`, the default, `parakeet`, `apple`, `whisper`, or a cloud model with its key in `.env`, such as `deepgram`) and `kokoro_dir`.
- To change a value for the user, write it into `plugins.pipecat` of `config.json`. The bot gets it as `PIPECAT_VOICE`, `PIPECAT_BRAIN`, `PIPECAT_STT` or `PIPECAT_KOKORO_DIR`.
- The next call uses a change. No restart of the bridge is needed.
- For any other change, edit `bot.py`: the pipeline is one list in `main`. Pipecat 1.17 services can replace each part, such as `WhisperSTTServiceMLX` or `PiperTTSService`. Use the 1.17 names (`PipelineWorker`, `WorkerRunner`), not the old names of the examples on the web.
- After a change of `pyproject.toml`, run `uv lock` and `uv sync --project ${CLAUDE_PLUGIN_ROOT}`.
- The log is `~/.config/yonder/pipecat.log`. It shows `Heard:` for each turn of the user and `Brain text:` for each answer.
- To check a change in a real call, run `bun bridge/voice-plugin-check.ts` in a checkout of Yonder.
- To review the turns of a call, put `PIPECAT_CAPTURE=1` in `~/.config/yonder/.env`. Each call then writes `mic.wav` and `events.jsonl` to `~/.config/yonder/pipecat-captures/<time>-<call>/`. Read them with Python; never play the sound aloud.
