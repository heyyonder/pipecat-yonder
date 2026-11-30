"""A local voice call for Yonder.

Pipecat hears and speaks on this computer, and the brain of the Yonder bridge thinks:

    microphone -> Silero VAD + Smart Turn v3 -> speech to text (/dictate of the bridge)
               -> the Claude brain (/brain of the bridge, with all the Yonder tools)
               -> Kokoro -> speaker

Run `uv run bot.py`, then open http://localhost:7860/client and allow the microphone.
Change any part here: this file is yours. The settings below cover the common changes.
"""

import json
import os
import secrets
from pathlib import Path

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    EndWorkerFrame,
    Frame,
    LLMContextFrame,
    StartFrame,
    EndFrame,
    CancelFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

# --- Settings -------------------------------------------------------------------------------------
# The speech to text model of the bridge (bridge/dictate.ts of Yonder): "parakeet-v3", "parakeet",
# "parakeet-ultra" (Parakeet on this Mac), "apple" (the speech model of macOS), "whisper" (whisper.cpp),
# or a cloud model with its key in ~/.config/yonder/.env, such as "deepgram" or "soniox".
STT = os.getenv("YONDER_STT", "parakeet-v3")
# The voice of Kokoro, such as af_heart, af_bella, am_michael or bf_emma.
VOICE = os.getenv("KOKORO_VOICE", "af_heart")
# The Kokoro model files. Yonder's Kokoro tool keeps them here. With no files, Pipecat downloads them.
KOKORO = Path(os.getenv("KOKORO_DIR", Path.home() / ".local/share/kokoro"))
# --------------------------------------------------------------------------------------------------

YONDER = json.loads((Path.home() / ".config/yonder/config.json").read_text())
BRIDGE = f"http://127.0.0.1:{YONDER.get('port', 7787)}"
# The token tells the bridge that this program runs as the user of this computer.
HEADERS = {"x-yonder-token": YONDER.get("token", "")}
# The brain answers a note of the app that needs no words with "(quiet)".
QUIET = {"quiet", "(quiet)", "(quiet).", "quiet."}


async def dictate(http: aiohttp.ClientSession, pcm: bytes) -> str:
    """The text of one turn of the user: PCM16, mono, 16 kHz, through /dictate of the bridge."""
    stt = "" if STT == "apple" else STT
    params = {"id": secrets.token_hex(8), "end": "1", "stt": stt}
    async with http.post(f"{BRIDGE}/dictate", params=params, data=pcm, headers=HEADERS) as r:
        if r.status != 200:
            raise RuntimeError(f"/dictate: {r.status} {await r.text()}")
        return (await r.json())["text"].strip()


class YonderSTT(SegmentedSTTService):
    """Speech to text with the models of the Yonder bridge. The VAD cuts the sound into turns."""

    def __init__(self):
        super().__init__(settings=STTSettings(model=STT, language=None))

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        return 16000

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._http = aiohttp.ClientSession()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._http.close()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._http.close()

    async def run_stt(self, audio: bytes):
        text = await dictate(self._http, audio)
        logger.info(f"Heard: {text!r}")
        if text:
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601())


class YonderBrain(FrameProcessor):
    """The brain of a Yonder call (bridge/brain.ts): a Claude Code session with the tools of Yonder.

    Each turn of the user goes to POST /brain, and each text of the brain from GET /brain goes to
    the text to speech. New words of the user stop the turn that runs, as in the Claude call of the app.
    """

    def __init__(self):
        super().__init__()
        self.call = secrets.token_hex(8)
        self._after = 0
        self._stale = 0
        self._ending = False
        self._poll = None

    async def _post(self, body: dict) -> dict:
        async with self._http.post(f"{BRIDGE}/brain", json={"call": self.call, **body}, headers=HEADERS) as r:
            return await r.json()

    async def _listen(self):
        while True:
            try:
                params = {"call": self.call, "after": self._after}
                async with self._http.get(f"{BRIDGE}/brain", params=params, headers=HEADERS) as r:
                    events = await r.json()
            except aiohttp.ClientError as e:
                logger.warning(f"/brain: {e}")
                continue
            for e in events:
                self._after = max(self._after, e["n"])
                if e["n"] <= self._stale:
                    continue
                logger.info(f"Brain {e['type']}: {e['text']}")
                if e["type"] == "text" and e["text"].lower() not in QUIET:
                    await self.push_frame(TTSSpeakFrame(e["text"]))
                elif e["type"] == "end":
                    self._ending = True
                elif e["type"] == "done" and self._ending:
                    # end_call of the brain: the call ends when its last words play.
                    await self.push_frame(EndWorkerFrame())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self._http = aiohttp.ClientSession()
            # A POST with no text starts the brain early, so that the first answer does not wait for it.
            await self._post({})
            self._poll = self.create_task(self._listen())
        elif isinstance(frame, LLMContextFrame) and not frame.speculation:
            # The end of a turn of the user: the context holds the words of this turn last.
            text = frame.context.get_messages()[-1].get("content", "")
            if isinstance(text, list):
                text = " ".join(p.get("text", "") for p in text)
            if text.strip():
                reply = await self._post({"stop": True, "text": text})
                self._stale = max(self._stale, reply.get("n", 0))
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _close(self):
        if self._poll:
            await self.cancel_task(self._poll)
            self._poll = None
        if not self._http.closed:
            await self._post({"end": True})
            await self._http.close()


def kokoro() -> KokoroTTSService:
    model, voices = KOKORO / "kokoro-v1.0.onnx", KOKORO / "voices-v1.0.bin"
    files = {"model_path": str(model), "voices_path": str(voices)} if model.exists() and voices.exists() else {}
    return KokoroTTSService(settings=KokoroTTSService.Settings(voice=VOICE), **files)


transport_params = {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    # The default turn strategies of Pipecat: VAD starts a turn, and Smart Turn v3 decides when it ends.
    user, _ = LLMContextAggregatorPair(LLMContext(), user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()))
    brain = YonderBrain()
    pipeline = Pipeline([transport.input(), YonderSTT(), user, brain, kokoro(), transport.output()])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True), idle_timeout_secs=runner_args.pipeline_idle_timeout_secs)
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    await run_bot(await create_transport(runner_args, transport_params), runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
