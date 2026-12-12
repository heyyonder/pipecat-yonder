"""The Pipecat voice plugin of Yonder (README.md).

The bridge starts this bot for one call, with the start command of voice.json: `uv run bot.py <port> <call>`. The app sends the sound of the microphone to
the bridge, and the bridge sends it here over a WebSocket on 127.0.0.1:<port>:

    microphone -> Silero VAD + Smart Turn v3 -> speech to text (/dictate of the bridge)
               -> the brain of the call (/brain of the bridge, with the tools of Yonder)
               -> Kokoro -> the speaker of the app

The settings come from the environment: the bridge gives the value of each row of settings.json (Settings › Plugins ›
Pipecat in Yonder) as PIPECAT_<KEY>, and each PIPECAT_ line of ~/.config/yonder/.env.
"""

import asyncio
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import numpy as np
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    SystemFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.xai.tts import XAITTSService
from pipecat.transports.websocket.server import SingleClientWebsocketServerParams, SingleClientWebsocketServerTransport
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

# The speech to text model of the bridge (bridge/dictate.ts): "parakeet-v3", "parakeet", "parakeet-ultra" (Parakeet on
# this Mac), "apple" (the speech model of macOS), "whisper" (whisper.cpp), or a cloud model whose key is in .env, such as
# "deepgram" or "soniox".
STT = os.getenv("PIPECAT_STT", "parakeet-v3")
# The voice of Kokoro, such as af_heart, af_bella, am_michael or bf_emma.
VOICE = os.getenv("PIPECAT_VOICE", "af_heart")
# The Kokoro model files of Yonder's Kokoro tool. With no files, Pipecat downloads them.
KOKORO = Path(os.getenv("PIPECAT_KOKORO_DIR") or os.getenv("KOKORO_DIR") or Path.home() / ".local/share/kokoro")
# The voice of the bot: "kokoro" (on this computer) or "grok" (the text to speech of xAI, with XAI_API_KEY in .env).
TTS = os.getenv("PIPECAT_TTS", "kokoro")
# The Grok voice: Liora, the voice of the Grok call of Yonder (GROK_VOICES in src/voice.ts of Yonder).
GROK_VOICE = os.getenv("PIPECAT_GROK_VOICE", "liora")
# The text to speech of xAI is 2.7 dB softer than the Grok call (RMS -21.7 against -19.0 dBFS for Liora), so the bot
# raises it by 3 dB. The peaks of Liora are at -4.6 dBFS, so a sample clips only past the clamp.
GROK_GAIN = 1.4
# The model of the brain: "haiku", "sonnet" or "opus". Empty: the bridge picks Sonnet.
BRAIN = os.getenv("PIPECAT_BRAIN", "")
# The rates on the WebSocket: the app sends PCM16 at 16 kHz, and gets PCM16 at 24 kHz, the rate of Kokoro.
IN_RATE, OUT_RATE = 16000, 24000

# The bridge gives its address and its token. A bot that runs by hand reads them from the config of Yonder.
CONFIG = json.loads((Path.home() / ".config/yonder/config.json").read_text()) if not os.getenv("YONDER_BRIDGE") else {}
BRIDGE = os.getenv("YONDER_BRIDGE") or f"http://127.0.0.1:{CONFIG.get('port', 7787)}"
# The token tells the bridge that this program runs as the user of this computer.
HEADERS = {"x-yonder-token": os.getenv("YONDER_TOKEN") or CONFIG.get("token", "")}
# The brain answers a note of the app that needs no words with "(quiet)". A model can add a dot or drop the brackets.
QUIET = {"quiet", "(quiet)", "(quiet).", "quiet."}
# A natural pause, in seconds: a note of the app goes to the brain only after this time with no words of the user and
# no voice of the bot.
PAUSE = 2.0


@dataclass
class NoteFrame(SystemFrame):
    """A note of the app, such as news of the agents. A system frame, so an interruption does not drop it."""

    text: str


class YonderSerializer(FrameSerializer):
    """The frames on the WebSocket to the bridge: binary frames are PCM16, and text frames are JSON events."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        if isinstance(frame, EndFrame):
            # The end of the call, after the last sound: end_call of the brain (EndWorkerFrame below).
            return json.dumps({"type": "hangup"})
        if isinstance(frame, InterruptionFrame):
            # The user spoke over the bot: the app drops the sound that it did not play yet.
            return json.dumps({"type": "interrupt"})
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)) and not self.should_ignore_frame(frame):
            return json.dumps(frame.message)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            return InputAudioRawFrame(audio=data, sample_rate=IN_RATE, num_channels=1)
        # A note of the app, such as news of the agents (POST /voice?note of the bridge).
        event = json.loads(data)
        return NoteFrame(text=event["text"]) if event.get("type") == "note" else None


async def dictate(http: aiohttp.ClientSession, pcm: bytes) -> str:
    """The text of one turn of the user: PCM16, mono, 16 kHz, through /dictate of the bridge."""
    params = {"id": secrets.token_hex(8), "end": "1", "stt": "" if STT == "apple" else STT}
    async with http.post(f"{BRIDGE}/dictate", params=params, data=pcm, headers=HEADERS) as r:
        if r.status != 200:
            raise RuntimeError(f"/dictate: {r.status} {await r.text()}")
        return (await r.json())["text"].strip()


class YonderSTT(SegmentedSTTService):
    """Speech to text with the models of the bridge. The VAD cuts the sound into turns."""

    def __init__(self):
        super().__init__(settings=STTSettings(model=STT, language=None))

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        return IN_RATE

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
    """The brain of the call (bridge/brain.ts): a Claude Code session with the tools of Yonder.

    Each turn of the user goes to POST /brain, and each text of the brain from GET /brain goes to Kokoro. New words of
    the user stop the turn that runs, as in the Claude call. Each event also goes to the app, which shows the words and
    does the tools of the screen.

    The bot never speaks over the user, as in a phone call. A note of the app, such as "an agent needs you", waits for
    a natural pause: the user does not talk, the bot does not speak, the brain has no turn, and PAUSE seconds passed.
    An event of the brain that comes while the user talks waits for the end of the turn. The next words of the user
    make it stale, and a note that the user did not hear goes again in the next pause.
    """

    def __init__(self, call: str):
        super().__init__()
        self.call = call
        self._after = 0
        self._stale = 0
        self._ending = False
        self._poll = None
        self._pump_task = None
        self._http = None
        self._notes: list[str] = []  # The notes of the app that wait for a pause.
        self._held: list[dict] = []  # The events of the brain that came while the user talked.
        self._note: str | None = None  # The note that the brain answers now, until the user hears a word of it.
        self._user = False  # The user talks: a turn of Smart Turn runs.
        self._bot = False  # The bot speaks, or Kokoro makes the sound of a text.
        self._busy = False  # The brain has a turn.
        self._last = time.monotonic()  # The end of the last words of the user or of the bot.

    async def _post(self, body: dict) -> dict:
        async with self._http.post(f"{BRIDGE}/brain", json={"call": self.call, **body}, headers=HEADERS) as r:
            return await r.json()

    async def _warm(self):
        """Starts the brain at the start of the call, so the first answer does not wait. The model counts only here."""
        try:
            await self._post({"model": BRAIN} if BRAIN else {})
        except (aiohttp.ClientError, ValueError) as e:
            logger.warning(f"/brain: {e}")

    async def _tell(self, event: dict):
        await self.push_frame(OutputTransportMessageUrgentFrame(message=event))

    async def _listen(self):
        while True:
            try:
                params = {"call": self.call, "after": self._after}
                async with self._http.get(f"{BRIDGE}/brain", params=params, headers=HEADERS) as r:
                    events = await r.json()
            except (aiohttp.ClientError, ValueError) as e:
                logger.warning(f"/brain: {e}")
                await asyncio.sleep(1)
                continue
            for e in events:
                self._after = max(self._after, e["n"])
                # The events stay in order, so an event after a held one waits too.
                if self._user or self._held:
                    self._held.append(e)
                else:
                    await self._event(e)

    async def _event(self, e: dict):
        if e["n"] <= self._stale:
            return
        logger.info(f"Brain {e['type']}: {e['text']}")
        if e["type"] == "text":
            if e["text"].lower() in QUIET:
                return
            self._note = None
            # Kokoro needs a moment before the first sound, and the pause must not start before it.
            self._bot = True
            await self.push_frame(TTSSpeakFrame(e["text"]))
        await self._tell(e)
        if e["type"] == "done" and e["text"] != "stopped":
            self._busy = False
            self._note = None
        if e["type"] == "end":
            self._ending = True
        elif e["type"] == "done" and self._ending:
            # end_call of the brain: the call ends when its last words play.
            await self.push_frame(EndWorkerFrame())

    async def _pump(self):
        """Gives the held events and the notes of the app to the call in a natural pause."""
        while True:
            await asyncio.sleep(0.2)
            if self._user or time.monotonic() - self._last < PAUSE:
                continue
            # Release from the front of the list: while it is not empty, _listen adds new events after the held ones.
            held = bool(self._held)
            while self._held and not self._user:
                await self._event(self._held.pop(0))
            if held or self._bot or self._busy or not self._notes:
                continue
            self._note = self._notes.pop(0)
            self._busy = True
            try:
                await self._post({"text": self._note})
            except (aiohttp.ClientError, ValueError) as e:
                logger.warning(f"/brain: {e}")
                self._busy = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self._http = aiohttp.ClientSession()
            await self._warm()
            self._poll = self.create_task(self._listen())
            self._pump_task = self.create_task(self._pump())
        elif isinstance(frame, NoteFrame):
            self._notes.append(frame.text)
        elif isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)):
            self._user = isinstance(frame, UserStartedSpeakingFrame)
            self._last = time.monotonic()
            # The words of the user interrupt the voice of the bot, also a sound that did not start yet.
            if self._user:
                self._bot = False
            await self.push_frame(frame, direction)
        elif isinstance(frame, (BotStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            self._bot = isinstance(frame, BotStartedSpeakingFrame)
            self._last = time.monotonic()
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMContextFrame) and not frame.speculation:
            # The end of a turn of the user: the context holds the words of this turn last.
            last = frame.context.get_messages()[-1]
            text = last.get("content", "") if last.get("role") == "user" else ""
            if isinstance(text, list):
                text = " ".join(p.get("text", "") for p in text)
            if text.strip():
                # The words of the user stop the turn of a note that the user did not hear yet, so it goes again later.
                if self._note:
                    self._notes.insert(0, self._note)
                    self._note = None
                self._busy = True
                await self._tell({"type": "heard", "text": text})
                reply = await self._post({"stop": True, "text": text})
                self._stale = max(self._stale, reply.get("n", 0))
                # The held events of the stopped turn are stale, so the answer to these words does not wait behind them.
                self._held = [e for e in self._held if e["n"] > self._stale]
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _close(self):
        if self._poll:
            await self.cancel_task(self._poll)
            self._poll = None
        if self._pump_task:
            await self.cancel_task(self._pump_task)
            self._pump_task = None
        if self._http and not self._http.closed:
            await self._http.close()


def kokoro() -> KokoroTTSService:
    model, voices = KOKORO / "kokoro-v1.0.onnx", KOKORO / "voices-v1.0.bin"
    files = {"model_path": str(model), "voices_path": str(voices)} if model.exists() and voices.exists() else {}
    return KokoroTTSService(settings=KokoroTTSService.Settings(voice=VOICE), **files)


def xai_key() -> str:
    """XAI_API_KEY of ~/.config/yonder/.env. The bridge gives the bot only the PIPECAT_ lines of that file."""
    env = Path.home() / ".config/yonder/.env"
    lines = env.read_text().splitlines() if env.exists() else []
    found = [l.split("=", 1)[1].strip().strip("'\"") for l in lines if l.startswith("XAI_API_KEY=")]
    key = os.getenv("XAI_API_KEY") or (found[0] if found else "")
    if not key:
        raise RuntimeError("Put XAI_API_KEY=... in ~/.config/yonder/.env for the Grok voice.")
    return key


class Louder(FrameProcessor):
    """Raises the sound of the Grok voice by GROK_GAIN, as loud as the Grok call."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, OutputAudioRawFrame):
            pcm = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) * GROK_GAIN
            frame.audio = np.clip(pcm, -32768, 32767).astype(np.int16).tobytes()
        await self.push_frame(frame, direction)


def tts():
    if TTS == "grok":
        return XAITTSService(api_key=xai_key(), sample_rate=OUT_RATE, settings=XAITTSService.Settings(voice=GROK_VOICE))
    return kokoro()


async def main(port: int, call: str):
    serializer = YonderSerializer()
    transport = SingleClientWebsocketServerTransport(
        host="127.0.0.1",
        port=port,
        params=SingleClientWebsocketServerParams(audio_in_enabled=True, audio_out_enabled=True, serializer=serializer),
    )
    # The default turn strategies of Pipecat: the VAD starts a turn, and Smart Turn v3 decides when it ends. A turn with
    # no words, such as a cough, gets no answer.
    params = LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer(), empty_user_turn=None)
    user, _ = LLMContextAggregatorPair(LLMContext(), user_params=params)
    pipeline = Pipeline([transport.input(), YonderSTT(), user, YonderBrain(call), tts(), *([Louder()] if TTS == "grok" else []), transport.output()])
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE))
    runner = WorkerRunner(handle_sigint=True)

    @transport.event_handler("on_websocket_ready")
    async def on_ready(transport):
        # The bridge waits for this line before it connects.
        print("ready", flush=True)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), sys.argv[2]))
