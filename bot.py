"""The Pipecat voice plugin of Yonder (README.md).

The bridge starts this bot for one call, with the start command of voice.json: `uv run bot.py <port> <call>`. The app sends the sound of the microphone to
the bridge, and the bridge sends it here over a WebSocket on 127.0.0.1:<port>:

    microphone -> Silero VAD + Smart Turn v3 -> speech to text (/dictate of the bridge, streamed during the turn)
               -> the brain of the call (/brain of the bridge, with the tools of Yonder)
               -> Kokoro -> the speaker of the app

The settings come from the environment: the bridge gives the value of each row of settings.json (Settings › Plugins ›
Pipecat in Yonder) as PIPECAT_<KEY>, and each PIPECAT_ line of ~/.config/yonder/.env.
"""

import asyncio
import atexit
import json
import os
import re
import secrets
import shutil
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import numpy as np
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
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
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.services.xai.tts import XAITTSService
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from pipecat.turns.user_stop import BaseUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import StrategyMode, UserTurnStrategies, UserTurnStrategiesParams, default_user_turn_stop_strategies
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
# The Silero VAD that starts and stops a turn. Empty keeps the values of Pipecat: confidence 0.7, start_secs 0.2,
# stop_secs 0.2, min_volume 0.6. A higher confidence or min_volume hears less of the music and the noise of the room,
# and also less of a soft voice.
VAD = {k: float(v) for k in ("confidence", "start_secs", "stop_secs", "min_volume") if (v := os.getenv(f"PIPECAT_VAD_{k.upper()}"))}
# Music or noise keeps the VAD on "speaking", or starts it again right after the user stops, so the turn never ends and
# the bot never answers. When a turn has words and no new word comes for STALL seconds while the VAD still hears
# speech, the turn ends with these words (NoiseStop). 0 turns this off. A person who talks gets new words about each second.
STALL = float(os.getenv("PIPECAT_STALL", "2.0"))
# The speech to text models that give the text while the user talks. With one of them and STALL, a turn starts with
# the first word, not with the VAD, so music or noise alone does not open a turn or stop the voice of the bot. One
# word still starts it, so "stop" still stops the bot.
STREAMING = STT in {"parakeet-v3", "parakeet", "parakeet-ultra", "apple", "deepgram", "soniox"}
NOISE = bool(STALL) and STREAMING
# The sound before the VAD reports speech, which holds the first word: the VAD reports it up to most of a second late.
PRE = 1.0
# Silence after the last word, so that the model hears the end of the speech and finishes the last word.
TAIL = 0.5
# 1 records each call for a review: the sound that the bot hears (after the gain and the echo gate of the app) and its
# events, in ~/.config/yonder/pipecat-captures/. Nothing leaves the computer, and nothing plays.
CAPTURE = os.getenv("PIPECAT_CAPTURE", "") not in ("", "0", "false", "off")
CAPTURES = Path.home() / ".config/yonder/pipecat-captures"
# The captures that stay: the newest ones.
KEEP = 30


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


async def dictate(http: aiohttp.ClientSession, id: str, pcm: bytes, end: bool) -> str:
    """One part of a turn of the user (PCM16, mono, 16 kHz) to /dictate of the bridge, and the text of the turn so far."""
    params = {"id": id, "stt": "" if STT == "apple" else STT, **({"end": "1"} if end else {})}
    async with http.post(f"{BRIDGE}/dictate", params=params, data=pcm, headers=HEADERS) as r:
        if r.status != 200:
            raise RuntimeError(f"/dictate: {r.status} {await r.text()}")
        return (await r.json())["text"].strip()


@dataclass
class Turn:
    """The sound of one turn of the user on its way to /dictate, and its text so far."""

    id: str = field(default_factory=lambda: secrets.token_hex(8))
    sound: bytearray = field(default_factory=bytearray)  # The sound that did not go yet.
    text: str = ""
    changed: float = field(default_factory=time.monotonic)  # When the text changed last.
    end: bool = False
    task: asyncio.Task | None = None


class YonderSTT(STTService):
    """Speech to text with the models of the bridge, streamed: the sound of a turn goes to /dictate in parts of 100 ms
    while the user talks, so the text is ready when the VAD stops.

    The bot sent each turn whole after the VAD stopped before. Deepgram reads a stream at the speed of speech, so the
    text then came as late as the turn was long: 2.3 s for "Yes, please." and 5 s for a turn of 5 s. Streamed, the text
    comes 0.3 s after the end.
    """

    def __init__(self, capture: "Capture | None"):
        super().__init__(settings=STTSettings(model=STT, language=None), ttfs_p99_latency=1.0)
        self._capture = capture
        self._pre = bytearray()
        self._turn: Turn | None = None
        self._http = None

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
        # The sound goes to /dictate in _send, not frame by frame.
        yield None

    async def process_audio_frame(self, frame: InputAudioRawFrame, direction: FrameDirection):
        if self._turn:
            self._turn.sound += frame.audio
        else:
            self._pre += frame.audio
            del self._pre[: max(0, len(self._pre) - int(PRE * IN_RATE) * 2)]

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._open(bytes(self._pre))
            self._pre.clear()
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._turn:
            self._close(self._turn)

    def _open(self, sound: bytes):
        if self._turn:
            self._close(self._turn)
        self._turn = turn = Turn(sound=bytearray(sound))
        turn.task = self.create_task(self._send(turn))

    def _close(self, turn: Turn):
        turn.sound += bytes(int(TAIL * IN_RATE) * 2)
        turn.end = True
        if self._turn is turn:
            self._turn = None

    async def _send(self, turn: Turn):
        while True:
            await asyncio.sleep(0.1)
            end = turn.end
            part = bytes(turn.sound)
            turn.sound.clear()
            if not part and not end:
                continue
            try:
                text = (await dictate(self._http, turn.id, part, end)).strip()
            except (aiohttp.ClientError, RuntimeError, ValueError) as e:
                logger.warning(f"/dictate: {e}")
                if not end:
                    continue
                text = turn.text
            if text != turn.text:
                turn.text, turn.changed = text, time.monotonic()
                if not end:
                    await self.push_frame(InterimTranscriptionFrame(text, self._user_id, time_now_iso8601()))
            if end:
                break
            if STALL and text and time.monotonic() - turn.changed > STALL:
                # The VAD still hears speech, but the words stopped: music or noise. The words go as a final text, so
                # that NoiseStop can end the turn, and a new part takes the sound that comes next.
                logger.info(f"Stall: no new words for {STALL} s while the VAD hears speech")
                if self._capture:
                    self._capture.note("stall", text)
                self._close(turn)
                self._open(b"")
        logger.info(f"Heard: {turn.text!r}")
        if turn.text:
            frame = TranscriptionFrame(turn.text, self._user_id, time_now_iso8601())
            frame.finalized = True
            await self.push_frame(frame)


@dataclass
class NoiseVADStop(VADUserStoppedSpeakingFrame):
    """The end of the speech for the turn strategies, from NoiseStop. The VAD itself still hears sound."""


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


class NoiseStop(BaseUserTurnStopStrategy):
    """Ends a turn of the user when the VAD still hears speech and no new word came for STALL seconds: music or noise
    in the room. Smart Turn decides only after the VAD stops, so without this the turn waits for the end of the music.
    A turn with no final text yet waits 1 s more, for the final text of YonderSTT. Noise can seem to say a word and then
    none, and that turn then ends with no text and gets no answer."""

    def __init__(self, capture: "Capture | None"):
        super().__init__()
        self._capture = capture
        self.aggregator: FrameProcessor | None = None  # The user aggregator, set after it exists.
        self._vad = False  # The VAD hears speech. It belongs to the user, not to the turn, so a new turn keeps it.
        self._reset()

    def _reset(self):
        self._words: list[str] = []
        self._final = False
        self._interim = False
        self._last = time.monotonic()  # When a new word came last.
        self._done = False

    async def handle_user_turn_started(self):
        self._reset()

    async def handle_user_turn_stopped(self):
        self._reset()

    async def process_frame(self, frame: Frame):
        await super().process_frame(frame)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad = True
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and not isinstance(frame, NoiseVADStop):
            self._vad = False
        elif isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            # A final text with the words of the interim one before it is no new word.
            new = words(frame.text)
            if new != self._words:
                self._words, self._last = new, time.monotonic()
            self._final = self._final or isinstance(frame, TranscriptionFrame)
            self._interim = self._interim or isinstance(frame, InterimTranscriptionFrame)
        elif isinstance(frame, InputAudioRawFrame):
            # Each frame of sound, about each 100 ms, is a tick of the check.
            wait = STALL if self._final else STALL + 1.0
            if (self._final or self._interim) and self._vad and not self._done and time.monotonic() - self._last > wait:
                self._done = True
                logger.info(f"NoiseStop: no new word for {STALL} s while the VAD hears speech")
                if self._capture:
                    self._capture.note("noise_stop", " ".join(self._words))
                await self.report_user_turn_stopped()
                # Pipecat never ends a turn while the VAD hears speech, so the turn strategies get the end of the
                # speech here. Else the turn and its brain wait for the end of the music.
                if self.aggregator:
                    await self.aggregator.queue_frame(NoiseVADStop(stop_secs=STALL))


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
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            # The user can talk before the first word starts the turn (NOISE), so a note waits PAUSE after it too.
            self._last = time.monotonic()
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
                # The turn is over for the brain. Pipecat ends a turn only after the VAD stops, and music or noise can
                # keep the VAD on, so the answer must not wait for UserStoppedSpeakingFrame (NoiseStop).
                self._user = False
                self._last = time.monotonic()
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


class Capture(BaseObserver):
    """Records a call for a review of its turns: mic.wav, the sound that the bot hears, and events.jsonl, one line for
    each event with `t`, the seconds since the start of the call, and `audio`, the seconds of sound so far. The two
    differ when the sound comes in bursts. `reply` is the time from the end of a turn to the first sound of the bot."""

    def __init__(self, call: str):
        super().__init__()
        CAPTURES.mkdir(parents=True, exist_ok=True)
        for old in sorted(CAPTURES.iterdir())[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)
        self.dir = CAPTURES / f"{time.strftime('%Y%m%d-%H%M%S')}-{call}"
        self.dir.mkdir()
        self._wav = wave.open(str(self.dir / "mic.wav"), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(IN_RATE)
        self._events = (self.dir / "events.jsonl").open("a")
        self._start = time.monotonic()
        self._samples = 0
        self._seen: set[int] = set()
        self._stopped: float | None = None  # The end of the last turn of the user, until the bot speaks.
        atexit.register(self.close)
        # The result of Smart Turn is only in the log of Pipecat.
        logger.add(lambda m: self.note("smart_turn", m.record["message"].split(": ")[-1]), filter=lambda r: "End of Turn result" in r["message"], format="{message}")
        logger.info(f"Capture: {self.dir}")

    def note(self, event: str, text: str = "", **more):
        if self._events.closed:
            return
        line = {"t": round(time.monotonic() - self._start, 3), "audio": round(self._samples / IN_RATE, 3), "event": event}
        self._events.write(json.dumps({**line, **({"text": text} if text else {}), **more}) + "\n")
        self._events.flush()

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        # A frame goes through each processor: it counts at its first push.
        if not data.first_push:
            return
        if isinstance(frame, InputAudioRawFrame):
            if not self._wav._file:
                return
            # writeframes fixes the header of the WAV each time, and the flush puts it on the disk, so the file stays
            # whole when the bridge kills the bot at the end of the call.
            self._wav.writeframes(frame.audio)
            self._wav._file.flush()
            self._samples += len(frame.audio) // 2
            return
        names = {
            VADUserStartedSpeakingFrame: "vad_start",
            VADUserStoppedSpeakingFrame: "vad_stop",
            UserStartedSpeakingFrame: "turn_start",
            UserStoppedSpeakingFrame: "turn_end",
            InterimTranscriptionFrame: "interim",
            TranscriptionFrame: "final",
            TTSSpeakFrame: "brain_text",
            BotStartedSpeakingFrame: "bot_start",
            BotStoppedSpeakingFrame: "bot_stop",
            InterruptionFrame: "interrupt",
        }
        event = names.get(type(frame))
        # A broadcast frame goes both ways as two frames: the second one does not count.
        if not event or frame.broadcast_sibling_id in self._seen:
            return
        self._seen.add(frame.id)
        more = {}
        if event == "turn_end":
            self._stopped = time.monotonic()
        elif event in ("brain_text", "bot_start") and self._stopped:
            more["reply" if event == "bot_start" else "brain"] = round(time.monotonic() - self._stopped, 3)
            if event == "bot_start":
                self._stopped = None
        self.note(event, getattr(frame, "text", ""), **more)

    def close(self):
        if self._wav._file:
            self._wav.close()
        if not self._events.closed:
            self._events.close()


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
    # A turn with no words, such as a cough, gets no answer.
    # With NOISE: the first word starts a turn, and Smart Turn or NoiseStop ends it, the first one that decides. Else
    # the default turn strategies of Pipecat.
    capture = Capture(call) if CAPTURE else None
    noise = NoiseStop(capture) if NOISE else None
    strategies = UserTurnStrategies(start=[TranscriptionUserTurnStartStrategy()], stop=default_user_turn_stop_strategies() + [noise]) if noise else None
    params = LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(**VAD)),
        empty_user_turn=None,
        user_turn_strategies=strategies,
        user_turn_strategies_params=UserTurnStrategiesParams(stop_mode=StrategyMode.FIRST),
    )
    user, _ = LLMContextAggregatorPair(LLMContext(), user_params=params)
    if noise:
        noise.aggregator = user
    pipeline = Pipeline([transport.input(), YonderSTT(capture), user, YonderBrain(call), tts(), *([Louder()] if TTS == "grok" else []), transport.output()])
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=IN_RATE, audio_out_sample_rate=OUT_RATE), observers=[capture] if capture else [])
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
