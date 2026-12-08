#
# Copyright (c) 2026, Deepslate
#
# SPDX-License-Identifier: Apache 2.0
#

"""
Deepslate + Pipecat — playback duck check over LiveKit
======================================================
A voice bot that talks at length, so a caller can talk over it, and logs one
JSON line per event to ``VERIFY_LOG``:

    duck            PlaybackDuck (ducked)
    playback_clear  PlaybackClearBuffer
    vad             VAD state transition (from, to)
    response_begin / response_end

With ``VERIFY_DUMP`` set, each turn's audio as received goes to
``$VERIFY_DUMP-turn<N>.pcm``.

The model comes from ``DEEPSLATE_MODEL`` (default ``opal-v3.0-preview``, which
sends ducks). Set ``PLAYBACK_DUCK_DISABLE=1`` for a control run in which the
bot logs duck messages but ignores them.

Run against a local LiveKit dev server:
    uv run python playback_duck_bot.py --room duck-pipecat
"""

import argparse
import asyncio
import json
import os
import time

from deepslate.pipecat import (
    DeepslateOptions,
    DeepslateRealtimeLLMService,
    HostedTtsConfig,
)
from dotenv import load_dotenv
from livekit import api
from loguru import logger
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.transports.livekit.transport import LiveKitParams, LiveKitTransport

load_dotenv(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".env"))

_T0 = time.monotonic()
_LOG_PATH = os.environ.get("VERIFY_LOG", "playback_duck_bot.jsonl")
_duck_disabled = os.environ.get("PLAYBACK_DUCK_DISABLE") == "1"

INSTRUCTIONS = (
    "You are a storyteller on a phone call. Whatever the caller says, answer with a long, "
    "detailed story of at least eight sentences. Never ask questions and never stop early."
)


def log(event: str, **kw) -> None:
    rec = {"t_ms": round((time.monotonic() - _T0) * 1000), "event": event, **kw}
    with open(_LOG_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _log_calls(cls, name, fn):
    original = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        fn(*args, **kwargs)
        return original(self, *args, **kwargs)

    setattr(cls, name, wrapper)


def _dump_audio(pcm, sample_rate, channels, transcript=None, turn_id=None):
    dump = os.environ.get("VERIFY_DUMP")
    if dump and turn_id is not None:
        with open(f"{dump}-turn{turn_id}.pcm", "ab") as fh:
            fh.write(pcm)


def _install_logging() -> None:
    s = DeepslateRealtimeLLMService
    on_duck = s.on_playback_duck

    async def logged_duck(self, ducked: bool) -> None:
        log("duck", ducked=ducked, ignored=_duck_disabled)
        if not _duck_disabled:
            await on_duck(self, ducked)

    s.on_playback_duck = logged_duck
    _log_calls(s, "on_playback_buffer_clear", lambda: log("playback_clear"))
    _log_calls(
        s,
        "on_vad_state_event",
        lambda from_state, to_state, session_time_ms, packet_id: log("vad", from_state=from_state, to_state=to_state),
    )
    _log_calls(s, "on_response_begin", lambda turn_id=0: log("response_begin", turn=turn_id))
    _log_calls(s, "on_response_end", lambda turn_id=0: log("response_end", turn=turn_id))
    _log_calls(s, "on_audio_chunk", _dump_audio)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True)
    args = ap.parse_args()
    _install_logging()

    url = os.environ.get("LIVEKIT_URL", "ws://localhost:7880")
    token = (
        api.AccessToken(os.environ.get("LIVEKIT_API_KEY", "devkey"), os.environ.get("LIVEKIT_API_SECRET", "secret"))
        .with_identity("pipecat-bot")
        .with_grants(api.VideoGrants(room_join=True, room=args.room))
        .to_jwt()
    )
    transport = LiveKitTransport(
        url=url,
        token=token,
        room_name=args.room,
        params=LiveKitParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    model = os.environ.get("DEEPSLATE_MODEL") or "opal-v3.0-preview"
    llm = DeepslateRealtimeLLMService(
        options=DeepslateOptions.from_env(system_prompt=INSTRUCTIONS, model=model),
        tts_config=HostedTtsConfig(voice_id=os.environ["DEEPSLATE_VOICE_ID"]),
    )
    task = PipelineTask(
        Pipeline([transport.input(), llm, transport.output()]),
        params=PipelineParams(allow_interruptions=True),
    )

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport, participant_id):
        await task.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "system", "content": "Start telling a long story about a lighthouse keeper."}],
                run_llm=True,
            )
        )

    @transport.event_handler("on_participant_left")
    async def on_participant_left(transport, participant, reason):
        await task.cancel()

    log("start", model=model, duck_disabled=_duck_disabled, room=args.room)
    logger.info(f"joining {args.room}")
    await PipelineRunner(handle_sigint=True).run(task)


if __name__ == "__main__":
    asyncio.run(main())
