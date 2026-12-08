# Copyright 2026 Deepslate
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Deepslate + LiveKit — playback duck check
=========================================
A voice agent that talks at length, so a caller can talk over it, and logs one
JSON line per event to ``VERIFY_LOG``:

    duck            PlaybackDuck (ducked)
    playback_clear  PlaybackClearBuffer
    vad             VAD state transition (from, to)
    response_begin / response_end

With ``VERIFY_DUMP`` set, each turn's audio as received goes to
``$VERIFY_DUMP-turn<N>.pcm``.

The model comes from ``DEEPSLATE_MODEL`` (default ``opal-v3.0-preview``, which
sends ducks). Set ``PLAYBACK_DUCK_DISABLE=1`` for a control run in which the
agent logs duck messages but ignores them.

Run against a local dev server (see the verify-deepslate-sdks skill):
    uv run python playback_duck_agent.py dev
"""

import json
import os
import time

from deepslate.livekit import HostedTtsConfig, RealtimeModel
from deepslate.livekit.realtime import DeepslateRealtimeSession
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession

load_dotenv(os.environ.get("DEEPSLATE_ENV_FILE") or os.path.join(os.path.dirname(os.path.realpath(__file__)), ".env"))

_T0 = time.monotonic()
_LOG_PATH = os.environ.get("VERIFY_LOG", "playback_duck_agent.jsonl")
_duck_disabled = os.environ.get("PLAYBACK_DUCK_DISABLE") == "1"

INSTRUCTIONS = (
    "You are a storyteller on a phone call. Whatever the caller says, answer with a long, "
    "detailed story of at least eight sentences. Never ask questions and never stop early."
)


def log(event: str, **kw) -> None:
    rec = {"t_ms": round((time.monotonic() - _T0) * 1000), "event": event, **kw}
    with open(_LOG_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _wrap(cls, name, before):
    original = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        before(*args, **kwargs)
        return original(self, *args, **kwargs)

    setattr(cls, name, wrapper)


def _dump_audio(pcm, sample_rate, channels, transcript=None, turn_id=None):
    dump = os.environ.get("VERIFY_DUMP")
    if dump and turn_id is not None:
        with open(f"{dump}-turn{turn_id}.pcm", "ab") as fh:
            fh.write(pcm)


_on_duck = DeepslateRealtimeSession.on_playback_duck


async def _logged_duck(self, ducked: bool) -> None:
    log("duck", ducked=ducked, ignored=_duck_disabled)
    if not _duck_disabled:
        await _on_duck(self, ducked)


DeepslateRealtimeSession.on_playback_duck = _logged_duck
_wrap(DeepslateRealtimeSession, "on_playback_buffer_clear", lambda: log("playback_clear"))
_wrap(
    DeepslateRealtimeSession,
    "on_vad_state_event",
    lambda from_state, to_state, session_time_ms, packet_id: log("vad", from_state=from_state, to_state=to_state),
)
_wrap(DeepslateRealtimeSession, "on_response_begin", lambda turn_id=0: log("response_begin", turn=turn_id))
_wrap(DeepslateRealtimeSession, "on_response_end", lambda turn_id=0: log("response_end", turn=turn_id))
_wrap(DeepslateRealtimeSession, "on_audio_chunk", _dump_audio)


server = AgentServer()


@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    model = os.environ.get("DEEPSLATE_MODEL") or "opal-v3.0-preview"
    log("start", model=model, duck_disabled=_duck_disabled, room=ctx.room.name)
    session = AgentSession(
        llm=RealtimeModel(
            model=model,
            tts_config=HostedTtsConfig(voice_id=os.environ["DEEPSLATE_VOICE_ID"]),
        ),
    )
    await session.start(room=ctx.room, agent=Agent(instructions=INSTRUCTIONS))
    await session.generate_reply(instructions="Start telling a long story about a lighthouse keeper.")


if __name__ == "__main__":
    agents.cli.run_app(server)
