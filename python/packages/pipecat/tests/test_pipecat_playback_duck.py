#
# Copyright (c) 2026, Deepslate
#
# SPDX-License-Identifier: Apache 2.0
#

"""Tests for playback ducking and paced audio in the Pipecat service.

Model audio is pushed at the pace it plays, about 100 ms ahead, so a duck
lowers the audio the server sent ahead of time and a playback clear drops it.
"""

from __future__ import annotations

import asyncio
from array import array

from deepslate.core import DeepslateOptions, HostedTtsConfig
from deepslate.pipecat import DeepslateRealtimeLLMService
from pipecat.frames.frames import (
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)

_RATE = 24000


def _loud(seconds: float) -> bytes:
    return array("h", [10000] * round(seconds * _RATE)).tobytes()


def _peak(frame: TTSAudioRawFrame) -> int:
    return max(abs(s) for s in array("h", frame.audio))


def _service() -> tuple[DeepslateRealtimeLLMService, list]:
    svc = DeepslateRealtimeLLMService(
        options=DeepslateOptions(vendor_id="v", organization_id="o", api_key="k"),
        tts_config=HostedTtsConfig(voice_id="v"),
    )
    pushed: list = []

    async def push_frame(frame, direction=None):
        pushed.append(frame)

    svc.push_frame = push_frame  # type: ignore[method-assign]
    return svc, pushed


def test_duck_lowers_audio_received_before_it():
    async def scenario():
        svc, pushed = _service()
        await svc.on_response_begin(1)
        await svc.on_audio_chunk(_loud(0.5), _RATE, 1, None, 1)
        await asyncio.sleep(0.01)
        await svc.on_playback_duck(True)
        await svc.on_response_end(1)
        await asyncio.sleep(0.6)
        return pushed

    pushed = asyncio.run(scenario())
    audio = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert sum(len(f.audio) for f in audio) == len(_loud(0.5))
    assert _peak(audio[0]) == 10000
    assert _peak(audio[-1]) == 1778
    assert isinstance(pushed[-1], TTSStoppedFrame)


def test_clear_drops_unpushed_audio_and_stops_after_the_interruption():
    async def scenario():
        svc, pushed = _service()
        await svc.on_response_begin(1)
        await svc.on_audio_chunk(_loud(2.0), _RATE, 1, None, 1)
        await asyncio.sleep(0.2)
        await svc.on_playback_buffer_clear()
        await asyncio.sleep(0.1)
        return pushed

    pushed = asyncio.run(scenario())
    audio = [f for f in pushed if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) * 0.02 < 0.4
    assert sum(isinstance(f, TTSStartedFrame) for f in pushed) == 1
    assert [type(f) for f in pushed[-2:]] == [InterruptionFrame, TTSStoppedFrame]


def test_speech_after_a_reply_waits_for_the_reply_to_be_pushed():
    async def scenario():
        svc, pushed = _service()
        await svc.on_response_begin(1)
        await svc.on_audio_chunk(_loud(0.3), _RATE, 1, None, 1)
        await svc.on_response_end(1)
        await svc.on_response_begin(2)
        await svc.on_audio_chunk(_loud(0.1), _RATE, 1, None, 2)
        await svc.on_response_end(2)
        await asyncio.sleep(0.5)
        return pushed

    pushed = asyncio.run(scenario())
    kinds = [type(f) for f in pushed if not isinstance(f, TTSAudioRawFrame)]
    assert kinds.count(TTSStartedFrame) == 2
    first_stop = next(i for i, f in enumerate(pushed) if isinstance(f, TTSStoppedFrame))
    first_audio = [f for f in pushed[:first_stop] if isinstance(f, TTSAudioRawFrame)]
    assert sum(len(f.audio) for f in first_audio) == len(_loud(0.3))
