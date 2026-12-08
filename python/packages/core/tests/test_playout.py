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

"""Playback ducking: the duck event, the ducker's gain and the paced playout."""

from __future__ import annotations

import asyncio
from array import array

import pytest
from deepslate.core import (
    BaseDeepslateClient,
    DeepslateOptions,
    DeepslateSession,
    DeepslateSessionListener,
    PacedPlayout,
    PlaybackDucker,
)
from deepslate.core.playout import DUCKED_GAIN
from deepslate.core.proto import realtime_pb2 as proto

RATE = 1000  # one sample frame per millisecond keeps the ramp arithmetic readable
LOUD = 10000


def tone(ms: int, channels: int = 1, value: int = LOUD) -> bytes:
    return array("h", [value] * (ms * channels)).tobytes()


def samples(pcm: bytes) -> list[int]:
    return array("h", pcm).tolist()


# ------------------------------------------------------------------ Duck event


@pytest.mark.asyncio
async def test_playback_duck_message_reaches_the_listener() -> None:
    seen: list[bool] = []

    class Listener(DeepslateSessionListener):
        async def on_playback_duck(self, ducked: bool) -> None:
            seen.append(ducked)

    opts = DeepslateOptions(vendor_id="v", organization_id="o", api_key="k")
    session = DeepslateSession(
        client=BaseDeepslateClient(opts=opts, user_agent="test"),
        options=opts,
        listener=Listener(),
    )
    for ducked in (True, False):
        await session._handle_server_message(
            proto.ClientBoundMessage(playback_duck=proto.PlaybackDuck(ducked=ducked))
        )

    assert seen == [True, False]


# ---------------------------------------------------------------------- Ducker


def test_full_volume_passes_audio_through_unchanged() -> None:
    pcm = tone(10)
    assert PlaybackDucker().process(pcm, RATE, 1) is pcm


def test_duck_ramps_linearly_over_30_ms_then_holds_15_db_down() -> None:
    ducker = PlaybackDucker()
    ducker.set_ducked(True)

    out = samples(ducker.process(tone(40), RATE, 1))

    step = (DUCKED_GAIN - 1) / 30
    assert out[:30] == [round(LOUD * (1 + step * (i + 1))) for i in range(30)]
    assert out[30:] == [round(LOUD * DUCKED_GAIN)] * 10
    assert ducker.ducked


def test_ramp_continues_across_chunks() -> None:
    whole, split = PlaybackDucker(), PlaybackDucker()
    whole.set_ducked(True)
    split.set_ducked(True)

    expected = samples(whole.process(tone(40), RATE, 1))
    got = [s for size in (7, 11, 22) for s in samples(split.process(tone(size), RATE, 1))]

    assert got == expected


def test_new_target_mid_ramp_ramps_from_the_current_gain() -> None:
    ducker = PlaybackDucker()
    ducker.set_ducked(True)
    halfway = samples(ducker.process(tone(15), RATE, 1))[-1]

    ducker.set_ducked(False)
    back = samples(ducker.process(tone(30), RATE, 1))

    step = (1 - halfway / LOUD) / 30
    assert back[0] == pytest.approx(halfway + LOUD * step, abs=1)
    assert back[-1] == LOUD
    pcm = tone(5)
    assert ducker.process(pcm, RATE, 1) is pcm


def test_channels_of_a_frame_get_the_same_gain() -> None:
    ducker = PlaybackDucker()
    ducker.set_ducked(True)

    out = samples(ducker.process(tone(40, channels=2), RATE, 2))

    assert out[0::2] == out[1::2]
    assert out[-1] == round(LOUD * DUCKED_GAIN)


def test_reset_returns_to_full_volume_immediately() -> None:
    ducker = PlaybackDucker()
    ducker.set_ducked(True)
    ducker.process(tone(10), RATE, 1)

    ducker.reset()

    pcm = tone(10)
    assert ducker.process(pcm, RATE, 1) is pcm
    assert not ducker.ducked


# --------------------------------------------------------------------- Playout


async def collect(playout: PacedPlayout) -> list[tuple[float, bytes]]:
    """Returns each released frame with its release time relative to the call."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    return [(loop.time() - start, frame.data) async for frame in playout]


@pytest.mark.asyncio
async def test_playout_releases_20_ms_frames_100_ms_ahead_of_playback() -> None:
    playout = PacedPlayout(PlaybackDucker())
    pcm = bytes(range(256)) * 4 * 3  # 3072 bytes, 192 ms at 8 kHz
    playout.push(pcm, 8000, 1)
    playout.end()

    released = await collect(playout)

    assert b"".join(data for _, data in released) == pcm
    assert [len(data) for _, data in released] == [320] * 9 + [192]
    for index, (at, _) in enumerate(released):
        assert at == pytest.approx(max(0.0, index * 0.02 - 0.1), abs=0.015)


@pytest.mark.asyncio
async def test_playout_resumes_pacing_after_running_dry() -> None:
    playout = PacedPlayout(PlaybackDucker())
    playout.push(tone(40), RATE, 1)
    consumer = asyncio.create_task(collect(playout))
    await asyncio.sleep(0.2)

    playout.push(tone(140), RATE, 1)
    playout.end()
    released = await consumer

    # The second push starts a new playback stretch, so its first 100 ms go out at once
    second = [at for at, _ in released[2:]]
    assert second[4] == pytest.approx(second[0], abs=0.015)
    assert second[6] == pytest.approx(second[0] + 0.02, abs=0.015)


@pytest.mark.asyncio
async def test_duck_lowers_audio_received_before_it_once_released() -> None:
    ducker = PlaybackDucker()
    playout = PacedPlayout(ducker)
    playout.push(tone(300), RATE, 1)
    playout.end()
    frames = aiter(playout)
    first = await anext(frames)

    ducker.set_ducked(True)
    rest = [frame.data async for frame in frames]

    assert set(samples(first.data)) == {LOUD}
    assert set(samples(rest[-1])) == {round(LOUD * DUCKED_GAIN)}


@pytest.mark.asyncio
async def test_duck_outlasts_the_playout_it_started_in() -> None:
    ducker = PlaybackDucker()
    first, second = PacedPlayout(ducker), PacedPlayout(ducker)
    first.push(tone(60), RATE, 1)
    first.end()
    second.push(tone(60), RATE, 1)
    second.end()

    ducker.set_ducked(True)
    [frame async for frame in first]
    later = [frame.data async for frame in second]

    assert set(samples(later[-1])) == {round(LOUD * DUCKED_GAIN)}


@pytest.mark.asyncio
async def test_clear_drops_the_backlog_and_restores_full_volume() -> None:
    ducker = PlaybackDucker()
    playout = PacedPlayout(ducker)
    playout.push(tone(1000), RATE, 1)
    frames = aiter(playout)
    await anext(frames)
    ducker.set_ducked(True)

    playout.clear()
    playout.push(tone(100), RATE, 1)

    assert [frame async for frame in frames] == []
    assert not ducker.ducked


@pytest.mark.asyncio
async def test_open_playout_waits_for_audio_until_ended() -> None:
    playout = PacedPlayout(PlaybackDucker())
    consumer = asyncio.create_task(collect(playout))
    await asyncio.sleep(0.05)
    assert not consumer.done()

    playout.push(tone(20), RATE, 1)
    playout.end()

    assert [data for _, data in await consumer] == [tone(20)]
