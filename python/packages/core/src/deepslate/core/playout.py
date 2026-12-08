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

"""Playback of bot audio: ducking and pacing.

Audio is signed 16-bit little-endian PCM with interleaved channels.
"""

from __future__ import annotations

import asyncio
import sys
from array import array
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

DUCKED_GAIN = 10 ** (-15 / 20)
"""The linear gain of ducked playback, 15 dB below full volume."""

GAIN_RAMP_SECONDS = 0.03
"""The duration of a gain change."""

PLAYOUT_LEAD_SECONDS = 0.1
"""How far ahead of its playback time a paced frame is released."""

MAX_FRAME_SECONDS = 0.02
"""The longest frame a paced playout releases."""

_INT16_MIN = -32768
_INT16_MAX = 32767


class PlaybackDucker:
    """A gain control that lowers bot playback while the server ducks it.

    While ducked, audio is attenuated by 15 dB. A gain change ramps linearly over
    30 ms from the current gain to the new one, so a change in the middle of a ramp
    starts from wherever that ramp got to. All channels of a sample frame get the
    same gain.
    """

    def __init__(self) -> None:
        self._gain = 1.0
        self._target = 1.0
        self._ramp_left = 0.0

    @property
    def ducked(self) -> bool:
        """Whether playback is ducked or ramping toward ducked."""
        return self._target != 1.0

    def set_ducked(self, ducked: bool) -> None:
        """Starts a ramp toward the ducked gain or back to full volume."""
        target = DUCKED_GAIN if ducked else 1.0
        if target == self._target:
            return

        self._target = target
        self._ramp_left = GAIN_RAMP_SECONDS

    def reset(self) -> None:
        """Returns to full volume immediately."""
        self._gain = 1.0
        self._target = 1.0
        self._ramp_left = 0.0

    def process(self, pcm: bytes, sample_rate: int, channels: int) -> bytes:
        """Applies the gain to ``pcm`` and advances a ramp in progress by its duration.

        At full volume with no ramp in progress, ``pcm`` is returned as is.
        Scaled samples are clamped to the 16-bit range.
        """
        if self._gain == 1.0 and self._target == 1.0:
            return pcm

        samples = array("h")
        samples.frombytes(pcm)
        if sys.byteorder == "big":
            samples.byteswap()

        frames = len(samples) // channels
        ramped = 0
        if self._ramp_left > 0:
            ramp_frames = max(1, round(self._ramp_left * sample_rate))
            step = (self._target - self._gain) / ramp_frames
            ramped = min(frames, ramp_frames)
            gain = self._gain
            for frame in range(ramped):
                gain += step
                start = frame * channels
                for i in range(start, start + channels):
                    samples[i] = _scale(samples[i], gain)

            if ramped == ramp_frames:
                self._gain = self._target
                self._ramp_left = 0.0
            else:
                self._gain = gain
                self._ramp_left -= ramped / sample_rate

        if self._gain != 1.0:
            gain = self._gain
            for i in range(ramped * channels, len(samples)):
                samples[i] = _scale(samples[i], gain)

        if sys.byteorder == "big":
            samples.byteswap()
        return samples.tobytes()


def _scale(sample: int, gain: float) -> int:
    return max(_INT16_MIN, min(_INT16_MAX, round(sample * gain)))


@dataclass(frozen=True)
class PcmFrame:
    """A piece of audio with its format."""

    data: bytes
    sample_rate: int
    channels: int

    @property
    def duration(self) -> float:
        """The playback duration in seconds."""
        return len(self.data) / (2 * self.channels * self.sample_rate)


class PacedPlayout:
    """Bot audio of one response, released at the pace it plays, with ducking applied.

    Iterating the playout yields the pushed audio in frames of at most 20 ms. Each
    frame is released 100 ms before it starts playing, so the first 100 ms go out
    immediately. Playback is assumed to start with the first release and to run
    without gaps. If the pushed audio runs out, playback is assumed to resume with
    the next release.

    The ducker is applied to each frame as it is released, so a duck takes effect
    on all audio that is not released yet. Once the last frame of an ended playout
    is released, the ducker returns to full volume.

    A playout has one consumer, and its clock is the running event loop's.
    """

    def __init__(self, ducker: PlaybackDucker) -> None:
        self._ducker = ducker
        self._frames: deque[PcmFrame] = deque()
        self._ended = False
        self._wake = asyncio.Event()

    def push(self, pcm: bytes, sample_rate: int, channels: int) -> None:
        """Appends audio to the playout.

        Audio pushed after the playout ended is dropped.
        """
        if self._ended:
            return

        frame_bytes = 2 * channels
        max_bytes = max(1, round(sample_rate * MAX_FRAME_SECONDS)) * frame_bytes
        for start in range(0, len(pcm), max_bytes):
            self._frames.append(PcmFrame(pcm[start : start + max_bytes], sample_rate, channels))
        self._wake.set()

    def end(self) -> None:
        """Ends the playout once the audio pushed so far is released."""
        self._ended = True
        self._wake.set()

    def clear(self) -> None:
        """Drops the unreleased audio, ends the playout and returns the ducker to full volume."""
        self._frames.clear()
        self._ended = True
        self._ducker.reset()
        self._wake.set()

    def __aiter__(self) -> AsyncIterator[PcmFrame]:
        return self._release()

    async def _release(self) -> AsyncIterator[PcmFrame]:
        loop = asyncio.get_running_loop()
        playback_end: float | None = None

        while True:
            if not self._frames:
                if self._ended:
                    self._ducker.reset()
                    return
                self._wake.clear()
                await self._wake.wait()
                continue

            now = loop.time()
            if playback_end is None or playback_end < now:
                playback_end = now
            # Each wait is at most one frame long, so a clear is noticed within a frame
            delay = playback_end - PLAYOUT_LEAD_SECONDS - now
            if delay > 0:
                await asyncio.sleep(delay)
                continue

            frame = self._frames.popleft()
            playback_end += frame.duration
            data = self._ducker.process(frame.data, frame.sample_rate, frame.channels)
            yield PcmFrame(data, frame.sample_rate, frame.channels)
