// Copyright 2026 Deepslate
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/** The gain applied while ducked: 15 dB of attenuation. */
const DUCK_GAIN = 10 ** (-15 / 20);

const RAMP_SECONDS = 0.03;

/**
 * A gain stage that lowers bot audio while the server ducks playback.
 *
 * While ducked, audio is attenuated by 15 dB. Every gain change ramps over
 * 30 ms, linearly in amplitude, from the current gain to the new target. A new
 * target set mid-ramp starts its ramp from the gain reached so far. All
 * channels of a sample frame get the same gain.
 *
 * The ducker starts at unity gain.
 */
export class PlaybackDucker {
  private gain = 1;
  private rampFrom = 1;
  private target = 1;
  private rampElapsed = 0;
  private ramping = false;

  /** Starts a ramp toward the ducked gain, or back to unity. */
  setDucked(ducked: boolean): void {
    const target = ducked ? DUCK_GAIN : 1;
    if (target === this.target) return;

    this.rampFrom = this.gain;
    this.target = target;
    this.rampElapsed = 0;
    this.ramping = true;
  }

  /** Returns to unity gain immediately, dropping any ramp in progress. */
  reset(): void {
    this.gain = 1;
    this.target = 1;
    this.ramping = false;
  }

  /**
   * Applies the current gain to interleaved signed 16-bit PCM in place.
   *
   * A ramp in progress advances by one step per sample frame. At unity gain
   * with no ramp in progress, `pcm` is left untouched.
   */
  process(pcm: Int16Array, sampleRate: number, channels: number): void {
    if (!this.ramping && this.gain === 1) return;

    const rampFrames = Math.max(1, Math.round(sampleRate * RAMP_SECONDS));
    const frames = Math.floor(pcm.length / channels);
    let i = 0;

    for (let frame = 0; frame < frames; frame++) {
      if (this.ramping) {
        this.rampElapsed++;
        if (this.rampElapsed >= rampFrames) {
          this.gain = this.target;
          this.ramping = false;
        } else {
          this.gain = this.rampFrom + ((this.target - this.rampFrom) * this.rampElapsed) / rampFrames;
        }
      }

      // Gain never exceeds 1, so the result stays within int16 range.
      for (let c = 0; c < channels; c++, i++) pcm[i] = Math.round(pcm[i] * this.gain);
    }
  }
}
