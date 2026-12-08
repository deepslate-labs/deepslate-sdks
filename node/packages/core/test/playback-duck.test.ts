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

/**
 * Tests for playback ducking: DeepslateSession emits the server's duck state,
 * and PlaybackDucker applies the gain contract to PCM.
 *
 * Run: node --import tsx --test test/playback-duck.test.ts
 */

import assert from "node:assert/strict";
import { test } from "node:test";

import { create } from "@bufbuild/protobuf";
import { ClientBoundMessageSchema, type ClientBoundMessage } from "@deepslate-labs/proto";

import { DeepslateSession, PlaybackDucker } from "../src/index.js";

// 1 kHz makes the 30 ms ramp exactly 30 sample frames.
const RATE = 1000;
const DUCK = 10 ** (-15 / 20);
const FULL = 10000;

const constant = (frames: number, channels = 1) => new Int16Array(frames * channels).fill(FULL);

test("the session emits the server's duck state", () => {
  const session = DeepslateSession.create({ vendorId: "v", organizationId: "o", apiKey: "k" });
  const seen: boolean[] = [];
  session.on("playbackDuck", (ducked) => seen.push(ducked));
  const handle = (session as unknown as { handleServerMessage(msg: ClientBoundMessage): void })
    .handleServerMessage.bind(session);

  for (const ducked of [true, false]) {
    handle(create(ClientBoundMessageSchema, { payload: { case: "playbackDuck", value: { ducked } } }));
  }

  assert.deepEqual(seen, [true, false]);
});

test("unity gain leaves audio untouched", () => {
  const pcm = constant(50);
  new PlaybackDucker().process(pcm, RATE, 1);
  assert.deepEqual(pcm, constant(50));
});

test("ducking ramps linearly over 30 ms to -15 dB, the same for every channel", () => {
  const ducker = new PlaybackDucker();
  ducker.setDucked(true);
  const pcm = constant(40, 2);
  ducker.process(pcm, RATE, 2);

  for (let frame = 0; frame < 40; frame++) {
    const gain = 1 + (DUCK - 1) * Math.min(1, (frame + 1) / 30);
    assert.equal(pcm[2 * frame], Math.round(FULL * gain), `frame ${frame}`);
    assert.equal(pcm[2 * frame + 1], pcm[2 * frame]);
  }
});

test("a new target mid-ramp ramps from the gain reached so far", () => {
  const ducker = new PlaybackDucker();
  ducker.setDucked(true);
  ducker.process(constant(15), RATE, 1);
  const reached = 1 + (DUCK - 1) * 0.5;

  ducker.setDucked(false);
  const pcm = constant(31);
  ducker.process(pcm, RATE, 1);

  assert.equal(pcm[0], Math.round(FULL * (reached + (1 - reached) / 30)));
  assert.equal(pcm[29], FULL);
  assert.equal(pcm[30], FULL);
});

test("a ramp continues across calls", () => {
  const ducker = new PlaybackDucker();
  ducker.setDucked(true);
  ducker.process(constant(10), RATE, 1);
  const pcm = constant(25);
  ducker.process(pcm, RATE, 1);

  assert.equal(pcm[0], Math.round(FULL * (1 + (DUCK - 1) * (11 / 30))));
  assert.equal(pcm[24], Math.round(FULL * DUCK));
});

test("reset returns to unity immediately", () => {
  const ducker = new PlaybackDucker();
  ducker.setDucked(true);
  ducker.process(constant(40), RATE, 1);

  ducker.reset();
  const pcm = constant(5);
  ducker.process(pcm, RATE, 1);

  assert.deepEqual(pcm, constant(5));
});
