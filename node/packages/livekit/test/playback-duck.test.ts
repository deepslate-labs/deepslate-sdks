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

import assert from "node:assert/strict";
import { test } from "node:test";

import { DeepslateSession } from "@deepslate-labs/core";
import { initializeLogger, type llm } from "@livekit/agents";
import type { AudioFrame } from "@livekit/rtc-node";

import { RealtimeModel } from "../src/index.js";

const SAMPLE_RATE = 1000;
const CHANNELS = 2;
const FULL = 10000;
const DUCKED = Math.round(FULL * 10 ** (-15 / 20));

initializeLogger({ pretty: false, level: "warn" });

DeepslateSession.prototype.start = () => {};

function setup() {
  const model = new RealtimeModel({
    vendorId: "v",
    organizationId: "o",
    apiKey: "k",
    ttsConfig: { provider: "hosted", voiceId: "voice" },
  });
  const sess = model.session();
  const core = (sess as unknown as { session: DeepslateSession }).session;
  const generations: llm.GenerationCreatedEvent[] = [];
  sess.on("generation_created", (ev) => generations.push(ev));
  const audio = (ms: number) => {
    const samples = new Int16Array((ms * SAMPLE_RATE * CHANNELS) / 1000).fill(FULL);
    core.emit("audioChunk", new Uint8Array(samples.buffer), SAMPLE_RATE, CHANNELS, null);
  };
  return { core, generations, audio };
}

async function frames(ev: llm.GenerationCreatedEvent) {
  const { value } = await ev.messageStream.getReader().read();
  const reader = value!.audioStream.getReader();
  return {
    next: async () => (await reader.read()).value as AudioFrame,
    rest: async () => {
      const out: AudioFrame[] = [];
      for (let r = await reader.read(); !r.done; r = await reader.read()) out.push(r.value as AudioFrame);
      return out;
    },
  };
}

const last = (frame: AudioFrame) => frame.data[frame.data.length - 1];

test("server audio is split into frames of at most 20 ms", async () => {
  const { core, generations, audio } = setup();
  audio(50);
  core.emit("responseEnd");

  const all = await (await frames(generations[0]!)).rest();

  assert.deepEqual(all.map((f) => f.samplesPerChannel), [20, 20, 10]);
});

test("a duck lowers audio that arrived before it but was not read yet", async () => {
  const { core, generations, audio } = setup();
  audio(100);
  const reader = await frames(generations[0]!);
  const first = await reader.next();

  core.emit("playbackDuck", true);
  core.emit("responseEnd");
  const rest = await reader.rest();

  assert.equal(last(first), FULL);
  assert.ok(rest[0]!.data[0]! < FULL);
  assert.equal(last(rest[1]!), DUCKED);
  assert.equal(last(rest[rest.length - 1]!), DUCKED);
});

test("an unduck brings the volume back", async () => {
  const { core, generations, audio } = setup();
  core.emit("playbackDuck", true);
  audio(100);
  const reader = await frames(generations[0]!);
  await reader.next();
  await reader.next();

  core.emit("playbackDuck", false);
  core.emit("responseEnd");
  const rest = await reader.rest();

  assert.equal(last(rest[rest.length - 1]!), FULL);
});

test("a playback clear restores full volume immediately", async () => {
  const { core, generations, audio } = setup();
  core.emit("playbackDuck", true);
  core.emit("playbackBufferClear");
  audio(20);
  core.emit("responseEnd");

  const [frame] = await (await frames(generations[0]!)).rest();

  assert.equal(frame!.data[0], FULL);
});

test("a duck outlasts the reply it started in", async () => {
  const { core, generations, audio } = setup();
  audio(60);
  core.emit("responseEnd");
  audio(60);
  core.emit("playbackDuck", true);
  core.emit("responseEnd");

  await (await frames(generations[0]!)).rest();
  const next = await (await frames(generations[1]!)).rest();

  assert.equal(last(next[next.length - 1]!), DUCKED);
});

test("a reconnect restores full volume", async () => {
  const { core, generations, audio } = setup();
  core.emit("playbackDuck", true);
  core.emit("sessionInitialized");
  audio(20);
  core.emit("responseEnd");

  const [frame] = await (await frames(generations[0]!)).rest();

  assert.equal(frame!.data[0], FULL);
});
