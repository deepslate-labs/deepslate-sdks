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
 * Logging hooks shared by the verification examples. Importing this module
 * loads $DEEPSLATE_ENV_FILE, or examples/.env when it is unset, and appends
 * one JSON line per event to $VERIFY_LOG:
 *
 *   report            a PlaybackPositionReport the plugin sent (turn, bytes, ms)
 *   truncate          livekit's truncate() call (message, audio_end_ms)
 *   speech_started / speech_stopped   interruption events the plugin emitted to livekit
 *   vad               the server's VAD transitions (from, to)
 *   responseBegin / responseEnd / inferenceComplete / playback_clear
 *   progress          ModelSpeechProgress (turn, bytes, ms, text)
 *   snapshot          TurnSnapshot (turn, final, status, kept text)
 *
 * With $VERIFY_DUMP set, each turn's audio goes to $VERIFY_DUMP-turn<N>.pcm.
 * $PLAYBACK_REPORT_SKEW_MS shifts every report, so a run shows whether the
 * server follows the report or its own estimate.
 */
import { appendFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { DeepslateSession } from "@deepslate-labs/core";
import { voice } from "@livekit/agents";
import { config as loadEnv } from "dotenv";

import { DeepslateRealtimeSession, RealtimeModel } from "@deepslate-labs/livekit";

loadEnv({ path: process.env.DEEPSLATE_ENV_FILE ?? join(dirname(fileURLToPath(import.meta.url)), ".env") });

const t0 = performance.now();
const logPath = process.env.VERIFY_LOG ?? "verify.jsonl";
let bytesPerMs = 48;

export function log(event: string, fields: Record<string, unknown> = {}): void {
  const rec = { t_ms: Math.round(performance.now() - t0), event, ...fields };
  appendFileSync(logPath, `${JSON.stringify(rec, (_k, v) => (typeof v === "bigint" ? Number(v) : v))}\n`);
}

const ms = (bytes: number | bigint) => Math.round(Number(bytes) / bytesPerMs);
const VAD_STATES = ["SILENCE", "SPEECH_STARTING", "SPEECH", "SPEECH_ENDING"];

const core = DeepslateSession.prototype as any;
const report = core.reportPlaybackPosition;
const skewMs = Number(process.env.PLAYBACK_REPORT_SKEW_MS ?? "0");
core.reportPlaybackPosition = function (bytesPlayed: number, turnId: number) {
  const frameBytes = (this.channelsValue ?? 1) * 2;
  const skewed = Math.max(0, bytesPlayed + Math.round((skewMs * bytesPerMs) / frameBytes) * frameBytes);
  log("report", { turn: turnId, bytes: skewed, ms: ms(skewed), skew_ms: skewMs });
  return report.call(this, skewed, turnId);
};

const handle = core.handleServerMessage;
core.handleServerMessage = function (msg: { payload: { case?: string; value?: any } }) {
  const { case: kind, value } = msg.payload;
  bytesPerMs = ((this.sampleRateValue ?? 24000) * (this.channelsValue ?? 1) * 2) / 1000;
  if (kind === "modelAudioChunk" && process.env.VERIFY_DUMP && value.turnId !== undefined) {
    appendFileSync(`${process.env.VERIFY_DUMP}-turn${value.turnId}.pcm`, value.audio.data);
  } else if (kind === "responseBegin" || kind === "responseEnd" || kind === "inferenceComplete") {
    log(kind, { turn: value.turnId });
  } else if (kind === "modelSpeechProgress") {
    log("progress", { turn: value.turnId, bytes: value.audioBytesPlayed, ms: ms(value.audioBytesPlayed), text: value.text });
  } else if (kind === "playbackClearBuffer") {
    log("playback_clear");
  } else if (kind === "vadStateEvent") {
    log("vad", { from: VAD_STATES[value.fromState], to: VAD_STATES[value.toState] });
  } else if (kind === "turnSnapshot") {
    const m = value.message;
    const text = m.content
      .filter((c: any) => c.content.case === "textContent")
      .map((c: any) => c.content.value.text)
      .join("");
    log("snapshot", { turn: m.turnId, final: value.isFinal, status: m.deliveryStatus, text });
  }
  return handle.call(this, msg);
};

const truncate = DeepslateRealtimeSession.prototype.truncate;
DeepslateRealtimeSession.prototype.truncate = function (options) {
  log("truncate", { message: options.messageId, audio_end_ms: options.audioEndMs });
  return truncate.call(this, options);
};

const emit = DeepslateRealtimeSession.prototype.emit;
DeepslateRealtimeSession.prototype.emit = function (event: any, ...args: any[]) {
  if (event === "input_speech_started") log("speech_started");
  if (event === "input_speech_stopped") log("speech_stopped");
  return emit.call(this, event, ...args);
};

export function nextRealtimeSession(): Promise<DeepslateRealtimeSession> {
  return new Promise((resolve) => {
    const create = RealtimeModel.prototype.session;
    RealtimeModel.prototype.session = function () {
      const rt = create.call(this);
      resolve(rt);
      return rt;
    };
  });
}

export function logStates(session: voice.AgentSession): void {
  session.on(voice.AgentSessionEventTypes.AgentStateChanged, (ev) =>
    log("agent_state", { from: ev.oldState, to: ev.newState }),
  );
  session.on(voice.AgentSessionEventTypes.UserStateChanged, (ev) =>
    log("user_state", { from: ev.oldState, to: ev.newState }),
  );
}
