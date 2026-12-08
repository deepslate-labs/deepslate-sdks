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
 * Playback duck check (Deepslate + LiveKit Agents, Node)
 * ======================================================
 * A voice agent that talks at length, so a caller can talk over it. Every
 * PlaybackDuck the server sends goes to `VERIFY_LOG` as a `duck` line, next to
 * the playback clears and response boundaries verify-hooks.ts logs. The model
 * is `DEEPSLATE_MODEL`, `opal-v3.0-preview` by default. Set
 * `PLAYBACK_DUCK_DISABLE=1` for a control run: duck messages are logged with
 * `ignored: true` and never reach the plugin.
 *
 *   pnpm tsx examples/playback-duck-agent.ts dev
 */
import { fileURLToPath } from "node:url";

import { DeepslateSession } from "@deepslate-labs/core";
import { type JobContext, ServerOptions, cli, defineAgent, voice } from "@livekit/agents";

import { RealtimeModel } from "@deepslate-labs/livekit";

import { log, logStates } from "./verify-hooks.js";

const duckDisabled = process.env.PLAYBACK_DUCK_DISABLE === "1";

const core = DeepslateSession.prototype as any;
const handle = core.handleServerMessage;
core.handleServerMessage = function (msg: { payload: { case?: string; value?: any } }) {
  if (msg.payload.case === "playbackDuck") {
    log("duck", { ducked: msg.payload.value.ducked, ignored: duckDisabled });
    if (duckDisabled) return;
  }
  return handle.call(this, msg);
};

export default defineAgent({
  entry: async (ctx: JobContext) => {
    await ctx.connect();
    const model = process.env.DEEPSLATE_MODEL || "opal-v3.0-preview";
    log("start", { model, duck_disabled: duckDisabled, room: ctx.room.name });

    const session = new voice.AgentSession({
      llm: new RealtimeModel({
        model,
        ttsConfig: { provider: "hosted", voiceId: process.env.DEEPSLATE_VOICE_ID! },
      }),
    });
    logStates(session);

    await session.start({
      agent: new voice.Agent({
        instructions:
          "You are a storyteller on a phone call. Whenever you speak, tell a long, detailed story " +
          "of at least two minutes. Never ask questions and never stop early on your own.",
      }),
      room: ctx.room,
    });

    session.generateReply({ instructions: "Start telling a long story about a lighthouse keeper." });
  },
});

cli.runApp(new ServerOptions({ agent: fileURLToPath(import.meta.url) }));
