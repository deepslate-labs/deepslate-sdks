// Runs the realtime session against a local fake Deepslate server.
//
// Run: node --import tsx --test packages/livekit/test/realtime-session.test.ts
import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import { initializeLogger, llm, voice } from "@livekit/agents";

import { RealtimeModel, type RealtimeModelOptions } from "../src/index.js";
import {
  ChatDeliveryStatus,
  ChatMessageRole,
  FakeServer,
  SessionErrorCategory,
  VadState,
  until,
  type Connection,
} from "../../core/test/fake-server.js";

initializeLogger({ pretty: false, level: "fatal" });

let server: FakeServer;

before(async () => {
  server = await FakeServer.start();
});

after(async () => {
  await server.stop();
});

function newModel(options: RealtimeModelOptions = {}): RealtimeModel {
  return new RealtimeModel({
    vendorId: "v",
    organizationId: "o",
    apiKey: "k",
    wsUrl: server.url,
    ...options,
  });
}

async function startSession(model: RealtimeModel) {
  const count = server.connections.length;
  const session = model.session();
  await until(() => server.connections.length > count);
  // Let the client side of the socket open too
  await new Promise((resolve) => setTimeout(resolve, 50));
  return { session, conn: server.connections[count] };
}

function userMessage(ctx: llm.ChatContext, text: string): void {
  ctx.addMessage({ role: "user", content: text });
}

test("the starting history is not sent as new input", async () => {
  const { session, conn } = await startSession(newModel());
  const history = llm.ChatContext.empty();
  userMessage(history, "Where is my order?");
  history.insert(
    llm.FunctionCallOutput.create({ callId: "call_1", output: "shipped", isError: false }),
  );

  await session.updateChatCtx(history);
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);
  await session.close();

  assert.deepEqual(conn.payloads("userInput"), []);
  assert.deepEqual(conn.payloads("toolCallResponse"), []);
});

test("a new user message is sent with the reply instructions", async () => {
  const { session, conn } = await startSession(newModel());
  const ctx = llm.ChatContext.empty();
  await session.updateChatCtx(ctx);
  userMessage(ctx, "Cancel it");

  await session.updateChatCtx(ctx);
  session.generateReply("Be brief").catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);
  await session.close();

  assert.deepEqual(
    conn.payloads("userInput").map((i) => i.input.value?.data),
    ["Cancel it"],
  );
  assert.equal(conn.payloads("triggerInference")[0].extraInstructions, "Be brief");
});

test("tool outputs are sent only for calls the server made", async () => {
  const { session, conn } = await startSession(newModel());
  const ctx = llm.ChatContext.empty();
  await session.updateChatCtx(ctx);
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);
  conn.push({
    payload: { case: "toolCallRequest", value: { id: "call_1", name: "lookup", parameters: {} } },
  });
  await new Promise((resolve) => setTimeout(resolve, 50));

  ctx.insert([
    llm.FunctionCallOutput.create({ callId: "call_old", output: "stale", isError: false }),
    llm.FunctionCallOutput.create({ callId: "call_1", output: "shipped", isError: false }),
  ]);
  await session.updateChatCtx(ctx);
  await until(() => conn.payloads("toolCallResponse").length >= 1);
  await session.close();

  assert.deepEqual(
    conn.payloads("toolCallResponse").map((r) => r.id),
    ["call_1"],
  );
});

test("instruction updates apply only to their own session", async () => {
  const model = newModel({ systemPrompt: "base" });
  const first = await startSession(model);
  await first.session.updateInstructions("changed");

  const { session, conn } = await startSession(model);
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("initializeSessionRequest").length === 1);
  await session.close();
  await first.session.close();

  assert.equal(
    conn.payloads("initializeSessionRequest")[0].inferenceConfiguration?.systemPrompt,
    "base",
  );
});

test("a conversation query fails with RealtimeError when the session reconnects", async () => {
  const { session, conn } = await startSession(newModel());
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);

  const query = session.queryConversation("Summarize");
  await until(() => conn.payloads("conversationQuery").length === 1);
  conn.close();

  await assert.rejects(query, llm.RealtimeError);
  await session.close();
});

interface Turn {
  text: (string | voice.TimedString)[];
  closed: boolean;
}

/** Records every generation's text stream, the way agents-js reads it. */
function watchTurns(session: llm.RealtimeSession): Turn[] {
  const turns: Turn[] = [];
  session.on("generation_created", (ev: llm.GenerationCreatedEvent) => {
    const turn: Turn = { text: [], closed: false };
    turns.push(turn);
    void (async () => {
      for await (const message of ev.messageStream) {
        for await (const chunk of message.textStream) turn.text.push(chunk);
        turn.closed = true;
      }
    })();
  });
  return turns;
}

function spoken(turn: Turn) {
  return turn.text
    .filter((t) => t !== "")
    .map((t) =>
      typeof t === "string" ? t : { text: t.text, start: t.startTime, end: t.endTime },
    );
}

const ttsConfig = { provider: "hosted" as const, voiceId: "voice" };
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Starts a session that the fake server has initialized. */
async function readySession(options: RealtimeModelOptions = {}) {
  const { session, conn } = await startSession(newModel(options));
  const turns = watchTurns(session);
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);
  return { session, conn, turns };
}

type Push = Connection["push"];
const begin = (push: Push, turnId: number) =>
  push({ payload: { case: "responseBegin", value: { turnId } } });
const end = (push: Push, turnId: number) =>
  push({ payload: { case: "responseEnd", value: { turnId } } });
const fragment = (push: Push, turnId: number, text: string) =>
  push({ payload: { case: "modelTextFragment", value: { turnId, text } } });
const audio = (push: Push, turnId: number, bytes: number) =>
  push({
    payload: { case: "modelAudioChunk", value: { turnId, audio: { data: new Uint8Array(bytes) } } },
  });
const progress = (push: Push, turnId: number, text: string, played: number) =>
  push({
    payload: {
      case: "modelSpeechProgress",
      value: { turnId, text, audioBytesPlayed: BigInt(played), exact: false },
    },
  });
const complete = (push: Push, turnId: number) =>
  push({ payload: { case: "inferenceComplete", value: { turnId } } });
const vad = (push: Push, fromState: VadState, toState: VadState) =>
  push({ payload: { case: "vadStateEvent", value: { fromState, toState } } });

// 24 kHz mono 16-bit audio is 48000 bytes per second.

test("with TTS the transcript follows speech progress and carries playback times", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);

  begin(push, 1);
  fragment(push, 1, "Hello there");
  audio(push, 1, 48000);
  await until(() => turns.length === 1);
  progress(push, 1, "Hello", 24000);
  progress(push, 1, " there", 48000);
  complete(push, 1);
  end(push, 1);
  await until(() => turns[0].closed);
  await session.close();

  assert.deepEqual(spoken(turns[0]), [
    { text: "Hello", start: 0, end: 0.5 },
    { text: " there", start: 0.5, end: 1 },
  ]);
});

test("without TTS the transcript is the generated text", async () => {
  const { session, conn, turns } = await readySession();
  const push = conn.push.bind(conn);

  begin(push, 1);
  fragment(push, 1, "Hello");
  fragment(push, 1, " there");
  end(push, 1);
  await until(() => turns.length === 1 && turns[0].closed);
  await session.close();

  assert.deepEqual(spoken(turns[0]), ["Hello", " there"]);
});

test("a turn stays open until its text is spoken", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);

  begin(push, 1);
  fragment(push, 1, "Hello there");
  audio(push, 1, 480000);
  complete(push, 1);
  end(push, 1);
  progress(push, 1, "Hello", 24000);
  await sleep(100);
  const openBeforeSpoken = turns.length === 1 && !turns[0].closed;
  progress(push, 1, " there", 48000);
  await until(() => turns[0].closed);
  await session.close();

  assert.equal(openBeforeSpoken, true);
});

test("a turn without speech progress settles once its audio could have played", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);

  begin(push, 1);
  fragment(push, 1, "Hello");
  audio(push, 1, 4800);
  end(push, 1);
  await sleep(300);
  const openAfterEnd = turns.length === 1 && !turns[0].closed;
  await until(() => turns[0].closed, 2000);
  await session.close();

  assert.equal(openAfterEnd, true);
});

test("an interrupted final snapshot settles its turn", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);

  begin(push, 1);
  audio(push, 1, 48000);
  push({
    payload: {
      case: "turnSnapshot",
      value: {
        isFinal: true,
        message: {
          role: ChatMessageRole.ASSISTANT,
          deliveryStatus: ChatDeliveryStatus.DELIVERY_INTERRUPTED,
          turnId: 1,
        },
      },
    },
  });
  await until(() => turns.length === 1 && turns[0].closed);
  await session.close();
});

test("the user starting to speak interrupts open turns", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);
  let started = 0;
  session.on("input_speech_started", () => started++);

  begin(push, 1);
  audio(push, 1, 48000);
  push({ payload: { case: "playbackClearBuffer", value: {} } });
  await sleep(100);
  const openAfterClear = turns.length === 1 && !turns[0].closed;
  vad(push, VadState.SILENCE, VadState.SPEECH_STARTING);
  vad(push, VadState.SPEECH_STARTING, VadState.SPEECH);
  await until(() => turns[0].closed);
  await session.close();

  assert.equal(openAfterClear, true);
  assert.equal(started, 1);
});

test("the user going silent ends their speech", async () => {
  const { session, conn } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);
  let stopped = 0;
  session.on("input_speech_stopped", () => stopped++);

  vad(push, VadState.SPEECH, VadState.SPEECH_ENDING);
  vad(push, VadState.SPEECH_ENDING, VadState.SILENCE);
  await until(() => stopped === 1);
  await session.close();
});

test("overlapping turns keep separate transcripts", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);

  begin(push, 1);
  audio(push, 1, 48000);
  begin(push, 2);
  audio(push, 2, 48000);
  await until(() => turns.length === 2);
  progress(push, 2, "Second", 48000);
  progress(push, 1, "First", 48000);
  end(push, 1);
  end(push, 2);
  await until(() => turns[0].closed && turns[1].closed);
  await session.close();

  assert.deepEqual(spoken(turns[0]).map((t) => (t as { text: string }).text), ["First"]);
  assert.deepEqual(spoken(turns[1]).map((t) => (t as { text: string }).text), ["Second"]);
});

test("each reply request is answered by its own response", async () => {
  const { session, conn } = await readySession({ ttsConfig });
  const push = conn.push.bind(conn);
  const answered: string[] = [];
  session.generateReply().then(() => answered.push("second")).catch(() => {});

  begin(push, 1);
  await sleep(100);
  const afterFirst = [...answered];
  begin(push, 2);
  await until(() => answered.length === 1);
  await session.close();

  assert.deepEqual(afterFirst, []);
});

test("a reconnect settles open turns", async () => {
  const { session, conn, turns } = await readySession({ ttsConfig });

  begin(conn.push.bind(conn), 1);
  await until(() => turns.length === 1);
  conn.close();
  await until(() => turns[0].closed, 5000);
  await session.close();
});

test("a tool call for a settled turn leaves pending reply requests alone", async () => {
  const { session, conn } = await readySession();
  const push = conn.push.bind(conn);
  const created: boolean[] = [];
  session.on("generation_created", (ev: llm.GenerationCreatedEvent) => created.push(ev.userInitiated));

  begin(push, 1);
  end(push, 1);
  await until(() => created.length === 1);
  const reply = session.generateReply();
  push({
    payload: { case: "toolCallRequest", value: { id: "call_1", name: "lookup", parameters: {}, turnId: 1 } },
  });
  await sleep(100);
  begin(push, 2);
  const ev = await reply;
  await session.close();

  assert.equal(ev.userInitiated, true);
  assert.deepEqual(created, [true, false, true]);
});

test("only a configuration error from the server is unrecoverable", async () => {
  const { session, conn } = await startSession(newModel());
  const recoverable: Record<string, boolean> = {};
  session.on("error", (ev: llm.RealtimeModelError) => {
    recoverable[ev.error.message.includes("CONFIGURATION") ? "configuration" : "protocol"] = ev.recoverable;
  });
  session.generateReply().catch(() => {});
  await until(() => conn.payloads("triggerInference").length === 1);

  for (const category of [SessionErrorCategory.ERROR_PROTOCOL, SessionErrorCategory.ERROR_CONFIGURATION]) {
    conn.push({ payload: { case: "error", value: { category, message: "test" } } });
  }
  await until(() => Object.keys(recoverable).length === 2);
  await session.close();

  assert.deepEqual(recoverable, { protocol: true, configuration: false });
});
