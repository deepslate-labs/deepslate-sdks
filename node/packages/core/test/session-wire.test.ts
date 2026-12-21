// Runs the real session against a local fake server.
//
// Run: node --import tsx --test packages/core/test/session-wire.test.ts
import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import { ChatDeliveryStatus, ChatMessageRole, VadState } from "@deepslate-labs/proto";

import { DeepslateSession, type ChatMessage } from "../src/index.js";
import { FakeServer, until, type Connection } from "./fake-server.js";

let server: FakeServer;

before(async () => {
  server = await FakeServer.start();
});

after(async () => {
  await server.stop();
});

function newSession(): DeepslateSession {
  return DeepslateSession.create({
    vendorId: "v",
    organizationId: "o",
    apiKey: "k",
    wsUrl: server.url,
  });
}

async function connect(session: DeepslateSession): Promise<Connection> {
  const count = server.connections.length;
  const ready = new Promise<void>((resolve) => session.once("sessionInitialized", resolve));
  session.start();
  await ready;
  return server.connections[count];
}

async function reconnect(session: DeepslateSession, previous: Connection): Promise<void> {
  server.holdNextHandshake();
  previous.close();
  await until(() => server.handshakeHeld);
}

async function finishReconnect(session: DeepslateSession): Promise<Connection> {
  const count = server.connections.length;
  const ready = new Promise<void>((resolve) => session.once("sessionInitialized", resolve));
  server.release();
  await ready;
  return server.connections[count];
}

test("text sent before the first connect reaches the server with its packet id", async () => {
  const session = newSession();
  await session.sendAudio(new Uint8Array(320), 16000, 1);
  const textId = await session.sendText("Where is my order?");

  const conn = await connect(session);
  await session.sendAudio(new Uint8Array(480), 24000, 1);
  await until(() => conn.payloads("userInput").length >= 2);
  await session.close();

  assert.equal(conn.received[0].payload.case, "initializeSessionRequest");
  const inputs = conn.payloads("userInput");
  assert.deepEqual(
    inputs.map((i) => i.input.case),
    ["textData", "audioData"],
  );
  assert.equal(inputs[0].input.value?.data, "Where is my order?");
  assert.equal(inputs[0].packetId, BigInt(textId));
  assert.ok(inputs[1].packetId > BigInt(textId));
});

test("a query sent before the first connect resolves with its id", async () => {
  const session = newSession();
  const results: [string, string][] = [];
  session.on("conversationQueryResult", (id, text) => results.push([id, text]));
  await session.sendConversationQuery("q1", "Summarize");

  const conn = await connect(session);
  await until(() => conn.payloads("conversationQuery").length === 1);
  conn.push({ payload: { case: "conversationQueryResult", value: { text: "summary" } } });
  await until(() => results.length === 1);
  await session.close();

  assert.deepEqual(results, [["q1", "summary"]]);
});

test("clearing the tools of an initialized session sends an empty update", async () => {
  const tool = {
    type: "function" as const,
    function: { name: "lookup_order", description: "", parameters: {} },
  };
  const session = newSession();
  await session.updateTools([tool]);
  await session.triggerInference();

  const conn = await connect(session);
  await session.updateTools([]);
  await until(() => conn.payloads("updateToolDefinitionsRequest").length === 2);
  await session.close();

  assert.deepEqual(
    conn.payloads("updateToolDefinitionsRequest").map((u) => u.toolDefinitions.length),
    [1, 0],
  );
});

test("a query sent during a reconnect handshake resolves", async () => {
  const session = newSession();
  const results: [string, string][] = [];
  session.on("conversationQueryResult", (id, text) => results.push([id, text]));
  await session.sendText("Hi");
  const first = await connect(session);

  await reconnect(session, first);
  await session.sendConversationQuery("q1", "Summarize");
  const conn = await finishReconnect(session);
  await until(() => conn.payloads("conversationQuery").length === 1);
  conn.push({ payload: { case: "conversationQueryResult", value: { text: "summary" } } });
  await until(() => results.length === 1);
  await session.close();

  assert.deepEqual(results, [["q1", "summary"]]);
});

test("tool responses and playback reports are dropped during a reconnect", async () => {
  const session = newSession();
  await session.sendText("Hi");
  const first = await connect(session);

  await reconnect(session, first);
  await session.sendToolResponse("call_1", "done");
  await session.reportPlaybackPosition(480);
  await session.sendText("Hello");
  const conn = await finishReconnect(session);
  await until(() => conn.payloads("userInput").length === 1);
  await session.close();

  assert.deepEqual(conn.payloads("toolCallResponse"), []);
  assert.deepEqual(conn.payloads("playbackPositionReport"), []);
  assert.deepEqual(
    conn.payloads("userInput").map((i) => i.input.value?.data),
    ["Hello"],
  );
});

async function readySession() {
  const session = newSession();
  await session.sendText("Hi");
  const conn = await connect(session);
  return { session, conn };
}

test("turn events carry their turn ids", async () => {
  const { session, conn } = await readySession();
  const seen: unknown[][] = [];
  session.on("responseBegin", (turnId) => seen.push(["begin", turnId]));
  session.on("audioChunk", (_pcm, _rate, _channels, turnId) => seen.push(["audio", turnId]));
  session.on("toolCall", (callId, _name, _params, turnId) => seen.push(["tool", callId, turnId]));
  session.on("inferenceComplete", (turnId) => seen.push(["complete", turnId]));
  session.on("responseEnd", (turnId) => seen.push(["end", turnId]));

  conn.push({ payload: { case: "responseBegin", value: { turnId: 5 } } });
  conn.push({
    payload: { case: "modelAudioChunk", value: { audio: { data: new Uint8Array(4) }, turnId: 5 } },
  });
  conn.push({
    payload: { case: "toolCallRequest", value: { id: "call_1", name: "lookup", parameters: {}, turnId: 5 } },
  });
  conn.push({ payload: { case: "inferenceComplete", value: { turnId: 5 } } });
  conn.push({ payload: { case: "responseEnd", value: { turnId: 5 } } });
  await until(() => seen.length === 5);
  await session.close();

  assert.deepEqual(seen, [
    ["begin", 5],
    ["audio", 5],
    ["tool", "call_1", 5],
    ["complete", 5],
    ["end", 5],
  ]);
});

test("speech progress reports the audible text and the bytes played", async () => {
  const { session, conn } = await readySession();
  const seen: unknown[][] = [];
  session.on("modelSpeechProgress", (...args) => seen.push(args));

  conn.push({
    payload: {
      case: "modelSpeechProgress",
      value: { turnId: 5, text: "Hello there", audioBytesPlayed: 48000n, exact: false },
    },
  });
  await until(() => seen.length === 1);
  await session.close();

  assert.deepEqual(seen, [[5, "Hello there", 48000, false]]);
});

test("a turn snapshot carries the turn id and delivery status of its message", async () => {
  const { session, conn } = await readySession();
  const seen: [ChatMessage, boolean][] = [];
  session.on("turnSnapshot", (message, isFinal) => seen.push([message, isFinal]));

  conn.push({
    payload: {
      case: "turnSnapshot",
      value: {
        isFinal: true,
        message: {
          role: ChatMessageRole.ASSISTANT,
          deliveryStatus: ChatDeliveryStatus.DELIVERY_INTERRUPTED,
          turnId: 5,
          content: [{ content: { case: "textContent", value: { text: "Hello" } } }],
        },
      },
    },
  });
  await until(() => seen.length === 1);
  await session.close();

  const [message, isFinal] = seen[0];
  assert.equal(isFinal, true);
  assert.equal(message.turnId, 5);
  assert.equal(message.deliveryStatus, "DELIVERY_INTERRUPTED");
  assert.deepEqual(message.content.map((c) => c.type === "text" && c.text), ["Hello"]);
});

test("VAD transitions are reported by state name", async () => {
  const { session, conn } = await readySession();
  const seen: [string, string][] = [];
  session.on("vadStateEvent", (from, to) => seen.push([from, to]));

  conn.push({
    payload: {
      case: "vadStateEvent",
      value: { fromState: VadState.SPEECH_STARTING, toState: VadState.SPEECH },
    },
  });
  await until(() => seen.length === 1);
  await session.close();

  assert.deepEqual(seen, [["SPEECH_STARTING", "SPEECH"]]);
});

test("input sent after a ready connection drops reaches the next ready connection", async () => {
  const session = newSession();
  const results: [string, string][] = [];
  session.on("conversationQueryResult", (id, text) => results.push([id, text]));
  await session.sendText("Hi");
  const first = await connect(session);
  const count = server.connections.length;

  server.rejectNextHandshake();
  first.close();
  await until(() => !session.sessionInitialized);
  await session.sendText("Hello");
  await session.sendConversationQuery("q1", "Summarize");
  await until(() => server.connections.length > count, 15000);
  const conn = server.connections[count];
  await until(() => conn.payloads("conversationQuery").length === 1);
  conn.push({ payload: { case: "conversationQueryResult", value: { text: "summary" } } });
  await until(() => results.length === 1);
  await session.close();

  assert.deepEqual(
    conn.payloads("userInput").map((i) => i.input.value?.data),
    ["Hello"],
  );
  assert.deepEqual(results, [["q1", "summary"]]);
});

test("input sent right after a ready connection drops reaches the next connection", async () => {
  const session = newSession();
  await session.sendText("Hi");
  const first = await connect(session);
  const count = server.connections.length;

  first.close();
  await new Promise((resolve) => setTimeout(resolve, 200));
  await session.sendText("Hello");
  await until(() => server.connections.length > count, 10000);
  const conn = server.connections[count];
  await until(() => conn.payloads("userInput").length === 1);
  await session.close();

  assert.deepEqual(
    conn.payloads("userInput").map((i) => i.input.value?.data),
    ["Hello"],
  );
});

function tool(name: string) {
  return { type: "function" as const, function: { name, description: "", parameters: {} } };
}

test("tools set after a connection dropped during its handshake win over older updates", async () => {
  const session = newSession();
  await session.updateTools([tool("a")]);
  await session.sendText("Hi");
  server.holdNextHandshake();
  session.start();
  await until(() => server.handshakeHeld);
  server.withholdNextReady();
  const count = server.connections.length;
  server.release();
  await until(() => server.connections.length > count);
  const first = server.connections[count];
  await until(() => first.payloads("initializeSessionRequest").length === 1);

  await session.updateTools([]);
  first.close();
  await new Promise((resolve) => setTimeout(resolve, 200));
  await session.updateTools([tool("c")]);
  const ready = new Promise<void>((resolve) => session.once("sessionInitialized", resolve));
  await ready;
  const conn = server.connections[count + 1];
  await new Promise((resolve) => setTimeout(resolve, 200));
  await session.close();

  const updates = conn.payloads("updateToolDefinitionsRequest");
  assert.deepEqual(
    updates.at(-1)?.toolDefinitions.map((t) => t.name),
    ["c"],
  );
});

test("the server's input format matches the session's after audio buffered across a drop", async () => {
  const session = newSession();
  await session.sendAudio(new Uint8Array(480), 24000, 1);
  const first = await connect(session);
  const count = server.connections.length;

  first.close();
  await new Promise((resolve) => setTimeout(resolve, 200));
  await session.sendAudio(new Uint8Array(960), 48000, 1);
  const ready = new Promise<void>((resolve) => session.once("sessionInitialized", resolve));
  await ready;
  const conn = server.connections[count];
  await session.sendAudio(new Uint8Array(480), 24000, 1);
  await until(() => conn.payloads("userInput").length >= 1);
  await session.close();

  let serverRate = conn.payloads("initializeSessionRequest")[0].inputAudioLine?.sampleRate;
  for (const r of conn.payloads("reconfigureSessionRequest")) {
    if (r.inputAudioLine) serverRate = r.inputAudioLine.sampleRate;
  }
  assert.equal(serverRate, 24000);
});
