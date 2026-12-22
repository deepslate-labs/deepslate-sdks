// Runs the realtime session against a local fake Deepslate server.
//
// Run: node --import tsx --test packages/livekit/test/realtime-session.test.ts
import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import { initializeLogger, llm } from "@livekit/agents";

import { RealtimeModel, type RealtimeModelOptions } from "../src/index.js";
import {
  FakeServer,
  SessionErrorCategory,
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
