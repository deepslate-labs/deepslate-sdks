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

import { AudioFrame } from "@livekit/rtc-node";
import { llm, version as livekitAgentsVersion, voice } from "@livekit/agents";

const { ChatContext, FunctionCall, RealtimeError, ToolContext, isFunctionTool, toJsonSchema } = llm;
type ChatContext = llm.ChatContext;
type FunctionCall = llm.FunctionCall;
type GenerationCreatedEvent = llm.GenerationCreatedEvent;
type MessageGeneration = llm.MessageGeneration;
type RealtimeCapabilities = llm.RealtimeCapabilities;
type RealtimeModelError = llm.RealtimeModelError;
type ToolChoice = llm.ToolChoice;
type ToolContext = llm.ToolContext;
import {
  DeepslateSession,
  TriggerMode,
  buildUserAgent,
  optionsFromEnv,
  type DeepslateModelId,
  type FunctionTool as DeepslateFunctionTool,
  type Experiments,
  type ResolvedDeepslateOptions,
  type TtsConfig,
  type VadConfig,
} from "@deepslate-labs/core";

import { logger } from "../log.js";
import { VERSION } from "../version.js";
import { createPushable, type Pushable } from "../stream.js";

const DEEPSLATE_BASE_URL = "https://app.deepslate.eu";

const SETTLE_GRACE_MS = 500;

export interface RealtimeModelOptions {
  vendorId?: string;
  organizationId?: string;
  apiKey?: string;
  baseUrl?: string;
  model?: DeepslateModelId;
  systemPrompt?: string;
  temperature?: number;
  generateReplyTimeout?: number;
  vad?: VadConfig;
  ttsConfig?: TtsConfig;
  wsUrl?: string;
  experiments?: Experiments;
  maxRetries?: number;
}

interface ResponseGeneration {
  turnId: number;
  messageStream: Pushable<MessageGeneration>;
  functionStream: Pushable<FunctionCall>;
  textStream: Pushable<string | voice.TimedString>;
  audioStream: Pushable<AudioFrame>;
  responseId: string;
  uninterruptable: boolean;
  rawText: string;
  spokenText: string;
  sentText: boolean;
  audioBytes: number;
  bytesPlayed: number;
  textComplete: boolean;
  responseEnded: boolean;
  watchdog?: NodeJS.Timeout;
}

interface ReplyRequest {
  resolve: (ev: GenerationCreatedEvent) => void;
}

let responseCounter = 0;
const shortId = (prefix: string): string => `${prefix}${(responseCounter++).toString(36)}_${Date.now().toString(36)}`;

export class RealtimeModel extends llm.RealtimeModel {
  readonly opts: ResolvedDeepslateOptions;
  readonly vad?: VadConfig;
  readonly ttsConfig?: TtsConfig;

  constructor(options: RealtimeModelOptions = {}) {
    const audioOutput = options.ttsConfig != null;
    const capabilities: RealtimeCapabilities = {
      messageTruncation: true,
      turnDetection: true,
      userTranscription: true,
      // The server replies to tool output itself. With false, @livekit/agents
      // interrupts that reply and requests a second one.
      autoToolReplyGeneration: true,
      audioOutput,
      manualFunctionCalls: false,
      midSessionInstructionsUpdate: true,
      midSessionToolsUpdate: true,
      perResponseToolChoice: false,
    };
    super(capabilities);

    this.opts = optionsFromEnv({
      vendorId: options.vendorId,
      organizationId: options.organizationId,
      apiKey: options.apiKey,
      model: options.model,
      baseUrl: options.baseUrl ?? DEEPSLATE_BASE_URL,
      systemPrompt: options.systemPrompt,
      temperature: options.temperature,
      generateReplyTimeout: options.generateReplyTimeout,
      wsUrl: options.wsUrl,
      experiments: options.experiments,
      maxRetries: options.maxRetries,
    });
    this.vad = options.vad;
    this.ttsConfig = options.ttsConfig;
  }

  get model(): string {
    return this.opts.model ?? "deepslate-realtime";
  }

  override get provider(): string {
    return "deepslate";
  }

  session(): DeepslateRealtimeSession {
    return new DeepslateRealtimeSession(this);
  }

  async close(): Promise<void> {}
}

export class DeepslateRealtimeSession extends llm.RealtimeSession {
  private readonly model: RealtimeModel;
  private readonly session: DeepslateSession;

  private _chatCtx: ChatContext = ChatContext.empty();
  private _tools: ToolContext = ToolContext.empty();
  private toolsDicts: DeepslateFunctionTool[] = [];
  private toolChoice: ToolChoice | null = null;
  private historySynced = false;
  private readonly outstandingToolCalls = new Set<string>();

  private readonly generations = new Map<number, ResponseGeneration>();
  private lastTurnId: number | null = null;
  private pendingUserText: string | null = null;
  private pendingUninterruptable = false;
  private openRequests: ReplyRequest[] = [];

  private audioChain: Promise<unknown> = Promise.resolve();

  private toolSyncChain: Promise<void> = Promise.resolve();

  private readonly pendingQueries = new Map<
    string,
    { resolve: (text: string) => void; reject: (err: Error) => void }
  >();

  constructor(model: RealtimeModel) {
    super(model);
    this.model = model;

    this.session = DeepslateSession.create(
      {
        vendorId: model.opts.vendorId,
        organizationId: model.opts.organizationId,
        apiKey: model.opts.apiKey,
        model: model.opts.model,
        baseUrl: model.opts.baseUrl,
        systemPrompt: model.opts.systemPrompt,
        temperature: model.opts.temperature,
        wsUrl: model.opts.wsUrl,
        maxRetries: model.opts.maxRetries,
        generateReplyTimeout: model.opts.generateReplyTimeout,
        experiments: model.opts.experiments,
      },
      {
        vadConfig: model.vad,
        ttsConfig: model.ttsConfig,
        userAgent: buildUserAgent({
          product: { name: "@deepslate-labs/livekit", version: VERSION },
          framework: {
            name: "@livekit/agents",
            version: livekitAgentsVersion,
          },
        }),
      },
    );

    this.wireCoreEvents();
    this.session.start();
  }

  get chatCtx(): ChatContext {
    return this._chatCtx.copy();
  }

  get tools(): ToolContext {
    return new ToolContext(this._tools.tools);
  }

  async updateInstructions(instructions: string): Promise<void> {
    await this.session.reconfigure(instructions);
  }

  /**
   * Captures new user messages and sends the outputs of tool calls the server made.
   *
   * The first context a session receives is the history it starts with. Its user
   * messages are not sent to the server as new input.
   */
  async updateChatCtx(chatCtx: ChatContext): Promise<void> {
    const existing = new Set(this._chatCtx.items.map((i) => i.id));
    const startingHistory = !this.historySynced;
    this.historySynced = true;

    for (const item of chatCtx.items) {
      if (existing.has(item.id)) continue;
      if (item.type === "message" && item.role === "user" && !startingHistory) {
        const text = item.textContent;
        if (text) this.pendingUserText = text;
      } else if (item.type === "function_call_output") {
        if (!this.outstandingToolCalls.delete(item.callId)) continue;
        await this.session.sendToolResponse(item.callId, item.output);
      }
    }
    this._chatCtx = chatCtx.copy();
  }

  async updateTools(tools: ToolContext): Promise<void> {
    const dicts: DeepslateFunctionTool[] = [];
    for (const [name, tool] of Object.entries(tools.functionTools)) {
      if (!isFunctionTool(tool)) continue;
      dicts.push({
        type: "function",
        function: {
          name: tool.name ?? name,
          description: tool.description ?? "",
          parameters: toJsonSchema(tool.parameters) as Record<string, unknown>,
        },
      });
    }
    this.toolsDicts = dicts;
    this._tools = new ToolContext(tools.tools);
    await this.syncToolChoice();
    logger.debug("updated tools:", dicts.map((d) => d.function.name));
  }

  updateOptions(options: { toolChoice?: ToolChoice | null }): void {
    if (options.toolChoice !== undefined) {
      this.toolChoice = options.toolChoice;
      void this.syncToolChoice();
    }
  }

  pushAudio(frame: AudioFrame): void {
    const pcm = new Uint8Array(
      frame.data.buffer.slice(
        frame.data.byteOffset,
        frame.data.byteOffset + frame.data.byteLength,
      ),
    );
    this.audioChain = this.audioChain
      .then(() => this.session.sendAudio(pcm, frame.sampleRate, frame.channels))
      .catch((err) => logger.error("audio dispatch failed:", err));
  }

  async generateReply(
    instructions?: string,
    options?: { signal?: AbortSignal },
  ): Promise<GenerationCreatedEvent> {
    const promise = new Promise<GenerationCreatedEvent>((resolve, reject) => {
      const request: ReplyRequest = { resolve };
      this.openRequests.push(request);
      const timeout = this.model.opts.generateReplyTimeout;
      if (timeout > 0) {
        const t = setTimeout(() => {
          this.removeRequest(request);
          reject(new Error(`generateReply timed out after ${timeout}s`));
        }, timeout * 1000);
        if (typeof t === "object" && "unref" in t) t.unref();
      }
      options?.signal?.addEventListener("abort", () => {
        this.removeRequest(request);
        reject(new Error("generateReply aborted"));
      });
    });

    await this.session.initialize();
    if (this.pendingUserText) {
      const text = this.pendingUserText;
      this.pendingUserText = null;
      if (instructions) {
        await this.session.sendText(text, TriggerMode.NO_TRIGGER);
        await this.session.triggerInference(instructions);
      } else {
        await this.session.sendText(text, TriggerMode.IMMEDIATE);
      }
    } else {
      await this.session.triggerInference(instructions);
    }

    return promise;
  }

  async commitAudio(): Promise<void> {}

  async clearAudio(): Promise<void> {
    logger.warn("clearAudio not yet supported by the Deepslate backend");
  }

  async interrupt(): Promise<void> {
    this.settleAll();
  }

  async truncate(_options: {
    messageId: string;
    audioEndMs: number;
    modalities?: ("text" | "audio")[];
    audioTranscript?: string;
  }): Promise<void> {}

  override async close(): Promise<void> {
    this.settleAll();
    await this.toolSyncChain;
    this.failPendingQueries("the session was closed");
    await this.session.close();
    await super.close();
  }

  async sendText(
    text: string,
    mode: TriggerMode = TriggerMode.NO_TRIGGER,
  ): Promise<void> {
    await this.session.initialize();
    await this.session.sendText(text, mode);
  }

  async speakDirect(
    text: string,
    includeInHistory = true,
    uninterruptable = false,
  ): Promise<void> {
    await this.session.initialize();
    this.pendingUninterruptable = uninterruptable;
    await this.session.sendDirectSpeech(text, includeInHistory, uninterruptable);
  }

  /**
   * Asks the model a one-off question about the conversation and resolves with its text reply.
   *
   * Throws if neither `prompt` nor `instructions` is given. The promise rejects
   * with a RealtimeError if the session closes or reconnects before the reply arrives.
   */
  async queryConversation(prompt?: string, instructions?: string): Promise<string> {
    const queryId = shortId("query_");
    const result = new Promise<string>((resolve, reject) => {
      this.pendingQueries.set(queryId, { resolve, reject });
    });
    try {
      await this.session.initialize();
      await this.session.sendConversationQuery(queryId, prompt, instructions);
    } catch (err) {
      this.pendingQueries.delete(queryId);
      throw err;
    }
    return result;
  }

  async exportChatHistory(awaitPending = false, excludeAudio = false): Promise<void> {
    await this.session.exportChatHistory(awaitPending, excludeAudio);
  }

  private wireCoreEvents(): void {
    this.session.on("textFragment", (text, turnId) => {
      this.emit("model_text_fragment", { text, turnId });
      const gen = this.openGeneration(turnId);
      if (!gen) return;
      gen.rawText += text;
      if (!this.hasAudio) {
        gen.textStream.push(text);
        gen.sentText = true;
      }
    });

    this.session.on("audioChunk", (pcm, sampleRate, channels, turnId) => {
      const gen = this.openGeneration(turnId);
      if (!gen) return;
      const int16 = new Int16Array(
        pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength),
      );
      const samplesPerChannel = int16.length / Math.max(channels, 1);
      gen.audioStream.push(
        new AudioFrame(int16, sampleRate, channels, samplesPerChannel),
      );
      gen.audioBytes += pcm.byteLength;
    });

    this.session.on("modelSpeechProgress", (turnId, text, bytesPlayed) => {
      const gen = this.generations.get(turnId);
      if (!gen) return;

      const previous = gen.bytesPlayed;
      if (bytesPlayed < previous) {
        logger.warn(
          `speech progress went backward for turn ${turnId} (${bytesPlayed} < ${previous} bytes)`,
        );
      }
      const bytesPerSecond = this.bytesPerSecond();
      gen.bytesPlayed = bytesPlayed;

      if (text) {
        gen.textStream.push(
          voice.createTimedString({
            text,
            startTime: Math.min(previous, bytesPlayed) / bytesPerSecond,
            endTime: bytesPlayed / bytesPerSecond,
          }),
        );
        gen.spokenText += text;
        gen.sentText = true;
        this.emit("audio_transcript", text);
      }
      this.maybeSettle(gen);
    });

    this.session.on("inferenceComplete", (turnId) => {
      const gen = this.generations.get(turnId);
      if (!gen) return;
      gen.textComplete = true;
      this.maybeSettle(gen);
    });

    this.session.on("turnSnapshot", (message, isFinal) => {
      this.emit("turn_snapshot", { message, isFinal });
      if (!isFinal || message.turnId === null) return;
      const gen = this.generations.get(message.turnId);
      if (!gen) return;

      gen.textComplete = true;
      gen.responseEnded = true;
      if (message.deliveryStatus === "DELIVERY_INTERRUPTED") this.settle(gen);
      else this.maybeSettle(gen);
    });

    this.session.on("toolCall", (callId, name, params, turnId) => {
      const id = turnId ?? this.lastTurnId ?? 0;
      let gen = this.generations.get(id);
      const reopened = !gen;
      if (!gen) {
        logger.warn(`tool call ${name}(${callId}) arrived after turn ${id} settled`);
        gen = this.createGeneration(id, true);
      }

      this.outstandingToolCalls.add(callId);
      gen.functionStream.push(
        FunctionCall.create({ callId, name, args: JSON.stringify(params) }),
      );
      logger.debug(`tool call request: ${name}(${callId})`);

      if (reopened) {
        gen.responseEnded = true;
        this.settle(gen);
      }
    });

    this.session.on("responseBegin", (turnId) => {
      this.createGeneration(turnId);
    });

    this.session.on("responseEnd", (turnId) => {
      const gen = this.generations.get(turnId);
      if (!gen) return;
      gen.responseEnded = true;
      if (this.hasAudio) this.maybeSettle(gen);
      else this.settle(gen);
    });

    this.session.on("vadStateEvent", (fromState, toState) => {
      if (fromState === "SPEECH_STARTING" && toState === "SPEECH") {
        const open = [...this.generations.values()];
        if (open.some((gen) => gen.uninterruptable && !this.audioDrained(gen))) return;
        this.emit("input_speech_started", {});
        for (const gen of open) this.settle(gen);
      } else if (fromState === "SPEECH_ENDING" && toState === "SILENCE") {
        this.emit("input_speech_stopped", { userTranscriptionEnabled: true });
      }
    });

    this.session.on("userTranscription", (text) => {
      this.emit("input_audio_transcription_completed", {
        itemId: shortId("item_"),
        transcript: text,
        isFinal: true,
      });
    });

    this.session.on("error", (category, message, traceId) => {
      const suffix = traceId ? ` (trace_id=${traceId})` : "";
      this.emitError(
        new Error(`[Deepslate] ${category}: ${message}${suffix}`),
        category !== "ERROR_CONFIGURATION",
      );
    });

    this.session.on("fatalError", (err) => {
      this.emitError(err, false);
    });

    this.session.on("disconnected", () => {
      // The server drops queries of the previous connection
      this.failPendingQueries("the session reconnected");
      this.outstandingToolCalls.clear();
      // Turn ids restart on a new connection
      this.settleAll();
      this.lastTurnId = null;
    });

    this.session.on("sessionInitialized", () => {
      this.emit("session_initialized", undefined);
    });

    this.session.on("chatHistory", (messages) => {
      this.emit("chat_history_exported", messages);
    });

    this.session.on("conversationQueryResult", (queryId, text) => {
      const waiter = this.pendingQueries.get(queryId);
      if (waiter) {
        this.pendingQueries.delete(queryId);
        waiter.resolve(text);
      } else {
        logger.warn(
          `received conversationQueryResult for unknown queryId: '${queryId}'`,
        );
      }
    });
  }

  private failPendingQueries(reason: string): void {
    for (const waiter of this.pendingQueries.values()) {
      waiter.reject(new RealtimeError(`conversation query failed: ${reason}`));
    }
    this.pendingQueries.clear();
  }

  private emitError(error: Error, recoverable: boolean): void {
    logger.error(error.message);
    const payload: RealtimeModelError = {
      type: "realtime_model_error",
      timestamp: Date.now(),
      label: this.model.label(),
      error,
      recoverable,
    };
    this.emit("error", payload);
  }

  private effectiveToolsDicts(): DeepslateFunctionTool[] {
    const tc = this.toolChoice;
    if (tc === "none") return [];
    if (tc && typeof tc === "object" && tc.type === "function") {
      const name = tc.function.name;
      return this.toolsDicts.filter((t) => t.function.name === name);
    }
    return this.toolsDicts;
  }

  private syncToolChoice(): Promise<void> {
    const next = this.toolSyncChain.then(() =>
      this.session.updateTools(this.effectiveToolsDicts()),
    );
    this.toolSyncChain = next.catch((err) => {
      logger.error("tool_choice sync failed:", err);
    });
    return next;
  }

  private get hasAudio(): boolean {
    return this.model.ttsConfig != null;
  }

  private openGeneration(turnId: number | null): ResponseGeneration | undefined {
    return this.generations.get(turnId ?? this.lastTurnId ?? 0);
  }

  // A reopened turn belongs to an earlier response, so it takes no pending request or speech flag
  private createGeneration(turnId: number, reopened = false): ResponseGeneration {
    const request = reopened ? undefined : this.openRequests.shift();
    const uninterruptable = !reopened && this.pendingUninterruptable;
    if (!reopened) this.pendingUninterruptable = false;

    const responseId = shortId("resp_");
    const gen: ResponseGeneration = {
      turnId,
      messageStream: createPushable<MessageGeneration>(),
      functionStream: createPushable<FunctionCall>(),
      textStream: createPushable<string | voice.TimedString>(),
      audioStream: createPushable<AudioFrame>(),
      responseId,
      uninterruptable,
      rawText: "",
      spokenText: "",
      sentText: false,
      audioBytes: 0,
      bytesPlayed: 0,
      textComplete: false,
      responseEnded: false,
    };
    this.generations.set(turnId, gen);
    this.lastTurnId = turnId;

    const modalities: ("text" | "audio")[] = this.hasAudio
      ? ["audio", "text"]
      : ["text"];
    if (!this.hasAudio) gen.audioStream.close();

    gen.messageStream.push({
      messageId: responseId,
      textStream: gen.textStream.stream,
      audioStream: gen.audioStream.stream,
      modalities: Promise.resolve(modalities),
    });

    const ev: GenerationCreatedEvent = {
      messageStream: gen.messageStream.stream,
      functionStream: gen.functionStream.stream,
      userInitiated: request !== undefined,
      responseId,
    };
    this.emit("generation_created", ev);
    request?.resolve(ev);

    return gen;
  }

  private bytesPerSecond(): number {
    return (this.session.sampleRate ?? 24000) * (this.session.channels ?? 1) * 2;
  }

  private audioDrained(gen: ResponseGeneration): boolean {
    return gen.responseEnded && gen.bytesPlayed >= gen.audioBytes;
  }

  private textFullySpoken(gen: ResponseGeneration): boolean {
    return gen.textComplete && gen.rawText.slice(gen.spokenText.length).trim() === "";
  }

  private deliveryComplete(gen: ResponseGeneration): boolean {
    if (!gen.responseEnded) return false;
    if (this.audioDrained(gen)) return true;
    return gen.rawText !== "" && this.textFullySpoken(gen);
  }

  private maybeSettle(gen: ResponseGeneration): void {
    if (!gen.responseEnded) return;
    if (this.deliveryComplete(gen)) this.settle(gen);
    else if (!gen.watchdog) this.scheduleWatchdog(gen);
  }

  // The server stops speech progress for some turns, such as a cleared tool turn
  private scheduleWatchdog(gen: ResponseGeneration): void {
    const bytesSeen = gen.audioBytes;
    const playedBefore = gen.bytesPlayed;
    const unplayedMs = (Math.max(bytesSeen - playedBefore, 0) / this.bytesPerSecond()) * 1000;

    gen.watchdog = setTimeout(() => {
      gen.watchdog = undefined;
      if (this.generations.get(gen.turnId) !== gen) return;
      if (this.deliveryComplete(gen)) {
        this.settle(gen);
        return;
      }
      if (gen.audioBytes > bytesSeen || gen.bytesPlayed !== playedBefore) {
        this.scheduleWatchdog(gen);
        return;
      }
      if (gen.rawText !== "" && !this.textFullySpoken(gen)) {
        logger.warn(
          `settling turn ${gen.turnId} with an incomplete transcript ` +
            `(${gen.spokenText.length}/${gen.rawText.length} characters spoken)`,
        );
      }
      this.settle(gen);
    }, unplayedMs + SETTLE_GRACE_MS);
  }

  private settle(gen: ResponseGeneration): void {
    clearTimeout(gen.watchdog);
    gen.watchdog = undefined;
    if (this.generations.get(gen.turnId) !== gen) return;
    this.generations.delete(gen.turnId);

    // Without any text the transcription synchronizer never ends its text segment
    if (!gen.sentText) gen.textStream.push("");
    gen.textStream.close();
    gen.audioStream.close();
    gen.functionStream.close();
    gen.messageStream.close();
  }

  private settleAll(): void {
    for (const gen of [...this.generations.values()]) this.settle(gen);
  }

  private removeRequest(request: ReplyRequest): void {
    this.openRequests = this.openRequests.filter((r) => r !== request);
  }
}