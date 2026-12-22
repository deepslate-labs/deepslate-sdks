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

import { EventEmitter } from "node:events";

import type { ChatMessage } from "./types.js";

export type DeepslateSessionEvents = {
  textFragment: (text: string, turnId: number | null) => void;
  /** Model audio as signed 16-bit PCM. */
  audioChunk: (
    pcm: Uint8Array,
    sampleRate: number,
    channels: number,
    turnId: number | null,
  ) => void;
  toolCall: (
    callId: string,
    name: string,
    params: Record<string, unknown>,
    turnId: number | null,
  ) => void;
  /** A server error notification. The server closes the connection after it. */
  error: (category: string, message: string, traceId: string | null) => void;
  responseBegin: (turnId: number) => void;
  responseEnd: (turnId: number) => void;
  /** The audible text of a turn and the bytes of its audio played so far. */
  modelSpeechProgress: (
    turnId: number,
    text: string,
    audioBytesPlayed: number,
    exact: boolean,
  ) => void;
  /** The model has generated all of a turn's text. Its audio may still be synthesized. */
  inferenceComplete: (turnId: number) => void;
  /** The server's current view of a turn's content. */
  turnSnapshot: (message: ChatMessage, isFinal: boolean) => void;
  /** A transition of the server's voice activity detection, by state name such as `SPEECH`. */
  vadStateEvent: (fromState: string, toState: string) => void;
  userTranscription: (
    text: string,
    language: string | null,
    turnId: number,
  ) => void;
  /** A request to drop queued playback audio, sent when the user starts speaking. */
  playbackBufferClear: () => void;
  /** The chat history requested by `exportChatHistory`. */
  chatHistory: (messages: ChatMessage[]) => void;
  /** The reply to a `sendConversationQuery` call. */
  conversationQueryResult: (queryId: string, text: string) => void;
  /** A ready session lost its connection. Its pending queries are dropped, and new input is buffered until the session is ready again. */
  disconnected: () => void;
  /** The server accepted the session, and buffered input has been sent. */
  sessionInitialized: () => void;
  /** The error that ended the session. */
  fatalError: (err: Error) => void;
  /** A WebSocket error that no connection attempt handles, such as one after a rejected handshake. */
  socketError: (err: Error) => void;
};

type EventMap = Record<string, (...args: any[]) => void>;

/** A Node EventEmitter whose event names and listener signatures come from `TEvents`. */
export class TypedEventEmitter<TEvents extends EventMap> extends EventEmitter {
  override on<K extends keyof TEvents & string>(
    event: K,
    listener: TEvents[K],
  ): this {
    return super.on(event, listener as (...args: any[]) => void);
  }

  override once<K extends keyof TEvents & string>(
    event: K,
    listener: TEvents[K],
  ): this {
    return super.once(event, listener as (...args: any[]) => void);
  }

  override off<K extends keyof TEvents & string>(
    event: K,
    listener: TEvents[K],
  ): this {
    return super.off(event, listener as (...args: any[]) => void);
  }

  override emit<K extends keyof TEvents & string>(
    event: K,
    ...args: Parameters<TEvents[K]>
  ): boolean {
    return super.emit(event, ...args);
  }
}