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

import type { ClientRequest, IncomingMessage } from "node:http";

import WebSocket from "ws";

import { TypedEventEmitter } from "./events.js";
import { logger } from "./log.js";
import type { ResolvedDeepslateOptions } from "./options.js";
import { buildWsUrl } from "./utils.js";

/** A connection failure that the session retries until `maxRetries` is exhausted. */
export class RetriableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RetriableError";
  }
}

/**
 * The error for a handshake that Deepslate rejected with HTTP 429 because all
 * of the organization's concurrent sessions are in use.
 *
 * A new session can start once one of them ends.
 */
export class ConcurrencyLimitError extends RetriableError {
  readonly status = 429;

  constructor() {
    super(
      "Deepslate concurrency limit reached: all concurrent sessions " +
        "for this organization are in use (HTTP 429)",
    );
    this.name = "ConcurrencyLimitError";
  }
}

/**
 * The error for a handshake that Deepslate rejected with a 4xx status other
 * than 408 or 429.
 *
 * Causes include bad credentials, an unknown vendor or organization, and a
 * model the organization cannot use.
 */
export class HandshakeRejectedError extends Error {
  constructor(
    readonly status: number,
    readonly model?: string,
  ) {
    super(handshakeRejectedMessage(status, model));
    this.name = "HandshakeRejectedError";
  }
}

function handshakeRejectedMessage(status: number, model?: string): string {
  const prefix = `Deepslate rejected the WebSocket handshake (HTTP ${status})`;
  if (status === 401) return `${prefix}: check DEEPSLATE_API_KEY / apiKey.`;
  if (status === 403 || status === 404) {
    if (model) {
      return (
        `${prefix} for model '${model}': check vendorId / organizationId, ` +
        "or the organization may not have access to this model."
      );
    }
    return `${prefix}: check vendorId / organizationId.`;
  }
  return `${prefix}.`;
}

const RETRIABLE_4XX = new Set([408, 429]);

export interface RunWithRetryHandlers {
  /** Stops the retry loop once it returns false. */
  shouldContinue: () => boolean;
  onConnecting: () => void;
  /**
   * Receives the error that ends the loop: a rejected handshake, an error that
   * is not retriable, or the last error once retries are exhausted.
   */
  onFatalError: (err: Error) => void | Promise<void>;
}

export type BaseDeepslateClientEvents = {
  /** A WebSocket error that no connection attempt handles, such as one after a rejected handshake. */
  socketError: (err: Error) => void;
};

const HANDSHAKE_TIMEOUT_MS = 10_000;

/** A WebSocket connection to the Deepslate Realtime API that reconnects with exponential backoff. */
export class BaseDeepslateClient extends TypedEventEmitter<BaseDeepslateClientEvents> {
  private pendingWs: WebSocket | null = null;
  private aborted = false;
  private readonly abortListeners = new Set<() => void>();

  constructor(
    private readonly opts: ResolvedDeepslateOptions,
    readonly userAgent: string,
  ) {
    super();
  }

  /** Aborts a pending handshake and backoff sleep so the retry loop exits. */
  requestShutdown(): void {
    this.aborted = true;
    if (this.pendingWs) {
      try {
        this.pendingWs.terminate();
      } catch {}
      this.pendingWs = null;
    }
    for (const wake of this.abortListeners) wake();
    this.abortListeners.clear();
  }

  private abortableSleep(ms: number): Promise<void> {
    return new Promise((resolve) => {
      if (this.aborted) {
        resolve();
        return;
      }
      const timer = setTimeout(() => {
        this.abortListeners.delete(wake);
        resolve();
      }, ms);
      const wake = () => {
        clearTimeout(timer);
        resolve();
      };
      this.abortListeners.add(wake);
    });
  }

  private buildWsUrl(): string {
    if (this.opts.wsUrl) return this.opts.wsUrl;
    return buildWsUrl(
      this.opts.baseUrl,
      this.opts.vendorId,
      this.opts.organizationId,
      this.opts.model,
    );
  }

  private buildHeaders(): Record<string, string> {
    const headers: Record<string, string> = { "User-Agent": this.userAgent };
    if (this.opts.apiKey) headers["Authorization"] = `Bearer ${this.opts.apiKey}`;
    return headers;
  }

  /**
   * Opens a WebSocket connection and resolves once it is open.
   *
   * The promise rejects with:
   *
   * - ConcurrencyLimitError on HTTP 429.
   * - HandshakeRejectedError on any other 4xx status except 408.
   * - RetriableError on every other failure, including a requested shutdown.
   */
  connect(): Promise<WebSocket> {
    const url = this.buildWsUrl();
    const headers = this.buildHeaders();
    logger.debug(`connecting to Deepslate: ${url}`);

    return new Promise<WebSocket>((resolve, reject) => {
      if (this.aborted) {
        reject(new RetriableError("connection aborted: client shutting down"));
        return;
      }
      const ws = new WebSocket(url, { headers, handshakeTimeout: HANDSHAKE_TIMEOUT_MS });
      ws.on("error", (err) => {
        logger.debug(`WebSocket error: ${err.message}`);
        if (ws.listenerCount("error") === 1 && this.listenerCount("socketError") > 0) {
          this.emit("socketError", err);
        }
      });
      this.pendingWs = ws;
      const onOpen = () => {
        this.pendingWs = null;
        ws.off("error", onError);
        ws.off("unexpected-response", onUnexpectedResponse);
        resolve(ws);
      };
      const onError = (err: Error) => {
        this.pendingWs = null;
        ws.off("open", onOpen);
        ws.off("unexpected-response", onUnexpectedResponse);
        reject(new RetriableError(err.message));
      };
      const onUnexpectedResponse = (req: ClientRequest, res: IncomingMessage) => {
        this.pendingWs = null;
        ws.off("open", onOpen);
        ws.off("error", onError);
        res.on("error", () => {});
        res.resume();
        req.destroy();
        const status = res.statusCode ?? 0;
        if (status >= 400 && status < 500 && !RETRIABLE_4XX.has(status)) {
          reject(new HandshakeRejectedError(status, this.opts.model));
        } else if (status === 429) {
          reject(new ConcurrencyLimitError());
        } else {
          reject(new RetriableError(`Unexpected server response: ${status}`));
        }
      };
      ws.once("open", onOpen);
      ws.once("error", onError);
      ws.once("unexpected-response", onUnexpectedResponse);
    });
  }

  /**
   * Connects and runs `runSession` on each open socket until `shouldContinue`
   * returns false or shutdown is requested.
   *
   * The promise returned by `runSession` settles when the connection ends:
   *
   * - If it resolves, the retry count resets and the loop reconnects.
   * - If it or the connection attempt fails with a RetriableError, the loop
   *   reconnects after an exponential backoff.
   * - Otherwise, or once `maxRetries` retries have failed, `onFatalError`
   *   receives the error and the loop ends.
   */
  async runWithRetry(
    runSession: (ws: WebSocket) => Promise<void>,
    handlers: RunWithRetryHandlers,
  ): Promise<void> {
    const { shouldContinue, onConnecting, onFatalError } = handlers;
    let numRetries = 0;
    const maxRetries = this.opts.maxRetries;

    while (shouldContinue() && !this.aborted) {
      try {
        onConnecting();
        const ws = await this.connect();
        await runSession(ws);
        numRetries = 0;
      } catch (err) {
        const error = err instanceof Error ? err : new Error(String(err));

        if (this.aborted || !shouldContinue()) return;

        if (error instanceof HandshakeRejectedError) {
          logger.error(`connection rejected: ${error.message}`);
          await onFatalError(error);
          return;
        }

        if (!(error instanceof RetriableError)) {
          logger.error(`unexpected error in Deepslate session: ${error.message}`);
          await onFatalError(error);
          return;
        }

        if (numRetries >= maxRetries) {
          logger.error(`connection failed after ${numRetries} retries: ${error.message}`);
          await onFatalError(error);
          return;
        }

        numRetries += 1;
        const retryInterval = Math.min(2 ** numRetries, 30);
        logger.warn(
          `connection failed (attempt ${numRetries}/${maxRetries}), ` +
            `retrying in ${retryInterval}s: ${error.message}`,
        );
        await this.abortableSleep(retryInterval * 1000);
      }
    }
  }

  async aclose(): Promise<void> {
    this.requestShutdown();
  }
}