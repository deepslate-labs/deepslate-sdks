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

// A push-driven ReadableStream for enqueuing items imperatively. The
// @livekit/agents realtime API hands generations to the framework as web
// ReadableStreams; this lets us feed them from the core session's event
// callbacks.
import { ReadableStream } from "node:stream/web";

export interface Pushable<T> {
  readonly stream: ReadableStream<T>;
  push(item: T): void;
  close(): void;
  readonly closed: boolean;
}

export interface PushableOptions<T> {
  /** Transforms an item when the consumer reads it. */
  onRead?: (item: T) => T;
  /** Runs once the consumer has read past the last item or cancelled the stream. */
  onEnd?: () => void;
}

/**
 * Creates a stream fed by `push()`.
 *
 * Pushed items wait in a backlog until the consumer reads them, so `onRead`
 * sees each item at read time. `close()` ends the stream after the backlog is
 * read. Cancelling the stream drops the backlog and ignores later pushes.
 */
export function createPushable<T>(options: PushableOptions<T> = {}): Pushable<T> {
  const backlog: T[] = [];
  let closed = false;
  let cancelled = false;
  let wake: (() => void) | undefined;

  const notify = () => {
    wake?.();
    wake = undefined;
  };

  const stream = new ReadableStream<T>(
    {
      async pull(controller) {
        while (backlog.length === 0 && !closed) {
          await new Promise<void>((resolve) => (wake = resolve));
        }
        if (cancelled) return;

        if (backlog.length > 0) {
          const item = backlog.shift() as T;
          controller.enqueue(options.onRead ? options.onRead(item) : item);
          return;
        }

        controller.close();
        options.onEnd?.();
      },
      cancel() {
        closed = true;
        cancelled = true;
        backlog.length = 0;
        notify();
        options.onEnd?.();
      },
    },
    // Items stay in the backlog until a read asks for one.
    { highWaterMark: 0 },
  );

  return {
    stream,
    push(item: T): void {
      if (closed) return;
      backlog.push(item);
      notify();
    },
    close(): void {
      if (closed) return;
      closed = true;
      notify();
    },
    get closed(): boolean {
      return closed;
    },
  };
}
