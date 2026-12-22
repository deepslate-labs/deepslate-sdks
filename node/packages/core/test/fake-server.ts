// A local Deepslate realtime server for tests. It accepts sessions, answers
// every initialize request with SessionReady and records what clients send.
import type { AddressInfo } from "node:net";

import { create, fromBinary, toBinary, type MessageInitShape } from "@bufbuild/protobuf";
import {
  ClientBoundMessageSchema,
  ServiceBoundMessageSchema,
  type ServiceBoundMessage,
} from "@deepslate-labs/proto";
import { WebSocketServer, type WebSocket } from "ws";

export {
  ChatDeliveryStatus,
  ChatMessageRole,
  SessionErrorCategory,
  VadState,
} from "@deepslate-labs/proto";

type Payload = NonNullable<ServiceBoundMessage["payload"]["case"]>;
type PayloadValue<K extends Payload> = Extract<
  ServiceBoundMessage["payload"],
  { case: K }
>["value"];

export class Connection {
  readonly received: ServiceBoundMessage[] = [];

  constructor(private readonly ws: WebSocket) {}

  payloads<K extends Payload>(kind: K): PayloadValue<K>[] {
    return this.received
      .filter((m) => m.payload.case === kind)
      .map((m) => m.payload.value as PayloadValue<K>);
  }

  push(init: MessageInitShape<typeof ClientBoundMessageSchema>): void {
    this.ws.send(toBinary(ClientBoundMessageSchema, create(ClientBoundMessageSchema, init)));
  }

  close(): void {
    this.ws.close(1011, "test disconnect");
  }
}

export class FakeServer {
  readonly connections: Connection[] = [];
  private held: (() => void) | null = null;
  private holdNext = false;
  private rejectNext = false;
  private withholdReady = false;

  private constructor(private readonly wss: WebSocketServer) {
    wss.on("connection", (ws) => {
      const conn = new Connection(ws);
      const ready = !this.withholdReady;
      this.withholdReady = false;
      this.connections.push(conn);
      ws.on("message", (data) => {
        const msg = fromBinary(ServiceBoundMessageSchema, data as Buffer);
        conn.received.push(msg);
        if (msg.payload.case === "initializeSessionRequest" && ready) {
          conn.push({ payload: { case: "sessionReady", value: {} } });
        }
      });
    });
  }

  static async start(): Promise<FakeServer> {
    let server!: FakeServer;
    const wss = new WebSocketServer({
      port: 0,
      verifyClient: (_info, accept) => server.admit(accept),
    });
    server = new FakeServer(wss);
    await new Promise<void>((resolve) => wss.once("listening", resolve));
    return server;
  }

  get url(): string {
    return `ws://127.0.0.1:${(this.wss.address() as AddressInfo).port}`;
  }

  /** Never sends SessionReady on the next connection. */
  withholdNextReady(): void {
    this.withholdReady = true;
  }

  /** Answers the next client handshake with HTTP 503, which clients retry. */
  rejectNextHandshake(): void {
    this.rejectNext = true;
  }

  /** Holds the next client handshake open until `release()` is called. */
  holdNextHandshake(): void {
    this.holdNext = true;
  }

  get handshakeHeld(): boolean {
    return this.held !== null;
  }

  release(): void {
    this.held?.();
    this.held = null;
  }

  async stop(): Promise<void> {
    for (const client of this.wss.clients) client.terminate();
    await new Promise<void>((resolve) => this.wss.close(() => resolve()));
  }

  private admit(accept: (ok: boolean, code?: number) => void): void {
    if (this.rejectNext) {
      this.rejectNext = false;
      accept(false, 503);
      return;
    }
    if (!this.holdNext) {
      accept(true);
      return;
    }
    this.holdNext = false;
    this.held = () => accept(true);
  }
}

/** Waits until `condition` holds, polling every few milliseconds. */
export async function until(condition: () => boolean, timeoutMs = 5000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!condition()) {
    if (Date.now() > deadline) throw new Error("condition not met in time");
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
}
