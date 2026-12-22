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

import type { JsonValue } from "@bufbuild/protobuf";

import { logger } from "./log.js";

/**
 * Server-side experiments to enable for a session, by name.
 *
 * Experiments may change or disappear without a version bump.
 */
export type Experiments = Record<string, JsonValue | undefined>;

/** Inference trigger mode for user input. */
export enum TriggerMode {
  NO_TRIGGER = "no_trigger",
  QUEUE = "queue",
  IMMEDIATE = "immediate",
}

/**
 * An ElevenLabs API region.
 *
 * See https://elevenlabs.io/docs/overview/administration/data-residency
 */
export enum ElevenLabsLocation {
  US = "US",
  EU = "EU",
  INDIA = "INDIA",
}

/** Quality/latency mode for Deepslate-hosted TTS synthesis. */
export enum HostedTtsMode {
  HIGH_QUALITY = "HIGH_QUALITY",
  LOW_LATENCY = "LOW_LATENCY",
}

/**
 * Released Deepslate realtime model identifiers.
 *
 * Only generally available models are listed. Preview models and models released
 * after this SDK version can be used by passing their ID directly to
 * `DeepslateOptions.model`.
 */
export const DeepslateModel = {
  /** Opal v2.1, the platform default. */
  OPAL_V2_1: "opal-v2.1",
} as const;

/** A {@link DeepslateModel} value or any other model id string. */
export type DeepslateModelId =
  | (typeof DeepslateModel)[keyof typeof DeepslateModel]
  | (string & {});

export interface DeepslateOptions {
  vendorId: string;
  organizationId: string;
  apiKey: string;
  model?: DeepslateModelId;
  /** The Deepslate API URL. Defaults to https://app.deepslate.eu. */
  baseUrl?: string;
  systemPrompt?: string;
  /** Sampling temperature (0.0 to 2.0). */
  temperature?: number;
  /**
   * A WebSocket URL to connect to as-is, in place of the one built from the
   * other options. `model` is ignored when it is set.
   */
  wsUrl?: string;
  maxRetries?: number;
  /** The `generateReply` timeout in seconds, or 0 for none. */
  generateReplyTimeout?: number;
  experiments?: Experiments;
}

/** {@link DeepslateOptions} with defaults applied. */
export interface ResolvedDeepslateOptions {
  vendorId: string;
  organizationId: string;
  apiKey: string;
  /** Unset means the platform default model. Always unset when `wsUrl` is set. */
  model?: DeepslateModelId;
  baseUrl: string;
  systemPrompt: string;
  temperature: number;
  wsUrl?: string;
  maxRetries: number;
  generateReplyTimeout: number;
  experiments?: Experiments;
}

export const DEEPSLATE_DEFAULTS = {
  baseUrl: "https://app.deepslate.eu",
  systemPrompt: "You are a helpful assistant.",
  temperature: 0.3,
  maxRetries: 3,
  generateReplyTimeout: 30.0,
} as const;

function normalizeModel(model: string | undefined): string | undefined {
  return String(model ?? "").trim() || undefined;
}

function resolveModel(opts: DeepslateOptions): string | undefined {
  const model = normalizeModel(opts.model);
  if (opts.wsUrl && model) {
    logger.warn(`both wsUrl and model are set; ignoring model '${model}' and connecting to wsUrl as-is`);
    return undefined;
  }
  return model;
}

/** Applies defaults to unset options and drops `model` when `wsUrl` is set. */
export function resolveOptions(opts: DeepslateOptions): ResolvedDeepslateOptions {
  return {
    vendorId: opts.vendorId,
    organizationId: opts.organizationId,
    apiKey: opts.apiKey,
    model: resolveModel(opts),
    baseUrl: opts.baseUrl ?? DEEPSLATE_DEFAULTS.baseUrl,
    systemPrompt: opts.systemPrompt ?? DEEPSLATE_DEFAULTS.systemPrompt,
    temperature: opts.temperature ?? DEEPSLATE_DEFAULTS.temperature,
    wsUrl: opts.wsUrl,
    maxRetries: opts.maxRetries ?? DEEPSLATE_DEFAULTS.maxRetries,
    generateReplyTimeout:
      opts.generateReplyTimeout ?? DEEPSLATE_DEFAULTS.generateReplyTimeout,
    experiments: opts.experiments,
  };
}

/**
 * Builds options from `overrides`, falling back to environment variables.
 *
 * `vendorId`, `organizationId`, `apiKey` and `model` fall back to
 * `DEEPSLATE_VENDOR_ID`, `DEEPSLATE_ORGANIZATION_ID`, `DEEPSLATE_API_KEY` and
 * `DEEPSLATE_MODEL`. `DEEPSLATE_MODEL` is ignored when `wsUrl` is set.
 *
 * Throws if the vendor ID, organization ID or API key is missing.
 */
export function optionsFromEnv(
  overrides: Partial<DeepslateOptions> = {},
): ResolvedDeepslateOptions {
  const vendorId = overrides.vendorId ?? process.env.DEEPSLATE_VENDOR_ID;
  if (!vendorId) {
    throw new Error(
      "Deepslate vendor ID required. Provide vendorId or set DEEPSLATE_VENDOR_ID.",
    );
  }
  const organizationId =
    overrides.organizationId ?? process.env.DEEPSLATE_ORGANIZATION_ID;
  if (!organizationId) {
    throw new Error(
      "Deepslate organization ID required. Provide organizationId or set DEEPSLATE_ORGANIZATION_ID.",
    );
  }
  const apiKey = overrides.apiKey ?? process.env.DEEPSLATE_API_KEY;
  if (!apiKey) {
    throw new Error(
      "Deepslate API key required. Provide apiKey or set DEEPSLATE_API_KEY.",
    );
  }
  const model = overrides.wsUrl
    ? overrides.model
    : overrides.model || process.env.DEEPSLATE_MODEL || undefined;
  return resolveOptions({ ...overrides, vendorId, organizationId, apiKey, model });
}

/** Settings for the voice activity detection that Deepslate runs on the server. */
export interface VadConfig {
  confidenceThreshold?: number;
  minVolume?: number;
  startDurationMs?: number;
  stopDurationMs?: number;
  backbufferDurationMs?: number;
}

export const VAD_DEFAULTS = {
  confidenceThreshold: 0.4,
  minVolume: 0.0,
  startDurationMs: 150,
  stopDurationMs: 390,
  backbufferDurationMs: 1000,
} as const;

export interface ElevenLabsVoiceSettings {
  stability?: number;
  similarityBoost?: number;
  style?: number;
  useSpeakerBoost?: boolean;
  speed?: number;
}

/** TTS that Deepslate synthesizes through ElevenLabs with the given API key. */
export interface ElevenLabsTtsConfig {
  provider: "eleven_labs";
  apiKey: string;
  voiceId: string;
  modelId?: string;
  location?: ElevenLabsLocation;
  voiceSettings?: ElevenLabsVoiceSettings;
}

/** Deepslate-hosted TTS configuration using a cloned voice. */
export interface HostedTtsConfig {
  provider: "hosted";
  voiceId: string;
  mode?: HostedTtsMode;
}

export type TtsConfig = ElevenLabsTtsConfig | HostedTtsConfig;

/**
 * Builds an ElevenLabs TTS config from `overrides`, falling back to
 * `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` and `ELEVENLABS_MODEL_ID`.
 *
 * Throws if the API key or voice ID is missing.
 */
export function elevenLabsConfigFromEnv(
  overrides: Partial<Omit<ElevenLabsTtsConfig, "provider">> = {},
): ElevenLabsTtsConfig {
  const apiKey = overrides.apiKey ?? process.env.ELEVENLABS_API_KEY;
  if (!apiKey) {
    throw new Error(
      "ElevenLabs API key required. Provide apiKey or set ELEVENLABS_API_KEY.",
    );
  }
  const voiceId = overrides.voiceId ?? process.env.ELEVENLABS_VOICE_ID;
  if (!voiceId) {
    throw new Error(
      "ElevenLabs voice ID required. Provide voiceId or set ELEVENLABS_VOICE_ID.",
    );
  }
  return {
    provider: "eleven_labs",
    apiKey,
    voiceId,
    modelId: overrides.modelId ?? process.env.ELEVENLABS_MODEL_ID,
    location: overrides.location ?? ElevenLabsLocation.US,
    voiceSettings: overrides.voiceSettings,
  };
}