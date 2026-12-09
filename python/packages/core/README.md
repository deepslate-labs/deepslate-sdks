# deepslate-core

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Documentation](https://img.shields.io/badge/docs-deepslate.eu-green)](https://docs.deepslate.eu/)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Shared core library for [Deepslate's](https://deepslate.eu/) realtime voice AI SDKs.

> **You probably don't need to install this directly.**
>
> Install [`deepslate-livekit`](../livekit/README.md) or [`deepslate-pipecat`](../pipecat/README.md) instead — they pull in `deepslate-core` automatically. This package is for developers building **custom Deepslate integrations** outside of LiveKit or Pipecat.

---

## What's Inside

`deepslate-core` provides everything needed to connect to the Deepslate Realtime API from any async Python application:

- **`DeepslateSession`** — High-level session that manages the full WebSocket lifecycle, protobuf framing, session initialization, reconnection, and callback dispatch. The primary building block for custom integrations.
- **`DeepslateOptions`** / **`DeepslateModel`** — API credentials, model selection and connection configuration
- **`VadConfig`** — Server-side Voice Activity Detection parameters
- **`HostedTtsConfig` / `HostedTtsMode`** — Deepslate-hosted (cloned) voice TTS configuration
- **`ElevenLabsTtsConfig` / `ElevenLabsLocation`** — ElevenLabs TTS configuration
- **`PlaybackDucker` / `PacedPlayout`** — Playback volume ducking and paced release of bot audio, for integrations that play the model's audio
- **`BaseDeepslateClient`** — Low-level async WebSocket client with exponential-backoff reconnection (used internally by `DeepslateSession`)
- **Protobuf definitions** — Compiled `.proto` bindings for the Deepslate realtime wire protocol

---

## Installation

```bash
pip install deepslate-core
```

### Requirements

- Python 3.10 or higher

### Dependencies

- `aiohttp>=3.10.0` — Async HTTP and WebSocket client
- `protobuf>=5.29.0` — Protocol buffer serialization

---

## Usage

> This section is for custom integration authors. For standard usage see the [LiveKit](../livekit/README.md) or [Pipecat](../pipecat/README.md) packages.

### Credentials

```python
from deepslate.core import DeepslateOptions

# Load from environment variables (recommended)
opts = DeepslateOptions.from_env()

# Or configure manually
opts = DeepslateOptions(
    vendor_id="your_vendor_id",
    organization_id="your_org_id",
    api_key="your_api_key",
    system_prompt="You are a helpful assistant.",
)
```

Required environment variables:

```bash
DEEPSLATE_VENDOR_ID=your_vendor_id
DEEPSLATE_ORGANIZATION_ID=your_organization_id
DEEPSLATE_API_KEY=your_api_key
```

### Model Selection

```python
from deepslate.core import DeepslateModel, DeepslateOptions

opts = DeepslateOptions.from_env(model=DeepslateModel.OPAL_V2_1)
```

If `model` is not set, the platform default is used.

See [docs.deepslate.eu/opal#available-models](https://docs.deepslate.eu/opal#available-models) for the complete list of models.

### VAD Configuration

```python
from deepslate.core import VadConfig

vad = VadConfig(
    confidence_threshold=0.4,   # 0.0–1.0
    min_volume=0.0,             # 0.0–1.0
    start_duration_ms=150,
    stop_duration_ms=390,
    backbuffer_duration_ms=1000,
)
```

### TTS Configuration

Two TTS providers are supported. Pass either config as `tts_config` to `DeepslateSession.create()`.

#### Deepslate-hosted (cloned) voice

Use a voice that has been cloned and hosted within Deepslate. No external provider credentials required.

```python
from deepslate.core import HostedTtsConfig, HostedTtsMode

tts = HostedTtsConfig(voice_id="de56bbd1-3ea7-4543-a17c-504664d9116b")

# Explicit mode selection
tts = HostedTtsConfig(
    voice_id="de56bbd1-3ea7-4543-a17c-504664d9116b",
    mode=HostedTtsMode.HIGH_QUALITY,  # or HostedTtsMode.LOW_LATENCY
)
```

| Parameter  | Type            | Default                    | Description                                         |
|------------|-----------------|----------------------------|-----------------------------------------------------|
| `voice_id` | `str`           | required                   | ID of the hosted (cloned) voice to use              |
| `mode`     | `HostedTtsMode` | `HostedTtsMode.HIGH_QUALITY` | Quality/latency tradeoff for highest response speed |

**`HostedTtsMode` values:**

| Value | Description                                                                                                              |
|---|--------------------------------------------------------------------------------------------------------------------------|
| `HIGH_QUALITY` | Best output quality with still relatively low latency. Recommended for most use cases (default).                         |
| `LOW_LATENCY` | Low latency generation mode that takes next to no time to complete. Output quality may be significantly reduced. |

#### ElevenLabs

```python
from deepslate.core import ElevenLabsTtsConfig, ElevenLabsLocation

# Load from environment variables
tts = ElevenLabsTtsConfig.from_env()

# Or configure manually
tts = ElevenLabsTtsConfig(
    api_key="your_elevenlabs_key",
    voice_id="21m00Tcm4TlvDq8ikWAM",
    model_id="eleven_turbo_v2",
    location=ElevenLabsLocation.US,  # US (default), EU, or INDIA
)
```

### Experiments

> **No stability guarantees.** Experiments may change or disappear without a version bump or warning.

Deepslate can enable server-side experiments for a session. Pass them as a plain map of experiment name to parameter value. Names are opaque strings; an experiment that takes no parameters is enabled with `None`:

```python
from deepslate.core import DeepslateOptions

opts = DeepslateOptions.from_env(
    experiments={"example-experiment:1": None},
)
```

Each experiment defines its own value, so what a value means, and whether one is needed at all, depends on the experiment. Values may be any JSON value: `None`, booleans, numbers, strings, lists, or nested objects, and a parameter object may be filled in partially:

```python
opts = DeepslateOptions.from_env(
    experiments={
        "example-experiment:1": {"some_setting": "value", "another_setting": 3},
    },
)
```

The SDK holds no catalogue of experiments: it sends whatever you pass, and the server ignores names it does not know. Ask your Deepslate contact which experiments are available and what values they accept.

### `DeepslateSession`

`DeepslateSession` is the recommended entry point for custom integrations. It handles the full protocol lifecycle — session initialization, protobuf serialization, reconnection, and server-event routing — delivering events to a `DeepslateSessionListener` so your code only deals with application logic.

Subclass `DeepslateSessionListener` and override only the methods you care about, then pass the instance to `DeepslateSession.create()`. Use `create()` when your code owns the connection — it creates its own `BaseDeepslateClient` and closes it automatically when `close()` is called:

```python
import asyncio
from deepslate.core import (
    DeepslateOptions,
    DeepslateSession,
    DeepslateSessionListener,
    ElevenLabsTtsConfig,
)

class MyListener(DeepslateSessionListener):
    def __init__(self) -> None:
        self.session: DeepslateSession | None = None

    async def on_session_initialized(self) -> None:
        # Session is ready — safe to send the first message
        if self.session:
            await self.session.send_text("What is the capital of France?")

    async def on_text_fragment(self, text: str) -> None:
        print(text, end="", flush=True)

    async def on_audio_chunk(
        self, pcm_bytes: bytes, sample_rate: int, channels: int, transcript: str | None
    ) -> None:
        # Forward PCM audio to your output device / transport
        ...

    async def on_tool_call(self, call_id: str, name: str, params: dict) -> None:
        result = await dispatch_tool(name, params)
        if self.session:
            await self.session.send_tool_response(call_id, result)

    async def on_error(self, category: str, message: str, trace_id: str | None) -> None:
        print(f"[{category}] {message}")

    async def on_response_begin(self) -> None:
        print("\n--- response start ---")

    async def on_response_end(self) -> None:
        print("--- response end ---\n")


async def main():
    opts = DeepslateOptions.from_env(
        system_prompt="You are a helpful assistant."
    )
    tts = ElevenLabsTtsConfig.from_env()
    listener = MyListener()

    session = DeepslateSession.create(
        opts,
        tts_config=tts,
        user_agent="MyApp/1.0",
        listener=listener,
    )
    listener.session = session
    session.start()

    # Initialize for text-only interaction (audio sessions initialize automatically).
    # on_session_initialized will be called once the session is ready.
    await session.initialize(sample_rate=24000, channels=1)

    await asyncio.sleep(5)  # Wait for response
    await session.close()


asyncio.run(main())
```

#### Sending audio

Audio sessions initialize automatically on the first `send_audio()` call. The session also sends a `ReconfigureSessionRequest` transparently if the audio format changes mid-session:

```python
# pcm_bytes: raw signed 16-bit PCM
await session.send_audio(pcm_bytes, sample_rate=16000, channels=1)
```

#### Updating tools at runtime

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"],
            },
        },
    }
]

await session.update_tools(tools)
```

Tool definitions are re-synced automatically after every reconnect.

#### Reconnection

`start()` drives `BaseDeepslateClient.run_with_retry()` internally. On a dropped connection the session resets its state, re-sends `InitializeSessionRequest`, re-syncs tool definitions, and resumes — all without any action required from your code. Call `close()` to stop the retry loop permanently.

A handshake the server permanently rejects (HTTP 4xx other than 408/429 — e.g. a bad API key, an unknown vendor/organization, or a model the organization has no access to) is not retried: `on_fatal_error` is called immediately with a `HandshakeRejectedError` whose `.status` and `.model` describe the rejection and whose message says what to check.

A handshake answered with HTTP 429 (all concurrent sessions for the organization are in use) raises `ConcurrencyLimitError`, an `aiohttp.ClientError` subclass: it is retried up to `max_retries` times like any other connection failure, then delivered to `on_fatal_error`.

#### Playback ducking

While the server judges whether the caller is talking over the bot, it sends `on_playback_duck(True)`, and `on_playback_duck(False)` once playback can return to full volume. Some models send these, others never do. An integration that plays the bot's audio lowers it while ducked:

- `PlaybackDucker` attenuates audio by 15 dB while ducked, ramping every gain change over 30 ms. `process(pcm, sample_rate, channels)` applies the gain to signed 16-bit PCM and returns it unchanged at full volume.
- `PacedPlayout` holds one response's audio and releases it at the pace it plays, 100 ms ahead of playback, in frames of at most 20 ms. The ducker is applied as each frame is released, so a duck also lowers audio the server sent ahead of time. Use it when your audio framework buffers everything it is given: a gain applied when the audio is handed over would miss the audio already buffered.

```python
ducker = PlaybackDucker()
playout = PacedPlayout(ducker)

# in the listener
async def on_playback_duck(self, ducked: bool) -> None:
    ducker.set_ducked(ducked)

async def on_audio_chunk(self, pcm_bytes, sample_rate, channels, transcript, turn_id=None):
    playout.push(pcm_bytes, sample_rate, channels)

async def on_playback_buffer_clear(self) -> None:
    playout.clear()  # drops unreleased audio and ends the playout
    ducker.reset()

# when the response is over: playout.end()

# the player
async for frame in playout:
    play(frame.data, frame.sample_rate, frame.channels)
```

Gain returns to full volume when the server lifts the duck or `ducker.reset()` is called. Clearing a playout leaves the ducker as it is.

---

## API Reference

### `DeepslateSession.create()`

Factory that creates a session together with its own `BaseDeepslateClient`. The session owns the client and closes it when `close()` is called.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `options` | `DeepslateOptions` | required | API credentials and settings |
| `vad_config` | `VadConfig \| None` | `None` | VAD settings (uses defaults if omitted) |
| `tts_config` | `ElevenLabsTtsConfig \| HostedTtsConfig \| None` | `None` | Enables server-side TTS audio output |
| `user_agent` | `str` | `build_user_agent()` | HTTP `User-Agent` header sent on connect |
| `http_session` | `aiohttp.ClientSession \| None` | `None` | Shared aiohttp session (not closed by the session) |
| `listener` | `DeepslateSessionListener \| None` | `None` | Receives all session events; defaults to a no-op base instance |

### `DeepslateSession` — send methods

| Method | Description |
|---|---|
| `await session.send_audio(pcm, sr, ch)` | Send PCM audio; auto-initializes and auto-reconfigures on format change |
| `await session.send_text(text, trigger=IMMEDIATE)` | Send a text `UserInput` |
| `await session.initialize(sr=24000, ch=1)` | Explicitly initialize (for text-only sessions) |
| `await session.trigger_inference(instructions=None)` | Manually trigger a model reply |
| `await session.send_tool_response(call_id, result)` | Return a tool result to the server |
| `await session.update_tools(tools)` | Sync tool definitions (persisted across reconnects) |
| `await session.reconfigure(system_prompt=None, temperature=None)` | Live-update inference settings |
| `await session.send_direct_speech(text, include_in_history=True, uninterruptable=False)` | Speak text directly via TTS, bypassing the LLM |
| `await session.export_chat_history(await_pending=False, exclude_audio=False)` | Request a history export; returns `list[ChatMessageDict]` and is also delivered via `on_chat_history`. Set `exclude_audio=True` to omit audio blobs (transcripts only) |
| `await session.send_conversation_query(query_id, prompt, instructions)` | Side-channel inference; at least one of `prompt`/`instructions` required; result via `on_conversation_query_result` |
| `await session.report_playback_position(bytes_played)` | Report audio playback position for server-side truncation |

### `DeepslateSessionListener`

Subclass this and override only the methods you need. All methods are `async` and default to no-ops.

| Method | Signature | Called when |
|---|---|---|
| `on_session_initialized` | `()` | Session is fully initialized and ready to accept messages |
| `on_text_fragment` | `(text: str)` | Model streams a text token |
| `on_audio_chunk` | `(pcm_bytes: bytes, sample_rate: int, channels: int, transcript: str \| None)` | Model streams a TTS audio chunk |
| `on_tool_call` | `(call_id: str, name: str, params: dict)` | Model requests a tool invocation |
| `on_response_begin` | `()` | Model response starts |
| `on_response_end` | `()` | Model response ends |
| `on_user_transcription` | `(text: str, language: str \| None, turn_id: int)` | User speech transcription result arrives |
| `on_playback_buffer_clear` | `()` | Server cleared its audio playback buffer |
| `on_playback_duck` | `(ducked: bool)` | Server asks to lower (`True`) or restore (`False`) the bot's playback volume while it judges whether the caller is talking over the bot |
| `on_chat_history` | `(messages: list[ChatMessageDict])` | Chat history export received |
| `on_conversation_query_result` | `(query_id: str, text: str)` | Side-channel query result received |
| `on_error` | `(category: str, message: str, trace_id: str \| None)` | Server sent an error notification |
| `on_fatal_error` | `(e: Exception)` | All reconnect retries exhausted, or the handshake was rejected (`HandshakeRejectedError`) |

### `DeepslateOptions`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `vendor_id` | `str` | env: `DEEPSLATE_VENDOR_ID` | Deepslate vendor ID |
| `organization_id` | `str` | env: `DEEPSLATE_ORGANIZATION_ID` | Deepslate organization ID |
| `api_key` | `str` | env: `DEEPSLATE_API_KEY` | Deepslate API key |
| `model` | `DeepslateModel \| str \| None` | env: `DEEPSLATE_MODEL`, else `None` (platform default) | Realtime model |
| `base_url` | `str` | `"https://app.deepslate.eu"` | Base URL for Deepslate API |
| `system_prompt` | `str` | `"You are a helpful assistant."` | Default system prompt |
| `temperature` | `float` | `0.3` | Sampling temperature (0.0–2.0) |
| `ws_url` | `str \| None` | `None` | Direct WebSocket URL (overrides `base_url`; for local dev) |
| `max_retries` | `int` | `3` | Maximum reconnection attempts before giving up |
| `experiments` | `Mapping[str, Any] \| None` | `None` | Server-side experiments to enable |

### `VadConfig`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `confidence_threshold` | `float` | `0.4` | Minimum confidence to classify audio as speech (0–1) |
| `min_volume` | `float` | `0.0` | Minimum volume to classify audio as speech (0–1) |
| `start_duration_ms` | `int` | `150` | Duration of speech required to trigger start event |
| `stop_duration_ms` | `int` | `390` | Duration of silence required to trigger stop event |
| `backbuffer_duration_ms` | `int` | `1000` | Audio buffer captured before speech detection triggers |

---

## Versioning

The public API is everything exported from `deepslate.core`. A breaking change to it bumps the minor version, for example 0.1.x to 0.2.0. Patch releases stay compatible, so integrations can depend on a range such as `deepslate-core>=0.1.24,<0.2`. Experiments are excluded, see [Experiments](#experiments).

---

## Documentation

- [Deepslate Documentation](https://docs.deepslate.eu/)
- [API Reference](https://docs.deepslate.eu/api-reference/)

---

## License

Apache License 2.0 — see [LICENSE](../../LICENSE) for details.