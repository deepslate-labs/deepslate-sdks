# Copyright 2026 Deepslate
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import time
from typing import Any, Dict, List, Optional, Set

from loguru import logger

from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesUpdateFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    StartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams, LLMService

from deepslate.core import (
    ChatMessageDict,
    DeepslateOptions,
    DeepslateSession,
    DeepslateSessionListener,
    ElevenLabsTtsConfig,
    HostedTtsConfig,
    HostedVoiceCloneConfig,
    FunctionToolDict,
    PacedPlayout,
    PlaybackDucker,
    TriggerMode,
    VadConfig,
    build_user_agent,
)
from .frames import (
    DeepslateContextTruncatedFrame,
    DeepslateExportChatHistoryFrame,
    DeepslateChatHistoryFrame,
    DeepslateDirectSpeechFrame,
    DeepslateSessionInitializedFrame,
    DeepslateUserTranscriptionFrame,
    DeepslateModelTranscriptionFrame,
    DeepslateTurnSnapshotFrame,
    DeepslateConversationQueryFrame,
    DeepslateConversationQueryResultFrame,
    DeepslateVadStateEventFrame,
)


class DeepslateRealtimeLLMService(LLMService, DeepslateSessionListener):
    """Pipecat service for Deepslate's end-to-end Speech-to-Speech Realtime API."""

    def __init__(
        self,
        options: DeepslateOptions,
        vad_config: Optional[VadConfig] = None,
        tts_config: Optional[ElevenLabsTtsConfig | HostedTtsConfig | HostedVoiceCloneConfig] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._opts = options
        self._vad_config = vad_config or VadConfig()
        self._tts_config = tts_config

        self._session: Optional[DeepslateSession] = None
        self._tools: List[FunctionToolDict] = []
        self._open_turns: Set[int] = set()
        self._audio_sent: Dict[int, int] = {}
        self._audio_played: Dict[int, int] = {}
        self._deferred_end: Optional[int] = None
        self._tool_called = False
        self._ducker = PlaybackDucker()
        # The playout of the current stretch of speech, open until the speech stops
        self._playout: PacedPlayout | None = None
        self._playout_tasks: list[asyncio.Task[None]] = []
        self._tts_started = False

    async def start(self, frame: StartFrame):
        """Starts the Pipecat service and opens the Deepslate connection."""
        await super().start(frame)
        self._session = DeepslateSession.create(
            self._opts,
            vad_config=self._vad_config,
            tts_config=self._tts_config,
            user_agent=build_user_agent("deepslate-pipecat", "pipecat-ai"),
            listener=self,
        )
        self._session.start()

    async def stop(self, frame: EndFrame):
        """Stops the Pipecat service once the received audio is pushed."""
        await self._disconnect()
        await self._stop_speaking()
        if self._playout_tasks:
            await asyncio.wait(list(self._playout_tasks))
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Cancels the Pipecat service immediately."""
        await self._disconnect()
        await self._drop_playout()
        await super().cancel(frame)

    async def _disconnect(self):
        if self._session is not None:
            await self._session.close()  # also closes the owned client
            self._session = None

    async def process_frame(self, frame: Frame, direction: Any):
        """Handle incoming frames from the Pipecat pipeline."""
        await super().process_frame(frame, direction)

        if isinstance(frame, AudioRawFrame):
            if self._session is not None:
                await self._session.send_audio(
                    frame.audio, frame.sample_rate, frame.num_channels
                )

        elif isinstance(frame, TextFrame):
            if self._session is not None:
                await self._session.send_text(frame.text)

        elif isinstance(frame, FunctionCallResultFrame):
            if self._session is not None:
                await self._session.send_tool_response(frame.tool_call_id, frame.result)

        elif isinstance(frame, LLMSetToolsFrame):
            # Normalise ToolsSchema (pipecat >=0.0.104) to list[FunctionToolDict].
            if isinstance(frame.tools, ToolsSchema):
                self._tools = [
                    {"type": "function", "function": schema.to_default_dict()}
                    for schema in frame.tools.standard_tools
                ]
            else:
                self._tools = frame.tools
            if self._session is not None:
                await self._session.update_tools(self._tools)

        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)

        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_messages_update(frame)

        elif isinstance(frame, LLMUpdateSettingsFrame):
            await self._handle_update_settings(frame)

        elif isinstance(frame, DeepslateExportChatHistoryFrame):
            if self._session is not None:
                await self._session.export_chat_history(
                    frame.await_pending, frame.exclude_audio
                )

        elif isinstance(frame, DeepslateDirectSpeechFrame):
            if self._session is not None:
                await self._session.send_direct_speech(
                    frame.text, frame.include_in_history, frame.uninterruptable
                )

        elif isinstance(frame, DeepslateConversationQueryFrame):
            if self._session is not None:
                # Pipecat result frames don't require correlation by ID; pass
                # an empty string — on_conversation_query_result ignores it.
                await self._session.send_conversation_query(
                    "", frame.prompt, frame.instructions
                )

        else:
            await self.push_frame(frame, direction)

    async def on_session_initialized(self) -> None:
        await self.push_frame(DeepslateSessionInitializedFrame())

    async def on_connecting(self) -> None:
        self._tool_called = False
        self._ducker.reset()
        await self._stop_speaking()
        await self._push_deferred_end()
        for _ in self._open_turns:
            await self._push_response_end()
        self._open_turns.clear()
        self._audio_sent.clear()
        self._audio_played.clear()

    async def on_response_begin(self, turn_id: int = 0) -> None:
        if self._tts_config is not None:
            self._open_turns.add(turn_id)
        await self.push_frame(LLMFullResponseStartFrame())

    async def on_response_end(self, turn_id: int = 0) -> None:
        # A tool turn's answer follows right away, so the speech goes on into it.
        if self._tool_called:
            self._tool_called = False
        else:
            await self._stop_speaking()
        if self._tts_config is None:
            await self.push_frame(LLMFullResponseEndFrame())

    async def on_text_fragment(
        self, text: str, turn_id: Optional[int] = None
    ) -> None:
        frame = LLMTextFrame(text)
        if self._tts_config is not None:
            frame.append_to_context = False
        await self.push_frame(frame)

    async def on_audio_chunk(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        transcript: Optional[str],
        turn_id: Optional[int] = None,
    ) -> None:
        if turn_id in self._open_turns:
            sent = self._audio_sent.get(turn_id, 0)
            self._audio_sent[turn_id] = sent + len(pcm_bytes)
        if self._playout is None:
            self._playout = PacedPlayout(self._ducker)
            previous = self._playout_tasks[-1] if self._playout_tasks else None
            task = asyncio.create_task(self._play(self._playout, previous))
            self._playout_tasks.append(task)
            task.add_done_callback(self._playout_tasks.remove)
        self._playout.push(pcm_bytes, sample_rate, channels)

    async def on_playback_duck(self, ducked: bool) -> None:
        self._ducker.set_ducked(ducked)

    async def _play(self, playout: PacedPlayout, previous: asyncio.Task[None] | None) -> None:
        """Pushes one stretch of speech once the previous one is pushed."""
        if previous is not None:
            await asyncio.wait([previous])
        async for frame in playout:
            if not self._tts_started:
                self._tts_started = True
                await self.push_frame(TTSStartedFrame(append_to_context=False))
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=frame.data,
                    sample_rate=frame.sample_rate,
                    num_channels=frame.channels,
                )
            )
        await self._push_tts_stopped()

    async def on_model_speech_progress(
        self,
        turn_id: int,
        text: str,
        audio_bytes_played: int,
        exact: bool,
    ) -> None:
        if self._deferred_end not in (None, turn_id):
            await self._push_deferred_end()
        if turn_id in self._open_turns:
            self._audio_played[turn_id] = audio_bytes_played
        if not text:
            return
        frame = DeepslateModelTranscriptionFrame(
            text=text,
            turn_id=turn_id,
            audio_bytes_played=audio_bytes_played,
            exact=exact,
        )
        frame.pts = self.get_clock().get_time()
        await self.push_frame(frame)

    async def on_turn_snapshot(
        self, message: ChatMessageDict, is_final: bool
    ) -> None:
        await self.push_frame(
            DeepslateTurnSnapshotFrame(message=message, is_final=is_final)
        )
        turn_id = message.get("turn_id")
        if not is_final or turn_id not in self._open_turns:
            return
        self._open_turns.discard(turn_id)
        sent = self._audio_sent.pop(turn_id, 0)
        played = self._audio_played.pop(turn_id, 0)
        await self._push_deferred_end()
        if played < sent and message.get("delivery_status") != "DELIVERY_INTERRUPTED":
            # Finalized early because the next response started while this
            # turn's audio still plays; it stays open until that response is audible.
            self._deferred_end = turn_id
        else:
            await self._push_response_end()

    async def _stop_speaking(self) -> None:
        """Ends the current stretch of speech once its received audio is pushed."""
        if self._playout is not None:
            self._playout.end()
            self._playout = None

    async def _drop_playout(self) -> None:
        """Drops all audio not pushed yet."""
        if self._playout is not None:
            self._playout.clear()
            self._playout = None
        tasks = list(self._playout_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks)
        self._ducker.reset()

    async def _push_tts_stopped(self) -> None:
        if self._tts_started:
            self._tts_started = False
            await self.push_frame(TTSStoppedFrame())

    async def _push_deferred_end(self) -> None:
        if self._deferred_end is not None:
            self._deferred_end = None
            await self._push_response_end()

    async def _push_response_end(self) -> None:
        frame = LLMFullResponseEndFrame()
        frame.pts = self.get_clock().get_time()
        await self.push_frame(frame)

    async def on_tool_call(
        self,
        call_id: str,
        name: str,
        params: dict,
        turn_id: Optional[int] = None,
    ) -> None:
        self._tool_called = True
        asyncio.create_task(self._dispatch_function_call(call_id, name, params))

    async def on_error(
        self, category: str, message: str, trace_id: Optional[str]
    ) -> None:
        trace_suffix = f" (trace_id={trace_id})" if trace_id else ""
        await self.push_frame(
            ErrorFrame(f"[Deepslate] {category}: {message}{trace_suffix}")
        )

    async def on_user_transcription(
        self, text: str, language: Optional[str], turn_id: int
    ) -> None:
        await self.push_frame(
            DeepslateUserTranscriptionFrame(
                text=text,
                user_id="user",
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                language=language,
            )
        )

    async def on_playback_buffer_clear(self) -> None:
        await self._drop_playout()
        await self.push_frame(InterruptionFrame())
        await self._push_tts_stopped()
        await self._push_deferred_end()

    async def on_chat_history(self, messages) -> None:
        await self.push_frame(DeepslateChatHistoryFrame(messages=messages))

    async def on_conversation_query_result(self, query_id: str, text: str) -> None:
        await self.push_frame(DeepslateConversationQueryResultFrame(text=text))

    async def on_vad_state_event(
        self,
        from_state: str,
        to_state: str,
        session_time_ms: int,
        packet_id: int,
    ) -> None:
        await self.push_frame(
            DeepslateVadStateEventFrame(
                from_state=from_state,
                to_state=to_state,
                session_time_ms=session_time_ms,
                packet_id=packet_id,
            )
        )

    async def on_context_truncated(
        self,
        truncated_turn_ids: list[int],
        response_turn_id: int,
    ) -> None:
        await self.push_frame(
            DeepslateContextTruncatedFrame(
                truncated_turn_ids=truncated_turn_ids,
                response_turn_id=response_turn_id,
            )
        )

    async def on_fatal_error(self, e: Exception) -> None:
        await self.push_frame(ErrorFrame(f"Connection failed: {e}"))

    async def _handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Inject messages into the active session."""
        if self._session is None:
            return

        system_parts: List[str] = []

        for message in frame.messages:
            role = message.get("role", "")
            content = message.get("content", "")

            if isinstance(content, list):
                text_parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                content = " ".join(text_parts)

            if not content:
                continue

            if role == "user":
                await self._session.send_text(content, trigger=TriggerMode.NO_TRIGGER)
            elif role == "system":
                system_parts.append(content)
            else:
                logger.warning(
                    f"LLMMessagesAppendFrame: role '{role}' cannot be injected into "
                    "Deepslate session — only 'user' and 'system' roles are supported."
                )

        if frame.run_llm:
            extra = " ".join(system_parts) if system_parts else None
            await self._session.trigger_inference(instructions=extra)

    async def _handle_messages_update(self, frame: LLMMessagesUpdateFrame):
        """Re-sync tools and optionally trigger inference."""
        if self._session is None:
            return
        await self._session.update_tools(self._tools)
        if frame.run_llm:
            await self._session.trigger_inference()

    async def _handle_update_settings(self, frame: LLMUpdateSettingsFrame):
        """Apply runtime changes to system_prompt and/or temperature."""
        new_prompt = frame.settings.get("system_prompt")
        new_temp = frame.settings.get("temperature")
        if new_prompt is not None:
            self._opts.system_prompt = new_prompt
        if new_temp is not None:
            self._opts.temperature = new_temp
        if self._session is not None:
            await self._session.reconfigure(
                system_prompt=new_prompt,
                temperature=new_temp,
            )

    async def _dispatch_function_call(
        self, call_id: str, function_name: str, args: dict
    ):
        """Look up a registered function handler and execute it."""
        item = self._functions.get(function_name) or self._functions.get(None)
        if not item:
            logger.warning(
                f"Received tool call for unregistered function: '{function_name}'"
            )
            return

        answered = False

        async def result_callback(result, *, properties=None):
            nonlocal answered
            if properties is not None and not properties.is_final:
                logger.warning(
                    f"Dropping intermediate result for '{function_name}': "
                    "realtime tool calls take only the final result"
                )
                return
            if answered:
                logger.warning(
                    f"Dropping result for '{function_name}': the call was already answered"
                )
                return

            if self._session is not None:
                await self._session.send_tool_response(call_id, result)
            answered = True

        try:
            await item.handler(
                FunctionCallParams(
                    function_name=function_name,
                    tool_call_id=call_id,
                    arguments=args,
                    llm=self,
                    context=None,
                    result_callback=result_callback,
                    pipeline_worker=self.pipeline_worker,
                    app_resources=self.pipeline_worker.app_resources,
                    worker_runner=self.pipeline_worker.worker_runner,
                )
            )
        except Exception as e:
            logger.error(f"Error executing function '{function_name}': {e}")
            # The server waits for a response to every tool call
            if not answered:
                await result_callback(
                    f"The function `{function_name}` failed and returned no result."
                )
