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

"""Wire tests that drive ``DeepslateSession`` against a fake WebSocket."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp

from deepslate.core import (
    DeepslateOptions,
    DeepslateSession,
    DeepslateSessionListener,
)
from deepslate.core.proto import realtime_pb2 as proto


class _FakeWs:
    def __init__(self) -> None:
        self.sent: list[proto.ServiceBoundMessage] = []
        self.close_code = 1000
        self._inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    async def send_bytes(self, data: bytes) -> None:
        msg = proto.ServiceBoundMessage()
        msg.ParseFromString(data)
        self.sent.append(msg)

    async def receive(self) -> aiohttp.WSMessage:
        return await self._inbox.get()

    async def close(self) -> None:
        pass

    def push(self, msg: proto.ClientBoundMessage) -> None:
        self._inbox.put_nowait(
            aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, msg.SerializeToString(), None)
        )

    def payloads(self, kind: str) -> list:
        return [getattr(m, kind) for m in self.sent if m.WhichOneof("payload") == kind]


class _Listener(DeepslateSessionListener):
    def __init__(self) -> None:
        self.query_results: list[tuple[str, str]] = []

    async def on_conversation_query_result(self, query_id: str, text: str) -> None:
        self.query_results.append((query_id, text))


def _session(listener: DeepslateSessionListener | None = None) -> DeepslateSession:
    opts = DeepslateOptions(vendor_id="v", organization_id="o", api_key="k")
    client = SimpleNamespace(user_agent="test")  # _run_ws only logs the user agent
    return DeepslateSession(client=client, options=opts, listener=listener)  # type: ignore[arg-type]


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def _connect(session: DeepslateSession) -> tuple[_FakeWs, asyncio.Task]:
    """Run one connection on a fake socket and complete the handshake."""
    await session._on_connecting()
    return await _open(session)


async def _open(session: DeepslateSession) -> tuple[_FakeWs, asyncio.Task]:
    """Open the socket of a connection attempt and complete the handshake."""
    ws = _FakeWs()
    task = asyncio.create_task(session._run_ws(ws))  # type: ignore[arg-type]
    await _settle()
    ws.push(proto.ClientBoundMessage(session_ready=proto.SessionReady()))
    await _settle()
    return ws, task


async def _disconnect(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_text_sent_before_first_connect_reaches_server_with_its_packet_id():
    async def main():
        session = _session()
        await session.send_audio(b"\0\0" * 160, 16000, 1)
        text_id = await session.send_text("Where is my order?")
        ws, task = await _connect(session)
        await session.send_audio(b"\0\0" * 160, 24000, 1)
        await _settle()
        await _disconnect(task)
        return ws, text_id

    ws, text_id = asyncio.run(main())
    assert ws.sent[0].WhichOneof("payload") == "initialize_session_request"
    inputs = ws.payloads("user_input")
    assert [i.WhichOneof("input") for i in inputs] == ["text_data", "audio_data"]
    assert inputs[0].text_data.data == "Where is my order?"
    assert inputs[0].packet_id == text_id
    assert inputs[1].packet_id > text_id


def test_query_sent_before_first_connect_resolves_with_its_id():
    async def main():
        listener = _Listener()
        session = _session(listener)
        await session.send_conversation_query("q1", prompt="Summarize")
        ws, task = await _connect(session)
        ws.push(
            proto.ClientBoundMessage(
                conversation_query_result=proto.ConversationQueryResult(text="summary")
            )
        )
        await _settle()
        await _disconnect(task)
        return listener

    listener = asyncio.run(main())
    assert listener.query_results == [("q1", "summary")]


def test_clearing_tools_on_initialized_session_sends_empty_update():
    tool = {"type": "function", "function": {"name": "lookup_order", "parameters": {}}}

    async def main():
        session = _session()
        await session.update_tools([tool])
        await session.trigger_inference()
        ws, task = await _connect(session)
        await session.update_tools([])
        await _settle()
        await _disconnect(task)
        return ws

    ws = asyncio.run(main())
    updates = ws.payloads("update_tool_definitions_request")
    assert [len(u.tool_definitions) for u in updates] == [1, 0]


def test_query_sent_during_reconnect_handshake_resolves():
    async def main():
        listener = _Listener()
        session = _session(listener)
        _, task = await _connect(session)
        await _disconnect(task)
        await session._on_connecting()
        await session.send_conversation_query("q1", prompt="Summarize")
        ws, task = await _open(session)
        ws.push(
            proto.ClientBoundMessage(
                conversation_query_result=proto.ConversationQueryResult(text="summary")
            )
        )
        await _settle()
        await _disconnect(task)
        return ws, listener

    ws, listener = asyncio.run(main())
    assert len(ws.payloads("conversation_query")) == 1
    assert listener.query_results == [("q1", "summary")]


def test_tool_responses_and_playback_reports_are_dropped_during_reconnect():
    async def main():
        session = _session()
        _, task = await _connect(session)
        await _disconnect(task)
        await session._on_connecting()
        await session.send_tool_response("call_1", "done")
        await session.report_playback_position(bytes_played=480, turn_id=1)
        ws, task = await _open(session)
        await session.send_text("Hello")
        await _settle()
        await _disconnect(task)
        return ws

    ws = asyncio.run(main())
    assert ws.payloads("tool_call_response") == []
    assert ws.payloads("playback_position_report") == []
    assert [i.text_data.data for i in ws.payloads("user_input")] == ["Hello"]
