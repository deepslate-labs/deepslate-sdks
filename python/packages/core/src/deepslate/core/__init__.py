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

import importlib.metadata

try:
    __version__ = importlib.metadata.version("deepslate-core")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"

from .client import BaseDeepslateClient, ConcurrencyLimitError, HandshakeRejectedError
from .session import DeepslateSession
from ._user_agent import build_user_agent
from .options import (
    DeepslateModel,
    DeepslateOptions,
    ElevenLabsLocation,
    ElevenLabsTtsConfig,
    ElevenLabsVoiceSettingsConfig,
    HostedTtsConfig,
    HostedTtsMode,
    HostedVoiceCloneConfig,
    VadConfig,
)
from .playout import PacedPlayout, PcmFrame, PlaybackDucker
from ._types import (
    ChatMessageDict,
    ContentBlockDict,
    DeepslateSessionListener,
    FunctionDefinitionDict,
    FunctionToolDict,
    InputAudioContentDict,
    InstructionsContentDict,
    TextContentDict,
    ThoughtsContentDict,
    ToolCallContentDict,
    ToolResultContentDict,
    TriggerMode,
    TtsAudioDict,
)

__all__ = [
    "__version__",
    "BaseDeepslateClient",
    "ConcurrencyLimitError",
    "HandshakeRejectedError",
    "DeepslateSession",
    "build_user_agent",
    "DeepslateSessionListener",
    "TriggerMode",
    "ChatMessageDict",
    "ContentBlockDict",
    "FunctionDefinitionDict",
    "FunctionToolDict",
    "DeepslateModel",
    "DeepslateOptions",
    "ElevenLabsLocation",
    "ElevenLabsTtsConfig",
    "ElevenLabsVoiceSettingsConfig",
    "HostedTtsConfig",
    "HostedTtsMode",
    "HostedVoiceCloneConfig",
    "InputAudioContentDict",
    "InstructionsContentDict",
    "PacedPlayout",
    "PcmFrame",
    "PlaybackDucker",
    "TextContentDict",
    "ThoughtsContentDict",
    "ToolCallContentDict",
    "ToolResultContentDict",
    "TtsAudioDict",
    "VadConfig",
]
