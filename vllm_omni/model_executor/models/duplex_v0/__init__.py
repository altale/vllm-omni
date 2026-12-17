# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""RightNowAI/duplex-v0 causal streaming audio encoder, turn controller, and duplex plugin."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from vllm_omni.model_executor.models.duplex_v0.checkpoint import (
    DUPLEX_V0_REPO_ID,
    DUPLEX_V0_REVISION,
    AudioEncoderConfig,
    DuplexV0ControllerUnavailableError,
    ResolvedDuplexV0Artifacts,
    TurnControllerConfig,
    load_audio_encoder,
    load_turn_controller,
    read_duplex_v0_checkpoint,
    resolve_duplex_v0_artifacts,
)
from vllm_omni.model_executor.models.duplex_v0.runtime import (
    DuplexV0ControllerBackend,
    DuplexV0ControllerProvider,
    DuplexV0SessionState,
    TurnPrediction,
    pcm16_frame_to_float32,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import (
    ENCODER_OUT_DIM,
    FRAME_MS,
    FRAME_PCM16_BYTES,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TURN_LABELS,
    DuplexV0AudioEncoder,
    DuplexV0TurnController,
    TurnAction,
)

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
    from vllm_omni.model_executor.models.duplex_v0.detector import (
        AssistantAudioAligner,
        DuplexV0DetectorConfig,
        DuplexV0TurnDetector,
        EndpointingMode,
    )
    from vllm_omni.model_executor.models.duplex_v0.orchestrator import DuplexV0TurnOrchestrator
    from vllm_omni.model_executor.models.duplex_v0.plugin import (
        DuplexV0Options,
        DuplexV0PcmBuffer,
        DuplexV0Plugin,
        DuplexV0PluginSessionState,
    )

# Lazy exports for engine-side duplex symbols so importing ``duplex_v0.pipeline``
# from ``pipeline_registry`` never pulls ``vllm_omni.engine.duplex`` into turn-based stacks.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AssistantAudioAligner": ("vllm_omni.model_executor.models.duplex_v0.detector", "AssistantAudioAligner"),
    "DuplexV0DataPlane": ("vllm_omni.model_executor.models.duplex_v0.data_plane", "DuplexV0DataPlane"),
    "DuplexV0DetectorConfig": ("vllm_omni.model_executor.models.duplex_v0.detector", "DuplexV0DetectorConfig"),
    "DuplexV0Options": ("vllm_omni.model_executor.models.duplex_v0.plugin", "DuplexV0Options"),
    "DuplexV0PcmBuffer": ("vllm_omni.model_executor.models.duplex_v0.plugin", "DuplexV0PcmBuffer"),
    "DuplexV0Plugin": ("vllm_omni.model_executor.models.duplex_v0.plugin", "DuplexV0Plugin"),
    "DuplexV0PluginSessionState": ("vllm_omni.model_executor.models.duplex_v0.plugin", "DuplexV0PluginSessionState"),
    "DuplexV0TurnDetector": ("vllm_omni.model_executor.models.duplex_v0.detector", "DuplexV0TurnDetector"),
    "DuplexV0TurnOrchestrator": ("vllm_omni.model_executor.models.duplex_v0.orchestrator", "DuplexV0TurnOrchestrator"),
    "EndpointingMode": ("vllm_omni.model_executor.models.duplex_v0.detector", "EndpointingMode"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "AssistantAudioAligner",
    "AudioEncoderConfig",
    "DUPLEX_V0_REPO_ID",
    "DUPLEX_V0_REVISION",
    "DuplexV0AudioEncoder",
    "DuplexV0ControllerBackend",
    "DuplexV0ControllerProvider",
    "DuplexV0ControllerUnavailableError",
    "DuplexV0DataPlane",
    "DuplexV0DetectorConfig",
    "DuplexV0Options",
    "DuplexV0PcmBuffer",
    "DuplexV0Plugin",
    "DuplexV0PluginSessionState",
    "DuplexV0SessionState",
    "DuplexV0TurnController",
    "DuplexV0TurnDetector",
    "DuplexV0TurnOrchestrator",
    "ENCODER_OUT_DIM",
    "EndpointingMode",
    "FRAME_MS",
    "FRAME_PCM16_BYTES",
    "FRAME_SAMPLES",
    "ResolvedDuplexV0Artifacts",
    "SAMPLE_RATE_HZ",
    "TURN_LABELS",
    "TurnAction",
    "TurnControllerConfig",
    "TurnPrediction",
    "load_audio_encoder",
    "load_turn_controller",
    "pcm16_frame_to_float32",
    "read_duplex_v0_checkpoint",
    "resolve_duplex_v0_artifacts",
]
