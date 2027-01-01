# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in full-duplex pipeline topology for ``RightNowAI/duplex-v0`` (base model: Step-Audio R1.1).

Selected explicitly via ``pipeline: duplex_v0`` in ``vllm_omni/deploy/duplex_v0.yaml``.
Checkpoint auto-detection stays on ``STEP_AUDIO2_PIPELINE`` so Step-Audio-2-mini and
turn-based Step-Audio R1.1 deployments are completely unaffected.
"""

from __future__ import annotations

from dataclasses import replace

from vllm_omni.model_executor.models.step_audio2.pipeline import STEP_AUDIO2_PIPELINE

DUPLEX_V0_PIPELINE = replace(
    STEP_AUDIO2_PIPELINE,
    model_type="duplex_v0",
    hf_architectures=(),
    duplex_plugin="vllm_omni.model_executor.models.duplex_v0.plugin.DuplexV0Plugin",
    default_deploy_config_name="duplex_v0.yaml",
    stages=tuple(replace(stage, supports_duplex_mrv2=True) for stage in STEP_AUDIO2_PIPELINE.stages),
)

__all__ = ["DUPLEX_V0_PIPELINE"]
