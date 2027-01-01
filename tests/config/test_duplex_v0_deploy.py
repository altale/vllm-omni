# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Validate the RightNowAI/duplex-v0 full-duplex deploy profile and opt-in pipeline contract."""

from __future__ import annotations

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine.duplex.plugin import load_duplex_plugin
from vllm_omni.model_executor.models.duplex_v0.pipeline import DUPLEX_V0_PIPELINE
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Plugin
from vllm_omni.model_executor.models.step_audio2.pipeline import STEP_AUDIO2_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_duplex_v0_deploy_profile() -> None:
    # Base Step-Audio2 pipeline (shared with Step-Audio-2-mini) must remain turn-based with no duplex_plugin.
    assert STEP_AUDIO2_PIPELINE.duplex_plugin is None
    assert all(not stage.supports_duplex_mrv2 for stage in STEP_AUDIO2_PIPELINE.stages)

    # Opt-in duplex_v0 pipeline is registered by name only (no hf_architectures auto-detection).
    assert OMNI_PIPELINES["duplex_v0"] is DUPLEX_V0_PIPELINE
    assert DUPLEX_V0_PIPELINE.hf_architectures == ()
    assert DUPLEX_V0_PIPELINE.duplex_plugin == "vllm_omni.model_executor.models.duplex_v0.plugin.DuplexV0Plugin"
    assert all(stage.supports_duplex_mrv2 for stage in DUPLEX_V0_PIPELINE.stages)

    config = load_deploy_config(get_deploy_config_path("duplex_v0.yaml"))
    assert config.pipeline == "duplex_v0"
    assert config.session_mode == "duplex"
    assert config.async_chunk is True

    stages = merge_pipeline_deploy(DUPLEX_V0_PIPELINE, config)
    assert len(stages) == 2
    assert stages[0].yaml_engine_args["max_num_seqs"] == 4
    assert stages[0].yaml_engine_args["max_model_len"] == 16384
    assert stages[0].yaml_engine_args["enable_prefix_caching"] is True
    assert stages[0].yaml_engine_args["limit_mm_per_prompt"] == {"audio": 5}
    assert stages[1].yaml_engine_args["max_num_seqs"] == 1
    assert stages[1].yaml_engine_args["hf_overrides"]["token2wav_repo"] == "stepfun-ai/Step-Audio-2-mini"

    plugin = load_duplex_plugin(DUPLEX_V0_PIPELINE.duplex_plugin, lambda *args: "AAAA")
    assert isinstance(plugin, DuplexV0Plugin)
    plugin.configure_pipeline(DUPLEX_V0_PIPELINE)
    plugin.configure_server(config.duplex_session)
    assert plugin.options.endpointing == "judge"
    assert plugin.options.think_first is True
    assert plugin.options.lead_in is True
    assert plugin.options.judge_prompt == "v1"
    assert plugin.options.keep_interrupted is False
