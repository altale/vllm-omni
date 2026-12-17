# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-CPU unit tests and core session / barge-in integration tests for DuplexV0Plugin."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.engine.duplex.test_session_runner import SESSION_ID, RecordingStagePort
from tests.model_executor.models.duplex_v0.helpers import (
    START_ACTIONS,
    drain_events,
    duplex_v0_session,
    emit_reply,
    encode_f32,
    finish_stage0,
    send_audio,
    silent,
    stage0_output,
    stage1_audio_output,
    turn_audio,
    voiced,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import AckPlayback, Commit, CreateItem, CreateResponse
from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.engine.duplex.session.owned_requests import submit_owned_request
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.duplex_v0 import (
    FRAME_SAMPLES,
    TurnAction,
)
from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
from vllm_omni.model_executor.models.duplex_v0.plugin import (
    DuplexV0Options,
    DuplexV0PcmBuffer,
    DuplexV0Plugin,
    _cap_audio_turns,
)
from vllm_omni.model_executor.models.duplex_v0.prompts import (
    build_judge_prompt,
    build_lead_in_prompt,
    build_spoken_prompt,
    build_think_prompt,
    parse_judge_verdict,
    render_step_audio_prompt,
)
from vllm_omni.model_executor.stage_input_processors.step_audio2 import thinker2token2wav_async_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# --------------------------------------------------------------------------- #
# Unit tests                                                                  #
# --------------------------------------------------------------------------- #


def test_step_audio_pcm_buffer_snapshot_and_prepend_cap() -> None:
    buf = DuplexV0PcmBuffer(max_bytes=32)
    chunk1 = np.arange(4, dtype="<f4").tobytes()  # 16 bytes
    chunk2 = np.arange(4, 8, dtype="<f4").tobytes()  # 16 bytes
    buf.prepare_append(
        {"audio": encode_f32(np.arange(4, dtype="<f4")), "format": "pcm_f32le", "sample_rate_hz": 16_000},
        operation_id="a1",
        chunk_period_ms=80,
        allow_emit=False,
    )
    snap, nbytes = buf.snapshot()
    assert snap is not None and nbytes == 16
    assert buf.pending_byte_count == 16

    # Clearing then appending chunk2 and prepending chunk1 restores chronological order within max_bytes.
    buf.clear()
    buf.prepare_append(
        {"audio": encode_f32(np.arange(4, 8, dtype="<f4")), "format": "pcm_f32le", "sample_rate_hz": 16_000},
        operation_id="a2",
        chunk_period_ms=80,
        allow_emit=False,
    )
    assert buf.pending_byte_count == 16
    assert buf.prepend(chunk1) == 16
    assert bytes(buf.buffer) == chunk1 + chunk2

    with pytest.raises(ValueError, match="video_frames"):
        buf.prepare_append(
            {"audio": "", "format": "pcm_f32le", "sample_rate_hz": 16_000, "video_frames": ["img"]},
            operation_id="v1",
            chunk_period_ms=80,
            allow_emit=False,
        )


def test_options_validation_rejects_unknown_keys() -> None:
    opts = DuplexV0Options.from_custom_options({"endpointing": "judge", "think_first": True})
    assert opts.endpointing == "judge" and opts.think_first is True
    with pytest.raises(DuplexRuntimeConfigError, match="Unknown"):
        DuplexV0Options.from_custom_options({"nonexistent_knob": 1})
    with pytest.raises(DuplexRuntimeConfigError, match="Invalid endpointing"):
        DuplexV0Options.from_custom_options({"endpointing": "bad"})
    for bad_key in ("judge_request_timeout_s", "temperature", "top_p", "repetition_penalty"):
        with pytest.raises(DuplexRuntimeConfigError, match="non-negative"):
            DuplexV0Options.from_custom_options({bad_key: -0.5})
    assert DuplexV0Options.from_custom_options({"vad_db": -50.0}).vad_db == -50.0


def test_prompts_and_judge_verdict_parsing() -> None:
    rendered = render_step_audio_prompt(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "audio"}]}],
        assistant_prefix="<tts_start>",
    )
    assert rendered == "<|BOT|>system\nsys<|EOT|><|BOT|>human\n<audio_patch><|EOT|><|BOT|>assistant\n<tts_start>"

    judge = build_judge_prompt(voiced(1), prompt_version="v2")
    assert judge["additional_information"] == {"skip_token2wav": [True]}
    assert "<think>\n\n</think>\n" in str(judge["prompt"])
    assert parse_judge_verdict("Yes.") is True
    assert parse_judge_verdict("no") is False
    assert parse_judge_verdict("maybe") is None

    user_msg = [{"role": "user", "content": [{"type": "audio"}]}]
    audios = [(voiced(1), 16_000)]
    think = build_think_prompt(user_msg, audios=audios)
    assert think["additional_information"] == {"skip_token2wav": [True]}
    assert str(think["prompt"]).endswith("<|BOT|>assistant\n<think>\n")

    spoken = build_spoken_prompt(user_msg, audios=audios, thought="2+2=4")
    assert "<think>\n2+2=4</think>\n<tts_start>" in str(spoken["prompt"])

    lead = build_lead_in_prompt(user_msg, audios=audios)
    assert "working it out" in str(lead["prompt"])


def test_prompt_history_keeps_audio_clips_within_the_deploy_limit() -> None:
    audio: dict[str, object] = {"role": "user", "content": [{"type": "audio"}]}
    messages: list[dict[str, object]] = [audio, {"role": "assistant", "content": "a1"}, audio, audio, audio]
    clips: list[tuple[object, int]] = [(i, 16_000) for i in range(4)]
    capped, capped_clips = _cap_audio_turns(messages, clips, max_audios=2)
    assert [c[0] for c in capped_clips] == [2, 3]
    assert capped == [audio, audio]
    assert capped[0]["role"] == "user"


def test_data_plane_filters_think_markup_and_empty_eof_sentinel() -> None:
    dp = DuplexV0DataPlane(lambda audio, sr, fmt, speed: "ENCODED")
    dp.begin_request("r1", starts_in_think=True)

    # Reasoning split across chunks with </think> spanning chunk boundary, followed by speech markup.
    assert list(dp.project({"data_plane_outputs": [stage0_output("r1", "step 1</thi", finished=False)]})) == []
    out2 = list(
        dp.project(
            {
                "data_plane_outputs": [
                    stage0_output("r1", "nk>\n<tts_start>Hello <audio_12>world<tts_end>", finished=False)
                ]
            }
        )
    )
    assert len(out2) == 1 and out2[0]["text"] == "Hello world"

    # Stage 1 real waveform emits audio + assistant_audio_pcm.
    wav = np.full(2400, 0.25, dtype=np.float32)
    a1 = list(dp.project({"data_plane_outputs": [stage1_audio_output("r1", wav, finished=False)]}))
    assert len(a1) == 1
    assert a1[0]["audio_data"] == "ENCODED"
    assert a1[0]["audio_duration_ms"] == pytest.approx(100.0)
    assert isinstance(a1[0]["assistant_audio_pcm"], np.ndarray)
    assert a1[0]["assistant_audio_pcm"].dtype == np.float32
    assert a1[0]["assistant_audio_pcm"].size == 2400
    assert a1[0]["text_requires_complete_audio"] is False

    # Stage 1 1-sample zero EOF sentinel emits end_of_turn with NO audio payload.
    eof = list(dp.project({"data_plane_outputs": [stage1_audio_output("r1", torch.zeros(1), finished=True)]}))
    assert len(eof) == 1
    assert eof[0]["audio_data"] == ""
    assert eof[0]["audio_duration_ms"] == 0
    assert eof[0]["end_of_turn"] is True
    assert eof[0]["audio_complete"] is True


@pytest.mark.parametrize(
    ("info_dict", "serialized", "expect_suppressed"),
    [
        ({"skip_token2wav": [True]}, False, True),
        ({"skip_token2wav": [True]}, True, True),
        ({"other": [1]}, True, False),
    ],
)
def test_skip_token2wav_guard_in_async_chunk(
    info_dict: dict[str, object], serialized: bool, expect_suppressed: bool
) -> None:
    info: object = serialize_additional_information(info_dict) if serialized else info_dict
    tm = SimpleNamespace(code_prompt_token_ids={"req-1": []})
    req = SimpleNamespace(
        external_req_id="req-1",
        prompt_token_ids=[1, 2, 3],
        all_token_ids=[1, 2, 3, 42],
        additional_information=info,
        is_finished=lambda: True,
    )
    result = thinker2token2wav_async_chunk(tm, None, req, is_finished=True)
    assert (result is None) is expect_suppressed


@pytest.mark.asyncio
async def test_controller_mode_fails_hard_at_server_start_when_weights_unavailable(tmp_path: Any) -> None:
    """endpointing='controller' refuses to start without the controller, instead of silently falling back."""
    plugin = DuplexV0Plugin(lambda audio, sr, fmt, speed: "", controller_backend=None)
    with pytest.raises(DuplexRuntimeConfigError, match="RightNowAI/duplex-v0") as excinfo:
        DuplexSessionManager(
            plugin=plugin,
            stage_port=RecordingStagePort(stage_count=2),
            output_sink=asyncio.Queue(),
            result_sink=asyncio.Queue(),
            runtime_config=DuplexSessionRuntimeConfig(
                model_custom_options={
                    "endpointing": "controller",
                    "controller_model_path": str(tmp_path / "does-not-exist"),
                },
            ),
            model_config=None,
        )
    assert "unexpected keyword argument" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_keep_interrupted_trims_only_mid_word_cut() -> None:
    """trim_interrupted_assistant_item_to_word_boundary trims mid-word cuts but keeps exact word boundaries."""
    cases = [
        ("resp-a", "alpha be", "alpha beta gamma", True, "alpha"),
        ("resp-b", "alpha beta", "alpha beta gamma", False, "alpha beta"),
        ("resp-c", "alpha don", "alpha don't go", True, "alpha"),
    ]
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 10,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False},
    ) as (harness, _):
        session = harness.runner.session
        for resp_id, kept, full, expect_trimmed, expected_content in cases:
            msg: dict[str, object] = {"role": "assistant", "content": kept}
            session._conversation.messages.append(msg)
            session.register_history_item(f"item_{resp_id}", msg)
            session._conversation.assistant_response_snapshots[resp_id] = (
                {"role": "assistant", "content": full},
                None,
            )
            assert session.trim_interrupted_assistant_item_to_word_boundary(resp_id) is expect_trimmed
            assert session.history[-1]["content"] == expected_content


@pytest.mark.asyncio
async def test_submit_owned_request_releases_reservation_on_ensure_failure() -> None:
    """ensure_request failure inside submit_owned_request cleans up the reservation."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 4,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False},
    ) as (harness, _):
        ctx = harness.runner.ctx
        req_ctx = DuplexStageRequestContext(
            request_id=f"{SESSION_ID}:aux-r2-10",
            session_id=SESSION_ID,
            fence=ctx.session.fence,
            stage_id=0,
            final_stage_id=0,
            config_generation=ctx.session.config_generation,
            sampling_params=harness.port.sampling_defaults(),
        )
        orig_ensure = harness.port.ensure_request

        def _boom(_ctx: DuplexStageRequestContext) -> None:
            raise RuntimeError("ensure_failed")

        harness.port.ensure_request = _boom  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="ensure_failed"):
                await submit_owned_request(ctx, req_ctx, {"prompt": "x"})
        finally:
            harness.port.ensure_request = orig_ensure  # type: ignore[method-assign]
        assert (0, req_ctx.request_id) not in ctx.session.request_resources


# --------------------------------------------------------------------------- #
# Core session, history, and barge-in / rollback integration tests            #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_runner_dual_stream_backchannel_vs_stop_and_aligned_playback() -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.BACKCHANNEL, TurnAction.BACKCHANNEL, TurnAction.STOP],
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, "false_start_ms": 0},
    ) as (harness, backend):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        assert len(harness.port.submissions) == 1
        req_id = harness.port.submissions[0].context.request_id

        # Stream Stage 0 text and Stage 1 24 kHz audio (480 ms = 11520 samples).
        emit_reply(harness, req_id, "Hello there friend", samples=11520, amp=0.35, finished=False)
        await harness.settle()
        drain_events(harness)

        # Two BACKCHANNEL frames while assistant speaks -> must NOT cancel.
        await send_audio(harness, voiced(1, 0.2))
        await send_audio(harness, voiced(1, 0.2))
        assert not any(ev.get("type") == "response.done" for ev in drain_events(harness))
        assert harness.runner.session.active_response_id is not None
        assert backend.own_rms[-1] > 0.25  # dual-stream received resampled non-zero 16 kHz assistant audio

        # STOP frame -> interrupts active response immediately.
        await send_audio(harness, voiced(1, 0.3))
        assert any(
            ev.get("type") == "response.done"
            and isinstance(resp := ev.get("response"), dict)
            and resp.get("status") == "cancelled"
            for ev in drain_events(harness)
        )
        assert harness.runner.session.active_response_id is None


@pytest.mark.asyncio
async def test_text_only_session_with_think_first_streams_text_without_phase1_or_audio() -> None:
    """modalities=['text'] with think_first=True delivers text and never enters Phase 1/2."""
    async with duplex_v0_session(
        actions=START_ACTIONS,
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": True},
        modalities=["text"],
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        assert len(harness.port.submissions) == 1
        sub = harness.port.submissions[0]
        req_id = sub.context.request_id
        assert sub.prompt.get("additional_information") == {"skip_token2wav": [True]}
        assert harness.manager.plugin.prewarms_downstream_stages(req_id) is False

        finish_stage0(harness, req_id, "Plain text answer.")
        await harness.settle()
        assert len(harness.port.submissions) == 1
        events = drain_events(harness)
        text_deltas = [
            ev.get("delta")
            for ev in events
            if ev.get("type") in {"response.output_text.delta", "response.output_audio_transcript.delta"}
        ]
        assert "".join(str(d) for d in text_deltas) == "Plain text answer."
        assert not any(ev.get("type") == "response.output_audio.delta" for ev in events)
        assert any(ev.get("type") == "response.done" for ev in events)


@pytest.mark.asyncio
async def test_runner_multi_turn_history_windowing() -> None:
    """3 consecutive turns with max_history_turns=1: Turn 3 carries only Turn 2 + Turn 3 user audio."""
    async with duplex_v0_session(
        actions=START_ACTIONS * 3,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, "max_history_turns": 1},
    ) as (harness, _):
        for turn_idx in range(3):
            await send_audio(harness, turn_audio())
            req_id = harness.port.submissions[turn_idx].context.request_id
            emit_reply(harness, req_id, f"reply-{turn_idx}", finished=True)
            await harness.settle()
            resp_id = harness.runner.session.last_response_id
            assert isinstance(resp_id, str)
            await harness.run(AckPlayback(response_id=resp_id, played_ms=200, committed_ms=200))

        turn3_prompt = harness.port.submissions[2].prompt
        assert len(turn3_prompt["multi_modal_data"]["audio"]) == 2
        prompt_text = str(turn3_prompt["prompt"])
        assert "reply-1" in prompt_text
        assert "reply-0" not in prompt_text


@pytest.mark.asyncio
@pytest.mark.parametrize("generation_finished", [False, True])
async def test_false_start_rolls_back_user_turn_and_merges_audio(generation_finished: bool) -> None:
    """False-start (< false_start_ms) rolls back user turn & merges audio whether generation is active or finished."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.STOP],
        custom_options={
            "endpointing": "controller",
            "think_first": False,
            "lead_in": False,
            "false_start_ms": 2000,
            "keep_interrupted": not generation_finished,
        },
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        emit_reply(
            harness,
            req_id,
            "Quick short reply." if generation_finished else "one two three four",
            samples=9600 if generation_finished else 3840,
            amp=0.25 if generation_finished else 0.2,
            finished=generation_finished,
        )
        await harness.settle()
        if generation_finished:
            assert harness.runner.session.active_response_id is None

        # Interrupt before playback reaches 2000 ms -> rolls back user item and keeps 4 + 1 = 5 frames.
        await send_audio(harness, voiced(1, 0.3))
        assert len(harness.runner.session.history) == 0
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 5 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_interrupted", [True, False])
async def test_interrupted_reply_after_false_start_honors_keep_interrupted(keep_interrupted: bool) -> None:
    """After >= false_start_ms played, keep_interrupted=True trims to played ratio; False drops both user & reply."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.WAIT, TurnAction.STOP],
        custom_options={
            "endpointing": "controller",
            "think_first": False,
            "lead_in": False,
            "false_start_ms": 80,
            "keep_interrupted": keep_interrupted,
        },
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        # Generate 320 ms total (7680 samples @ 24 kHz); 2 caller frames consume 160 ms (50% played).
        emit_reply(harness, req_id, "alpha beta gamma delta epsilon zeta", samples=7680, amp=0.3, finished=False)
        await harness.settle()
        await send_audio(harness, silent(1))  # 80 ms played
        await send_audio(harness, voiced(1, 0.3))  # 160 ms played -> STOP

        if keep_interrupted:
            assistant_msgs = [m for m in harness.runner.session.history if m.get("role") == "assistant"]
            assert len(assistant_msgs) == 1
            kept = str(assistant_msgs[0]["content"])
            assert kept.startswith("alpha beta")
            assert "zeta" not in kept
        else:
            assert len(harness.runner.session.history) == 0
            assert 0 < harness.runner.model_state.audio_buffer.pending_byte_count <= 5 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_false_start_scoping_and_manual_create_response_rollback_record() -> None:
    """Turn 1 completion clears rollback record so Turn 2 won't roll back Turn 1; manual Commit+CreateResponse records it."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.STOP],
        custom_options={
            "endpointing": "controller",
            "think_first": False,
            "lead_in": False,
            "false_start_ms": 2000,
            "keep_interrupted": False,
        },
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        emit_reply(harness, harness.port.submissions[0].context.request_id, "Done turn 1.", finished=True)
        await harness.settle()
        resp1 = harness.runner.session.last_response_id
        assert isinstance(resp1, str)
        await harness.run(AckPlayback(response_id=resp1, played_ms=200, committed_ms=200))
        history_len_after_t1 = len(harness.runner.session.history)
        assert history_len_after_t1 == 2

        # Turn 2 opened via text CreateItem + CreateResponse, interrupted after < 2000 ms played.
        await harness.run(
            CreateItem(
                item={
                    "id": "item-text-t2",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            )
        )
        await harness.run(CreateResponse())
        emit_reply(
            harness, harness.port.submissions[1].context.request_id, "Replying to text.", samples=3840, finished=False
        )
        await harness.settle()

        # STOP triggers false-start (< 2000 ms), but MUST NOT roll back Turn 1's user item or audio.
        await send_audio(harness, voiced(1, 0.3))
        assert len(harness.runner.session.history) >= history_len_after_t1
        assert harness.runner.model_state.audio_buffer.pending_byte_count == FRAME_SAMPLES * 4

    # Manual Commit + CreateResponse also records _last_committed_user_turn against the new response_id.
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 10,
        custom_options={"endpointing": "manual", "think_first": False, "lead_in": False},
    ) as (harness, _):
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        response_id = harness.runner.session.active_response_id
        assert isinstance(response_id, str)
        assert harness.runner._last_committed_user_turn[0] == response_id


@pytest.mark.asyncio
async def test_late_playback_ack_ignored_and_restore_respects_pending_limit() -> None:
    """Late ACK from prior response is ignored; restore caps pending bytes and leaves buffer untouched if reserve fails."""
    max_bytes = 3 * FRAME_SAMPLES * 4
    async with duplex_v0_session(
        actions=START_ACTIONS,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False},
        max_pending_input_bytes_per_session=max_bytes,
    ) as (harness, _):
        await send_audio(harness, turn_audio(2, 1))
        await harness.run(
            CreateItem(
                item={
                    "id": "item-ack-test",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "go"}],
                }
            )
        )
        await harness.run(CreateResponse())
        active_resp = harness.runner.session.active_response_id
        assert isinstance(active_resp, str)
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch._assistant_played_ms == 0

        await harness.run(AckPlayback(response_id="resp-stale-old", played_ms=9000, committed_ms=9000))
        assert orch._assistant_played_ms == 0

        await harness.run(AckPlayback(response_id=active_resp, played_ms=320, committed_ms=320))
        assert orch._assistant_played_ms == 320

        # Oversized restore is capped to max_pending_input_bytes_per_session.
        runner = harness.runner
        runner.model_state.audio_buffer.clear()
        runner.session.release_buffered_input_bytes()
        runner._restore_audio_bytes_to_buffer(voiced(5).tobytes())
        assert runner.model_state.audio_buffer.pending_byte_count <= max_bytes
        assert runner.session.pending_input_bytes <= max_bytes

        # If reserve_input_bytes fails, audio_buffer is not mutated.
        runner.model_state.audio_buffer.clear()
        runner.session.release_buffered_input_bytes()
        orig_reserve = runner.session.reserve_input_bytes
        runner.session.reserve_input_bytes = lambda *args, **kwargs: False  # type: ignore[method-assign]
        try:
            ok = runner._restore_audio_bytes_to_buffer(voiced(1).tobytes())
        finally:
            runner.session.reserve_input_bytes = orig_reserve  # type: ignore[method-assign]
        assert ok is False
        assert runner.model_state.audio_buffer.pending_byte_count == 0
