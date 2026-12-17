# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-CPU runner integration tests for duplex_v0 speculative judge orchestration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.model_executor.models.duplex_v0.helpers import (
    drain_events,
    duplex_v0_session,
    emit_reply,
    emit_text,
    finish_stage0,
    send_audio,
    silent,
    turn_audio,
    voiced,
)
from vllm_omni.engine.duplex.commands import AckPlayback, ClearInput, Commit, CreateResponse
from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES, TurnAction

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_runner_speculative_judge_withdraw_merges_audio_then_yes_releases() -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 1600},
    ) as (harness, _):
        drain_events(harness)
        # 3 voiced (240 ms) + 3 silent (240 ms) -> speculative Main + Stage-0 Judge start, both held.
        await send_audio(harness, turn_audio(3, 3))
        assert harness.runner.turn_orchestrator.is_held is True
        assert len(harness.port.submissions) == 2
        main_sub, judge_sub = harness.port.submissions[0], harness.port.submissions[1]
        assert judge_sub.context.final_stage_id == 0
        assert judge_sub.prompt["additional_information"] == {"skip_token2wav": [True]}
        assert not any(
            ev.get("type") in {"input_audio_buffer.committed", "response.created"} for ev in drain_events(harness)
        )

        # Speculative main streams output while held -> buffered; Judge answers "no" -> stay held.
        emit_text(harness, main_sub.context.request_id, "premature reply")
        finish_stage0(harness, judge_sub.context.request_id, "no")
        await harness.settle()
        assert harness.runner.turn_orchestrator.is_held is True
        assert not any(
            ev.get("type") in {"response.created", "response.output_audio.delta"} for ev in drain_events(harness)
        )

        # Caller continues speaking -> silent withdrawal & audio preserved (3 voiced + 3 silent + 2 voiced = 8 frames).
        await send_audio(harness, voiced(2, 0.3))
        assert harness.runner.turn_orchestrator.is_held is False
        assert not any(ev.get("type") == "response.done" for ev in drain_events(harness))
        assert len(harness.runner.session.history) == 0
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 8 * FRAME_SAMPLES * 4

        # Caller pauses 240 ms again -> new speculative Main + Judge with distinct request ID & merged 11 frames.
        await send_audio(harness, silent(3))
        assert harness.runner.turn_orchestrator.is_held is True
        assert len(harness.port.submissions) == 4
        main2_sub, judge2_sub = harness.port.submissions[2], harness.port.submissions[3]
        assert main2_sub.context.request_id != main_sub.context.request_id
        assert len(main2_sub.prompt["multi_modal_data"]["audio"][0][0]) == 11 * FRAME_SAMPLES

        # Main2 produces output while held, then Judge2 says "yes" -> released in order.
        emit_reply(harness, main2_sub.context.request_id, "Final answer", finished=True)
        finish_stage0(harness, judge2_sub.context.request_id, "yes")
        await harness.settle()
        assert harness.runner.turn_orchestrator.is_held is False
        types = [ev.get("type") for ev in drain_events(harness)]
        assert "input_audio_buffer.committed" in types
        assert "response.created" in types
        assert "response.output_audio.delta" in types
        assert "response.done" in types
        assert types.index("response.created") < types.index("response.done")


@pytest.mark.asyncio
async def test_runner_speculative_judge_timeout_and_error_fail_open() -> None:
    # Part 1: Judge answers "no", caller stays silent until judge_timeout_ms=400 ms -> timeout releases held turn.
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 400},
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio(3, 3))
        assert harness.runner.turn_orchestrator.is_held is True
        main_sub, judge_sub = harness.port.submissions[0], harness.port.submissions[1]
        emit_reply(harness, main_sub.context.request_id, "Timeout reply", finished=True)
        finish_stage0(harness, judge_sub.context.request_id, "no")
        await harness.settle()
        assert harness.runner.turn_orchestrator.is_held is True

        await send_audio(harness, silent(2))  # silence reaches 400 ms -> timeout release
        assert harness.runner.turn_orchestrator.is_held is False
        types = [ev.get("type") for ev in drain_events(harness)]
        assert {"input_audio_buffer.committed", "response.created", "response.done"}.issubset(types)

    # Part 2: Stage-0 judge fails with an error -> fail-open releases held turn without closing session.
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 1600},
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio(3, 3))
        assert harness.runner.turn_orchestrator.is_held is True
        main_sub, judge_sub = harness.port.submissions[0], harness.port.submissions[1]
        emit_reply(harness, main_sub.context.request_id, "Fail-open reply", finished=True)
        harness.runner.on_stage_failure(0, RuntimeError("judge_oom"), request_id=judge_sub.context.request_id)
        await harness.settle()
        assert harness.runner.turn_orchestrator.is_held is False
        types = [ev.get("type") for ev in drain_events(harness)]
        assert "error" not in types
        assert {"response.created", "response.done"}.issubset(types)


@pytest.mark.asyncio
async def test_judge_still_running_cleanup_order_and_request_timeout_abort() -> None:
    # Part 1: Silence timeout releases while judge is still running -> judge cleanup runs after response starts.
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 400},
    ) as (harness, _):
        seen_response: list[object] = []
        original_cleanup = harness.port.cleanup

        async def recording_cleanup(request_ids: list[str], *, abort: bool = False) -> None:
            if any("judge" in rid for rid in request_ids):
                seen_response.append(harness.runner.session.active_response_id)
            await original_cleanup(request_ids, abort=abort)

        harness.port.cleanup = recording_cleanup  # type: ignore[method-assign]
        await send_audio(harness, turn_audio(3, 3))
        assert harness.runner.turn_orchestrator is not None and harness.runner.turn_orchestrator.is_held
        await send_audio(harness, silent(2))
        assert seen_response and seen_response[0] is not None

    # Part 2: Judge request timer fires -> leaves judge_decided=False so Stage-0 judge is aborted on release.
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_request_timeout_s": 5.0},
    ) as (harness, _):
        await send_audio(harness, turn_audio(3, 3))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch._reply is not None and orch._reply.judge_timer is not None
        judge_id = orch._reply.judge_request_id
        assert isinstance(judge_id, str)
        timer = orch._reply.judge_timer
        fire, args = timer._callback, timer._args
        timer.cancel()
        fire(*args)
        await harness.settle()
        assert orch.is_held is False
        assert any(judge_id in reqs and abort is True for reqs, abort in harness.port.cleanups)


@pytest.mark.asyncio
async def test_released_speculative_turn_binds_audio_for_subsequent_turn_history() -> None:
    """Speculatively released user turn retains its audio binding in later prompts."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 1600},
    ) as (harness, _):
        await send_audio(harness, turn_audio(3, 3))
        main1, judge1 = harness.port.submissions[0], harness.port.submissions[1]
        emit_reply(harness, main1.context.request_id, "First reply.", finished=True)
        finish_stage0(harness, judge1.context.request_id, "yes")
        await harness.settle()
        resp1 = harness.runner.session.last_response_id
        assert isinstance(resp1, str)
        await harness.run(AckPlayback(response_id=resp1, played_ms=200, committed_ms=200))

        await send_audio(harness, turn_audio(3, 3))
        main2 = harness.port.submissions[2]
        assert len(main2.prompt["multi_modal_data"]["audio"]) == 2
        assert "First reply." in str(main2.prompt["prompt"])


@pytest.mark.asyncio
async def test_stateless_detector_never_sticks_held_and_ignores_playback_settle_while_held() -> None:
    """Skipped start never sticks detector in held, and playback settle never drops active held."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 1600},
    ) as (harness, _):
        orch = harness.runner.turn_orchestrator
        assert orch is not None

        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is True

        orch.on_playback_settled()
        assert orch.is_held is True

        await orch.withdraw_held("test")
        assert orch.is_held is False
        harness.runner.model_state.audio_buffer.clear()
        harness.runner.session.release_buffered_input_bytes()
        await orch._start_reply(held=True)  # Empty snapshot returns early without sticking detector.
        assert orch.is_held is False

        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is True


@pytest.mark.asyncio
async def test_client_commit_and_clear_during_held_withdraw_draft_without_touching_playing_reply() -> None:
    """Commit/clear withdraws held draft cleanly; commit during playing reply defers without cancel."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={"endpointing": "judge", "think_first": True, "lead_in": False, "judge_timeout_ms": 1600},
    ) as (harness, _):
        orch = harness.runner.turn_orchestrator
        assert orch is not None

        # ClearInput during held withdraws draft and empties buffer.
        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is True
        await harness.run(ClearInput())
        assert orch.is_held is False
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 0

        # Explicit Commit during held withdraws draft without duplicate user items; CreateResponse starts cleanly.
        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is True
        drain_events(harness)
        await harness.run(Commit())
        assert orch.is_held is False
        assert len([m for m in harness.runner.session.history if m.get("role") == "user"]) == 1
        await harness.run(CreateResponse())
        active_resp = harness.runner.session.active_response_id
        assert active_resp is not None

        # Another Commit while active response is running must NOT cancel it.
        await send_audio(harness, voiced(1))
        await harness.run(Commit())
        assert harness.runner.session.active_response_id == active_resp


@pytest.mark.asyncio
@pytest.mark.parametrize("single_append", [False, True])
async def test_judge_mode_falls_back_to_commit_if_speculative_start_failed(single_append: bool) -> None:
    """If speculative start fails at judge_at_frames, silence reaching judge_timeout_ms commits (1 or 2 appends)."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 400},
    ) as (harness, _):
        drain_events(harness)
        if single_append:
            original_submit = harness.port.submit
            failed: list[str] = []

            async def fail_first_submit(submission: Any) -> Any:
                if not failed:
                    failed.append(submission.context.request_id)
                    raise RuntimeError("transient_stage0_busy")
                return await original_submit(submission)

            harness.port.submit = fail_first_submit  # type: ignore[method-assign]
            await send_audio(harness, turn_audio(3, 6))
            assert failed
            assert "input_audio_buffer.committed" in [ev.get("type") for ev in drain_events(harness)]
        else:
            harness.port.fail_submit = RuntimeError("transient_stage0_busy")
            await send_audio(harness, turn_audio(3, 3))
            harness.port.fail_submit = None
            assert harness.runner.turn_orchestrator is not None and harness.runner.turn_orchestrator.is_held is False
            assert len(harness.port.submissions) == 0
            await send_audio(harness, silent(2))

        assert harness.runner.turn_orchestrator is not None and harness.runner.turn_orchestrator.is_held is False
        assert len(harness.port.submissions) == 1
        assert harness.runner.session.active_response_id is not None


@pytest.mark.asyncio
async def test_speculative_turn_merges_committed_unanswered_audio_and_release_consumes_it() -> None:
    """A commit without a response joins the next speculative turn; release consumes it once."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 400},
    ) as (harness, _):
        state = harness.runner.model_state
        committed_audio = voiced(2, 0.2)
        await send_audio(harness, committed_audio)
        await harness.run(Commit())
        assert state.committed_audio_payload is not None

        # The draft answers the committed audio and the new speech as one clip.
        await send_audio(harness, turn_audio(3, 3, amplitude=0.35))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held is True
        clips = harness.port.submissions[0].prompt["multi_modal_data"]["audio"]
        assert len(clips) == 1
        assert len(clips[0][0]) == 8 * FRAME_SAMPLES
        np.testing.assert_array_equal(clips[0][0][: 2 * FRAME_SAMPLES], committed_audio)

        # Withdrawing the draft binds nothing and keeps the commit for the next turn.
        await orch.withdraw_held("test")
        assert state.audio_history == []
        assert state.committed_audio_payload is not None

        # Next speculative turn releases on timeout: the commit is consumed and the
        # held-window silence is discarded.
        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is True
        await send_audio(harness, silent(2))
        assert orch.is_held is False
        assert state.committed_audio_payload is None
        assert state.audio_buffer.pending_byte_count == 0
        assert state.input_since_commit is False
        users = [m["content"] for m in harness.runner.session.history if m.get("role") == "user"]
        assert len(users) == 2
        assert len(state.audio_history) == 1
        keys = state.audio_history[0][0]
        assert all(any(k is content for k in keys) for content in users)


@pytest.mark.asyncio
async def test_stage_failure_during_in_flight_held_submit_is_intercepted_not_session_fatal() -> None:
    """_reply is registered before await submit so early stage failures do not kill the session."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 20,
        custom_options={"endpointing": "judge", "think_first": False, "lead_in": False},
    ) as (harness, _):
        original_submit = harness.port.submit
        fired = False

        async def fail_during_submit(submission: Any) -> Any:
            nonlocal fired
            if not fired and "spec-turn" in submission.context.request_id:
                fired = True
                harness.runner.on_stage_failure(
                    0, RuntimeError("fast_stage_reject"), request_id=submission.context.request_id
                )
            return await original_submit(submission)

        harness.port.submit = fail_during_submit  # type: ignore[method-assign]
        await send_audio(harness, turn_audio(3, 3))
        assert fired is True
        assert harness.runner.session.state == DuplexSessionState.OPEN
        assert harness.runner.turn_orchestrator is not None and harness.runner.turn_orchestrator.is_held is False
