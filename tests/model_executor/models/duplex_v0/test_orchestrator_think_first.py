# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-CPU runner integration tests for duplex_v0 Think-First, Lead-in, and teardown lifecycle."""

from __future__ import annotations

from typing import Any

import pytest
from vllm.sampling_params import RequestOutputKind

from tests.model_executor.models.duplex_v0.helpers import (
    START_ACTIONS,
    drain_events,
    duplex_v0_session,
    emit_audio,
    emit_reply,
    emit_text,
    finish_stage0,
    send_audio,
    silent,
    turn_audio,
    voiced,
    was_aborted,
)
from vllm_omni.engine.duplex.commands import Commit, CreateResponse
from vllm_omni.model_executor.models.duplex_v0 import TurnAction

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_runner_think_first_and_lead_in_serialize_stage1_token2wav() -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 30)],
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": True, "lead_in_after_ms": 240},
    ) as (harness, _):
        seen_phase2_binding: dict[str, object] = {}
        original_submit = harness.port.submit

        async def recording_submit(submission: Any) -> Any:
            request_id = submission.context.request_id
            if "answer-turn" in request_id:
                seen_phase2_binding["active"] = harness.runner.session.active_request_id
                seen_phase2_binding["stream"] = harness.runner.run.stream_request_id
                seen_phase2_binding["request_id"] = request_id
            return await original_submit(submission)

        harness.port.submit = recording_submit  # type: ignore[method-assign]
        drain_events(harness)

        # START commits and launches Phase 1 (Stage-0-only) + parallel Lead-in (Stage 0->1).
        await send_audio(harness, turn_audio())
        assert len(harness.port.submissions) == 2
        think_sub, lead_sub = harness.port.submissions[0], harness.port.submissions[1]
        think_id = think_sub.context.request_id
        assert think_sub.context.final_stage_id == 0
        assert "<think>\n" in str(think_sub.prompt["prompt"])
        assert lead_sub.context.final_stage_id == 1
        assert "working it out" in str(lead_sub.prompt["prompt"])

        # Phase 1 sets final_stage_id=0 and stop=["</think>"] on its very first ensure_request and skips prewarm.
        ensured_for_phase1 = [c for c in harness.port.ensured if c.request_id == think_id]
        assert len(ensured_for_phase1) == 1
        assert ensured_for_phase1[0].final_stage_id == 0
        assert ensured_for_phase1[0].sampling_params[0].stop == ["</think>"]
        assert ensured_for_phase1[0].sampling_params[0].output_kind == RequestOutputKind.FINAL_ONLY
        assert harness.manager.plugin.prewarms_downstream_stages(think_id) is False

        # Lead-in produces audio BEFORE silence reaches 240 ms -> gated.
        emit_reply(harness, lead_sub.context.request_id, "Let me check.", finished=False)
        await harness.settle()
        assert not any(ev.get("type") == "response.output_audio.delta" for ev in drain_events(harness))

        # 2 more silent frames -> silence reaches 240 ms -> Lead-in flushes WITHOUT closing response.
        await send_audio(harness, silent(2))
        lead_events = drain_events(harness)
        assert any(ev.get("type") == "response.output_audio.delta" for ev in lead_events)
        assert not any(ev.get("type") == "response.done" for ev in lead_events)

        # Phase 1 finishes while Lead-in is active -> Phase 2 waits for Lead-in (Token2Wav batch=1).
        finish_stage0(harness, think_id, "compute 6*7=42")
        await harness.settle()
        assert len(harness.port.submissions) == 2

        # Lead-in finishes Stage 1 -> Phase 2 binds active/stream before submit returns and carries <think>.
        emit_audio(harness, lead_sub.context.request_id, finished=True, eof_sentinel=True)
        await harness.settle()
        assert len(harness.port.submissions) == 3
        answer_sub = harness.port.submissions[2]
        assert answer_sub.context.final_stage_id == 1
        assert "<think>\ncompute 6*7=42</think>\n<tts_start>" in str(answer_sub.prompt["prompt"])
        assert seen_phase2_binding["active"] == answer_sub.context.request_id
        assert seen_phase2_binding["stream"] == answer_sub.context.request_id

        # Phase 2 completes -> response.done emitted, snapshot combines lead-in + answer without <think>.
        emit_reply(harness, answer_sub.context.request_id, "The answer is 42.", amp=0.25, finished=True)
        await harness.settle()
        assert any(ev.get("type") == "response.done" for ev in drain_events(harness))
        snapshots = harness.runner.session._conversation.assistant_response_snapshots
        assert snapshots
        stored_text = next(iter(snapshots.values()))[0]["content"]
        assert stored_text == "Let me check. The answer is 42."
        assert "<think>" not in stored_text


@pytest.mark.asyncio
async def test_runner_think_first_fast_finishes_before_lead_in_gate() -> None:
    """When Phase 1 finishes before lead_in_after_ms, abort the unplayed lead-in and start Phase 2 immediately."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 10)],
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": True, "lead_in_after_ms": 1200},
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        assert len(harness.port.submissions) == 2
        think_sub, lead_sub = harness.port.submissions[0], harness.port.submissions[1]
        lead_id = lead_sub.context.request_id

        emit_reply(harness, lead_id, "Hmm let me think.", finished=False)
        finish_stage0(harness, think_sub.context.request_id, "quick thought")
        await harness.settle()

        assert was_aborted(harness, lead_id)
        assert not any(ev.get("type") == "response.output_audio.delta" for ev in drain_events(harness))
        assert len(harness.port.submissions) == 3
        answer_sub = harness.port.submissions[2]
        assert "<think>\nquick thought</think>\n<tts_start>" in str(answer_sub.prompt["prompt"])

        emit_reply(harness, answer_sub.context.request_id, "Instant answer.", amp=0.25, finished=True)
        await harness.settle()
        assert any(ev.get("type") == "response.done" for ev in drain_events(harness))
        snapshots = harness.runner.session._conversation.assistant_response_snapshots
        assert next(iter(snapshots.values()))[0]["content"] == "Instant answer."


@pytest.mark.asyncio
async def test_lead_in_released_and_finished_before_phase1_submits_phase2_once() -> None:
    """Lead-in finishes before Phase 1 -> Phase 2 is submitted exactly once (no double submit)."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 10)],
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": True, "lead_in_after_ms": 160},
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        assert len(harness.port.submissions) == 2
        think_sub, lead_sub = harness.port.submissions[0], harness.port.submissions[1]

        await send_audio(harness, silent(1))  # crosses lead_in_after_ms=160 ms
        emit_reply(harness, lead_sub.context.request_id, "Hold on.", finished=True)
        await harness.settle()
        assert len(harness.port.submissions) == 2  # Phase 1 still running

        finish_stage0(harness, think_sub.context.request_id, "careful reasoning")
        await harness.settle()
        assert len(harness.port.submissions) == 3
        answer_sub = harness.port.submissions[2]
        assert "answer-turn" in answer_sub.context.request_id
        assert "<think>\ncareful reasoning</think>\n<tts_start>" in str(answer_sub.prompt["prompt"])


@pytest.mark.asyncio
async def test_lead_in_that_never_finishes_times_out_and_answer_starts() -> None:
    """A released lead-in that stalls must not hold the answer forever."""
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 10)],
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": True, "lead_in_after_ms": 160},
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        think_sub, lead_sub = harness.port.submissions[0], harness.port.submissions[1]
        lead_id = lead_sub.context.request_id

        await send_audio(harness, silent(1))  # crosses 160 ms gate
        emit_text(harness, lead_id, "Hold on.")
        finish_stage0(harness, think_sub.context.request_id, "reasoning")
        await harness.settle()
        assert len(harness.port.submissions) == 2

        reply = harness.runner.turn_orchestrator._reply  # type: ignore[union-attr]
        assert reply is not None and reply.lead_in_timer is not None
        timer = reply.lead_in_timer
        fire, args = timer._callback, timer._args
        timer.cancel()
        fire(*args)
        await harness.settle()
        assert was_aborted(harness, lead_id)
        assert len(harness.port.submissions) == 3
        assert "<think>\nreasoning</think>" in str(harness.port.submissions[2].prompt["prompt"])


@pytest.mark.asyncio
async def test_lead_in_without_detector_still_waits_for_caller_quiet() -> None:
    """Upstream gates the lead-in on caller silence in every endpointing mode, manual included."""
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 10,
        custom_options={"endpointing": "manual", "think_first": True, "lead_in": True, "lead_in_after_ms": 1200},
    ) as (harness, _):
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        assert len(harness.port.submissions) == 2
        think_sub, lead_sub = harness.port.submissions[0], harness.port.submissions[1]
        lead_id = lead_sub.context.request_id
        drain_events(harness)

        emit_text(harness, lead_id, "One moment.", output_finished=True, finished=False)
        emit_audio(harness, lead_id, finished=True)
        await harness.settle()
        assert not any(ev.get("type") == "response.output_audio.delta" for ev in drain_events(harness))

        await send_audio(harness, silent(15))  # 1200 ms of caller quiet
        assert any(ev.get("type") == "response.output_audio.delta" for ev in drain_events(harness))

        finish_stage0(harness, think_sub.context.request_id, "plan")
        await harness.settle()
        assert len(harness.port.submissions) == 3
        assert think_sub.context.request_id not in harness.runner.plugin.data_plane._filters


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_code"),
    [
        ("submit_error", "phase2_submit_failed"),
        ("empty_context", "phase2_empty_context"),
    ],
)
async def test_phase2_failure_cleans_up_and_fails_active_response(mode: str, expected_code: str) -> None:
    """Phase 2 submit errors and empty context both emit error + failed response.done and clear bindings."""
    async with duplex_v0_session(
        actions=START_ACTIONS,
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": False},
    ) as (harness, _):
        drain_events(harness)
        await send_audio(harness, turn_audio())
        think_sub = harness.port.submissions[0]
        if mode == "submit_error":
            harness.port.fail_submit = RuntimeError("stage0_queue_full")
        else:
            orch = harness.runner.turn_orchestrator
            assert orch is not None and orch._reply is not None
            orch._reply.turn_messages.clear()

        finish_stage0(harness, think_sub.context.request_id, "thought before failure")
        await harness.settle()
        harness.port.fail_submit = None

        events = drain_events(harness)
        assert any(
            ev.get("type") == "error"
            and isinstance((err := ev.get("error")), dict)
            and err.get("code") == expected_code
            for ev in events
        )
        done = [ev for ev in events if ev.get("type") == "response.done"]
        assert len(done) == 1
        resp_obj = done[0].get("response")
        assert isinstance(resp_obj, dict) and resp_obj.get("status") == "failed"
        assert harness.runner.session.active_response_id is None
        assert harness.runner.run.stream_request_id is None
        assert harness.runner.session.active_request_id is None
        assert think_sub.context.request_id not in harness.manager.plugin.data_plane._filters
        if mode == "submit_error":
            assert all("answer-turn" not in rid for _, rid in harness.runner.session.request_resources)
            assert any(any("answer-turn" in rid for rid in reqs) and abort for reqs, abort in harness.port.cleanups)


@pytest.mark.asyncio
async def test_close_during_in_flight_reply_submit_does_not_open_stale_response() -> None:
    """Closing while Phase 1 submit is awaited aborts the request instead of opening a stale response."""
    async with duplex_v0_session(
        actions=START_ACTIONS,
        custom_options={"endpointing": "controller", "think_first": True, "lead_in": False},
    ) as (harness, _):
        original_submit = harness.port.submit
        submitted_id: list[str] = []

        async def close_during_submit(submission: Any) -> Any:
            res = await original_submit(submission)
            if "think-turn" in submission.context.request_id:
                submitted_id.append(submission.context.request_id)
                harness.runner._begin_close("test_close")
            return res

        harness.port.submit = close_during_submit  # type: ignore[method-assign]
        await send_audio(harness, turn_audio())
        assert submitted_id
        assert harness.runner.session.active_response_id is None
        assert any(submitted_id[0] in reqs and abort is True for reqs, abort in harness.port.cleanups)


@pytest.mark.asyncio
@pytest.mark.parametrize("teardown", ["shutdown", "expire"])
async def test_teardown_cancels_orchestrator_timers_and_aborts_requests(teardown: str) -> None:
    """Both manager.shutdown() and runner.expire() cancel timers and abort active orchestrator requests."""
    if teardown == "shutdown":
        async with duplex_v0_session(
            actions=[*START_ACTIONS, *([TurnAction.WAIT] * 10)],
            custom_options={"endpointing": "controller", "think_first": True, "lead_in": False},
            auto_shutdown=False,
        ) as (harness, _):
            await send_audio(harness, turn_audio())
            think_id = harness.port.submissions[0].context.request_id
            await harness.manager.shutdown()
            assert was_aborted(harness, think_id)
    else:
        async with duplex_v0_session(
            actions=[TurnAction.WAIT] * 20,
            custom_options={
                "endpointing": "judge",
                "think_first": False,
                "lead_in": False,
                "judge_request_timeout_s": 5.0,
            },
        ) as (harness, _):
            await send_audio(harness, turn_audio(3, 3))
            orch = harness.runner.turn_orchestrator
            assert orch is not None and orch._reply is not None
            main_id = orch._reply.main_request_id
            judge_id = orch._reply.judge_request_id
            timer = orch._reply.judge_timer
            assert main_id is not None and judge_id is not None and timer is not None

            await harness.runner.expire("lease_expired")
            assert timer.cancelled() is True
            assert orch._reply is None
            assert any(main_id in reqs and abort is True for reqs, abort in harness.port.cleanups)
            assert any(judge_id in reqs and abort is True for reqs, abort in harness.port.cleanups)
