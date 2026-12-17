# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-CPU runner tests for duplex_v0 turn admission, Realtime input state and failures."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest

from tests.model_executor.models.duplex_v0.helpers import (
    START_ACTIONS,
    drain_events,
    duplex_v0_session,
    emit_reply,
    emit_text,
    finish_stage0,
    send_audio,
    silent,
    turn_audio,
    voiced,
    was_aborted,
)
from vllm_omni.engine.duplex.commands import (
    AckPlayback,
    BargeIn,
    ClearInput,
    Commit,
    CreateResponse,
    DeleteItem,
    UpdateSession,
)
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES, TurnAction

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_JUDGE = {"endpointing": "judge", "think_first": False, "lead_in": False, "judge_timeout_ms": 1600}


def _types(events: list[dict[str, object]]) -> list[object]:
    return [ev.get("type") for ev in events]


def _prompt_audio(submission: Any) -> np.ndarray:
    return np.asarray(submission.prompt["multi_modal_data"]["audio"][-1][0], dtype=np.float32)


async def _finish_text_turn(harness: Any, text: str) -> list[dict[str, object]]:
    sub = harness.port.submissions[-1]
    emit_text(harness, sub.context.request_id, text, final_stage_id=sub.context.final_stage_id, finished=True)
    await harness.settle()
    return drain_events(harness)


# --------------------------------------------------------------------------- #
# Text-only turns register Stage 0 as their final stage                       #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("think_first", [False, True])
@pytest.mark.parametrize("trigger", ["commit_create", "response_create"])
async def test_text_only_committed_turn_ends_at_stage0(think_first: bool, trigger: str) -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": think_first, "lead_in": False},
        modalities=["text"],
    ) as (harness, _):
        for turn in range(2):
            drain_events(harness)
            await send_audio(harness, voiced(3))
            if trigger == "commit_create":
                await harness.run(Commit(create_response=True))
            else:
                await harness.run(Commit())
                await harness.run(CreateResponse())
            assert len(harness.port.submissions) == turn + 1
            sub = harness.port.submissions[-1]
            assert sub.context.final_stage_id == 0
            assert sub.prompt.get("additional_information") == {"skip_token2wav": [True]}

            events = await _finish_text_turn(harness, f"answer {turn}")
            assert "response.done" in _types(events)
            assert not any(ev.get("type") == "response.output_audio.delta" for ev in events)
            assert harness.runner.session.active_response_id is None
        assert all(s.context.stage_id == 0 for s in harness.port.submissions)


# --------------------------------------------------------------------------- #
# response.create modality overrides reach turn planning                      #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_response_create_text_override_plans_text_turn_then_restores_audio_default() -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": True, "lead_in": True},
    ) as (harness, _):
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        await harness.run(CreateResponse(options={"modalities": ["text"]}))
        sub = harness.port.submissions[-1]
        assert "think-turn" not in sub.context.request_id
        assert sub.context.final_stage_id == 0
        assert sub.prompt.get("additional_information") == {"skip_token2wav": [True]}
        events = await _finish_text_turn(harness, "text only")
        created = next(ev for ev in events if ev.get("type") == "response.created")
        assert created["response"]["modalities"] == ["text"]  # type: ignore[index]
        assert "response.done" in _types(events)
        assert len(harness.port.submissions) == 1

        # The override was one-shot: the next turn plans Think-First audio again.
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        assert "think-turn" in harness.port.submissions[1].context.request_id
        assert list(harness.runner.session.config.resolved_modalities) == ["text", "audio"]


@pytest.mark.asyncio
async def test_response_create_audio_override_plans_think_first_in_text_session() -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": True, "lead_in": False},
        modalities=["text"],
    ) as (harness, _):
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        await harness.run(CreateResponse(options={"modalities": ["text", "audio"]}))
        sub = harness.port.submissions[-1]
        assert "think-turn" in sub.context.request_id
        assert list(harness.runner.session.response_config.resolved_modalities) == ["text", "audio"]
        assert list(harness.runner.session.config.resolved_modalities) == ["text"]


# --------------------------------------------------------------------------- #
# A failed committed-turn submission keeps the input retryable                #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_failed_committed_turn_submission_keeps_audio_and_clears_response_options() -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": True, "lead_in": False},
    ) as (harness, _):
        await send_audio(harness, voiced(3))
        await harness.run(Commit())
        drain_events(harness)

        harness.port.fail_submit = RuntimeError("stage0_busy")
        await harness.run(CreateResponse(options={"modalities": ["text"]}))
        harness.port.fail_submit = None
        events = drain_events(harness)
        assert any(ev.get("type") == "error" for ev in events)
        assert "response.created" not in _types(events)
        session = harness.runner.session
        assert session.active_response_id is None
        assert harness.runner.model_state.committed_audio_payload is not None
        assert len(harness.port.submissions) == 0

        # The retry carries options again and answers the same committed audio.
        await harness.run(CreateResponse(options={"modalities": ["text"]}))
        events = drain_events(harness)
        assert not any(ev.get("type") == "error" for ev in events)
        assert "response.created" in _types(events)
        assert len(harness.port.submissions) == 1
        assert len(_prompt_audio(harness.port.submissions[0])) == 3 * FRAME_SAMPLES
        assert len([m for m in session.history if m.get("role") == "user"]) == 1
        events = await _finish_text_turn(harness, "retried")
        assert "response.done" in _types(events)
        assert harness.runner.model_state.committed_audio_payload is None


# --------------------------------------------------------------------------- #
# A released speculative reply commits the Realtime input item                #
# --------------------------------------------------------------------------- #


async def _release_judge_turn(harness: Any, text: str) -> list[dict[str, object]]:
    # Leading silence lets the detector report the onset (speech_started).
    await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
    main, judge = harness.port.submissions[-2], harness.port.submissions[-1]
    emit_reply(harness, main.context.request_id, text, finished=True)
    finish_stage0(harness, judge.context.request_id, "yes")
    await harness.settle()
    events = drain_events(harness)
    resp_id = harness.runner.session.last_response_id
    await harness.run(AckPlayback(response_id=resp_id, played_ms=300, committed_ms=300))
    return events


@pytest.mark.asyncio
async def test_released_speculative_reply_commits_the_speech_started_item() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 40, custom_options=_JUDGE) as (harness, _):
        drain_events(harness)
        for _turn in range(2):
            events = await _release_judge_turn(harness, "Released.")
            started = [ev for ev in events if ev.get("type") == "input_audio_buffer.speech_started"]
            stopped = [ev for ev in events if ev.get("type") == "input_audio_buffer.speech_stopped"]
            committed = [ev for ev in events if ev.get("type") == "input_audio_buffer.committed"]
            assert len(started) == len(stopped) == len(committed) == 1
            assert started[0]["item_id"] == stopped[0]["item_id"] == committed[0]["item_id"]

            projector = harness.runner.out.projector
            assert projector.input_speech_started is False
            assert projector.active_input_item_id is None
            assert projector.input_audio_buffer_has_audio is False
            assert projector.pending_commit_item_ids == []

        await harness.run(Commit())
        events = drain_events(harness)
        assert "input_audio_buffer.committed" not in _types(events)
        assert any(ev.get("type") == "error" and ev["error"]["code"] == "input_audio_buffer_empty" for ev in events)  # type: ignore[index]


# --------------------------------------------------------------------------- #
# A client commit keeps the detector's partial frame                          #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("samples", [FRAME_SAMPLES // 2, 2 * FRAME_SAMPLES + 333, 2 * FRAME_SAMPLES])
async def test_client_commit_includes_detector_partial_frame(samples: int) -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 10,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False},
    ) as (harness, _):
        audio = voiced(3)[:samples]
        await send_audio(harness, audio)
        await harness.run(Commit())
        assert not any(ev.get("type") == "error" for ev in drain_events(harness))
        await harness.run(CreateResponse())
        np.testing.assert_array_equal(_prompt_audio(harness.port.submissions[-1]), audio)
        detector = harness.runner.turn_orchestrator._detector  # type: ignore[union-attr]
        assert detector._pending.size == 0


@pytest.mark.asyncio
async def test_clear_drops_detector_partial_frame() -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 10,
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False},
    ) as (harness, _):
        await send_audio(harness, voiced(1, 0.4)[: FRAME_SAMPLES // 2])
        await harness.run(ClearInput())
        audio = voiced(2, 0.2)
        await send_audio(harness, audio)
        await harness.run(Commit())
        await harness.run(CreateResponse())
        np.testing.assert_array_equal(_prompt_audio(harness.port.submissions[-1]), audio)


# --------------------------------------------------------------------------- #
# Retained PCM follows the prompt's history window                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("max_history_turns", [0, 1, 3])
async def test_released_turn_pcm_is_bounded_by_history_window(max_history_turns: int) -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 80,
        custom_options={**_JUDGE, "max_history_turns": max_history_turns},
    ) as (harness, _):
        state = harness.runner.model_state
        for _turn in range(5):
            await _release_judge_turn(harness, "Reply.")
            # The draft prunes to its window; the release then binds its own turn.
            assert len(state.audio_history) <= max_history_turns + 1
        history_user = [m["content"] for m in harness.runner.session.history if m.get("role") == "user"]
        for keys, _payload in state.audio_history:
            assert any(any(k is content for content in history_user) for k in keys)

        # A deleted user turn drops its PCM at the next prompt.
        history, item_ids = harness.runner.session.history_for_prompt()
        deleted_id, deleted_content = next(
            (item_id, message["content"])
            for message, item_id in reversed(list(zip(history, item_ids)))
            if message.get("role") == "user" and item_id is not None
        )
        harness.runner.session.delete_history_item(deleted_id)
        await send_audio(harness, turn_audio(3, 3))
        assert not any(any(k is deleted_content for k in keys) for keys, _ in state.audio_history)


# --------------------------------------------------------------------------- #
# Main-request failure racing a judge release                                #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("think_first", [False, True])
async def test_main_failure_queued_behind_judge_release_fails_released_response(think_first: bool) -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 30,
        custom_options={**_JUDGE, "think_first": think_first},
    ) as (harness, _):
        await send_audio(harness, turn_audio(3, 3))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        main, judge = harness.port.submissions[0], harness.port.submissions[1]
        drain_events(harness)

        # Both land on the mailbox before either is handled: the release runs first.
        finish_stage0(harness, judge.context.request_id, "yes")
        harness.runner.on_stage_failure(0, RuntimeError("main_oom"), request_id=main.context.request_id)
        await harness.settle()

        events = drain_events(harness)
        types = _types(events)
        assert "response.created" in types
        assert "error" in types
        assert types.index("response.created") < types.index("error")
        assert harness.runner.session.active_response_id is None
        assert orch.is_held is False
        assert orch._reply is None  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_main_failure_handled_before_release_withdraws_draft() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 30, custom_options=_JUDGE) as (harness, _):
        await send_audio(harness, turn_audio(3, 3))
        main = harness.port.submissions[0]
        drain_events(harness)
        harness.runner.on_stage_failure(0, RuntimeError("main_oom"), request_id=main.context.request_id)
        await harness.settle()
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held is False
        types = _types(drain_events(harness))
        assert "response.created" not in types
        assert "error" not in types
        assert harness.runner.model_state.audio_buffer.pending_byte_count > 0


@pytest.mark.asyncio
async def test_stale_main_failure_does_not_end_newer_response() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 40, custom_options=_JUDGE) as (harness, _):
        await _release_judge_turn(harness, "First.")
        first_main = harness.port.submissions[0].context.request_id

        await send_audio(harness, turn_audio(3, 3))
        main2, judge2 = harness.port.submissions[2], harness.port.submissions[3]
        emit_text(harness, main2.context.request_id, "Second")
        finish_stage0(harness, judge2.context.request_id, "yes")
        await harness.settle()
        active = harness.runner.session.active_response_id
        assert active is not None
        drain_events(harness)

        harness.runner._post_memory_event("main_error", {"request_id": first_main, "error": RuntimeError("late")})
        await harness.settle()
        assert harness.runner.session.active_response_id == active
        assert "error" not in _types(drain_events(harness))


# --------------------------------------------------------------------------- #
# Barge-in rollback forgets the acknowledged answer too                      #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("false_start_ms", [2000, 80])  # false start, then drop
async def test_barge_in_rollback_removes_acknowledged_answer(false_start_ms: int) -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.WAIT, TurnAction.STOP],
        custom_options={
            "endpointing": "controller",
            "think_first": False,
            "lead_in": False,
            "false_start_ms": false_start_ms,
        },
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        # Generation ends while the 2 s answer is still playing; the ACK stores what was heard.
        emit_reply(harness, req_id, "alpha beta gamma delta", samples=48000, amp=0.3, finished=True)
        await harness.settle()
        resp_id = harness.runner.session.last_response_id
        assert resp_id is not None
        await harness.run(AckPlayback(response_id=resp_id, played_ms=500, committed_ms=500))
        assert any(m.get("role") == "assistant" for m in harness.runner.session.history)

        await send_audio(harness, silent(1))
        await send_audio(harness, voiced(1, 0.3))  # STOP -> barge-in
        assert harness.runner.session.history == ()
        assert f"item_{resp_id}" not in harness.runner.session.pending_history_item_ids


# --------------------------------------------------------------------------- #
# Rejected playback ACKs do not move the false-start cursor                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_rejected_playback_ack_does_not_turn_false_start_into_drop() -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, TurnAction.STOP],
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, "false_start_ms": 2000},
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        emit_reply(harness, req_id, "one two three four", samples=3840, amp=0.2, finished=False)
        await harness.settle()
        resp_id = harness.runner.session.active_response_id
        drain_events(harness)
        await harness.run(AckPlayback(response_id=resp_id, item_id="item_other", played_ms=5000, committed_ms=5000))
        events = drain_events(harness)
        assert any(ev.get("type") == "error" and ev["error"]["code"] == "playback_item_mismatch" for ev in events)  # type: ignore[index]

        # Still a false start: the question's audio returns with the barge-in frame.
        await send_audio(harness, voiced(1, 0.3))
        assert harness.runner.session.history == ()
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 5 * FRAME_SAMPLES * 4


# --------------------------------------------------------------------------- #
# A release replayed from a large append keeps later frames' detection state  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_timeout_release_and_new_turn_in_one_append_keep_turn_state() -> None:
    w, stop = TurnAction.WAIT, TurnAction.STOP
    async with duplex_v0_session(
        actions=[w] * 6 + [w, w] + [stop, w, w, w] + [w] * 10,
        custom_options={**_JUDGE, "judge_timeout_ms": 400},
    ) as (harness, _):
        await send_audio(harness, turn_audio(3, 3))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        assert len(harness.port.submissions) == 2

        # One append: silence reaches the judge timeout (release), then the caller
        # barges in and finishes a new 4-frame utterance.
        await send_audio(harness, np.concatenate([silent(2), voiced(4, 0.3)]))
        assert orch.is_held is False

        # Quiet after that utterance starts its speculative reply.
        await send_audio(harness, silent(3))
        assert len(harness.port.submissions) == 4
        assert orch.is_held is True


# --------------------------------------------------------------------------- #
# Releases that do not come from a detector frame wait for the append         #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_judge_submit_failure_releases_after_the_append_that_started_it() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 30, custom_options=_JUDGE) as (harness, _):
        original_submit = harness.port.submit

        async def fail_judge(submission: Any) -> Any:
            if "judge-" in submission.context.request_id:
                raise RuntimeError("judge_busy")
            return await original_submit(submission)

        harness.port.submit = fail_judge  # type: ignore[method-assign]
        drain_events(harness)
        # The pause starts the speculative reply; the caller keeps talking in the same append.
        await send_audio(harness, np.concatenate([turn_audio(3, 3), voiced(2, 0.3)]))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held is False
        assert "response.created" not in _types(drain_events(harness))
        assert harness.runner.session.active_response_id is None
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 8 * FRAME_SAMPLES * 4

        # Without further speech, the judge failure releases the reply fail-open.
        await send_audio(harness, turn_audio(3, 3))
        assert orch.is_held is False
        assert "response.created" in _types(drain_events(harness))


# --------------------------------------------------------------------------- #
# Deleting one message of a merged turn drops the shared PCM                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_deleting_part_of_a_merged_turn_drops_its_pcm() -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": False, "lead_in": False},
    ) as (harness, _):
        await send_audio(harness, voiced(2, 0.2))
        await harness.run(Commit())
        await send_audio(harness, voiced(3, 0.3))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        sub = harness.port.submissions[-1]
        assert [len(a[0]) for a in sub.prompt["multi_modal_data"]["audio"]] == [5 * FRAME_SAMPLES]
        emit_reply(harness, sub.context.request_id, "Answer.", finished=True)
        await harness.settle()
        resp_id = harness.runner.session.last_response_id
        await harness.run(AckPlayback(response_id=resp_id, played_ms=200, committed_ms=200))

        history, item_ids = harness.runner.session.history_for_prompt()
        first_user = next(i for m, i in zip(history, item_ids) if m.get("role") == "user")
        harness.runner.session.delete_history_item(first_user)

        await send_audio(harness, voiced(1, 0.4))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        clips = harness.port.submissions[-1].prompt["multi_modal_data"]["audio"]
        assert [len(a[0]) for a in clips] == [FRAME_SAMPLES]


# --------------------------------------------------------------------------- #
# Invariants                                                                  #
# --------------------------------------------------------------------------- #


def _chunks(samples: np.ndarray, size: int) -> list[np.ndarray]:
    return [samples[i : i + size] for i in range(0, len(samples), size)]


async def _judge_turn_outcome(chunk_size: int) -> tuple[object, ...]:
    """Run one judge-endpointed turn with the judge answering after all audio arrived."""
    audio = np.concatenate([silent(6), turn_audio(3, 3), voiced(2, 0.3), silent(3)])
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 40, custom_options=_JUDGE) as (harness, _):
        drain_events(harness)
        for chunk in _chunks(audio, chunk_size):
            await send_audio(harness, chunk)
        mains = [s for s in harness.port.submissions if "judge-" not in s.context.request_id]
        judges = [s for s in harness.port.submissions if "judge-" in s.context.request_id]
        emit_reply(harness, mains[-1].context.request_id, "Answer.", finished=True)
        finish_stage0(harness, judges[-1].context.request_id, "yes")
        await harness.settle()
        events = drain_events(harness)
        return (
            [len(_prompt_audio(s)) for s in mains],
            len(judges),
            [m.get("role") for m in harness.runner.session.history],
            [ev.get("type") for ev in events if str(ev.get("type", "")).startswith("input_audio_buffer.")],
            "response.done" in _types(events),
            harness.runner.model_state.audio_buffer.pending_byte_count,
        )


@pytest.mark.asyncio
async def test_same_pcm_in_different_appends_gives_the_same_turn() -> None:
    expected = await _judge_turn_outcome(10**9)  # one append
    for chunk_size in (FRAME_SAMPLES, FRAME_SAMPLES // 2, 777, 3 * FRAME_SAMPLES + 5):
        assert await _judge_turn_outcome(chunk_size) == expected, chunk_size


@pytest.mark.asyncio
async def test_released_input_is_consumed_once() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 60, custom_options=_JUDGE) as (harness, _):
        await send_audio(harness, voiced(2, 0.2))
        await harness.run(Commit())  # committed, unanswered
        await _release_judge_turn(harness, "First.")
        await _release_judge_turn(harness, "Second.")
        session = harness.runner.session
        assert harness.runner.model_state.committed_audio_payload is None
        assert [m.get("role") for m in session.history].count("user") == 3
        assert [m.get("role") for m in session.history].count("assistant") == 2
        mains = [s for s in harness.port.submissions if "judge-" not in s.context.request_id]
        # Turn 1 answers the commit and its speech; turn 2 hears only its own speech.
        assert len(_prompt_audio(mains[1])) == 3 * FRAME_SAMPLES + 3 * FRAME_SAMPLES

        submitted = len(harness.port.submissions)
        drain_events(harness)
        await harness.run(CreateResponse())
        assert len(harness.port.submissions) == submitted
        assert "response.created" not in _types(drain_events(harness))


@pytest.mark.asyncio
async def test_shutdown_releases_every_submitted_request_and_timer() -> None:
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 40,
        custom_options={**_JUDGE, "think_first": True, "lead_in": True, "judge_request_timeout_s": 5.0},
        auto_shutdown=False,
    ) as (harness, _):
        await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        reply = orch._reply  # type: ignore[attr-defined]
        timer = reply.judge_timer
        assert timer is not None
        submitted = {s.context.request_id for s in harness.port.submissions}
        assert len(submitted) >= 2

        await harness.manager.shutdown()
        assert timer.cancelled()
        assert orch._reply is None  # type: ignore[attr-defined]
        for request_id in submitted:
            assert was_aborted(harness, request_id), request_id


def _buffer_frame_peaks(harness: Any) -> list[float]:
    payload, _ = harness.runner.model_state.audio_buffer.snapshot()
    if payload is None:
        return []
    pcm = np.frombuffer(base64.b64decode(str(payload["audio"])), dtype="<f4")
    return [round(float(np.abs(pcm[i : i + FRAME_SAMPLES]).max()), 2) for i in range(0, len(pcm), FRAME_SAMPLES)]


# --------------------------------------------------------------------------- #
# Speech that began while the judge decided stays with the caller's next turn #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_speech_started_before_judge_release_reaches_the_barge_in() -> None:
    w, stop = TurnAction.WAIT, TurnAction.STOP
    async with duplex_v0_session(actions=[w] * 14 + [stop] + [w] * 10, custom_options=_JUDGE) as (harness, _):
        await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        main, judge = harness.port.submissions[-2], harness.port.submissions[-1]
        # One voiced frame is below the withdrawal threshold: the reply stays held.
        await send_audio(harness, voiced(1, 0.11))
        assert orch.is_held
        emit_reply(harness, main.context.request_id, "Answer.", samples=48000, amp=0.3, finished=False)
        finish_stage0(harness, judge.context.request_id, "yes")
        await harness.settle()
        assert not orch.is_held

        await send_audio(harness, voiced(1, 0.22))
        await send_audio(harness, voiced(1, 0.33))  # STOP -> false-start barge-in
        assert harness.runner.session.history == ()
        assert _buffer_frame_peaks(harness)[-3:] == [0.11, 0.22, 0.33]


# --------------------------------------------------------------------------- #
# Deleting an unanswered commit removes its PCM from the pending turn         #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [0, 1])
async def test_deleting_an_unanswered_commit_drops_its_audio(deleted: int) -> None:
    async with duplex_v0_session(
        custom_options={"endpointing": "manual", "think_first": False, "lead_in": False},
    ) as (harness, _):
        await send_audio(harness, voiced(2, 0.2))
        await harness.run(Commit())
        await send_audio(harness, voiced(3, 0.3))
        await harness.run(Commit())
        _history, item_ids = harness.runner.session.history_for_prompt()
        assert len(item_ids) == 2
        reserved = harness.runner.session.pending_input_bytes
        await harness.run(DeleteItem(item_id=str(item_ids[deleted])))
        kept = 3 if deleted == 0 else 2
        assert reserved - harness.runner.session.pending_input_bytes == (5 - kept) * FRAME_SAMPLES * 4
        await harness.run(CreateResponse())

        sub = harness.port.submissions[-1]
        assert [len(a[0]) for a in sub.prompt["multi_modal_data"]["audio"]] == [kept * FRAME_SAMPLES]
        assert len([m for m in harness.runner.session.history if m.get("role") == "user"]) == 1


# --------------------------------------------------------------------------- #
# A client barge_in applies the model's interruption policy                   #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "history_roles", "buffer_frames"),
    [
        ({"false_start_ms": 2000}, [], 4),  # false start: the question returns to the buffer
        ({"false_start_ms": 80}, [], 0),  # default: question and answer are forgotten
        ({"false_start_ms": 80, "keep_interrupted": True}, ["user", "assistant"], 0),
    ],
)
async def test_client_barge_in_applies_the_interruption_policy(
    options: dict[str, object], history_roles: list[str], buffer_frames: int
) -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 10)],
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, **options},
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        emit_reply(harness, req_id, "alpha beta gamma delta", samples=48000, amp=0.3, finished=False)
        await harness.settle()
        resp_id = harness.runner.session.active_response_id
        assert resp_id is not None
        await harness.run(AckPlayback(response_id=resp_id, played_ms=500, committed_ms=500))

        await harness.run(BargeIn())
        assert [m.get("role") for m in harness.runner.session.history] == history_roles
        assert harness.runner.model_state.audio_buffer.pending_byte_count == buffer_frames * FRAME_SAMPLES * 4


# --------------------------------------------------------------------------- #
# Deleting input a held reply heard withdraws the reply                       #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_deleting_input_under_a_held_reply_withdraws_it() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 40, custom_options=_JUDGE) as (harness, _):
        await send_audio(harness, voiced(2, 0.2))
        await harness.run(Commit())
        _history, item_ids = harness.runner.session.history_for_prompt()
        await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        main, judge = harness.port.submissions[-2], harness.port.submissions[-1]
        assert len(_prompt_audio(main)) == 2 * FRAME_SAMPLES + 6 * FRAME_SAMPLES

        await harness.run(DeleteItem(item_id=str(item_ids[0])))
        assert not orch.is_held
        assert was_aborted(harness, main.context.request_id)
        drain_events(harness)
        finish_stage0(harness, judge.context.request_id, "yes")
        await harness.settle()
        assert "response.created" not in _types(drain_events(harness))
        assert harness.runner.session.history == ()


# --------------------------------------------------------------------------- #
# A client barge_in measures playback before turn detection resets            #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_client_barge_in_counts_audio_played_without_acks() -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 60)],
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, "false_start_ms": 2000},
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        emit_reply(harness, req_id, "alpha beta gamma delta", samples=96000, amp=0.3, finished=False)
        await harness.settle()
        orch = harness.runner.turn_orchestrator
        assert orch is not None
        for _ in range(40):  # 3.2 s of caller silence while the reply plays, no playback ACK
            await send_audio(harness, silent(1))
        assert orch._assistant_played_ms >= 2000  # type: ignore[attr-defined]

        await harness.run(BargeIn())
        # Not a false start: question and answer are forgotten and nothing returns to the buffer.
        assert harness.runner.session.history == ()
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 0


# --------------------------------------------------------------------------- #
# Rolling back a reply forgets every user item it answered                    #
# --------------------------------------------------------------------------- #


async def _answer_two_commits(harness: Any, *, speculative: bool) -> None:
    await send_audio(harness, voiced(2, 0.2))
    await harness.run(Commit())
    if speculative:
        await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
        main, judge = harness.port.submissions[-2], harness.port.submissions[-1]
        emit_reply(harness, main.context.request_id, "alpha beta", samples=48000, amp=0.3, finished=False)
        finish_stage0(harness, judge.context.request_id, "yes")
        await harness.settle()
    else:
        await send_audio(harness, voiced(3, 0.3))
        await harness.run(Commit())
        await harness.run(CreateResponse())
        main = harness.port.submissions[-1]
        emit_reply(harness, main.context.request_id, "alpha beta", samples=48000, amp=0.3, finished=False)
        await harness.settle()
    resp_id = harness.runner.session.active_response_id
    assert resp_id is not None
    await harness.run(AckPlayback(response_id=resp_id, played_ms=500, committed_ms=500))
    assert [m.get("role") for m in harness.runner.session.history].count("user") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("false_start_ms", [2000, 80])
async def test_rollback_forgets_every_answered_user_item(speculative: bool, false_start_ms: int) -> None:
    options = {**_JUDGE} if speculative else {"endpointing": "manual", "think_first": False, "lead_in": False}
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 40, custom_options={**options, "false_start_ms": false_start_ms}
    ) as (harness, _):
        await _answer_two_commits(harness, speculative=speculative)
        await harness.run(BargeIn())
        assert harness.runner.session.history == ()
        restored = harness.runner.model_state.audio_buffer.pending_byte_count
        if false_start_ms == 2000:
            # The whole question returns once: A, then B (and its trailing silence when held).
            expected = 2 + (6 if speculative else 3)
            assert restored == expected * FRAME_SAMPLES * 4
            assert _buffer_frame_peaks(harness)[:2] == [0.2, 0.2]
        else:
            assert restored == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("speculative", [False, True])
async def test_false_start_does_not_restore_deleted_answered_input(speculative: bool) -> None:
    options = {**_JUDGE} if speculative else {"endpointing": "manual", "think_first": False, "lead_in": False}
    async with duplex_v0_session(
        actions=[TurnAction.WAIT] * 40, custom_options={**options, "false_start_ms": 2000}
    ) as (harness, _):
        await _answer_two_commits(harness, speculative=speculative)
        history, item_ids = harness.runner.session.history_for_prompt()
        first_user = next(i for m, i in zip(history, item_ids) if m.get("role") == "user")
        await harness.run(DeleteItem(item_id=str(first_user)))

        await harness.run(BargeIn())
        assert harness.runner.session.history == ()
        # Only B returns: the deleted A is never replayed.
        peaks = _buffer_frame_peaks(harness)
        assert 0.2 not in peaks
        assert len(peaks) == (6 if speculative else 3)


# --------------------------------------------------------------------------- #
# A session.update while a reply is held withdraws the draft                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_session_update_withdraws_a_held_reply_planned_with_the_old_config() -> None:
    async with duplex_v0_session(actions=[TurnAction.WAIT] * 60, custom_options=_JUDGE, modalities=["text"]) as (
        harness,
        _,
    ):
        await send_audio(harness, np.concatenate([silent(6), turn_audio(3, 3)]))
        orch = harness.runner.turn_orchestrator
        assert orch is not None and orch.is_held
        main, judge = harness.port.submissions[-2], harness.port.submissions[-1]
        assert main.context.final_stage_id == 0

        await harness.run(UpdateSession(patch={"output_modalities": ["audio"]}))
        assert not orch.is_held
        assert was_aborted(harness, main.context.request_id)
        drain_events(harness)
        finish_stage0(harness, judge.context.request_id, "yes")
        await harness.settle()
        assert "response.created" not in _types(drain_events(harness))

        # The caller's turn is answered under the new config once the quiet runs out.
        await send_audio(harness, silent(20))
        answer = harness.port.submissions[-1]
        assert answer.context.request_id != main.context.request_id
        assert answer.context.final_stage_id == 1
        emit_reply(harness, answer.context.request_id, "Answer.", finished=True)
        await harness.settle()
        assert "response.done" in _types(drain_events(harness))


# --------------------------------------------------------------------------- #
# Clearing input keeps the playing reply's measured playback                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_clear_input_keeps_playback_measured_for_barge_in() -> None:
    async with duplex_v0_session(
        actions=[*START_ACTIONS, *([TurnAction.WAIT] * 60)],
        custom_options={"endpointing": "controller", "think_first": False, "lead_in": False, "false_start_ms": 2000},
    ) as (harness, _):
        await send_audio(harness, turn_audio())
        req_id = harness.port.submissions[0].context.request_id
        emit_reply(harness, req_id, "alpha beta gamma delta", samples=96000, amp=0.3, finished=False)
        await harness.settle()
        orch = harness.runner.turn_orchestrator
        assert orch is not None
        for _ in range(40):  # 3.2 s played, no playback ACK
            await send_audio(harness, silent(1))
        played = orch._assistant_played_ms  # type: ignore[attr-defined]
        assert played >= 2000

        await harness.run(ClearInput())
        assert orch._assistant_played_ms == played  # type: ignore[attr-defined]
        await harness.run(BargeIn())
        assert harness.runner.session.history == ()
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 0
