# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 turn policy on a real runner: endpointing, speculative replies, Think-First and barge-in."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import SESSION_ID
from tests.model_executor.models.duplex_v0.helpers import (
    DIRECT,
    JUDGE,
    STOP,
    S,
    ack,
    deltas,
    done_status,
    drain,
    duplex_v0_session,
    prompt_audio_samples,
    push,
    reply,
    send,
    silent,
    submission,
    types,
    user_items,
    voiced,
)
from vllm_omni.engine.duplex.commands import CancelResponse, CreateItem, CreateResponse, DeleteItem
from vllm_omni.engine.duplex.messages import CloseDuplexSessionMessage, DuplexSessionCommandMessage
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

W = None  # placeholder for readability in scripts below


def _wait(n: int) -> list:
    from tests.model_executor.models.duplex_v0.helpers import W as WAIT

    return [WAIT] * n


# --------------------------------------------------------------------------- #
# Controller endpointing                                                      #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_controller_start_commits_the_turn_and_answers_it() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        drain(harness)
        backend.actions = _wait(4) + [S]
        await send(harness, np.concatenate([silent(2), voiced(3)]))
        events = drain(harness)
        assert types(events).count("input_audio_buffer.committed") == 1
        assert "response.created" in types(events)
        main = submission(harness, "stage0-turn")
        assert prompt_audio_samples(main) == [3 * FRAME_SAMPLES]
        await reply(harness, main.context.request_id)
        assert done_status(drain(harness)) == ["completed"]


@pytest.mark.asyncio
async def test_a_text_only_turn_ends_at_stage_0() -> None:
    async with duplex_v0_session({**DIRECT, "think_first": True}, modalities=("text",)) as (harness, backend):
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3))
        main = submission(harness, "stage0-turn")
        assert main.prompt["additional_information"] == {"skip_token2wav": [True]}
        assert "<think>" not in main.prompt["prompt"][-12:]
        drain(harness)
        push(harness, 0, main.context.request_id, text="Paris.", finished=True)
        await harness.settle()
        events = drain(harness)
        # The session can speak, so the framework reports text as a transcript.
        assert deltas(events) == ["response.output_audio_transcript.delta"]
        assert done_status(events) == ["completed"]


@pytest.mark.asyncio
async def test_controller_start_needs_240_ms_of_speech() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        backend.actions = _wait(1) + [S]
        await send(harness, voiced(2))
        assert harness.port.submissions == []


@pytest.mark.asyncio
async def test_backchannel_while_the_reply_plays_keeps_it_and_buffers_nothing() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3))
        main = submission(harness, "stage0-turn")
        await reply(harness, main.context.request_id, finished=False)
        response_id = harness.runner.session.active_response_id
        drain(harness)
        await send(harness, voiced(4))  # "uh-huh": the controller says WAIT/BACKCHANNEL
        assert harness.runner.session.active_response_id == response_id
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 0
        # The controller heard the reply's own audio on its second stream.
        assert max(backend.own_rms[-4:]) > 0


# --------------------------------------------------------------------------- #
# Barge-in                                                                    #
# --------------------------------------------------------------------------- #


async def _command(harness, command) -> None:
    await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=command))
    await harness.settle()


async def _playing_turn(harness, backend, *, played_ms: int) -> str:
    backend.actions = _wait(2) + [S]
    await send(harness, voiced(3, amplitude=0.3))
    main = submission(harness, "stage0-turn")
    await reply(harness, main.context.request_id, "The capital is Paris.", audio=96_000)
    if played_ms:
        await ack(harness, played_ms)
    drain(harness)
    return main.context.request_id


@pytest.mark.asyncio
async def test_false_start_removes_the_turn_and_asks_the_question_again_with_the_new_words() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=500)
        # Onset frames, then the controller's STOP on the third.
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        events = drain(harness)
        assert "conversation.item.deleted" in types(events)
        assert not harness.runner.session.history
        # Question, the two onset frames, then the STOP frame itself.
        assert harness.runner.model_state.audio_buffer.pending_byte_count == (3 + 3) * FRAME_SAMPLES * 4

        backend.actions = [S]
        await send(harness, voiced(1))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [7 * FRAME_SAMPLES]


@pytest.mark.asyncio
async def test_barge_in_after_the_false_start_window_drops_the_turn_and_keeps_the_onset() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        assert not harness.runner.session.history
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_a_false_start_never_restores_a_question_the_client_deleted() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=500)
        ids = harness.runner.session.history_item_ids
        (question,) = [k for k, m in ids.items() if m.get("role") == "user"]
        await _command(harness, DeleteItem(item_id=question))
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        assert not harness.runner.session.history
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_a_false_start_of_a_reply_to_text_takes_the_text_turn_back() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        drain(harness)
        item = {"id": "txt1", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]}
        await _command(harness, CreateItem(item=item))
        await _command(harness, CreateResponse())
        main = submission(harness, "stage0-turn")
        assert "audio" not in main.prompt.get("multi_modal_data", {})
        await reply(harness, main.context.request_id, "Hello there.", audio=96_000)
        await ack(harness, 500)
        drain(harness)
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        assert "conversation.item.deleted" in types(drain(harness))
        assert not harness.runner.session.history
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_keep_interrupted_keeps_the_question_and_the_heard_answer() -> None:
    async with duplex_v0_session({**DIRECT, "keep_interrupted": True}) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        roles = [m.get("role") for m in harness.runner.session.history]
        assert roles == ["user", "assistant"]
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4


def _speech(frames: int) -> np.ndarray:
    """Distinct voiced samples, so a sample written twice or lost shows."""
    return np.random.default_rng(0).uniform(-0.3, 0.3, frames * FRAME_SAMPLES).astype(np.float32)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk_samples", [FRAME_SAMPLES // 2, FRAME_SAMPLES, 2 * FRAME_SAMPLES, 1000, 5 * FRAME_SAMPLES]
)
async def test_a_barge_in_keeps_the_same_speech_whatever_the_chunk_size(chunk_samples: int) -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        backend.actions = _wait(6) + [STOP]
        speech = _speech(7)
        await send(harness, speech, chunk_samples=chunk_samples)
        assert "conversation.item.deleted" in types(drain(harness))
        # Four onset frames before the STOP frame, then the STOP frame: every sample once.
        buffered = bytes(harness.runner.model_state.audio_buffer._buf)
        assert buffered == speech[2 * FRAME_SAMPLES :].tobytes()


@pytest.mark.asyncio
async def test_a_barge_in_writes_its_own_append_once() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        backend.actions = _wait(2) + [STOP]
        speech = _speech(3)
        await send(harness, speech, frame_by_frame=False)
        # Nothing was dropped before the append that barged in: it is the input, once.
        assert bytes(harness.runner.model_state.audio_buffer._buf) == speech.tobytes()


@pytest.mark.asyncio
async def test_a_barge_in_restores_the_dropped_remainder_of_the_previous_append() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        speech = _speech(3)
        # 1.5 frames are dropped as backchannel; the STOP frame starts with their remainder.
        backend.actions = _wait(1) + [STOP]
        cut = FRAME_SAMPLES + FRAME_SAMPLES // 2
        await send(harness, speech[:cut], frame_by_frame=False)
        await send(harness, speech[cut:], frame_by_frame=False)
        assert bytes(harness.runner.model_state.audio_buffer._buf) == speech.tobytes()


@pytest.mark.asyncio
async def test_a_false_start_keeps_an_earlier_question_whose_reply_was_cancelled() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        drain(harness)
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3, amplitude=0.3))
        await _command(harness, CancelResponse())
        (earlier,) = harness.runner.session.history_item_ids
        # The next turn reads the cancelled question too, but owns only its own.
        await _playing_turn(harness, backend, played_ms=500)
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [3 * FRAME_SAMPLES] * 2
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        assert list(harness.runner.session.history_item_ids) == [earlier]
        # Its question audio, then the onset, then the append that barged in.
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 6 * FRAME_SAMPLES * 4


# --------------------------------------------------------------------------- #
# Speculative replies (judge endpointing)                                     #
# --------------------------------------------------------------------------- #


async def _speculate(harness) -> tuple[str, str]:
    drain(harness)
    # 240 ms of speech, then 240 ms of quiet starts the held reply.
    await send(harness, np.concatenate([voiced(3), silent(3)]))
    return submission(harness, "stage0-turn").context.request_id, submission(harness, "plugin-judge").context.request_id


@pytest.mark.asyncio
async def test_held_reply_is_released_whole_by_the_judge_even_after_it_finished() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        main, judge = await _speculate(harness)
        judge_sub = submission(harness, "plugin-judge")
        assert judge_sub.context.final_stage_id == 0
        assert judge_sub.context.sampling_params[0].max_tokens == 1
        assert prompt_audio_samples(judge_sub) == [3 * FRAME_SAMPLES]
        await reply(harness, main)
        held = drain(harness)
        assert "response.created" in types(held)
        assert deltas(held) == [] and done_status(held) == []

        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        events = drain(harness)
        assert "response.output_audio.delta" in deltas(events)
        assert done_status(events) == ["completed"]
        assert not [k for k in harness.runner.session.request_resources if ".r.plugin-" in k[1]]


@pytest.mark.asyncio
async def test_judge_no_takes_the_turn_back_and_the_next_turn_hears_all_of_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        main, judge = await _speculate(harness)
        push(harness, 0, main, text="Par", finished=False)
        await harness.settle()
        push(harness, 0, judge, text="no", finished=True)
        await harness.settle()
        events = drain(harness)
        assert done_status(events) == ["cancelled"]
        assert "conversation.item.deleted" in types(events)
        assert deltas(events) == []
        assert user_items(harness) == []
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4

        await send(harness, np.concatenate([voiced(2), silent(3)]))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [5 * FRAME_SAMPLES]
        assert len(user_items(harness)) == 1


@pytest.mark.asyncio
async def test_speech_during_the_hold_withdraws_and_a_late_verdict_changes_nothing() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        _, judge = await _speculate(harness)
        drain(harness)
        await send(harness, voiced(2))  # 160 ms of renewed speech
        events = drain(harness)
        assert done_status(events) == ["cancelled"]
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 5 * FRAME_SAMPLES * 4

        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        assert deltas(drain(harness)) == []


@pytest.mark.asyncio
async def test_quiet_past_the_judge_timeout_releases_the_held_reply() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        main, _ = await _speculate(harness)
        await reply(harness, main, finished=False)
        drain(harness)
        await send(harness, silent(17))  # 3 + 17 frames = 1600 ms of quiet
        events = drain(harness)
        assert "response.output_audio.delta" in deltas(events)
        assert harness.runner.session.active_response_id is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "error"])
async def test_a_slow_or_failed_judge_releases_the_reply(failure: str) -> None:
    timeout_s = 0.5 if failure == "timeout" else 0
    async with duplex_v0_session({**JUDGE, "judge_request_timeout_s": timeout_s}) as (harness, _):
        main, judge = await _speculate(harness)
        await reply(harness, main, finished=False)
        assert deltas(drain(harness)) == []
        if failure == "timeout":
            await asyncio.sleep(timeout_s)
        else:
            harness.runner.on_stage_failure(0, RuntimeError("judge failed"), request_id=judge)
        await harness.settle()
        assert "response.output_audio.delta" in deltas(drain(harness))


# --------------------------------------------------------------------------- #
# Think-First and the lead-in                                                 #
# --------------------------------------------------------------------------- #

THINK = {"endpointing": "controller", "think_first": True, "lead_in": True}


async def _think_turn(harness, backend) -> str:
    drain(harness)
    backend.actions = _wait(2) + [S]
    await send(harness, voiced(3))
    phase1 = submission(harness, "stage0-turn")
    assert phase1.prompt["prompt"].endswith("<|BOT|>assistant\n<think>\n")
    assert harness.runner.plugin.prewarms_downstream_stages(phase1.context.request_id) is False
    return phase1.context.request_id


@pytest.mark.asyncio
async def test_lead_in_waits_for_quiet_then_phase2_answers_under_the_same_response() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        response_id = harness.runner.session.active_response_id
        lead_in = submission(harness, "plugin-leadin").context.request_id
        await reply(harness, lead_in, "Let me think about France.")
        assert deltas(drain(harness)) == []  # the caller stopped only 0 ms ago

        await send(harness, silent(15))  # 1200 ms of quiet: the lead-in plays
        events = drain(harness)
        assert "response.output_audio.delta" in deltas(events) and done_status(events) == []

        push(harness, 0, phase1, text="France's capital is Paris.", finished=True)
        await harness.settle()
        answer = submission(harness, "plugin-answer")
        assert answer.prompt["prompt"].endswith("<think>\nFrance's capital is Paris.</think>\n<tts_start>")
        await reply(harness, answer.context.request_id, "Paris.")
        events = drain(harness)
        assert done_status(events) == ["completed"]
        assert next(e for e in events if e["type"] == "response.done")["response"]["id"] == response_id  # type: ignore[index]
        assert not [k for k in harness.runner.session.request_resources if ".r.plugin-" in k[1]]


@pytest.mark.asyncio
async def test_phase1_ending_before_the_lead_in_plays_drops_the_lead_in() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        lead_in = submission(harness, "plugin-leadin").context.request_id
        push(harness, 0, phase1, text="Paris.", finished=True)
        await harness.settle()
        assert any(lead_in in ids and abort for ids, abort in harness.port.cleanups)
        submission(harness, "plugin-answer")


@pytest.mark.asyncio
async def test_barge_in_during_phase2_aborts_it() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        push(harness, 0, phase1, text="Paris.", finished=True)
        await harness.settle()
        answer = submission(harness, "plugin-answer").context.request_id
        await reply(harness, answer, finished=False)
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3))
        assert harness.runner.session.active_response_id is None
        assert any(answer in ids for ids, _ in harness.port.cleanups)


# --------------------------------------------------------------------------- #
# Session end                                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_closing_during_a_hold_leaves_no_requests_or_timers() -> None:
    async with duplex_v0_session({**JUDGE, "judge_request_timeout_s": 5.0}) as (harness, _):
        main, judge = await _speculate(harness)
        runner = harness.runner
        assert runner.plugin_requests._wakes
        await harness.manager.handle(CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID))
        await harness.settle()
        assert runner.plugin_requests._wakes == {}
        cleaned = {rid for ids, _ in harness.port.cleanups for rid in ids}
        assert {main, judge} <= cleaned
