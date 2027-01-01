# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 turn policy on a real runner: endpointing, speculative replies, Think-First and barge-in."""

from __future__ import annotations

import asyncio
from typing import Any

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
from vllm_omni.engine.duplex.commands import (
    BargeIn,
    CancelResponse,
    ClearInput,
    Commit,
    CreateItem,
    CreateResponse,
    DeleteItem,
)
from vllm_omni.engine.duplex.messages import CloseDuplexSessionMessage, DuplexSessionCommandMessage
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
        # The audio just before the caller spoke (up to 400 ms) is part of the turn.
        assert prompt_audio_samples(main) == [5 * FRAME_SAMPLES]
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
@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("audio_ends_first", [False, True])
async def test_a_reply_ends_once_with_all_its_text_whichever_stage_ends_first(
    think: bool, audio_ends_first: bool
) -> None:
    async with duplex_v0_session({"endpointing": "manual", "think_first": think, "lead_in": False}) as (harness, _):
        for _turn in range(2):
            drain(harness)
            events: list[dict[str, object]] = []
            await send(harness, voiced(3))
            await _command(harness, Commit(create_response=True))
            request = submission(harness, "stage0-turn").context.request_id
            if think:
                push(harness, 0, request, text="t", finished=True)
                await harness.settle()
                request = submission(harness, "plugin-answer").context.request_id
            push(harness, 0, request, text="Hello", finished=False)
            push(harness, 1, request, audio=4800, finished=False)
            ends: list[tuple[int, dict[str, Any]]] = [(0, {"text": " world."}), (1, {"audio": 2400})]
            for stage, last in reversed(ends) if audio_ends_first else ends:
                await harness.settle()
                events += drain(harness)
                assert done_status(events) == []
                push(harness, stage, request, finished=True, **last)
            await harness.settle()
            assert done_status(drain(harness)) == ["completed"]
            session = harness.runner.session
            assert session.playback_for_response(session.last_response_id).audio_complete
            await ack(harness, 10**6)
        answers = [m["content"] for m in harness.runner.session.history if m.get("role") == "assistant"]
        assert answers == ["Hello world."] * 2
        assert not harness.runner.plugin.data_plane._streams


@pytest.mark.asyncio
async def test_an_output_behind_a_failure_does_not_open_a_response() -> None:
    async with duplex_v0_session({"endpointing": "manual", "think_first": False}) as (harness, _):
        await send(harness, voiced(3))
        await _command(harness, Commit(create_response=True))
        main = submission(harness, "stage0-turn").context.request_id
        push(harness, 0, main, text="Hello", finished=False)
        harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=main)
        await harness.settle()
        events = drain(harness)
        assert types(events).count("response.created") == 1
        assert done_status(events) == ["failed"]
        assert harness.runner.session.active_response_id is None
        assert not harness.runner.plugin.data_plane._streams


@pytest.mark.asyncio
async def test_a_false_start_never_restores_a_question_the_client_deleted() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=500)
        ids = harness.runner.session.history_item_ids
        (question,) = [k for k, m in ids.items() if m.get("role") == "user"]
        await _command(harness, DeleteItem(item_id=question))
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        # Only audio in the input counts as the turn's speech.
        assert harness.runner.extension.turns.turn_taking._turn_voiced == 3
        assert not harness.runner.session.history
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_a_false_start_of_a_reply_to_text_removes_the_answer_and_keeps_the_text() -> None:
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
        assert list(harness.runner.session.history_item_ids) == ["txt1"]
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
        # Everything said since the onset, every sample once.
        assert bytes(harness.runner.model_state.audio_buffer._buf) == speech.tobytes()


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


@pytest.mark.asyncio
async def test_a_late_ack_never_brings_back_a_rolled_back_answer() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=0)
        backend.actions = _wait(2) + [STOP]
        await send(harness, voiced(3, amplitude=0.2))
        await ack(harness, 800)
        assert not harness.runner.session.history


@pytest.mark.asyncio
@pytest.mark.parametrize(("quiet", "carried"), [(0, True), (5, False)])
async def test_speech_over_the_end_of_a_reply_begins_the_next_turn(quiet: int, carried: bool) -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3))
        main = submission(harness, "stage0-turn").context.request_id
        await reply(harness, main, finished=False)
        speech = _speech(4)
        await send(harness, np.concatenate([speech, silent(quiet)]))
        await reply(harness, main, finished=True)
        await ack(harness, 10_000)
        after = np.random.default_rng(1).uniform(-0.3, 0.3, 4 * FRAME_SAMPLES).astype(np.float32)
        await send(harness, after)
        buffered = bytes(harness.runner.model_state.audio_buffer._buf)
        assert buffered == (speech.tobytes() if carried else b"") + after.tobytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("played_ms", [500, 2500])
async def test_a_client_barge_in_follows_the_same_policy_as_a_stop(played_ms: int) -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=played_ms)
        speech = _speech(2)
        await send(harness, speech)
        await _command(harness, BargeIn())
        assert not harness.runner.session.history
        assert harness.runner.session.active_response_id is None
        question = voiced(3, amplitude=0.3).tobytes() if played_ms < 2000 else b""
        assert bytes(harness.runner.model_state.audio_buffer._buf) == question + speech.tobytes()


@pytest.mark.asyncio
async def test_clearing_the_input_forgets_speech_heard_during_a_reply() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        await _playing_turn(harness, backend, played_ms=2500)
        await send(harness, _speech(2))
        await _command(harness, ClearInput())
        backend.actions = [STOP]
        stop = voiced(1, 0.2)
        await send(harness, stop)
        assert bytes(harness.runner.model_state.audio_buffer._buf) == stop.tobytes()


@pytest.mark.asyncio
async def test_clearing_the_input_starts_the_turn_over() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await send(harness, voiced(5))
        await _command(harness, ClearInput())
        drain(harness)
        await send(harness, np.concatenate([silent(25), voiced(1), silent(3)]))
        assert "error" not in types(drain(harness))
        assert harness.port.submissions == []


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
        assert prompt_audio_samples(judge_sub) == [6 * FRAME_SAMPLES]  # with the quiet it judges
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
async def test_judge_no_holds_the_reply_until_the_quiet_runs_out() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        main, judge = await _speculate(harness)
        await reply(harness, main)
        push(harness, 0, judge, text="no", finished=True)
        await harness.settle()
        await send(harness, silent(16))
        events = drain(harness)
        assert deltas(events) == [] and done_status(events) == []
        await send(harness, silent(1))  # 1600 ms of quiet
        events = drain(harness)
        assert "response.output_audio.delta" in deltas(events) and done_status(events) == ["completed"]
        assert "error" not in types(events)


@pytest.mark.asyncio
async def test_judge_no_then_more_speech_withdraws_and_the_next_turn_hears_all_of_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        main, judge = await _speculate(harness)
        push(harness, 0, main, text="Par", finished=False)
        push(harness, 0, judge, text="no", finished=True)
        await harness.settle()
        await send(harness, voiced(2))
        events = drain(harness)
        assert done_status(events) == ["cancelled"] and deltas(events) == []
        assert "conversation.item.deleted" in types(events)
        assert user_items(harness) == []
        await send(harness, silent(3))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [11 * FRAME_SAMPLES]
        assert len(user_items(harness)) == 1


@pytest.mark.asyncio
async def test_judge_no_releases_the_reply_on_a_timer_when_the_client_stops_sending() -> None:
    async with duplex_v0_session({**JUDGE, "judge_request_timeout_s": 0.2}) as (harness, _):
        main, judge = await _speculate(harness)
        await reply(harness, main)
        push(harness, 0, judge, text="no", finished=True)
        await harness.settle()
        assert deltas(drain(harness)) == []
        await asyncio.sleep(0.25)
        await harness.settle()
        assert done_status(drain(harness)) == ["completed"]


@pytest.mark.asyncio
async def test_speech_during_the_hold_withdraws_and_a_late_verdict_changes_nothing() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        _, judge = await _speculate(harness)
        drain(harness)
        await send(harness, voiced(2))  # 160 ms of renewed speech
        events = drain(harness)
        assert done_status(events) == ["cancelled"]
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 8 * FRAME_SAMPLES * 4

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
    timeout_s = 0.5 if failure == "timeout" else 60.0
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
async def test_a_short_thought_still_plays_the_lead_in_before_the_answer() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        push(harness, 0, phase1, text="Paris.", finished=True)
        await harness.settle()
        assert not [s for s in harness.port.submissions if "plugin-answer" in s.context.request_id]
        await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Let me think.")
        await reply(harness, submission(harness, "plugin-answer").context.request_id, "It is Paris.")
        assert deltas(drain(harness)) == []  # both wait for the caller's quiet
        await send(harness, silent(15))
        events = drain(harness)
        said = "".join(str(e["delta"]) for e in events if e["type"] == "response.output_audio_transcript.delta")
        assert said.index("Let me think.") < said.index("It is Paris.")
        assert done_status(events) == ["completed"]


@pytest.mark.asyncio
async def test_a_failed_lead_in_does_not_hold_the_answer() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        push(harness, 0, phase1, text="Paris.", finished=True)
        lead_in = submission(harness, "plugin-leadin").context.request_id
        harness.runner.on_stage_failure(0, RuntimeError("lead-in failed"), request_id=lead_in)
        await harness.settle()
        await reply(harness, submission(harness, "plugin-answer").context.request_id, "Paris.")
        assert done_status(drain(harness)) == ["completed"]


@pytest.mark.asyncio
async def test_a_client_that_sends_no_more_audio_gets_the_lead_in_and_answer_on_a_timer() -> None:
    async with duplex_v0_session({**THINK, "lead_in_after_ms": 200}) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Let me think.")
        push(harness, 0, phase1, text="Paris.", finished=True)
        await harness.settle()
        await reply(harness, submission(harness, "plugin-answer").context.request_id, "Paris.")
        assert deltas(drain(harness)) == []
        await asyncio.sleep(0.25)
        await harness.settle()
        assert done_status(drain(harness)) == ["completed"]


@pytest.mark.asyncio
async def test_a_failed_thought_ends_its_lead_in() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        lead_in = submission(harness, "plugin-leadin").context.request_id
        harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=phase1)
        await harness.settle()
        await send(harness, silent(16))
        drain(harness)
        await reply(harness, lead_in, "Let me think.")
        assert "response.created" not in types(drain(harness))
        assert not [k for k in harness.runner.session.request_resources if ".r.plugin-" in k[1]]


def test_thoughts_and_verdicts_are_sampled_without_the_spoken_penalty() -> None:
    from vllm.sampling_params import SamplingParams

    from tests.model_executor.models.duplex_v0.test_turn_states import _turns

    sampling = _turns().think_sampling(SamplingParams(top_p=0.9, repetition_penalty=1.05))
    assert (sampling.top_p, sampling.repetition_penalty) == (1.0, 1.0)


@pytest.mark.asyncio
async def test_barge_in_during_phase2_aborts_it() -> None:
    async with duplex_v0_session(THINK) as (harness, backend):
        phase1 = await _think_turn(harness, backend)
        push(harness, 0, phase1, text="Paris.", finished=True)
        await harness.settle()
        await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Let me think.")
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
@pytest.mark.parametrize("endpointing", ["judge", "controller"])
async def test_every_think_first_turn_of_a_session_is_answered(endpointing: str) -> None:
    async with duplex_v0_session({**THINK, "endpointing": endpointing}) as (harness, backend):
        for turn in range(3):
            if endpointing == "controller":
                phase1 = await _think_turn(harness, backend)
            else:
                phase1, judge = await _speculate(harness)
                push(harness, 0, judge, text="yes", finished=True)
                await harness.settle()
            await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Let me think.")
            push(harness, 0, phase1, text="A thought.", finished=True)
            await harness.settle()
            await reply(harness, submission(harness, "plugin-answer").context.request_id, f"Answer {turn}.")
            await send(harness, silent(16))
            events = drain(harness)
            assert done_status(events) == ["completed"], turn
            assert "response.output_audio.delta" in deltas(events), turn
            await ack(harness, 10_000)
            # One message, as upstream stores it: the lead-in, a space, the answer.
            assert harness.runner.session.history[-1]["content"] == f"Let me think. Answer {turn}."


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["client", "controller", "client during the hold"])
async def test_a_reply_stopped_while_the_caller_is_quiet_stays_stopped(how: str) -> None:
    async with duplex_v0_session(JUDGE) as (harness, backend):
        main, judge = await _speculate(harness)
        if how != "client during the hold":
            push(harness, 0, judge, text="yes", finished=True)
            await harness.settle()
            await reply(harness, main, finished=False)
            await send(harness, silent(20))
        if how == "controller":
            backend.actions = [STOP]
            await send(harness, silent(1))
        else:
            await _command(harness, BargeIn())
        assert harness.runner.session.active_response_id is None
        submitted = len(harness.port.submissions)
        await send(harness, silent(30))
        assert len(harness.port.submissions) == submitted
        # New words ask the question again, together with them.
        await send(harness, np.concatenate([voiced(2), silent(3)]))
        (samples,) = prompt_audio_samples(submission(harness, "stage0-turn"))
        assert samples > 36 * FRAME_SAMPLES and len(harness.port.submissions) == submitted + 2


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["controller", "client"])
async def test_an_interruption_before_the_turn_is_planned_leaves_the_previous_turn_alone(how: str) -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3))
        await reply(harness, submission(harness, "stage0-turn").context.request_id)
        await ack(harness, 10_000)
        await send(harness, silent(6))
        answered = [dict(message) for message in harness.runner.session.history]
        assert len(answered) == 2
        plugin = harness.runner.plugin
        plan, gate = plugin.prepare_append_plan, asyncio.Event()

        async def slow_plan(**kwargs):
            await gate.wait()
            return await plan(**kwargs)

        plugin.prepare_append_plan = slow_plan
        backend.actions = _wait(3) + [S]
        await send(harness, voiced(4))
        if how == "controller":
            backend.actions = _wait(2) + [STOP]
            await send(harness, voiced(3))
        else:
            await _command(harness, BargeIn())
        gate.set()
        await harness.settle()
        assert [dict(message) for message in harness.runner.session.history[:2]] == answered
        onset = 3 if how == "controller" else 0
        assert harness.runner.model_state.audio_buffer.pending_byte_count == onset * FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_a_stop_scored_while_the_reply_fails_keeps_what_the_caller_said() -> None:
    async with duplex_v0_session(DIRECT) as (harness, backend):
        backend.actions = _wait(2) + [S]
        await send(harness, voiced(3))
        # No audio was sent yet, so the session is idle as soon as the reply fails.
        main = submission(harness, "stage0-turn").context.request_id
        speech = _speech(3)
        backend.actions = _wait(2) + [STOP]
        await send(harness, speech[: 2 * FRAME_SAMPLES])
        turns = harness.runner.extension.turns
        score = turns.on_audio

        async def score_while_failing(*args, **kwargs):
            decided = await score(*args, **kwargs)
            harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=main)
            return decided

        turns.on_audio = score_while_failing
        await send(harness, speech[2 * FRAME_SAMPLES :])
        assert done_status(drain(harness)) == ["failed"]
        assert bytes(harness.runner.model_state.audio_buffer._buf).endswith(speech.tobytes())


def test_a_judge_without_a_time_limit_is_refused() -> None:
    with pytest.raises(DuplexRuntimeConfigError, match="judge_request_timeout_s"):
        DuplexV0Options.from_custom_options({"judge_request_timeout_s": 0})


@pytest.mark.asyncio
async def test_closing_during_a_hold_leaves_no_requests_or_timers() -> None:
    async with duplex_v0_session({**JUDGE, "judge_request_timeout_s": 5.0}) as (harness, _):
        main, judge = await _speculate(harness)
        runner = harness.runner
        assert runner.extension.requests._wakes
        await harness.manager.handle(CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID))
        await harness.settle()
        assert runner.extension.requests._wakes == {}
        cleaned = {rid for ids, _ in harness.port.cleanups for rid in ids}
        assert {main, judge} <= cleaned
