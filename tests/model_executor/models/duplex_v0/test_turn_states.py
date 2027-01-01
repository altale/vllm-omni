# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 turn-state boundaries: speculation ownership, request identity, action order."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams

from tests.model_executor.models.duplex_v0.helpers import (
    JUDGE,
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
    voiced,
)
from vllm_omni.engine.duplex.commands import CancelResponse, CreateItem, DeleteItem, TruncateItem, UpdateSession
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.engine.duplex.session.helpers import advance_barge_in_epoch
from vllm_omni.engine.duplex.turn_controller import TurnControllerEvent
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES
from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options
from vllm_omni.model_executor.models.duplex_v0.requests import TurnRequest, is_plugin_request
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking, TurnTakingConfig
from vllm_omni.model_executor.models.duplex_v0.turns import AudioDecision, DuplexV0Turns, TurnContext

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "duplex-test"


# --------------------------------------------------------------------------- #
# Speculation: the policy alone knows whether a reply is held                 #
# --------------------------------------------------------------------------- #


def _turns(**options: object) -> DuplexV0Turns:
    opts = DuplexV0Options(**{"endpointing": "judge", "think_first": False, "lead_in": False, **options})
    return DuplexV0Turns(
        options=opts,
        data_plane=DuplexV0DataPlane(lambda *a: None),
        turn_taking=DuplexV0TurnTaking(backend=None, config=TurnTakingConfig(mode="judge")),
        post=lambda steps: None,
    )


def _context() -> TurnContext:
    return TurnContext(
        system_prompt="",
        messages=[{"role": "user", "content": [{"type": "audio"}]}],
        audios=[],
        sampling=SamplingParams(),
        projection=DuplexDataPlaneContext(response_format="wav", modalities=("text", "audio")),
    )


async def _audio(turns: DuplexV0Turns, samples: np.ndarray, *, items: set[str], epoch: int = 0) -> AudioDecision:
    # A response runs from the commit on, and the turn's audio leaves the input buffer with it.
    replying = turns.turn is not None or turns.speculation is not None
    return await turns.on_audio(
        samples,
        assistant_playing=replying,
        played_ms=0,
        response_id=None,
        epoch=epoch,
        user_item_ids=frozenset(items),
        buffered=False,
    )


def _start(turns: DuplexV0Turns, request_id: str, items: tuple[str, ...], *, epoch: int = 0) -> list:
    question = ((items[-1] if items else None, b"q" * 4),)
    return turns.start_turn(
        request_id,
        epoch=epoch,
        user_item_ids=items,
        read_items=frozenset(items),
        question=question,
        context=_context(),
        think=False,
    )


def _tags(steps: list) -> list[str]:
    return [r.tag for step in steps for r in step.get("submit", ())]


@pytest.mark.asyncio
async def test_a_speculative_commit_that_added_no_item_does_not_hold_a_later_turn() -> None:
    turns = _turns()
    result = await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    assert result.commit and turns.holding
    # The commit created nothing (for example it was refused): the next append forgets it.
    await _audio(turns, silent(1), items=set())
    assert turns.speculation is None and not turns.holding
    steps = _start(turns, "r1", ("u1",))
    assert turns.turn is not None and not turns.turn.held
    assert _tags(steps) == []


@pytest.mark.asyncio
async def test_a_turn_planned_for_an_earlier_commit_does_not_claim_the_speculation() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items={"u0"})
    # A turn for u0 (committed before the speculation) is planned late.
    _start(turns, "r0", ("u0",))
    assert turns.turn is not None and not turns.turn.held
    assert turns.speculation is not None
    steps = _start(turns, "r1", ("u1",))
    assert turns.turn is not None and turns.turn.held and _tags(steps) == ["judge"]
    assert steps[0] == {"turn": "r0", "end": True}


@pytest.mark.asyncio
async def test_speech_before_the_turn_is_planned_takes_the_turn_back_when_it_is() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    await _audio(turns, voiced(1, 0.2), items={"u1"})  # the commit added u1, then the caller went on
    result = await _audio(turns, voiced(1, 0.3), items={"u1"})
    # The withdrawing append is written; the one before it was dropped and comes back with the question.
    assert not turns.holding and result.is_speech
    steps = _start(turns, "r1", ("u1",))
    onset = {"pcm": voiced(1, 0.2).astype("<f4").tobytes()}
    assert steps == [
        {
            "turn": "r1",
            "end": True,
            "rollback": {"item_ids": ["u1"], "audio": [{"pcm": b"q" * 4, "item_id": "u1"}, onset]},
        },
    ]
    # Until that rollback ran, the caller's words are input, not a barge-in, and nothing else is committed.
    result = await _audio(turns, np.concatenate([voiced(3), silent(3)]), items={"u1"})
    assert result.overlap["action"] == "listen" and not result.commit
    await _audio(turns, silent(1), items=set(), epoch=1)
    assert turns.turn is None


@pytest.mark.asyncio
async def test_quiet_running_out_before_the_turn_is_planned_starts_it_unheld() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    await _audio(turns, silent(17), items={"u1"})
    steps = _start(turns, "r1", ("u1",))
    assert turns.turn is not None and not turns.turn.held and _tags(steps) == []


@pytest.mark.asyncio
async def test_a_newer_epoch_drops_the_planned_turn() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    _start(turns, "r1", ("u1",))
    assert turns.holding
    result = await _audio(turns, silent(1), items={"u1"}, epoch=1)
    assert turns.turn is None and not turns.holding
    assert result.steps == [{"turn": "r1", "end": True}]


@pytest.mark.asyncio
async def test_results_of_another_turn_never_reach_the_current_turn() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    _start(turns, "r1", ("u1",))
    assert turns.on_request_output("r0", "judge", None, finished=True, error=None) is None
    assert turns.on_wake("r0", "judge") is None
    assert turns.turn is not None and turns.turn.held


@pytest.mark.asyncio
async def test_one_append_keeps_its_decisions_in_order() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    _start(turns, "r1", ("u1",))
    # Renewed speech withdraws the held turn, then the next pause speculates again.
    result = await _audio(turns, np.concatenate([voiced(2), silent(3)]), items={"u1"})
    assert [step.get("rollback", {}).get("item_ids") for step in result.steps] == [["u1"]]
    assert result.commit
    assert turns.speculation is not None and turns.speculation.known_items == {"u1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(20))
async def test_every_sample_is_kept_at_most_once_and_in_order(seed: int) -> None:
    """Random speech, chunk sizes and replies: what the session writes is the caller's audio, without repeats."""
    rng = np.random.default_rng(seed)
    loud = np.repeat(rng.random(120) < 0.5, FRAME_SAMPLES)
    position = np.arange(loud.size, dtype=np.float64)
    # Each sample carries its position; the offset makes a frame voiced.
    audio = (position * 1e-7 + np.where(loud, 0.2, 0.0)).astype(np.float32)
    scorer = DuplexV0TurnTaking(backend=None, config=TurnTakingConfig(mode="judge"))
    kept: list[np.ndarray] = []
    playing = held = buffered = False
    offset = 0
    while offset < audio.size:
        size = int(rng.integers(1, 6 * FRAME_SAMPLES))
        chunk = audio[offset : offset + size]
        index = np.arange(offset, offset + chunk.size)
        scored = await scorer.step(chunk, assistant_playing=playing, held=held, buffered=buffered)
        if scored.before.size:
            # Audio returned with a written append is the stretch right before it.
            assert scored.written
            np.testing.assert_array_equal(scored.before, audio[offset - scored.before.size : offset])
            kept.append(np.arange(offset - scored.before.size, offset))
        if scored.written:
            kept.append(index)
        buffered = scored.written
        for out in scored.outputs:
            if out.event is TurnControllerEvent.EAGER_END:
                held, buffered = True, False
            elif out.event is TurnControllerEvent.TURN_END:
                playing, held, buffered = True, False, False
            elif out.event in (TurnControllerEvent.RESUMED, TurnControllerEvent.TAKEN):
                playing = held = False
                buffered = True
        if playing and rng.random() < 0.1:
            playing = False  # the reply ended by itself
        offset += chunk.size
    positions = np.concatenate(kept)
    assert (np.diff(positions) > 0).all()


# --------------------------------------------------------------------------- #
# Plugin requests on a real runner                                            #
# --------------------------------------------------------------------------- #


def _spy(harness) -> list[tuple]:
    calls: list[tuple] = []
    turns = harness.runner.extension.turns
    original = turns.on_request_output

    def record(turn, tag, output, *, finished, error):
        calls.append((turn, tag, finished, type(error).__name__ if error is not None else None))
        return original(turn, tag, output, finished=finished, error=error)

    turns.on_request_output = record
    return calls


def _probe(tag: str) -> TurnRequest:
    return TurnRequest(tag, 0, {"prompt": "x"})


def _live(harness) -> list[str]:
    return [rid for _, rid in harness.runner.session.request_resources if ".r.plugin-" in rid]


@pytest.mark.asyncio
async def test_a_failed_submit_is_released_and_reported_after_the_actions_that_made_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        harness.port.fail_submit = RuntimeError("stage0_busy")
        await runner.extension.apply(
            [
                {"turn": "g", "submit": [_probe("a")], "wake_after_s": {"t": 30}},
                {"turn": "g", "cancel_wakes": ["other"]},
            ]
        )
        # Nothing re-entered the turn policy; the later actions of the batch ran.
        assert calls == [] and "t" in runner.extension.requests._wakes
        assert _live(harness) == []
        await harness.settle()
        assert calls == [("g", "a", True, "RuntimeError")]


@pytest.mark.asyncio
async def test_a_failed_submit_of_a_retired_epoch_never_reaches_the_turn_policy() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        harness.port.fail_submit = RuntimeError("stage0_busy")
        await runner.extension.apply([{"turn": "g", "submit": [_probe("a")]}])
        # A cancel ahead of the failure on the mailbox retired the epoch it was submitted in.
        advance_barge_in_epoch(runner.session)
        await harness.settle()
        assert calls == []
        assert _live(harness) == []


@pytest.mark.asyncio
async def test_a_new_turn_ends_the_previous_one_and_late_steps_of_that_one_change_nothing() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        runner = harness.runner
        await runner.extension.apply([{"turn": "t1", "submit": [_probe("a")], "wake_after_s": {"t": 30}}])
        await runner.extension.apply([{"turn": "t2", "submit": [_probe("a")], "wake_after_s": {"t": 30}}])
        first, second = (s.context.request_id for s in harness.port.submissions[-2:])
        assert _live(harness) == [second]
        assert any(first in ids and abort for ids, abort in harness.port.cleanups)
        await runner.extension.apply(
            [{"turn": "t1", "end": True, "cancel_wakes": ["t"]}, {"turn": "t1", "release": ["a"]}]
        )
        assert _live(harness) == [second] and list(runner.extension.requests._wakes) == ["t"]
        await runner.extension.apply([{"turn": "t2", "end": True}])
        assert _live(harness) == [] and runner.extension.requests._wakes == {}


@pytest.mark.asyncio
async def test_a_request_that_cannot_be_planned_reports_its_error() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        runner = harness.runner
        calls = _spy(harness)
        await runner.extension.apply([{"turn": "t1", "submit": [TurnRequest("a", 9, {"prompt": "x"})]}])
        await harness.settle()
        assert calls[0][:2] == ("t1", "a") and _live(harness) == []


@pytest.mark.asyncio
async def test_a_released_or_retired_request_never_reaches_the_turn_policy() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))  # a response is active
        await runner.extension.apply([{"turn": "g", "submit": [_probe("a"), _probe("b")]}])
        a, b = (s.context.request_id for s in harness.port.submissions[-2:])
        # a's output is on the mailbox when its tag is released.
        push(harness, 0, a, text="x", finished=True)
        await runner.extension.apply([{"turn": "g", "release": ["a"]}])
        await harness.settle()
        # b's output arrives after a cancel retired its epoch.
        epoch = runner.session.epoch
        await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=CancelResponse()))
        await harness.settle()
        assert runner.session.epoch > epoch
        push(harness, 0, b, text="x", finished=True)
        await harness.settle()
        assert [c for c in calls if c[0] == "g"] == []


@pytest.mark.asyncio
async def test_posted_steps_and_timers_of_a_retired_epoch_change_nothing() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        runner = harness.runner
        wakes: list[tuple[str, str]] = []
        runner.extension.turns.on_wake = lambda turn, tag: wakes.append((turn, tag))
        await runner.extension.apply([{"turn": "g", "wake_after_s": {"t": 0.01}}])
        runner.extension.post([{"turn": "g", "submit": [_probe("a")]}])
        before = len(harness.port.submissions)
        advance_barge_in_epoch(runner.session)
        await asyncio.sleep(0.03)
        await harness.settle()
        assert wakes == [] and len(harness.port.submissions) == before


@pytest.mark.asyncio
async def test_an_aborted_request_leaves_no_stream_record() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        runner = harness.runner
        await runner.extension.apply([{"turn": "g", "submit": [_probe("a")]}])
        request_id = harness.port.submissions[-1].context.request_id
        runner.plugin.data_plane.stream(request_id)  # as its first output does
        await runner.extension.apply([{"turn": "g", "end": True}])
        assert request_id not in runner.plugin.data_plane._streams


@pytest.mark.asyncio
async def test_cancelling_a_held_reply_ends_its_turn_and_its_judge() -> None:
    async with duplex_v0_session({**JUDGE, "judge_request_timeout_s": 0.2}) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        judge = submission(harness, "plugin-judge").context.request_id
        await reply(harness, main, finished=False)
        await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=CancelResponse()))
        await harness.settle()
        drain(harness)
        await asyncio.sleep(0.25)  # past the judge timeout
        await harness.settle()
        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        await send(harness, silent(2))
        assert deltas(drain(harness)) == []
        turns = harness.runner.extension.turns
        assert turns.turn is None and not turns.holding
        assert harness.runner.extension.requests._wakes == {}


@pytest.mark.asyncio
async def test_withdrawing_and_speculating_again_in_one_append_answers_everything_said() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        first_judge = submission(harness, "plugin-judge").context.request_id
        drain(harness)
        # One append: renewed speech, then another 240 ms pause.
        await send(harness, np.concatenate([voiced(2), silent(3)]), frame_by_frame=False)
        events = drain(harness)
        assert done_status(events) == ["cancelled"]
        second = submission(harness, "stage0-turn")
        # The withdrawn question (3 voiced, 3 quiet frames), then all of this append.
        assert prompt_audio_samples(second) == [11 * FRAME_SAMPLES]
        assert submission(harness, "plugin-judge").context.request_id != first_judge
        assert any(first_judge in ids for ids, _ in harness.port.cleanups)
        assert harness.runner.extension.turns.turn is not None
        assert harness.runner.extension.turns.turn.held


# --------------------------------------------------------------------------- #
# Client edits and the audio a rollback restores                              #
# --------------------------------------------------------------------------- #


async def _command(harness, command) -> None:
    await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=command))
    await harness.settle()


def _text_item(item_id: str, text: str = "Also, in French?") -> dict[str, object]:
    return {"id": item_id, "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _item_ids(harness, role: str) -> list[str]:
    session = harness.runner.session
    return [k for k, m in session.history_item_ids.items() if m.get("role") == role]


@pytest.mark.asyncio
async def test_a_user_item_added_during_the_hold_withdraws_the_stale_reply() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        judge = submission(harness, "plugin-judge").context.request_id
        await reply(harness, main, finished=False)
        drain(harness)
        await _command(harness, CreateItem(item=_text_item("txt1")))
        events = drain(harness)
        assert done_status(events) == ["cancelled"]
        assert _item_ids(harness, "user") == ["txt1"]
        # The question comes back and is asked again with the new text.
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 6 * FRAME_SAMPLES * 4
        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        assert deltas(drain(harness)) == []
        assert harness.runner.extension.turns.turn is None


@pytest.mark.asyncio
async def test_deleting_the_held_question_withdraws_it_without_its_audio() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        await reply(harness, main, finished=False)
        drain(harness)
        (question,) = _item_ids(harness, "user")
        await _command(harness, DeleteItem(item_id=question))
        assert done_status(drain(harness)) == ["cancelled"]
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 0
        # The deleted question no longer counts toward a turn: quiet commits nothing.
        submitted = len(harness.port.submissions)
        await send(harness, silent(25))
        assert len(harness.port.submissions) == submitted
        assert _item_ids(harness, "user") == []


@pytest.mark.asyncio
async def test_a_turn_cancelled_before_its_answer_keeps_its_own_audio() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(20)]))  # released by quiet
        first = submission(harness, "stage0-turn").context.request_id
        await _command(harness, CancelResponse())
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        second = submission(harness, "stage0-turn")
        assert second.context.request_id != first
        # Both questions, each with its own audio: the first one's is not in this commit.
        assert prompt_audio_samples(second) == [6 * FRAME_SAMPLES, 7 * FRAME_SAMPLES]


@pytest.mark.asyncio
async def test_a_dropped_speculation_does_not_trim_older_audio_from_the_history() -> None:
    async with duplex_v0_session({**JUDGE, "max_history_turns": 1}) as (harness, _):
        drain(harness)
        # Turn A, answered.
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        a_main = submission(harness, "stage0-turn").context.request_id
        a_judge = submission(harness, "plugin-judge").context.request_id
        push(harness, 0, a_judge, text="yes", finished=True)
        await reply(harness, a_main)
        await ack(harness, 10_000)
        # Turn B, cancelled while held: it stays unanswered.
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        await _command(harness, CancelResponse())
        (_, b_item) = _item_ids(harness, "user")
        # Turn C: its prompt holds A, B and C, capped to the last two clips.
        await send(harness, np.concatenate([voiced(5), silent(3)]))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [7 * FRAME_SAMPLES, 8 * FRAME_SAMPLES]
        await send(harness, voiced(2))  # C is withdrawn
        await _command(harness, DeleteItem(item_id=b_item))
        await send(harness, silent(3))
        # A is back in the window once B is gone.
        clips = prompt_audio_samples(submission(harness, "stage0-turn"))
        assert len(clips) == 2 and clips[0] == 6 * FRAME_SAMPLES


@pytest.mark.asyncio
async def test_promoted_events_from_the_control_plane_hook_reach_the_client() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(20)]))  # released by quiet
        main = submission(harness, "stage0-turn").context.request_id
        drain(harness)
        plugin = harness.runner.plugin

        async def promote(*args, **kwargs):
            return {"promoted_model_events": [{"text": "Early reply!", "data_plane_request_id": main}]}

        plugin.step_control_plane_audio = promote
        await send(harness, silent(1))
        assert "response.output_audio_transcript.delta" in deltas(drain(harness))


# --------------------------------------------------------------------------- #
# Ownership: a rollback takes back only what its turn owns                    #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_withdrawal_keeps_an_earlier_question_whose_reply_was_cancelled() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(20)]))  # released by quiet
        await _command(harness, CancelResponse())
        (earlier,) = _item_ids(harness, "user")
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        second = submission(harness, "stage0-turn")
        assert len(prompt_audio_samples(second)) == 2  # the prompt reads both questions
        await send(harness, voiced(2))
        # Only the held turn's own question is taken back, with its audio.
        assert _item_ids(harness, "user") == [earlier]
        pending = prompt_audio_samples(second)[-1] + 2 * FRAME_SAMPLES
        assert harness.runner.model_state.audio_buffer.pending_byte_count == pending * 4


@pytest.mark.asyncio
async def test_deleting_an_answered_exchange_the_held_reply_read_withdraws_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        push(harness, 0, submission(harness, "plugin-judge").context.request_id, text="yes", finished=True)
        await reply(harness, main)
        await ack(harness, 10_000)
        (answered,) = _item_ids(harness, "user")
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        drain(harness)
        await _command(harness, DeleteItem(item_id=answered))
        assert done_status(drain(harness)) == ["cancelled"]
        # The question is asked again after the quiet, without the deleted audio.
        await send(harness, silent(20))
        assert len(prompt_audio_samples(submission(harness, "stage0-turn"))) == 1


@pytest.mark.asyncio
async def test_truncating_an_answer_the_held_reply_read_withdraws_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        push(harness, 0, submission(harness, "plugin-judge").context.request_id, text="yes", finished=True)
        await reply(harness, main, "Paris.")
        await ack(harness, 10_000)
        (answer,) = _item_ids(harness, "assistant")
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        assert "Paris." in submission(harness, "stage0-turn").prompt["prompt"]
        drain(harness)
        await _command(harness, TruncateItem(item_id=answer, content_index=0, audio_end_ms=0))
        assert done_status(drain(harness)) == ["cancelled"]
        await send(harness, silent(20))
        assert "Paris." not in submission(harness, "stage0-turn").prompt["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("modalities", [["text"], ["text", "audio"]])
async def test_new_session_settings_withdraw_a_held_reply(modalities: list[str]) -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        drain(harness)
        changed = modalities != ["text", "audio"]
        await _command(harness, UpdateSession(patch={"modalities": modalities}))
        assert done_status(drain(harness)) == (["cancelled"] if changed else [])
        await send(harness, silent(20))
        text_only = submission(harness, "stage0-turn").prompt.get("additional_information") is not None
        assert text_only is changed


@pytest.mark.asyncio
async def test_a_withdrawal_keeps_text_the_client_created() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await _command(harness, CreateItem(item=_text_item("ctx", "My order number is 4471.")))
        await send(harness, np.concatenate([voiced(3), silent(3), voiced(2)]))
        assert _item_ids(harness, "user") == ["ctx"]
        await send(harness, silent(3))
        assert "4471" in submission(harness, "stage0-turn").prompt["prompt"]


@pytest.mark.asyncio
async def test_deleting_part_of_a_held_question_takes_it_back_with_the_rest_of_its_audio() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    question = (("u1", b"a" * 4), ("u2", b"b" * 4))
    items = ("u1", "u2")
    turns.start_turn(
        "r1",
        epoch=0,
        user_item_ids=items,
        read_items=frozenset(items),
        question=question,
        context=_context(),
        think=False,
    )
    assert turns.turn is not None and turns.turn.held
    voiced_before = turns.turn_taking._turn_voiced
    steps = turns.on_conversation_edited(
        {"u1": {"role": "user"}, "u2": {"role": "user"}}, {"u2": {"role": "user"}}, settings_changed=False
    )
    rollback = {
        "item_ids": ["u1", "u2"],
        "audio": [{"pcm": b"a" * 4, "item_id": "u1"}, {"pcm": b"b" * 4, "item_id": "u2"}],
    }
    assert steps == [{"turn": "r1", "end": True, "rollback": rollback}]
    # u2's audio comes back, so the caller's turn goes on with it.
    assert turns.turn_taking._turn_voiced >= voiced_before


@pytest.mark.asyncio
async def test_a_rollback_restores_only_the_audio_of_items_that_still_exist() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await _command(harness, CreateItem(item=_text_item("kept")))
        runner = harness.runner
        audio = [{"pcm": b"\x01" * 8, "item_id": "gone"}, {"pcm": b"\x02" * 8, "item_id": "kept"}, {"pcm": b"\x03" * 8}]
        await runner.extension.apply([{"turn": "g", "rollback": {"item_ids": ["kept"], "audio": audio}}])
        assert bytes(runner.model_state.audio_buffer._buf) == b"\x02" * 8 + b"\x03" * 8
        assert _item_ids(harness, "user") == []
        # Restored audio is accounted as input again.
        state = harness.runner.model_state
        buffered = state.audio_buffer.pending_byte_count + state.committed_audio_reserved_bytes
        assert harness.runner.session.pending_input_bytes == buffered > 0


# --------------------------------------------------------------------------- #
# A response that ends takes its turn with it                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_withdrawal_that_lands_before_the_turn_is_planned_still_rolls_it_back() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        plugin = harness.runner.plugin
        plan, gate = plugin.prepare_append_plan, asyncio.Event()

        async def slow_plan(**kwargs):
            await gate.wait()
            return await plan(**kwargs)

        plugin.prepare_append_plan = slow_plan
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        await send(harness, voiced(2))
        gate.set()
        await harness.settle()
        # The append task is not stuck in its own cancellation, and the turn goes on.
        assert not harness.runner.tasks.append_tasks
        assert _item_ids(harness, "user") == [] and harness.runner.session.active_response_id is None
        await send(harness, silent(3))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [11 * FRAME_SAMPLES]


@pytest.mark.asyncio
async def test_a_pause_inside_one_append_commits_nothing() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await send(harness, np.concatenate([voiced(3), silent(3), voiced(2)]), frame_by_frame=False)
        assert harness.port.submissions == []
        await send(harness, silent(3))
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [11 * FRAME_SAMPLES]


@pytest.mark.asyncio
async def test_a_failed_held_reply_is_never_released_and_the_caller_goes_on() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        judge = submission(harness, "plugin-judge").context.request_id
        push(harness, 0, main, text="Par", finished=False)
        await harness.settle()
        drain(harness)
        harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=main)
        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        events = drain(harness)
        assert done_status(events) == ["failed"] and deltas(events) == []
        await send(harness, np.concatenate([voiced(3), silent(3)]))
        assert submission(harness, "stage0-turn").context.request_id != main


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["thought", "submit", "answer", "answer_and_cleanup"])
async def test_a_question_after_a_failed_think_first_reply_is_answered(failure: str) -> None:
    async with duplex_v0_session({"endpointing": "judge", "think_first": True, "lead_in": True}) as (harness, _):

        async def ask(*, fail: bool) -> list[object]:
            drain(harness)
            await send(harness, np.concatenate([voiced(3), silent(3)]))
            thought = submission(harness, "stage0-turn").context.request_id
            push(harness, 0, submission(harness, "plugin-judge").context.request_id, text="yes", finished=True)
            await harness.settle()
            await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Hm.")
            if fail and failure == "thought":
                harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=thought)
                await harness.settle()
                return done_status(drain(harness))
            if fail and failure == "submit":
                harness.port.fail_submit = RuntimeError("busy")
            push(harness, 0, thought, text="t", finished=True)
            await harness.settle()
            harness.port.fail_submit = None
            if not fail or failure.startswith("answer"):
                answer = submission(harness, "plugin-answer").context.request_id
                if fail:
                    if failure == "answer_and_cleanup":
                        # The answer's own cleanup, then the turn's.
                        harness.port.cleanup_failures_remaining = 2
                    harness.runner.on_stage_failure(1, RuntimeError("boom"), request_id=answer)
                    await harness.settle()
                else:
                    await reply(harness, answer, "Answer.")
            await send(harness, silent(20))
            events = drain(harness)
            assert "internal_error" not in str([ev for ev in events if ev.get("type") == "error"])
            if not fail:
                assert "Answer." in "".join(
                    str(ev["delta"]) for ev in events if str(ev.get("type")).endswith("transcript.delta")
                )
                await ack(harness, 10**6)
            return done_status(events)

        assert await ask(fail=False) == ["completed"]
        assert await ask(fail=True) == ["failed"]
        assert harness.port.cleanup_failures_remaining == 0
        thought = submission(harness, "stage0-turn").context.request_id
        assert thought not in harness.runner.plugin.data_plane._streams
        if failure != "thought":  # a failed stage request is the orchestrator's to clean up
            assert any(thought in ids for ids, _ in harness.port.cleanups)
        assert await ask(fail=False) == ["completed"]
        assert await ask(fail=False) == ["completed"]
        # The failed turn's request id is not used again.
        turns = [s.context.request_id for s in harness.port.submissions if "stage0-turn" in s.context.request_id]
        assert len(turns) == 4 and turns.count(turns[1]) == 1
        # Nothing of the finished extra requests is left behind.
        assert not [rid for rid in harness.runner.plugin.data_plane._streams if is_plugin_request(rid)]
