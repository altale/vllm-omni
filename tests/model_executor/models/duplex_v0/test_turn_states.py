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
from vllm_omni.engine.duplex.commands import CancelResponse, CreateItem, DeleteItem
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexPluginRequest
from vllm_omni.engine.duplex.session.helpers import advance_barge_in_epoch
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES
from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking, TurnTakingConfig
from vllm_omni.model_executor.models.duplex_v0.turns import DuplexV0Turns, TurnContext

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
    )


def _context() -> TurnContext:
    return TurnContext(
        system_prompt="",
        messages=[{"role": "user", "content": [{"type": "audio"}]}],
        audios=[],
        sampling=SamplingParams(),
        projection=DuplexDataPlaneContext(response_format="wav", modalities=("text", "audio")),
    )


async def _audio(turns: DuplexV0Turns, samples: np.ndarray, *, items: set[str], epoch: int = 0) -> dict:
    return await turns.on_audio(
        samples, assistant_playing=False, played_ms=0, response_id=None, epoch=epoch, user_item_ids=frozenset(items)
    )


def _start(turns: DuplexV0Turns, request_id: str, items: tuple[str, ...], *, epoch: int = 0) -> list:
    question = ((items[-1] if items else None, b"q" * 4),)
    return turns.start_turn(
        request_id, epoch=epoch, user_item_ids=items, question=question, context=_context(), think=False
    )


def _tags(steps: list) -> list[str]:
    return [r.tag for step in steps for r in step.get("submit_requests", ())]


@pytest.mark.asyncio
async def test_a_speculative_commit_that_added_no_item_does_not_hold_a_later_turn() -> None:
    turns = _turns()
    result = await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    assert result["commit_turn"] is True and turns.holding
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
    assert steps[0] == {"group": "r0", "end_group": True}


@pytest.mark.asyncio
async def test_speech_before_the_turn_is_planned_takes_the_turn_back_when_it_is() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    await _audio(turns, voiced(2), items={"u1"})  # the commit added u1, then the caller went on
    assert not turns.holding
    steps = _start(turns, "r1", ("u1",))
    assert turns.turn is None
    assert steps == [
        {
            "group": "r1",
            "end_group": True,
            "rollback_turn": {"item_ids": ["u1"], "audio": [{"pcm": b"q" * 4, "item_id": "u1"}]},
        },
    ]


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
    assert result["plugin_actions"] == [{"group": "r1", "end_group": True}]


@pytest.mark.asyncio
async def test_results_of_another_group_never_reach_the_current_turn() -> None:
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
    assert [step.get("rollback_turn", {}).get("item_ids") for step in result["plugin_actions"]] == [["u1"]]
    assert result["commit_turn"] is True
    assert turns.speculation is not None and turns.speculation.known_items == {"u1"}


# --------------------------------------------------------------------------- #
# Plugin requests on a real runner                                            #
# --------------------------------------------------------------------------- #


def _spy(harness) -> list[tuple]:
    calls: list[tuple] = []
    plugin = harness.runner.plugin
    original = plugin.on_plugin_request_output

    def record(state, *, group, tag, output, finished, error=None):
        calls.append((group, tag, finished, type(error).__name__ if error is not None else None))
        return original(state, group=group, tag=tag, output=output, finished=finished, error=error)

    plugin.on_plugin_request_output = record
    return calls


def _probe(tag: str) -> DuplexPluginRequest:
    return DuplexPluginRequest(tag, 0, {"prompt": "x"})


def _live(harness) -> list[str]:
    return [rid for _, rid in harness.runner.session.request_resources if ".r.plugin-" in rid]


@pytest.mark.asyncio
async def test_a_failed_submit_is_released_and_reported_after_the_actions_that_made_it() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        harness.port.fail_submit = RuntimeError("stage0_busy")
        await runner._apply_plugin_actions(
            [{"group": "g", "submit_requests": [_probe("a")], "wake_after_s": {"t": 30}}, {"group": "g2"}]
        )
        # Nothing re-entered the plugin; the later actions of the batch ran.
        assert calls == [] and ("g", "t") in runner.plugin_requests._wakes
        assert _live(harness) == []
        await harness.settle()
        assert calls == [("g", "a", True, "RuntimeError")]


@pytest.mark.asyncio
async def test_a_failed_submit_of_a_retired_epoch_never_reaches_the_plugin() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        harness.port.fail_submit = RuntimeError("stage0_busy")
        await runner._apply_plugin_actions({"group": "g", "submit_requests": [_probe("a")]})
        # A cancel ahead of the failure on the mailbox retired the epoch it was submitted in.
        advance_barge_in_epoch(runner.session)
        await harness.settle()
        assert calls == []
        assert _live(harness) == []


@pytest.mark.asyncio
async def test_ending_a_group_stops_only_its_requests_and_timers() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        runner = harness.runner
        await runner._apply_plugin_actions(
            [
                {"group": "g1", "submit_requests": [_probe("a")], "wake_after_s": {"t": 30}},
                {"group": "g2", "submit_requests": [_probe("a")], "wake_after_s": {"t": 30}},
            ]
        )
        g1, g2 = (s.context.request_id for s in harness.port.submissions[-2:])
        await runner._apply_plugin_actions({"group": "g1", "end_group": True})
        assert _live(harness) == [g2]
        assert list(runner.plugin_requests._wakes) == [("g2", "t")]
        assert any(g1 in ids and abort for ids, abort in harness.port.cleanups)


@pytest.mark.asyncio
async def test_a_released_or_retired_request_never_reaches_the_plugin() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        calls = _spy(harness)
        runner = harness.runner
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(3)]))  # a response is active
        await runner._apply_plugin_actions({"group": "g", "submit_requests": [_probe("a"), _probe("b")]})
        a, b = (s.context.request_id for s in harness.port.submissions[-2:])
        # a's output is on the mailbox when its tag is released.
        push(harness, 0, a, text="x", finished=True)
        await runner._apply_plugin_actions({"group": "g", "release_requests": ["a"]})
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
        turns = harness.runner.model_state.turns
        assert turns.turn is None and not turns.holding
        assert harness.runner.plugin_requests._wakes == {}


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
        # The withdrawn question (3 frames), then all of this append.
        assert prompt_audio_samples(second) == [8 * FRAME_SAMPLES]
        assert submission(harness, "plugin-judge").context.request_id != first_judge
        assert any(first_judge in ids for ids, _ in harness.port.cleanups)
        assert harness.runner.model_state.turns.turn is not None
        assert harness.runner.model_state.turns.turn.held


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
        assert harness.runner.model_state.audio_buffer.pending_byte_count == 3 * FRAME_SAMPLES * 4
        push(harness, 0, judge, text="yes", finished=True)
        await harness.settle()
        assert deltas(drain(harness)) == []
        assert harness.runner.model_state.turns.turn is None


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
        assert prompt_audio_samples(second) == [3 * FRAME_SAMPLES, 20 * FRAME_SAMPLES]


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
        assert prompt_audio_samples(submission(harness, "stage0-turn")) == [4 * FRAME_SAMPLES, 5 * FRAME_SAMPLES]
        await send(harness, voiced(2))  # C is withdrawn
        await _command(harness, DeleteItem(item_id=b_item))
        await send(harness, silent(3))
        # A is back in the window once B is gone.
        clips = prompt_audio_samples(submission(harness, "stage0-turn"))
        assert len(clips) == 2 and clips[0] == 3 * FRAME_SAMPLES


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
async def test_judge_no_keeps_an_earlier_question_whose_reply_was_cancelled() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, np.concatenate([voiced(3), silent(20)]))  # released by quiet
        await _command(harness, CancelResponse())
        (earlier,) = _item_ids(harness, "user")
        await send(harness, np.concatenate([voiced(4), silent(3)]))
        second = submission(harness, "stage0-turn")
        assert len(prompt_audio_samples(second)) == 2  # the prompt reads both questions
        push(harness, 0, submission(harness, "plugin-judge").context.request_id, text="no", finished=True)
        await harness.settle()
        # Only the held turn's own question is taken back, with its audio.
        assert _item_ids(harness, "user") == [earlier]
        assert harness.runner.model_state.audio_buffer.pending_byte_count == prompt_audio_samples(second)[-1] * 4


@pytest.mark.asyncio
async def test_deleting_part_of_a_held_question_takes_it_back_with_the_rest_of_its_audio() -> None:
    turns = _turns()
    await _audio(turns, np.concatenate([voiced(3), silent(3)]), items=set())
    question = (("u1", b"a" * 4), ("u2", b"b" * 4))
    turns.start_turn("r1", epoch=0, user_item_ids=("u1", "u2"), question=question, context=_context(), think=False)
    assert turns.turn is not None and turns.turn.held
    voiced_before = turns.turn_taking._turn_voiced
    steps = turns.on_user_items_changed(frozenset({"u2"}))
    rollback = {
        "item_ids": ["u1", "u2"],
        "audio": [{"pcm": b"a" * 4, "item_id": "u1"}, {"pcm": b"b" * 4, "item_id": "u2"}],
    }
    assert steps == [{"group": "r1", "end_group": True, "rollback_turn": rollback}]
    # u2's audio comes back, so the caller's turn goes on with it.
    assert turns.turn_taking._turn_voiced >= voiced_before


@pytest.mark.asyncio
async def test_a_rollback_restores_only_the_audio_of_items_that_still_exist() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        await _command(harness, CreateItem(item=_text_item("kept")))
        runner = harness.runner
        audio = [{"pcm": b"\x01" * 8, "item_id": "gone"}, {"pcm": b"\x02" * 8, "item_id": "kept"}, {"pcm": b"\x03" * 8}]
        await runner._apply_plugin_actions({"group": "g", "rollback_turn": {"item_ids": ["kept"], "audio": audio}})
        assert bytes(runner.model_state.audio_buffer._buf) == b"\x02" * 8 + b"\x03" * 8
        assert _item_ids(harness, "user") == []
