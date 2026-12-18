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
from vllm_omni.engine.duplex.commands import CancelResponse
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexPluginRequest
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
        samples, assistant_playing=False, played_ms=0, response_id=None, epoch=epoch, item_ids=frozenset(items)
    )


def _start(turns: DuplexV0Turns, request_id: str, items: tuple[str, ...], *, epoch: int = 0) -> list:
    return turns.start_turn(
        request_id, epoch=epoch, user_item_ids=items, question_pcm=b"q" * 4, context=_context(), think=False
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
        {"group": "r1", "end_group": True, "rollback_turn": {"item_ids": ["u1"], "pcm": b"q" * 4}},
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
