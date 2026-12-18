# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 session options and input shape: history windows, endpointing modes, response modalities, chunking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import SESSION_ID
from tests.model_executor.models.duplex_v0.helpers import (
    DIRECT,
    JUDGE,
    S,
    ack,
    drain,
    duplex_v0_session,
    push,
    reply,
    send,
    silent,
    submission,
    types,
    user_items,
    voiced,
)
from vllm_omni.engine.duplex.commands import ClearInput, Commit, CreateResponse, DeleteItem
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES
from vllm_omni.model_executor.models.duplex_v0.plugin import _cap_audio_turns
from vllm_omni.model_executor.models.duplex_v0.prompts import THINK_CLOSE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MANUAL = {"endpointing": "manual", "think_first": False, "lead_in": False}


async def _command(harness, command) -> None:
    await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=command))
    await harness.settle()


def _prompt_audio(sub: Any) -> np.ndarray:
    return np.asarray(sub.prompt["multi_modal_data"]["audio"][-1][0], dtype=np.float32)


def _thinks(sub: Any) -> bool:
    """Whether a turn request is Think-First Phase 1 (it stops at the end of the thought)."""
    return THINK_CLOSE in (sub.context.sampling_params[0].stop or [])


async def _answer_text(harness, text: str) -> list[dict[str, object]]:
    sub = harness.port.submissions[-1]
    push(harness, 0, sub.context.request_id, text=text, finished=True)
    await harness.settle()
    return drain(harness)


# --------------------------------------------------------------------------- #
# History windows                                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_prompt_keeps_only_the_history_window() -> None:
    async with duplex_v0_session({**DIRECT, "max_history_turns": 1}) as (harness, backend):
        for turn in range(3):
            drain(harness)
            backend.actions = _start_after(2)
            await send(harness, voiced(3))
            await reply(harness, submission(harness, "stage0-turn").context.request_id, f"reply-{turn}")
            await ack(harness, 300)
        third = harness.port.submissions[-1].prompt
        # One answered turn before the current one: its audio and its reply, nothing older.
        assert len(third["multi_modal_data"]["audio"]) == 2
        assert "reply-1" in str(third["prompt"]) and "reply-0" not in str(third["prompt"])


def _start_after(waits: int) -> list:
    from tests.model_executor.models.duplex_v0.helpers import W

    return [W] * waits + [S]


def test_prompt_history_keeps_audio_clips_within_the_deploy_limit() -> None:
    audio: dict[str, object] = {"role": "user", "content": [{"type": "audio"}]}
    messages: list[dict[str, object]] = [audio, {"role": "assistant", "content": "a1"}, audio, audio, audio]
    clips: list[tuple[object, int]] = [(i, 16_000) for i in range(4)]
    capped, capped_clips = _cap_audio_turns(messages, clips, max_audios=2)
    assert [c[0] for c in capped_clips] == [2, 3]
    assert capped == [audio, audio]
    assert capped[0]["role"] == "user"


async def _released_judge_turn(harness, text: str) -> None:
    await send(harness, np.concatenate([silent(6), voiced(3), silent(3)]))
    main, judge = submission(harness, "stage0-turn"), submission(harness, "plugin-judge")
    await reply(harness, main.context.request_id, text)
    push(harness, 0, judge.context.request_id, text="yes", finished=True)
    await harness.settle()
    await ack(harness, 300)
    drain(harness)


def _bound_contents(harness) -> list[object]:
    return [key for keys, _ in harness.runner.model_state.audio_history for key in keys]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_history_turns", [1, 2])
async def test_audio_history_stays_within_the_window_and_forgets_deleted_turns(max_history_turns: int) -> None:
    async with duplex_v0_session({**JUDGE, "max_history_turns": max_history_turns}) as (harness, _):
        state = harness.runner.model_state
        for _turn in range(4):
            await _released_judge_turn(harness, "Reply.")
            assert len(state.audio_history) <= max_history_turns + 1
        contents = [m["content"] for m in user_items(harness)]
        assert all(any(key is content for content in contents) for key in _bound_contents(harness))

        # A deleted user turn drops its audio at the next prompt.
        last_user = harness.runner.session.history_item_ids
        deleted_id = [i for i, m in zip(last_user, harness.runner.session.history) if m.get("role") == "user"][-1]
        deleted_content = user_items(harness)[-1]["content"]
        await _command(harness, DeleteItem(item_id=deleted_id))
        await send(harness, np.concatenate([silent(6), voiced(3), silent(3)]))
        assert not any(key is deleted_content for key in _bound_contents(harness))


# --------------------------------------------------------------------------- #
# vad / manual endpointing: the session ends turns                            #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vad", "manual"])
async def test_vad_and_manual_endpointing_leave_turns_and_interruptions_to_the_session(mode: str) -> None:
    async with duplex_v0_session({**MANUAL, "endpointing": mode}) as (harness, backend):
        drain(harness)
        speech = voiced(3)
        await send(harness, np.concatenate([speech, silent(25)]))
        # The model ends no turn by itself, and the controller never runs.
        assert harness.port.submissions == []
        assert "input_audio_buffer.committed" not in types(drain(harness))
        assert backend.own_rms == []

        await _command(harness, Commit())
        await _command(harness, CreateResponse())
        main = submission(harness, "stage0-turn")
        # A turn-mode session keeps no all-silent append, as for every model.
        np.testing.assert_array_equal(_prompt_audio(main), speech)
        await reply(harness, main.context.request_id, "Hello.", audio=96_000)
        drain(harness)
        # Speech during the reply is the session's overlap policy, not a duplex-v0 STOP.
        await send(harness, voiced(5, amplitude=0.3))
        events = drain(harness)
        assert "conversation.item.deleted" not in types(events)
        assert not any(ev.get("reason") == "duplex_v0_stop" for ev in events)


# --------------------------------------------------------------------------- #
# response.create modality overrides reach turn planning                      #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_response_create_text_override_plans_a_text_turn_once() -> None:
    async with duplex_v0_session({**MANUAL, "think_first": True, "lead_in": True}) as (harness, _):
        await send(harness, voiced(3))
        await _command(harness, Commit())
        await _command(harness, CreateResponse(options={"modalities": ["text"]}))
        sub = harness.port.submissions[-1]
        assert not _thinks(sub)
        # A text turn skips Token2Wav and ends with its Stage-0 output.
        assert sub.prompt.get("additional_information") == {"skip_token2wav": [True]}
        events = await _answer_text(harness, "text only")
        created = next(ev for ev in events if ev.get("type") == "response.created")
        assert created["response"]["modalities"] == ["text"]  # type: ignore[index]
        assert "response.done" in types(events)
        assert len(harness.port.submissions) == 1

        # The override was one-shot: the next turn plans Think-First audio again.
        await send(harness, voiced(3))
        await _command(harness, Commit())
        await _command(harness, CreateResponse())
        assert _thinks(submission(harness, "stage0-turn"))
        assert list(harness.runner.session.config.resolved_modalities) == ["text", "audio"]


@pytest.mark.asyncio
async def test_response_create_audio_override_plans_think_first_in_a_text_session() -> None:
    async with duplex_v0_session({**MANUAL, "think_first": True}, modalities=["text"]) as (harness, _):
        await send(harness, voiced(3))
        await _command(harness, Commit())
        await _command(harness, CreateResponse(options={"modalities": ["text", "audio"]}))
        assert _thinks(harness.port.submissions[-1])
        assert list(harness.runner.session.response_config.resolved_modalities) == ["text", "audio"]
        assert list(harness.runner.session.config.resolved_modalities) == ["text"]


# --------------------------------------------------------------------------- #
# The client's chunking never changes a turn                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("samples", [FRAME_SAMPLES // 2, FRAME_SAMPLES + 300, 3 * FRAME_SAMPLES])
async def test_a_client_commit_keeps_the_partial_frame(samples: int) -> None:
    async with duplex_v0_session(DIRECT) as (harness, _):
        audio = voiced(3)[:samples]
        await send(harness, audio, frame_by_frame=False)
        await _command(harness, Commit())
        assert not any(ev.get("type") == "error" for ev in drain(harness))
        await _command(harness, CreateResponse())
        np.testing.assert_array_equal(_prompt_audio(harness.port.submissions[-1]), audio)


@pytest.mark.asyncio
async def test_clearing_the_input_drops_the_partial_frame() -> None:
    async with duplex_v0_session(DIRECT) as (harness, _):
        await send(harness, voiced(1, 0.4)[: FRAME_SAMPLES // 2], frame_by_frame=False)
        await _command(harness, ClearInput())
        audio = voiced(2, 0.2)
        await send(harness, audio, frame_by_frame=False)
        await _command(harness, Commit())
        await _command(harness, CreateResponse())
        np.testing.assert_array_equal(_prompt_audio(harness.port.submissions[-1]), audio)


async def _judge_turn_outcome(chunk_samples: int) -> tuple[object, ...]:
    """One judge-endpointed turn (withdrawn once, then released), the judge answering after all audio.

    Returns what the client's chunking must not change: the speech the answered
    turn hears (in order, each sample once), the history, and what is left over.
    The session drops all-silent appends (turn mode), and decisions inside one
    append share its commit, so silence and speculative requests may differ.
    """
    audio = np.concatenate([silent(6), voiced(3), silent(3), voiced(2, 0.3), silent(3)])
    async with duplex_v0_session(JUDGE) as (harness, _):
        drain(harness)
        await send(harness, audio, chunk_samples=chunk_samples)
        main = submission(harness, "stage0-turn")
        judge = submission(harness, "plugin-judge")
        await reply(harness, main.context.request_id, "Answer.")
        push(harness, 0, judge.context.request_id, text="yes", finished=True)
        await harness.settle()
        events = drain(harness)
        heard = _prompt_audio(main)
        return (
            heard[heard != 0].tobytes(),
            [m.get("role") for m in harness.runner.session.history],
            "response.done" in types(events),
            harness.runner.model_state.audio_buffer.pending_byte_count,
        )


@pytest.mark.asyncio
async def test_the_same_pcm_in_any_chunking_gives_the_same_judge_turn() -> None:
    expected = await _judge_turn_outcome(FRAME_SAMPLES)
    assert expected[0] == np.concatenate([voiced(3), voiced(2, 0.3)]).tobytes()
    for chunk_samples in (10**9, FRAME_SAMPLES // 2, 777, 3 * FRAME_SAMPLES + 5):
        assert await _judge_turn_outcome(chunk_samples) == expected, chunk_samples
