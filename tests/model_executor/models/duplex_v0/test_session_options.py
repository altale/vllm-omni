# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 session options and input shape: history windows, endpointing modes, response modalities, chunking."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from typing import Any

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import SESSION_ID
from tests.model_executor.models.duplex_v0.helpers import (
    DIRECT,
    JUDGE,
    B,
    S,
    ack,
    done_status,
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
from vllm_omni.engine.duplex.commands import (
    AppendAudio,
    ClearInput,
    Commit,
    CreateResponse,
    DeleteItem,
    UpdateSession,
)
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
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


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vad", "manual"])
@pytest.mark.parametrize("think", [True, False])
async def test_a_question_committed_over_a_reply_is_answered_after_it(mode: str, think: bool) -> None:
    async with duplex_v0_session({"endpointing": mode, "think_first": think, "lead_in": think}) as (harness, _):

        async def answer(text: str) -> list[dict[str, object]]:
            main = submission(harness, "stage0-turn").context.request_id
            await send(harness, silent(4))  # audio that arrives before the first output
            if think:
                await reply(harness, submission(harness, "plugin-leadin").context.request_id, "Hm.")
                push(harness, 0, main, text="t", finished=True)
                await harness.settle()
                main = submission(harness, "plugin-answer").context.request_id
            await send(harness, silent(16))
            await reply(harness, main, text)
            await send(harness, silent(2))
            events = drain(harness)
            await ack(harness, 10**6)
            return events

        await send(harness, voiced(3))
        await _command(harness, Commit(create_response=True))
        first = submission(harness, "stage0-turn").context.request_id
        # Longer than a short acknowledgement: the session defers this commit behind the reply.
        await send(harness, voiced(12))
        await _command(harness, Commit(create_response=True))
        assert submission(harness, "stage0-turn").context.request_id == first
        assert done_status(await answer("One.")) == ["completed"]
        assert submission(harness, "stage0-turn").context.request_id != first
        events = await answer("Two.")
        assert done_status(events) == ["completed"]
        assert "Two." in "".join(str(ev["delta"]) for ev in events if str(ev["type"]).endswith("transcript.delta"))


@pytest.mark.asyncio
async def test_a_deferred_question_that_fails_while_being_submitted_opens_no_response() -> None:
    async with duplex_v0_session(MANUAL) as (harness, _):

        async def ask(frames: int) -> None:
            await send(harness, voiced(frames))
            await _command(harness, Commit(create_response=True))

        await ask(3)
        first = submission(harness, "stage0-turn").context.request_id
        await ask(12)  # deferred behind the reply
        drain(harness)
        gate = harness.port.submit_gate = asyncio.Event()
        await reply(harness, first, "One.")
        await asyncio.wait_for(harness.port.submit_started.wait(), timeout=2.0)
        failed = harness.runner.session.active_request_id
        assert failed != first
        harness.runner.on_stage_failure(0, RuntimeError("boom"), request_id=failed)
        harness.port.submit_gate = None
        gate.set()
        await harness.settle()
        assert "response.created" not in types(drain(harness))
        await ack(harness, 10**6)

        await ask(3)
        third = submission(harness, "stage0-turn").context.request_id
        assert third not in (first, failed)
        await reply(harness, third, "Three.")
        assert done_status(drain(harness)) == ["completed"]


@pytest.mark.asyncio
async def test_audio_the_resampler_still_holds_is_not_speech() -> None:
    async with duplex_v0_session(MANUAL) as (harness, _):
        drain(harness)
        audio = np.zeros(5, dtype="<f4").tobytes()
        await _command(harness, AppendAudio(audio=audio, format="pcm_f32le", sample_rate_hz=24_000))
        assert not harness.runner.model_state.speech_since_commit
        await _command(harness, Commit())
        assert not harness.runner.session.history_item_ids


@pytest.mark.asyncio
async def test_clearing_the_input_restarts_resampling() -> None:
    async with duplex_v0_session(JUDGE) as (harness, _):
        audio = voiced(3).astype("<f4").tobytes()
        await _command(harness, AppendAudio(audio=audio, format="pcm_f32le", sample_rate_hz=24_000))
        resampler = harness.runner.extension._input_resampler
        assert resampler._resampler is not None
        await _command(harness, ClearInput())
        assert resampler._resampler is None


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [JUDGE, MANUAL], ids=["judge", "manual"])
@pytest.mark.parametrize("rate", [8_000, 16_000, 24_000, 48_000])
async def test_float_input_at_any_rate_is_prompted_at_16_khz(options: dict[str, object], rate: int) -> None:
    async with duplex_v0_session(options) as (harness, _):
        t = np.arange(rate * 400 // 1000) / rate
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("<f4")
        audio = np.concatenate([tone, np.zeros(rate * 400 // 1000, dtype="<f4")])
        frame = rate * 80 // 1000
        for i in range(0, audio.size, frame):
            await _command(
                harness, AppendAudio(audio=audio[i : i + frame].tobytes(), format="pcm_f32le", sample_rate_hz=rate)
            )
        if options is MANUAL:
            await _command(harness, Commit(create_response=True))
        heard = _prompt_audio(submission(harness, "stage0-turn"))
        voiced_part = np.nonzero(np.abs(heard) > 0.01)[0]
        assert voiced_part[-1] - voiced_part[0] == pytest.approx(6400, abs=40)
        tone_16k = heard[voiced_part[0] + 200 : voiced_part[0] + 6200]
        crossings = np.count_nonzero(np.diff(np.signbit(tone_16k)))
        assert crossings == pytest.approx(2 * 440 * tone_16k.size / 16_000, abs=2)


# --------------------------------------------------------------------------- #
# One owner ends turns                                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("endpointing", ["judge", "controller", "vad", "manual"])
async def test_auto_response_is_refused_because_no_turn_would_be_committed(endpointing: str) -> None:
    async with duplex_v0_session({**MANUAL, "endpointing": endpointing}) as (harness, _):
        # The Python client sends auto_response=True unless told otherwise.
        config = DuplexSessionConfig(model="step-audio-r11", extra_body={"auto_response": True})
        with pytest.raises(DuplexRuntimeConfigError, match="set auto_response to false"):
            await harness.runner.plugin.prepare_runtime_config(config)
        config = DuplexSessionConfig(model="step-audio-r11", extra_body={"auto_response": False})
        await harness.runner.plugin.prepare_runtime_config(config)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpointing", ["judge", "controller", "vad", "manual"])
async def test_framework_turn_detection_needs_an_endpointing_that_leaves_turns_to_it(endpointing: str) -> None:
    async with duplex_v0_session({**MANUAL, "endpointing": endpointing}) as (harness, _):
        drain(harness)
        await _command(harness, UpdateSession(patch={"turn_detection": {"type": "server_vad"}}))
        events = drain(harness)
        owned = endpointing in ("judge", "controller")
        codes = [ev.get("code") or ev.get("error", {}).get("code") for ev in events if ev.get("type") == "error"]  # type: ignore[union-attr,attr-defined]
        assert codes == (["unsupported_turn_detection"] if owned else [])
        assert bool(harness.runner.session.config.extra_body.get("realtime_turn_detection")) is not owned
        await _command(harness, UpdateSession(patch={"turn_detection": None}))
        assert "error" not in types(drain(harness))

        config = DuplexSessionConfig(
            model="step-audio-r11", extra_body={"realtime_turn_detection": {"type": "server_vad"}}
        )
        with pytest.raises(DuplexRuntimeConfigError) if owned else nullcontext():
            await harness.runner.plugin.prepare_runtime_config(config)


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
    turn hears (from the caller's first word to their last, pauses included),
    the history, and what is left over. An append is written whole, so the
    quiet around that speech may differ.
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
            np.trim_zeros(heard).tobytes(),
            [m.get("role") for m in harness.runner.session.history],
            "response.done" in types(events),
            harness.runner.model_state.audio_buffer.pending_byte_count,
        )


@pytest.mark.asyncio
async def test_the_same_pcm_in_any_chunking_gives_the_same_judge_turn() -> None:
    expected = await _judge_turn_outcome(FRAME_SAMPLES)
    assert expected[0] == np.concatenate([voiced(3), silent(3), voiced(2, 0.3)]).tobytes()
    for chunk_samples in (10**9, FRAME_SAMPLES // 2, 777, 3 * FRAME_SAMPLES + 5):
        assert await _judge_turn_outcome(chunk_samples) == expected, chunk_samples


@pytest.mark.asyncio
async def test_speech_over_a_reply_is_reported_once_until_it_ends() -> None:
    async with duplex_v0_session(JUDGE) as (harness, backend):
        await send(harness, np.concatenate([voiced(5), silent(3)]))
        main = submission(harness, "stage0-turn").context.request_id
        push(harness, 0, submission(harness, "plugin-judge").context.request_id, text="yes", finished=True)
        push(harness, 0, main, text="Hello", finished=False)
        push(harness, 1, main, audio=48_000, finished=False)
        await harness.settle()
        drain(harness)
        backend.actions = [B] * 8

        async def heard(samples: np.ndarray, *, loud: bool) -> list[object]:
            for frame in np.split(samples, len(samples) // FRAME_SAMPLES):
                # The endpoint labels every append with its loudness.
                audio = frame.astype("<f4").tobytes()
                command = AppendAudio(audio=audio, format="pcm_f32le", sample_rate_hz=16_000, is_speech=loud)
                await _command(harness, command)
            return [t for t in types(drain(harness)) if "speech" in str(t) or t == "response.done"]

        for _ in range(2):
            assert await heard(voiced(2), loud=True) == ["input_audio_buffer.speech_started"]
            assert await heard(silent(2), loud=False) == ["input_audio_buffer.speech_stopped"]

        # None of it was buffered, so there is nothing to commit.
        await heard(voiced(1), loud=True)
        await _command(harness, Commit())
        assert [ev["error"]["code"] for ev in drain(harness) if ev["type"] == "error"] == ["input_audio_buffer_empty"]
