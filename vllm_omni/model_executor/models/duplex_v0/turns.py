# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session turn policy of RightNowAI/duplex-v0 (upstream ``serving/server.py`` ``Session``).

A turn starts as an ordinary committed user turn with a response. Its first
request is the answer, or Think-First Phase 1. This module only decides; the
runner acts on the plugin actions it returns (see
``DuplexModelPlugin.on_plugin_request_output``):

- Speculative turn (``judge``): the turn commits at once, its output is held
  here, and the endpoint judge runs as a plugin request. ``yes``, a judge
  failure or timeout, or ``judge_timeout_ms`` of quiet releases the held
  output. Renewed speech or ``no`` rolls the turn back: the response is
  cancelled, its input item deleted, and the question audio returns to the
  front of the input buffer, where the caller's new words follow it.
- Think-First: Phase 1 reasons without speaking and ends at Stage 0. A lead-in
  (a plugin request through Token2Wav) plays once the caller has been quiet
  ``lead_in_after_ms``. Phase 2 (a plugin request) answers with the thought;
  its output is emitted as the response's own. If Phase 1 ends before the
  lead-in plays, the lead-in is dropped and Phase 2 starts at once.
- Barge-in: a controller STOP while the reply plays interrupts it. Under
  ``false_start_ms`` of played audio the question and answer are removed and
  the question audio is restored before the onset; with ``keep_interrupted``
  both stay; otherwise both are removed and only the onset is kept.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pybase64 as base64
from vllm.sampling_params import RequestOutputKind

from vllm_omni.engine.duplex.history import unanswered_turn_start
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexPluginRequest
from vllm_omni.engine.duplex.turn_controller import TurnControllerEvent
from vllm_omni.model_executor.models.duplex_v0.prompts import (
    STEP_AUDIO_SPEECH_STOP_TOKEN_IDS,
    STEP_AUDIO_TEXT_STOP_TOKEN_IDS,
    THINK_CLOSE,
    build_judge_prompt,
    build_lead_in_prompt,
    build_spoken_prompt,
    parse_judge_verdict,
)
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
    from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options

E = TurnControllerEvent
Actions = dict[str, object]

JUDGE, LEAD_IN, ANSWER = "judge", "leadin", "answer"
#: Longest wait for a playing lead-in to finish before Phase 2 starts without it.
LEAD_IN_WAIT_S = 30.0

_LISTEN = {"action": "listen", "reason": "duplex_v0_held", "buffer_audio": True, "defer_runtime_append": True}
_CONTINUE = {"action": "continue_output", "reason": "duplex_v0_backchannel", "buffer_audio": False}
_BARGE_IN = {"action": "barge_in", "reason": "duplex_v0_stop", "cancel_reason": "turn_detected", "buffer_audio": True}


def merge_actions(into: Actions, more: Mapping[str, object] | None) -> Actions:
    for key, value in (more or {}).items():
        if isinstance(value, list) and isinstance(into.get(key), list):
            into[key] = [*into[key], *value]  # type: ignore[misc]
        elif isinstance(value, dict) and isinstance(into.get(key), dict):
            into[key] = {**into[key], **value}  # type: ignore[dict-item]
        else:
            into[key] = value
    return into


def _completion_text(output: object) -> str:
    completion = next(iter(getattr(output, "outputs", ()) or ()), None)
    text = getattr(completion, "text", "")
    return text if isinstance(text, str) else ""


def _stage0_sampling(base: object, **overrides: object) -> object:
    params = copy.deepcopy(base)
    for name, value in overrides.items():
        if hasattr(params, name):
            setattr(params, name, value)
    return params


@dataclass
class TurnContext:
    """What a turn's later requests need from the prompt its first request was planned with."""

    system_prompt: str
    messages: list[dict[str, object]]
    audios: list[tuple[object, int]]
    sampling: object
    projection: DuplexDataPlaneContext


@dataclass
class Turn:
    request_id: str
    user_item_ids: tuple[str, ...]
    question_pcm: bytes
    context: TurnContext
    held: bool = False
    think: bool = False
    held_events: list[dict[str, object]] = field(default_factory=list)
    thought: list[str] = field(default_factory=list)
    phase1_done: bool = False
    lead_in: Literal["none", "pending", "playing", "done"] = "none"
    lead_in_events: list[dict[str, object]] = field(default_factory=list)
    answering: bool = False


class DuplexV0Turns:
    """Turn state of one session; every method runs on the session loop."""

    def __init__(
        self, *, options: DuplexV0Options, data_plane: DuplexV0DataPlane, turn_taking: DuplexV0TurnTaking
    ) -> None:
        self.options = options
        self.data_plane = data_plane
        self.turn_taking = turn_taking
        self.turn: Turn | None = None
        self._next_held = False

    # ------------------------------------------------------------------ #
    # Caller audio                                                       #
    # ------------------------------------------------------------------ #

    async def on_audio(
        self, pcm16k: np.ndarray, *, assistant_playing: bool, played_ms: int, response_id: str | None
    ) -> Actions:
        """Score caller audio; return the hook result for this append."""
        tt = self.turn_taking
        result: Actions = {}
        overlap: Mapping[str, object] | None = None
        for out in await tt.step(pcm16k, assistant_playing=assistant_playing and not tt.held):
            if out.event is E.EAGER_END:
                result["commit_turn"] = True
                self._next_held = True
            elif out.event is E.TURN_END and out.metadata.get("release"):
                merge_actions(result, self._release())
            elif out.event is E.TURN_END:
                result["commit_turn"] = True
            elif out.event is E.RESUMED:
                merge_actions(result, self._withdraw())
                overlap = None
            elif out.event is E.TAKEN:
                onset = np.asarray(out.metadata.get("onset", ()), dtype=np.float32)
                result["after_barge_in"] = self._barge_in(onset, played_ms=played_ms, response_id=response_id)
                overlap = _BARGE_IN
            elif out.event is E.BACKCHANNEL and overlap is None:
                overlap = _CONTINUE
        turn = self.turn
        if overlap is None and turn is not None and turn.held:
            overlap = _LISTEN  # the caller's words during a hold belong to the turn
        if overlap is not None:
            result["overlap_decision"] = dict(overlap)
        if turn is not None and turn is self.turn and turn.lead_in == "pending" and self._lead_in_may_play():
            merge_actions(result, self._play_lead_in(turn))
        return result

    def _lead_in_may_play(self) -> bool:
        return self.turn_taking.silence_ms >= self.options.lead_in_after_ms

    # ------------------------------------------------------------------ #
    # Turn start                                                         #
    # ------------------------------------------------------------------ #

    def start_turn(
        self,
        request_id: str,
        *,
        user_item_ids: tuple[str, ...],
        question_pcm: bytes,
        context: TurnContext,
        think: bool,
    ) -> Actions:
        """A committed turn's first request is planned; return the actions submitted with it."""
        held, self._next_held = self._next_held, False
        self._drop_turn()
        turn = Turn(request_id, user_item_ids, question_pcm, context, held=held, think=think)
        self.turn = turn
        if not held:
            self.turn_taking.aligner.start_reply()
        self.data_plane.taps[request_id] = lambda output, events: self._tap(turn, output, events)
        actions: Actions = {}
        if held:
            judge = _stage0_sampling(
                context.sampling,
                temperature=0.0,
                max_tokens=1,
                skip_special_tokens=False,
                stop=[],
                stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            audio = np.frombuffer(question_pcm, dtype="<f4")
            prompt = build_judge_prompt(audio, prompt_version=self.options.judge_prompt)
            actions["submit_requests"] = [DuplexPluginRequest(JUDGE, 0, prompt, judge)]
            if self.options.judge_request_timeout_s > 0:
                actions["wake_after_s"] = {JUDGE: self.options.judge_request_timeout_s}
        elif think:
            merge_actions(actions, self._advance(turn))
        return actions

    def think_sampling(self, base: object) -> object:
        return _stage0_sampling(
            base,
            max_tokens=self.options.think_max_tokens,
            stop=[THINK_CLOSE],
            stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
            skip_special_tokens=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )

    # ------------------------------------------------------------------ #
    # Outputs                                                            #
    # ------------------------------------------------------------------ #

    def _tap(self, turn: Turn, output: object, events: list[dict[str, object]]) -> Iterable[dict[str, object]]:
        """The response's own request: hold it, or capture Phase 1's thought."""
        if turn is not self.turn:
            return events
        if turn.think:
            turn.thought.append(_completion_text(output))
            if not (getattr(output, "finished", False) or self._decided(output)):
                return []
            turn.phase1_done = True
            self.data_plane.taps.pop(turn.request_id, None)
            return [{"data_plane_request_id": turn.request_id, "plugin_actions": self._advance(turn)}]
        if turn.held:
            turn.held_events.extend(events)
            return []
        self._heard(events)
        return events

    @staticmethod
    def _decided(output: object) -> bool:
        from vllm_omni.outputs.duplex import get_duplex_output_decision

        return get_duplex_output_decision(output) is not None

    def _heard(self, events: Iterable[Mapping[str, object]]) -> None:
        """The reply's audio as the controller hears it, 80 ms per caller frame."""
        for event in events:
            pcm = event.get("assistant_audio_pcm")
            rate = event.get("sample_rate_hz")
            if pcm is not None and isinstance(rate, int | float) and rate > 0:
                self.turn_taking.aligner.push(np.asarray(pcm, dtype=np.float32), int(rate))

    def _as_response(self, turn: Turn, events: list[dict[str, object]], *, final: bool) -> list[dict[str, object]]:
        """A plugin request's events, emitted as the response's own request."""
        out = []
        for event in events:
            event = {**event, "data_plane_request_id": turn.request_id}
            if not final:
                event["end_of_turn"] = False
                event["audio_complete"] = False
            out.append(event)
        self._heard(out)
        return out

    def on_request_output(self, tag: str, output: object | None, *, finished: bool, error: object) -> Actions | None:
        turn = self.turn
        if turn is None:
            return None
        if tag == JUDGE:
            if not turn.held or not finished:
                return None
            verdict = None if error is not None else parse_judge_verdict(_completion_text(output))
            return self._withdraw() if verdict is False else self._release()
        if tag == LEAD_IN:
            if error is not None:
                turn.lead_in = "done"
                return self._advance(turn)
            events = [] if output is None else self.data_plane.project_output(output, context=turn.context.projection)
            if turn.lead_in == "pending" and not self._lead_in_may_play():
                turn.lead_in_events.extend(events)
                if finished:
                    turn.lead_in_events.append({"_lead_in_finished": True})
                return None
            actions: Actions = {}
            if turn.lead_in == "pending":
                merge_actions(actions, self._play_lead_in(turn))
            actions.setdefault("promoted_model_events", [])
            actions["promoted_model_events"] += self._as_response(turn, events, final=False)  # type: ignore[operator]
            if finished:
                turn.lead_in = "done"
                merge_actions(actions, self._advance(turn))
            return actions
        if tag == ANSWER:
            if error is not None:
                return {"fail_response": f"Think-First Phase 2 failed: {error}"}
            events = [] if output is None else self.data_plane.project_output(output, context=turn.context.projection)
            return {"promoted_model_events": self._as_response(turn, events, final=True)}
        return None

    def on_wake(self, tag: str) -> Actions | None:
        turn = self.turn
        if turn is None:
            return None
        if tag == JUDGE and turn.held:
            return self._release()  # fail-open, as upstream on a slow judge
        if tag == LEAD_IN and turn.lead_in == "playing":
            turn.lead_in = "done"
            return merge_actions({"release_requests": [LEAD_IN]}, self._advance(turn))
        return None

    # ------------------------------------------------------------------ #
    # Transitions                                                        #
    # ------------------------------------------------------------------ #

    def _release(self) -> Actions:
        turn = self.turn
        if turn is None or not turn.held:
            return {}
        turn.held = False
        if self.turn_taking.held:
            self.turn_taking.release()
        else:
            self.turn_taking.aligner.start_reply()
        actions: Actions = {"release_requests": [JUDGE], "cancel_wakes": [JUDGE]}
        events, turn.held_events = turn.held_events, []
        self._heard(events)
        if events:
            actions["promoted_model_events"] = events
        if turn.think:
            merge_actions(actions, self._advance(turn))
        return actions

    def _withdraw(self) -> Actions:
        turn = self.turn
        if turn is None or not turn.held:
            return {}
        if self.turn_taking.held:
            self.turn_taking.withdraw()
        self._drop_turn()
        return {
            "release_requests": [JUDGE, LEAD_IN, ANSWER],
            "cancel_wakes": [JUDGE, LEAD_IN],
            "rollback_turn": {"item_ids": list(turn.user_item_ids), "pcm": turn.question_pcm},
        }

    def _barge_in(self, onset: np.ndarray, *, played_ms: int, response_id: str | None) -> Actions:
        turn = self.turn
        played_ms = max(played_ms, self.turn_taking.aligner.played_ms)
        self._drop_turn()
        self.turn_taking.aligner.clear()
        onset_pcm = onset.astype("<f4", copy=False).tobytes()
        actions: Actions = {"release_requests": [JUDGE, LEAD_IN, ANSWER], "cancel_wakes": [JUDGE, LEAD_IN]}
        if turn is None or self.options.keep_interrupted and played_ms >= self.options.false_start_ms:
            actions["rollback_turn"] = {"pcm": onset_pcm}
            return actions
        items = list(turn.user_item_ids)
        if response_id is not None:
            items.append(f"item_{response_id}")
        false_start = self.options.false_start_ms > 0 and played_ms < self.options.false_start_ms
        actions["rollback_turn"] = {
            "item_ids": items,
            "pcm": turn.question_pcm + onset_pcm if false_start else onset_pcm,
        }
        return actions

    def _advance(self, turn: Turn) -> Actions:
        """Move a released Think-First turn on: lead-in while reasoning, then Phase 2 after the lead-in."""
        if turn is not self.turn or turn.held or turn.answering:
            return {}
        if not turn.phase1_done:
            if self.options.lead_in and turn.lead_in == "none":
                turn.lead_in = "pending"
                ctx = turn.context
                prompt = build_lead_in_prompt(ctx.messages, audios=ctx.audios, reply_prefix=self.options.reply_prefix)
                sampling = _stage0_sampling(
                    ctx.sampling,
                    max_tokens=self.options.lead_in_max_tokens,
                    stop_token_ids=list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS),
                    output_kind=RequestOutputKind.DELTA,
                )
                return {"submit_requests": [DuplexPluginRequest(LEAD_IN, 0, prompt, sampling, final_stage_id=1)]}
            return {}
        actions: Actions = {}
        if turn.lead_in == "pending":
            # Phase 1 ended before the lead-in played: drop it and answer now.
            turn.lead_in, turn.lead_in_events = "done", []
            actions = {"release_requests": [LEAD_IN]}
        elif turn.lead_in == "playing":
            return {"wake_after_s": {LEAD_IN: LEAD_IN_WAIT_S}}
        turn.answering = True
        ctx = turn.context
        prompt = build_spoken_prompt(
            ctx.messages,
            audios=ctx.audios,
            system_prompt=ctx.system_prompt,
            thought="".join(turn.thought),
            reply_prefix=self.options.reply_prefix,
        )
        sampling = _stage0_sampling(ctx.sampling, output_kind=RequestOutputKind.DELTA)
        return merge_actions(
            actions,
            {
                "cancel_wakes": [LEAD_IN],
                "submit_requests": [DuplexPluginRequest(ANSWER, 0, prompt, sampling, final_stage_id=1)],
            },
        )

    def _play_lead_in(self, turn: Turn) -> Actions:
        turn.lead_in = "playing"
        buffered, turn.lead_in_events = turn.lead_in_events, []
        finished = any(e.get("_lead_in_finished") for e in buffered)
        events = [e for e in buffered if not e.get("_lead_in_finished")]
        actions: Actions = {"promoted_model_events": self._as_response(turn, events, final=False)}
        if finished:
            turn.lead_in = "done"
            merge_actions(actions, self._advance(turn))
        return actions

    def _drop_turn(self) -> None:
        turn, self.turn = self.turn, None
        if turn is not None:
            self.data_plane.taps.pop(turn.request_id, None)

    def on_session_closed(self) -> None:
        self._drop_turn()


def question_pcm(payload: Mapping[str, object]) -> bytes:
    audio = payload.get("audio")
    return base64.b64decode(audio) if isinstance(audio, str) and audio else b""


def unanswered_user_item_ids(conversation: Sequence[object], item_ids: Sequence[object]) -> tuple[str, ...]:
    """The user items this turn answers: those after the last assistant message."""
    history = [m if isinstance(m, Mapping) else {} for m in conversation]
    start = unanswered_turn_start(history)
    return tuple(
        str(item_id)
        for message, item_id in list(zip(history, item_ids))[start:]
        if message.get("role") == "user" and isinstance(item_id, str)
    )


__all__ = ["DuplexV0Turns", "Turn", "TurnContext", "merge_actions", "question_pcm", "unanswered_user_item_ids"]
