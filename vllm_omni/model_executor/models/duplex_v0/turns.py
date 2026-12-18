# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session turn policy of RightNowAI/duplex-v0 (upstream ``serving/server.py`` ``Session``).

A turn starts as an ordinary committed user turn with a response. Its first
request is the answer, or Think-First Phase 1. This module only decides; the
runner acts on the plugin actions it returns (see
``DuplexModelPlugin.on_plugin_request_output``). Every action is scoped to the
turn's group, its first request's id, so ending a turn stops all its plugin
requests and timers at once, and a result of an earlier turn never reaches the
current one. Actions are lists applied in order, one entry per decision.

Whether a reply is held lives here alone (``holding``); the frame scorer gets
it as an input. A speculative start first exists as a ``Speculation``: the
commit it asked for, identified by the user items the commit adds. It becomes
the held turn only when a planned turn answers those items, and a commit that
adds no item discards it. Once planned, a turn belongs to its epoch: a newer
epoch means its response was cancelled. A held turn also belongs to the user
items it was planned with: a client edit that adds a user item or deletes its
question withdraws it, so a reply to an older conversation is never released.

A turn's prompt reads every unanswered user item, but it owns only the ones no
earlier turn read: a question whose reply was cancelled stays in the history as
context of the next turn and is never rolled back with it. The turn's audio is
kept per owned item (``committed_audio_segments``), so a rollback restores the
audio of the items that still exist and nothing of the ones the client deleted.

- Speculative turn (``judge``): the turn commits at once, its output is held
  here, and the endpoint judge runs as a plugin request. ``yes``, a judge
  failure or timeout, or ``judge_timeout_ms`` of quiet releases the held
  output. Renewed speech or ``no`` rolls the turn back: the response is
  cancelled, its owned items deleted, and their audio returns to the front of
  the input buffer, where the caller's new words follow it.
- Think-First: Phase 1 reasons without speaking and ends at Stage 0. A lead-in
  (a plugin request through Token2Wav) plays once the caller has been quiet
  ``lead_in_after_ms``. Phase 2 (a plugin request) answers with the thought;
  its output is emitted as the response's own. If Phase 1 ends before the
  lead-in plays, the lead-in is dropped and Phase 2 starts at once.
- Barge-in: a controller STOP while the reply plays interrupts it. Under
  ``false_start_ms`` of played audio the question and answer are removed and
  the question audio is restored before the onset; with ``keep_interrupted``
  both stay; otherwise both are removed and only the onset is kept. The onset
  is the speech the session dropped while the reply played; the interrupting
  append itself is written as usual.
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
from vllm_omni.engine.duplex.plugin import (
    DuplexDataPlaneContext,
    DuplexPluginRequest,
    DuplexPluginStep,
    DuplexRollbackAudio,
    DuplexRollbackTurn,
)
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
Steps = list[DuplexPluginStep]
#: Committed audio of one user item (``None``: the payload did not say which).
QuestionAudio = tuple[str | None, bytes]

JUDGE, LEAD_IN, ANSWER = "judge", "leadin", "answer"
#: Longest wait for a playing lead-in to finish before Phase 2 starts without it.
LEAD_IN_WAIT_S = 30.0

_LISTEN = {"action": "listen", "reason": "duplex_v0_held", "buffer_audio": True, "defer_runtime_append": True}
_CONTINUE = {"action": "continue_output", "reason": "duplex_v0_backchannel", "buffer_audio": False}
_BARGE_IN = {"action": "barge_in", "reason": "duplex_v0_stop", "cancel_reason": "turn_detected", "buffer_audio": True}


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
class Speculation:
    """A speculative start whose commit has not been planned as a turn yet."""

    #: User items present before the commit: the commit's own items are the new ones.
    known_items: frozenset[str]
    #: The caller resumed, or the quiet ran out, before the turn was planned.
    outcome: Literal["held", "withdrawn", "released"] = "held"


@dataclass
class Turn:
    request_id: str
    epoch: int
    #: The unanswered user items the prompt reads.
    user_item_ids: tuple[str, ...]
    #: The items this turn rolls back: those no earlier turn read.
    owned_items: tuple[str, ...]
    #: The audio committed for this turn, per owned item.
    question: tuple[DuplexRollbackAudio, ...]
    context: TurnContext
    held: bool = False
    #: User items a held turn was planned with: any other one makes its reply stale.
    known_user_items: frozenset[str] = frozenset()
    think: bool = False
    held_events: list[dict[str, object]] = field(default_factory=list)
    thought: list[str] = field(default_factory=list)
    phase1_done: bool = False
    #: Playback of the lead-in: not asked for, waiting for quiet, playing, over.
    lead_in: Literal["none", "pending", "playing", "done"] = "none"
    #: Lead-in output generated while it waits for quiet.
    lead_in_events: list[dict[str, object]] = field(default_factory=list)
    #: Whether the lead-in request finished generating (independent of playback).
    lead_in_generated: bool = False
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
        self.speculation: Speculation | None = None
        #: The unanswered user items the last turn read; a later turn does not own them.
        self._read_items: frozenset[str] = frozenset()

    @property
    def holding(self) -> bool:
        """Whether a speculative reply is held: speech now withdraws it and quiet releases it."""
        spec = self.speculation
        return (spec is not None and spec.outcome == "held") or (self.turn is not None and self.turn.held)

    # ------------------------------------------------------------------ #
    # Caller audio                                                       #
    # ------------------------------------------------------------------ #

    async def on_audio(
        self,
        pcm16k: np.ndarray,
        *,
        assistant_playing: bool,
        played_ms: int,
        response_id: str | None,
        epoch: int,
        user_item_ids: frozenset[str],
    ) -> Actions:
        """Score caller audio; return the hook result for this append."""
        steps = self._sync(epoch=epoch, user_item_ids=user_item_ids)
        result: Actions = {}
        overlap: Mapping[str, object] | None = None
        playing = assistant_playing and not self.holding
        outputs = await self.turn_taking.step(pcm16k, assistant_playing=playing, held=self.holding)
        for out in outputs:
            if out.event is E.EAGER_END:
                result["commit_turn"] = True
                self.speculation = Speculation(known_items=user_item_ids)
            elif out.event is E.TURN_END and out.metadata.get("release"):
                steps += self._release(scored=True)
            elif out.event is E.TURN_END:
                result["commit_turn"] = True
            elif out.event is E.RESUMED:
                steps += self._withdraw(scored=True)
                overlap = None
            elif out.event is E.TAKEN:
                onset = np.asarray(out.metadata.get("onset", ()), dtype=np.float32)
                result["after_barge_in"] = self._barge_in(onset, played_ms=played_ms, response_id=response_id)
                overlap = _BARGE_IN
            elif out.event is E.BACKCHANNEL and overlap is None:
                overlap = _CONTINUE
        if overlap is None and playing and self.turn_taking.detects_turns:
            overlap = _CONTINUE  # no barge-in: the append is dropped, as the frame scorer assumes
        turn = self.turn
        if overlap is None and turn is not None and turn.held:
            overlap = _LISTEN  # the caller's words during a hold belong to the turn
        if overlap is not None:
            result["overlap_decision"] = dict(overlap)
        if turn is not None and turn.lead_in == "pending" and self._lead_in_may_play():
            steps += self._play_lead_in(turn)
        if steps:
            result["plugin_actions"] = steps
        return result

    def _sync(self, *, epoch: int, user_item_ids: frozenset[str]) -> Steps:
        """Forget what the session has moved past since the last append.

        A newer epoch means the turn's response was cancelled, so its requests
        are gone. A speculative commit that added no item never became a turn.
        """
        steps: Steps = []
        spec = self.speculation
        if spec is not None and not user_item_ids - spec.known_items:
            self.speculation = None
            if spec.outcome == "held":
                self.turn_taking.withdraw()
        turn = self.turn
        if turn is not None and turn.epoch != epoch:
            self._drop_turn()
            steps.append({"group": turn.request_id, "end_group": True})
        return steps

    def _lead_in_may_play(self) -> bool:
        return self.turn_taking.silence_ms >= self.options.lead_in_after_ms

    # ------------------------------------------------------------------ #
    # Turn start                                                         #
    # ------------------------------------------------------------------ #

    def start_turn(
        self,
        request_id: str,
        *,
        epoch: int,
        user_item_ids: tuple[str, ...],
        question: Sequence[QuestionAudio],
        context: TurnContext,
        think: bool,
    ) -> Steps:
        """A committed turn's first request is planned; return the actions submitted with it."""
        steps: Steps = []
        old = self.turn
        if old is not None:
            self._drop_turn()
            steps.append({"group": old.request_id, "end_group": True})
        spec = self.speculation
        outcome = self._claim_speculation(user_item_ids)
        owned, audio = self._own(user_item_ids, question)
        turn = Turn(request_id, epoch, user_item_ids, owned, audio, context, held=outcome == "held", think=think)
        if outcome == "withdrawn":
            # The caller went on before this turn was planned: take it back at once.
            steps.append({"group": request_id, "end_group": True, "rollback_turn": _rollback(turn)})
            return steps
        held = turn.held
        if held and spec is not None:
            turn.known_user_items = spec.known_items | frozenset(user_item_ids)
        self.turn = turn
        if not held:
            self.turn_taking.aligner.start_reply()
        self.data_plane.taps[request_id] = lambda output, events: self._tap(turn, output, events)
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
            pcm = np.frombuffer(b"".join(entry["pcm"] for entry in audio), dtype="<f4")
            prompt = build_judge_prompt(pcm, prompt_version=self.options.judge_prompt)
            step: DuplexPluginStep = {
                "group": request_id,
                "submit_requests": [DuplexPluginRequest(JUDGE, 0, prompt, judge)],
            }
            if self.options.judge_request_timeout_s > 0:
                step["wake_after_s"] = {JUDGE: self.options.judge_request_timeout_s}
            steps.append(step)
        elif think:
            steps += self._advance(turn)
        return steps

    def _own(
        self, user_item_ids: tuple[str, ...], question: Sequence[QuestionAudio]
    ) -> tuple[tuple[str, ...], tuple[DuplexRollbackAudio, ...]]:
        """The items a new turn owns, and its audio per item."""
        audio_items = [item for item, _ in question if item is not None]
        owned = tuple(dict.fromkeys([*(i for i in user_item_ids if i not in self._read_items), *audio_items]))
        self._read_items = frozenset(user_item_ids) | frozenset(audio_items)
        audio: list[DuplexRollbackAudio] = []
        for item, pcm in question:
            # Audio the payload did not attribute belongs to the turn's last item.
            item = item if item is not None else (owned[-1] if owned else None)
            audio.append({"pcm": pcm} if item is None else {"pcm": pcm, "item_id": item})
        return owned, tuple(audio)

    def _claim_speculation(self, user_item_ids: tuple[str, ...]) -> str | None:
        """The speculation this turn answers, if any: it answers the items the speculative commit added."""
        spec = self.speculation
        if spec is None:
            return None
        if not set(user_item_ids) - spec.known_items:
            return None  # an earlier commit's turn: the speculation's commit is still to come
        self.speculation = None
        return spec.outcome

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

    def _current(self, group: str) -> Turn | None:
        turn = self.turn
        return turn if turn is not None and turn.request_id == group else None

    def on_request_output(
        self, group: str, tag: str, output: object | None, *, finished: bool, error: object
    ) -> Steps | None:
        turn = self._current(group)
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
                turn.lead_in_generated = finished
                return None
            steps: Steps = []
            if turn.lead_in == "pending":
                steps += self._play_lead_in(turn)
            steps.append({"group": group, "promoted_model_events": self._as_response(turn, events, final=False)})
            if finished and turn.lead_in != "done":
                turn.lead_in = "done"
                steps += self._advance(turn)
            return steps
        if tag == ANSWER:
            if error is not None:
                return [{"group": group, "fail_response": f"Think-First Phase 2 failed: {error}"}]
            events = [] if output is None else self.data_plane.project_output(output, context=turn.context.projection)
            return [{"group": group, "promoted_model_events": self._as_response(turn, events, final=True)}]
        return None

    def on_wake(self, group: str, tag: str) -> Steps | None:
        turn = self._current(group)
        if turn is None:
            return None
        if tag == JUDGE and turn.held:
            return self._release()  # fail-open, as upstream on a slow judge
        if tag == LEAD_IN and turn.lead_in == "playing":
            turn.lead_in = "done"
            return [{"group": group, "release_requests": [LEAD_IN]}, *self._advance(turn)]
        return None

    # ------------------------------------------------------------------ #
    # Transitions                                                        #
    # ------------------------------------------------------------------ #

    def _release(self, *, scored: bool = False) -> Steps:
        """Let the held reply play. ``scored``: the frame scorer already let go itself."""
        spec = self.speculation
        if spec is not None and spec.outcome == "held":
            spec.outcome = "released"
            return []
        turn = self.turn
        if turn is None or not turn.held:
            return []
        turn.held = False
        if scored:
            self.turn_taking.aligner.start_reply()
        else:
            self.turn_taking.release()
        events, turn.held_events = turn.held_events, []
        self._heard(events)
        step: DuplexPluginStep = {"group": turn.request_id, "release_requests": [JUDGE], "cancel_wakes": [JUDGE]}
        if events:
            step["promoted_model_events"] = events
        steps = [step]
        if turn.think:
            steps += self._advance(turn)
        return steps

    def on_user_items_changed(self, user_item_ids: frozenset[str]) -> Steps | None:
        """A client edit changed the user items: a held reply planned without it is stale."""
        turn = self.turn
        if turn is None or not turn.held:
            return None
        if not set(turn.owned_items) <= user_item_ids:
            # Part of its question was deleted. With none of its audio left, nothing resumes.
            kept = any(entry.get("item_id") in user_item_ids for entry in turn.question)
            return self._withdraw(forget=not kept)
        if user_item_ids - turn.known_user_items:
            return self._withdraw()
        return None

    def _withdraw(self, *, scored: bool = False, forget: bool = False) -> Steps:
        """Take the held reply back. ``scored``: the frame scorer already counted the new speech.

        ``forget``: the question is gone, so the caller's turn starts over.
        """
        spec = self.speculation
        if spec is not None and spec.outcome == "held":
            spec.outcome = "withdrawn"
            return []
        turn = self.turn
        if turn is None or not turn.held:
            return []
        if not scored:
            self.turn_taking.withdraw(forget=forget)
        self._drop_turn()
        return [{"group": turn.request_id, "end_group": True, "rollback_turn": _rollback(turn)}]

    def _barge_in(self, onset: np.ndarray, *, played_ms: int, response_id: str | None) -> Steps:
        turn = self.turn
        played_ms = max(played_ms, self.turn_taking.aligner.played_ms)
        self._drop_turn()
        self.turn_taking.aligner.clear()
        onset_pcm = onset.astype("<f4", copy=False).tobytes()
        onset_audio: list[DuplexRollbackAudio] = [{"pcm": onset_pcm}] if onset_pcm else []
        if turn is None:
            return [{"rollback_turn": {"audio": onset_audio}}]
        step: DuplexPluginStep = {"group": turn.request_id, "end_group": True}
        if self.options.keep_interrupted and played_ms >= self.options.false_start_ms:
            step["rollback_turn"] = {"audio": onset_audio}
            return [step]
        # A false start: the question returns before the onset, except items the client deleted.
        false_start = self.options.false_start_ms > 0 and played_ms < self.options.false_start_ms
        step["rollback_turn"] = _rollback(
            turn,
            answer=f"item_{response_id}" if response_id is not None else None,
            restore=false_start,
            onset=onset_audio,
        )
        return [step]

    def _advance(self, turn: Turn) -> Steps:
        """Move a released Think-First turn on: lead-in while reasoning, then Phase 2 after the lead-in."""
        if turn is not self.turn or turn.held or turn.answering:
            return []
        group = turn.request_id
        ctx = turn.context
        if not turn.phase1_done:
            if self.options.lead_in and turn.lead_in == "none":
                turn.lead_in = "pending"
                prompt = build_lead_in_prompt(ctx.messages, audios=ctx.audios, reply_prefix=self.options.reply_prefix)
                sampling = _stage0_sampling(
                    ctx.sampling,
                    max_tokens=self.options.lead_in_max_tokens,
                    stop_token_ids=list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS),
                    output_kind=RequestOutputKind.DELTA,
                )
                request = DuplexPluginRequest(LEAD_IN, 0, prompt, sampling, final_stage_id=1)
                return [{"group": group, "submit_requests": [request]}]
            return []
        if turn.lead_in == "playing":
            return [{"group": group, "wake_after_s": {LEAD_IN: LEAD_IN_WAIT_S}}]
        step: DuplexPluginStep = {"group": group, "cancel_wakes": [LEAD_IN]}
        if turn.lead_in == "pending":
            # Phase 1 ended before the lead-in played: drop it and answer now.
            turn.lead_in, turn.lead_in_events = "done", []
            step["release_requests"] = [LEAD_IN]
        turn.answering = True
        prompt = build_spoken_prompt(
            ctx.messages,
            audios=ctx.audios,
            system_prompt=ctx.system_prompt,
            thought="".join(turn.thought),
            reply_prefix=self.options.reply_prefix,
        )
        sampling = _stage0_sampling(ctx.sampling, output_kind=RequestOutputKind.DELTA)
        step["submit_requests"] = [DuplexPluginRequest(ANSWER, 0, prompt, sampling, final_stage_id=1)]
        return [step]

    def _play_lead_in(self, turn: Turn) -> Steps:
        turn.lead_in = "playing"
        events, turn.lead_in_events = turn.lead_in_events, []
        promoted = self._as_response(turn, events, final=False)
        steps: Steps = [{"group": turn.request_id, "promoted_model_events": promoted}]
        if turn.lead_in_generated:
            turn.lead_in = "done"
            steps += self._advance(turn)
        return steps

    def _drop_turn(self) -> None:
        turn, self.turn = self.turn, None
        if turn is not None:
            self.data_plane.taps.pop(turn.request_id, None)

    def on_session_closed(self) -> None:
        self._drop_turn()
        self.speculation = None


def _rollback(
    turn: Turn,
    *,
    answer: str | None = None,
    restore: bool = True,
    onset: Sequence[DuplexRollbackAudio] = (),
) -> DuplexRollbackTurn:
    """Take back the items ``turn`` owns (and its ``answer``); ``restore`` their audio before ``onset``."""
    items = [*turn.owned_items, *([answer] if answer is not None else [])]
    return {"item_ids": items, "audio": [*(turn.question if restore else ()), *onset]}


def question_audio(payload: Mapping[str, object]) -> tuple[QuestionAudio, ...]:
    """The committed audio of ``payload``, split into its user items (``committed_audio_segments``)."""
    audio = payload.get("audio")
    raw = base64.b64decode(audio) if isinstance(audio, str) and audio else b""
    if not raw:
        return ()
    segments = payload.get("committed_audio_segments")
    if isinstance(segments, list) and segments:
        parts: list[QuestionAudio] = []
        offset = 0
        for segment in segments:
            item = segment.get("item_id") if isinstance(segment, Mapping) else None
            size = segment.get("byte_count") if isinstance(segment, Mapping) else None
            if not isinstance(item, str) or not isinstance(size, int) or size < 0 or offset + size > len(raw):
                break
            parts.append((item, raw[offset : offset + size]))
            offset += size
        else:
            return (*parts, (None, raw[offset:])) if offset < len(raw) else tuple(parts)
    item = payload.get("realtime_item_id")
    return ((item if isinstance(item, str) else None, raw),)


def unanswered_user_item_ids(conversation: Sequence[object], item_ids: Sequence[object]) -> tuple[str, ...]:
    """The user items this turn answers: those after the last assistant message."""
    history = [m if isinstance(m, Mapping) else {} for m in conversation]
    start = unanswered_turn_start(history)
    return tuple(
        str(item_id)
        for message, item_id in list(zip(history, item_ids))[start:]
        if message.get("role") == "user" and isinstance(item_id, str)
    )


__all__ = ["DuplexV0Turns", "Speculation", "Turn", "TurnContext", "question_audio", "unanswered_user_item_ids"]
