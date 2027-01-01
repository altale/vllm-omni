# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session turn policy of RightNowAI/duplex-v0 (upstream ``serving/server.py`` ``Session``).

This module only decides. It returns steps, which ``session.py`` runs in order
on the session's worker, so a decision never waits halfway through a state
change. Every step names its turn, so a late step or result of an earlier turn
never touches the current one.

Whether a reply is held lives here alone (``holding``); the frame scorer gets
it as an input. A turn owns only the audio items committed for it, and a
rollback takes back only those. ``docs/design/fullduplex-duplex-v0.md``
describes the turn lifecycle, Think-First, and the barge-in outcomes.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pybase64 as base64
from vllm.sampling_params import RequestOutputKind

from vllm_omni.engine.duplex.history import unanswered_turn_start
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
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
from vllm_omni.model_executor.models.duplex_v0.requests import (
    Rollback,
    RollbackAudio,
    TurnRequest,
    TurnStep,
)
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
    from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options

E = TurnControllerEvent
Steps = list[TurnStep]
#: Committed audio of one user item (``None``: the payload did not say which).
QuestionAudio = tuple[str | None, bytes]

JUDGE, LEAD_IN, ANSWER = "judge", "leadin", "answer"
#: Timer for a reply that waits for the caller's quiet while no audio arrives.
QUIET = "quiet"
#: Longest wait for the lead-in to be generated before Phase 2 starts without it.
LEAD_IN_WAIT_S = 30.0
#: Upstream samples thoughts and verdicts without the spoken reply's penalty and nucleus.
_PLAIN_SAMPLING: dict[str, object] = {"repetition_penalty": 1.0, "top_p": 1.0}

#: The caller's turn goes on while the reply to it is being taken back.
_LISTEN = {"action": "listen", "reason": "duplex_v0_taking_back", "buffer_audio": True, "defer_runtime_append": True}
#: The session drops the append; the frame scorer remembers it.
_BACKCHANNEL = {"action": "listen", "reason": "duplex_v0_backchannel", "buffer_audio": False, "force_listen": False}


def _pcm_entry(pcm: np.ndarray) -> list[RollbackAudio]:
    return [{"pcm": pcm.astype("<f4", copy=False).tobytes()}] if pcm.size else []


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
    #: Withdrawn: what the caller said during the hold.
    onset: list[RollbackAudio] = field(default_factory=list)


@dataclass
class Turn:
    request_id: str
    epoch: int
    #: The history items its prompt read: a client edit of one makes a held reply stale.
    read_items: frozenset[str]
    #: The audio committed for this turn, per item the client has not deleted. The turn owns these items.
    question: tuple[RollbackAudio, ...]
    context: TurnContext
    held: bool = False
    #: The judge said the caller will go on: only quiet releases the reply now.
    judged_no: bool = False
    #: Its rollback is on the way: the caller spoke again before it was planned.
    withdrawn: bool = False
    #: Samples received when the running quiet timer was set.
    quiet_mark: int = 0
    think: bool = False
    held_events: list[dict[str, object]] = field(default_factory=list)
    thought: list[str] = field(default_factory=list)
    phase1_done: bool = False
    #: ``done``: it finished generating, or was given up.
    lead_in: Literal["none", "generating", "done"] = "none"
    #: The lead-in, and the answer behind it, waiting for the caller's quiet.
    queue: list[dict[str, object]] = field(default_factory=list)
    #: Some of the Think-First reply was emitted.
    audible: bool = False
    #: What goes between the lead-in's text and the answer's.
    separator: str = ""
    answering: bool = False

    @property
    def owned_items(self) -> list[str]:
        return list(dict.fromkeys(entry["item_id"] for entry in self.question if "item_id" in entry))


@dataclass
class AudioDecision:
    """What one append means for the session."""

    steps: Steps
    #: Whether the append belongs to the caller's turn; ``None`` leaves it to the session's energy gate.
    is_speech: bool | None = None
    #: The caller's turn ends with this append.
    commit: bool = False
    #: How the session handles the append while a reply is generating or playing.
    overlap: dict[str, object] | None = None
    #: The caller interrupts the reply: actions for after it is interrupted.
    interruption: Steps | None = None


class DuplexV0Turns:
    """Turn state of one session; every method runs on the session loop."""

    def __init__(
        self,
        *,
        options: DuplexV0Options,
        data_plane: DuplexV0DataPlane,
        turn_taking: DuplexV0TurnTaking,
        post: Callable[[Steps], None],
    ) -> None:
        self.options = options
        self.data_plane = data_plane
        self.turn_taking = turn_taking
        #: Runs actions decided outside the session's worker.
        self._post = post
        self.turn: Turn | None = None
        self.speculation: Speculation | None = None

    @property
    def holding(self) -> bool:
        """Whether a speculative reply is held: speech now withdraws it and quiet releases it."""
        spec, turn = self.speculation, self.turn
        return (spec is not None and spec.outcome == "held") or (turn is not None and turn.held and not turn.withdrawn)

    @property
    def taking_back(self) -> bool:
        """Whether a withdrawn reply still occupies the session: speech now goes on with the caller's turn."""
        spec, turn = self.speculation, self.turn
        return (spec is not None and spec.outcome == "withdrawn") or (turn is not None and turn.withdrawn)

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
        buffered: bool,
    ) -> AudioDecision:
        """Score caller audio and decide what this append means.

        ``assistant_playing``: a reply is generating or playing. ``buffered``:
        the session's input holds audio of the caller's turn.
        """
        steps = self._sync(epoch=epoch, user_item_ids=user_item_ids, replying=assistant_playing)
        result = AudioDecision(steps)
        taking_back = self.taking_back
        heard = await self.turn_taking.step(
            pcm16k,
            assistant_playing=assistant_playing and not taking_back,
            held=self.holding,
            buffered=buffered or taking_back,
            # One commit at a time: the next waits until this one's turn is planned or taken back.
            can_commit=self.speculation is None and not taking_back,
        )
        before = _pcm_entry(heard.before)
        for out in heard.outputs:
            if out.event is E.EAGER_END:
                result.commit = True
                self.speculation = Speculation(known_items=user_item_ids)
            elif out.event is E.TURN_END and out.metadata.get("release"):
                steps += self._release(scored=True)
            elif out.event is E.TURN_END:
                result.commit = True
            elif out.event is E.RESUMED and result.commit:
                result.commit = False
                self.speculation = None  # the caller went on within this append: nothing was committed yet
            elif out.event is E.RESUMED:
                steps += self._withdraw(before)
                before = []
            elif out.event is E.TAKEN:
                result.interruption = self._barge_in(before, played_ms=played_ms, response_id=response_id)
                before = []
        if before:
            steps.append({"rollback": {"audio": before}})
        if self.turn_taking.detects_turns:
            result.is_speech = heard.written
            if not heard.written:
                result.overlap = dict(_BACKCHANNEL)
            elif self.taking_back:
                result.overlap = dict(_LISTEN)
        turn = self.turn
        if turn is not None and turn.queue and self._lead_in_may_play():
            steps += self._play(turn, [])
        return result

    def _sync(self, *, epoch: int, user_item_ids: frozenset[str], replying: bool) -> Steps:
        """Forget what the session has moved past since the last append.

        A newer epoch means the turn's response was cancelled, so its requests
        are gone. Once its reply neither generates nor plays, a turn is over:
        an interruption from then on is not about it. A speculative commit that
        added no item never became a turn.
        """
        if self.speculation is not None and not (replying and user_item_ids - self.speculation.known_items):
            self.speculation = None
        turn = self.turn
        if turn is not None and (turn.epoch != epoch or not replying):
            self._drop_turn()
            return [{"turn": turn.request_id, "end": True}]
        return []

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
        read_items: frozenset[str],
        question: Sequence[QuestionAudio],
        context: TurnContext,
        think: bool,
    ) -> Steps:
        """A committed turn's first request is planned; return the actions that follow its submission.

        ``user_item_ids`` are the user items it answers, ``read_items`` every
        history item in its prompt.
        """
        steps: Steps = []
        old = self.turn
        if old is not None:
            self._drop_turn()
            steps.append({"turn": old.request_id, "end": True})
        spec = self._claim_speculation(user_item_ids)
        outcome = spec.outcome if spec is not None else None
        audio: list[RollbackAudio] = []
        for item, pcm in question:
            audio.append({"pcm": pcm} if item is None else {"pcm": pcm, "item_id": item})
        turn = Turn(
            request_id,
            epoch,
            read_items,
            tuple(audio),
            context,
            held=outcome in ("held", "withdrawn"),
            withdrawn=outcome == "withdrawn",
            think=think,
        )
        self.turn = turn
        self.data_plane.stream(request_id).tap = lambda output, events: self._tap(turn, output, events)
        if spec is not None and turn.withdrawn:
            # The caller went on before this turn was planned: take it back.
            steps.append({"turn": request_id, "end": True, "rollback": _rollback(turn, onset=spec.onset)})
            return steps
        if not turn.held:
            self.turn_taking.aligner.start_reply()
        if turn.held:
            judge = _stage0_sampling(
                context.sampling,
                temperature=0.0,
                max_tokens=1,
                skip_special_tokens=False,
                **_PLAIN_SAMPLING,
                stop=[],
                stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            pcm = np.frombuffer(b"".join(entry["pcm"] for entry in audio), dtype="<f4")
            prompt = build_judge_prompt(pcm, prompt_version=self.options.judge_prompt)
            step: TurnStep = {
                "turn": request_id,
                "submit": [TurnRequest(JUDGE, 0, prompt, judge)],
                "wake_after_s": {JUDGE: self.options.judge_request_timeout_s},
            }
            turn.quiet_mark = self.turn_taking.received
            steps.append(step)
        elif think:
            steps += self._advance(turn)
        return steps

    def _claim_speculation(self, user_item_ids: tuple[str, ...]) -> Speculation | None:
        """The speculation this turn answers, if any: it answers the items the speculative commit added."""
        spec = self.speculation
        if spec is None:
            return None
        if not set(user_item_ids) - spec.known_items:
            return None  # an earlier commit's turn: the speculation's commit is still to come
        self.speculation = None
        return spec

    def think_sampling(self, base: object) -> object:
        return _stage0_sampling(
            base,
            max_tokens=self.options.think_max_tokens,
            stop=[THINK_CLOSE],
            stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
            skip_special_tokens=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            **_PLAIN_SAMPLING,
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
            self.data_plane.untap(turn.request_id)
            self._post(self._advance(turn))
            return []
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
        """An extra request's events, emitted as the response's own request."""
        out = []
        for event in events:
            event = {**event, "data_plane_request_id": turn.request_id}
            if not final:
                event["end_of_turn"] = False
                event["audio_complete"] = False
            out.append(event)
        return out

    def _current(self, request_id: str) -> Turn | None:
        turn = self.turn
        return turn if turn is not None and turn.request_id == request_id else None

    def on_request_output(
        self, request_id: str, tag: str, output: object | None, *, finished: bool, error: object
    ) -> Steps | None:
        turn = self._current(request_id)
        if turn is None:
            return None
        if tag == JUDGE:
            if not turn.held or not finished:
                return None
            verdict = None if error is not None else parse_judge_verdict(_completion_text(output))
            turn.judged_no = verdict is False
            return None if turn.judged_no else self._release()
        if tag == LEAD_IN:
            if error is not None:
                turn.lead_in = "done"
                return self._advance(turn)
            events = [] if output is None else self.data_plane.project_output(output, context=turn.context.projection)
            for event in events:
                if text := str(event["text"]):
                    turn.separator = "" if text[-1].isspace() else " "
            steps = self._play(turn, self._as_response(turn, events, final=False))
            if finished:
                turn.lead_in = "done"
                steps += self._advance(turn)
            return steps
        if tag == ANSWER:
            if error is not None:
                return [{"turn": request_id, "fail": f"Think-First Phase 2 failed: {error}"}]
            events = [] if output is None else self.data_plane.project_output(output, context=turn.context.projection)
            for event in events:
                if text := str(event["text"]):
                    event["text"], turn.separator = turn.separator + text, ""
            return self._play(turn, self._as_response(turn, events, final=True), lead_in=False)
        return None

    def on_wake(self, request_id: str, tag: str) -> Steps | None:
        turn = self._current(request_id)
        if turn is None:
            return None
        if tag == JUDGE and self.holding:
            # Fail open on a slow judge, which upstream leaves to the caller's quiet.
            # After a ``no`` only that quiet releases the reply, unless no audio comes.
            if turn.judged_no and self._audio_arrived(turn):
                return [{"turn": request_id, "wake_after_s": {JUDGE: self.options.judge_request_timeout_s}}]
            return self._release()
        if tag == QUIET and turn.queue:
            if self._audio_arrived(turn):
                return [{"turn": request_id, "wake_after_s": {QUIET: self.options.lead_in_after_ms / 1000}}]
            return self._play(turn, [], quiet=True)
        if tag == LEAD_IN and turn.lead_in == "generating":
            turn.lead_in = "done"
            return [{"turn": request_id, "release": [LEAD_IN]}, *self._advance(turn)]
        return None

    def _audio_arrived(self, turn: Turn) -> bool:
        """Whether the caller's audio moved on since the turn's quiet timer was set; marks the next one."""
        mark, turn.quiet_mark = turn.quiet_mark, self.turn_taking.received
        return mark != turn.quiet_mark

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
        step: TurnStep = {"turn": turn.request_id, "release": [JUDGE], "cancel_wakes": [JUDGE]}
        if events:
            step["emit"] = events
        steps = [step]
        if turn.think:
            steps += self._advance(turn)
        return steps

    def on_conversation_edited(
        self, before: Mapping[str, object], after: Mapping[str, object], *, settings_changed: bool
    ) -> Steps | None:
        """The client edited the history (messages by item id): a held reply that did not read it that way is stale."""
        turn = self.turn
        if turn is None or turn.withdrawn:
            return None
        if not turn.held:
            # A false start of the released reply asks only what is left of the question.
            deleted = before.keys() - after.keys()
            turn.question = tuple(entry for entry in turn.question if entry.get("item_id") not in deleted)
            return None
        edited = {item for item, message in before.items() if after.get(item) != message}
        if not (settings_changed or after.keys() - before.keys() or edited & turn.read_items):
            return None
        # With none of the question's audio left, the caller's turn starts over.
        forget = all(item not in after for item in turn.owned_items)
        return self._withdraw(_pcm_entry(self.turn_taking.take_back(forget=forget)))

    def on_client_barge_in(self, *, played_ms: int, response_id: str | None, epoch: int) -> Steps | None:
        """The client interrupts the reply: as a controller STOP. ``None`` leaves it to the session."""
        turn = self.turn
        if not self.turn_taking.detects_turns or self.speculation is not None:
            return None
        if turn is None or turn.withdrawn or turn.epoch != epoch:
            return None
        onset = _pcm_entry(self.turn_taking.take_back(interrupted=True))
        if turn.held:
            return self._withdraw(onset)
        return self._barge_in(onset, played_ms=played_ms, response_id=response_id)

    def _withdraw(self, onset: list[RollbackAudio]) -> Steps:
        """Take the held reply back; ``onset`` is what the caller said during the hold."""
        spec = self.speculation
        if spec is not None and spec.outcome == "held":
            spec.outcome, spec.onset = "withdrawn", onset
            return []
        turn = self.turn
        if turn is None or not turn.held:
            return []
        self._drop_turn()
        return [{"turn": turn.request_id, "end": True, "rollback": _rollback(turn, onset=onset)}]

    def _barge_in(self, onset: list[RollbackAudio], *, played_ms: int, response_id: str | None) -> Steps:
        turn = self.turn
        played_ms = max(played_ms, self.turn_taking.aligner.played_ms)
        self._drop_turn()
        self.turn_taking.aligner.clear()
        if turn is None:
            return [{"rollback": {"audio": onset}}]
        step: TurnStep = {"turn": turn.request_id, "end": True}
        if self.options.keep_interrupted and played_ms >= self.options.false_start_ms:
            step["rollback"] = {"audio": onset}
            return [step]
        # A false start: the question returns before the onset.
        false_start = self.options.false_start_ms > 0 and played_ms < self.options.false_start_ms
        if false_start:
            for entry in turn.question:
                self.turn_taking.count_speech(np.frombuffer(entry["pcm"], dtype="<f4"))
        step["rollback"] = _rollback(
            turn,
            answer=f"item_{response_id}" if response_id is not None else None,
            restore=false_start,
            onset=onset,
        )
        return [step]

    def _advance(self, turn: Turn) -> Steps:
        """Move a released Think-First turn on: a lead-in while it reasons, then Phase 2 after the lead-in."""
        if turn is not self.turn or turn.held or turn.answering:
            return []
        request_id = turn.request_id
        ctx = turn.context
        if not turn.phase1_done:
            if not self.options.lead_in or turn.lead_in != "none":
                return []
            turn.lead_in = "generating"
            prompt = build_lead_in_prompt(ctx.messages, audios=ctx.audios, reply_prefix=self.options.reply_prefix)
            sampling = _stage0_sampling(
                ctx.sampling,
                max_tokens=self.options.lead_in_max_tokens,
                stop_token_ids=list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS),
                output_kind=RequestOutputKind.DELTA,
            )
            request = TurnRequest(LEAD_IN, 0, prompt, sampling, final_stage_id=1)
            return [{"turn": request_id, "submit": [request]}]
        if turn.lead_in == "generating":
            return [{"turn": request_id, "wake_after_s": {LEAD_IN: LEAD_IN_WAIT_S}}]
        turn.answering = True
        prompt = build_spoken_prompt(
            ctx.messages,
            audios=ctx.audios,
            system_prompt=ctx.system_prompt,
            thought="".join(turn.thought),
            reply_prefix=self.options.reply_prefix,
        )
        sampling = _stage0_sampling(ctx.sampling, output_kind=RequestOutputKind.DELTA)
        answer = TurnRequest(ANSWER, 0, prompt, sampling, final_stage_id=1)
        return [{"turn": request_id, "cancel_wakes": [LEAD_IN], "submit": [answer]}]

    def _play(self, turn: Turn, events: list[dict[str, object]], *, lead_in: bool = True, quiet: bool = False) -> Steps:
        """Emit Think-First output. A lead-in, and what follows it, waits for the caller's quiet.

        The caller's audio is the clock, as upstream. A client that sends none
        gets the reply after the same time on a timer.
        """
        if not turn.audible and (lead_in or turn.queue) and not quiet and not self._lead_in_may_play():
            waiting = bool(turn.queue)
            turn.queue.extend(events)
            if waiting or not events:
                return []
            turn.quiet_mark = self.turn_taking.received
            return [{"turn": turn.request_id, "wake_after_s": {QUIET: self.options.lead_in_after_ms / 1000}}]
        events, turn.queue = [*turn.queue, *events], []
        if not events:
            return []
        turn.audible = True
        self._heard(events)
        return [{"turn": turn.request_id, "cancel_wakes": [QUIET], "emit": events}]

    def _drop_turn(self) -> None:
        turn, self.turn = self.turn, None
        if turn is not None:
            self.data_plane.untap(turn.request_id)


def _rollback(
    turn: Turn,
    *,
    answer: str | None = None,
    restore: bool = True,
    onset: Sequence[RollbackAudio] = (),
) -> Rollback:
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
