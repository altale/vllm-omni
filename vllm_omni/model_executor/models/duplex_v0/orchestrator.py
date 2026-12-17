# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-duplex turn orchestrator for ``RightNowAI/duplex-v0`` (base model: Step-Audio R1.1).

Owns the ``DuplexV0TurnDetector`` privately and passes it the reply state, so the
reply state has one owner. Each turn is one ``_Reply``, as in the upstream
``serving/server.py`` Session: a speculative (held) reply, Think-First Phase 1, the
lead-in and Phase 2. ``_advance`` moves a reply to its next step. It runs only in
the runner's mailbox handlers, so every Session change stays on the owner loop.
Session resources and stage RPCs go through ``DuplexTurnOrchestrationHost``.
"""

from __future__ import annotations

import asyncio
import copy
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pybase64 as base64
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind

from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexStageRequestContext,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.plugin import (
    CommittedTurnStart,
    DuplexTurnOrchestrationHost,
    DuplexTurnOrchestrator,
)
from vllm_omni.engine.duplex.turn_detection import TurnDetectionResult, TurnDetectionSegment
from vllm_omni.model_executor.models.duplex_v0.detector import CallerSilenceMeter, DuplexV0TurnDetector
from vllm_omni.model_executor.models.duplex_v0.prompts import (
    STEP_AUDIO_SPEECH_STOP_TOKEN_IDS,
    STEP_AUDIO_TEXT_STOP_TOKEN_IDS,
    build_judge_prompt,
    build_lead_in_prompt,
    build_spoken_prompt,
    build_think_prompt,
    parse_judge_verdict,
)

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.context import StageOutput
    from vllm_omni.model_executor.models.duplex_v0.plugin import (
        DuplexV0Options,
        DuplexV0Plugin,
        DuplexV0PluginSessionState,
    )

logger = init_logger(__name__)

_SUBMIT_TIMEOUT_S = 10.0
#: Longest wait for a released lead-in to finish before Phase 2 starts without it.
_LEAD_IN_WAIT_TIMEOUT_S = 30.0


def _extract_completion_text(output: object) -> str:
    outputs = getattr(output, "outputs", None)
    if isinstance(outputs, Sequence) and outputs:
        text = getattr(outputs[0], "text", None)
        if isinstance(text, str):
            return text
    return ""


def _stage0_sampling(default_sampling: tuple[object, ...], **overrides: object) -> tuple[object, ...]:
    """Deep-copy default stage sampling params and apply Stage-0 field overrides."""
    sampling = list(copy.deepcopy(default_sampling))
    if sampling and sampling[0] is not None:
        p0 = sampling[0]
        for attr, value in overrides.items():
            if hasattr(p0, attr):
                setattr(p0, attr, value)
    return tuple(sampling)


class _CommittedTurnSubmitError(Exception):
    """A committed (non-speculative) turn could not be submitted; no response opened."""


@dataclass
class _Reply:
    """Single lifecycle state for one orchestrated duplex-v0 turn."""

    fence: DuplexFence
    held: bool
    is_think_phase: bool
    system_prompt: str = ""
    turn_messages: list[dict[str, object]] = field(default_factory=list)
    turn_audios: list[tuple[object, int]] = field(default_factory=list)
    snapshot_payload: dict[str, object] | None = None
    main_request_id: str | None = None
    initial_request_id: str = ""
    main_stage_id: int = 0
    judge_request_id: str | None = None
    lead_in_request_id: str | None = None
    judge_decided: bool = False
    judge_timer: asyncio.TimerHandle | None = None
    held_outputs: list[StageOutput] = field(default_factory=list)
    phase1_finished: bool = False
    phase1_output: object | None = None
    lead_in_started: bool = False
    lead_in_released: bool = False
    lead_in_finished: bool = False
    lead_in_outputs: list[StageOutput] = field(default_factory=list)
    lead_in_timer: asyncio.TimerHandle | None = None
    phase2_started: bool = False


class DuplexV0TurnOrchestrator(DuplexTurnOrchestrator):
    """Per-session turn orchestrator for ``RightNowAI/duplex-v0``."""

    def __init__(
        self,
        plugin: DuplexV0Plugin,
        host: DuplexTurnOrchestrationHost,
        *,
        options: DuplexV0Options,
        state: DuplexV0PluginSessionState,
        detector: DuplexV0TurnDetector | None,
    ) -> None:
        self._plugin = plugin
        self._host = host
        self._options = options
        self._state = state
        self._detector = detector
        # Without the detector, caller silence is still measured for the lead-in gate.
        self._silence_meter = CallerSilenceMeter(vad_db=options.vad_db) if detector is None else None
        self._reply: _Reply | None = None
        self._barge_action: str = "default"

    @property
    def is_held(self) -> bool:
        return self._reply is not None and self._reply.held

    @property
    def _lead_in_may_play(self) -> bool:
        # Upstream plays the lead-in once the caller has been quiet lead_in_after_ms.
        meter = self._detector if self._detector is not None else self._silence_meter
        return meter is not None and meter.silence_ms >= self._options.lead_in_after_ms

    @property
    def _assistant_played_ms(self) -> int:
        return self._detector.assistant_played_ms if self._detector is not None else 0

    def _is_live_reply(self, reply: _Reply) -> bool:
        return self._reply is reply and self._host.is_open and self._host.epoch == reply.fence.epoch

    @staticmethod
    def _cancel_timers(reply: _Reply) -> None:
        for name in ("judge_timer", "lead_in_timer"):
            timer = getattr(reply, name)
            if timer is not None:
                timer.cancel()
                setattr(reply, name, None)

    # ------------------------------------------------------------------ #
    # Dual-stream detection and playback hooks                           #
    # ------------------------------------------------------------------ #

    async def detect_input_audio(
        self, audio: str | bytes, *, fmt: str, sample_rate_hz: int | None
    ) -> list[TurnDetectionSegment] | None:
        if self._detector is None:
            if self._silence_meter is not None:
                self._silence_meter.push(audio, fmt=fmt, sample_rate_hz=sample_rate_hz)
            return None
        reply_held = self.is_held
        reply_active = reply_held or self._host.response_in_progress
        return await self._detector.process_segments(
            audio,
            fmt=fmt,
            sample_rate_hz=sample_rate_hz,
            reply_active=reply_active,
            reply_held=reply_held,
        )

    def on_assistant_audio(self, pcm_f32: np.ndarray, sample_rate_hz: int) -> None:
        if self._detector is not None:
            self._detector.on_assistant_audio(pcm_f32, sample_rate_hz)

    def on_playback_ack(self, *, played_ms: int, response_id: str | None) -> None:
        del response_id
        if self._detector is not None:
            self._detector.on_playback_ack(played_ms)

    def on_response_started(self, response_id: str) -> None:
        del response_id
        if self._detector is not None:
            self._detector.reset_played()

    def on_response_ended(self, *, playback_active: bool) -> None:
        if not playback_active and not self.is_held and self._detector is not None:
            self._detector.on_assistant_audio_cleared()

    def on_playback_settled(self) -> None:
        if not self.is_held and self._detector is not None:
            self._detector.on_assistant_audio_cleared()

    def on_reply_cleared(self) -> None:
        if self._detector is not None:
            self._detector.on_assistant_audio_cleared()

    def take_input_tail(self) -> dict[str, object] | None:
        if self._detector is None:
            return None
        pending, voiced = self._detector.take_pending()
        if pending.size == 0:
            return None
        return {
            "audio": base64.b64encode(pending.astype("<f4", copy=False).tobytes()).decode("ascii"),
            "format": "pcm_f32le",
            "sample_rate_hz": self._plugin.INPUT_SAMPLE_RATE_HZ,
            "is_speech": voiced,
        }

    def reset_turn_detection(self) -> None:
        if self._detector is not None:
            self._detector.reset()
        if self._silence_meter is not None:
            self._silence_meter.reset()

    # ------------------------------------------------------------------ #
    # Orchestrator-loop fast-path interception                           #
    # ------------------------------------------------------------------ #

    def on_stage_output_orchestrator(self, *, request_id: str, stage_id: int, output: object, finished: bool) -> bool:
        del stage_id
        reply = self._reply
        if reply is None or reply.judge_request_id != request_id:
            return False
        if finished:
            self._host.post_internal("speculative_judge_output", {"request_id": request_id, "output": output})
        return True

    def on_stage_failure_orchestrator(self, *, request_id: str | None, exc: BaseException) -> bool:
        reply = self._reply
        if request_id is None or reply is None:
            return False
        if reply.judge_request_id == request_id:
            self._host.post_internal("speculative_judge_error", {"request_id": request_id, "error": exc})
            return True
        if reply.lead_in_request_id == request_id:
            self._host.post_internal("lead_in_error", {"request_id": request_id, "error": exc})
            return True
        if reply.main_request_id == request_id and (reply.held or reply.is_think_phase):
            # Decided on the mailbox: a judge release queued ahead may change the reply's state.
            self._host.post_internal("main_error", {"request_id": request_id, "error": exc})
            return True
        return False

    # ------------------------------------------------------------------ #
    # Runner lifecycle hooks                                             #
    # ------------------------------------------------------------------ #

    async def on_detection_step(self, vad_result: TurnDetectionResult | None) -> None:
        reply = self._reply
        if reply is not None and reply.held and vad_result is not None:
            if vad_result.speculative_action == "withdraw" or vad_result.overlap_action == "barge_in":
                await self.withdraw_held("user_continued")
                return
            if vad_result.speculative_action == "release":
                # The detector reset its turn counters at that frame and has since
                # scored the rest of the append: resetting again here would erase them.
                await self._release_reply(
                    reply, vad_result.speculative_release_reason or "timeout", detector_reset=True
                )
                return
        reply = self._reply
        if (
            reply is not None
            and reply.lead_in_request_id is not None
            and not reply.lead_in_released
            and self._lead_in_may_play
        ):
            await self._release_lead_in(reply)
            await self._advance(reply)

    async def on_detection_idle(self, vad_result: TurnDetectionResult | None) -> None:
        if (
            vad_result is not None
            and vad_result.speculative_action == "start"
            and self._reply is None
            and not self._host.response_in_progress
        ):
            await self._start_reply(held=True)

    async def withdraw_held(self, reason: str) -> None:
        """Withdraw only a held speculative draft; never touch a released/playing reply."""
        reply = self._reply
        if reply is None or not reply.held:
            return
        await self._teardown_reply(reply, abort=True)
        logger.debug("Duplex session %s: speculative turn withdrawn (%s)", self._host.session_id, reason)

    async def maybe_start_committed_turn(
        self,
        payload: dict[str, object],
        *,
        fence: DuplexFence,
    ) -> tuple[CommittedTurnStart, str | None]:
        """Take committed Think-First audio turns and text-only turns.

        If a speculative draft is still held, withdraws it first (never cancels a
        released or playing reply). Both kinds register their first request with
        ``final_stage_id=0``: Think-First Phase 1 and a text-only answer end at
        Stage 0. Plain audio turns stay on the runner's append path.
        """
        if self.is_held:
            await self.withdraw_held("client_commit")

        prompt_session = self._host.build_prompt_session()
        modalities = prompt_session.get("modalities", ("text", "audio"))
        wants_audio = isinstance(modalities, Sequence) and "audio" in modalities
        if wants_audio and not self._options.think_first:
            return CommittedTurnStart.NOT_HANDLED, None

        try:
            response_id = await self._start_reply(
                held=False,
                committed_payload=payload,
                fence=fence,
                prompt_session=prompt_session,
            )
        except _CommittedTurnSubmitError:
            return CommittedTurnStart.FAILED, None
        return CommittedTurnStart.STARTED, response_id

    async def before_barge_in(self, *, response_id: str | None, reason: str) -> tuple[bool, int | None]:
        del reason
        committed_ms, _ = self._host.playback_stats(response_id)
        effective_ms = max(committed_ms, self._assistant_played_ms)
        if self._options.false_start_ms > 0 and effective_ms < self._options.false_start_ms:
            self._barge_action = "false_start"
        elif self._options.keep_interrupted:
            self._barge_action = "keep_interrupted"
        else:
            self._barge_action = "drop"
        await self.cancel_all(abort=True)
        suppress_commit = self._barge_action in {"false_start", "drop"}
        return suppress_commit, effective_ms if self._barge_action == "keep_interrupted" else None

    def after_barge_in(self, *, response_id: str | None, reason: str, prepend_barge_audio: object) -> None:
        del reason
        action, self._barge_action = self._barge_action, "default"
        if action == "keep_interrupted":
            self._host.trim_interrupted_assistant_word(response_id)
        restored = bytearray()
        if action == "false_start":
            restored.extend(self._host.rollback_user_turn_for_response(response_id))
        elif action == "drop":
            # Upstream end_reply without --keep-interrupted forgets the interrupted
            # question as well as the answer; the caller's new words start the turn.
            self._host.rollback_user_turn_for_response(response_id)
        if isinstance(prepend_barge_audio, str) and prepend_barge_audio:
            try:
                restored.extend(base64.b64decode(prepend_barge_audio, validate=True))
            except ValueError:  # binascii.Error: not base64, nothing to restore
                logger.debug("Ignoring barge-in onset audio that is not valid base64")
        if restored:
            self._host.restore_audio_bytes(bytes(restored))

    async def handle_stage_output(self, item: StageOutput) -> bool:
        reply = self._reply
        if reply is None:
            return False
        req_id = item.request_id
        if reply.main_request_id == req_id:
            if reply.is_think_phase:
                if item.context.segment_finished:
                    reply.main_request_id = None
                    reply.phase1_finished = True
                    reply.phase1_output = item.output
                    self._plugin.data_plane.close_stream(req_id)
                    await self._host.release_owned_request(stage_id=reply.main_stage_id, request_id=req_id, abort=False)
                    await self._advance(reply)
                return True
            if reply.held:
                reply.held_outputs.append(item)
                return True
            return False
        if reply.lead_in_request_id == req_id:
            await self._handle_lead_in_output(reply, item)
            await self._advance(reply)
            return True
        return False

    async def handle_internal(self, kind: str, payload: dict[str, object]) -> bool:
        reply = self._reply
        if kind == "speculative_judge_output":
            if reply is None or not reply.held or payload.get("request_id") != reply.judge_request_id:
                return True
            reply.judge_decided = True
            if reply.judge_timer is not None:
                reply.judge_timer.cancel()
                reply.judge_timer = None
            verdict = parse_judge_verdict(_extract_completion_text(payload.get("output")))
            if verdict is not False:
                await self._release_reply(reply, "judge_finished")
            else:
                judge_id, reply.judge_request_id = reply.judge_request_id, None
                if judge_id is not None:
                    self._plugin.unmark_stage0_only_request(judge_id)
                    await self._host.release_owned_request(stage_id=0, request_id=judge_id, abort=False)
            return True
        if kind == "speculative_judge_error":
            if reply is not None and reply.held and payload.get("request_id") == reply.judge_request_id:
                reply.judge_decided = True
                logger.warning("Endpoint judge %s; releasing speculative turn fail-open", kind)
                await self._release_reply(reply, kind)
            return True
        if kind == "speculative_judge_timeout":
            if reply is not None and reply.held and payload.get("request_id") == reply.judge_request_id:
                # Judge is still running on Stage 0: leave judge_decided=False so _release_reply aborts it.
                logger.warning("Endpoint judge %s; releasing speculative turn fail-open", kind)
                await self._release_reply(reply, kind)
            return True
        if kind == "main_error":
            await self._on_main_error(reply, payload.get("request_id"), payload.get("error"))
            return True
        if kind in {"lead_in_error", "lead_in_timeout"}:
            if reply is not None and payload.get("request_id") == reply.lead_in_request_id:
                logger.warning("Lead-in %s; continuing without it: %s", kind, payload.get("error"))
                await self._abort_lead_in(reply)
                await self._advance(reply)
            return True
        return False

    async def _on_main_error(self, reply: _Reply | None, request_id: object, exc: object) -> None:
        if not isinstance(request_id, str):
            return
        if reply is not None and request_id == reply.main_request_id:
            if reply.held:
                logger.warning("Held speculative main turn failed; withdrawing: %s", exc)
                await self.withdraw_held("main_stage_error")
                return
            logger.warning("Think-First Phase 1 failed on stage: %s", exc)
            await self._teardown_reply(reply, abort=True)
            self._host.fail_active_response("phase1_failed", f"Think-First Phase 1 failed: {exc}")
            return
        # A judge release ran before this failure reached the mailbox: the request
        # now serves the released response, unless a newer turn replaced it.
        logger.warning("Released speculative main turn failed: %s", exc)
        self._host.fail_active_response("main_failed", f"Duplex turn failed: {exc}", request_id=request_id)
        await self._host.release_owned_request(stage_id=0, request_id=request_id, abort=True)

    async def cancel_all(self, *, abort: bool = True) -> None:
        reply = self._reply
        if reply is not None:
            await self._teardown_reply(reply, abort=abort)

    # ------------------------------------------------------------------ #
    # Reply start, release and advance                                   #
    # ------------------------------------------------------------------ #

    async def _start_reply(
        self,
        *,
        held: bool,
        committed_payload: dict[str, object] | None = None,
        fence: DuplexFence | None = None,
        prompt_session: dict[str, object] | None = None,
    ) -> str | None:
        if self._reply is not None:
            # The runner admits a new turn only when no response is running, so a
            # reply left here is stale. Upstream ends the old reply before a new one.
            await self._teardown_reply(self._reply, abort=True)
        if held:
            snapshot_payload, snapshot_bytes = self._host.snapshot_audio()
            if snapshot_payload is None or snapshot_bytes <= 0:
                return None
            payload = snapshot_payload
            fence = DuplexFence(
                session_id=self._host.session_id,
                epoch=self._host.epoch,
                turn_id=self._host.turn_id,
            )
            prompt_session = self._host.build_prompt_session()
        else:
            assert committed_payload is not None and fence is not None and prompt_session is not None
            snapshot_payload = None
            payload = committed_payload

        modalities = prompt_session.get("modalities", ("text", "audio"))
        wants_audio = isinstance(modalities, Sequence) and "audio" in modalities
        is_think_phase = self._options.think_first and wants_audio
        default_sampling = self._host.default_sampling_params()

        system_prompt = ""
        turn_messages: list[dict[str, object]] = []
        turn_audios: list[tuple[object, int]] = []
        if is_think_phase:
            prepared = self._plugin.prepare_prompt_config(
                dict(prompt_session), state=self._state, payload=dict(payload), bind_history=not held
            )
            main_prompt, main_sampling, system_prompt, turn_messages, turn_audios = self._build_think_phase_request(
                prepared, payload
            )
            tag = "spec" if held else "think"
            main_req_id = duplex_resource_request_id(fence, f"{tag}-turn{fence.turn_id}-{uuid.uuid4().hex[:8]}")
            main_stage_id, main_final = 0, 0
            self._plugin.mark_stage0_only_request(main_req_id)
        else:
            main_req_id = duplex_resource_request_id(fence, f"spec-turn{fence.turn_id}-{uuid.uuid4().hex[:8]}")
            prepared = self._plugin.prepare_prompt_config(
                dict(prompt_session), state=self._state, payload=dict(payload), bind_history=not held
            )
            plan = await self._plugin.prepare_append_plan(
                request_id=main_req_id,
                fence=fence,
                session_config=prepared,
                runtime_config=self._host.runtime_config(),
                seq=self._host.input_seq,
                turn_seq=0,
                payload=payload,
                final=True,
                sampling_params=default_sampling[0] if default_sampling else None,
            )
            if not self._host.is_open or self._host.epoch != fence.epoch or self._reply is not None:
                self._plugin.data_plane.close_stream(main_req_id)
                self._plugin.unmark_stage0_only_request(main_req_id)
                return None
            main_prompt = plan.prompt
            main_stage_id = 0
            main_final = (self._host.stage_count - 1) if wants_audio else 0
            main_sampling = default_sampling
            if not wants_audio:
                self._plugin.mark_stage0_only_request(main_req_id)

        if is_think_phase:
            self._plugin.data_plane.begin_request(main_req_id, starts_in_think=True)

        # Register _reply before submitting so an early orchestrator-loop stage failure
        # or concurrent close/barge-in sees the in-flight request immediately.
        reply = _Reply(
            fence=fence,
            held=held,
            is_think_phase=is_think_phase,
            system_prompt=system_prompt,
            turn_messages=turn_messages,
            turn_audios=turn_audios,
            snapshot_payload=dict(snapshot_payload) if snapshot_payload is not None else None,
            main_request_id=main_req_id,
            initial_request_id=main_req_id,
            main_stage_id=main_stage_id,
        )
        self._reply = reply

        try:
            await self._submit(
                request_id=main_req_id,
                fence=fence,
                stage_id=main_stage_id,
                final_stage_id=main_final,
                sampling_params=main_sampling,
                prompt=main_prompt,
            )
        except Exception as exc:
            if self._reply is reply:
                self._reply = None
            reply.main_request_id = None
            self._plugin.unmark_stage0_only_request(main_req_id)
            self._plugin.data_plane.close_stream(main_req_id)
            if held:
                # The detector falls back to a plain commit once judge_timeout_ms passes.
                logger.warning("Speculative main turn submission failed; withdrawing", exc_info=True)
            else:
                if self._host.is_open and self._host.epoch == fence.epoch:
                    logger.warning("Committed turn submission failed: %s", exc, exc_info=True)
                    self._host.fail_active_response("turn_submit_failed", f"Duplex turn submission failed: {exc}")
                raise _CommittedTurnSubmitError from exc
            return None

        if not self._is_live_reply(reply):
            await self._teardown_reply(reply, abort=True)
            return None

        if not held:
            response_id = self._host.open_active_response(main_req_id)
            if is_think_phase:
                await self._advance(reply)
            else:
                self._reply = None
            return response_id

        if self._options.endpointing != "judge" or not payload.get("audio"):
            await self._release_reply(reply, "no_judge")
            return None

        await self._start_judge(reply, payload, default_sampling)
        return None

    async def _start_judge(
        self, reply: _Reply, snapshot_payload: dict[str, object], default_sampling: tuple[object, ...]
    ) -> None:
        judge_req_id = duplex_resource_request_id(reply.fence, f"judge-{uuid.uuid4().hex[:8]}")
        judge_prompt = build_judge_prompt(
            self._plugin.decode_pcm_f32(snapshot_payload),
            sample_rate_hz=self._plugin.INPUT_SAMPLE_RATE_HZ,
            prompt_version=self._options.judge_prompt,
        )
        judge_sampling = _stage0_sampling(
            default_sampling,
            temperature=0.0,
            max_tokens=1,
            skip_special_tokens=False,
            stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        reply.judge_request_id = judge_req_id
        self._plugin.mark_stage0_only_request(judge_req_id)
        try:
            await self._submit(
                request_id=judge_req_id,
                fence=reply.fence,
                stage_id=0,
                final_stage_id=0,
                sampling_params=judge_sampling,
                prompt=judge_prompt,
                timeout_s=self._options.judge_request_timeout_s or _SUBMIT_TIMEOUT_S,
            )
        except Exception:
            logger.warning("Endpoint judge submission failed; releasing fail-open", exc_info=True)
            reply.judge_request_id = None
            self._plugin.unmark_stage0_only_request(judge_req_id)
            await self._release_reply(reply, "judge_submit_failed")
            return

        if self._options.judge_request_timeout_s > 0 and self._reply is reply and reply.held:
            reply.judge_timer = asyncio.get_running_loop().call_later(
                float(self._options.judge_request_timeout_s),
                self._host.post_internal,
                "speculative_judge_timeout",
                {"request_id": judge_req_id},
            )

    async def _release_reply(self, reply: _Reply, reason: str, *, detector_reset: bool = False) -> None:
        if self._reply is not reply or not reply.held:
            return
        reply.held = False
        self._cancel_timers(reply)
        judge_id, reply.judge_request_id = reply.judge_request_id, None
        try:
            await self._start_released_reply(reply, reason, detector_reset=detector_reset)
        finally:
            # After the reply has started: the judge's abort RPC must not delay first audio.
            if judge_id is not None:
                self._plugin.unmark_stage0_only_request(judge_id)
                await self._host.release_owned_request(stage_id=0, request_id=judge_id, abort=not reply.judge_decided)

    async def _start_released_reply(self, reply: _Reply, reason: str, *, detector_reset: bool) -> None:
        if not self._is_live_reply(reply):
            await self._teardown_reply(reply, abort=True)
            return

        if self._detector is not None and not detector_reset:
            self._detector.on_reply_released()

        assert reply.snapshot_payload is not None
        active_req_id = reply.main_request_id or reply.initial_request_id
        self._host.commit_released_snapshot(reply.snapshot_payload, active_req_id)
        conversation = self._host.build_prompt_session().get("conversation")
        self._plugin.bind_released_user_audio(
            state=self._state,
            conversation=conversation if isinstance(conversation, Sequence) else (),
            payload=reply.snapshot_payload,
        )

        if reply.is_think_phase:
            logger.debug("Duplex session %s: released held Think-First reply (%s)", self._host.session_id, reason)
            await self._advance(reply)
            return

        buffered, reply.held_outputs = list(reply.held_outputs), []
        self._reply = None
        for item in buffered:
            if not self._host.is_open or self._host.epoch != reply.fence.epoch:
                return
            await self._host.emit_subrequest_output(item, suppress_end_of_turn=False)
        logger.debug("Duplex session %s: released held reply (%s)", self._host.session_id, reason)

    async def _advance(self, reply: _Reply) -> None:
        """Move a released Think-First reply to its next step.

        Called from mailbox handlers after each event a step waits on: release,
        Phase 1 finished, the lead-in released or finished. Follows upstream
        ``generate``: reason first, let the lead-in finish (Token2Wav stays at
        batch 1, and the answer plays behind the lead-in), then speak. Phase 2
        starts once; after that the answer is the session's active response.
        """
        if self._reply is not reply or reply.held or reply.phase2_started:
            return
        if not self._is_live_reply(reply):
            await self._teardown_reply(reply, abort=True)
            return
        if not reply.phase1_finished:
            if self._options.lead_in and not reply.lead_in_started:
                reply.lead_in_started = True
                await self._start_lead_in(reply)
            return
        if reply.lead_in_request_id is not None:
            if not reply.lead_in_released:
                # Phase 1 finished before the lead-in played: abort the filler so Phase 2 starts immediately.
                await self._abort_lead_in(reply)
            elif not reply.lead_in_finished:
                self._arm_lead_in_timer(reply)
                return
            else:
                await self._close_finished_lead_in(reply)
            if not self._is_live_reply(reply):
                return
        reply.phase2_started = True
        self._cancel_timers(reply)
        if self._reply is reply:
            self._reply = None
        await self._submit_phase2(reply, reply.phase1_output)

    def _arm_lead_in_timer(self, reply: _Reply) -> None:
        if reply.lead_in_timer is None and reply.lead_in_request_id is not None:
            reply.lead_in_timer = asyncio.get_running_loop().call_later(
                _LEAD_IN_WAIT_TIMEOUT_S,
                self._host.post_internal,
                "lead_in_timeout",
                {"request_id": reply.lead_in_request_id, "error": "timeout"},
            )

    async def _teardown_reply(self, reply: _Reply, *, abort: bool) -> None:
        if self._reply is reply:
            self._reply = None
        self._cancel_timers(reply)
        if reply.main_request_id is not None:
            req_id, reply.main_request_id = reply.main_request_id, None
            self._plugin.data_plane.close_stream(req_id)
            self._plugin.unmark_stage0_only_request(req_id)
            await self._host.release_owned_request(stage_id=reply.main_stage_id, request_id=req_id, abort=abort)
        if reply.judge_request_id is not None:
            judge_id, reply.judge_request_id = reply.judge_request_id, None
            self._plugin.unmark_stage0_only_request(judge_id)
            await self._host.release_owned_request(
                stage_id=0, request_id=judge_id, abort=abort and not reply.judge_decided
            )
        if reply.lead_in_request_id is not None:
            lead_id, reply.lead_in_request_id = reply.lead_in_request_id, None
            self._plugin.data_plane.close_stream(lead_id)
            await self._host.release_owned_request(stage_id=0, request_id=lead_id, abort=abort)

    # ------------------------------------------------------------------ #
    # Think-First Phase 1 / Lead-in / Phase 2 helpers                    #
    # ------------------------------------------------------------------ #

    def _build_think_phase_request(
        self, prepared_session: dict[str, object], payload: dict[str, object]
    ) -> tuple[dict[str, object], tuple[object, ...], str, list[dict[str, object]], list[tuple[object, int]]]:
        runtime_cfg = self._host.runtime_config()
        system_prompt = str(
            runtime_cfg.get("instructions")
            or prepared_session.get("instructions")
            or self._plugin.DEFAULT_SYSTEM_PROMPT
        )
        raw_msgs = prepared_session.get("_step_audio_messages")
        raw_auds = prepared_session.get("_step_audio_audios")
        messages = list(raw_msgs) if isinstance(raw_msgs, Sequence) else []
        audios = list(raw_auds) if isinstance(raw_auds, Sequence) else []
        if not messages and payload.get("audio"):
            audios.append((self._plugin.decode_pcm_f32(payload), self._plugin.INPUT_SAMPLE_RATE_HZ))
            messages.append({"role": "user", "content": [{"type": "audio"}]})

        think_prompt = build_think_prompt(messages, audios=audios, system_prompt=system_prompt)
        think_sampling = _stage0_sampling(
            self._host.default_sampling_params(),
            max_tokens=self._options.think_max_tokens,
            stop=["</think>"],
            stop_token_ids=list(STEP_AUDIO_TEXT_STOP_TOKEN_IDS),
            skip_special_tokens=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        return think_prompt, think_sampling, system_prompt, messages, audios

    async def _start_lead_in(self, reply: _Reply) -> None:
        if not reply.turn_messages:
            return
        lead_req_id = duplex_resource_request_id(reply.fence, f"leadin-{uuid.uuid4().hex[:8]}")
        lead_prompt = build_lead_in_prompt(
            reply.turn_messages,
            audios=reply.turn_audios,
            reply_prefix=self._options.reply_prefix,
        )
        lead_sampling = _stage0_sampling(
            self._host.default_sampling_params(),
            max_tokens=self._options.lead_in_max_tokens,
            stop=None,
            stop_token_ids=list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS),
            output_kind=RequestOutputKind.DELTA,
        )
        reply.lead_in_request_id = lead_req_id
        # Projection state exists before the first output can arrive.
        self._plugin.data_plane.begin_request(lead_req_id)
        try:
            await self._submit(
                request_id=lead_req_id,
                fence=reply.fence,
                stage_id=0,
                final_stage_id=self._host.stage_count - 1,
                sampling_params=lead_sampling,
                prompt=lead_prompt,
            )
        except Exception:
            logger.warning("Lead-in submission failed; continuing without lead-in", exc_info=True)
            self._plugin.data_plane.close_stream(lead_req_id)
            if reply.lead_in_request_id == lead_req_id:
                reply.lead_in_request_id = None
            return
        if not self._is_live_reply(reply) or reply.lead_in_request_id != lead_req_id:
            self._plugin.data_plane.close_stream(lead_req_id)
            await self._host.release_owned_request(stage_id=0, request_id=lead_req_id, abort=True)

    async def _handle_lead_in_output(self, reply: _Reply, item: StageOutput) -> None:
        if not self._is_live_reply(reply) or item.request_id != reply.lead_in_request_id:
            return
        final_stage_id = self._host.stage_count - 1
        if not reply.lead_in_released:
            if self._lead_in_may_play:
                await self._release_lead_in(reply)
                if not self._is_live_reply(reply) or reply.lead_in_request_id != item.request_id:
                    return
            else:
                reply.lead_in_outputs.append(item)
                if item.stage_id >= final_stage_id and item.context.segment_finished:
                    reply.lead_in_finished = True
                return
        await self._emit_lead_in_item(reply, item)

    async def _release_lead_in(self, reply: _Reply) -> None:
        if reply.lead_in_released or not self._is_live_reply(reply):
            return
        reply.lead_in_released = True
        buffered, reply.lead_in_outputs = list(reply.lead_in_outputs), []
        for item in buffered:
            if not self._is_live_reply(reply) or reply.lead_in_request_id is None:
                return
            await self._emit_lead_in_item(reply, item)

    async def _emit_lead_in_item(self, reply: _Reply, item: StageOutput) -> None:
        await self._host.emit_subrequest_output(item, suppress_end_of_turn=True)
        if item.stage_id >= (self._host.stage_count - 1) and item.context.segment_finished:
            reply.lead_in_finished = True

    async def _abort_lead_in(self, reply: _Reply) -> None:
        lead_id = reply.lead_in_request_id
        if lead_id is None:
            return
        reply.lead_in_request_id = None
        reply.lead_in_outputs.clear()
        if reply.lead_in_timer is not None:
            reply.lead_in_timer.cancel()
            reply.lead_in_timer = None
        self._plugin.data_plane.close_stream(lead_id)
        await self._host.release_owned_request(stage_id=0, request_id=lead_id, abort=True)

    async def _close_finished_lead_in(self, reply: _Reply) -> None:
        lead_id = reply.lead_in_request_id
        if lead_id is None:
            return
        reply.lead_in_request_id = None
        self._plugin.data_plane.close_stream(lead_id)
        await self._host.release_owned_request(stage_id=0, request_id=lead_id, abort=False)
        self._host.ensure_assistant_text_separator()

    async def _submit_phase2(self, reply: _Reply, phase1_output: object) -> None:
        if not self._options.think_first or not reply.turn_messages:
            self._host.fail_active_response(
                "phase2_empty_context",
                "Think-First Phase 2 could not start because turn messages were empty.",
            )
            return
        thought = _extract_completion_text(phase1_output)
        self._state.active_system_prompt = reply.system_prompt
        self._state.active_turn_messages = list(reply.turn_messages)
        self._state.active_turn_audios = list(reply.turn_audios)
        self._state.active_turn_thought = thought
        phase2_req_id = duplex_resource_request_id(
            reply.fence, f"answer-turn{reply.fence.turn_id}-{uuid.uuid4().hex[:8]}"
        )
        phase2_prompt = build_spoken_prompt(
            reply.turn_messages,
            audios=reply.turn_audios,
            system_prompt=reply.system_prompt,
            thought=thought,
            reply_prefix=self._options.reply_prefix,
        )
        spoken_sampling = _stage0_sampling(
            self._host.default_sampling_params(),
            stop=None,
            stop_token_ids=list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS),
            output_kind=RequestOutputKind.DELTA,
        )
        # Projection state exists before the first output can arrive.
        self._plugin.data_plane.begin_request(phase2_req_id)
        try:
            await self._submit(
                request_id=phase2_req_id,
                fence=reply.fence,
                stage_id=0,
                final_stage_id=self._host.stage_count - 1,
                sampling_params=spoken_sampling,
                prompt=phase2_prompt,
                bind_active_response=True,
            )
        except Exception as exc:
            logger.warning("Think-First Phase 2 submission failed: %s", exc, exc_info=True)
            self._plugin.data_plane.close_stream(phase2_req_id)
            self._host.fail_active_response("phase2_submit_failed", f"Think-First Phase 2 failed: {exc}")

    # ------------------------------------------------------------------ #
    # Shared submission wrapper (delegates ownership to host)            #
    # ------------------------------------------------------------------ #

    async def _submit(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        stage_id: int,
        final_stage_id: int,
        sampling_params: tuple[object, ...],
        prompt: dict[str, object],
        timeout_s: float | None = _SUBMIT_TIMEOUT_S,
        bind_active_response: bool = False,
    ) -> None:
        req_ctx = DuplexStageRequestContext(
            request_id=request_id,
            session_id=self._host.session_id,
            fence=fence,
            stage_id=stage_id,
            final_stage_id=final_stage_id,
            config_generation=self._host.config_generation,
            sampling_params=sampling_params,
        )
        await self._host.submit_owned_request(
            req_ctx,
            prompt,
            timeout_s=timeout_s,
            bind_active_response=bind_active_response,
        )


__all__ = ["DuplexV0TurnOrchestrator"]
