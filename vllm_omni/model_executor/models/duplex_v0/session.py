# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runs the duplex-v0 turn policy (``turns.py``) on one session's runner.

``turns.py`` decides, and this module acts on the decisions through the
runner's own commands, so history, input accounting and client events stay
what a client could have caused. This is the only duplex-v0 module that
touches the runner's internals.

Actions always run on the runner's worker, never in an append task, because
they may cancel the response and the append with it. Decisions made elsewhere
reach the worker through the mailbox (``post``).
"""

from __future__ import annotations

import sys
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pybase64 as base64
from vllm.logger import init_logger

from vllm_omni.engine.duplex.commands import (
    BargeIn,
    CancelInput,
    CancelResponse,
    ClearInput,
    CreateItem,
    DeleteItem,
    DuplexCommand,
    SignalTurn,
    TruncateItem,
    UpdateSession,
)
from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.plugin import DuplexSessionExtension
from vllm_omni.engine.duplex.session import helpers
from vllm_omni.model_executor.models.duplex_v0.requests import (
    Rollback,
    TurnRequests,
    TurnStep,
    is_stage_request,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import SAMPLE_RATE_HZ
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking, To16kResampler
from vllm_omni.model_executor.models.duplex_v0.turns import DuplexV0Turns

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
    from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
    from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Options, DuplexV0PcmBuffer

logger = init_logger(__name__)

_ACTIONS = "duplex_v0_actions"
_BARGE_IN = {"action": "barge_in", "reason": "duplex_v0_stop", "cancel_reason": "turn_detected", "buffer_audio": True}


class DuplexV0Session(DuplexSessionExtension):
    def __init__(
        self,
        runner: DuplexSessionRunner,
        *,
        options: DuplexV0Options,
        data_plane: DuplexV0DataPlane,
        turn_taking: DuplexV0TurnTaking,
    ) -> None:
        self._runner = runner
        self._input_resampler = To16kResampler()
        self.turns = DuplexV0Turns(options=options, data_plane=data_plane, turn_taking=turn_taking, post=self.post)
        self.requests = TurnRequests(runner.ctx, post=runner._post_memory_event)

    # ------------------------------------------------------------------ #
    # What the runner asks                                               #
    # ------------------------------------------------------------------ #

    def on_stage_output(self, request_id: str, stage_id: int, output: object, *, finished: bool) -> bool:
        return self.requests.on_output(request_id, stage_id, output, finished=finished)

    def on_stage_failure(self, request_id: str | None, error: BaseException) -> bool:
        if self.requests.on_error(request_id, error):
            return True
        if request_id is not None:
            # Neither ``on_submitted`` nor an output still in the mailbox may open a response for it.
            self._runner.plugin.data_plane.mark_terminal(request_id)
        return False

    async def handle_event(self, kind: str, payload: dict[str, object]) -> bool:
        if kind not in ("plugin_request_output", "plugin_wake", _ACTIONS):
            return False
        if not self._open:
            return True
        if kind == _ACTIONS:
            if payload["epoch"] == self._runner.session.epoch:
                await self.apply(payload["actions"])  # type: ignore[arg-type]
        elif kind == "plugin_wake":
            if (owner := self.requests.take_wake(payload)) is not None:
                await self.apply(self.turns.on_wake(*owner))
        elif (owner := await self.requests.take_output(payload)) is not None:
            error = payload.get("error")
            finished = payload.get("finished") is True or error is not None
            steps = self.turns.on_request_output(*owner, payload.get("output"), finished=finished, error=error)
            if finished and "request_id" in payload:
                self._runner.plugin.data_plane.close_stream(str(payload["request_id"]))
            await self.apply(steps)
        return True

    async def on_command(self, command: DuplexCommand, run: Callable[[], Awaitable[None]]) -> None:
        signal = command.event if isinstance(command, SignalTurn) else None
        if isinstance(command, BargeIn) or signal == "barge_in":
            if not await self._client_barge_in(command):
                await run()
                self._input_discarded()
            return
        if isinstance(command, ClearInput | CancelInput) or signal == "input.cancel":
            await run()
            self._input_discarded()
            return
        edits = isinstance(command, CreateItem | DeleteItem | TruncateItem | UpdateSession)
        if not edits and signal != "conversation.item.truncate":
            await run()
            return
        session = self._runner.session
        before, settings = dict(session.history_item_ids), self._reply_settings()
        await run()
        if self._open:
            changed = self._reply_settings() != settings
            await self.apply(
                self.turns.on_conversation_edited(before, dict(session.history_item_ids), settings_changed=changed)
            )

    def close(self) -> None:
        self.requests.close()

    # ------------------------------------------------------------------ #
    # Interruptions                                                      #
    # ------------------------------------------------------------------ #

    async def on_audio(self, event: dict[str, object], *, assistant_playing: bool) -> dict[str, object] | None:
        """Score one append and act on the policy's decision; return what the runner does with its audio."""
        audio = event.get("audio")
        if not isinstance(audio, str | bytes) or not audio:
            return None
        raw = base64.b64decode(audio, validate=True) if isinstance(audio, str) else bytes(audio)
        if event.get("format", "pcm_f32le") != "pcm_f32le" or len(raw) % 4:
            return None
        rate_raw = event.get("sample_rate_hz")
        rate = int(rate_raw) if isinstance(rate_raw, int | float) else SAMPLE_RATE_HZ
        pcm = self._input_resampler(np.frombuffer(raw, dtype="<f4"), rate)
        result: dict[str, object] = {}
        if rate != SAMPLE_RATE_HZ:
            # The session buffers what was scored: its input is 16 kHz throughout.
            result["control_plane_payload"] = {
                "audio": base64.b64encode(pcm.astype("<f4").tobytes()).decode("ascii"),
                "sample_rate_hz": SAMPLE_RATE_HZ,
            }
        played_ms, response_id, epoch = self._reply_progress()
        history = self._runner.session.history_item_ids
        decided = await self.turns.on_audio(
            pcm,
            assistant_playing=assistant_playing,
            played_ms=played_ms,
            response_id=response_id,
            epoch=epoch,
            user_item_ids=frozenset(item for item, message in history.items() if message.get("role") == "user"),
            buffered=self._runner.model_state.audio_buffer.has_pending(),
        )
        await self.apply(decided.steps)
        if decided.interruption is not None:
            runner = self._runner
            # The reply may have ended by itself while the frame was scored.
            if helpers.response_in_progress(runner.session, runner.tasks):
                runner._emit_events([helpers.overlap_decision_event(runner.session, dict(_BARGE_IN))])
                if not await runner._barge_in_for_overlap(event, dict(_BARGE_IN)):
                    return {**result, "is_speech": False}
            await self.apply(decided.interruption)
        if decided.is_speech is None:
            if not pcm.size:
                result["is_speech"] = False  # the resampler still holds all of it
            return result or None
        result |= {"is_speech": decided.is_speech, "commit_turn": decided.commit}
        if decided.overlap is not None:
            result["overlap_decision"] = decided.overlap
            if not decided.overlap["buffer_audio"] and event.get("is_speech") is not False:
                # Keep the reported speech open until a quiet frame: dropping it here
                # would make every loud frame its own speech_started and speech_stopped.
                result["overlap_decision"] = {**decided.overlap, "preserve_realtime_input": True}
                self._runner._require_projector().input_audio_buffer_has_audio = False
        return result

    async def _client_barge_in(self, command: DuplexCommand) -> bool:
        """Interrupt the reply as a controller STOP does; False leaves it to the session."""
        runner = self._runner
        session = runner.session
        if not session.capabilities.supports_barge_in or not helpers.response_in_progress(session, runner.tasks):
            return False
        played_ms, response_id, epoch = self._reply_progress()
        steps = self.turns.on_client_barge_in(played_ms=played_ms, response_id=response_id, epoch=epoch)
        if steps is None:
            return False
        if await runner._barge_in_for_overlap(command.payload(), {"cancel_reason": "barge_in"}):
            await self.apply(steps)
        return True

    def _reply_progress(self) -> tuple[int, str | None, int]:
        """Played milliseconds the client acknowledged, the current or last response, and the epoch."""
        session = self._runner.session
        return session.playback.committed_ms, session.active_response_id or session.last_response_id, session.epoch

    def _input_discarded(self) -> None:
        """The session dropped its buffered input: caller audio remembered here goes too."""
        self._input_resampler.reset()
        self.turns.turn_taking.clear_input()

    def _reply_settings(self) -> tuple[object, ...]:
        """The session settings a reply is planned with."""
        config = self._runner.session.config
        modalities = tuple(config.resolved_modalities)
        return modalities, config.response_format, config.speed, config.temperature, config.max_tokens

    # ------------------------------------------------------------------ #
    # Actions                                                            #
    # ------------------------------------------------------------------ #

    @property
    def _open(self) -> bool:
        runner = self._runner
        return not runner.run.closing and runner.session.state == DuplexSessionState.OPEN

    def on_submitted(self, request_id: str, actions: list[TurnStep]) -> None:
        """The turn's request was accepted: open its response if none is, then run ``actions``.

        The session submits a commit it deferred behind an earlier reply
        without a response. A turn is over once it has none, so its response
        opens here, while the append still counts as a reply in progress.
        """
        runner, session = self._runner, self._runner.session
        if self._open and session.active_request_id == request_id and session.active_response_id is None:
            runner.emit(runner.model.response_created_payload(session.begin_response(), epoch=session.epoch))
        if actions:
            self.post(actions)

    def post(self, actions: list[TurnStep]) -> None:
        """Run ``actions`` on the worker, unless their epoch retires first."""
        self._runner._post_memory_event(_ACTIONS, {"actions": actions, "epoch": self._runner.session.epoch})

    async def apply(self, actions: list[TurnStep] | None) -> None:
        for step in actions or ():
            if not self._open or not await self._apply_step(step):
                return

    async def _apply_step(self, step: TurnStep) -> bool:
        session, requests = self._runner.session, self.requests
        turn = step.get("turn", "")
        if step.get("end"):
            await requests.end(turn)
        for tag in step.get("cancel_wakes", ()):
            requests.cancel_wake(turn, tag)
        for tag in step.get("release", ()):
            await requests.release_tag(turn, tag)
        rollback = step.get("rollback")
        if rollback is not None and self._open:
            await self._rollback(rollback, turn=turn)
        if is_stage_request(turn) and (session.active_response_id is None or session.active_request_id != turn):
            # The turn's response is over: its output must not open another one.
            await requests.end(turn)
            return self._open
        for event in step.get("emit", ()):
            if not self._open:
                return False
            # The response's own turn id: the request's fence may be ahead of it after a failed turn.
            event = {**event, "model_turn_id": session.active_response_turn_id}
            close_reason, _ = await self._runner.model._send_one_model_output_event(event, expected_epoch=session.epoch)
            if close_reason is not None:
                await self._runner._close_from_runtime(close_reason)
                return False
        for request in step.get("submit", ()):
            if not self._open:
                return False
            await requests.submit(turn, request)
        if (message := step.get("fail")) is not None:
            runner = self._runner
            runner.on_stage_failure(0, RuntimeError(message), request_id=turn)
            # The turn's own request finished with its thought, so no stage failure cleans it up. As after
            # one, its reservation stays: the next turn sees it and takes a new request id.
            try:
                await runner.stage_port.cleanup([turn], abort=True)
            except Exception as exc:
                logger.warning("duplex-v0 failed turn cleanup failed: %s", type(exc).__name__)
        if self._open:
            for tag, delay_s in step.get("wake_after_s", {}).items():
                await requests.wake_after(turn, tag, delay_s)
        return self._open

    async def _rollback(self, rollback: Rollback, *, turn: str) -> None:
        """Take a turn back as the client could: cancel its response, delete its items, keep its audio.

        Committed audio returns only while the item it belongs to still exists,
        so audio of an item the client deleted never comes back. Commands run
        past ``on_command``: these are not client edits.
        """
        runner = self._runner
        session = runner.session
        items = session.history_item_ids
        pcm = b"".join(
            entry["pcm"] for entry in rollback.get("audio", ()) if "item_id" not in entry or entry["item_id"] in items
        )
        if turn and session.active_request_id == turn and session.active_response_id is not None:
            await runner._run_command(CancelResponse())
        for item_id in rollback.get("item_ids", ()):
            if item_id in runner._require_projector().conversation_items:
                await runner._run_command(DeleteItem(item_id=item_id))
            else:
                # Unknown to the client, such as an answer no playback ACK stored yet:
                # deleting it also revokes the late ACK.
                session.delete_history_item(item_id)
        if pcm:
            self._return_input_audio(pcm)

    def _return_input_audio(self, pcm: bytes) -> None:
        """Put audio back at the front of the input buffer, ready to be committed."""
        state = self._runner.model_state
        added = cast("DuplexV0PcmBuffer", state.audio_buffer).prepend(pcm)
        if added > 0:
            self._runner.session.reserve_input_bytes(added, limit=sys.maxsize)
        elif added < 0:
            self._runner.session.release_input_bytes(-added)
        state.input_since_commit = True
        state.speech_since_commit = True
        self._runner._require_projector().input_audio_buffer_has_audio = True


__all__ = ["DuplexV0Session"]
