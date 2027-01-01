# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Extra stage requests and timers of a duplex-v0 turn, and the steps its turn policy returns.

The turn policy owns prompts and the meaning of results (the endpoint judge,
the lead-in, the answer phase). ``TurnRequests`` owns their lifecycle.
Reservations live in ``session.request_resources``, so an epoch advance or
session teardown cleans up whatever is still in flight.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

from vllm.logger import init_logger

from vllm_omni.engine.duplex.contracts import (
    DuplexStageRequestContext,
    DuplexStageSubmission,
    _duplex_resource_request_fields,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.session.context import DuplexSessionContext
from vllm_omni.outputs import OmniRequestOutput

logger = init_logger(__name__)

_ROLE_PREFIX = "plugin-"


def is_stage_request(request_id: str) -> bool:
    return _duplex_resource_request_fields(request_id) is not None


def is_plugin_request(request_id: str | None) -> bool:
    fields = _duplex_resource_request_fields(request_id)
    return fields is not None and fields[2].startswith(_ROLE_PREFIX)


@dataclass(frozen=True, slots=True)
class TurnRequest:
    """An extra request of a turn, from ``stage_id`` to ``final_stage_id`` (default: the same stage).

    ``sampling_params`` replaces the session's parameters for the entry stage;
    ``None`` keeps them. Its outputs never reach the data plane: they return to
    the turn policy's ``on_request_output`` under ``tag``.
    """

    tag: str
    stage_id: int
    prompt: dict[str, object]
    sampling_params: object | None = None
    final_stage_id: int | None = None


class _RollbackPcm(TypedDict):
    pcm: bytes


class RollbackAudio(_RollbackPcm, total=False):
    """Raw PCM a rollback puts back, in the input buffer's format."""

    #: The user item this audio was committed as: restored only while it still
    #: exists. Without it the audio was never committed and always returns.
    item_id: str


class Rollback(TypedDict, total=False):
    """Take a turn back as the client could."""

    #: History items to delete.
    item_ids: list[str]
    #: Audio restored at the front of the input buffer, in this order.
    audio: list[RollbackAudio]


class TurnStep(TypedDict, total=False):
    """One step of the turn policy; its keys run in the order listed here."""

    #: The turn it belongs to: the id of the turn's own request.
    turn: str
    #: Abort the turn's extra requests and cancel its timers.
    end: bool
    cancel_wakes: list[str]
    release: list[str]
    rollback: Rollback
    #: Model output events emitted under the turn's response.
    emit: list[dict[str, object]]
    submit: list[TurnRequest]
    #: Fail the turn's response with this message.
    fail: str
    wake_after_s: dict[str, float]


@dataclass(slots=True)
class _LiveRequest:
    tag: str
    #: Its stages that have not delivered their last output. They may end in any order.
    unfinished: set[int]


class TurnRequests:
    """Extra requests and timers of the session's current turn.

    One turn has them at a time: the first request or timer of a new turn ends
    what an earlier turn left. Results reach the turn policy on the runner
    mailbox with their turn and tag, and only while their request is live in
    the epoch the turn belongs to.
    """

    def __init__(self, ctx: DuplexSessionContext, *, post: Callable[[str, dict[str, object]], None]) -> None:
        self._ctx = ctx
        self._post = post
        self._turn: str | None = None
        self._epoch = 0
        self._live: dict[str, _LiveRequest] = {}
        self._wakes: dict[str, asyncio.TimerHandle] = {}

    async def _begin(self, turn: str) -> None:
        if turn != self._turn:
            await self._clear()
            self._turn, self._epoch = turn, self._ctx.session.epoch

    async def _clear(self) -> None:
        for tag in list(self._wakes):
            self._cancel_wake(tag)
        for request_id in list(self._live):
            await self._release(request_id)

    async def end(self, turn: str) -> None:
        """Stop every timer and request of ``turn``; a later turn's are untouched."""
        if turn == self._turn:
            await self._clear()

    async def submit(self, turn: str, request: TurnRequest) -> None:
        """Reserve and submit ``request``. A failure is released here and posted as the request's error."""
        await self._begin(turn)
        session = self._ctx.session
        fence = session.fence
        final_stage_id = request.stage_id if request.final_stage_id is None else request.final_stage_id
        request_id = duplex_resource_request_id(fence, f"{_ROLE_PREFIX}{request.tag}-{uuid.uuid4().hex[:8]}")
        try:
            if not 0 <= request.stage_id <= final_stage_id < self._ctx.stage_port.stage_count:
                raise ValueError(f"Invalid extra request stages: {request.stage_id}..{final_stage_id}")
            sampling = list(self._ctx.manager.sampling_params_for(session))
            if request.sampling_params is not None:
                sampling[request.stage_id] = request.sampling_params
            context = DuplexStageRequestContext(
                request_id=request_id,
                session_id=session.session_id,
                fence=fence,
                stage_id=request.stage_id,
                final_stage_id=final_stage_id,
                config_generation=session.config_generation,
                sampling_params=tuple(sampling),
            )
            session.reserve_stage_request(request.stage_id, request_id, fence=fence)
            # Marked submitted before yielding, so a concurrent close aborts the request.
            session.request_resources[(request.stage_id, request_id)].submitted = True
            self._live[request_id] = _LiveRequest(request.tag, set(range(request.stage_id, final_stage_id + 1)))
            self._ctx.stage_port.ensure_request(context)
            self._ctx.manager.register_request(request_id, session.session_id)
            await self._ctx.stage_port.submit(
                DuplexStageSubmission(context, request.prompt, already_submitted=False, resumable=False)
            )
        except asyncio.CancelledError:
            await asyncio.shield(self._release(request_id))
            raise
        except Exception as exc:
            logger.warning("duplex-v0 extra request submission failed: %s", type(exc).__name__)
            await self._release(request_id)
            self._post(
                "plugin_request_output",
                {"turn": turn, "tag": request.tag, "epoch": fence.epoch, "error": exc, "submit_failed": True},
            )

    def on_output(self, request_id: str, stage_id: int, output: object, *, finished: bool) -> bool:
        """Route an extra request's output to the mailbox; True when ``request_id`` is one."""
        if not is_plugin_request(request_id):
            return False
        entry = self._live.get(request_id)
        if entry is not None:
            if finished:
                entry.unfinished.discard(stage_id)
            done = not entry.unfinished
            # The engine's outputs do not say which stage made them, and the projection goes by it.
            output = OmniRequestOutput.from_stage_output(output, request_id=request_id, stage_id=stage_id)
            self._post("plugin_request_output", {"request_id": request_id, "output": output, "finished": done})
        return True

    def on_error(self, request_id: str | None, error: BaseException) -> bool:
        if not is_plugin_request(request_id):
            return False
        assert request_id is not None
        if request_id in self._live:
            self._post("plugin_request_output", {"request_id": request_id, "error": error, "finished": True})
        return True

    async def take_output(self, payload: dict[str, object]) -> tuple[str, str] | None:
        """On the mailbox: the (turn, tag) of a posted result, or None when it is stale; releases a finished request.

        A result is stale once its request was released or its epoch retired. A
        submit failure was released when it was posted and is delivered once,
        unless its epoch retired.
        """
        if payload.get("submit_failed") is True:
            return (str(payload["turn"]), str(payload["tag"])) if payload["epoch"] == self._ctx.session.epoch else None
        request_id = str(payload["request_id"])
        entry = self._live.get(request_id)
        if entry is None or self._turn is None or self._epoch != self._ctx.session.epoch:
            return None
        turn = self._turn
        if payload["finished"]:
            await self._release(request_id, abort=payload.get("error") is not None)
        return turn, entry.tag

    async def _release(self, request_id: str, *, abort: bool = True) -> None:
        self._live.pop(request_id, None)
        if abort:
            self._ctx.plugin.data_plane.close_stream(request_id)
        session = self._ctx.session
        keys = [key for key in session.request_resources if key[1] == request_id]
        if not keys:
            return
        try:
            await self._ctx.stage_port.cleanup([request_id], abort=abort)
        except Exception as exc:
            # Keep the reservation for the manager's teardown retry.
            logger.warning("duplex-v0 extra request cleanup failed: %s", type(exc).__name__)
            return
        for key in keys:
            session.request_resources.pop(key, None)
        self._ctx.manager.unregister_request(request_id)

    async def release_tag(self, turn: str, tag: str) -> None:
        for request_id, entry in list(self._live.items()):
            if turn == self._turn and entry.tag == tag:
                await self._release(request_id)

    async def wake_after(self, turn: str, tag: str, delay_s: float) -> None:
        """Wake the turn policy after ``delay_s``, replacing an earlier timer with this tag."""
        await self._begin(turn)
        self._cancel_wake(tag)
        payload: dict[str, object] = {"turn": turn, "tag": tag}
        handle = asyncio.get_running_loop().call_later(delay_s, self._post, "plugin_wake", payload)
        payload["timer"] = self._wakes[tag] = handle

    def cancel_wake(self, turn: str, tag: str) -> None:
        if turn == self._turn:
            self._cancel_wake(tag)

    def _cancel_wake(self, tag: str) -> None:
        handle = self._wakes.pop(tag, None)
        if handle is not None:
            handle.cancel()

    def take_wake(self, payload: dict[str, object]) -> tuple[str, str] | None:
        """On the mailbox: the (turn, tag) of a fired timer, or None once it was cancelled, replaced or retired."""
        tag = str(payload["tag"])
        if self._wakes.get(tag) is not payload["timer"]:
            return None
        del self._wakes[tag]
        return (str(payload["turn"]), tag) if self._epoch == self._ctx.session.epoch else None

    def close(self) -> None:
        """Stop timers; the session's teardown cleans up the reserved requests."""
        for tag in list(self._wakes):
            self._cancel_wake(tag)
        self._live.clear()
