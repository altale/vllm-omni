# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-owned stage requests and wakeups that a model plugin plans for its turn policy.

The plugin owns prompts and the meaning of results (for example an endpoint
judge or a separate answer phase). This helper owns their lifecycle:
reservation, submission, routing of outputs back to the plugin through the
runner mailbox, release, and plugin wakeup timers. Reservations live in
``session.request_resources``, so an epoch advance or session teardown cleans
up whatever is still in flight, and a request whose reservation is gone no
longer reaches the plugin.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from vllm.logger import init_logger

from vllm_omni.engine.duplex.contracts import (
    DuplexStageRequestContext,
    DuplexStageSubmission,
    _duplex_resource_request_fields,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.plugin import DuplexPluginRequest
from vllm_omni.engine.duplex.session.context import DuplexSessionContext

logger = init_logger(__name__)

_ROLE_PREFIX = "plugin-"


def is_plugin_request(request_id: str | None) -> bool:
    fields = _duplex_resource_request_fields(request_id)
    return fields is not None and fields[2].startswith(_ROLE_PREFIX)


@dataclass(slots=True)
class _LiveRequest:
    group: str
    tag: str
    stage_id: int
    final_stage_id: int
    epoch: int


class PluginRequestRuntime:
    """Plugin requests and timers of one session, each owned by a plugin-chosen group.

    A group is the unit the plugin ends at once (for duplex-v0, one turn).
    Every result reaches the plugin on the runner mailbox with its group and
    tag, and only while its request is still live in the epoch it was
    submitted in: a released or retired request never reaches the plugin.
    """

    def __init__(self, ctx: DuplexSessionContext, *, post: Callable[[str, dict[str, object]], None]) -> None:
        self._ctx = ctx
        self._post = post
        self._live: dict[str, _LiveRequest] = {}
        self._wakes: dict[tuple[str, str], tuple[int, asyncio.TimerHandle]] = {}
        self._wake_seq = 0

    async def submit(self, group: str, request: DuplexPluginRequest) -> None:
        """Reserve and submit ``request``. A failure is released here and posted as the request's error."""
        session = self._ctx.session
        epoch = session.epoch
        final_stage_id = request.stage_id if request.final_stage_id is None else request.final_stage_id
        request_id = duplex_resource_request_id(session.fence, f"{_ROLE_PREFIX}{request.tag}-{uuid.uuid4().hex[:8]}")
        try:
            if not 0 <= request.stage_id <= final_stage_id < self._ctx.stage_port.stage_count:
                raise ValueError(f"Invalid plugin request stages: {request.stage_id}..{final_stage_id}")
            sampling = list(self._ctx.manager.sampling_params_for(session))
            if request.sampling_params is not None:
                sampling[request.stage_id] = request.sampling_params
            context = DuplexStageRequestContext(
                request_id=request_id,
                session_id=session.session_id,
                fence=session.fence,
                stage_id=request.stage_id,
                final_stage_id=final_stage_id,
                config_generation=session.config_generation,
                sampling_params=tuple(sampling),
            )
            session.reserve_stage_request(request.stage_id, request_id, fence=context.fence)
            # Marked submitted before yielding, so a concurrent close aborts the request.
            session.request_resources[(request.stage_id, request_id)].submitted = True
            self._live[request_id] = _LiveRequest(group, request.tag, request.stage_id, final_stage_id, epoch)
            self._ctx.stage_port.ensure_request(context)
            self._ctx.manager.register_request(request_id, session.session_id)
            await self._ctx.stage_port.submit(
                DuplexStageSubmission(context, request.prompt, already_submitted=False, resumable=False)
            )
        except asyncio.CancelledError:
            await asyncio.shield(self.release(request_id))
            raise
        except Exception as exc:
            logger.warning("Duplex plugin request submission failed: %s", type(exc).__name__)
            await self.release(request_id)
            self._post(
                "plugin_request_output",
                {
                    "group": group,
                    "tag": request.tag,
                    "request_id": request_id,
                    "epoch": epoch,
                    "error": exc,
                    "submit_failed": True,
                },
            )

    def on_output(self, request_id: str, stage_id: int, output: object, *, finished: bool) -> bool:
        """Route a plugin request's output to the mailbox; True when ``request_id`` is one."""
        if not is_plugin_request(request_id):
            return False
        entry = self._live.get(request_id)
        if entry is not None:
            done = finished and stage_id >= entry.final_stage_id
            self._post("plugin_request_output", {"request_id": request_id, "output": output, "finished": done})
        return True

    def on_error(self, request_id: str | None, error: BaseException) -> bool:
        if not is_plugin_request(request_id):
            return False
        assert request_id is not None
        if request_id in self._live:
            self._post("plugin_request_output", {"request_id": request_id, "error": error, "finished": True})
        return True

    def take_output(self, payload: dict[str, object]) -> tuple[str, str] | None:
        """On the mailbox: the (group, tag) a posted result belongs to, or None when it is stale.

        A result is stale once its request was released (its group ended, it
        finished, or it was replaced) or its epoch retired. A submit failure was
        released when it was posted and is delivered once, unless its epoch retired.
        """
        if payload.get("submit_failed") is True:
            if payload.get("epoch") != self._ctx.session.epoch:
                return None
            return str(payload["group"]), str(payload["tag"])
        request_id = payload.get("request_id")
        entry = self._live.get(request_id) if isinstance(request_id, str) else None
        if entry is None or entry.epoch != self._ctx.session.epoch:
            return None
        return entry.group, entry.tag

    async def release(self, request_id: str, *, abort: bool = True) -> None:
        entry = self._live.pop(request_id, None)
        session = self._ctx.session
        stage_id = entry.stage_id if entry is not None else None
        keys = [k for k in session.request_resources if k[1] == request_id and (stage_id is None or k[0] == stage_id)]
        if not keys:
            return
        try:
            await self._ctx.stage_port.cleanup([request_id], abort=abort)
        except Exception as exc:
            # Keep the reservation for the manager's teardown retry.
            logger.warning("Duplex plugin request cleanup failed: %s", type(exc).__name__)
            return
        for key in keys:
            session.request_resources.pop(key, None)
        self._ctx.manager.unregister_request(request_id)

    async def release_tag(self, group: str, tag: str) -> None:
        for request_id, entry in list(self._live.items()):
            if entry.group == group and entry.tag == tag:
                await self.release(request_id)

    async def end_group(self, group: str) -> None:
        """Stop every timer and request of ``group``."""
        for key in [k for k in self._wakes if k[0] == group]:
            self.cancel_wake(*key)
        for request_id, entry in list(self._live.items()):
            if entry.group == group:
                await self.release(request_id)

    def wake_after(self, group: str, tag: str, delay_s: float) -> None:
        """Post ``plugin_wake`` after ``delay_s``, replacing an earlier timer of the same group and tag."""
        self.cancel_wake(group, tag)
        self._wake_seq += 1
        payload = {"group": group, "tag": tag, "seq": self._wake_seq, "epoch": self._ctx.session.epoch}
        handle = asyncio.get_running_loop().call_later(max(0.0, float(delay_s)), self._post, "plugin_wake", payload)
        self._wakes[(group, tag)] = (self._wake_seq, handle)

    def cancel_wake(self, group: str, tag: str) -> None:
        entry = self._wakes.pop((group, tag), None)
        if entry is not None:
            entry[1].cancel()

    def take_wake(self, payload: dict[str, object]) -> tuple[str, str] | None:
        """On the mailbox: the (group, tag) of a fired timer still current.

        None once the timer was cancelled or replaced, or its epoch retired.
        """
        key = (str(payload.get("group")), str(payload.get("tag")))
        entry = self._wakes.get(key)
        if entry is None or entry[0] != payload.get("seq"):
            return None
        del self._wakes[key]
        return key if payload.get("epoch") == self._ctx.session.epoch else None

    def close(self) -> None:
        """Stop timers; the session's teardown cleans up the reserved requests."""
        for _, handle in self._wakes.values():
            handle.cancel()
        self._wakes.clear()
        self._live.clear()
