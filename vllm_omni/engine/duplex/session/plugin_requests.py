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
    tag: str
    stage_id: int
    final_stage_id: int


class PluginRequestRuntime:
    def __init__(self, ctx: DuplexSessionContext, *, post: Callable[[str, dict[str, object]], None]) -> None:
        self._ctx = ctx
        self._post = post
        self._live: dict[str, _LiveRequest] = {}
        self._wakes: dict[str, tuple[int, asyncio.TimerHandle]] = {}
        self._wake_seq = 0

    def _owned(self, request_id: str) -> _LiveRequest | None:
        """The live request, forgetting one whose reservation the session already released."""
        entry = self._live.get(request_id)
        if entry is not None and (entry.stage_id, request_id) not in self._ctx.session.request_resources:
            del self._live[request_id]
            return None
        return entry

    def request_ids(self, tag: str) -> list[str]:
        return [request_id for request_id, entry in list(self._live.items()) if entry.tag == tag]

    async def submit(self, request: DuplexPluginRequest) -> str:
        session = self._ctx.session
        final_stage_id = request.stage_id if request.final_stage_id is None else request.final_stage_id
        if not 0 <= request.stage_id <= final_stage_id < self._ctx.stage_port.stage_count:
            raise ValueError(f"Invalid plugin request stages: {request.stage_id}..{final_stage_id}")
        request_id = duplex_resource_request_id(session.fence, f"{_ROLE_PREFIX}{request.tag}-{uuid.uuid4().hex[:8]}")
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
        self._ctx.stage_port.ensure_request(context)
        self._ctx.manager.register_request(request_id, session.session_id)
        self._live[request_id] = _LiveRequest(request.tag, request.stage_id, final_stage_id)
        await self._ctx.stage_port.submit(
            DuplexStageSubmission(context, request.prompt, already_submitted=False, resumable=False)
        )
        return request_id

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
        entry = self._live.get(request_id)
        if entry is not None:
            self._post(
                "plugin_request_output",
                {"request_id": request_id, "tag": entry.tag, "error": error, "finished": True},
            )
        return True

    def tag_of(self, request_id: str) -> str | None:
        """The tag of a live request whose output arrived on the mailbox."""
        entry = self._owned(request_id)
        return entry.tag if entry is not None else None

    async def release(self, request_id: str, *, abort: bool = True) -> None:
        entry = self._live.pop(request_id, None)
        if entry is None:
            return
        session = self._ctx.session
        if (entry.stage_id, request_id) not in session.request_resources:
            return
        try:
            await self._ctx.stage_port.cleanup([request_id], abort=abort)
        except Exception as exc:
            # Keep the reservation for the manager's teardown retry.
            logger.warning("Duplex plugin request cleanup failed: %s", type(exc).__name__)
            return
        session.request_resources.pop((entry.stage_id, request_id), None)
        self._ctx.manager.unregister_request(request_id)

    async def release_tag(self, tag: str) -> None:
        for request_id in self.request_ids(tag):
            await self.release(request_id)

    def wake_after(self, tag: str, delay_s: float) -> None:
        """Post ``plugin_wake`` for ``tag`` after ``delay_s``, replacing an earlier timer of that tag."""
        self.cancel_wake(tag)
        self._wake_seq += 1
        payload = {"tag": tag, "seq": self._wake_seq}
        handle = asyncio.get_running_loop().call_later(max(0.0, float(delay_s)), self._post, "plugin_wake", payload)
        self._wakes[tag] = (self._wake_seq, handle)

    def cancel_wake(self, tag: str) -> None:
        entry = self._wakes.pop(tag, None)
        if entry is not None:
            entry[1].cancel()

    def take_wake(self, tag: str, seq: object) -> bool:
        """Whether a fired wake is still the current timer of its tag (not cancelled or replaced since)."""
        entry = self._wakes.get(tag)
        if entry is None or entry[0] != seq:
            return False
        del self._wakes[tag]
        return True

    def close(self) -> None:
        """Stop timers; the session's teardown cleans up the reserved requests."""
        for _, handle in self._wakes.values():
            handle.cancel()
        self._wakes.clear()
        self._live.clear()
