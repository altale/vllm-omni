# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Submission and release of short-lived, session-owned stage requests.

A model-owned turn orchestrator uses these helpers for requests that it creates
outside the runner's append path, such as an end-of-turn judge or a lead-in.
The Session keeps ownership of each reservation: a failed release leaves it in
``request_resources`` for the manager's teardown retry.
"""

from __future__ import annotations

import asyncio

from vllm.logger import init_logger

from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext, DuplexStageSubmission
from vllm_omni.engine.duplex.session.context import DuplexSessionContext

logger = init_logger(__name__)

_CLEANUP_TIMEOUT_S = 5.0


async def submit_owned_request(
    ctx: DuplexSessionContext,
    context: DuplexStageRequestContext,
    prompt: dict[str, object],
    *,
    timeout_s: float | None = None,
) -> None:
    """Reserve, ensure, register, and submit one session-owned ephemeral stage request.

    Marks the reservation ``submitted`` before yielding so concurrent teardown
    always aborts an in-flight submit, and automatically releases ownership if
    ensure, register, or submission fails or times out.
    """
    session = ctx.session
    session.reserve_stage_request(context.stage_id, context.request_id, fence=context.fence)
    session.request_resources[(context.stage_id, context.request_id)].submitted = True
    try:
        ctx.stage_port.ensure_request(context)
        ctx.manager.register_request(context.request_id, session.session_id)
        submit_coro = ctx.stage_port.submit(
            DuplexStageSubmission(context, prompt, already_submitted=False, resumable=False)
        )
        result = await asyncio.wait_for(submit_coro, timeout=timeout_s) if timeout_s is not None else await submit_coro
        if result.request_id != context.request_id or result.stage_id != context.stage_id:
            raise RuntimeError("Owned stage submission returned a mismatched identity")
    except BaseException:
        await release_owned_request(
            ctx,
            stage_id=context.stage_id,
            request_id=context.request_id,
            abort=True,
            timeout_s=_CLEANUP_TIMEOUT_S,
        )
        raise


async def release_owned_request(
    ctx: DuplexSessionContext,
    *,
    stage_id: int,
    request_id: str,
    abort: bool = True,
    timeout_s: float = _CLEANUP_TIMEOUT_S,
) -> bool:
    """Shield cleanup RPC for one session-owned request and release ownership only on success."""
    session = ctx.session
    cancelled_during_cleanup = False
    try:
        if (stage_id, request_id) in session.request_resources:
            cleanup = asyncio.create_task(
                asyncio.wait_for(ctx.stage_port.cleanup([request_id], abort=abort), timeout=timeout_s)
            )
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled_during_cleanup = True
            cleanup.result()
    except Exception as exc:
        logger.warning("Duplex owned-request cleanup failed: %s", type(exc).__name__)
        if cancelled_during_cleanup:
            raise asyncio.CancelledError from exc
        return False
    else:
        session.request_resources.pop((stage_id, request_id), None)
        ctx.manager.unregister_request(request_id)
        if cancelled_during_cleanup:
            raise asyncio.CancelledError
        return True


__all__ = ["release_owned_request", "submit_owned_request"]
