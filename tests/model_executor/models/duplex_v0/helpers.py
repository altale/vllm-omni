# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure-CPU session harness for duplex_v0: a real runner against a recording stage port."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pybase64 as base64
import torch
from vllm.outputs import RequestOutput

from tests.engine.duplex.test_session_runner import SESSION_ID, Harness, RecordingStagePort
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import AckPlayback, AppendAudio
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexOutputContext, DuplexRequestIdentity
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage, OpenDuplexSessionMessage
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES, TurnAction, TurnPrediction
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Plugin
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

W, S, B = TurnAction.WAIT, TurnAction.START, TurnAction.BACKCHANNEL
STOP = TurnAction.STOP
DIRECT = {"endpointing": "controller", "think_first": False, "lead_in": False}
JUDGE = {"endpointing": "judge", "think_first": False, "lead_in": False}


def voiced(frames: int = 1, amplitude: float = 0.25) -> np.ndarray:
    return np.full(frames * FRAME_SAMPLES, amplitude, dtype=np.float32)


def silent(frames: int = 1) -> np.ndarray:
    return np.zeros(frames * FRAME_SAMPLES, dtype=np.float32)


class ScriptedControllerBackend:
    """Stands in for the encoder and controller: one scripted action per frame, then WAIT."""

    def __init__(self) -> None:
        self.actions: list[TurnAction] = []
        self.own_rms: list[float] = []

    def new_session(self) -> object:
        return object()

    def step(self, state: object, caller_frame: np.ndarray, own_frame: np.ndarray) -> TurnPrediction:
        del state, caller_frame
        self.own_rms.append(float(np.sqrt(np.mean(np.square(own_frame)))))
        action = self.actions.pop(0) if self.actions else W
        probs = [0.05] * 4
        probs[int(action)] = 0.85
        return TurnPrediction(action=action, probabilities=tuple(probs))  # type: ignore[arg-type]


@asynccontextmanager
async def duplex_v0_session(
    options: dict[str, object], *, modalities: Sequence[str] = ("text", "audio")
) -> AsyncIterator[tuple[Harness, ScriptedControllerBackend]]:
    backend = ScriptedControllerBackend()
    plugin = DuplexV0Plugin(
        lambda audio, sr, fmt, speed: base64.b64encode(np.asarray(audio, dtype="<f4").tobytes()).decode("ascii"),
        controller_backend=backend,  # type: ignore[arg-type]
    )
    port = RecordingStagePort(stage_count=2)
    results: asyncio.Queue[Any] = asyncio.Queue()
    output_buffer = DuplexOutputBuffer(max_bytes=4 * 1024 * 1024, max_events=1024)
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=asyncio.Queue(),
        result_sink=results,
        runtime_config=DuplexSessionRuntimeConfig(model_custom_options=options),
        model_config=None,
    )
    config = DuplexSessionConfig(
        model="step-audio-r11", modalities=list(modalities), instructions="You are a concise voice assistant."
    )
    await manager.handle(
        OpenDuplexSessionMessage(
            control_id="open", session_id=SESSION_ID, session_config=config, output_buffer=output_buffer
        )
    )
    assert (await results.get()).ok
    harness = Harness(
        manager=manager,
        port=port,
        output=asyncio.Queue(),
        output_buffer=output_buffer,
        results=results,
        runner=manager.runners[SESSION_ID],
    )
    await harness.settle()
    try:
        yield harness, backend
    finally:
        await manager.shutdown()


async def send(
    harness: Harness, samples: np.ndarray, *, frame_by_frame: bool = True, chunk_samples: int | None = None
) -> None:
    """Send audio in 80 ms appends (as the upstream client does), ``chunk_samples`` appends, or one append."""
    if chunk_samples is not None:
        chunks = [samples[i : i + chunk_samples] for i in range(0, len(samples), chunk_samples)]
    else:
        chunks = np.split(samples, len(samples) // FRAME_SAMPLES) if frame_by_frame else [samples]
    for chunk in chunks:
        cmd = AppendAudio(audio=np.asarray(chunk, dtype="<f4").tobytes(), format="pcm_f32le", sample_rate_hz=16_000)
        await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=cmd))
        await harness.settle()


async def ack(harness: Harness, played_ms: int) -> None:
    response_id = harness.runner.session.last_response_id
    await harness.manager.handle(
        DuplexSessionCommandMessage(
            session_id=SESSION_ID,
            command=AckPlayback(response_id=response_id, played_ms=played_ms, committed_ms=played_ms),
        )
    )
    await harness.settle()


def submission(harness: Harness, role: str) -> Any:
    """The latest submission whose request id contains ``role`` (``stage0-turn``, ``plugin-judge`` ...)."""
    return next(s for s in reversed(harness.port.submissions) if f".r.{role}" in s.context.request_id)


def push(harness: Harness, stage_id: int, req_id: str, *, text: str = "", audio: int = 0, finished: bool) -> None:
    """Deliver an output as the orchestrator does: the engine's own type, which does not name its stage."""
    sub = next(s for s in reversed(harness.port.submissions) if s.context.request_id == req_id)
    payload = None
    if stage_id == 1:
        raw = {"model_outputs": torch.full((audio,), 0.2), "sr": torch.tensor(24_000)}
        payload = MultimodalPayload.from_raw(raw, "audio")
    completion = MultimodalCompletionOutput(
        multimodal_output=payload,
        index=0,
        text=text,
        token_ids=[1] if stage_id == 0 else [],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop" if finished else None,
    )
    out = RequestOutput(
        request_id=req_id,
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[completion],
        finished=finished,
    )
    ctx = DuplexOutputContext(
        identity=DuplexRequestIdentity(session_id=SESSION_ID, fence=sub.context.fence),
        final_stage_id=sub.context.final_stage_id,
        segment_finished=finished,
    )
    harness.runner.on_stage_output(stage_id, out, None, request_id=req_id, context=ctx)


async def reply(
    harness: Harness, req_id: str, text: str = "Paris.", *, audio: int = 4800, finished: bool = True
) -> None:
    push(harness, 0, req_id, text=text, finished=finished)
    push(harness, 1, req_id, audio=audio, finished=finished)
    await harness.settle()


def drain(harness: Harness) -> list[dict[str, object]]:
    events = []
    for ev in harness.events:
        to_realtime = getattr(ev, "to_realtime", None)
        events.append(dict(to_realtime()) if callable(to_realtime) else {"type": getattr(ev, "type", None)})
    harness.events.clear()
    return events


def types(events: list[dict[str, object]]) -> list[object]:
    return [ev.get("type") for ev in events]


def deltas(events: list[dict[str, object]]) -> list[object]:
    return [t for t in types(events) if str(t).endswith(".delta")]


def done_status(events: list[dict[str, object]]) -> list[object]:
    return [ev["response"]["status"] for ev in events if ev.get("type") == "response.done"]  # type: ignore[index]


def prompt_audio_samples(sub: Any) -> list[int]:
    return [len(clip[0]) for clip in sub.prompt["multi_modal_data"]["audio"]]


def user_items(harness: Harness) -> list[dict[str, object]]:
    return [m for m in harness.runner.session.history if m.get("role") == "user"]
