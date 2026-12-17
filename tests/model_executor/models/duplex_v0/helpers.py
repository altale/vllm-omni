# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared pure-CPU session harness and audio/output helpers for duplex_v0 tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pybase64 as base64
import torch
from vllm.outputs import CompletionOutput

from tests.engine.duplex.test_session_runner import (
    SESSION_ID,
    Harness,
    RecordingStagePort,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import AppendAudio
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexOutputContext, DuplexRequestIdentity
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage, OpenDuplexSessionMessage
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.model_executor.models.duplex_v0 import (
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TurnAction,
    TurnPrediction,
)
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Plugin
from vllm_omni.outputs import OmniRequestOutput

START_ACTIONS: tuple[TurnAction, ...] = (
    TurnAction.WAIT,
    TurnAction.WAIT,
    TurnAction.WAIT,
    TurnAction.START,
)


def encode_f32(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").tobytes()).decode("ascii")


def voiced(frames: int = 1, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(FRAME_SAMPLES * frames, dtype=np.float32) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def silent(frames: int = 1) -> np.ndarray:
    return np.zeros(FRAME_SAMPLES * frames, dtype=np.float32)


def turn_audio(voiced_frames: int = 3, silent_frames: int = 1, amplitude: float = 0.25) -> np.ndarray:
    return np.concatenate([voiced(voiced_frames, amplitude), silent(silent_frames)])


class _FakeCtlState:
    def __init__(self) -> None:
        self.steps = 0


class ScriptedControllerBackend:
    def __init__(self, actions: Sequence[TurnAction] = ()) -> None:
        self.actions = list(actions)
        self.cursor = 0
        self.own_rms: list[float] = []

    def new_session(self) -> _FakeCtlState:
        return _FakeCtlState()

    def step(self, sess: _FakeCtlState, caller_frame: np.ndarray, own_frame: np.ndarray) -> TurnPrediction:
        del caller_frame
        sess.steps += 1
        self.own_rms.append(float(np.sqrt(np.mean(np.square(own_frame)))))
        action = self.actions[self.cursor] if self.cursor < len(self.actions) else TurnAction.WAIT
        if self.cursor < len(self.actions):
            self.cursor += 1
        probs = [0.05, 0.05, 0.05, 0.05]
        probs[int(action)] = 0.85
        return TurnPrediction(action=action, probabilities=tuple(probs))  # type: ignore[arg-type]


def stage0_output(request_id: str, text: str, *, finished: bool) -> OmniRequestOutput:
    return OmniRequestOutput(
        request_id=request_id,
        stage_id=0,
        finished=finished,
        outputs=[CompletionOutput(index=0, text=text, token_ids=[1], cumulative_logprob=None, logprobs=None)],
    )


def stage1_audio_output(request_id: str, waveform: np.ndarray | torch.Tensor, *, finished: bool) -> OmniRequestOutput:
    tensor = waveform if isinstance(waveform, torch.Tensor) else torch.as_tensor(waveform, dtype=torch.float32)
    return OmniRequestOutput(
        request_id=request_id,
        stage_id=1,
        finished=finished,
        outputs=[CompletionOutput(index=0, text="", token_ids=[], cumulative_logprob=None, logprobs=None)],
        _multimodal_output={"model_outputs": [tensor]},
    )


@asynccontextmanager
async def duplex_v0_session(
    *,
    actions: Sequence[TurnAction] = (),
    custom_options: dict[str, object] | None = None,
    modalities: list[str] | None = None,
    max_pending_input_bytes_per_session: int | None = None,
    auto_shutdown: bool = True,
) -> AsyncIterator[tuple[Harness, ScriptedControllerBackend]]:
    backend = ScriptedControllerBackend(actions)
    plugin = DuplexV0Plugin(
        lambda audio, sr, fmt, speed: base64.b64encode(np.asarray(audio, dtype="<f4").tobytes()).decode("ascii"),
        controller_backend=backend,  # type: ignore[arg-type]
    )
    port = RecordingStagePort(stage_count=2)
    output: asyncio.Queue[Any] = asyncio.Queue()
    results: asyncio.Queue[Any] = asyncio.Queue()
    output_buffer = DuplexOutputBuffer(max_bytes=4 * 1024 * 1024, max_events=1024)
    runtime_kwargs: dict[str, Any] = {"model_custom_options": custom_options or {}}
    if max_pending_input_bytes_per_session is not None:
        runtime_kwargs["max_pending_input_bytes_per_session"] = max_pending_input_bytes_per_session
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=output,
        result_sink=results,
        runtime_config=DuplexSessionRuntimeConfig(**runtime_kwargs),
        model_config=None,
    )
    config = DuplexSessionConfig(
        model="step-audio-r11",
        modalities=list(modalities) if modalities is not None else ["text", "audio"],
        overlap_policy="barge_in_on_speech",
        instructions="You are a concise voice assistant.",
    )
    await manager.handle(
        OpenDuplexSessionMessage(
            control_id="open",
            session_id=SESSION_ID,
            session_config=config,
            output_buffer=output_buffer,
        )
    )
    res = await results.get()
    assert res.ok, res
    harness = Harness(
        manager=manager,
        port=port,
        output=output,
        output_buffer=output_buffer,
        results=results,
        runner=manager.runners[SESSION_ID],
    )
    await harness.settle()
    try:
        yield harness, backend
    finally:
        if auto_shutdown:
            await harness.manager.shutdown()


async def send_audio(harness: Harness, samples: np.ndarray) -> None:
    cmd = AppendAudio(
        audio=np.asarray(samples, dtype="<f4").tobytes(),
        format="pcm_f32le",
        sample_rate_hz=16_000,
    )
    await harness.manager.handle(DuplexSessionCommandMessage(session_id=SESSION_ID, command=cmd))
    await harness.settle()


def push_output(harness: Harness, stage_id: int, output: Any, *, final_stage_id: int, finished: bool) -> None:
    sub = next(s for s in reversed(harness.port.submissions) if s.context.request_id == output.request_id)
    ctx = DuplexOutputContext(
        identity=DuplexRequestIdentity(session_id=SESSION_ID, fence=sub.context.fence),
        final_stage_id=final_stage_id,
        segment_finished=finished,
    )
    harness.runner.on_stage_output(stage_id, output, None, request_id=output.request_id, context=ctx)


def emit_text(
    harness: Harness,
    req_id: str,
    text: str,
    *,
    final_stage_id: int = 1,
    finished: bool = False,
    output_finished: bool | None = None,
) -> None:
    out_done = finished if output_finished is None else output_finished
    push_output(
        harness, 0, stage0_output(req_id, text, finished=out_done), final_stage_id=final_stage_id, finished=finished
    )


def emit_audio(
    harness: Harness,
    req_id: str,
    samples: int = 4800,
    *,
    amp: float = 0.2,
    finished: bool = True,
    eof_sentinel: bool = False,
) -> None:
    wav: np.ndarray | torch.Tensor = torch.zeros(1) if eof_sentinel else np.full(samples, amp, dtype=np.float32)
    push_output(harness, 1, stage1_audio_output(req_id, wav, finished=finished), final_stage_id=1, finished=finished)


def emit_reply(
    harness: Harness,
    req_id: str,
    text: str,
    *,
    samples: int = 4800,
    amp: float = 0.2,
    finished: bool = True,
) -> None:
    emit_text(harness, req_id, text, final_stage_id=1, finished=False)
    emit_audio(harness, req_id, samples, amp=amp, finished=finished)


def finish_stage0(harness: Harness, req_id: str, text: str) -> None:
    emit_text(harness, req_id, text, final_stage_id=0, finished=True)


def was_aborted(harness: Harness, req_id: str) -> bool:
    return any(req_id in reqs and abort for reqs, abort in harness.port.cleanups) or any(
        req_id in reqs for reqs in harness.port.aborts
    )


def drain_events(harness: Harness) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for ev in harness.events:
        to_realtime = getattr(ev, "to_realtime", None)
        if callable(to_realtime):
            data = dict(to_realtime())
        else:
            ev_type = getattr(ev, "type", None)
            payload = getattr(ev, "payload", None)
            if callable(payload):
                data = dict(payload())
            elif isinstance(payload, dict):
                data = dict(payload)
            else:
                data = {}
            if ev_type is not None:
                data.setdefault("type", ev_type)
        events.append(data)
    harness.events.clear()
    return events
