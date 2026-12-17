# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-CPU tests for duplex-v0 24 kHz->16 kHz aligner and dual-stream detector."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pybase64 as base64
import pytest

from vllm_omni.model_executor.models.duplex_v0 import (
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TurnAction,
    TurnPrediction,
)
from vllm_omni.model_executor.models.duplex_v0.detector import (
    AssistantAudioAligner,
    DuplexV0DetectorConfig,
    DuplexV0TurnDetector,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _encode_f32(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").tobytes()).decode("ascii")


def _voiced(amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _silent() -> np.ndarray:
    return np.zeros(FRAME_SAMPLES, dtype=np.float32)


class _ScriptedBackend:
    """Deterministic fake DuplexV0ControllerBackend for pure-CPU tests."""

    def __init__(self, actions: Sequence[TurnAction] = ()) -> None:
        self._actions = list(actions)
        self._cursor = 0
        self.recorded_own_rms: list[float] = []

    def new_session(self) -> object:
        return object()

    def step(self, session: object, caller_frame: np.ndarray, own_frame: np.ndarray) -> TurnPrediction:
        del session, caller_frame
        self.recorded_own_rms.append(float(np.sqrt(np.mean(np.square(own_frame)))))
        action = self._actions[self._cursor] if self._cursor < len(self._actions) else TurnAction.WAIT
        self._cursor += 1
        probs = [0.05, 0.05, 0.05, 0.05]
        probs[int(action)] = 0.85
        return TurnPrediction(action=action, probabilities=tuple(probs))  # type: ignore[arg-type]


def test_assistant_audio_aligner_rational_24k_to_16k_and_clear() -> None:
    aligner = AssistantAudioAligner(target_sr=16_000)
    for n in (777, 1920, 4103, 5200, 12000):  # sum == 24,000 (1.0 s @ 24 kHz)
        aligner.push(np.full(n, 0.5, dtype=np.float32), sample_rate_hz=24_000)
    # 1.0 s at 16 kHz less the streaming filter's look-ahead (well under 1 ms).
    buffered = aligner.buffered_samples
    assert 16_000 - 16 <= buffered <= 16_000

    # Held playback does not consume frames or advance played_ms.
    held = aligner.pop_frame(active=False)
    assert held.shape == (FRAME_SAMPLES,) and float(np.max(np.abs(held))) == 0.0
    assert aligner.played_ms == 0

    frame = aligner.pop_frame(active=True)
    assert frame.shape == (FRAME_SAMPLES,) and float(np.mean(frame)) > 0.4
    assert aligner.played_ms == FRAME_MS
    assert aligner.buffered_samples == buffered - FRAME_SAMPLES

    aligner.note_playback_ack(320)
    assert aligner.played_ms == 320
    aligner.clear()
    assert aligner.buffered_samples == 0 and aligner.played_ms == 0


@pytest.mark.asyncio
async def test_detector_controller_mode_stop_vs_backchannel_with_aligned_own_audio() -> None:
    backend = _ScriptedBackend(
        [
            TurnAction.WAIT,
            TurnAction.WAIT,
            TurnAction.WAIT,
            TurnAction.START,
            TurnAction.BACKCHANNEL,
            TurnAction.BACKCHANNEL,
            TurnAction.WAIT,
            TurnAction.STOP,
        ]
    )
    detector = DuplexV0TurnDetector(backend=backend, config=DuplexV0DetectorConfig(mode="controller"))  # type: ignore[arg-type]

    segs = await detector.process_segments(
        _encode_f32(np.concatenate([_voiced(), _voiced(), _voiced(), _silent()])),
        fmt="pcm_f32le",
        sample_rate_hz=16_000,
    )
    assert any(seg.result.should_commit for seg in segs)

    detector.on_assistant_audio(np.full(24_000, 0.4, dtype=np.float32), sample_rate_hz=24_000)
    for _ in range(2):
        bc = await detector.process_segments(
            _encode_f32(_voiced(0.2)), fmt="pcm_f32le", sample_rate_hz=16_000, reply_active=True
        )
        assert bc[0].result.overlap_action == "ack"
        assert bc[0].result.controller_action == "BACKCHANNEL"
    assert backend.recorded_own_rms[-1] > 0.3

    wait_seg = await detector.process_segments(
        _encode_f32(_voiced(0.3)), fmt="pcm_f32le", sample_rate_hz=16_000, reply_active=True
    )
    assert wait_seg[0].result.overlap_action == "ack"
    stop_seg = await detector.process_segments(
        _encode_f32(_voiced(0.35)), fmt="pcm_f32le", sample_rate_hz=16_000, reply_active=True
    )
    assert stop_seg[0].result.overlap_action == "barge_in"
    assert stop_seg[0].result.prepend_barge_audio is not None
    assert len(base64.b64decode(stop_seg[0].result.prepend_barge_audio)) >= FRAME_SAMPLES * 4


@pytest.mark.asyncio
async def test_detector_multiframe_barge_in_does_not_duplicate_in_segment_frames() -> None:
    """R2-2 regression: frames already inside the barge-in segment are excluded from prepend_barge_audio."""
    backend = _ScriptedBackend([TurnAction.WAIT, TurnAction.WAIT, TurnAction.WAIT, TurnAction.STOP])
    detector = DuplexV0TurnDetector(backend=backend, config=DuplexV0DetectorConfig(mode="controller"))  # type: ignore[arg-type]

    # One earlier single-frame append (not in the barge-in segment):
    f0 = _voiced(0.1)
    seg0 = await detector.process_segments(_encode_f32(f0), fmt="pcm_f32le", sample_rate_hz=16_000, reply_active=True)
    assert seg0[0].result.overlap_action == "ack"

    # Next append carries 3 frames [f1, f2, f3] where f3 triggers STOP:
    f1, f2, f3 = _voiced(0.2), _voiced(0.3), _voiced(0.4)
    segs = await detector.process_segments(
        _encode_f32(np.concatenate([f1, f2, f3])), fmt="pcm_f32le", sample_rate_hz=16_000, reply_active=True
    )
    assert len(segs) == 1
    assert segs[0].result.overlap_action == "barge_in"
    seg_bytes = base64.b64decode(segs[0].audio)
    prepend_bytes = base64.b64decode(segs[0].result.prepend_barge_audio or "")
    # Segment holds [f1, f2, f3] (3 frames) and prepend holds ONLY [f0] (1 frame) — zero duplication!
    assert len(seg_bytes) == 3 * FRAME_SAMPLES * 4
    assert len(prepend_bytes) == 1 * FRAME_SAMPLES * 4
    assert prepend_bytes == f0.astype("<f4").tobytes()


@pytest.mark.asyncio
async def test_detector_judge_mode_speculate_withdraw_and_timeout_release() -> None:
    backend = _ScriptedBackend([TurnAction.START] * 30)  # START must be masked in judge mode.
    detector = DuplexV0TurnDetector(
        backend=backend,  # type: ignore[arg-type]
        config=DuplexV0DetectorConfig(mode="judge", judge_at_frames=3, judge_timeout_ms=400),
    )

    segs = await detector.process_segments(
        _encode_f32(np.concatenate([_voiced()] * 3 + [_silent()] * 3)), fmt="pcm_f32le", sample_rate_hz=16_000
    )
    assert not any(seg.result.should_commit for seg in segs)
    assert any(seg.result.speculative_action == "start" for seg in segs)

    w_segs = await detector.process_segments(
        _encode_f32(np.concatenate([_voiced()] * 2)),
        fmt="pcm_f32le",
        sample_rate_hz=16_000,
        reply_active=True,
        reply_held=True,
    )
    assert any(seg.result.speculative_action == "withdraw" for seg in w_segs)

    s2 = await detector.process_segments(
        _encode_f32(np.concatenate([_silent()] * 3)),
        fmt="pcm_f32le",
        sample_rate_hz=16_000,
        reply_active=False,
        reply_held=False,
    )
    assert any(seg.result.speculative_action == "start" for seg in s2)
    rel = await detector.process_segments(
        _encode_f32(np.concatenate([_silent()] * 2)),
        fmt="pcm_f32le",
        sample_rate_hz=16_000,
        reply_active=True,
        reply_held=True,
    )
    assert any(
        seg.result.speculative_action == "release" and seg.result.speculative_release_reason == "timeout" for seg in rel
    )


@pytest.mark.asyncio
async def test_detector_24k_resampling_is_independent_of_chunk_boundaries() -> None:
    """Non-16 kHz input is resampled as one stream: chunking must not change the samples."""
    t = np.arange(24_000, dtype=np.float32) / 24_000
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    async def run(chunk_sizes: Sequence[int]) -> np.ndarray:
        backend = _ScriptedBackend([TurnAction.WAIT] * 20)
        detector = DuplexV0TurnDetector(backend=backend, config=DuplexV0DetectorConfig(mode="controller"))  # type: ignore[arg-type]
        out: list[np.ndarray] = []
        start = 0
        for n in chunk_sizes:
            segs = await detector.process_segments(
                _encode_f32(tone[start : start + n]), fmt="pcm_f32le", sample_rate_hz=24_000
            )
            out.extend(np.frombuffer(base64.b64decode(seg.audio), dtype="<f4") for seg in segs)
            start += n
        return np.concatenate(out)

    whole = await run([24_000])
    chunked = await run([777, 1920, 4103, 5200, 12_000])
    assert whole.size == chunked.size == 12 * FRAME_SAMPLES
    np.testing.assert_allclose(chunked, whole, atol=1e-6)


def test_aligner_played_count_restarts_for_each_reply() -> None:
    aligner = AssistantAudioAligner(target_sr=16_000)
    aligner.push(np.full(4 * FRAME_SAMPLES, 0.5, dtype=np.float32), sample_rate_hz=16_000)
    aligner.pop_frame(active=True)
    aligner.note_playback_ack(400)
    assert aligner.played_ms == 400
    aligner.reset_played()
    assert aligner.played_ms == 0
    aligner.pop_frame(active=True)
    assert aligner.played_ms == FRAME_MS
