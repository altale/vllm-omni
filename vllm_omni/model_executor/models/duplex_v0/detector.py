# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Dual-stream turn detector and 16 kHz playback aligner for RightNowAI/duplex-v0."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pybase64 as base64

from vllm_omni.engine.duplex.turn_detection import (
    TurnDetectionResult,
    TurnDetectionSegment,
)
from vllm_omni.model_executor.models.duplex_v0.runtime import (
    DuplexV0ControllerBackend,
    DuplexV0SessionState,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import (
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TurnAction,
)
from vllm_omni.utils.audio_resample import StreamingAudioResampler

EndpointingMode = Literal["controller", "judge"]


def _decode_raw_pcm(audio: str | bytes, *, fmt: str) -> np.ndarray:
    raw = base64.b64decode(audio, validate=True) if isinstance(audio, str) else bytes(audio)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    norm_fmt = fmt.lower()
    if norm_fmt in {"pcm16", "pcm_s16le", "s16le"}:
        if len(raw) % 2:
            raise ValueError("pcm16 audio must have even byte length")
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif norm_fmt == "pcm_f32le":
        if len(raw) % 4:
            raise ValueError("pcm_f32le audio must have 4-byte aligned length")
        samples = np.frombuffer(raw, dtype="<f4").copy()
    else:
        raise ValueError(f"Unsupported audio format for duplex-v0 detector: {fmt!r}")
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Audio must contain finite PCM samples")
    return samples


def _frame_is_voiced(frame: np.ndarray, vad_db: float) -> bool:
    # Upstream Session.voiced: RMS level of one 80 ms caller frame against vad_db.
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))
    return bool(20.0 * math.log10(rms + 1e-9) > vad_db)


class _To16kResampler:
    """Resamples one continuous mono stream to 16 kHz, independent of chunk boundaries."""

    def __init__(self) -> None:
        self._resampler: StreamingAudioResampler | None = None

    def __call__(self, samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
        if sample_rate_hz == SAMPLE_RATE_HZ:
            return samples
        if self._resampler is None or self._resampler.source_rate != sample_rate_hz:
            self._resampler = StreamingAudioResampler(sample_rate_hz, SAMPLE_RATE_HZ)
        return self._resampler.process(samples)

    def reset(self) -> None:
        self._resampler = None


class AssistantAudioAligner:
    """Resamples assistant output PCM to 16 kHz and pops 80 ms frames aligned with caller frames."""

    def __init__(self, target_sr: int = SAMPLE_RATE_HZ, max_buffer_s: float = 30.0) -> None:
        self._target_sr = target_sr
        self._max_samples = int(target_sr * max_buffer_s)
        self._chunks: deque[np.ndarray] = deque()
        self._resample = _To16kResampler()
        self._buffered = 0
        self._popped_samples = 0
        self._ack_played_ms = 0

    @property
    def buffered_samples(self) -> int:
        return self._buffered

    @property
    def played_ms(self) -> int:
        return max(self._ack_played_ms, int(round(self._popped_samples * 1000.0 / self._target_sr)))

    def push(self, pcm_f32: np.ndarray, sample_rate_hz: int) -> None:
        samples = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        if int(sample_rate_hz) != self._target_sr:
            samples = self._resample(samples, int(sample_rate_hz))
            if samples.size == 0:
                return
        else:
            samples = samples.copy()
        self._chunks.append(samples)
        self._buffered += int(samples.size)
        while self._buffered > self._max_samples and self._chunks:
            excess = self._buffered - self._max_samples
            head = self._chunks[0]
            if head.size <= excess:
                self._chunks.popleft()
                self._buffered -= int(head.size)
            else:
                self._chunks[0] = head[excess:]
                self._buffered -= excess

    def pop_frame(self, *, active: bool) -> np.ndarray:
        out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        if not active or self._buffered == 0:
            return out
        taken = 0
        while taken < FRAME_SAMPLES and self._chunks:
            head = self._chunks[0]
            need = FRAME_SAMPLES - taken
            if head.size <= need:
                out[taken : taken + head.size] = head
                taken += int(head.size)
                self._buffered -= int(head.size)
                self._chunks.popleft()
            else:
                out[taken:] = head[:need]
                self._chunks[0] = head[need:]
                self._buffered -= need
                taken += need
        self._popped_samples += taken
        return out

    def note_playback_ack(self, played_ms: int) -> None:
        if played_ms > self._ack_played_ms:
            self._ack_played_ms = int(played_ms)

    def reset_played(self) -> None:
        """Start counting playback for a new reply; earlier replies' frames do not count."""
        self._ack_played_ms = 0
        self._popped_samples = 0

    def clear(self) -> None:
        self._chunks.clear()
        self._resample.reset()
        self._buffered = 0
        self._popped_samples = 0
        self._ack_played_ms = 0


class CallerSilenceMeter:
    """Counts the caller's trailing quiet 80 ms frames, as upstream ``Session.silence``.

    For endpointing modes without the dual-stream detector (``vad``, ``manual``):
    upstream still gates the lead-in on caller silence there.
    """

    def __init__(self, *, vad_db: float) -> None:
        self._vad_db = vad_db
        self._pending = np.zeros(0, dtype=np.float32)
        self._resample = _To16kResampler()
        self._silence_frames = 0

    @property
    def silence_ms(self) -> int:
        return self._silence_frames * FRAME_MS

    def push(self, audio: str | bytes, *, fmt: str, sample_rate_hz: int | None) -> None:
        samples = _decode_raw_pcm(audio, fmt=fmt)
        sr = int(sample_rate_hz) if sample_rate_hz else SAMPLE_RATE_HZ
        samples = self._resample(samples, sr)
        combined = np.concatenate([self._pending, samples]) if self._pending.size else samples
        full = combined.size // FRAME_SAMPLES
        for idx in range(full):
            frame = combined[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
            self._silence_frames = 0 if _frame_is_voiced(frame, self._vad_db) else self._silence_frames + 1
        self._pending = combined[full * FRAME_SAMPLES :].copy()

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._resample.reset()
        self._silence_frames = 0


@dataclass(frozen=True, slots=True)
class DuplexV0DetectorConfig:
    """Configuration for ``DuplexV0TurnDetector``."""

    mode: EndpointingMode = "judge"
    vad_db: float = -45.0
    min_voiced_frames: int = 3  # 240 ms
    judge_at_frames: int = 3  # 240 ms quiet -> speculative reply + judge
    withdraw_voiced_frames: int = 2  # 160 ms voiced -> withdraw held turn
    judge_timeout_ms: int = 1600
    barge_buffer_frames: int = 5  # 400 ms onset audio kept on STOP
    onset_gap_frames: int = 5  # 400 ms silence resets onset ring


class DuplexV0TurnDetector:
    """Per-session ``DualStreamTurnDetector`` backed by ``DuplexV0ControllerBackend``."""

    def __init__(
        self,
        *,
        backend: DuplexV0ControllerBackend | None,
        config: DuplexV0DetectorConfig | None = None,
    ) -> None:
        self.config = config or DuplexV0DetectorConfig()
        self._backend = backend
        self._ctl_state: DuplexV0SessionState | None = backend.new_session() if backend is not None else None
        self._aligner = AssistantAudioAligner()
        self._pending = np.zeros(0, dtype=np.float32)
        self._input_resample = _To16kResampler()
        self._turn_voiced = 0
        self._silence_frames = 0
        self._voiced_run = 0
        self._frame_index = 0
        self._barge_frames: deque[np.ndarray] = deque(maxlen=max(1, self.config.barge_buffer_frames))

    @property
    def assistant_played_ms(self) -> int:
        return self._aligner.played_ms

    @property
    def silence_ms(self) -> int:
        return self._silence_frames * FRAME_MS

    def on_assistant_audio(self, pcm_f32: np.ndarray, sample_rate_hz: int) -> None:
        self._aligner.push(pcm_f32, sample_rate_hz)

    def on_assistant_audio_cleared(self) -> None:
        self._aligner.clear()
        self._barge_frames.clear()

    def on_reply_released(self) -> None:
        """Clear turn-onset counters once a held speculative reply is released to play.

        Speech the caller began while the reply was held is still running: keep
        its frames as barge-in onset, because releasing drops them from the
        input buffer and a later STOP must restore the whole onset.
        """
        self._turn_voiced = 0
        onset = list(self._barge_frames)[len(self._barge_frames) - min(self._voiced_run, len(self._barge_frames)) :]
        self._barge_frames.clear()
        self._barge_frames.extend(onset)

    def on_playback_ack(self, played_ms: int) -> None:
        self._aligner.note_playback_ack(played_ms)

    def reset_played(self) -> None:
        self._aligner.reset_played()

    def take_pending(self) -> tuple[np.ndarray, bool]:
        """Hand over the partial 16 kHz frame kept between appends, with its voicing.

        The frame never reached the controller, so the turn takes it as plain
        input and the next append starts a fresh frame.
        """
        pending, self._pending = self._pending, np.zeros(0, dtype=np.float32)
        return pending, pending.size > 0 and self._is_voiced(pending)

    def reset(self) -> None:
        """Start input turn detection afresh.

        The assistant stream belongs to the reply, which an input reset does not
        end: ``on_assistant_audio_cleared`` drops it when the reply is cleared.
        """
        self._pending = np.zeros(0, dtype=np.float32)
        self._input_resample.reset()
        self._turn_voiced = 0
        self._silence_frames = 0
        self._voiced_run = 0
        self._frame_index = 0
        self._barge_frames.clear()
        if self._backend is not None:
            self._ctl_state = self._backend.new_session()

    def _is_voiced(self, frame: np.ndarray) -> bool:
        return _frame_is_voiced(frame, self.config.vad_db)

    def _decode_to_16k(self, audio: str | bytes, *, fmt: str, sample_rate_hz: int | None) -> np.ndarray:
        samples = _decode_raw_pcm(audio, fmt=fmt)
        if samples.size == 0:
            return samples
        sr = int(sample_rate_hz) if sample_rate_hz else SAMPLE_RATE_HZ
        return self._input_resample(samples, sr)

    async def process_segments(
        self,
        audio: str | bytes,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        reply_active: bool = False,
        reply_held: bool = False,
    ) -> list[TurnDetectionSegment]:
        samples = self._decode_to_16k(audio, fmt=fmt, sample_rate_hz=sample_rate_hz)
        if samples.size == 0:
            return []
        combined = np.concatenate([self._pending, samples]) if self._pending.size else samples
        total_full = combined.size // FRAME_SAMPLES
        if total_full == 0:
            self._pending = combined
            return []
        self._pending = combined[total_full * FRAME_SAMPLES :].copy()

        # Reply state is owned by the orchestrator; local copies only advance across
        # segments within this single call so rejected transitions never stick.
        active = bool(reply_active)
        held = bool(reply_active and reply_held)
        segments: list[TurnDetectionSegment] = []
        acc_frames: list[np.ndarray] = []
        acc_result: TurnDetectionResult | None = None
        last_is_speech: bool | None = None

        def flush() -> None:
            nonlocal acc_frames, acc_result
            chunk = np.concatenate(acc_frames) if len(acc_frames) > 1 else acc_frames[0]
            encoded = base64.b64encode(chunk.astype("<f4", copy=False).tobytes()).decode("ascii")
            assert acc_result is not None
            segments.append(TurnDetectionSegment(audio=encoded, result=acc_result))
            acc_frames, acc_result = [], None

        for idx in range(total_full):
            frame = combined[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
            result, active, held = await self._step_frame(
                frame,
                active=active,
                held=held,
                in_segment_frames=len(acc_frames),
            )
            if acc_frames and result.is_speech != last_is_speech:
                # A segment carries one is_speech flag. Without this cut, silence
                # before an onset would be buffered as speech in a large append
                # but dropped when the same audio arrives frame by frame.
                flush()
            last_is_speech = result.is_speech
            acc_frames.append(frame)
            acc_result = self._merge_result(acc_result, result)
            if (
                result.should_commit
                or result.speculative_action is not None
                or result.overlap_action == "barge_in"
                or idx == total_full - 1
            ):
                flush()
        return segments

    async def _step_frame(
        self,
        frame: np.ndarray,
        *,
        active: bool,
        held: bool,
        in_segment_frames: int,
    ) -> tuple[TurnDetectionResult, bool, bool]:
        cfg = self.config
        is_voiced = self._is_voiced(frame)
        own = self._aligner.pop_frame(active=active and not held)

        new_onset = is_voiced and self._silence_frames >= cfg.onset_gap_frames
        self._silence_frames = 0 if is_voiced else self._silence_frames + 1
        self._voiced_run = self._voiced_run + 1 if is_voiced else 0
        if not active:
            if is_voiced:
                self._turn_voiced += 1
        else:
            if new_onset:
                self._barge_frames.clear()
            self._barge_frames.append(frame.copy())

        action = TurnAction.WAIT
        speech_prob = 1.0 if is_voiced else 0.0
        if self._backend is not None and self._ctl_state is not None:
            pred = await asyncio.to_thread(self._backend.step, self._ctl_state, frame, own)
            action = pred.action
            if cfg.mode == "judge" and action == TurnAction.START:
                action = TurnAction.WAIT
            speech_prob = max(speech_prob, pred.prob(TurnAction.STOP), pred.prob(TurnAction.BACKCHANNEL))

        speculative_action: Literal["start", "withdraw", "release"] | None = None
        speculative_release_reason: str | None = None
        overlap_action: Literal["barge_in", "ack", "listen"] | None = None
        prepend_barge_audio: str | None = None
        should_commit = False
        next_active, next_held = active, held

        if cfg.mode == "judge":
            if not active and self._silence_frames == cfg.judge_at_frames:
                if self._turn_voiced >= cfg.min_voiced_frames:
                    speculative_action = "start"
                    next_active, next_held = True, True
            elif not active and self._silence_frames * FRAME_MS >= cfg.judge_timeout_ms:
                # Fallback if speculative start failed or was skipped at judge_at_frames:
                # commit normally once silence reaches judge_timeout_ms so the turn is never lost.
                if self._turn_voiced >= cfg.min_voiced_frames:
                    should_commit = True
                    self._turn_voiced = 0
                    next_active, next_held = True, False
            elif held and (self._voiced_run >= cfg.withdraw_voiced_frames or action == TurnAction.STOP):
                speculative_action = "withdraw"
                next_active, next_held = False, False
                self._turn_voiced += sum(1 for f in self._barge_frames if self._is_voiced(f))
                self._barge_frames.clear()
            elif held and self._silence_frames * FRAME_MS >= cfg.judge_timeout_ms:
                speculative_action = "release"
                speculative_release_reason = "timeout"
                next_active, next_held = True, False
                self._turn_voiced = 0
                self._barge_frames.clear()
            elif self._ctl_state is None and active and not held and self._voiced_run >= cfg.min_voiced_frames:
                action = TurnAction.STOP

        if speculative_action is None:
            if action == TurnAction.STOP and active and held:
                speculative_action = "withdraw"
                next_active, next_held = False, False
                self._turn_voiced += sum(1 for f in self._barge_frames if self._is_voiced(f))
                self._barge_frames.clear()
            elif action == TurnAction.START and not active:
                if self._turn_voiced >= cfg.min_voiced_frames:
                    should_commit = True
                    self._turn_voiced = 0
                    next_active, next_held = True, False
            elif action == TurnAction.STOP and active and not held:
                overlap_action = "barge_in"
                barge_list = list(self._barge_frames)
                # Exclude the current frame and any earlier frames already sitting in
                # this same barge-in segment so the runner never buffers them twice.
                skip_tail = 1 + in_segment_frames
                prior_barge = barge_list[:-skip_tail] if len(barge_list) > skip_tail else []
                if prior_barge:
                    onset_pcm = np.concatenate(prior_barge).astype("<f4", copy=False).tobytes()
                    prepend_barge_audio = base64.b64encode(onset_pcm).decode("ascii")
                self._barge_frames.clear()
                next_active, next_held = False, False
                self._turn_voiced = sum(1 for f in barge_list[:-1] if self._is_voiced(f)) + int(is_voiced)
            elif active and not held:
                overlap_action = "ack"

        self._frame_index += 1
        turn_buffering = (not next_active and self._turn_voiced > 0) or next_held
        return (
            TurnDetectionResult(
                # The committing frame still belongs to the turn it ends.
                is_speech=bool(is_voiced or turn_buffering or should_commit or overlap_action == "barge_in"),
                speech_active=bool(is_voiced or (turn_buffering and not should_commit)),
                speech_started=bool(new_onset and not next_active),
                speech_stopped=bool(should_commit),
                speech_probability=float(speech_prob),
                should_commit=should_commit,
                create_response=True,
                audio_end_ms=self._frame_index * FRAME_MS if should_commit else None,
                overlap_action=overlap_action,
                speculative_action=speculative_action,
                speculative_release_reason=speculative_release_reason,
                prepend_barge_audio=prepend_barge_audio,
                controller_action=action.name,
            ),
            next_active,
            next_held,
        )

    @staticmethod
    def _merge_result(prev: TurnDetectionResult | None, cur: TurnDetectionResult) -> TurnDetectionResult:
        if prev is None:
            return cur
        return TurnDetectionResult(
            is_speech=prev.is_speech or cur.is_speech,
            speech_active=cur.speech_active,
            speech_started=prev.speech_started or cur.speech_started,
            speech_stopped=prev.speech_stopped or cur.speech_stopped,
            speech_probability=max(prev.speech_probability, cur.speech_probability),
            should_commit=prev.should_commit or cur.should_commit,
            create_response=cur.create_response,
            audio_start_ms=prev.audio_start_ms if prev.audio_start_ms is not None else cur.audio_start_ms,
            audio_end_ms=cur.audio_end_ms if cur.audio_end_ms is not None else prev.audio_end_ms,
            overlap_action=cur.overlap_action or prev.overlap_action,
            speculative_action=cur.speculative_action or prev.speculative_action,
            speculative_release_reason=cur.speculative_release_reason or prev.speculative_release_reason,
            prepend_barge_audio=cur.prepend_barge_audio or prev.prepend_barge_audio,
            controller_action=cur.controller_action or prev.controller_action,
        )


__all__ = ["AssistantAudioAligner", "DuplexV0DetectorConfig", "DuplexV0TurnDetector", "EndpointingMode"]
