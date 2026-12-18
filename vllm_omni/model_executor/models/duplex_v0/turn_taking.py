# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-level turn taking for RightNowAI/duplex-v0 on the engine ``TurnController`` interface.

Upstream ``serving/server.py`` scores the caller in 80 ms frames: an RMS voice
gate, plus the trained controller fed the caller frame and the assistant's own
audio for the same 80 ms. ``DuplexV0TurnTaking`` keeps that per-frame state and
reports one ``TurnControllerOutput`` per frame:

- ``TURN_END``: the caller finished a turn (controller START, or the judge-mode
  silence fallback). While a speculative reply is held it releases the reply
  (``judge_timeout_ms`` of quiet).
- ``EAGER_END``: judge mode, 240 ms quiet after at least 240 ms of speech:
  start a held speculative reply and ask the judge.
- ``RESUMED``: the caller spoke again (160 ms, or a controller STOP) while the
  reply is held: withdraw it.
- ``TAKEN``: a controller STOP while the reply plays (a barge-in).
  ``metadata["onset"]`` holds the onset audio the session dropped while the
  reply played: the current append is still to be written, so none of it is
  in there, whatever the client's chunk size.
- ``BACKCHANNEL``: any other frame while the reply plays.
- ``SPEAK`` / ``SILENT``: idle frames.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from vllm_omni.engine.duplex.turn_controller import TurnController, TurnControllerEvent, TurnControllerOutput
from vllm_omni.model_executor.models.duplex_v0.runtime import DuplexV0ControllerBackend
from vllm_omni.model_executor.models.duplex_v0.streaming import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE_HZ, TurnAction
from vllm_omni.utils.audio_resample import StreamingAudioResampler

EndpointingMode = Literal["controller", "judge", "vad", "manual"]
E = TurnControllerEvent


def frame_is_voiced(frame: np.ndarray, vad_db: float) -> bool:
    """Upstream ``Session.voiced``: RMS level of one 80 ms caller frame against ``vad_db``."""
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))
    return bool(20.0 * math.log10(rms + 1e-9) > vad_db)


class To16kResampler:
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
    """The reply's audio at 16 kHz, consumed 80 ms per caller frame as upstream counts playback."""

    def __init__(self, max_buffer_s: float = 30.0) -> None:
        self._max_samples = int(SAMPLE_RATE_HZ * max_buffer_s)
        self._chunks: deque[np.ndarray] = deque()
        self._resample = To16kResampler()
        self._buffered = 0
        self._popped_samples = 0

    @property
    def buffered_samples(self) -> int:
        return self._buffered

    @property
    def played_ms(self) -> int:
        return int(round(self._popped_samples * 1000.0 / SAMPLE_RATE_HZ))

    def push(self, pcm_f32: np.ndarray, sample_rate_hz: int) -> None:
        samples = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        samples = self._resample(samples, int(sample_rate_hz)) if int(sample_rate_hz) != SAMPLE_RATE_HZ else samples
        if samples.size == 0:
            return
        self._chunks.append(samples.copy())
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

    def pop_frame(self) -> np.ndarray:
        out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        taken = 0
        while taken < FRAME_SAMPLES and self._chunks:
            head = self._chunks[0]
            need = FRAME_SAMPLES - taken
            if head.size <= need:
                out[taken : taken + head.size] = head
                taken += int(head.size)
                self._chunks.popleft()
            else:
                out[taken:] = head[:need]
                self._chunks[0] = head[need:]
                taken += need
        self._buffered -= taken
        self._popped_samples += taken
        return out

    def start_reply(self) -> None:
        """Count playback afresh for a new reply; the earlier reply's audio is gone."""
        self.clear()

    def clear(self) -> None:
        self._chunks.clear()
        self._resample.reset()
        self._buffered = 0
        self._popped_samples = 0


@dataclass(frozen=True, slots=True)
class TurnTakingConfig:
    mode: EndpointingMode = "judge"
    vad_db: float = -45.0
    min_voiced_frames: int = 3  # 240 ms of speech before a turn can end
    judge_at_frames: int = 3  # 240 ms quiet -> speculative reply + judge
    withdraw_voiced_frames: int = 2  # 160 ms of speech withdraws a held reply
    judge_timeout_ms: int = 1600  # quiet that releases a held reply, or commits without one
    onset_frames: int = 5  # 400 ms of caller audio kept before a barge-in
    onset_gap_frames: int = 5  # 400 ms of quiet starts a new onset


@dataclass
class _OnsetFrame:
    frame: np.ndarray
    #: The part of ``frame`` the session dropped (backchannel audio while the
    #: reply played): only that comes back on a barge-in. Audio of the append
    #: being scored, and audio the session buffered, is already in its input.
    dropped: np.ndarray


class DuplexV0TurnTaking(TurnController):
    """Per-session frame scorer. ``step`` takes 16 kHz mono float32 PCM of any length."""

    def __init__(self, *, backend: DuplexV0ControllerBackend | None, config: TurnTakingConfig) -> None:
        self.config = config
        self.aligner = AssistantAudioAligner()
        self._backend = backend
        self._ctl_state = backend.new_session() if backend is not None else None
        self._pending = np.zeros(0, dtype=np.float32)
        #: Whether the session dropped the append ``_pending`` came from.
        self._pending_dropped = False
        self._turn_voiced = 0
        self._silence_frames = 0
        self._voiced_run = 0
        self._onset: deque[_OnsetFrame] = deque(maxlen=max(1, config.onset_frames))

    @property
    def silence_ms(self) -> int:
        return self._silence_frames * FRAME_MS

    @property
    def detects_turns(self) -> bool:
        return self.config.mode in ("controller", "judge")

    def release(self) -> None:
        """A held reply starts playing. Speech the caller began meanwhile stays as barge-in onset."""
        self._turn_voiced = 0
        keep = min(self._voiced_run, len(self._onset))
        onset = list(self._onset)[len(self._onset) - keep :]
        self._onset.clear()
        self._onset.extend(onset)
        self.aligner.start_reply()

    def withdraw(self, *, forget: bool = False) -> None:
        """A held reply is withdrawn; the caller's turn goes on with the speech heard since.

        ``forget``: the question itself is gone, so only that later speech counts.
        """
        heard = sum(1 for f in self._onset if frame_is_voiced(f.frame, self.config.vad_db))
        self._turn_voiced = heard if forget else self._turn_voiced + heard
        self._onset.clear()

    async def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_dropped = False
        self._turn_voiced = 0
        self._silence_frames = 0
        self._voiced_run = 0
        self._onset.clear()
        if self._backend is not None:
            self._ctl_state = self._backend.new_session()

    async def step(self, pcm: np.ndarray, *, assistant_playing: bool, held: bool = False) -> list[TurnControllerOutput]:
        """Score whole 80 ms frames; keep the rest for the next call.

        ``held`` says whether a speculative reply is held, as the turn policy
        knows it. Within one call the held state follows the frames' own
        events: EAGER_END holds, RESUMED and a timeout TURN_END let go.

        While the reply plays the session drops the append unless it barges in
        (the turn policy answers ``continue_output``); a barge-in writes the
        whole append. Only dropped audio comes back as onset.
        """
        samples = np.asarray(pcm, dtype=np.float32).reshape(-1)
        # The first frame starts with the previous append's remainder.
        head = self._pending.size
        head_dropped = self._pending_dropped
        combined = np.concatenate([self._pending, samples]) if head else samples
        frames = combined.size // FRAME_SAMPLES
        self._pending = combined[frames * FRAME_SAMPLES :].copy()
        dropping = assistant_playing and not held
        scored: list[tuple[int, _OnsetFrame]] = []
        outputs: list[TurnControllerOutput] = []
        for index in range(frames):
            frame = combined[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES].copy()
            # A decision ends the reply for the frames after it in the same step.
            out = await self._step_frame(
                frame,
                playing=assistant_playing and not held,
                held=held,
                dropped_head=head if index == 0 and head_dropped else 0,
            )
            if out.event is E.EAGER_END:
                held = True
            elif out.event is E.RESUMED or (out.event is E.TURN_END and out.metadata.get("release")):
                held = False
            if out.event in (E.TAKEN, E.RESUMED):
                assistant_playing = False  # the decision ends the reply for the frames after it
            if out.event is E.TAKEN:
                dropping = False
            elif self._onset and self._onset[-1].frame is frame:
                scored.append((index, self._onset[-1]))
            outputs.append(out)
        if dropping:
            # No barge-in: the session drops this append, so its frames are onset now.
            for index, entry in scored:
                entry.dropped = entry.frame if index or head_dropped else entry.frame[head:]
        self._pending_dropped = dropping
        return outputs

    async def _step_frame(
        self, frame: np.ndarray, *, playing: bool, held: bool, dropped_head: int = 0
    ) -> TurnControllerOutput:
        cfg = self.config
        voiced = frame_is_voiced(frame, cfg.vad_db)
        new_onset = voiced and self._silence_frames >= cfg.onset_gap_frames
        self._silence_frames = 0 if voiced else self._silence_frames + 1
        self._voiced_run = self._voiced_run + 1 if voiced else 0
        active = playing or held
        if not active:
            self._turn_voiced += int(voiced)
        else:
            if new_onset:
                self._onset.clear()
            self._onset.append(_OnsetFrame(frame, frame[:dropped_head]))

        own = self.aligner.pop_frame() if playing else np.zeros(FRAME_SAMPLES, np.float32)
        action = TurnAction.WAIT
        if self._backend is not None and self._ctl_state is not None:
            prediction = await asyncio.to_thread(self._backend.step, self._ctl_state, frame, own)
            action = prediction.action
        if cfg.mode == "judge" and action == TurnAction.START:
            action = TurnAction.WAIT  # the judge, not the controller, ends turns in judge mode
        if not self.detects_turns:
            return TurnControllerOutput(E.SPEAK if voiced else E.SILENT)

        if held:
            if self._voiced_run >= cfg.withdraw_voiced_frames or action == TurnAction.STOP:
                self.withdraw()
                return TurnControllerOutput(E.RESUMED)
            if self.silence_ms >= cfg.judge_timeout_ms:
                self.release()
                return TurnControllerOutput(E.TURN_END, metadata={"release": "timeout"})
            return TurnControllerOutput(E.SPEAK if voiced else E.SILENT)

        if playing:
            if self._ctl_state is None and self._voiced_run >= cfg.min_voiced_frames:
                action = TurnAction.STOP  # judge mode without controller weights: 240 ms of speech stops
            if action == TurnAction.STOP:
                onset = list(self._onset)
                self._onset.clear()
                self._turn_voiced = sum(1 for f in onset[:-1] if frame_is_voiced(f.frame, cfg.vad_db)) + int(voiced)
                dropped = [f.dropped for f in onset if f.dropped.size]
                return TurnControllerOutput(
                    E.TAKEN, metadata={"onset": np.concatenate(dropped) if dropped else np.zeros(0, np.float32)}
                )
            return TurnControllerOutput(E.BACKCHANNEL)

        enough = self._turn_voiced >= cfg.min_voiced_frames
        if cfg.mode == "judge" and enough and self._silence_frames == cfg.judge_at_frames:
            # The turn's speech still counts: after a withdrawal the next pause asks the judge again.
            self._onset.clear()
            return TurnControllerOutput(E.EAGER_END)
        if (cfg.mode == "judge" and enough and self.silence_ms >= cfg.judge_timeout_ms) or (
            action == TurnAction.START and enough
        ):
            self._turn_voiced = 0
            return TurnControllerOutput(E.TURN_END)
        return TurnControllerOutput(E.SPEAK if voiced else E.SILENT)
