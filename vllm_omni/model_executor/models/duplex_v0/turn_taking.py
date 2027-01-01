# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-level turn taking for RightNowAI/duplex-v0 with the engine's ``TurnControllerEvent``s.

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
- ``BACKCHANNEL``: any other frame while the reply plays.
- ``SPEAK`` / ``SILENT``: idle frames.

It also says what the session does with each append (``ScoredAudio``). A turn
opens with its first voiced frame and keeps every append from there on,
pauses included. Before that, and while a reply is held or plays, the session
drops the append and the scorer remembers it, as upstream's ``turn`` and
``barge`` lists do: the last 400 ms before a turn opens, and the caller's
speech since its last onset during a reply. The appends dropped since the last
written one are one contiguous stretch of audio, so each sample is either in
the session's input or in that stretch, whatever the client's chunk size.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from vllm_omni.engine.duplex.turn_controller import TurnControllerEvent, TurnControllerOutput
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
    lead_in_frames: int = 5  # 400 ms of caller audio kept from before a turn opens
    onset_gap_frames: int = 5  # 400 ms of quiet starts a new onset
    max_onset_frames: int = 312  # 25 s of caller audio kept during a reply


_NO_AUDIO = np.zeros(0, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class ScoredAudio:
    """One scored append: its frames' events, and what the session does with its audio."""

    outputs: list[TurnControllerOutput]
    #: The append belongs to the caller's turn: the session writes it to its input.
    written: bool
    #: Audio dropped earlier that belongs to the turn too, right before this append.
    before: np.ndarray


class DuplexV0TurnTaking:
    """Per-session frame scorer. ``step`` takes 16 kHz mono float32 PCM of any length."""

    def __init__(self, *, backend: DuplexV0ControllerBackend | None, config: TurnTakingConfig) -> None:
        self.config = config
        self.aligner = AssistantAudioAligner()
        self._backend = backend
        self._ctl_state = backend.new_session() if backend is not None else None
        #: Received samples that do not fill a frame yet.
        self._pending = _NO_AUDIO
        #: Samples received so far; positions below count from the same start.
        self._received = 0
        #: The appends dropped since the last written one, up to ``_received``.
        self._dropped = _NO_AUDIO
        #: Where the part of the dropped audio worth keeping starts.
        self._keep_from = 0
        #: Voiced frames of the caller's turn, and of their speech during a reply.
        self._turn_voiced = 0
        self._onset_voiced = 0
        self._silence_frames = 0
        self._voiced_run = 0
        #: The running quiet may commit at ``judge_timeout_ms``. Not after an interruption: only new speech asks again.
        self._quiet_commits = True
        #: A reply was held or playing at the end of the last append.
        self._replying = False

    @property
    def silence_ms(self) -> int:
        return self._silence_frames * FRAME_MS

    @property
    def received(self) -> int:
        """Samples received so far: unchanged means the client sent no audio."""
        return self._received

    @property
    def detects_turns(self) -> bool:
        return self.config.mode in ("controller", "judge")

    def release(self) -> None:
        """A held reply starts playing. What the caller said meanwhile stays as barge-in onset."""
        self._turn_voiced = 0
        self.aligner.start_reply()

    def _interrupted(self) -> None:
        """A reply was interrupted: a pause that was long enough by then ends no turn."""
        self._quiet_commits = self._silence_frames < self.config.judge_at_frames

    def take_back(self, *, forget: bool = False, interrupted: bool = False) -> np.ndarray:
        """The reply ended outside ``step``: the caller's turn goes on with what they said during it.

        Returns that audio, to be written. ``forget``: the question itself is gone.
        ``interrupted``: the client stopped the reply, as a controller STOP does.
        """
        if interrupted:
            self._interrupted()
        self._turn_voiced = self._onset_voiced + (0 if forget else self._turn_voiced)
        self._onset_voiced = 0
        self._replying = False
        return self._take_dropped() if self._turn_voiced else _NO_AUDIO

    def count_speech(self, pcm: np.ndarray) -> None:
        """Audio returned to the caller's turn counts as its speech again."""
        frames = pcm[: pcm.size // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
        self._turn_voiced += sum(frame_is_voiced(frame, self.config.vad_db) for frame in frames)

    def clear_input(self) -> None:
        """The session discarded its input: audio remembered here goes with it."""
        self._pending = self._dropped = _NO_AUDIO
        self._keep_from = self._received
        self._onset_voiced = 0
        self._voiced_run = 0
        if not self._replying:
            self._turn_voiced = 0

    def _trim_dropped(self) -> None:
        keep = max(0, self._received - self._keep_from)
        if self._dropped.size > keep:
            self._dropped = self._dropped[self._dropped.size - keep :].copy()

    def _take_dropped(self) -> np.ndarray:
        self._trim_dropped()
        taken, self._dropped = self._dropped, _NO_AUDIO
        return taken

    async def step(
        self,
        pcm: np.ndarray,
        *,
        assistant_playing: bool,
        held: bool = False,
        buffered: bool = False,
        can_commit: bool = True,
    ) -> ScoredAudio:
        """Score whole 80 ms frames; keep the rest for the next call.

        ``held`` says whether a speculative reply is held, as the turn policy
        knows it. Within one call the held state follows the frames' own
        events: EAGER_END holds, RESUMED and a timeout TURN_END let go.
        ``buffered`` says whether the session's input holds audio, which is
        what an open turn is between replies: a client commit or clear ends it.
        ``can_commit`` is off while an earlier commit is still settling.
        """
        samples = np.asarray(pcm, dtype=np.float32).reshape(-1)
        start = self._received - self._pending.size
        active = assistant_playing or held
        written = False
        before = _NO_AUDIO
        if active:
            if not self._replying:
                self._keep_from, self._onset_voiced = start, 0
        else:
            written = buffered
            if not buffered:
                self._turn_voiced = 0
            if self._replying:
                # The reply ended. Words the caller is in the middle of begin their next turn.
                if self._onset_voiced and self._silence_frames < self.config.onset_gap_frames:
                    self._turn_voiced += self._onset_voiced
                    before, written = self._take_dropped(), True
                else:
                    self._keep_from = start
                self._onset_voiced = 0

        combined = np.concatenate([self._pending, samples])
        frames = combined.size // FRAME_SAMPLES
        self._pending = combined[frames * FRAME_SAMPLES :].copy()
        outputs: list[TurnControllerOutput] = []
        released = False
        for index in range(frames):
            frame = combined[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES].copy()
            # A decision ends the reply for the frames after it in the same step.
            active = assistant_playing or held
            voiced = self._note_frame(frame, start + index * FRAME_SAMPLES, active=active, written=written)
            if voiced and not active and not written:
                before, written = self._take_dropped(), True  # the turn opens
            out = await self._step_frame(
                frame, voiced, playing=assistant_playing and not held, held=held, can_commit=can_commit
            )
            outputs.append(out)
            if out.event in (E.TAKEN, E.RESUMED):
                self._interrupted()
                self._turn_voiced = self._onset_voiced + (self._turn_voiced if held else 0)
                self._onset_voiced = 0
                if not written:
                    before, written = self._take_dropped(), True
                assistant_playing = held = False
            elif out.event is E.EAGER_END or (out.event is E.TURN_END and not out.metadata.get("release")):
                held = out.event is E.EAGER_END
                self._keep_from, self._onset_voiced = start + (index + 1) * FRAME_SAMPLES, 0
            elif out.event is E.TURN_END:
                held, released = False, True
        self._replying = assistant_playing or held or released
        if not written and not self._replying and self._pending.size:
            if frame_is_voiced(self._pending, self.config.vad_db):
                before, written = self._take_dropped(), True  # a client may commit before the frame is full
        self._received += samples.size
        if not self.detects_turns:
            return ScoredAudio(outputs, True, _NO_AUDIO)
        self._dropped = _NO_AUDIO if written else np.concatenate([self._dropped, samples])
        self._trim_dropped()
        return ScoredAudio(outputs, written, before)

    def _note_frame(self, frame: np.ndarray, position: int, *, active: bool, written: bool) -> bool:
        """Count one frame, and move the start of the dropped audio worth keeping."""
        cfg = self.config
        voiced = frame_is_voiced(frame, cfg.vad_db)
        end = position + FRAME_SAMPLES
        if active:
            if voiced and self._silence_frames >= cfg.onset_gap_frames:
                self._keep_from, self._onset_voiced = position, 0
            self._onset_voiced += int(voiced)
            self._keep_from = max(self._keep_from, end - cfg.max_onset_frames * FRAME_SAMPLES)
        else:
            self._turn_voiced += int(voiced)
            if not voiced and not written:
                self._keep_from = max(self._keep_from, end - cfg.lead_in_frames * FRAME_SAMPLES)
        self._silence_frames = 0 if voiced else self._silence_frames + 1
        self._quiet_commits = self._quiet_commits or voiced
        self._voiced_run = self._voiced_run + 1 if voiced else 0
        return voiced

    async def _step_frame(
        self, frame: np.ndarray, voiced: bool, *, playing: bool, held: bool, can_commit: bool
    ) -> TurnControllerOutput:
        cfg = self.config
        own = self.aligner.pop_frame() if playing else np.zeros(FRAME_SAMPLES, np.float32)
        action = TurnAction.WAIT
        if self._backend is not None and self._ctl_state is not None:
            prediction = await asyncio.to_thread(self._backend.step, self._ctl_state, frame, own)
            action = prediction.action
        if cfg.mode == "judge" and action == TurnAction.START:
            action = TurnAction.WAIT  # the judge, not the controller, ends turns in judge mode
        idle = TurnControllerOutput(E.SPEAK if voiced else E.SILENT)
        if not self.detects_turns:
            return idle

        if held:
            if self._voiced_run >= cfg.withdraw_voiced_frames or action == TurnAction.STOP:
                return TurnControllerOutput(E.RESUMED)
            if self.silence_ms >= cfg.judge_timeout_ms:
                self.release()
                return TurnControllerOutput(E.TURN_END, metadata={"release": "timeout"})
            return idle

        if playing:
            if self._ctl_state is None and self._voiced_run >= cfg.min_voiced_frames:
                action = TurnAction.STOP  # judge mode without controller weights: 240 ms of speech stops
            return TurnControllerOutput(E.TAKEN if action == TurnAction.STOP else E.BACKCHANNEL)

        if not can_commit or self._turn_voiced < cfg.min_voiced_frames:
            return idle
        if cfg.mode == "judge" and self._silence_frames == cfg.judge_at_frames:
            # The turn's speech still counts: after a withdrawal the next pause asks the judge again.
            return TurnControllerOutput(E.EAGER_END)
        quiet = cfg.mode == "judge" and self._quiet_commits and self.silence_ms >= cfg.judge_timeout_ms
        if quiet or action == TurnAction.START:
            self._turn_voiced = 0
            return TurnControllerOutput(E.TURN_END)
        return idle
