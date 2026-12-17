# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Data-plane projector for Step-Audio R1.1 (Stage 0 Thinker + Stage 1 Token2Wav)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.plugin import DuplexDataPlane, DuplexDataPlaneContext, EncodeAudio
from vllm_omni.model_executor.models.duplex_v0.prompts import (
    THINK_CLOSE,
    THINK_OPEN,
    strip_speech_markup,
)
from vllm_omni.model_executor.models.step_audio2.step_audio2_constants import DEFAULT_TOKEN2WAV_CONFIG
from vllm_omni.outputs.duplex import get_duplex_output_decision

_MARKERS = ("<think>", "</think>", "<|THINK_START|>", "<|THINK_END|>")


@dataclass
class _ReasoningFilter:
    """Streaming filter that strips ``<think>...</think>`` spans and speech markup."""

    in_think: bool = False
    pending: str = ""

    def absorb(self, delta: str) -> str:
        if not delta:
            return ""
        text = self.pending + delta
        self.pending = ""
        out: list[str] = []
        idx = 0
        while idx < len(text):
            if self.in_think:
                close_pos = _find_any(text, idx, ("</think>", "<|THINK_END|>"))
                if close_pos is not None:
                    _, end = close_pos
                    self.in_think = False
                    idx = end
                    if idx < len(text) and text[idx] == "\n":
                        idx += 1
                    continue
                suffix = _ambiguous_suffix(text[idx:])
                self.pending = suffix
                break
            open_pos = _find_any(text, idx, ("<think>", "<|THINK_START|>"))
            if open_pos is not None:
                start, end = open_pos
                if start > idx:
                    out.append(text[idx:start])
                self.in_think = True
                idx = end
                continue
            suffix = _ambiguous_suffix(text[idx:])
            if suffix:
                body_end = len(text) - len(suffix)
                if body_end > idx:
                    out.append(text[idx:body_end])
                self.pending = suffix
                break
            out.append(text[idx:])
            break
        return strip_speech_markup("".join(out))

    def finish(self) -> str:
        rem = self.pending
        self.pending = ""
        if self.in_think:
            return ""
        return strip_speech_markup(rem)


def _find_any(text: str, start: int, markers: tuple[str, ...]) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    for marker in markers:
        pos = text.find(marker, start)
        if pos != -1 and (best is None or pos < best[0]):
            best = (pos, pos + len(marker))
    return best


def _ambiguous_suffix(text: str) -> str:
    best = ""
    for marker in _MARKERS:
        for length in range(1, len(marker)):
            prefix = marker[:length]
            if text.endswith(prefix) and len(prefix) > len(best):
                best = prefix
    return best


def _extract_waveform(mm: Mapping[str, object]) -> np.ndarray | None:
    raw = mm.get("model_outputs")
    if raw is None:
        raw = mm.get("audio")
    if raw is None:
        return None
    chunks = raw if isinstance(raw, list | tuple) else [raw]
    arrays = [
        np.asarray(
            chunk.detach().float().cpu().numpy() if hasattr(chunk, "detach") else chunk,
            dtype=np.float32,
        ).reshape(-1)
        for chunk in chunks
        if chunk is not None
    ]
    if not arrays:
        return None
    return np.concatenate(arrays) if len(arrays) > 1 else arrays[0]


def _is_empty_eof_sentinel(audio: np.ndarray, *, finished: bool) -> bool:
    """Filter ``StepAudio2Token2WavForConditionalGeneration``'s 1-sample zero EOF sentinel."""
    return finished and audio.size <= 1 and (audio.size == 0 or float(np.max(np.abs(audio))) == 0.0)


class DuplexV0DataPlane(DuplexDataPlane):
    """Project Step-Audio R1.1 Stage 0 text and Stage 1 24 kHz Token2Wav audio for duplex-v0."""

    def __init__(self, encode_audio: EncodeAudio) -> None:
        #: Request id -> the turn policy's view of its projected events (``output, events -> events``).
        self.taps: dict[str, Callable[[object, list[dict[str, object]]], Iterable[dict[str, object]]]] = {}
        self.encode_audio = encode_audio
        self.terminal: set[str] = set()
        self.stage0_only_requests: set[str] = set()
        self._filters: dict[str, _ReasoningFilter] = {}
        self._default_in_think: dict[str, bool] = {}

    def begin_request(self, request_id: str, *, starts_in_think: bool = False) -> None:
        self.terminal.discard(request_id)
        self._filters[request_id] = _ReasoningFilter(in_think=starts_in_think)
        self._default_in_think[request_id] = starts_in_think

    def is_terminal(self, request_id: str | None) -> bool:
        return request_id in self.terminal

    def mark_terminal(self, request_id: str) -> None:
        self.terminal.add(request_id)
        self.stage0_only_requests.discard(request_id)
        self.taps.pop(request_id, None)
        self._filters.pop(request_id, None)
        self._default_in_think.pop(request_id, None)

    def close_stream(self, request_id: str) -> None:
        self.taps.pop(request_id, None)
        self.stage0_only_requests.discard(request_id)
        self._filters.pop(request_id, None)
        self._default_in_think.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        del active_request_id
        self.terminal = {
            rid for rid in self.terminal if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        self.stage0_only_requests = {
            rid for rid in self.stage0_only_requests if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        self.taps = {
            rid: tap
            for rid, tap in self.taps.items()
            if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        self._filters = {
            rid: flt
            for rid, flt in self._filters.items()
            if not duplex_resource_request_belongs_to_session(rid, session_id)
        }
        self._default_in_think = {
            rid: flag
            for rid, flag in self._default_in_think.items()
            if not duplex_resource_request_belongs_to_session(rid, session_id)
        }

    def project(self, result: object, *, context: object | None = None) -> Iterable[dict[str, object]]:
        if not isinstance(result, dict):
            return
        for output in result.get("data_plane_outputs", []):
            events = list(self._project({"data_plane_outputs": [output]}, context=context))
            rid = getattr(output, "request_id", None)
            tap = self.taps.get(rid) if isinstance(rid, str) else None
            yield from events if tap is None else tap(output, events)

    def project_output(self, output: object, *, context: object | None = None) -> list[dict[str, object]]:
        """Project one output without its request's tap (for plugin requests)."""
        return list(self._project({"data_plane_outputs": [output]}, context=context))

    def _project(self, result: object, *, context: object | None = None) -> Iterable[dict[str, object]]:
        if not isinstance(result, dict):
            return
        ctx = (
            context
            if isinstance(context, DuplexDataPlaneContext)
            else DuplexDataPlaneContext(response_format="pcm16", modalities=("text", "audio"))
        )
        modalities = ctx.modalities
        response_format = ctx.response_format
        speed_val = ctx.speed
        model_turn_id = ctx.active_response_turn_id if ctx.active_response_turn_id is not None else ctx.turn_id

        for output in result.get("data_plane_outputs", []):
            rid = getattr(output, "request_id", None)
            if not isinstance(rid, str) or self.is_terminal(rid):
                continue
            stage_id = int(getattr(output, "stage_id", 0))
            # A Stage-0-only request ends with a decision: the runner keeps its
            # projected Stage 0 output unfinished for the stages after it.
            finished = bool(getattr(output, "finished", False)) or (
                stage_id == 0 and get_duplex_output_decision(output) is not None
            )
            completion = next(iter(getattr(output, "outputs", ()) or ()), None)

            speakable = ""
            if stage_id == 0:
                raw_text = getattr(completion, "text", "") or ""
                flt = self._filters.setdefault(rid, _ReasoningFilter(in_think=self._default_in_think.get(rid, False)))
                if isinstance(raw_text, str) and raw_text:
                    speakable = flt.absorb(raw_text)
                if finished:
                    speakable += flt.finish()

            mm = getattr(output, "multimodal_output", None)
            if not isinstance(mm, Mapping) or ("model_outputs" not in mm and "audio" not in mm):
                mm = getattr(completion, "multimodal_output", None) or {}
            rate = DEFAULT_TOKEN2WAV_CONFIG.sample_rate
            if isinstance(mm, Mapping):
                raw_rate = mm.get("sr", mm.get("sample_rate", mm.get("sample_rate_hz", rate)))
                if isinstance(raw_rate, list | tuple):
                    raw_rate = next((v for v in raw_rate if v is not None), rate)
                if isinstance(raw_rate, int | float) and int(raw_rate) > 0:
                    rate = int(raw_rate)

            encoded = ""
            duration_ms = 0.0
            assistant_audio_pcm: np.ndarray | None = None
            if stage_id >= 1 and isinstance(mm, Mapping) and "audio" in modalities:
                waveform = _extract_waveform(mm)
                if (
                    waveform is not None
                    and waveform.size > 0
                    and not _is_empty_eof_sentinel(waveform, finished=finished)
                ):
                    duration_ms = waveform.size * 1000.0 / rate
                    encoded_audio = self.encode_audio(waveform, rate, response_format, speed_val)
                    if encoded_audio:
                        encoded = encoded_audio
                        assistant_audio_pcm = np.asarray(waveform, dtype=np.float32).reshape(-1)

            is_final_stage = stage_id >= 1 or "audio" not in modalities
            end_of_turn = finished and is_final_stage
            if not speakable and not encoded and not end_of_turn:
                continue

            yield {
                "supported": True,
                "data_plane_request_id": rid,
                "text": speakable,
                "audio_data": encoded,
                "audio_format": response_format,
                "audio_duration_ms": duration_ms if encoded else 0,
                "audio_text_mark": False,
                # Proportional truncation uses played_ms / total_ms when interrupted.
                "text_requires_complete_audio": False,
                "audio_complete": end_of_turn and stage_id >= 1,
                "sample_rate_hz": rate,
                "assistant_audio_pcm": assistant_audio_pcm,
                "end_of_turn": end_of_turn,
                "model_turn_id": model_turn_id,
                "runtime_impl": "duplex_v0",
                "uses_model_runner_scheduler": True,
                "runner_kv_backed": True,
            }


__all__ = ["DuplexV0DataPlane", "THINK_OPEN", "THINK_CLOSE"]
