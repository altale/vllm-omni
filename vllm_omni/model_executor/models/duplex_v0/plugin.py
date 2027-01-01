# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-duplex model plugin for RightNowAI/duplex-v0 on top of Step-Audio R1.1."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pybase64 as base64
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexOutputAction,
    DuplexOutputDecision,
    DuplexStagePort,
)
from vllm_omni.engine.duplex.history import unanswered_turn_start
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexDataPlaneContext,
    DuplexModelPlugin,
    DuplexModelSessionState,
    DuplexRuntimeConfigError,
    EncodeAudio,
    PcmAppendBuffer,
    PcmAppendReservation,
)
from vllm_omni.model_executor.models.duplex_v0.data_plane import DuplexV0DataPlane
from vllm_omni.model_executor.models.duplex_v0.prompts import (
    DEFAULT_REPLY_PREFIX,
    JUDGE_PROMPTS,
    STEP_AUDIO_SPEECH_STOP_TOKEN_IDS,
    build_spoken_prompt,
    build_think_prompt,
)
from vllm_omni.model_executor.models.duplex_v0.runtime import (
    DuplexV0ControllerBackend,
    DuplexV0ControllerProvider,
)
from vllm_omni.model_executor.models.duplex_v0.session import DuplexV0Session
from vllm_omni.model_executor.models.duplex_v0.turn_taking import DuplexV0TurnTaking, TurnTakingConfig
from vllm_omni.model_executor.models.duplex_v0.turns import (
    TurnContext,
    question_audio,
    unanswered_user_item_ids,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

logger = init_logger(__name__)

STEP_AUDIO_INPUT_SAMPLE_RATE_HZ = 16_000
STEP_AUDIO_MAX_BUFFER_BYTES = STEP_AUDIO_INPUT_SAMPLE_RATE_HZ * 4 * 60  # 60 s float32
DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise voice assistant."


class _Reservation(PcmAppendReservation):
    def __init__(
        self,
        *,
        operation_id: str,
        payload: dict[str, object] | None,
        byte_count: int,
        rollback: Callable[[], None],
    ) -> None:
        self.operation_id = operation_id
        self.payload = payload
        self._byte_count = byte_count
        self._rollback = rollback
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return self._byte_count

    def commit(self) -> None:
        self._active = False

    def rollback(self) -> None:
        if self._active:
            self._active = False
            self._rollback()


class DuplexV0PcmBuffer(PcmAppendBuffer):
    """Turn-buffered 16 kHz float32 PCM accumulator supporting prepend."""

    def __init__(self, *, max_bytes: int = STEP_AUDIO_MAX_BUFFER_BYTES) -> None:
        self._buf = bytearray()
        self._max_bytes = max(4, int(max_bytes))

    @property
    def buffer(self) -> bytearray:
        return self._buf

    @property
    def pending_byte_count(self) -> int:
        return len(self._buf)

    def has_pending(self) -> bool:
        return bool(self._buf)

    def has_reserved(self) -> bool:
        return False

    def clear_force_listen(self) -> None:
        return None

    def clear(self) -> None:
        self._buf.clear()

    def prepare_append(
        self, payload: Mapping[str, object], *, operation_id: str, chunk_period_ms: int, allow_emit: bool = True
    ) -> PcmAppendReservation | None:
        del chunk_period_ms, allow_emit
        if payload.get("video_frames"):
            raise ValueError("Step-Audio R1.1 duplex does not support video_frames")
        audio = payload.get("audio")
        if audio is None or audio == "" or audio == b"":
            return None
        raw = base64.b64decode(audio, validate=True) if isinstance(audio, str) else bytes(audio)
        fmt = str(payload.get("format") or "pcm_f32le").lower()
        if fmt in {"pcm16", "pcm_s16le", "s16le"}:
            if len(raw) % 2:
                raise ValueError("pcm16 audio must have even byte length")
            raw = (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).astype("<f4").tobytes()
        elif fmt != "pcm_f32le":
            raise ValueError(f"Unsupported Step-Audio PCM format: {fmt!r}")
        elif len(raw) % 4:
            raise ValueError("pcm_f32le audio must have 4-byte aligned length")
        if not raw:
            return None

        prior = bytes(self._buf)
        self._buf.extend(raw)
        if len(self._buf) > self._max_bytes:
            del self._buf[: len(self._buf) - self._max_bytes]

        def _rollback() -> None:
            self._buf[:] = prior

        return _Reservation(operation_id=operation_id, payload=None, byte_count=len(raw), rollback=_rollback)

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        del chunk_period_ms
        if not self._buf:
            return None
        raw = bytes(self._buf)
        self._buf.clear()
        return self._wrap(raw)

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> PcmAppendReservation | None:
        del chunk_period_ms
        if not self._buf:
            return None
        prior = bytes(self._buf)
        self._buf.clear()

        def _rollback() -> None:
            self._buf[:] = prior

        return _Reservation(
            operation_id=operation_id, payload=self._wrap(prior), byte_count=len(prior), rollback=_rollback
        )

    def prepend(self, raw_pcm: bytes) -> int:
        if not raw_pcm:
            return 0
        before = len(self._buf)
        combined = bytearray(raw_pcm)
        combined.extend(self._buf)
        if len(combined) > self._max_bytes:
            del combined[: len(combined) - self._max_bytes]
        self._buf = combined
        return len(self._buf) - before

    @staticmethod
    def _wrap(raw: bytes) -> dict[str, object]:
        return {
            "type": "audio",
            "audio": base64.b64encode(raw).decode("ascii"),
            "format": "pcm_f32le",
            "sample_rate_hz": STEP_AUDIO_INPUT_SAMPLE_RATE_HZ,
            "is_speech": True,
        }


@dataclass
class DuplexV0PluginSessionState(DefaultDuplexModelSessionState):
    """Per-session state for ``DuplexV0Plugin``."""

    audio_buffer: DuplexV0PcmBuffer = field(default_factory=DuplexV0PcmBuffer)
    audio_history: list[tuple[tuple[object, ...], dict[str, object]]] = field(default_factory=list)
    #: The turn policy and what acts on it; created with the session's runner.
    extension: DuplexV0Session | None = None


@dataclass(frozen=True, slots=True)
class DuplexV0Options:
    """Server-owned options configured via ``duplex_session.model_custom_options``."""

    endpointing: Literal["controller", "judge", "vad", "manual"] = "judge"
    controller_model_path: str | None = None
    encoder_path: str | None = None
    controller_path: str | None = None
    encoder_config_path: str | None = None
    controller_config_path: str | None = None
    controller_device: str = "cpu"
    reply_prefix: str = DEFAULT_REPLY_PREFIX
    think_first: bool = True
    think_max_tokens: int = 2048
    lead_in: bool = True
    lead_in_after_ms: int = 1200
    lead_in_max_tokens: int = 300
    judge_prompt: str = "v1"
    judge_timeout_ms: int = 1600
    judge_request_timeout_s: float = 2.0
    false_start_ms: int = 2000
    keep_interrupted: bool = False
    max_history_turns: int = 4
    vad_db: float = -45.0
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    max_tokens: int = 2048

    @classmethod
    def from_custom_options(cls, raw: Mapping[str, object]) -> DuplexV0Options:
        defaults = cls()
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise DuplexRuntimeConfigError(f"Unknown duplex-v0 option(s): {', '.join(unknown)}")
        parsed: dict[str, Any] = {}
        for f in fields(cls):
            default = getattr(defaults, f.name)
            val = raw.get(f.name, default)
            if isinstance(default, bool):
                if not isinstance(val, bool):
                    raise DuplexRuntimeConfigError(f"{f.name} must be a boolean")
            elif isinstance(default, int):
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise DuplexRuntimeConfigError(f"{f.name} must be a non-negative integer")
            elif isinstance(default, float):
                if isinstance(val, bool) or not isinstance(val, int | float) or not np.isfinite(float(val)):
                    raise DuplexRuntimeConfigError(f"{f.name} must be a finite number")
                val = float(val)
                if f.name != "vad_db" and val < 0.0:
                    raise DuplexRuntimeConfigError(f"{f.name} must be a non-negative number")
            elif default is None:
                if val is not None and (not isinstance(val, str) or not val.strip()):
                    raise DuplexRuntimeConfigError(f"{f.name} must be a non-empty string or null")
            elif not isinstance(val, str):
                raise DuplexRuntimeConfigError(f"{f.name} must be a string")
            parsed[f.name] = val
        if parsed["judge_request_timeout_s"] <= 0.0:
            raise DuplexRuntimeConfigError("judge_request_timeout_s must be greater than 0")
        if parsed["endpointing"] not in ("controller", "judge", "vad", "manual"):
            raise DuplexRuntimeConfigError(f"Invalid endpointing mode: {parsed['endpointing']!r}")
        if parsed["judge_prompt"] not in JUDGE_PROMPTS:
            raise DuplexRuntimeConfigError(
                f"Invalid judge_prompt {parsed['judge_prompt']!r}; expected one of {sorted(JUDGE_PROMPTS)}"
            )
        return cls(**parsed)


def _drop_deleted_audio(state: DuplexV0PluginSessionState, conversation: object) -> None:
    """Keep PCM only while every user message it is bound to is still in the conversation.

    A merged turn's PCM has no per-message provenance to split, so once any of
    its messages is deleted the PCM goes rather than replaying deleted audio.
    """
    history = conversation if isinstance(conversation, Sequence) else ()
    live = {id(m.get("content")) for m in history if isinstance(m, Mapping) and m.get("role") == "user"}
    state.audio_history = [(k, v) for k, v in state.audio_history if all(id(x) in live for x in k)]


def _cap_audio_turns(
    messages: list[dict[str, object]], audios: list[tuple[object, int]], *, max_audios: int
) -> tuple[list[dict[str, object]], list[tuple[object, int]]]:
    """Drop the oldest messages until at most ``max_audios`` audio clips remain.

    The window counts messages, so user turns left without an answer (a failed or
    cancelled reply) could otherwise push the clip count past the deploy's
    ``limit_mm_per_prompt.audio`` and make every later Stage-0 request fail.
    """
    while len(audios) > max_audios:
        first = next(i for i, m in enumerate(messages) if m.get("content") == [{"type": "audio"}])
        messages = messages[first + 1 :]
        audios = audios[1:]
        while messages and messages[0].get("role") != "user":
            messages = messages[1:]
    return messages, audios


class DuplexV0Plugin(DuplexModelPlugin):
    """Full-duplex plugin for ``RightNowAI/duplex-v0`` (base model: Step-Audio R1.1)."""

    plugin_id = "duplex_v0"
    projects_intermediate_outputs = True
    INPUT_SAMPLE_RATE_HZ = STEP_AUDIO_INPUT_SAMPLE_RATE_HZ
    DEFAULT_SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

    def __init__(
        self,
        encode_audio: EncodeAudio,
        *,
        controller_backend: DuplexV0ControllerBackend | None = None,
    ) -> None:
        self.data_plane = DuplexV0DataPlane(encode_audio)
        self._options = DuplexV0Options()
        self._controller_backend = controller_backend
        self._controller_provider: DuplexV0ControllerProvider | None = None

    @property
    def options(self) -> DuplexV0Options:
        return self._options

    @staticmethod
    def decode_pcm_f32(payload: Mapping[str, object]) -> np.ndarray:
        audio_b64 = payload.get("audio")
        if not isinstance(audio_b64, str) or not audio_b64:
            raise DuplexRuntimeConfigError("Audio payload must carry non-empty base64 PCM")
        audio = np.frombuffer(base64.b64decode(audio_b64, validate=True), dtype="<f4").copy()
        if audio.size == 0 or not np.isfinite(audio).all():
            raise DuplexRuntimeConfigError("Audio must contain finite PCM samples")
        return audio

    def prewarms_downstream_stages(self, request_id: str) -> bool:
        return not self.data_plane.ends_at_stage0(request_id)

    def configure_server(self, runtime_config: DuplexSessionRuntimeConfig) -> None:
        self._options = DuplexV0Options.from_custom_options(runtime_config.model_custom_options)
        if self._options.endpointing in ("controller", "judge"):
            # Load once at server start, as upstream does, not inside a session open.
            self._get_controller_backend()

    def _get_controller_backend(self) -> DuplexV0ControllerBackend | None:
        if self._controller_backend is not None:
            return self._controller_backend
        opts = self._options
        has_paths = any((opts.controller_model_path, opts.encoder_path, opts.controller_path))
        if not has_paths and opts.endpointing != "controller":
            return None
        try:
            if self._controller_provider is None:
                self._controller_provider = DuplexV0ControllerProvider(
                    model_path=opts.controller_model_path,
                    encoder_path=opts.encoder_path,
                    controller_path=opts.controller_path,
                    encoder_config_path=opts.encoder_config_path,
                    controller_config_path=opts.controller_config_path,
                    device=opts.controller_device,
                )
            self._controller_backend = self._controller_provider.get()
            return self._controller_backend
        except Exception as exc:
            if opts.endpointing == "controller":
                raise DuplexRuntimeConfigError(f"Failed to load RightNowAI/duplex-v0 controller: {exc}") from exc
            logger.warning("duplex-v0 controller unavailable (%s); falling back to energy interruption", exc)
            return None

    def capabilities(self, *, max_sessions: int = 1) -> DuplexCapabilities:
        del max_sessions
        return DuplexCapabilities(
            supports_model_native_turn_policy=False,
            supports_external_turn_signal=True,
            supports_client_commit=True,
            supports_barge_in=True,
            supports_playback_ack=True,
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=True,
            supports_rollback_to_checkpoint=False,
            supports_turn_commit_only=True,
            supports_model_internal_state=False,
            supports_stage_resumption=False,
            supports_core_resumable_request=False,
            supports_stage_connector_handoff=False,
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=False,
            supports_multi_session_same_replica=False,
            supports_session_lease=True,
            supports_session_resume=False,
            session_admission_mode="engine_managed",
            supports_audio_truncate=True,
            supports_text_only_turn=True,
            supports_chat_completions=False,
            supports_concurrent_turn_requests=False,
            chunk_period_ms=80,
            adapter_patterns=["turn_commit"],
            signal_sources=["client_event", "server_policy"],
            stage_handoff_transport="scheduler_data_plane",
        )

    def create_session_state(self) -> DuplexV0PluginSessionState:
        return DuplexV0PluginSessionState()

    def _build_runtime_config(self, session_config: DuplexSessionConfig) -> dict[str, object]:
        opts = self._options
        if opts.endpointing in ("judge", "controller") and session_config.extra_body.get("realtime_turn_detection"):
            raise DuplexRuntimeConfigError(
                f"endpointing={opts.endpointing!r} ends turns itself: set turn_detection to null, "
                "or serve with endpointing='vad'",
                code="unsupported_turn_detection",
            )
        if session_config.extra_body.get("auto_response"):
            # It tells the session that the model answers without commits, so no turn would ever be committed.
            raise DuplexRuntimeConfigError(
                "duplex-v0 answers committed turns: set auto_response to false", code="unsupported_auto_response"
            )
        return {
            "instructions": (session_config.instructions or "").strip() or DEFAULT_SYSTEM_PROMPT,
            "temperature": session_config.temperature if session_config.temperature is not None else opts.temperature,
            "max_tokens": session_config.max_tokens or opts.max_tokens,
            "response_format": session_config.response_format or "pcm16",
        }

    async def prepare_runtime_config(
        self,
        session_config: DuplexSessionConfig,
        *,
        model_config: ModelConfig | None = None,
    ) -> dict[str, object]:
        del model_config
        return self._build_runtime_config(session_config)

    def runtime_config_for_update(
        self,
        session_config: DuplexSessionConfig,
        current_runtime_config: Mapping[str, object],
        *,
        model_config: ModelConfig | None = None,
    ) -> dict[str, object]:
        del current_runtime_config, model_config
        return self._build_runtime_config(session_config)

    def configure_sampling_params(self, defaults: list[Any], runtime_config: Mapping[str, object]) -> list[Any]:
        params = copy.deepcopy(defaults)
        for value in params:
            if value is not None:
                value.output_kind = RequestOutputKind.DELTA
        if params and params[0] is not None:
            p0 = params[0]
            if runtime_config.get("temperature") is not None:
                p0.temperature = float(runtime_config["temperature"])  # type: ignore[arg-type]
            if isinstance(runtime_config.get("max_tokens"), int):
                p0.max_tokens = runtime_config["max_tokens"]
            if hasattr(p0, "top_p"):
                p0.top_p = self._options.top_p
            if hasattr(p0, "repetition_penalty"):
                p0.repetition_penalty = self._options.repetition_penalty
            if hasattr(p0, "skip_special_tokens"):
                p0.skip_special_tokens = False
            if hasattr(p0, "stop_token_ids"):
                p0.stop_token_ids = list(STEP_AUDIO_SPEECH_STOP_TOKEN_IDS)
        return params

    def on_history_item_deleted(self, *, state: DuplexModelSessionState, item_id: str) -> int:
        """Cut a deleted commit out of the committed audio still awaiting a response.

        Each merged commit is a ``committed_audio_segments`` entry, so the PCM of
        the remaining commits stays. Without that provenance the whole payload goes.
        """
        assert isinstance(state, DuplexV0PluginSessionState)
        payload = state.mergeable_committed_audio()
        if payload is None:
            return 0
        segments = payload.get("committed_audio_segments")
        if not isinstance(segments, list):
            return state.clear_committed_audio() if payload.get("realtime_item_id") == item_id else 0
        if not any(isinstance(seg, Mapping) and seg.get("item_id") == item_id for seg in segments):
            return 0
        try:
            raw = base64.b64decode(str(payload.get("audio") or ""), validate=True)
        except ValueError:
            return state.clear_committed_audio()
        kept_audio, kept_segments, offset = bytearray(), [], 0
        for seg in segments:
            size = seg.get("byte_count") if isinstance(seg, Mapping) else None
            if not isinstance(size, int) or size <= 0 or offset + size > len(raw):
                return state.clear_committed_audio()
            if seg.get("item_id") != item_id:
                kept_audio.extend(raw[offset : offset + size])
                kept_segments.append(dict(seg))
            offset += size
        if not kept_segments:
            return state.clear_committed_audio()
        # Keep the dictionary: a queued append compares it by identity before clearing.
        payload["audio"] = base64.b64encode(bytes(kept_audio)).decode("ascii")
        payload["committed_audio_segments"] = kept_segments
        payload["realtime_item_id"] = kept_segments[-1]["item_id"]
        old_bytes = state.committed_audio_reserved_bytes
        state.committed_audio_reserved_bytes = min(old_bytes, len(kept_audio))
        return old_bytes - state.committed_audio_reserved_bytes

    def _bind_audio_history(
        self, config: Mapping[str, object], *, state: DuplexV0PluginSessionState, payload: Mapping[str, object]
    ) -> bool:
        raw_hist = config.get("conversation", [])
        history = raw_hist if isinstance(raw_hist, Sequence) else []
        if not payload.get("audio"):
            return False
        pending = tuple(
            m["content"]
            for m in history[unanswered_turn_start(history) :]
            if isinstance(m, Mapping)
            and m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(isinstance(p, Mapping) and p.get("type") == "audio_url" for p in m["content"])
        )
        # An item already bound keeps its own audio: a turn cancelled before it was
        # answered stays unanswered, but its audio is not in this payload.
        bound = {id(x) for k, _ in state.audio_history for x in k}
        pending = tuple(c for c in pending if id(c) not in bound)
        if not pending:
            return False
        state.audio_history.append((pending, dict(payload)))
        return True

    def prepare_prompt_config(
        self,
        config: dict[str, object],
        *,
        state: DuplexModelSessionState,
        payload: dict[str, object],
    ) -> dict[str, object]:
        assert isinstance(state, DuplexV0PluginSessionState)
        _drop_deleted_audio(state, config.get("conversation", []))
        current_in_history = self._bind_audio_history(config, state=state, payload=payload)
        raw_hist = config.get("conversation", [])
        history = list(raw_hist) if isinstance(raw_hist, Sequence) else []
        window = max(0, unanswered_turn_start(history) - 2 * self._options.max_history_turns)
        history = history[window:]
        item_ids = list(cast("Sequence[object]", config.get("conversation_item_ids", ())))

        messages: list[dict[str, object]] = []
        audios: list[tuple[object, int]] = []
        # The binding behind each clip in ``audios`` (None for the unbound current turn).
        audio_bindings: list[tuple[tuple[object, ...], dict[str, object]] | None] = []
        seen: set[int] = set()
        for msg in history:
            if not isinstance(msg, Mapping):
                continue
            role, content = msg.get("role"), msg.get("content")
            if (
                role == "user"
                and isinstance(content, list)
                and any(isinstance(p, Mapping) and p.get("type") == "audio_url" for p in content)
            ):
                binding = next((e for e in state.audio_history if any(k is content for k in e[0])), None)
                if binding is not None and id(binding[0]) not in seen:
                    seen.add(id(binding[0]))
                    audios.append((self.decode_pcm_f32(binding[1]), STEP_AUDIO_INPUT_SAMPLE_RATE_HZ))
                    audio_bindings.append(binding)
                    messages.append({"role": "user", "content": [{"type": "audio"}]})
                other_text = [p for p in content if isinstance(p, Mapping) and p.get("type") == "text"]
                if other_text:
                    messages.append({"role": "user", "content": other_text})
                continue
            messages.append({"role": role, "content": content})

        if payload.get("audio") and not current_in_history:
            audios.append((self.decode_pcm_f32(payload), STEP_AUDIO_INPUT_SAMPLE_RATE_HZ))
            audio_bindings.append(None)
            messages.append({"role": "user", "content": [{"type": "audio"}]})
        messages, audios = _cap_audio_turns(messages, audios, max_audios=self._options.max_history_turns + 1)
        # The window of answered turns only slides forward, so PCM before it is
        # never read again (upstream trims its history). The audio cap is not
        # applied here: unanswered audio this prompt drops can still be deleted
        # or taken back, which would let older turns into the next prompt.
        kept = {id(b) for b in audio_bindings if b is not None}
        state.audio_history = [b for b in state.audio_history if id(b) in kept]
        return {
            **config,
            "_step_audio_messages": messages,
            "_step_audio_audios": audios,
            "_duplex_v0_state": state,
            "_duplex_v0_turn_items": unanswered_user_item_ids(
                cast("Sequence[object]", config.get("conversation", ())), item_ids
            ),
            "_duplex_v0_read_items": frozenset(item for item in item_ids[window:] if isinstance(item, str)),
        }

    def resolve_turn(
        self,
        prepared: Mapping[str, object],
        *,
        runtime_config: Mapping[str, object],
        payload: Mapping[str, object],
    ) -> tuple[str, list[dict[str, object]], list[tuple[object, int]]]:
        """Return the system prompt, messages and audio clips ``prepare_prompt_config`` resolved."""
        system_prompt = str(runtime_config.get("instructions") or prepared.get("instructions") or DEFAULT_SYSTEM_PROMPT)
        raw_msgs = prepared.get("_step_audio_messages")
        raw_auds = prepared.get("_step_audio_audios")
        messages = list(raw_msgs) if isinstance(raw_msgs, Sequence) else []
        audios = list(raw_auds) if isinstance(raw_auds, Sequence) else []
        if not messages and payload.get("audio"):
            audios.append((self.decode_pcm_f32(payload), STEP_AUDIO_INPUT_SAMPLE_RATE_HZ))
            messages.append({"role": "user", "content": [{"type": "audio"}]})
        return system_prompt, messages, audios

    def build_reply_prompt(
        self,
        request_id: str,
        *,
        system_prompt: str,
        messages: list[dict[str, object]],
        audios: list[tuple[object, int]],
        wants_audio: bool,
    ) -> dict[str, object]:
        """Build a direct (non Think-First) reply prompt and open its data-plane stream."""
        prompt = build_spoken_prompt(
            messages,
            audios=audios,
            system_prompt=system_prompt,
            reply_prefix=self._options.reply_prefix if wants_audio else "",
        )
        if not wants_audio:
            prompt["additional_information"] = {"skip_token2wav": [True]}
            self.data_plane.stream(request_id).stage0_only = True
        self.data_plane.begin_request(
            request_id, starts_in_think=wants_audio and self._options.reply_prefix.startswith("<think>")
        )
        return prompt

    # ------------------------------------------------------------------ #
    # Turn policy                                                        #
    # ------------------------------------------------------------------ #

    def create_session_extension(self, runner: DuplexSessionRunner) -> DuplexV0Session:
        opts = self._options
        backend = self._get_controller_backend() if opts.endpointing in ("controller", "judge") else None
        config = TurnTakingConfig(mode=opts.endpointing, vad_db=opts.vad_db, judge_timeout_ms=opts.judge_timeout_ms)
        session = DuplexV0Session(
            runner,
            options=opts,
            data_plane=self.data_plane,
            turn_taking=DuplexV0TurnTaking(backend=backend, config=config),
        )
        assert isinstance(runner.model_state, DuplexV0PluginSessionState)
        runner.model_state.extension = session
        return session

    async def step_control_plane_audio(
        self,
        state: DuplexModelSessionState,
        stage_port: DuplexStagePort,
        event: dict[str, object],
        *,
        assistant_playing: bool,
        session: object,
    ) -> Mapping[str, object] | None:
        """Score the caller's audio in 80 ms frames and decide the turn (see ``turns.py``)."""
        del stage_port, session
        assert isinstance(state, DuplexV0PluginSessionState) and state.extension is not None
        return await state.extension.on_audio(event, assistant_playing=assistant_playing)

    def commit_append_plan(self, request_id: str) -> None:
        self.data_plane.submitted(request_id)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: object,
        session_config: Mapping[str, object],
        runtime_config: Mapping[str, object],
        seq: int,
        turn_seq: int,
        payload: Mapping[str, object],
        final: bool,
        sampling_params: object | None = None,
    ) -> DuplexAppendPlan:
        del seq, turn_seq, final
        system_prompt, messages, audios = self.resolve_turn(
            session_config, runtime_config=runtime_config, payload=payload
        )
        if not messages:
            raise DuplexRuntimeConfigError("Step-Audio R1.1 generation requires committed audio or history")
        modalities = session_config.get("modalities", ("text", "audio"))
        wants_audio = isinstance(modalities, Sequence) and "audio" in modalities
        think = wants_audio and self._options.think_first
        state = session_config.get("_duplex_v0_state")
        if not isinstance(state, DuplexV0PluginSessionState) or state.extension is None:
            raise DuplexRuntimeConfigError("duplex-v0 prompt config lost its session state")
        turns = state.extension.turns
        context = TurnContext(
            system_prompt=system_prompt,
            messages=messages,
            audios=audios,
            sampling=sampling_params,
            projection=DuplexDataPlaneContext(
                response_format=str(session_config.get("response_format") or "wav"),
                speed=cast("float | None", session_config.get("speed")),
                modalities=tuple(str(m) for m in modalities) if isinstance(modalities, Sequence) else (),
            ),
        )
        if think:
            # Phase 1 reasons on Stage 0 only; its DIRECT_RESPONSE decision ends it there.
            self.data_plane.stream(request_id).stage0_only = True
            self.data_plane.begin_request(request_id, starts_in_think=True)
            prompt = build_think_prompt(messages, audios=audios, system_prompt=system_prompt)
            plan_sampling = turns.think_sampling(sampling_params)
        else:
            prompt = self.build_reply_prompt(
                request_id, system_prompt=system_prompt, messages=messages, audios=audios, wants_audio=wants_audio
            )
            plan_sampling = None
        actions = turns.start_turn(
            request_id,
            epoch=int(getattr(fence, "epoch", 0)),
            user_item_ids=cast("tuple[str, ...]", session_config.get("_duplex_v0_turn_items", ())),
            read_items=cast("frozenset[str]", session_config.get("_duplex_v0_read_items", frozenset())),
            question=question_audio(payload),
            context=context,
            think=think,
        )
        self.data_plane.stream(request_id).on_submitted = partial(state.extension.on_submitted, request_id, actions)
        return DuplexAppendPlan(prompt=prompt, sampling_params=plan_sampling)

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        """A Stage-0-only request (Think-First Phase 1, a text-only answer) ends at Stage 0."""
        del final_stage_id, segment_token_ids, segment_output_metadata, streaming_context
        request_id = getattr(output, "request_id", None)
        if stage_id == 0 and segment_finished and self.data_plane.ends_at_stage0(request_id):
            return DuplexOutputDecision(DuplexOutputAction.DIRECT_RESPONSE)
        return None


__all__ = [
    "DuplexV0Options",
    "DuplexV0PcmBuffer",
    "DuplexV0Plugin",
    "DuplexV0PluginSessionState",
]
