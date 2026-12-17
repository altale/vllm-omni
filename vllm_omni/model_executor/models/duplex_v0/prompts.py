# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prompt builders and parsers for Step-Audio R1.1 full-duplex orchestration.

Matches ``vllm_omni/transformers_utils/chat_templates/step_audio2.jinja`` and
upstream ``RightNowAI/duplex-v0`` (``serving/judge.py``, ``serving/server.py``,
``serving/baseline_client.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import regex as re

THINK_OPEN = "<think>\n"
THINK_CLOSE = "</think>"
EMPTY_THOUGHT = "<think>\n\n</think>\n"
DEFAULT_REPLY_PREFIX = "<tts_start>"

# Step-Audio R1.1 / Step-Audio2 control token IDs.
STEP_AUDIO_EOT_TOKEN_ID = 151665
STEP_AUDIO_TTS_END_TOKEN_ID = 151694
STEP_AUDIO_SPEECH_STOP_TOKEN_IDS: tuple[int, ...] = (STEP_AUDIO_EOT_TOKEN_ID, STEP_AUDIO_TTS_END_TOKEN_ID)
STEP_AUDIO_TEXT_STOP_TOKEN_IDS: tuple[int, ...] = (STEP_AUDIO_EOT_TOKEN_ID,)

# Interleaved speech tokens & tags emitted inside Stage-0 content on Step-Audio R1.1.
SPEECH_MARKUP_RE = re.compile(r"<audio_\d+>|<tts_(?:start|end|pad)>")

# Verbatim upstream RightNowAI/duplex-v0 (serving/judge.py) endpointing prompts.
JUDGE_PROMPTS: dict[str, str] = {
    "v1": (
        "You are listening to one side of a phone call. The caller has just gone quiet. Decide whether the caller has "
        "finished what they wanted to say and is now waiting for a reply, or has only paused and will go on speaking. "
        "Answer with one word: yes if the caller has finished, no if the caller will go on."
    ),
    "v2": (
        "You are the listener on a phone call. The caller has just gone quiet for a moment. Should you start "
        "replying now? Answer no if the caller's last words stop in the middle of a sentence (for example they end "
        "on a word like and, but, to, the, my, on, or a half-said phrase), or if the caller is still setting out "
        "information and has not yet asked their question or made their request. Answer yes only if the caller has "
        "finished a question, a request, or a remark that calls for your reply. Answer with one word: yes or no."
    ),
}

# Verbatim upstream RightNowAI/duplex-v0 (serving/server.py) lead-in instruction.
LEAD_IN_SYSTEM_PROMPT = (
    "The caller has just finished speaking and you need a moment to think before you answer. Say one short sentence "
    "telling them you are working it out, and mention what they asked about. Do not give the answer or any part of it."
)


def render_step_audio_prompt(
    messages: Sequence[Mapping[str, object]],
    *,
    assistant_prefix: str = "",
) -> str:
    """Render Step-Audio2 / R1.1 ChatML matching ``step_audio2.jinja`` with an open assistant prefix."""
    chunks: list[str] = []
    for message in messages:
        raw_role = str(message.get("role", ""))
        role = "human" if raw_role == "user" else raw_role
        chunks.append(f"<|BOT|>{role}\n")
        content = message.get("content")
        if content is not None:
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list | tuple):
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    part_type = part.get("type")
                    if part_type == "text":
                        chunks.append(str(part.get("text", "")))
                    elif part_type in ("audio", "audio_url", "input_audio"):
                        chunks.append("<audio_patch>")
                    else:
                        raise ValueError(f"Unsupported Step-Audio2 content type: {part_type!r}")
            chunks.append("<|EOT|>")
    chunks.append("<|BOT|>assistant\n")
    if assistant_prefix:
        chunks.append(assistant_prefix)
    return "".join(chunks)


def build_judge_prompt(
    audio_f32: np.ndarray,
    *,
    sample_rate_hz: int = 16_000,
    prompt_version: str = "v2",
) -> dict[str, object]:
    """Build a Stage-0-only audio endpoint judge prompt (1-token yes/no answer past empty ``<think>``)."""
    system_text = JUDGE_PROMPTS.get(prompt_version)
    if system_text is None:
        raise ValueError(f"Unknown judge_prompt {prompt_version!r}; expected one of {sorted(JUDGE_PROMPTS)}")
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": [{"type": "audio"}]},
    ]
    return {
        "prompt": render_step_audio_prompt(messages, assistant_prefix=EMPTY_THOUGHT),
        "multi_modal_data": {"audio": [(audio_f32, sample_rate_hz)]},
        "additional_information": {"skip_token2wav": [True]},
    }


def parse_judge_verdict(text: str) -> bool | None:
    """Parse yes/no endpoint verdict (``True`` = finished, ``False`` = incomplete, ``None`` = fail-open)."""
    word = text.strip().lower()
    if word.startswith("yes"):
        return True
    if word.startswith("no"):
        return False
    return None


def build_think_prompt(
    messages: Sequence[Mapping[str, object]],
    *,
    audios: Sequence[tuple[object, int]],
    system_prompt: str = "",
) -> dict[str, object]:
    """Build Stage-0-only Think-First Phase 1 prompt opened with ``<think>\\n``."""
    full_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(messages)
    payload: dict[str, object] = {
        "prompt": render_step_audio_prompt(full_messages, assistant_prefix=THINK_OPEN),
        "additional_information": {"skip_token2wav": [True]},
    }
    if audios:
        payload["multi_modal_data"] = {"audio": list(audios)}
    return payload


def build_spoken_prompt(
    messages: Sequence[Mapping[str, object]],
    *,
    audios: Sequence[tuple[object, int]],
    system_prompt: str = "",
    thought: str | None = None,
    reply_prefix: str = DEFAULT_REPLY_PREFIX,
) -> dict[str, object]:
    """Build Stage 0->1 spoken reply prompt, optionally carrying Think-First reasoning."""
    full_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(messages)
    if thought is not None:
        cleaned_thought = thought.replace(THINK_CLOSE, "").strip()
        assistant_prefix = f"{THINK_OPEN}{cleaned_thought}{THINK_CLOSE}\n{reply_prefix}"
    else:
        assistant_prefix = reply_prefix
    payload: dict[str, object] = {
        "prompt": render_step_audio_prompt(full_messages, assistant_prefix=assistant_prefix),
    }
    if audios:
        payload["multi_modal_data"] = {"audio": list(audios)}
    return payload


def build_lead_in_prompt(
    messages: Sequence[Mapping[str, object]],
    *,
    audios: Sequence[tuple[object, int]],
    reply_prefix: str = DEFAULT_REPLY_PREFIX,
) -> dict[str, object]:
    """Build Stage 0->1 lead-in filler prompt run while Think-First is still reasoning."""
    full_messages = [{"role": "system", "content": LEAD_IN_SYSTEM_PROMPT}, *messages]
    payload: dict[str, object] = {
        "prompt": render_step_audio_prompt(full_messages, assistant_prefix=reply_prefix),
    }
    if audios:
        payload["multi_modal_data"] = {"audio": list(audios)}
    return payload


def strip_speech_markup(text: str) -> str:
    """Remove ``<audio_N>`` and ``<tts_start/end/pad>`` markers from Stage-0 text."""
    return SPEECH_MARKUP_RE.sub("", text)
