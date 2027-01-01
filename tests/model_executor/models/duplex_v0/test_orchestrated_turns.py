# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""duplex_v0 on the real orchestrator loop and output processors: only the engine cores are scripted."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import pybase64 as base64
import pytest
import torch
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast
from vllm import SamplingParams
from vllm.v1.engine import FinishReason

from tests.engine.test_orchestrator import FakeStageClient, _build_stage_pools
from tests.helpers.stage_metadata import stage_metadata_for_client
from tests.model_executor.models.duplex_v0.helpers import (
    ScriptedControllerBackend,
    done_status,
    silent,
    types,
    voiced,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.duplex.commands import AckPlayback, AppendAudio, BargeIn
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexSessionCommandMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.messages import ShutdownRequestMessage
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.model_executor.models.duplex_v0 import FRAME_SAMPLES
from vllm_omni.model_executor.models.duplex_v0.plugin import DuplexV0Plugin
from vllm_omni.outputs.output_modality import OutputModality
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "duplex-v0-orchestrated"
# The deploy profile, with a lead-in that does not wait and a judge that is never late.
DEFAULTS = {"endpointing": "judge", "think_first": True, "lead_in": True, "judge_request_timeout_s": 30.0}


def _tokenizer() -> PreTrainedTokenizerFast:
    """One token per printable ASCII character: the id is its code."""
    core = Tokenizer(models.WordLevel({chr(i): i for i in range(32, 127)} | {"[UNK]": 0}, unk_token="[UNK]"))
    core.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]")


class ScriptedCore(FakeStageClient):
    """An engine core that returns what the test scripts, and blocks between outputs as the real one does."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.custom_process_input_func = None
        self.default_sampling_params = SamplingParams(max_tokens=2048, detokenize=self.final_output_type != "audio")
        self.outputs: asyncio.Queue[OmniEngineCoreOutputs] = asyncio.Queue()

    async def get_output_async(self) -> OmniEngineCoreOutputs:
        return await self.outputs.get()

    @property
    def request_ids(self) -> list[str]:
        return [call[0].request_id for call in self.add_request_calls]


class Conversation:
    def __init__(self, orchestrator: DuplexOrchestrator, cores: list[ScriptedCore], buffer: DuplexOutputBuffer) -> None:
        self.orchestrator = orchestrator
        self.cores = cores
        self.buffer = buffer
        self.events: list[dict[str, Any]] = []

    @property
    def session(self) -> Any:
        return self.orchestrator.session_manager.get(SESSION_ID)

    async def command(self, command: object) -> None:
        await self.orchestrator.request_async_queue.put(
            DuplexSessionCommandMessage(session_id=SESSION_ID, command=command)
        )

    async def say(self, samples: np.ndarray) -> None:
        for frame in np.split(samples, len(samples) // FRAME_SAMPLES):
            audio = np.asarray(frame, dtype="<f4").tobytes()
            await self.command(AppendAudio(audio=audio, format="pcm_f32le", sample_rate_hz=16_000))

    async def until(self, ready: Callable[[], Any], what: str) -> Any:
        deadline = asyncio.get_running_loop().time() + 10
        while True:
            while self.buffer.pending_events:
                self.events.append(dict((await self.buffer.get()).to_realtime()))
            if result := ready():
                return result
            assert asyncio.get_running_loop().time() < deadline, f"timed out: {what}, saw {types(self.events)}"
            await asyncio.sleep(0.002)

    async def request(self, role: str, *, nth: int = 1) -> str:
        """The id of the ``nth`` Stage 0 request with this role."""
        found = lambda: [r for r in self.cores[0].request_ids if f".r.{role}" in r][nth - 1 :]  # noqa: E731
        return (await self.until(found, role))[0]

    def text(self, request_id: str, text: str, *, finished: bool) -> None:
        # A generation that stops ends with its stop token, which is not part of the text.
        self._emit(0, request_id, new_token_ids=[ord(c) for c in text] + [0] * finished, finished=finished)

    def audio(self, request_id: str, samples: int, *, finished: bool) -> None:
        mm = {"model_outputs": torch.full((samples,), 0.2), "sr": torch.tensor(24_000)}
        self._emit(1, request_id, new_token_ids=[], finished=finished, multimodal_output=mm)

    def _emit(self, stage: int, request_id: str, *, finished: bool, **fields: Any) -> None:
        assert request_id in self.cores[stage].request_ids, f"stage {stage} never received {request_id}"
        reason = FinishReason.STOP if finished else None
        output = OmniEngineCoreOutput(request_id=request_id, finish_reason=reason, **fields)
        self.cores[stage].outputs.put_nowait(OmniEngineCoreOutputs(outputs=[output]))

    def said(self) -> str:
        kind = "response.output_audio_transcript.delta"
        return "".join(str(event["delta"]) for event in self.events if event["type"] == kind)

    async def done(self, count: int = 1) -> list[object]:
        await self.until(lambda: len(done_status(self.events)) >= count, "response.done")
        return done_status(self.events)

    def live_requests(self) -> set[str]:
        """What the orchestrator, the output processors and the session still hold."""
        held = set(self.orchestrator.request_states)
        for pool in self.orchestrator.stage_pools:
            held |= set(pool.output_processor.request_states)
        return held | {key[1] for key in self.session.request_resources}


@asynccontextmanager
async def conversation(mocker: Any, **options: object) -> AsyncIterator[Conversation]:
    # Both stages have client outputs, as in the pipeline.
    cores = [ScriptedCore(final_output=True), ScriptedCore(final_output=True, final_output_type="audio")]
    processors = [
        MultimodalOutputProcessor(tokenizer=_tokenizer(), log_stats=False),
        MultimodalOutputProcessor(tokenizer=None, log_stats=False, output_modality=OutputModality.AUDIO),
    ]
    model_config = SimpleNamespace(max_model_len=16384)
    pools = _build_stage_pools(
        [[core] for core in cores],
        output_processors=processors,  # type: ignore[arg-type]
        stage_vllm_configs=[SimpleNamespace(model_config=model_config) for _ in cores],
    )
    results: asyncio.Queue[Any] = asyncio.Queue()
    orchestrator = DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=results,
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(i, core) for i, core in enumerate(cores)],
        async_chunk=True,
        plugin=DuplexV0Plugin(
            lambda audio, sr, fmt, speed: base64.b64encode(np.asarray(audio, dtype="<f4").tobytes()).decode("ascii"),
            controller_backend=ScriptedControllerBackend(),  # type: ignore[arg-type]
        ),
        duplex_session_config=DuplexSessionRuntimeConfig(model_custom_options={**DEFAULTS, **options}),
        model_config=None,
    )

    def process_inputs(**kwargs: Any) -> Any:
        """Stands in for the checkpoint's audio processor."""
        return build_engine_core_request_from_tokens(
            request_id=kwargs["request_id"],
            prompt={"prompt_token_ids": [65, 66]},
            params=kwargs["params"],
            resumable=kwargs["resumable"],
        )

    mocker.patch.object(
        orchestrator, "_get_stage_input_processor", return_value=SimpleNamespace(process_inputs=process_inputs)
    )
    # ``run()`` owns its event loop and cancels every task on it, the test's too: run its two loops.
    loops = [
        asyncio.create_task(orchestrator._request_handler()),
        asyncio.create_task(orchestrator._orchestration_output_handler()),
    ]
    buffer = DuplexOutputBuffer(max_bytes=4 * 1024 * 1024, max_events=1024)
    config = DuplexSessionConfig(model="step-audio-r11", modalities=["text", "audio"], instructions="Be concise.")
    await orchestrator.request_async_queue.put(
        OpenDuplexSessionMessage(control_id="open", session_id=SESSION_ID, session_config=config, output_buffer=buffer)
    )
    assert (await asyncio.wait_for(results.get(), 10)).ok
    try:
        yield Conversation(orchestrator, cores, buffer)
        assert not any(loop.done() for loop in loops), "the orchestrator died"
    finally:
        await orchestrator.request_async_queue.put(
            CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID, reason="done")
        )
        await asyncio.wait_for(results.get(), 10)
        await orchestrator.request_async_queue.put(ShutdownRequestMessage())
        await asyncio.wait_for(asyncio.gather(*loops), 10)


async def _to_answer(talk: Conversation, turn: int) -> str:
    """A question, the judge's yes, the thought and the lead-in: returns the answer's request."""
    await talk.say(np.concatenate([voiced(5), silent(5)]))
    thought = await talk.request("stage0-turn", nth=turn)
    judge = await talk.request("plugin-judge", nth=turn)
    assert thought not in talk.cores[1].request_ids and judge not in talk.cores[1].request_ids
    talk.text(judge, "yes", finished=True)
    lead_in = await talk.request("plugin-leadin", nth=turn)
    await talk.until(lambda: lead_in in talk.cores[1].request_ids, "lead-in on stage 1")
    talk.text(lead_in, "Let me think.", finished=True)
    talk.audio(lead_in, 2400, finished=True)
    await talk.say(silent(15))
    # The stop string ends the thought in the output processor, not in the engine core.
    talk.text(thought, "France.</think>", finished=False)
    answer = await talk.request("plugin-answer", nth=turn)
    await talk.until(lambda: answer in talk.cores[1].request_ids, "answer on stage 1")
    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_ends_first", [False, True])
async def test_the_default_conversation_speaks_and_releases_everything(mocker: Any, audio_ends_first: bool) -> None:
    async with conversation(mocker) as talk:
        for turn in (1, 2):
            talk.events.clear()
            answer = await _to_answer(talk, turn)
            talk.text(answer, "It is", finished=False)
            talk.audio(answer, 4800, finished=False)
            await talk.until(lambda: "It is" in talk.said(), "the first words")
            if audio_ends_first:
                talk.audio(answer, 2400, finished=True)
                await asyncio.sleep(0.05)
                assert done_status(talk.events) == []
                talk.text(answer, " Paris.", finished=True)
            else:
                talk.text(answer, " Paris.", finished=True)
                await asyncio.sleep(0.05)
                talk.audio(answer, 2400, finished=True)
            assert await talk.done() == ["completed"]
            assert talk.said() == "Let me think. It is Paris."
            pcm = b"".join(
                base64.b64decode(e["delta"]) for e in talk.events if e["type"] == "response.output_audio.delta"
            )
            assert len(pcm) // 4 == 2400 + 4800 + 2400
            await talk.command(
                AckPlayback(response_id=talk.session.last_response_id, played_ms=10**6, committed_ms=10**6)
            )
            await talk.until(lambda: not talk.live_requests(), "every request released")
        assert "error" not in types(talk.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("held_end", [False, True])
async def test_an_interrupted_answer_is_aborted_on_both_stages_and_the_next_turn_answers(
    mocker: Any, held_end: bool
) -> None:
    async with conversation(mocker) as talk:
        answer = await _to_answer(talk, 1)
        talk.text(answer, "It is", finished=False)
        talk.audio(answer, 4800, finished=held_end)
        await talk.until(lambda: "It is" in talk.said(), "the first words")
        await talk.command(BargeIn())
        assert await talk.done() == ["cancelled"]
        await talk.until(lambda: not talk.live_requests(), "every request released")
        assert [answer] in talk.cores[0].abort_calls
        # What the engine had already produced arrives after the abort.
        talk.text(answer, " Paris.", finished=True)

        talk.events.clear()
        answer = await _to_answer(talk, 2)
        talk.text(answer, "Rome.", finished=True)
        talk.audio(answer, 2400, finished=True)
        assert await talk.done() == ["completed"]
        assert talk.said() == "Let me think. Rome."
