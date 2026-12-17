# duplex-v0 on the Unified Full-Duplex Framework

## Status and target

[`RightNowAI/duplex-v0`](https://huggingface.co/RightNowAI/duplex-v0) adds
a full-duplex layer to Step-Audio R1.1: a 16 kHz streaming audio encoder and
a turn controller, plus turn logic in its reference server
(`serving/server.py`). vLLM-Omni serves it through the
[Unified Full-Duplex Framework](fullduplex.md). The port follows the
reference at revision `f59071192f2deb8c18b2e696ff62d505359b8b14`, and its
defaults are the configuration that revision's `config.json` and `RESULTS.md`
describe.

```text
/v1/realtime?duplex=1
  -> DuplexSessionRunner (one per session)
       DuplexV0Plugin.create_turn_orchestrator -> DuplexV0TurnOrchestrator
       DuplexV0TurnDetector: 80 ms frames, input and assistant streams
  -> Step-Audio R1.1 Thinker (Stage 0): answer, endpoint judge, think phase, lead-in
  -> Step-Audio-2-mini Token2Wav (Stage 1, async_chunk)
  -> DuplexV0DataPlane: text and audio deltas
```

The deploy profile is `vllm_omni/deploy/duplex_v0.yaml`, which inherits
`step_audio_r11.yaml`. It sets `max_sessions: 1`. Stage 0 runs four
sequences so the answer, judge and lead-in can run together. Stage 1 runs
one, because Token2Wav keeps one active stream per replica.

## Components and ownership

| Module | Role |
| --- | --- |
| `plugin.py` | `DuplexV0Plugin`: options, prompt windows, PCM history bindings, the reply prompt, session state |
| `orchestrator.py` | `DuplexV0TurnOrchestrator`: the turn lifecycle below, through `DuplexTurnOrchestrationHost` only |
| `detector.py` | `DuplexV0TurnDetector`: frame scoring, speculative start, release and withdrawal, barge-in. `AssistantAudioAligner` aligns the reply's audio to 16 kHz for the controller |
| `streaming.py`, `runtime.py`, `checkpoint.py` | Encoder and controller, loaded once per server and stepped on the CPU by default |
| `prompts.py` | Reply, judge, think and lead-in prompts and the verdict parser |
| `data_plane.py` | Projection of Stage 0 text and Stage 1 audio into Realtime deltas |
| `pipeline.py` | The two-stage pipeline registration |

The runner owns session history, input buffers, responses and request
resources. The orchestrator decides turn policy and changes the session only
through the host operations listed in
[model-owned turn orchestration](fullduplex.md#model-owned-turn-orchestration).

## Endpointing

`endpointing` selects who ends a turn:

- `judge` (default): after 240 ms of quiet following at least 240 ms of
  speech, the detector starts a speculative reply and the orchestrator asks
  Stage 0 whether the caller has finished (`judge_prompt` `v1`). 160 ms of
  renewed speech, or a controller STOP, withdraws the held reply. A `yes`
  verdict, a judge failure or `judge_timeout_ms` (1600 ms) of quiet releases
  it.
- `controller`: the trained controller's START commits the turn. This mode
  requires the controller weights.
- `vad` and `manual`: no duplex-v0 detector runs. The session's framework
  turn detection or the client's commits end the turn.

In `judge` and `controller` modes, the controller decides STOP versus
BACKCHANNEL while a reply plays. In `judge` mode without controller weights,
240 ms of speech during playback is a STOP.

## Turn lifecycle

A turn is one `_Reply`. It has one of three shapes.

**Direct reply.** Without Think-First, or for a text-only response, one
Stage 0 request answers the turn. A text-only response finishes at Stage 0
(`skip_token2wav`).

**Think-First** (default). Phase 1 reasons on Stage 0 without speaking. A
lead-in of at most `lead_in_max_tokens` (300) is generated alongside it and
plays once the caller has been quiet for `lead_in_after_ms` (1200 ms). Phase 2 then
answers with the Phase 1 thought in its prompt. It starts after the lead-in
finishes, so Token2Wav serves one stream at a time and the answer follows the
lead-in. If Phase 1 ends before the lead-in plays, the lead-in is aborted
and Phase 2 starts at once.

**Speculative** (`judge`). The first request of either shape above is
submitted while the reply is held. Its outputs are buffered and nothing is
sent to the client. Release commits the held input as a user item through
`resolve_commit`, opens the response and replays the buffered outputs.
Withdrawal aborts every request of the reply, and the caller's audio stays in
the input buffer. A failure of the first request before release withdraws
the reply. After release it fails the response.

A held reply also includes committed audio that has not been answered, so
the turn hears everything the caller said since the last reply. Releases that
do not come from a detector frame (a judge verdict, judge failure or timeout)
run after the current append.

## Barge-in

When the caller interrupts a playing reply, the orchestrator aborts the
reply's requests and picks one of three outcomes. It measures played audio
from the client's playback acknowledgements and the aligned assistant
stream.

| Played audio and options | History | Input buffer |
| --- | --- | --- |
| Less than `false_start_ms` (2000 ms) | Question and answer removed | Question PCM, then the onset audio |
| `keep_interrupted` | Answer kept up to the last whole word heard | Onset audio |
| Otherwise (default) | Question and answer removed | Onset audio |

A false start therefore asks the caller's question again together with their
new words. A playback acknowledgement that the session rejects does not count
as played audio.

## History and audio

The prompt carries the last `max_history_turns` (4) exchanges. User messages
keep their audio: the plugin binds each turn's PCM to the history message
that holds it and sends only the PCM whose messages are in the window. Audio
committed in several parts and answered together binds to all of its
messages. Once any of those messages is deleted, the PCM is dropped, because
it cannot be split back into its parts.

## Request ownership

Every request of a turn is a session-owned request. The orchestrator submits
and releases it through the host, which reserves it before the submit RPC
yields. Each request is released exactly once: when it finishes, when the
reply is withdrawn or replaced, or by `cancel_all` when the session closes,
expires or shuts down. Judge and lead-in timers are cancelled at the same
points.

## Testing

CPU tests under `tests/model_executor/models/duplex_v0/` drive a real runner
against a recording stage port:

- `test_turn_lifecycle.py`: text-only and audio turns, response options,
  submit failures, released item IDs, partial frames, history windows, main
  request failures, false-start rollback, packetization invariance,
  once-only input consumption, teardown
- `test_orchestrator_speculative.py`, `test_orchestrator_think_first.py`:
  judge and Think-First paths
- `test_dual_stream_detector.py`, `test_plugin.py`: detector and plugin units
- `tests/config/test_duplex_v0_deploy.py`: the deploy profile
