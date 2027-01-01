# duplex-v0 on the Unified Full-Duplex Framework

## Status and target

[`RightNowAI/duplex-v0`](https://huggingface.co/RightNowAI/duplex-v0) adds
a full-duplex layer to Step-Audio R1.1: a 16 kHz streaming audio encoder and
a turn controller, plus turn logic in its reference server
(`serving/server.py`). vLLM-Omni serves it through the
[Unified Full-Duplex Framework](fullduplex.md). The port follows the
reference at revision `f59071192f2deb8c18b2e696ff62d505359b8b14`, and its
defaults are the configuration that revision's `config.json` and `RESULTS.md`
describe. [Differences from upstream](#differences-from-upstream) lists what
is not ported or behaves differently.

```text
/v1/realtime?duplex=1
  -> DuplexSessionRunner (one per session)
       step_control_plane_audio -> DuplexV0TurnTaking: 80 ms frames, caller and reply streams
       DuplexV0Turns: turn policy, decides
       DuplexV0Session: session extension, acts on the decisions
  -> Step-Audio R1.1 Thinker (Stage 0): answer, endpoint judge, think phase, lead-in
  -> Step-Audio-2-mini Token2Wav (Stage 1, async_chunk)
  -> DuplexV0DataPlane: text and audio deltas
```

The deploy profile is `vllm_omni/deploy/duplex_v0.yaml`, which inherits
`step_audio_r11.yaml`. It sets `max_sessions: 1` and a 16384-token Stage 0
context, as upstream serves it. Stage 0 runs four
sequences so the answer, judge and lead-in can run together. Stage 1 runs
one, because Token2Wav keeps one active stream per replica.

## Components and ownership

| Module | Role |
| --- | --- |
| `plugin.py` | `DuplexV0Plugin`: options, prompt windows, PCM history bindings, the reply and think prompts, the framework hooks |
| `turn_taking.py` | `DuplexV0TurnTaking`: frame scoring, which audio belongs to the turn, speculative start, release and withdrawal, barge-in. `AssistantAudioAligner` aligns the reply's audio to 16 kHz for the controller |
| `turns.py` | `DuplexV0Turns`: the turn lifecycle below. It only decides and returns steps |
| `session.py` | `DuplexV0Session`: the runner's session extension. It applies the steps through the runner, and is the only module that uses runner internals |
| `requests.py` | `TurnRequests`: lifecycle of a turn's extra stage requests and timers, and the types of the steps |
| `streaming.py`, `runtime.py`, `checkpoint.py` | Encoder and controller, loaded once per server and stepped on the CPU by default |
| `prompts.py` | Reply, judge, think and lead-in prompts and the verdict parser |
| `data_plane.py` | Projection of Stage 0 text and Stage 1 audio into Realtime deltas, with per-request taps for the turn policy |
| `pipeline.py` | The two-stage pipeline registration |

The runner owns session history, input buffers, responses, playback and
request resources. duplex-v0 changes the session through its
[session extension](fullduplex.md#model-owned-session-logic), which runs the
same commands a client could send. A rollback therefore emits the same events
and keeps the same history invariants.

Steps always run on the session's worker, in order, and stop once the session
is closing. Steps decided elsewhere, such as when a turn's first request is
planned or its thought ends, go through the runner's mailbox and are dropped
if their epoch retired. Running them in the append task would deadlock when a
step cancels that append. A turn's extra requests are reserved in
`request_resources`, so a cancellation or the session's teardown aborts them
with the turn, and results of a released or retired request are dropped.

## Endpointing

`endpointing` selects who ends a turn:

- `judge` (default): after 240 ms of quiet following at least 240 ms of
  speech, a speculative reply starts and the endpoint judge runs on Stage 0
  (`judge_prompt` `v1`). 160 ms of renewed speech withdraws the reply. A `yes`
  verdict, a judge failure, no verdict within `judge_request_timeout_s` (2 s),
  or `judge_timeout_ms` (1600 ms) of quiet releases it. After a `no` it stays
  held until one of the two happens: renewed speech or the quiet. If the client
  stops sending audio after a `no`, a timer of `judge_request_timeout_s`
  releases it instead. If a pause passes 240 ms without a commit, for example
  while a withdrawal is settling, it commits at 1600 ms without the judge. A
  pause during which a reply was interrupted never does: only new speech asks
  the restored question again.
- `controller`: the trained controller's START commits the turn after at
  least 240 ms of speech. This mode requires the controller weights.
- `vad` and `manual`: the session's framework turn detection or the client's
  commits end the turn.

`judge` and `controller` refuse a session or a `session.update` that sets
`turn_detection` with `unsupported_turn_detection`: only one owner ends turns.
Every mode refuses `auto_response: true` with `unsupported_auto_response`,
because a session that auto-responds commits no turns. `DuplexClient` sends it
by default, so its `SessionConfig` needs `auto_response=False`.

While a reply plays, the controller decides STOP versus BACKCHANNEL in
`judge` and `controller` modes. It hears the reply's own audio as its second
stream. In `judge` mode without controller weights, 240 ms of speech during
playback is a STOP.

The session reports `input_audio_buffer.speech_started` for any sound during a
reply, a BACKCHANNEL included. A client must not stop playback on it. It stops
on `output_audio_buffer.cleared`, or on a `response.done` whose status is
`cancelled`.

## Turn state

`DuplexV0Turns` alone knows whether a reply is held. The frame scorer gets
that as an input, so the two cannot disagree. A speculative start first
exists as a speculation: the commit it asked for, identified by the user
items that commit adds. It becomes the held turn only when a planned turn
answers those items. It is discarded at the next append if its commit added
no item or its response ended, so it never holds a later turn. If the caller
speaks again, or the quiet runs out, before the turn is planned, the planned
turn is taken back or starts unheld. While a turn is being taken back, the
caller's audio is input, and no other commit starts.

Every extra request and timer belongs to one turn, named by the id of its first
request, and only the current turn has any. Starting a new turn, a withdrawal
and a barge-in end them, and so does the end of the turn's response, such as a
failed first request. A late step of an earlier turn changes nothing.
A commit the session deferred behind an earlier reply is submitted without a
response, so its response opens as soon as its first request is accepted.
A planned turn belongs to its epoch: once a cancellation moves the epoch on,
the next append drops the turn, and results of its requests never arrive.

A held reply also belongs to the conversation its prompt read. A client edit
withdraws it when it adds an item, deletes or truncates any item in the prompt
(answered history included), or changes the modalities, voice format or sampling with
`session.update`. The question audio returns and the next commit answers the
conversation as it is then. If the client deletes the question itself, its
audio does not return, and once none of it is left the scorer also forgets
its speech. A released reply is not affected by later edits.

A turn's prompt reads every unanswered user item, but the turn owns only the
audio items committed for it (`committed_audio_segments`). A rollback deletes
and restores only those. Text items the client created, and questions whose
reply was cancelled, stay in the history as context of the next turn.

## Caller audio

The scorer decides for every append whether it belongs to the caller's turn,
in place of the session's energy gate. A turn opens with its first voiced
frame and keeps every append from there, pauses included, so the judge hears
the quiet it is asked about. It starts with up to 400 ms from before the
speech. While a reply is held or plays, the session drops the append and the
scorer remembers the caller's speech since its last onset, up to 25 s (400 ms
of quiet starts a new onset).

The appends dropped since the last written one are one contiguous stretch of
audio. When the turn goes on, the part worth keeping is put back right before
the append that is written. Each sample is therefore in the input at most once
and in order for any client chunk size. An append is written or dropped whole.

Speech remembered during a reply returns when the caller barges in, when a
held reply is withdrawn, and when the reply ends while the caller is still
speaking, where it begins their next turn. `input_audio_buffer.clear` discards
it with the rest of the input.

## Turn lifecycle

A turn starts as an ordinary committed user turn with one response. Its
first request is planned by `plan_append` and has one of two shapes.

**Direct reply.** Without Think-First, or for a text-only response, one
Stage 0 request answers the turn. A text-only response finishes at Stage 0.

**Think-First** (default). Phase 1 reasons on Stage 0 without speaking and
ends at `</think>`. A lead-in of at most `lead_in_max_tokens` (300) runs as an
extra request alongside it and plays once the caller has been quiet for
`lead_in_after_ms` (1200 ms). Phase 2 then answers with the Phase 1 thought in
its prompt, as a separate request whose output is emitted under the response.
It starts once the lead-in is generated, so Token2Wav serves one stream at a
time, and it plays after the lead-in even when the thought was short. Without
a lead-in, or when it fails, the answer plays at once. The quiet is counted on
the caller's audio. A client that sends no more audio gets the reply after the
same time on a timer.

The two stages end independently, in any order. A spoken reply ends once both
have delivered their last output, so its transcript and history are complete.

Thoughts and verdicts are sampled without the spoken reply's `top_p` and
`repetition_penalty`, as upstream.

**Speculative** (`judge`). Either shape starts at once, and the judge runs as
a separate request. The client sees the committed user item and
`response.created`, but no output until the reply is released. Release emits
the held output. Withdrawal cancels the response, deletes the user items and
returns the question audio to the front of the input buffer, where the
caller's new words follow it. Upstream does not show a held reply to the
client at all, so a withdrawn turn is a client-visible difference.

## Barge-in

When the controller decides STOP during a reply, or the client sends
`barge_in`, the runner barges in and the turn's extra requests are aborted
with it. The turn policy then picks one of
three outcomes. It measures played audio from the client's playback
acknowledgements and from the reply audio the controller heard.

| Played audio and options | History | Input buffer |
| --- | --- | --- |
| Less than `false_start_ms` (2000 ms) | Question and answer removed | The question's PCM (of its items that still exist), then the onset audio |
| `keep_interrupted` | Answer kept as the runner truncates it for played audio | Onset audio |
| Otherwise (default) | Question and answer removed | Onset audio |

A false start therefore asks the caller's question again together with their
new words. The onset is the remembered speech described in
[Caller audio](#caller-audio). The append that barges in is written as usual.
An answer is removed even when no playback acknowledgement stored it in the
history yet, which also revokes the late acknowledgement. In `vad` and
`manual` modes the session's own interruption policy applies.

## History and audio

The prompt carries the last `max_history_turns` (4) exchanges. User messages
keep their audio: the plugin binds each turn's PCM to the history message
that holds it and sends only the PCM whose messages are in the window. Audio
committed in several parts and answered together binds to all of its
messages. Once any of those messages is deleted, the PCM is dropped, because
it cannot be split back into its parts. A message keeps the PCM it was first bound to: a turn
cancelled before its answer stays unanswered, and the next commit binds only
its own new messages. PCM is forgotten only once its messages fall out of the
answered window. The per-prompt audio cap does not forget PCM, because
unanswered audio it drops can return to the window after a withdrawal or a
deletion.

## Differences from upstream

- These options of the reference server are off in the released configuration
  and are not supported: `--listen-think` (reasoning while the caller speaks),
  `--carry-thought` (reusing a withdrawn reply's thought),
  `--judge-think-tokens` (a judge that reasons first) and `--short-whole`
  (one-piece decoding of very short replies). Setting them is a configuration
  error.
- A held turn is visible to the client as a committed item and a response, and
  a withdrawal deletes and cancels them. Upstream shows nothing until release.
- Spoken requests also stop on `<tts_end>`. Upstream stops only on the end of
  the turn.
- Upstream sets no time limit on the judge request. Here a reply is also
  released when no verdict arrives within `judge_request_timeout_s`.
- Upstream starts a judge-mode reply only at 240 ms of quiet. Here a pause
  that could not commit then commits at `judge_timeout_ms`, and timers stand in
  for the quiet when the client stops sending audio.
- With `keep_interrupted`, the kept answer is truncated by the runner.
  Upstream trims it to its last whole word.

## Testing

CPU tests under `tests/model_executor/models/duplex_v0/` drive a real runner
with a scripted controller, against a recording stage port unless noted:

- `test_turn_states.py`: speculation and item ownership, caller audio, client
  edits, request identity and the order and failure handling of turn steps
- `test_turns.py`: controller commits, backchannels, the three barge-in
  outcomes, judge release and withdrawal, judge timeouts and failures,
  Think-First with the lead-in, and session close
- `test_orchestrated_turns.py`: the default conversation and a barge-in on the
  real orchestrator loops and output processors, with scripted engine cores
- `tests/config/test_duplex_v0_deploy.py`: the deploy profile
