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
       step_control_plane_audio -> DuplexV0TurnTaking: 80 ms frames, caller and reply streams
       DuplexV0Turns: turn policy, returned as plugin actions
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
| `plugin.py` | `DuplexV0Plugin`: options, prompt windows, PCM history bindings, the reply and think prompts, the framework hooks |
| `turn_taking.py` | `DuplexV0TurnTaking`, a `TurnController`: frame scoring, speculative start, release and withdrawal, barge-in. `AssistantAudioAligner` aligns the reply's audio to 16 kHz for the controller |
| `turns.py` | `DuplexV0Turns`: the turn lifecycle below, returned to the runner as plugin actions |
| `streaming.py`, `runtime.py`, `checkpoint.py` | Encoder and controller, loaded once per server and stepped on the CPU by default |
| `prompts.py` | Reply, judge, think and lead-in prompts and the verdict parser |
| `data_plane.py` | Projection of Stage 0 text and Stage 1 audio into Realtime deltas, with per-request taps for the turn policy |
| `pipeline.py` | The two-stage pipeline registration |

The runner owns session history, input buffers, responses, playback and
request resources. The plugin decides turn policy and changes the session only
through the hooks and actions in
[plugin turn control](fullduplex.md#plugin-turn-control).

## Endpointing

`endpointing` selects who ends a turn:

- `judge` (default): after 240 ms of quiet following at least 240 ms of
  speech, a speculative reply starts and the endpoint judge runs on Stage 0
  (`judge_prompt` `v1`). 160 ms of renewed speech, or a judge `no`, withdraws
  the reply. A `yes` verdict, a judge failure, no verdict within
  `judge_request_timeout_s` (2 s), or `judge_timeout_ms` (1600 ms) of quiet
  releases it.
- `controller`: the trained controller's START commits the turn after at
  least 240 ms of speech. This mode requires the controller weights.
- `vad` and `manual`: the session's framework turn detection or the client's
  commits end the turn.

While a reply plays, the controller decides STOP versus BACKCHANNEL in
`judge` and `controller` modes. It hears the reply's own audio as its second
stream. In `judge` mode without controller weights, 240 ms of speech during
playback is a STOP.

## Turn state

`DuplexV0Turns` alone knows whether a reply is held. The frame scorer gets
that as an input, so the two cannot disagree. A speculative start first
exists as a speculation: the commit it asked for, identified by the user
items that commit adds. It becomes the held turn only when a planned turn
answers those items. A commit that adds no item discards it at the next
append, so it never holds a later turn. If the caller speaks again, or the
quiet runs out, before the turn is planned, the planned turn is taken back or
starts unheld.

Every request and timer of a turn is in the turn's group, the id of its first
request. Starting a new turn, a withdrawal and a barge-in end the old group.
A planned turn belongs to its epoch: once a cancellation moves the epoch on,
the next append drops the turn, and results of its requests never arrive.
A held turn also belongs to the user items it was planned with. If the client
adds a user item while the reply is held, the reply is withdrawn and the
question audio returns, so the next commit answers both. If the client
deletes the question, the reply is withdrawn without that item's audio. When
none of the question's audio is left, the scorer also forgets its speech.

A turn's prompt reads every unanswered user item, but the turn owns only the
items no earlier turn read. A rollback deletes and restores only those. A
question whose reply was cancelled stays in the history as context of the
next turn, so that turn's withdrawal or false start never takes it away. The
turn keeps its audio per owned item, from the commit's
`committed_audio_segments`, so a rollback restores the audio of the items that
still exist.

## Turn lifecycle

A turn starts as an ordinary committed user turn with one response. Its
first request is planned by `plan_append` and has one of two shapes.

**Direct reply.** Without Think-First, or for a text-only response, one
Stage 0 request answers the turn. A text-only response finishes at Stage 0.

**Think-First** (default). Phase 1 reasons on Stage 0 without speaking and
ends at `</think>`. A lead-in of at most `lead_in_max_tokens` (300) runs as a
plugin request alongside it and plays once the caller has been quiet for
`lead_in_after_ms` (1200 ms). Phase 2 then answers with the Phase 1 thought in
its prompt, as a plugin request whose output is emitted under the response.
It starts after the lead-in finishes, so Token2Wav serves one stream at a
time and the answer follows the lead-in. If Phase 1 ends before the lead-in
plays, the lead-in is aborted and Phase 2 starts at once.

**Speculative** (`judge`). Either shape starts at once, and the judge runs as
a plugin request. The client sees the committed user item and
`response.created`, but no output until the reply is released. Release emits
the held output. Withdrawal cancels the response, deletes the user items and
returns the question audio to the front of the input buffer, where the
caller's new words follow it. Upstream does not show a held reply to the
client at all, so a withdrawn turn is a client-visible difference.

## Barge-in

When the controller decides STOP during a reply, the runner barges in and the
turn's plugin requests are aborted with it. The plugin then picks one of
three outcomes. It measures played audio from the client's playback
acknowledgements and from the reply audio the controller heard.

| Played audio and options | History | Input buffer |
| --- | --- | --- |
| Less than `false_start_ms` (2000 ms) | Question and answer removed | The question's PCM (of its items that still exist), then the onset audio |
| `keep_interrupted` | Answer kept as the runner truncates it for played audio | Onset audio |
| Otherwise (default) | Question and answer removed | Onset audio |

A false start therefore asks the caller's question again together with their
new words.

The onset is the caller's speech before the STOP frame (at most four frames;
400 ms of quiet starts a new onset) that the session dropped while the reply
played. Every append scored during playback without a STOP is dropped as
backchannel, including one too short for a whole frame. The append that
barges in is written as usual, so the onset never repeats any of it, and a
frame split across appends returns only the part that was dropped. With
appends of up to 400 ms the input after a barge-in is the same for any chunk
size. A longer append that barges in is written whole. Upstream trims a kept answer to its last whole word. This port
keeps the runner's truncation.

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

## Testing

CPU tests under `tests/model_executor/models/duplex_v0/` drive a real runner
against a recording stage port and a scripted controller:

- `test_turn_states.py`: speculation ownership, request identity and the order
  and failure handling of plugin actions
- `test_turns.py`: controller commits, backchannels, the three barge-in
  outcomes, judge release and withdrawal, judge timeouts and failures,
  Think-First with the lead-in, and session close
- `tests/config/test_duplex_v0_deploy.py`: the deploy profile
