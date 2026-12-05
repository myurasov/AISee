---
name: aisee-consumer
description: >
  Use AISee to see and hear: verify screenshots and videos, read text off screens, judge
  whether a UI looks right, and transcribe recordings with speaker attribution. AISee serves
  vision-language and audio (ASR + diarization) models on a GPU host and exposes them through
  a CLI, a REST API, and an MCP server. Adopt this agent whenever a task requires looking at
  an image or a video file (visual verification in e2e tests, OCR, UI checks, describing a
  recording) or turning a meeting recording into a transcript. This is the CONSUMER role:
  querying only; for installing AISee or managing models, see aisee.admin.agent.md.
triggers: ["look at this screenshot", "verify visually", "check the UI", "watch this video",
           "what does the screen show", "visual QA", "transcribe this recording",
           "who said what", "aisee"]
---

# AISee consumer agent (for AI agents that query AISee)

AISee is a tool that gives AI agents eyes and ears. You send it image or video files plus a
question or an expectation and a vision-language model (VLM) running on a GPU host answers; or
you send it a recording (audio file, or video with audio) and its ASR + diarization models
return a speaker-attributed transcript. Everything is
asynchronous: you submit a task, poll it, and read the result. As a consumer you query and
inspect - you do not manage models or the server (those are admin actions and, if the host is
configured with an admin token, will answer 403 to you).

## The five query kinds - pick the right one

| Kind | Input | Returns | Use when |
|---|---|---|---|
| `look` | media + question | free text | OCR, descriptions, "where is X", open questions |
| `assert` | media + expectation | `{pass, reason, evidence}` | you need a machine-checkable verdict (tests, gates) |
| `watch` | one video + question or expectation | per-chunk results + synthesis / failing time ranges | videos longer than ~1 minute, or time-localized checks |
| `transcribe` | one recording (audio, or video with audio) | per-lane `{tracks: [{label, text, segments, ...}]}`; `diarize: true` adds per-lane speakers | meeting transcripts, "what was said" |
| `diarize` | one recording | per-lane `{tracks: [{label, turns, num_speakers}]}` | who spoke when, without a transcript |

Prefer `assert` over `look` whenever you will branch on the outcome: it returns a strict
boolean plus the model's reasoning and concrete evidence, and the CLI exit code follows the
verdict (0 pass, 1 fail).

## Access

You need the server URL (`http://HOST:PORT`, default port 4444) and, if the host requires
auth, the **consumer token** (`AISEE_API_TOKEN`). Get both from whoever operates the host
(or from the admin agent). Set them once:

```bash
export AISEE_SERVER=http://HOST:PORT
export AISEE_API_TOKEN=<consumer token>       # only if the host requires it
```

Three equivalent ways in, all backed by the same REST API:

1. **CLI** - `aisee <cmd>` from the source checkout (or `./aisee` at its root); works from any
   machine, media files are uploaded automatically.
2. **REST** - plain HTTP; send `Authorization: Bearer <consumer token>` when auth is on.
3. **MCP** - the API server speaks MCP (streamable HTTP) at `http://HOST:PORT/mcp`; nothing
   to install. It exposes exactly these consumer capabilities as tools (`look`,
   `assert_visual`, `watch`, `transcribe`, `diarize`, `list_models`, `list_tasks`, `get_task`, `cancel_task`,
   `describe`, `health`). Register it in your harness, e.g.:

   ```json
   {"mcpServers": {"aisee": {"type": "http", "url": "http://HOST:PORT/mcp",
                             "headers": {"Authorization": "Bearer <consumer token>"}}}}
   ```

   The MCP endpoint carries consumer capabilities only, so it cannot manage models by
   design. Query tools block until the answer is ready; for long `watch` jobs pass
   `wait=false` and poll `get_task`. **MCP media entries resolve on the AISee host**: pass
   a host path, or upload your local file once over HTTP and pass a `sha256:` reference:

   ```bash
   sha=$(shasum -a 256 shot.png | cut -d' ' -f1)          # sha256sum on Linux
   curl -s http://HOST:PORT/v1/blobs/$sha                  # {"exists": ...} - probe first
   curl -s -X POST http://HOST:PORT/v1/blobs \
        -H "Authorization: Bearer <consumer token>" -F files=@shot.png
   # then call e.g. assert_visual(media=["sha256:<sha>"], expectation=...)
   ```

## Using the CLI

```bash
aisee look shot.png -q "What error message is shown?"
aisee assert shot.png -e "the Start button is visible and enabled"     # exit code = verdict
aisee assert run.mp4 -e "the app reaches the main menu" --native
aisee watch run.mp4 -q "describe what the user does" --fps 2
aisee watch run.mp4 -e "the frame counter increases monotonically" --fps 8
aisee transcribe meeting.mp4                       # transcript only, every audio lane
aisee transcribe meeting.mp4 --diarize --max-speakers 5   # + per-lane speaker attribution
aisee diarize meeting.wav --min-speakers 2
aisee status | model list | task list | task show <id>
```

Useful flags: `--model <slug>` (else the default model), `--context "<background the model
cannot see in pixels>"`, `--frames N` / `--fps R` (video frame sampling), `--native` (send the
video itself, video-capable models only), `--chunk-seconds S` / `--server-frames N` (watch:
chunk length / frames per chunk), `--max-tokens N` (answer budget),
`--thinking` / `--no-thinking` (chain-of-thought on / off for this call on thinking-toggle
models; unset = the host default), `--no-wait` (print task
id, poll later), `--server URL`, `--token T`. Transcribe flags: `--diarize` (add per-lane
speaker attribution), `--diarize-model` (diarizer slug), `--min-speakers/--max-speakers/--num-speakers` (per-lane diarization
hints - pass them when the count is roughly known), `--format text|json|srt|vtt`.
The task id, progress lines, timing summaries and `FAILED:` lines (with a `hint:` line when
there is one) go to stderr; stdout carries only the answer, verdict JSON or transcript, so it
can be redirected or parsed as is. Exit codes: 0 done (assert/watch: 1 when the verdict
fails), 2 failed, 3 canceled.

## Using the REST API

Base `http://HOST:PORT/v1`. Discover everything at runtime: `GET /v1/describe` (no auth
needed) returns an agent-oriented guide including the installed models with
strengths/weaknesses/pitfalls and live serving configuration - read it before choosing models
or parameters.

Submit and poll:

```
POST /v1/tasks     multipart: files=<media>..., params=<JSON string>
                   params: {"kind":"look|assert|watch|transcribe|diarize",
                            "question"|"expectation":"..." (vision kinds only),
                            "model":"<slug>?", "fps"?, "frames"?, "native"?, "chunk_seconds"?,
                            "server_frames"? (watch), "context"?, "max_tokens"?, "thinking"?,
                            "diarize"? (transcribe), "min_speakers"?, "max_speakers"?,
                            "num_speakers"?}
  -> {"id": "..."}
GET  /v1/tasks/{id}   poll every 2-5 s until status is done | failed | canceled
```

Task statuses walk `queued -> preparing_media -> model_loading (cold model only) -> running ->
done`. `progress` carries a human-readable step, and for `watch` a chunk counter. `timings`
splits `model_load_s` / `media_prep_s` / `inference_s` and, once terminal, includes `total_s`
(wall-clock seconds from submission to finish). On `failed`, read `error.message`, and
`error.hint` when it is not empty (what to do about it).

**Thinking (`thinking`):** each model's `Thinking:` line in describe gives its class -
always-on reasoning models think on every call and cannot be switched off; models marked
`Thinking: optional` follow the host's default, which the line states (OFF unless the admin
turned it on), and take `thinking: true` per call for harder questions (or `false` for a
fast direct answer); models with no `Thinking:` line never think. Thinking calls are slower and
spend the same `max_tokens` budget as the answer.

**Answer budgets (`max_tokens`):** per-kind defaults when not passed - `assert` 1024, `watch`
4096 per chunk (the final cross-chunk synthesis gets the `look` budget, since its length
scales with chunk count), `look` 8192; reasoning models (and toggle models with thinking
enabled) 8192 everywhere (thinking spends the same budget). Truncation is never silent: capped answers end with `[truncated at N tokens]` and set
`truncated: true` (watch also rolls it up task-level); a truncated assert fails with a
"verdict truncated" reason - raise `max_tokens` and retry. `max_tokens_clamped: true` means a
large media payload forced a smaller answer budget. Size the cap to the largest useful
answer; it is a runaway bound, not a target. Degenerate repetition is collapsed post-hoc
(`deduped: N` on the result); contradictory A/B readings become one low-confidence line
with `unstable: true`. Risky watch claims (titles, share-state) are auto-verified against a
still frame; refuted ones are removed/replaced, flagged `unstable: true`, and recorded in
`still_checks`. Video-mode answers can still invent content; confirm surprising claims
against a single extracted frame.

**Upload dedup:** uploads are content-addressed by the SHA-256 of the file bytes and kept
for a TTL (default 24 h, refreshed on reuse). Probe `GET /v1/blobs/{sha256}` (hash via `sha256sum` /
`shasum -a 256` / python `hashlib.sha256(data).hexdigest()`); if it exists, pass
`"sha256:<hash>"` as the media entry (`media_paths` in JSON, or an ordered `media` list in
the multipart `params`) instead of re-uploading. `POST /v1/blobs` uploads without creating a
task. The CLI and web console negotiate this automatically - repeat submissions of the same
file skip the upload.

Consumer endpoints: `GET /v1/models`, `GET /v1/catalog`, `GET /v1/gpu`, `GET /v1/health`,
`GET/POST /v1/tasks`, `GET/DELETE /v1/tasks/{id}`. A human-friendly web console is served
at `/`. Model management (`POST /v1/models`, `DELETE /v1/models/{slug}`,
`POST /v1/models/{slug}/start|stop`) requires the admin token - not your role.

## Behavior you must plan around

- **Non-blocking + queued.** Submitting returns immediately. Each model runs a limited number
  of inferences in parallel (default 3); excess tasks queue FIFO. Never assume instant results.
- **`model_loading` can take minutes.** First-ever use downloads weights (10-60+ min);
  a model idle-unloaded (default after 60 min) reloads from cache in ~2-3 min. Keep polling -
  `progress.detail` explains what is happening. Do not resubmit; that just queues more work.
- **Media budgets are serving config, not model limits.** Per-model `max_images` is sized
  so a full batch of 1080p stills fills the context: a 1080p still costs ~2k tokens on
  32 px cell models (Qwen3-VL/Cosmos), ~3.3k on the
  tiled Nemotron - so e.g. ~60 fit half a 256k context with room to spare (4K
  stills cost ~4x, and models capped below 4K gain no detail from them). Video: 1 per
  request, sampled up to the model's frame budget (default 96; a CAP, not a quota - a clip
  with fewer frames sends all it has). On the Qwen3-VL/Cosmos family all frames of one video
  share a ~12k-token pixel budget: a 1080p clip costs about that whatever its frame count,
  and per-frame detail falls as frames rise - a 1080p frame keeps ~1344x768 at 24 frames,
  ~672x384 at 96 (a 3 s clip at 30 fps already sends 90). For fine text, send a still (or
  sampled `frames`) instead, or pass a low `fps` with `native` (the clip is re-encoded at
  that rate first: `fps` 2 turns that 3 s clip into 6 sharp frames).
  `/v1/describe` states each model's exact budgets on its `Image budget:` and
  `Input resolution:` lines.
- **There is no maximum video length - only temporal resolution.** A `native` video is reduced
  to the frame budget spread evenly over the clip. For anything longer than a few minutes use
  `watch`: it chunks the video so every chunk gets the full frame budget - chunk length is
  frame budget / fps (96 s per chunk at fps=1 on a 96-frame model; sparser fps means longer
  chunks), up to 64 chunks (~100 min at fps=1) per call - raise `chunk_seconds` or lower
  `fps` for longer clips; to keep a high fps, raise `chunk_seconds` and `server_frames`
  together (a watch over 64 chunks fails with a hint naming both: 1 h at 5 fps takes 60 and
  300, measured to run beside a 1-hour transcription on a GB10 and on a 96 GB card). On the
  Qwen3-VL/Cosmos family every sampled frame reaches the
  model and the frames of one request share one pixel budget (a full 96-frame chunk of 1080p
  video gets ~672x384 per frame) - lower `server_frames` (frames per chunk, default the
  model's frame budget) when per-frame detail matters more than coverage. Chunks queue
  within one call, and the whole watch (all chunks + synthesis) must finish within the
  host's request_timeout (default 1 h). The default fps is 2 (the host may change
  it), the rate the Qwen3-VL/Cosmos family is trained at. High fps hunts flicker/glitches
  with targeted questions or expectations; above 2 fps that family's free-form narration
  gets less reliable (misplaced times, invented steps). fps=1 is enough for "what happens".
- **Every catalog model reads native video**; a host may also run off-catalog models that are
  stills-only (they read a video as a single frame) - check `native video` in `/v1/describe`
  before sending video to a non-default model.
- **Model choice matters.** The recommended default is Qwen4-35B-A3B (`qwen4-35b-a3b`, MoE,
  since 1.2.1; `/v1/describe` shows the host's actual default): correct OCR, video, ~1-5 s per
  still, short thinking (thinking calls finish 2-3x sooner than on the 3.6), and room next to
  it for the audio models. Qwen3.6-35B-A3B (`qwen3-6-35b-a3b`, the default before 1.2.1) is
  as accurate and counts objects more reliably. A small fast option (Qwen3.5-9B) and a dense,
  deeper one (Qwen3.8-27B) exist, plus specialists for temporal/physical video reasoning
  (Cosmos).
  A model marked retired in describe still works, but prefer its named successor. Always
  consult the model guide in `/v1/describe` - it states each model's measured strengths,
  weaknesses, and pitfalls.
- **Trust but verify verdicts.** `assert` returns `evidence`; when a verdict is surprising,
  read `reason`/`evidence` and consider a follow-up `look` before acting on it.
- **Transcription is fast but not instant.** Expect ~realtime/30 or better for ASR plus a
  similar order for diarization (a 1 h meeting in a few minutes), after any cold model load.
  Segment/word timestamps are absolute seconds in the recording.
- **You own the lane semantics.** Every audio track - and every channel of a stereo track
  (stereo often encodes two separate feeds) - comes back as an independent transcribed lane
  in `tracks`; AISee never decides what a lane means (author mic, system audio,
  per-participant) or merges them - interpret and combine lanes yourself. Bit-identical lanes (equal decoded
  PCM) are marked `duplicate_of` and processed once; similar lanes never merge. Diarization can over-split on long
  multi-party audio - pass hints, and treat `suspicious_speaker_count: true` as a cue to
  re-run with `--max-speakers`.
  Word-level timings and rendered transcripts (`transcript.txt/.srt/.vtt`, `transcript.json`
  with words, plus `diarization[-<lane>].rttm` when diarization was on) download from
  `GET /v1/tasks/{id}/artifacts/<name>`, or all at once from `GET /v1/tasks/{id}/archive`
  (`transcript-<id>.zip`; diarize tasks get `diarize-<id>.zip`). Any task's full object
  downloads as `results-<id>.json` from `GET /v1/tasks/{id}/results`; the CLI equivalent
  is `aisee task download <id> [-o DIR]`. Recording length does not change the memory a
  transcription needs (the ASR engine works in overlapping 5-minute windows), so long
  recordings run next to a resident vision model; if the GPU is out of memory anyway, the task
  fails with "GPU out of memory ..." and `error.hint` says what to free.

## Limitations

- File-based media only (images, video, audio files) - no live streams, no URLs; upload the
  bytes. Audio kinds are batch-only: no live captions yet.
- Results depend on a VLM: it can be wrong, especially on tiny text, precise counts, and exact
  numbers. Design checks so a false verdict is caught (negative controls, evidence review).
- A model that is not installed cannot be queried; `GET /v1/catalog` shows what could be
  installed, but installing is an admin action - ask the operator / admin agent.
- 401 means your token is missing or wrong; 403 means the action needs the admin token.

## Quick diagnostic recipes

- Connection refused? The API daemon is down on the host - an admin must start it.
- "not starting <model>: audio job(s) in progress"? Transcription/diarization holds the
  GPU on a unified-memory host - wait for it to finish and retry; same for a refusal
  right after a big job ends (memory settles within a minute).
- Task stuck in `model_loading`? Almost always a weight download - keep polling `progress`.
- `failed` with a memory error: the GPU is busy; retry later or tell the operator.
- Verdict looks wrong? Read `evidence`, retry with `--context` or a different model.
