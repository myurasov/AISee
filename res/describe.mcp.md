# AISee v{{version}} - MCP tool guide

**AISee is a tool that gives AI agents eyes and ears.** You are connected to it over MCP: the
tools below send image/video/audio files to models running on the AISee host (a vision-language
model for look/assert/watch; ASR + diarization models for transcribe/diarize) and return their
answers. This guide covers only what you can do from here; the underlying REST API
and host administration are out of scope for an MCP client.

## Tools

| Tool | Use for | Returns |
|---|---|---|
| `look(media, question, ...)` | OCR, descriptions, "where is X", open questions | `{answer}` |
| `assert_visual(media, expectation, ...)` | machine-checkable verdicts (tests, gates) | `{pass, reason, evidence}` |
| `watch(video, question OR expectation, ...)` | whole-video analysis; videos longer than ~1 min | per-chunk results + synthesized `answer`, or `{pass, failing_ranges}` |
| `transcribe(media, diarize?, ...)` | transcript of every audio track/channel lane; `diarize=true` adds per-lane speakers | `{tracks: [{label, text, segments, ...}], ...}` |
| `diarize(media, ...)` | who spoke when (no transcript), per lane | `{tracks: [{label, turns, num_speakers, speakers}]}` |
| `list_models()` | what is installed and its live state | model list |
| `list_tasks(status?, model?)` | recent/queued tasks | task list |
| `get_task(task_id)` | poll one task: status, progress, timings (incl. `total_s` wall-clock once finished), result | task |
| `cancel_task(task_id)` | cancel a queued/running task | confirmation |
| `health()` | liveness + per-model state summary | status |
| `describe()` | this guide | markdown |

Prefer `assert_visual` over `look` whenever you will branch on the outcome: it returns a
strict boolean plus reasoning and concrete evidence.

Optional parameters on the query tools: `model` (slug from the guide below; omit for the
default), `frames` / `fps` (video frame sampling), `native` (send the video itself instead of
sampled frames; video-capable models only), `context` (background the model cannot see in the
pixels), `max_tokens`, `thinking` (bool; enables/disables chain-of-thought for models marked
**Thinking: optional** in the model list below; default: the host's setting, `false` unless
configured - each model's Thinking line states it; no effect on always-on reasoning models); `watch` adds `chunk_seconds`, `server_frames` and `wait`.

Audio tools: `transcribe(media, diarize=false, min/max/num_speakers?, model?, diarize_model?, wait?)` and
`diarize(media, min/max/num_speakers?, model?, wait?)`. Every audio track - and every
channel of a stereo/multi-channel track (stereo often encodes two separate feeds) - is an
independent mono "lane"; the result's `tracks` list has one entry per lane. AISee never
interprets or merges lanes (that is YOUR job as the consumer: decide what mic/system/
per-participant lanes mean); BIT-identical lanes (equal decoded PCM) are marked
`duplicate_of` instead of being processed twice; similar-but-distinct lanes always process. Segment timestamps are absolute seconds in the recording. Pass
speaker-count hints when roughly known (applied per lane; long multi-party audio tends to
over-split; an unhinted count above 10 is flagged `suspicious_speaker_count`). Full word
timings and rendered per-lane transcript files are HTTP artifacts:
`GET {{api_base}}/v1/tasks/{id}/artifacts/transcript.json` (also
`transcript[-<lane>].txt/.srt/.vtt`, plus `diarization[-<lane>].rttm` when diarization
was on). One-call downloads: `GET {{api_base}}/v1/tasks/{id}/archive` zips every artifact
(`transcript-<id>.zip`, or `diarize-<id>.zip` for diarize tasks), and
`GET {{api_base}}/v1/tasks/{id}/results` returns any task's full object as
`results-<id>.json`. Long recordings take minutes (expect ~realtime/30 or
faster for ASR) - pass `wait=false` and poll `get_task`. Recording length does not change the
memory a transcription needs (the ASR engine works in overlapping 5-minute windows), so a
3-hour file runs next to a resident vision model as well as a short clip does. A failed call
returns `status: failed` with `error`, and `hint` when AISee knows what helps.

## Uploading media from your machine

MCP tool calls carry no file bytes, so a media entry is either a **path on the AISee host**
or a **`sha256:<hex>` reference** to content you upload first over HTTP to the same server
(one-time per unique file; the store keeps it for a TTL, default 24 hours, refreshed on
each reuse).

**Access for this host: HTTP API base `{{api_base}}`; consumer token: `{{consumer_token}}`**
(send it as `Authorization: Bearer <token>`; omit the header if auth is disabled).

1. Compute the SHA-256 of the file bytes (lowercase hex): `sha256sum f.png` (Linux),
   `shasum -a 256 f.png` (macOS), or `hashlib.sha256(open("f","rb").read()).hexdigest()`.
2. Probe `GET {{api_base}}/v1/blobs/<sha256>` -> `{"exists": ...}`. If it exists, skip the
   upload.
3. Upload if missing: `curl -s -X POST {{api_base}}/v1/blobs -H "Authorization: Bearer
   {{consumer_token}}" -F files=@f.png` -> `[{"sha256": "...", "size": ...}]`.
4. Pass `"sha256:<hex>"` as the media entry to `look` / `assert_visual` / `watch`.

## Behavior to plan around

- **Media entries resolve on the AISee host.** Host paths must already exist there;
  for files on your machine use the `sha256:` upload recipe above (or scp/rsync the file
  to the host).
- **Query tools block until the answer is ready.** A model that was idle-unloaded reloads in
  ~2-3 minutes; a first-ever use downloads weights and can take tens of minutes. A slow return
  is normal - do not resubmit, that only queues more work.
- **`watch` on long videos takes minutes.** Pass `wait=false` to get `{task_id}` immediately,
  then poll `get_task` every few seconds until `status` is `done` / `failed` / `canceled`;
  `progress` carries a chunk counter. The whole watch (all chunks + synthesis) must finish
  within the host's request_timeout (default 1 h).
- **Media budgets are serving config, not model limits** (per-model `max_images` is sized
  so a full batch of 1080p stills fills the context - see each model's `Image budget:`
  line below; 1 video sampled server-side to at most the model's frame budget - 96 on most
  models; on the Qwen3-VL/Cosmos family the frames share one pixel budget, so a 1080p frame
  keeps ~1344x768 at 24 frames but ~672x384 at 96; `fps` with `native` re-encodes the clip at
  that rate first, for fewer, sharper frames). There is **no maximum video length - only temporal
  resolution**: a `native` video is reduced to the frame budget spread evenly over the clip;
  `watch` chunks the video so every chunk gets the full budget - chunk length is frame
  budget / fps (96 s per chunk at fps=1 on a 96-frame model; sparser fps means longer
  chunks), up to 64 chunks (~100 min at fps=1) per call - raise `chunk_seconds` or lower
  `fps` for longer clips, or pass a shorter `chunk_seconds` for more detail per frame
  (fewer frames per chunk, more chunks). To keep a high fps over a long video, raise
  `chunk_seconds` and `server_frames` (frames per chunk) together; a watch that needs more
  than 64 chunks fails with a hint naming both values (1 h at 5 fps: 60 and 300).
  Chunks queue within one call, expect tens of seconds each. fps=1 suits "what happens";
  the default is 2 (the rate the Qwen3-VL/Cosmos family is trained at); 8-15 hunts
  flicker/glitches with targeted questions or expectations - above 2 fps that family's
  free-form narration gets less reliable.
- **Every catalog model reads native video**; off-catalog models on a host may be stills-only
  (they read a video as a single frame) - check `native video` in the model guide below
  before sending video to a non-default model.
- **Spatial resolution**: AISee sends media at source resolution (`look` extracts
  native-resolution frames; the only AISee-side downscale is the optional `scale` param on
  `watch`) - the model's preprocessor is the only implicit resizer. Each model's
  `Input resolution:` line below gives the exact still and per-video-frame pixel budgets;
  when fine text must survive (dense OCR), prefer a full-res still via `look` over a
  video frame.
- **Answer budgets are per kind and truncation is never silent.** Without an explicit
  `max_tokens`: `assert_visual` 1024, `watch` 4096 per chunk (its final cross-chunk
  synthesis gets the `look` budget), `look` 8192; reasoning models
  (always-on) and toggle models with thinking enabled both get 8192 everywhere (thinking counts
  against the same budget). A capped answer ends with
  `[truncated at N tokens]` and carries `truncated: true`; a truncated assert fails with a
  "verdict truncated" reason; `max_tokens_clamped: true` means a large media payload forced
  a smaller budget. Size `max_tokens` to the largest useful answer - it is a runaway bound,
  not a target.
- **Repetition and stability flags.** Degenerate repetition in answers is collapsed
  post-hoc (`deduped: N`); an A/B alternation between contradictory readings becomes one
  low-confidence line flagged `unstable: true`. Risky `watch` claims (specific titles,
  share-state stories) are auto-verified against a still frame: refuted claims are
  removed or replaced with a cannot-determine line, flagged `unstable: true`, and listed
  under `still_checks`. Video-mode answers can still invent content; confirm surprising
  claims against an extracted still.
- **Trust but verify verdicts.** When an `assert_visual` verdict is surprising, read its
  `reason`/`evidence` and consider a follow-up `look` before acting on it.
- **Model management is not available over MCP** (consumer capabilities only). If a model you
  need is not installed or will not start, ask the host operator.

## Models available on this host

Each entry shows its live state and serving configuration (context window, per-request media
budgets, concurrency). Consult strengths/weaknesses/pitfalls before choosing a non-default
model.

{{models}}

## Tips

- Pass `context` for domain knowledge the model cannot see ("the left panel is the scene tree").
- Results come from a VLM: it can be wrong on tiny text, precise counts, and exact numbers.
  Design checks so a false verdict gets caught (negative controls, evidence review).
- Tasks run in parallel up to each model's `concurrent inferences` setting; excess queues FIFO.
  Idle models auto-stop and transparently restart on the next query (expect a slow first call).
