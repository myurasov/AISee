# AISee <!-- omit in toc -->

- [What Is AISee?](#what-is-aisee)
- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Steps](#steps)
- [Quick Start](#quick-start)
- [Installing Models](#installing-models)
  - [Built-In Catalog](#built-in-catalog)
  - [Other Models](#other-models)
- [REST API](#rest-api)
  - [Server](#server)
  - [Reference](#reference)
  - [Authentication](#authentication)
- [MCP Server](#mcp-server)
- [Agent Files](#agent-files)
- [Credentials](#credentials)
- [Local Data](#local-data)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## What Is AISee?

AISee is a tool that gives AI agents eyes and ears. It serves vision-language and audio (ASR +
diarization) models in docker containers on a GPU host and answers questions about images, video,
and audio files, over a CLI, a REST API, or an MCP server.

There are five kinds of queries:

- `look` - free-form question, returns text. OCR, descriptions, "where is the button".
- `assert` - an expectation to verify, returns `{pass, reason, evidence}`. Meant for visual
  regression and e2e checks; the CLI exit code follows the verdict.
- `watch` - whole-video analysis, chunk by chunk, at a chosen fps (default 2, the rate the
  Qwen3-VL/Cosmos family is trained at; higher rates suit targeted checks like flicker
  hunting). Given an expectation it
  returns per-chunk verdicts and `failing_ranges` (the time spans where it broke); given a
  question it returns per-chunk notes and a synthesized answer for the whole video.
- `transcribe` - word-timestamped transcript of EVERY audio lane of a recording (an audio
  file, or a video container's audio); `diarize: true` (CLI `--diarize`) adds per-lane
  speaker attribution. A lane is one audio track or one channel of a stereo/multi-channel
  track (stereo often encodes two separate feeds); AISee never interprets or merges lanes -
  that is the consumer's job - and bit-identical lanes (equal decoded PCM) are detected and processed once.
  Rendered per-lane transcripts (`.txt/.srt/.vtt` + full JSON, plus RTTM when diarization
  was on) are downloadable artifacts - one by one, or zipped via `aisee task download`
  (which also saves the full task as `results-<id>.json`, for every task kind).
- `diarize` - who spoke when: speaker turns with timestamps per lane, no transcript.
  Downloads the same way (`diarize-<id>.zip`: per-lane RTTM + JSON).

The CLI is a thin client of the REST API, so there is a single code path: anything the CLI does
can be done with curl, and both feed the same task queue. All queries are asynchronous - you get
a task id back and poll it; progress like "model is loading" or "chunk 3/12" is visible per task.

## Installation

### Prerequisites

- Linux GPU host with an NVIDIA GPU
- [docker](https://docs.docker.com/engine/install/) +
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [ffmpeg](https://ffmpeg.org/download.html) (includes ffprobe; `apt install ffmpeg`)
- [Python](https://www.python.org/downloads/) 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [HuggingFace token](https://huggingface.co/settings/tokens) for gated models
- [NGC API key](https://org.ngc.nvidia.com/setup/api-keys) if serving images come from nvcr.io

### Steps

Get the source onto the host (git clone or rsync), then:

```bash
cd ~/aisee
uv sync                        # .venv from uv.lock, aisee installed editable

./aisee install                # checks docker/nvidia/ffmpeg, creates ~/.aisee
./aisee creds set HF_TOKEN     # hidden prompt; lands in ~/.aisee/credentials.json
./aisee creds set NGC_API_KEY  # only if you pull nvcr.io images
```

`./aisee` at the repo root runs the venv'd CLI from anywhere, and bootstraps `.venv` itself on
first use, so the explicit `uv sync` is optional. Symlink it into `~/.local/bin` if you want it
on PATH.

`./aisee uninstall` removes everything AISee put on the host; `--keep-cache` preserves the
downloaded weights.

## Quick Start

```bash
./aisee model install qwen4-35b-a3b
./aisee assert shot.png -e "the Start button is visible and enabled"
```

The first query starts the API daemon and the model container by itself. Weights download on
first load - the task sits in `model_loading` while that happens, which can be a while for the
big models. The first installed model becomes the default.

More examples:

```bash
./aisee look shot.png -q "What error message is shown?"
./aisee look page.png -q "Where is the search box?" --model qwen3-5-9b
./aisee assert run.mp4 -e "the app launches into the main menu" --native
./aisee watch run.mp4 -e "the frame counter increases monotonically" --fps 8
./aisee watch run.mp4 -q "describe what the user does" --fps 2
./aisee transcribe meeting.mp4                      # transcript only (every audio lane)
./aisee transcribe meeting.mp4 --diarize --max-speakers 5   # + speakers per lane
./aisee diarize meeting.wav
./aisee status
```

Video can be sent as sampled frames (`--frames N` spread evenly, or `--fps R`) or as the video
itself (`--native`, for models that support it). `--context "..."` / `--context-file f.txt`
passes background the model can't see in the pixels ("the left panel is the scene tree").
`--no-wait` prints the task id and returns; `aisee task show <id>` polls it later. The task id,
progress, timing summaries and `FAILED:` lines (plus a `hint:` when the server has one) go to
stderr, so stdout holds only the answer, JSON or transcript - safe to redirect or parse.

## Installing Models

```bash
./aisee model install <catalog-slug or HF-id> [--gpu-frac F --image I --port P --idle-timeout S --arg X]
./aisee model list | start <slug> | stop <slug> | logs <slug> | default <slug> | remove <slug>
```

`install` only writes a registry entry (`~/.aisee/models/<slug>.toml`) and picks a port; the
download happens on first start. `stop` frees the GPU but keeps weights and config. `remove`
drops the entry; weights stay in the shared cache.

### Built-In Catalog

The built-in catalog covers seven vision models and two audio models, measured on a DGX Spark
GB10 (2026-07 / 2026-08; all re-validated on 1.1; the three Qwen3.5-family entries benchmarked
2026-09 on GB10 and RTX PRO 6000 against the models they replaced; Qwen4 added 2026-12 and
benchmarked on both against the 3.6). The Qwen3.x models and Cosmos-Reason2 serve from the NGC
vLLM 26.08 image (vLLM 0.27.1), Qwen4 from vLLM's own `vllm/vllm-openai:qwen4` image (vLLM main,
until a release carries it), the Cosmos3 models from vllm-omni images, and the audio models from
locally built images. Installing by slug applies the serving flags each one needs:

| Slug | GPU memory | Context | Notes |
|---|---|---|---|
| `qwen4-35b-a3b` | 48 GiB + ~23 GiB host RAM | 256k | the default (since 1.2.1): Qwen4 (2026-12), served FP8: same MoE shape (~3B active) and thinking switch as the 3.6 in ~30 GiB less GPU memory; level with it on AISee's benchmark (RTX PRO 6000 and GB10), ahead on the public suites with thinking on (0.89 vs 0.84) with a third of the thinking tokens; weaker at counting; keeps its 20B n-gram table in host RAM; vLLM's qwen4 image |
| `qwen3-6-35b-a3b` | 78 GiB | 256k | the default before 1.2.1: MoE (~3B active), thinking per call; beat both Qwen3-VL-30B-A3B checkpoints it replaced (+5 points on AISee's items with thinking off, same per-token speed); hybrid attention (small KV cache) |
| `qwen3-8-27b` | 76 GiB | 256k | dense and deeper, thinking per call: as accurate as the Qwen3-VL-32B it replaced, video prefill ~3.7x faster on GB10; still ~27 s per assert on GB10 |
| `qwen3-5-9b` | 32 GiB | 256k | small dense 9B with thinking per call, served with MTP speculative decoding (its own draft head: ~20% faster calls, same answers); 6-12 points above the Nemotron-Nano-12B-VL it replaced |
| `cosmos-reason2-8b` | 66 GiB | 256k | temporal / physical video reasoning |
| `cosmos3-nano` | 72 GiB | 256k | video reasoning with correct OCR; ~9 min cold load; omni serving image |
| `cosmos3-super` | 102 GiB | 256k/128k | the 64B omnimodel's 32B Reasoner tower only (no generation); 256k on GB10, 128k on 96 GB; ~130 GB first download; needs a vLLM >= 0.24 image |
| `parakeet-tdt-0.6b-v3` | 7 GiB | audio | ASR default: 25 languages incl. Russian, word timestamps, 40-320x realtime, no hallucination loops |
| `pyannote/speaker-diarization-3.1` | 4 GiB | audio | diarization default: unbounded speaker count, ~25x realtime (HF-gated: accept 3 repo licenses) |

**Retired in 1.1.0b1** (benchmarked against the Qwen3.5 family and replaced):
`qwen3-vl-30b-a3b-instruct` and `qwen3-vl-30b-a3b-thinking` (successor `qwen3-6-35b-a3b`),
`qwen3-vl-32b-instruct` (`qwen3-8-27b`), `nvidia-nemotron-nano-12b-v2-vl-nvfp4-qad`
(`qwen3-5-9b`). A host that has one installed keeps serving it with its old settings, and
installing one by slug still works, with a note naming the successor. To move a host over:
`aisee model install <successor>`, `aisee model default <successor>`, then
`aisee model remove <old>` (weights stay in the shared cache until you delete them).

Each catalog model states an **absolute GPU-memory requirement in GiB** (weights + ~4 GiB
runtime + a KV-cache pool sized for ~2.5 full contexts where affordable), so the sizing is
portable across GPUs. At `model install` time the requirement is adapted to the detected
GPU: the serving fraction becomes `mem_gib / GPU memory` (capped at 0.97 on discrete cards
and 0.92 on unified-memory systems, where the GPU pool is also system RAM and the reserve
keeps the OS and the small audio models alive), and the context window is the largest size -
up to the checkpoint's native limit - whose KV cache fits inside that slice. The Qwen
and Cosmos families serve with an **fp8 KV cache** (halves KV cost; validated with exact-OCR
and deep needle-retrieval tests with no quality loss), which is what makes their native
**256k contexts** affordable. The three Qwen3.5-family entries (`qwen3-6-35b-a3b`,
`qwen3-8-27b`, `qwen3-5-9b`) are hybrids - only every 4th layer keeps a KV cache - and
think or not per call: pass `thinking` on a look / assert / watch (`--thinking` on the CLI);
calls without it follow `defaults.thinking` in config.toml (off unless set to true). Their thinking-on sampling
(temperature 0.6 and the checkpoint's own top-p / top-k) can be tuned per host with a
`thinking_sampling = { temperature = 1.0, presence_penalty = 1.5 }` table in the model's TOML
(a reinstall rewrites the TOML and drops it). On the known tiers: **GB10** (~120 GiB unified) serves the
whole catalog at 256k; a **96 GB** discrete card serves everything at 256k except the
dense-KV `cosmos3-super` (128k there); a **48 GB** card fits the models with up to ~37 GiB
of weights (`qwen3-5-9b`, `cosmos-reason2-8b`, `cosmos3-nano`, the FP8 `qwen4-35b-a3b`), while
the big BF16 Qwens (52-67 GiB weights) do not fit at all (install warns). `qwen4-35b-a3b` also
keeps ~23 GiB of host RAM outside its GPU slice (mostly its n-gram table): the start check counts it
against free host RAM on discrete GPUs and against the shared pool on unified ones, where its
serving fraction includes the table (vLLM counts it there). A model start
is refused up front - with a GiB message - when the requirement does not fit next to the
already-running models (plus a system reserve), or when the GPU's actually-free memory says
otherwise (measured margins: a large load must leave 10 GiB free on unified hosts, audio
engines 3 GiB, discrete GPUs 2 GiB). On unified hosts a large model is also refused while
audio jobs are in flight - the cold load would starve them; retry when they finish. Media budgets: max_images is sized per model so a full batch of 1080p stills fills the context (~2-3.3k tokens per still depending on the preprocessor - e.g. 60 for the Qwen/Cosmos families at 128k); video is 1 per request, sampled up to the model's frame budget (default 96 - a cap, not a quota: a short clip sends only the frames it has; on the Qwen3-VL/Cosmos family all frames of a video share one ~12k-token budget, so a 1080p frame keeps ~1344x768 at 24 frames and ~672x384 at 96). Execution mode is also per-GPU:
unified-memory systems serve with `--enforce-eager` (CUDA graphs measured slower there), and
a GB10 reads each checkpoint shard into memory before loading it once the weights are cached
(`--safetensors-load-strategy eager`: vLLM's default memory-mapped load is page-fault bound
there - a 51 GiB model's weights took ~5.5 min instead of ~1 min); discrete GPUs keep CUDA
graphs (3-4x faster) and vLLM's default loading. Each model runs up to `concurrency` inferences
in parallel (default 3; vLLM batches them) - concurrent bursts gain ~1.4-2x and `watch`
chunks are processed in parallel. The container's vLLM sequence cap is sized from
`concurrency` when it starts (concurrency squared, 16-256), so raising `concurrency` above 4
takes a `model stop`. Context length is the
expensive knob - vLLM reserves KV-cache memory for the full `max_model_len` inside the model's
`gpu_frac` slice, so raising it costs GPU memory even for short requests; override with
`--max-model-len` / `--gpu-frac` at install.

**Audio models** are first-class citizens of the same lifecycle: install/remove/start/stop/
logs/default, the same registry TOMLs, idle-timeout unload, and auto-load on first use all work
identically. They differ in serving: instead of vLLM they run small FastAPI apps in locally
built images (`aisee/audio-nemo`, `aisee/audio-pyannote`; built automatically from
`res/serving/` on the first start, ~10-20 min one-time), sized honestly (7 + 4 GiB) so
they co-reside comfortably next to a vision model. The ASR app keeps that size at any
recording length: bf16 weights, word timestamps without NeMo's alignment buffers, and long
recordings in overlapping 5-minute windows (peak ~3.4 GiB in PyTorch, ~4.2 GiB for the
process, up to 2.5 hours; the same word error rate as whole-file transcription). On
unified-memory hosts its PyTorch allocator is also capped at its `mem_gib` less 1 GiB, so a
runaway job fails with an error instead of starving the host. Both containers
GPU-gate at startup: if inference is not actually running on CUDA (the classic ARM64 failure
mode is a silent CPU fallback), the container exits loudly instead of serving 30-120x slower.
The first model installed for a capability becomes that capability's default
(`defaults.default_transcribe_model` / `default_diarize_model` in config.toml). The pyannote
weights are HF-gated: the host's HF_TOKEN account must have accepted the license forms on
`pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0`, and
`pyannote/wespeaker-voxceleb-resnet34-LM`.

### Other Models

Beyond the catalog, any model works that the serving image's **vLLM can run as a multimodal
chat model** - i.e. it accepts OpenAI-style `chat/completions` with `image_url` content parts.
In practice that is the Qwen-VL family and its derivatives (Holo, UI-TARS), InternVL, Pixtral,
Gemma 3, LLaVA-style models, NVIDIA's Cosmos/Nemotron VL models, and most other open VLMs -
see the [vLLM supported-models list](https://docs.vllm.ai/en/latest/models/supported_models.html)
for the image in use.

Install by HF id and pass whatever serving flags the model needs:

```bash
./aisee model install org/Model --gpu-frac 0.3 --arg=--enforce-eager --arg=--trust-remote-code
```

Things to know when going off-catalog:

- **Video**: `--native` and `watch` need vLLM `video_url` support for that architecture
  (Qwen-VL, Cosmos, Nemotron-VL have it; grounding-tuned 7Bs like Holo/UI-TARS read a clip as a
  single frame). Frame-based queries (`--frames`/`--fps`) work with any image-capable model.
- **Reasoning models** (answers arrive in `reasoning_content`): handled automatically; give them
  `--max-tokens 2048`.
- **Quantized checkpoints** (NVFP4/FP8/AWQ): vLLM auto-detects the quantization from the
  checkpoint - don't pass `--quantization`.
- **Custom code models**: add `--arg=--trust-remote-code`. On a catalog slug, `--arg` replaces
  the catalog's serving flags rather than adding to them - edit the TOML's `extra_args` instead.
- **Different serving image**: `--image` swaps the container image per model (e.g. an
  architecture only supported by a newer vLLM or a vendor build) and pins it there; models
  installed without it follow each release's default image. nvcr.io images need the NGC key.
- Per-request budgets: max_images sized so 1080p stills fill the context (install default 16;
  see the catalog notes), 1 video (up to `video_frames` server-sampled frames, default 96);
  AISee's frame sampling respects them. There is no hard video-length
  limit - only temporal resolution (the frame budget spread over the clip); use `watch` for
  long videos.

Several models can be installed at once, and models co-reside whenever their GiB requirements
fit together (the small audio pair, ~11 GiB, runs comfortably next to the default VLM; two
large VLMs generally do not fit). A start that would not fit next to the running models -
by the models' stated GiB requirements plus a system reserve, or by the GPU's actually-free
memory - is refused up front with a clear GiB-denominated error (HTTP 409) instead of letting
the container crash-loop. To co-locate more, lower `--gpu-frac` / `--max-model-len` per model
at install. Tasks queue FIFO per model, with up to `concurrency` running at once.

A model idle longer than its `idle_timeout` (default 3600 s, `0` disables) is stopped
automatically to free the GPU. The next query targeting it starts it again; the task reports
`model_loading` in the meantime.

## REST API

### Server

```bash
./aisee api start [--port N] [--host 0.0.0.0|127.0.0.1]
./aisee api stop | status
```

`--port` and `--host` persist to `~/.aisee/config.toml`. `0.0.0.0` (the default) serves the LAN,
`127.0.0.1` is local-only. The CLI starts the daemon on demand; `--no-autostart` disables that.

### Persistent installation (start at boot)

`api start` spawns a one-off daemon that dies with the host. For a server that survives
reboots, run the same entry point under systemd. Model containers already come back on their
own (`--restart unless-stopped`), so only the API needs a unit. Preferred - a **system unit**
(requires sudo; picks up the user's `docker` group membership at start):

```ini
# /etc/systemd/system/aisee-api.service
[Unit]
Description=AISee REST API server
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
User=<user>
ExecStart=/home/<user>/aisee/.venv/bin/python -P -m aisee.server
WorkingDirectory=/home/<user>/.aisee
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now aisee-api
```

Without sudo, a **user unit** (`~/.config/systemd/user/aisee-api.service`, same `[Service]`
minus `User=`, `WantedBy=default.target`) plus `loginctl enable-linger <user>` works - with
one caveat: the systemd user manager freezes its group list when it starts, so if the user
was added to the `docker` group after that, the API cannot reach the docker socket until the
manager restarts (symptom: every model reports `installed` while its container runs; check
with `systemd-run --user --pipe id`). The system unit does not have this problem.

Once under systemd, `./aisee api stop && ./aisee api start` silently does nothing (stop finds
no pidfile because systemd owns the process; start sees the healthy API and returns) - restart
with `systemctl restart aisee-api` (or `systemctl --user restart aisee-api`) instead. Logs move
to `journalctl -u aisee-api`.

The CLI also works from other machines - `--server http://HOST:PORT` or
`export AISEE_SERVER=http://HOST:PORT` - media files are uploaded with the request.

### Reference

Everything is under `/v1`; OpenAPI schema at `/openapi.json`.

| Method + path | Auth | Purpose |
|---|---|---|
| `GET /v1/describe` | open | self-description written for LLM consumers: endpoints with examples, task lifecycle, installed models with strengths/weaknesses/pitfalls. Markdown, `?format=json` for structured, `?flavor=mcp` for the MCP tool guide |
| `GET /v1/health` | open | liveness + model states |
| `GET /v1/gpu` | consumer | live GPU utilization/memory/power/temperature |
| `GET /v1/models` | consumer | registry with state, port, idle_timeout, last_used, default |
| `GET /v1/catalog` | consumer | built-in catalog with installed flags |
| `GET /v1/tasks/{id}/artifacts` | consumer | derived outputs (transcripts, RTTM); `/{name}` downloads one |
| `GET /v1/tasks/{id}/results` | consumer | full task object as a `results-<id>.json` download |
| `GET /v1/tasks/{id}/archive` | consumer | all artifacts zipped: `transcript-<id>.zip` / `diarize-<id>.zip` (audio kinds only) |
| `GET /v1/config` | consumer | effective global configuration (api + defaults) |
| `POST /v1/tasks` | consumer | submit, returns `{id}`. Multipart: `files` + `params` (JSON string); or plain JSON with `media_paths` for files already on the host |
| `GET /v1/tasks` | consumer | list, filters `?status=` `?model=` |
| `GET /v1/tasks/{id}` | consumer | status, progress, timings, result |
| `DELETE /v1/tasks/{id}` | consumer | cancel |
| `GET /v1/tasks/{id}/media` | consumer | media facts per file: kind, dimensions, duration, frames, size |
| `GET /v1/tasks/{id}/media/{i}` | consumer | download the task's i-th media file (`/thumb` for a JPEG thumbnail) |
| `GET /v1/blobs/{sha256}` | consumer | upload-dedup probe: `{exists, size}` |
| `POST /v1/blobs` | consumer | upload media into the content store without a task |
| `POST /v1/models` | admin | install (`{"name": <catalog slug or HF id>, ...overrides}`) |
| `DELETE /v1/models/{slug}` | admin | uninstall (weights stay cached) |
| `POST /v1/models/{slug}/start`, `/stop` | admin | lifecycle (non-blocking) |

```bash
curl -s -X POST http://HOST:PORT/v1/tasks \
  -F files=@screenshot.png \
  -F 'params={"kind":"assert","expectation":"the Start button is visible"}'
# {"id":"3f2a..."}
curl -s http://HOST:PORT/v1/tasks/3f2a...
```

A task moves through `queued`, `preparing_media`, `model_loading` (only when cold), `running`,
and ends `done`, `failed`, or `canceled`. `timings` breaks out `model_load_s`, `media_prep_s`,
`inference_s`, and (once finished) `total_s` - wall-clock from submission to the terminal
state, also shown in the console's tasks table.

Uploads are deduplicated: media is stored content-addressed by the SHA-256 of the file bytes
(kept for `blob_ttl_hours`, default 24 h; reuse refreshes it), and a media entry can be
`"sha256:<hash>"` instead of a file - probe with `GET /v1/blobs/{sha256}` first (hash via
`sha256sum` / `shasum -a 256` / python `hashlib`). The CLI and the web console negotiate this
automatically, so re-submitting the same video skips the upload; `POST /v1/blobs` uploads
media without creating a task (this is also how remote MCP clients get local files to the
server).

### Authentication

Auth is off by default. Two optional bearer tokens split access into roles:

- `AISEE_API_TOKEN` (**consumer**): guards the query/read endpoints - submitting and reading
  tasks, listing models/catalog/GPU stats. Hand this one to agents and users of the service.
- `AISEE_ADMIN_TOKEN` (**admin**): guards model management (install/uninstall/start/stop).
  Accepted on consumer endpoints too, so an admin needs only one token.

With only the consumer token set, it guards everything (single-token mode). With both set, a
consumer token on an admin endpoint gets `403`; a missing or wrong token gets `401`. The
console (`/`), `/v1/describe`, and `/v1/health` are always open.

```bash
./aisee creds set AISEE_API_TOKEN     # consumer token
./aisee creds set AISEE_ADMIN_TOKEN   # admin token
```

Tokens set through `creds set` apply immediately (the store is read per request); tokens set
as environment variables of the daemon require a restart. The CLI picks tokens up from env or
the creds store on its own (admin preferred when present; `--token` overrides). Unset the
credentials to go open again.

## MCP Server

The API server also speaks MCP (Model Context Protocol, streamable HTTP) at
`http://HOST:PORT/mcp` - nothing to install on the client, point an agent harness (Claude
Code, Cursor, etc.) at the URL. It exposes AISee as native tools: `look`, `assert_visual`,
`watch`, `transcribe`, `diarize`, `list_models`, `list_tasks`, `get_task`, `cancel_task`,
`describe`, `health`. It is
a thin adapter over the same REST API and intentionally carries **consumer capabilities
only** - model management is not reachable over MCP.

Register it in an MCP client config:

```json
{
  "mcpServers": {
    "aisee": {
      "type": "http",
      "url": "http://HOST:PORT/mcp",
      "headers": { "Authorization": "Bearer <consumer token>" }
    }
  }
}
```

The `headers` entry is only needed when auth is enabled; `/mcp` is guarded like any consumer
endpoint. Query tools block until the result is ready (a cold model can take minutes);
`watch` accepts `wait=false` to return a task id for polling with `get_task`. Media paths
are resolved **on the AISee host** - the files must already exist there (transfer them
first, or use the REST API, which uploads).

## Agent Files

Two ready-made role instructions for AI agents live at the repo root:

- [`aisee.consumer.agent.md`](aisee.consumer.agent.md) - for agents that *use* AISee to see:
  query kinds, CLI/REST/MCP access, behavior to plan around, limitations.
- [`aisee.admin.agent.md`](aisee.admin.agent.md) - for agents that *operate* an AISee host:
  installing AISee locally or on a remote machine, tokens, model and server management,
  troubleshooting.

## Credentials

There is no credentials file in the repo. Lookup order: environment variable, CLI parameter,
`~/.aisee/credentials.json`, interactive prompt (hidden input, offers to save). Manage the store
with `./aisee creds set|unset|list`; `list` masks values. Keys used: `HF_TOKEN`, `NGC_API_KEY`,
`AISEE_API_TOKEN`. The server never prompts - a task that needs a missing credential fails with
a hint instead.

## Local Data

Everything AISee puts on the host, by who creates it:

**`uv sync` (or the launcher's first run)** creates `.venv/` inside the source checkout - the
Python environment with aisee and its dependencies (fastapi, uvicorn, httpx, pydantic,
python-multipart, mcp). Nothing outside the checkout.

**`./aisee install`** creates the state directory `~/.aisee/` (override with `AISEE_HOME`):

```
~/.aisee/
  config.toml          # api host/port, defaults (fps, idle_timeout, task retention, blob TTL)
  credentials.json     # HF/NGC/API tokens, 0600; written by `creds set` or prompts
  models/<slug>.toml   # per-model serving config: image, port, mem_gib/gpu_frac, vllm args
  hf-cache/            # shared model-weights cache, mounted into every container;
                       #   by far the biggest item (tens of GB per model)
  cache/jit/<image>-<id>/  # kernel caches kept across model restarts, per image build (Triton
                       #   kernels, FlashInfer autotune results, CUDA's PTX JIT cache; NGC
                       #   vLLM and vllm-omni images only; typically a few hundred MB each,
                       #   the CUDA part capped at 1 GiB)
  tasks/tasks.db       # sqlite task store (statuses, progress, timings, results)
  tasks/blobs/         # content-addressed uploads (sha256-named; upload dedup); GC'd
                       #   after blob_ttl_hours (default 24), refreshed on reuse
  tasks/media/<id>/    # per-task media (hardlinks into blobs/) + derived frames/chunks;
                       #   GC'd with the task after task_ttl_hours (default 24); folders
                       #   no task owns go once older than the TTL and 1 h, still-check
                       #   scratch after 1 h; the API log reports what each GC run freed
  logs/api.log         # API daemon log
  run/api.pid          # daemon pidfile
```

It installs nothing system-wide: docker, the NVIDIA toolkit, and ffmpeg are prerequisites it
only checks for.

**`./aisee model start` (or the first query)** pulls the model's serving image into the docker
image store (`nvcr.io/nvidia/vllm` is ~20 GB, shared by most catalog models) and runs one
container per model, named `aisee-<slug>`. Weights download into `hf-cache/` on the first load.

**`./aisee uninstall`** stops and removes all `aisee-*` containers and deletes `~/.aisee/`
(`--keep-cache` spares `hf-cache/` and `cache/`: the weights and kernel caches). The model
containers run as root, so the files they wrote (downloaded weights, kernel caches) are
root-owned; uninstall removes what it can and prints the `sudo rm -rf ...` that finishes the
job. It does not touch the docker images, the source checkout,
or `.venv` - remove those by hand (`docker rmi ...`, `rm -rf ~/aisee`) if you want a clean host.

## Troubleshooting

- Task sits in `model_loading`: normal on first use (weights download, tens of GB) and after an
  idle unload (about 2 min to reload). `./aisee model logs <slug>` tails the vLLM log.
- `failed` with "Free memory ... is less than desired": something else holds the GPU. Stop it
  (`./aisee model stop <slug>`, or whatever non-AISee container is running) and retry.
- HF 403 on a gated model: the token's account must accept the license on the model page first.
- `failed to discover GPU vendor from CDI` (docker cannot see the GPU): the NVIDIA Container
  Toolkit is missing or unconfigured - install it, then `sudo nvidia-ctk runtime configure
  --runtime=docker && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo
  systemctl restart docker`. `./aisee install` checks for this.
- Reasoning models (cosmos family) answering empty or unparseable: handled by a fallback, but
  give them room - `--max-tokens 2048`.
- "Could not open video stream" server-side: shouldn't happen through AISee (video is re-encoded
  to MJPEG-AVI exactly because serving containers often lack H.264), but raw H.264 sent by hand
  will do this.
- After updating the source: `uv sync`, then restart the API - `./aisee api stop && ./aisee api
  start`, or `systemctl restart aisee-api` on a persistent (systemd) install, where the
  stop/start pair silently no-ops. A running daemon keeps executing the old code.

## License

[Apache 2.0](LICENSE)
