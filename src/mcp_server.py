# Copyright (c) 2026 Mikhail Yurasov <me@yurasov.me>
# SPDX-License-Identifier: Apache-2.0

"""The AISee MCP server, served over streamable HTTP at /mcp on the API server.

A thin adapter over the REST API (the single code path): every tool maps to
consumer endpoints only, called over localhost. Nothing to install client-side:
point an MCP client at http://HOST:PORT/mcp (with the consumer bearer token when
auth is on). The tools authenticate internally with AISEE_API_TOKEN and
deliberately never pick up AISEE_ADMIN_TOKEN, so an agent connected over MCP
cannot install/uninstall/start/stop models. Media paths are resolved on this
host - the files must already exist here.
"""

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .client import Client

_INSTRUCTIONS = (
    "AISee gives you eyes and ears: send image/video/audio files and models on this GPU "
    "host answer. Vision: prefer `assert_visual` when you will branch on the outcome; "
    "`look` for open questions/OCR; `watch` for whole-video analysis. Audio: `transcribe` "
    "for speaker-attributed transcripts of recordings (audio files or videos with audio), "
    "`diarize` for who-spoke-when only. Query tools block until the answer is ready - a "
    "cold model can take minutes to load, so be patient or pass wait=false (watch/"
    "transcribe/diarize) and poll `get_task`. Media entries are either file paths on the "
    "AISee host, or 'sha256:<hex>' references to media uploaded from your machine via "
    "POST /v1/blobs on the same server (see the describe tool for the exact recipe). "
    "Model management is not available over MCP."
)

# stateless: every request is self-contained, so any number of agents can connect and the
# server survives restarts without session bookkeeping. Host-header (DNS-rebinding)
# checking is off: the API serves the LAN on any address and access is gated by the
# consumer bearer token instead.
mcp = FastMCP(
    "AISee", instructions=_INSTRUCTIONS, stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))


def _client() -> Client:
    # consumer capabilities only (never the admin token); talks to the local API,
    # so tool calls flow through the same REST path as every other client
    return Client(admin=False, autostart=False)


async def _run(fn, *args, **kw):
    # tools run on the server's own event loop and call the API over HTTP; a blocking
    # call here would deadlock the loop against itself, so hop to a worker thread
    return await anyio.to_thread.run_sync(lambda: fn(*args, **kw))


def _query(kind: str, media: list[str], params: dict, wait: bool = True) -> dict:
    c = _client()
    # drop unset optionals; thinking=false is a meaningful value (explicit disable)
    params = {k: v for k, v in params.items()
              if v is not None and (v is not False or k == "thinking")}
    tid = c.submit(kind, media, params)
    if not wait:
        return {"task_id": tid, "hint": "poll get_task(task_id) until status is terminal"}
    t = c.wait(tid)
    if t["status"] != "done":
        err = t.get("error") or {}
        return {"task_id": tid, "status": t["status"], "error": err.get("message"),
                **({"hint": err["hint"]} if err.get("hint") else {})}
    return {"task_id": tid, "status": "done", "result": t["result"],
            "timings": t.get("timings")}


@mcp.tool()
async def look(media: list[str], question: str, model: str | None = None,
               frames: int | None = None, fps: float | None = None, native: bool = False,
               context: str | None = None, max_tokens: int | None = None,
               thinking: bool | None = None) -> dict:
    """Ask a free-form question about image/video files (OCR, descriptions, "where is X").

    media: file paths on the AISee host, or 'sha256:<hex>' refs to media uploaded via
    POST /v1/blobs. Video is frame-sampled (frames/fps) unless native=true (video-capable
    models only). context: background the model cannot see in the pixels. thinking:
    enable/disable chain-of-thought on models with a thinking toggle (unset = the host's
    default, off unless configured on - describe says which; ignored by always-on
    reasoning models and plain models). Blocks until the answer is
    ready (a cold model may take minutes to load)."""
    return await _run(_query, "look", media,
                      {"question": question, "model": model, "frames": frames,
                       "fps": fps, "native": native, "context": context,
                       "max_tokens": max_tokens, "thinking": thinking})


@mcp.tool()
async def assert_visual(media: list[str], expectation: str, model: str | None = None,
                        frames: int | None = None, fps: float | None = None,
                        native: bool = False, context: str | None = None,
                        max_tokens: int | None = None,
                        thinking: bool | None = None) -> dict:
    """Verify an expectation about image/video files; returns {pass, reason, evidence}.

    media: host paths or 'sha256:<hex>' blob refs (see look). Prefer this over `look`
    whenever you will branch on the outcome (tests, gates). thinking: see look. Blocks
    until the verdict is ready."""
    return await _run(_query, "assert", media,
                      {"expectation": expectation, "model": model,
                       "frames": frames, "fps": fps, "native": native,
                       "context": context, "max_tokens": max_tokens,
                       "thinking": thinking})


@mcp.tool()
async def watch(video: str, question: str | None = None, expectation: str | None = None,
                model: str | None = None, fps: float | None = None,
                chunk_seconds: float | None = None, server_frames: int | None = None,
                context: str | None = None, max_tokens: int | None = None,
                thinking: bool | None = None, wait: bool = True) -> dict:
    """Analyze a whole video chunk by chunk (use for videos longer than ~1 minute).

    Give exactly one of question (returns per-chunk findings + a synthesized answer) or
    expectation (returns {pass, failing_ranges} with the time spans where it broke).
    video: a host path or a 'sha256:<hex>' blob ref (see look). fps sets temporal
    resolution (default 2; 1 for overviews; 8-15 hunts flicker with targeted questions or
    expectations - above 2, free-form narration gets less reliable). A shorter
    chunk_seconds gives each frame more detail; server_frames caps the frames per chunk
    (default: the model's frame budget). A watch takes at most 64 chunks: for a long video at
    a high fps, raise chunk_seconds and server_frames together (the error names the values,
    e.g. 1 h at 5 fps: chunk_seconds=60, server_frames=300). thinking: see look. Long videos
    take minutes: pass wait=false to get a task_id immediately and poll get_task."""
    if bool(question) == bool(expectation):
        return {"error": "give exactly one of question / expectation"}
    return await _run(_query, "watch", [video],
                      {"question": question, "expectation": expectation,
                       "model": model, "fps": fps, "chunk_seconds": chunk_seconds,
                       "server_frames": server_frames, "context": context, "max_tokens": max_tokens,
                       "thinking": thinking}, wait=wait)


@mcp.tool()
async def transcribe(media: str, diarize: bool = False, min_speakers: int | None = None,
                     max_speakers: int | None = None, num_speakers: int | None = None,
                     model: str | None = None, diarize_model: str | None = None,
                     wait: bool = True) -> dict:
    """Word-timestamped transcript of EVERY audio track/channel of an audio file or a
    video container; diarize=true additionally attributes speakers per lane.

    Each audio track - and each channel of a stereo/multi-channel track (stereo often
    encodes two separate feeds) - is transcribed as an independent mono lane; the
    result's `tracks` list has one entry per lane (label, text, segments). AISee does
    NOT interpret or merge lanes - that is the caller's job; lanes with identical
    audio are detected and marked duplicate_of instead of transcribed twice.
    Single-lane results also carry flat text/segments for convenience.
    media: a host path or a 'sha256:<hex>' blob ref (see look). min/max/num_speakers:
    per-lane diarization hints when the count is known. Full word timings land in the
    transcript.json artifact (GET /v1/tasks/{id}/artifacts/..., also per-lane
    .txt/.srt/.vtt, plus diarization RTTM when diarize=true); one-call downloads:
    GET /v1/tasks/{id}/archive (transcript-<id>.zip) and /results (results-<id>.json).
    Long recordings take minutes: pass wait=false and poll get_task."""
    return await _run(_query, "transcribe", [media],
                      {"diarize": diarize, "min_speakers": min_speakers,
                       "max_speakers": max_speakers, "num_speakers": num_speakers,
                       "model": model, "diarize_model": diarize_model}, wait=wait)


@mcp.tool()
async def diarize(media: str, min_speakers: int | None = None,
                  max_speakers: int | None = None, num_speakers: int | None = None,
                  model: str | None = None, wait: bool = True) -> dict:
    """Who spoke when (no transcript): speaker turns with timestamps, for EVERY audio
    track/channel lane of the file (see transcribe for the lane model). Pass
    min/max/num_speakers hints when the count is roughly known (long multi-party
    audio tends to over-split). Artifacts: per-lane diarization[-<lane>].rttm + JSON
    (GET /v1/tasks/{id}/artifacts/...); GET /v1/tasks/{id}/archive zips them all as
    diarize-<id>.zip, /results downloads the task as results-<id>.json."""
    return await _run(_query, "diarize", [media],
                      {"min_speakers": min_speakers, "max_speakers": max_speakers,
                       "num_speakers": num_speakers, "model": model}, wait=wait)


@mcp.tool()
async def list_models() -> list[dict]:
    """List installed models with live state (running/installed/loading) and defaults."""
    return await _run(lambda: _client().models())


@mcp.tool()
async def list_tasks(status: str | None = None, model: str | None = None) -> list[dict]:
    """List tasks, newest first (filters: status, model)."""
    return await _run(lambda: _client().tasks(status=status, model=model))


@mcp.tool()
async def get_task(task_id: str) -> dict:
    """Fetch one task: status, progress (step/detail/chunk), timings, result."""
    return await _run(lambda: _client().task(task_id))


@mcp.tool()
async def cancel_task(task_id: str) -> dict:
    """Cancel a queued or running task."""
    return await _run(lambda: _client().cancel(task_id))


@mcp.tool()
async def describe() -> str:
    """The MCP tool guide for this AISee host: tool usage, behavior to plan around, and the
    installed models with strengths/weaknesses/pitfalls. Read this before choosing a model."""
    return await _run(lambda: _client().describe(flavor="mcp"))


@mcp.tool()
async def health() -> dict:
    """API liveness + per-model state summary."""
    return await _run(lambda: _client().health())


def http_app():
    """The streamable-HTTP ASGI app serving /mcp internally; the API server mounts it at
    the root (so there is no /mcp -> /mcp/ redirect) and must run
    mcp.session_manager.run() in its lifespan."""
    return mcp.streamable_http_app()
