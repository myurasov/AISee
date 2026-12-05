# Copyright (c) 2026 Mikhail Yurasov <me@yurasov.me>
# SPDX-License-Identifier: Apache-2.0

"""ASR serving app (NeMo Parakeet family) - runs inside the aisee audio-nemo image.

One resident model, one inference at a time (GPU discipline: unified-memory hosts
OOM the OS under concurrent heavy jobs). Startup is GPU-gated: the model must sit
on CUDA and transcribe a 10 s probe fast, else the process exits nonzero so the
host's wait_ready surfaces the failure loudly instead of a silent CPU fallback.

A job's GPU memory does not grow with the recording: bf16 weights, timestamps without
NeMo's alignment logits, and recordings longer than WINDOW_S transcribed in overlapping
windows. Measured on Parakeet TDT 0.6B v3 (2026-12): 3.5-4.7 GiB reserved at any length
up to 153 min, against 41 GiB for 60 min with whole-file fp32 and NeMo's default
timestamps; word error rate on a read audiobook unchanged (3.3-3.4%).
"""

import argparse
import gc
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import traceback
import wave

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
args = ap.parse_args()

import torch  # noqa: E402  (container torch, sm_121-native)

if not torch.cuda.is_available():
    print("FATAL: CUDA not available in the serving container", flush=True)
    sys.exit(3)

GIB = float(1 << 30)
# set by aisee on unified-memory hosts, where the GPU pool is the host's RAM: a ceiling on
# PyTorch's allocator, so a job that outgrows it fails with an out-of-memory error instead
# of starving the host (the CUDA context comes on top)
CAP_GIB = float(os.environ.get("ASR_MEM_CAP_GIB") or 0)
if CAP_GIB > 0:
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, CAP_GIB * GIB / torch.cuda.mem_get_info()[1]))

import nemo.collections.asr as nemo_asr  # noqa: E402
from nemo.collections.asr.models.rnnt_models import EncDecRNNTModel  # noqa: E402
from omegaconf import open_dict  # noqa: E402

print(f"loading {args.model} ...", flush=True)
t0 = time.time()
MODEL = nemo_asr.models.ASRModel.from_pretrained(model_name=args.model,
                                                 map_location=torch.device("cpu"))
# bf16 halves every activation; it changed 1-3 words in ~2,000 against fp32. Cast before the
# move, so the GPU never holds (or caches) the fp32 copy
MODEL = MODEL.to(torch.bfloat16).cuda().eval()
print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

# TDT word times come from token durations. NeMo 2.5.3's transcribe(timestamps=True) also
# switches on preserve_alignments, which keeps a logits buffer per frame (~10 GiB per hour
# on the GPU, then ~18 GiB per hour in host RAM) that the timestamps never read (NeMo 2.6
# dropped it). So timestamps on and alignments off, set once, and jobs go through the
# transcription mixin, which skips the RNNT override that turns alignments back on.
_RNNT = isinstance(MODEL, EncDecRNNTModel)
if _RNNT:
    with open_dict(MODEL.cfg.decoding):
        MODEL.cfg.decoding.compute_timestamps = True
        MODEL.cfg.decoding.preserve_alignments = False
    MODEL.change_decoding_strategy(MODEL.cfg.decoding, verbose=False)

# Longer recordings go in equal full-attention windows of at most WINDOW_S (attention grows
# with the square of the input, and the first subsampling convolution runs over a whole
# input at once) that overlap by OVERLAP_S; each window keeps the words that start between
# the midpoints of its overlaps, so no word is cut or counted twice. 5- and 10-min windows
# and whole files scored the same word error rate; 5 min needs half the memory of 10.
WINDOW_S = 300.0
OVERLAP_S = 16.0
_lock = threading.Lock()


class OutOfMemory(Exception):
    """A job ran out of GPU memory; args[0] is the 507 body."""


def _wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _write_probe_wav(path: str, seconds: float = 10.0, sr: int = 16000) -> None:
    """Synthetic speech-band probe (chirpy tone bursts) - content does not matter,
    only that the encoder+decoder run end to end on the GPU."""
    n = int(seconds * sr)
    frames = bytearray()
    for i in range(n):
        t = i / sr
        env = 1.0 if (t % 1.0) < 0.6 else 0.05
        v = 0.3 * env * math.sin(2 * math.pi * (180 + 90 * math.sin(t * 2)) * t)
        frames += struct.pack("<h", int(v * 32767))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))


def _windows(dur: float) -> list[tuple[float, float]]:
    """(start, end) seconds of equal windows of at most WINDOW_S covering the recording."""
    if dur <= WINDOW_S:
        return [(0.0, dur)]
    n = math.ceil((dur - OVERLAP_S) / (WINDOW_S - OVERLAP_S))
    step = (dur - OVERLAP_S) / n
    return [(k * step, min(dur, (k + 1) * step + OVERLAP_S)) for k in range(n)]


def _cut(path: str, spans: list[tuple[float, float]], folder: str) -> list[str]:
    """Write each window of the WAV to its own file."""
    out = []
    with wave.open(path, "rb") as src:
        sr = src.getframerate()
        for k, (a, b) in enumerate(spans):
            src.setpos(int(a * sr))
            frames = src.readframes(int(b * sr) - int(a * sr))
            p = os.path.join(folder, f"w{k:03d}.wav")
            with wave.open(p, "wb") as dst:
                dst.setparams(src.getparams())
                dst.writeframes(frames)
            out.append(p)
    return out


def _decode(files: list[str]) -> list:
    """One hypothesis per file, with word times in seconds; one call for all windows."""
    with torch.inference_mode():
        if _RNNT:
            return super(EncDecRNNTModel, MODEL).transcribe(
                audio=files, batch_size=1, return_hypotheses=True, timestamps=True,
                verbose=False)
        return MODEL.transcribe(files, batch_size=1, return_hypotheses=True,
                                timestamps=True, verbose=False)


def _stitch(spans: list[tuple[float, float]], hyps: list) -> list[dict]:
    words = []
    for k, ((a, b), h) in enumerate(zip(spans, hyps)):
        lo = a + OVERLAP_S / 2 if k > 0 else -math.inf
        hi = b - OVERLAP_S / 2 if k < len(spans) - 1 else math.inf
        for w in (getattr(h, "timestamp", None) or {}).get("word") or []:
            start = float(w["start"]) + a
            if lo <= start < hi:
                words.append({"word": w.get("word", ""), "start": round(start, 3),
                              "end": round(float(w["end"]) + a, 3)})
    return words


def _segments(words: list[dict]) -> list[dict]:
    """Sentence segments, split where NeMo splits them (after a word ending in . ? !)."""
    segs, cur = [], []
    for w in words:
        cur.append(w)
        if w["word"].endswith((".", "?", "!")):
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [{"start": s[0]["start"], "end": s[-1]["end"],
             "text": " ".join(w["word"] for w in s)} for s in segs]


def _release(failed: bool) -> None:
    """Hand a job's GPU memory back. NeMo's CUDA-graph decoder keeps its state between calls,
    sized by the longest input so far - a few MiB at the window length, so it stays: each
    rebuild leaks ~18 MiB of captured graph memory (NeMo 2.5.3). After a failed job it may be
    half-built, so it goes."""
    if failed:
        try:
            MODEL.decoding.decoding.decoding_computer.reset_cuda_graphs_state()
        except AttributeError:
            pass  # no CUDA-graph decoder in this model / NeMo version
    gc.collect()
    torch.cuda.empty_cache()


def _transcribe(path: str) -> dict:
    dur = _wav_duration(path)
    spans = _windows(dur)
    words, oom = [], None
    with _lock:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        failed = True
        try:
            with tempfile.TemporaryDirectory() as tmp:
                files = [path] if len(spans) == 1 else _cut(path, spans, tmp)
                words = _stitch(spans, _decode(files))
            failed = False
        except torch.OutOfMemoryError as e:
            # keep the message, not the exception: its traceback pins the failed frames
            oom = str(e).split(" GPU ")[0]  # "CUDA out of memory. Tried to allocate 2.00 GiB."
        finally:
            wall = time.time() - t0
            _release(failed)
        peak = torch.cuda.max_memory_reserved() / GIB
        held = torch.cuda.memory_reserved() / GIB
        live = torch.cuda.memory_allocated() / GIB
    print(f"job: {dur / 60:.1f} min in {len(spans)} window(s), {wall:.1f} s, peak {peak:.2f} GiB, "
          f"{held:.2f} GiB held after ({live:.2f} allocated)"
          + (f" - OUT OF MEMORY: {oom}" if oom else ""), flush=True)
    if oom:
        raise OutOfMemory({"error": "cuda_oom", "detail": oom, "audio_s": round(dur, 1),
                           "windows": len(spans), "peak_gib": round(peak, 2),
                           "cap_gib": CAP_GIB or None,
                           "free_gib": round(torch.cuda.mem_get_info()[0] / GIB, 2)})
    return {"text": " ".join(w["word"] for w in words), "words": words,
            "segments": _segments(words), "duration_s": round(dur, 2),
            "wall_s": round(wall, 2), "rtfx": round(dur / wall, 1) if wall > 0 else None,
            "attention": "full", "windows": len(spans), "model": args.model}


# ---- GPU gate: prove CUDA inference before serving ----
_probe_rtfx = None
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    _write_probe_wav(f.name)
    try:
        p = next(MODEL.parameters())
        if not p.is_cuda:
            print("FATAL: model parameters are not on CUDA", flush=True)
            sys.exit(3)
        _transcribe(f.name)  # warmup: CUDA context + autotune
        gate = _transcribe(f.name)
    finally:
        os.unlink(f.name)
if gate["wall_s"] > 5.0:
    print(f"FATAL: GPU gate failed - 10 s probe took {gate['wall_s']}s "
          "(silent CPU fallback?)", flush=True)
    sys.exit(3)
_probe_rtfx = gate["rtfx"]
print(f"GPU gate ok: probe rtfx {_probe_rtfx}", flush=True)

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

app = FastAPI(title="aisee-audio-nemo")


@app.get("/health")
def health():
    return {"ok": True, "engine": "nemo-asr", "model": args.model,
            "device": "cuda", "probe_rtfx": _probe_rtfx, "attention": "full",
            "dtype": "bfloat16", "window_s": WINDOW_S, "cap_gib": CAP_GIB or None,
            "held_gib": round(torch.cuda.memory_reserved() / GIB, 2)}


# a plain def: FastAPI runs it in its thread pool, so /health answers during a long job.
# Word and segment times always come back (windows are joined by them); the timestamps
# field stays accepted for older callers.
@app.post("/v1/audio/transcriptions")
def transcriptions(file: UploadFile = File(...), timestamps: bool = Form(True)):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        shutil.copyfileobj(file.file, f)
        path = f.name
    try:
        return _transcribe(path)
    except OutOfMemory as e:
        return JSONResponse(status_code=507, content=e.args[0])
    except Exception as e:  # noqa: BLE001 - the cause belongs in the task error, not only the log
        traceback.print_exc()
        return JSONResponse(status_code=500, content={
            "error": "asr_failed", "detail": f"{type(e).__name__}: {e}"[:1000]})
    finally:
        os.unlink(path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
