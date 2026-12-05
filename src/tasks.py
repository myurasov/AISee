# Copyright (c) 2026 Mikhail Yurasov <me@yurasov.me>
# SPDX-License-Identifier: Apache-2.0

"""Task store (sqlite), per-model FIFO workers, model lifecycle manager, idle reaper.

All of this lives in the API server process (spec §3): the CLI reaches it over HTTP only.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import shutil
import sqlite3
import stat
import threading
import time
import uuid
from pathlib import Path

from . import (audio, blobs, catalog, config, creds, dockerctl, media, paths, registry,
               textclean, vlm)

# answer budgets applied when the caller does not pass max_tokens: verdict JSON never
# needs much; dense-OCR looks must never clip content; watch is per chunk. Reasoning
# models get the top tier for every kind - thinking counts against the same budget.
BUILTIN_MAX_TOKENS = {"assert": 1024, "look": 8192, "watch": 4096}
REASONING_MAX_TOKENS = 8192


def resolve_max_tokens(kind: str, params: dict, entry: dict, defaults: dict,
                       thinking: bool | None = None) -> int:
    """Per-call > config max_tokens_<kind> > config global (>0) > built-in per kind."""
    if params.get("max_tokens"):
        return int(params["max_tokens"])
    per_kind = defaults.get(f"max_tokens_{kind}")
    if per_kind:
        return int(per_kind)
    if defaults.get("max_tokens"):  # legacy single knob; 0 (the default) = unset
        return int(defaults["max_tokens"])
    builtin = BUILTIN_MAX_TOKENS.get(kind, 4096)
    is_reasoning = entry.get("reasoning") or (entry.get("thinking_toggle") and thinking)
    return max(builtin, REASONING_MAX_TOKENS) if is_reasoning else builtin


def resolve_thinking(params: dict, entry: dict, defaults: dict) -> bool | None:
    """Returns True/False for thinking state on toggle models; None if model doesn't support it."""
    if not entry.get("thinking_toggle"):
        return None
    if params.get("thinking") is not None:  # null means unset, as the docs promise
        return bool(params["thinking"])
    v = defaults.get("thinking")
    return bool(v) if v is not None else False  # default off (config.DEFAULTS)


def _thinking_sampling(thinking: bool, entry: dict | None = None) -> dict:
    if thinking:
        extra = catalog.thinking_sampling(entry or {})
        # merged key by key: a table's own chat_template_kwargs must not drop enable_thinking
        ctk = {**(extra.pop("chat_template_kwargs", None) or {}), "enable_thinking": True}
        return {"temperature": 0.6, **extra, "chat_template_kwargs": ctk}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def video_mm_kwargs(entry: dict, content: list[dict]) -> dict | None:
    """Processor kwargs for a request carrying native video to an entry with a pinned
    loader: keep the loader's frames (see catalog.UNIFORM_VIDEO_LOADER)."""
    if catalog.video_loader(entry) and any(p.get("type") == "video_url" for p in content):
        return {"do_sample_frames": False}
    return None

TERMINAL = ("done", "failed", "canceled")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY, kind TEXT, model TEXT,
  params TEXT, status TEXT, progress TEXT, timings TEXT,
  result TEXT, error TEXT, created REAL, updated REAL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE TABLE IF NOT EXISTS model_usage (slug TEXT PRIMARY KEY, last_used REAL);
"""


class TaskError(RuntimeError):
    """A task failure with advice for the caller (the task's error.hint)."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


def watch_chunks_hint(dur: float, fps: float, native: bool, max_images: int,
                      frames: int, chunk_set: bool) -> str:
    """How a watch over more than 64 chunks fits: AISee never sizes chunks by itself
    (owner, 2026-12-05), so the error names the settings that keep the requested fps."""
    cs = dur / 64
    cs = math.ceil(cs / 5) * 5 if cs > 5 else math.ceil(cs)  # a round chunk length
    n = math.ceil(dur / cs)
    slower = math.floor(64 * frames / dur * 10) / 10  # fps that fits the default chunking
    alt = (f" Or lower fps to {slower:g} or less, or split the video." if not chunk_set
           and slower >= 0.1 else " Or split the video.")
    if native:
        sf = math.ceil(fps * cs)
        return (f"To keep {fps:g} fps, pass chunk_seconds={cs:g} with server_frames={sf} ({n} "
                f"chunks; CLI: --chunk-seconds {cs:g} --server-frames {sf}). The frames of a "
                f"chunk share one pixel budget, so each frame gets smaller." + alt)
    return (f"Pass chunk_seconds={cs:g} ({n} chunks of up to {max_images} frames, so about "
            f"{min(fps, max_images / cs):.1f} fps reach the model)." + alt)


class TaskStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(_SCHEMA)
            try:  # migration for databases created before watch checkpointing
                self._db.execute("ALTER TABLE tasks ADD COLUMN checkpoint TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists
            self._db.commit()

    def create(self, kind: str, model: str, params: dict, tid: str | None = None) -> str:
        """tid: the id the submit staged its inputs under (media_dir()/tid), so GC
        removes them with the task."""
        tid = tid or new_task_id()
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO tasks (id, kind, model, params, status, progress, timings, "
                "result, error, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (tid, kind, model, json.dumps(params), "queued",
                 json.dumps({"step": "queued", "detail": "waiting in queue"}),
                 json.dumps({"queued_at": now}), None, None, now, now))
            self._db.commit()
        return tid

    def _row_to_task(self, r) -> dict:
        timings = json.loads(r["timings"]) if r["timings"] else {}
        if timings.get("finished_at") and timings.get("queued_at"):
            # wall-clock from submission to a terminal state (includes queue + model load)
            timings["total_s"] = round(timings["finished_at"] - timings["queued_at"], 1)
        if timings.get("finished_at") and timings.get("started_at"):
            # processing time only - excludes waiting in the queue (last attempt if requeued)
            timings["active_s"] = round(timings["finished_at"] - timings["started_at"], 1)
        return {
            "id": r["id"], "kind": r["kind"], "model": r["model"],
            "params": json.loads(r["params"]), "status": r["status"],
            "progress": json.loads(r["progress"]) if r["progress"] else {},
            "timings": timings,
            "result": json.loads(r["result"]) if r["result"] else None,
            "error": json.loads(r["error"]) if r["error"] else None,
            "created": r["created"], "updated": r["updated"],
        }

    def get(self, tid: str) -> dict | None:
        with self._lock:
            r = self._db.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        return self._row_to_task(r) if r else None

    def list_tasks(self, status: str | None = None, model: str | None = None,
                   limit: int = 100) -> list[dict]:
        q, args = "SELECT * FROM tasks", []
        conds = []
        if status:
            conds.append("status=?")
            args.append(status)
        if model:
            conds.append("model=?")
            args.append(model)
        if conds:
            q += " WHERE " + " AND ".join(conds)
        q += " ORDER BY created DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        return [self._row_to_task(r) for r in rows]

    def update(self, tid: str, *, status: str | None = None, progress: dict | None = None,
               timing: dict | None = None, result=None, error: dict | None = None) -> None:
        with self._lock:
            r = self._db.execute("SELECT status, timings FROM tasks WHERE id=?",
                                 (tid,)).fetchone()
            if not r:
                return
            if status and r["status"] in TERMINAL:
                # terminal is final: a worker finishing after a cancel must not flip
                # canceled back to done (it checks for cancellation only between steps)
                return
            if r["status"] == "canceled":
                progress = None  # nor bury "canceled" under a winding-down model load's notes
            sets, args = ["updated=?"], [time.time()]
            if status:
                sets.append("status=?")
                args.append(status)
            if progress is not None:
                sets.append("progress=?")
                args.append(json.dumps(progress))
            if timing:
                t = json.loads(r["timings"] or "{}")
                t.update(timing)
                sets.append("timings=?")
                args.append(json.dumps(t))
            if result is not None:
                sets.append("result=?")
                args.append(json.dumps(result))
            if error is not None:
                sets.append("error=?")
                args.append(json.dumps(error))
            args.append(tid)
            self._db.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id=?", args)
            self._db.commit()

    def save_chunk(self, tid: str, plan_key: str, i: int, chunk) -> None:
        """Checkpoint one finished watch chunk so a server restart resumes, not restarts."""
        with self._lock:
            r = self._db.execute("SELECT checkpoint FROM tasks WHERE id=?", (tid,)).fetchone()
            if not r:
                return
            ck = json.loads(r["checkpoint"]) if r["checkpoint"] else {}
            if ck.get("key") != plan_key:
                ck = {"key": plan_key, "chunks": {}}
            ck["chunks"][str(i)] = chunk
            self._db.execute("UPDATE tasks SET checkpoint=?, updated=? WHERE id=?",
                             (json.dumps(ck), time.time(), tid))
            self._db.commit()

    def load_chunks(self, tid: str, plan_key: str) -> dict[int, dict | None]:
        """Previously checkpointed chunks, only if they belong to the same chunk plan."""
        with self._lock:
            r = self._db.execute("SELECT checkpoint FROM tasks WHERE id=?", (tid,)).fetchone()
        ck = json.loads(r["checkpoint"]) if r and r["checkpoint"] else {}
        if ck.get("key") != plan_key:
            return {}
        return {int(k): v for k, v in (ck.get("chunks") or {}).items()}

    def clear_checkpoint(self, tid: str) -> None:
        with self._lock:
            self._db.execute("UPDATE tasks SET checkpoint=NULL, updated=? WHERE id=?",
                             (time.time(), tid))
            self._db.commit()

    def claim_next(self, model: str) -> dict | None:
        """Oldest queued task for `model` -> preparing_media, atomically."""
        with self._lock:
            r = self._db.execute(
                "SELECT * FROM tasks WHERE status='queued' AND model=? ORDER BY created LIMIT 1",
                (model,)).fetchone()
            if not r:
                return None
            self._db.execute(
                "UPDATE tasks SET status='preparing_media', updated=? WHERE id=?",
                (time.time(), r["id"]))
            self._db.commit()
        return self._row_to_task(r)

    def models_with_queued(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT model FROM tasks WHERE status='queued'").fetchall()
        return [r["model"] for r in rows]

    def open_count(self, model: str) -> int:
        with self._lock:
            r = self._db.execute(
                "SELECT COUNT(*) c FROM tasks WHERE model=? AND status NOT IN (?,?,?)",
                (model, *TERMINAL)).fetchone()
        return r["c"]

    def touch_model(self, slug: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO model_usage VALUES (?,?) "
                "ON CONFLICT(slug) DO UPDATE SET last_used=excluded.last_used",
                (slug, time.time()))
            self._db.commit()

    def last_used(self, slug: str) -> float | None:
        with self._lock:
            r = self._db.execute("SELECT last_used FROM model_usage WHERE slug=?",
                                 (slug,)).fetchone()
        return r["last_used"] if r else None

    def requeue_stale(self) -> int:
        """Re-queue tasks that were in flight when a previous server died.

        Their worker threads are gone; without this they would show model_loading/
        running forever. Requeued tasks are picked up by the dispatcher again.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM tasks WHERE status IN ('preparing_media','model_loading','running')"
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                self._db.executemany(
                    "UPDATE tasks SET status='queued', progress=?, updated=? WHERE id=?",
                    [(json.dumps({"step": "queued",
                                  "detail": "requeued after server restart"}),
                      time.time(), i) for i in ids])
                self._db.commit()
        return len(ids)

    def gc(self, retention_days: float, keep_max: int = 0) -> dict:
        """Drop finished tasks past the TTL, then - when keep_max > 0 - drop the oldest
        finished tasks beyond the newest keep_max regardless of age. Running/queued
        tasks are never touched. Also sweeps media folders that no task row owns and
        old still-check scratch (see _sweep_media). Returns counts and bytes freed."""
        now = time.time()
        cutoff = now - retention_days * 86400
        root = paths.media_dir()
        # list folders before reading the rows: a submit landing in between then shows
        # up as a row in the snapshot or as a fresh folder, never as an old orphan
        try:
            kids = [k for k in root.iterdir() if k.is_dir() and not k.is_symlink()]
        except OSError:
            kids = []
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM tasks WHERE updated<? AND status IN (?,?,?)",
                (cutoff, *TERMINAL)).fetchall()
            ids = [r["id"] for r in rows]
            if keep_max > 0:
                rows = self._db.execute(
                    "SELECT id FROM tasks WHERE status IN (?,?,?) "
                    "ORDER BY created DESC LIMIT -1 OFFSET ?",
                    (*TERMINAL, keep_max)).fetchall()
                ids = list({r["id"] for r in rows} | set(ids))
            if ids:
                self._db.executemany("DELETE FROM tasks WHERE id=?", [(i,) for i in ids])
                self._db.commit()
            live = set()
            for r in self._db.execute("SELECT id, params FROM tasks"):
                live.add(r["id"])
                live |= _media_folders(r["params"], root)
        freed = 0
        for tid in ids:
            freed += _remove_tree(root / tid)
        orphans, scratch, b = _sweep_media(kids, live | set(ids),
                                           min(cutoff, now - ORPHAN_MIN_AGE_S),
                                           now - ORPHAN_MIN_AGE_S)
        return {"tasks": len(ids), "orphans": orphans, "scratch": scratch,
                "freed_bytes": freed + b}


# a task's media folder is media_dir()/<task id>; anything there without a task row
# is an orphan (submit used to stage uploads under a second random id, so GC never
# found them). Orphans go only once older than both the task TTL and this floor, so a
# submit still staging its upload is never swept; still-check scratch frames (deleted
# right after use, so only a crash leaves one) go once older than the floor.
ORPHAN_MIN_AGE_S = 3600
_TASK_ID = re.compile(r"[0-9a-f]{12}")
STILLCHECK_DIR = "stillcheck"


def new_task_id() -> str:
    return uuid.uuid4().hex[:12]


def _media_folders(params_json: str | None, root: Path) -> set[str]:
    """media_dir() folders a task's inputs live in. Tasks submitted before inputs were
    staged under the task id keep them in a folder of their own, which their row still
    owns until it expires."""
    try:
        media_list = json.loads(params_json or "{}").get("media") or []
    except (ValueError, AttributeError):
        return set()
    out = set()
    for m in media_list:
        try:
            rel = Path(str(m)).relative_to(root)
        except ValueError:
            continue  # a host path outside the media dir
        if rel.parts:
            out.add(rel.parts[0])
    return out


def _freed_bytes(p: Path) -> int:
    """Bytes removing p gives back: files whose every link lives inside p (an input
    still hardlinked from the blob store frees nothing until the blob goes too)."""
    files = [p] if p.is_symlink() or not p.is_dir() else p.rglob("*")
    seen: dict[tuple[int, int], int] = {}
    n = 0
    for f in files:
        try:
            st = f.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        key = (st.st_dev, st.st_ino)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == st.st_nlink:
            n += st.st_size
    return n


def _remove_tree(p: Path) -> int:
    """Remove a folder or file (symlinks are unlinked, never followed); bytes freed."""
    if not (p.exists() or p.is_symlink()):
        return 0
    n = _freed_bytes(p)
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)
    return 0 if (p.exists() or p.is_symlink()) else n


def _newest_mtime(p: Path) -> float:
    """Last activity of a media folder: its own mtime or a direct child's (a submit adds
    files to in/ while it stages)."""
    t = p.lstat().st_mtime
    for c in p.iterdir():
        try:
            t = max(t, c.lstat().st_mtime)
        except OSError:
            pass
    return t


def _sweep_media(kids: list[Path], owned: set[str], cutoff: float,
                 scratch_cutoff: float) -> tuple[int, int, int]:
    """Remove task-id folders no row owns, last touched before cutoff, and still-check
    scratch entries older than scratch_cutoff. Other names are left alone. Returns
    (orphan folders, scratch entries, bytes freed)."""
    orphans = scratch = freed = 0
    for k in kids:
        try:
            if k.name == STILLCHECK_DIR:
                for e in list(k.iterdir()):
                    if e.lstat().st_mtime < scratch_cutoff:
                        n = _remove_tree(e)
                        if not (e.exists() or e.is_symlink()):
                            scratch += 1
                            freed += n
            elif _TASK_ID.fullmatch(k.name) and k.name not in owned \
                    and _newest_mtime(k) < cutoff:
                n = _remove_tree(k)
                if not k.exists():
                    orphans += 1
                    freed += n
        except OSError:
            continue  # gone or unreadable meanwhile; the next run retries
    return orphans, scratch, freed


class Core:
    """Server-side singleton: model lifecycle + task workers + reaper."""

    def __init__(self):
        paths.ensure_layout()
        self.cfg = config.load()
        self.store = TaskStore(paths.tasks_db())
        # one cold load at a time PER MODALITY: a 5 s audio-model load must not queue
        # behind a 62 GB VLM pull, but two vLLMs must never allocate simultaneously
        self._load_locks: dict[str, threading.Lock] = {}
        self._in_use: dict[str, int] = {}       # helper models busy inside another task
        self._in_use_lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}
        self._workers: dict[str, list[threading.Thread]] = {}
        self._cancel: set[str] = set()
        self._model_loading: dict[str, str] = {}  # slug -> phase note
        # bumped by every stop: an admin start issued before the stop must not bring the
        # container back afterwards (it checks this at each step of the load)
        self._stop_gen: dict[str, int] = {}
        self._stop_gen_lock = threading.Lock()
        self._rtfx_seen: dict[str, float] = {}    # engine kind -> last observed rtfx
        self._stop = threading.Event()

    # ---------------- model lifecycle ----------------

    def model_state(self, slug: str) -> str:
        if self._model_loading.get(slug) == "queued":
            return "queued"  # waiting for another cold load to finish (OOM protection)
        if slug in self._model_loading:
            return "starting"
        st = dockerctl.container_state(slug)
        if st == "running":
            return "running"
        if st == "exited":
            return "failed"
        return "installed"

    def model_view(self, entry: dict) -> dict:
        slug = entry["slug"]
        state = self.model_state(slug)
        return {
            "slug": slug, "hf_id": entry["hf_id"], "port": entry["port"],
            "state": state,
            "modality": entry.get("modality", "vision"),
            "engine": entry.get("engine", "vllm"),
            "mem_gib": entry.get("mem_gib"),
            "capabilities": entry.get("capabilities") or list(catalog.VISION_KINDS),
            "idle_timeout": entry.get("idle_timeout"),
            "last_used": self.store.last_used(slug),
            # vision: the global default; audio: default for any of its capabilities
            "default": (registry.default_model() == slug
                        if entry.get("modality", "vision") == "vision" else
                        any(registry.default_for_capability(c) == slug
                            for c in entry.get("capabilities") or [])),
            "supports_native_video": entry.get("supports_native_video", True),
            "gpu_frac": entry.get("gpu_frac"),
            # size for "prefer the bigger running model" heuristics; None off-catalog
            "weights_gib": catalog.known(slug).get("weights_gib"),
            "max_model_len": entry.get("max_model_len"),
            "max_images": entry.get("max_images"),
            "video_frames": entry.get("video_frames"),
            "concurrency": entry.get("concurrency", 1),
            # video sampling default: global config unless the model's TOML overrides it
            "fps": entry.get("fps") or float(self.cfg["defaults"]["fps"]),
            "fps_override": entry.get("fps") is not None,
            "image": entry.get("image"),
            "image_pinned": bool(entry.get("image_pinned")),
            # a container started before an upgrade keeps its old image until recreated
            "running_image": self._running_image(entry) if state == "running" else None,
            "loading_note": self._model_loading.get(slug),
            # a retired catalog entry still serves; clients may steer to its successor
            **({"retired": {"in": catalog.RETIRED[slug]["retired_in"],
                            "successor": catalog.RETIRED[slug]["successor"]}}
               if slug in catalog.RETIRED else {}),
        }

    @staticmethod
    def _running_image(entry: dict) -> str | None:
        """The live container's image when it differs from the registry's (else None)."""
        live = dockerctl.container_image(entry["slug"])
        return live if live and live != entry.get("image") else None

    def check_gpu_capacity(self, entry: dict) -> None:
        """Refuse a start that would oversubscribe the GPU - before any container work.

        Models state their requirement in GiB (mem_gib, clamped to what this host can
        give at most); the check compares against BOTH the bookkeeping of resident
        models and the memory that is actually free right now."""
        prof = registry.gpu_profile()
        total = prof["mem_gib"]
        cap = (catalog.UNIFIED_CAPACITY_BUDGET if prof["unified"]
               else catalog.GPU_FRAC_DISCRETE)
        reserve = 10.0 if prof["unified"] else 2.0

        def gib(e: dict) -> float:
            raw = float(e.get("mem_gib") or (e.get("gpu_frac") or 0) * total)
            raw = min(raw, cap * total)  # a host can only ever give cap x total
            # unified memory: a model's host-RAM tables (Qwen4's n-gram embeddings) come out
            # of the same pool as its GPU slice
            return raw + (catalog.host_mem_gib(e) if prof["unified"] else 0.0)
        others = [e for e in registry.list_installed()
                  if e["slug"] != entry["slug"]
                  and dockerctl.container_state(e["slug"]) == "running"]
        used = sum(gib(e) for e in others)
        need = gib(entry)
        if used + need > total - reserve + 1e-6:
            resident = ", ".join(f"{e['slug']} (~{gib(e):.0f} GiB)" for e in others)
            raise RuntimeError(
                f"not starting '{entry['slug']}': it needs ~{need:.0f} GiB but running "
                f"models already hold ~{used:.0f} GiB of the {total:.0f} GiB GPU "
                f"({reserve:.0f} GiB reserved for the system"
                + (f"; resident: {resident}" if resident else "") +
                "). Stop a model first.")
        # Measured on GB10 (2026-08-10, qwen30b cold load on an idle host): a model
        # consumes ~4 GiB MORE than its mem_gib once serving (110 -> 14 GiB available
        # for a 92 GiB requirement), and the load itself adds no extra dip beyond
        # that (trough 13 vs steady 14). A 2 GiB margin therefore drove free memory
        # to ~zero and starved sshd/journald for ~8 min once audio jobs spiked on
        # top (the 2026-08-10 incident). Large unified loads need 10 GiB (keeps
        # ~6 GiB genuinely free after load - GPU memory IS the OS's memory there);
        # the small audio engines keep a 3 GiB bar so promised co-residency next to
        # a resident VLM (~14 GiB free) still admits them.
        if prof["unified"]:
            margin = 10.0 if need >= 30 else 3.0
        else:
            margin = 2.0
        if prof["unified"] and entry.get("engine", "vllm") == "vllm" and need >= 30:
            busy = [e["slug"] for e in registry.list_installed()
                    if e.get("modality") == "audio" and e["slug"] != entry["slug"]
                    and dockerctl.container_state(e["slug"]) == "running"
                    and (self.store.open_count(e["slug"]) > 0
                         or self._in_use.get(e["slug"]))]
            if busy:
                raise RuntimeError(
                    f"not starting '{entry['slug']}': audio job(s) in progress on "
                    f"{', '.join(busy)} and a large model cold-load would starve them "
                    "(unified memory). Retry after they finish.")
        host_need = catalog.host_mem_gib(entry)
        host_free = dockerctl.host_free_gib() if host_need and not prof["unified"] else None
        if host_free is not None and host_need > host_free - 4.0:
            raise RuntimeError(
                f"not starting '{entry['slug']}': it keeps ~{host_need:.0f} GiB in host RAM "
                f"besides its GPU slice, but only ~{host_free:.0f} GiB of host RAM is "
                "available (4 GiB kept free). Free host memory first.")
        free_now = dockerctl.gpu_free_gib(prof["unified"])
        if free_now is not None and need > free_now - margin:
            raise RuntimeError(
                f"not starting '{entry['slug']}': it needs ~{need:.0f} GiB plus a "
                f"{margin:.0f} GiB always-free safety margin (host starvation "
                f"protection), but only ~{free_now:.0f} GiB is free right now "
                f"(~{need + margin:.0f} required). Retry when memory frees up - "
                "resident models and anything outside the registry both count.")

    def _lock_for(self, slug: str) -> threading.Lock:
        return self._model_locks.setdefault(slug, threading.Lock())

    def _stopped_since(self, slug: str, gen: int | None) -> bool:
        return gen is not None and self._stop_gen.get(slug, 0) != gen

    def _check_not_stopped(self, slug: str, gen: int | None, canceled=None) -> None:
        if self._stopped_since(slug, gen):
            raise RuntimeError(f"start of '{slug}' canceled: the model was stopped while "
                               "it was starting")
        if canceled is not None and canceled():
            raise RuntimeError(f"start of '{slug}' abandoned: its task was canceled")

    def _abandoned(self, slug: str, gen: int | None, canceled, gen0: int) -> bool:
        """Should a start remove the container it created? An admin start (gen) yields to
        any stop since it was issued; a task-driven one to a stop since it began (gen0)
        plus its task's cancel - both landing during `docker run` leave the stop nothing
        to remove."""
        if gen is not None:
            return self._stopped_since(slug, gen)
        return (canceled is not None and self._stop_gen.get(slug, 0) != gen0
                and canceled())

    def ensure_running(self, slug: str, progress=None, gen: int | None = None,
                       canceled=None) -> dict:
        """Start the model if needed and wait until it serves. Returns the registry entry.

        gen: the stop generation an ADMIN start was issued under (start_model_async); that
        start is abandoned if the model is stopped before it finishes. Task-driven starts
        pass None - their queued work needs the model, so a stop does not stick while tasks
        for it are queued (cancel them first); a stop mid-load still fails the task whose
        load it interrupts - and pass `canceled` (reports their task canceled): such a start
        creates no container once its task is canceled, and removes the one it created if
        the model was also stopped since the start began, so a cancel plus `model stop`
        sticks."""
        entry = registry.get(slug)
        if not entry:
            raise RuntimeError(f"model '{slug}' is not installed")
        gen0 = self._stop_gen.get(slug, 0)  # before the lock: a stop while queued counts
        with self._lock_for(slug):
            self._check_not_stopped(slug, gen, canceled)
            if dockerctl.container_state(slug) == "running":
                try:
                    dockerctl.wait_ready(entry, timeout=15)
                    return entry
                except RuntimeError:
                    pass
                # Container up but engine not serving yet: it may still be downloading
                # weights or loading shards from a previous start. Wait it out with the
                # full load timeout - recreating it here would throw that progress away.
                self._model_loading[slug] = "loading weights (existing container)"
                try:
                    def _pw(note):
                        self._model_loading[slug] = note
                        if progress:
                            progress(note)
                    if progress:
                        progress("attaching to in-progress start")
                    dockerctl.wait_ready(entry, progress=_pw)
                    self.store.touch_model(slug)
                    return entry
                except RuntimeError:
                    pass  # container died or timed out -> full recreate below
                finally:
                    self._model_loading.pop(slug, None)
                self._check_not_stopped(slug, gen, canceled)  # "died" may just be a stop
            self.check_gpu_capacity(entry)  # fail fast before any container work
            hf_token = creds.resolve("HF_TOKEN")
            modality = entry.get("modality", "vision")
            load_lock = self._load_locks.setdefault(modality, threading.Lock())
            if load_lock.locked():
                # another model of this modality is cold-loading; surface the wait
                self._model_loading[slug] = "queued"
                if progress:
                    progress("queued")
            acquired = False
            try:
                # admission control: one cold load at a time per modality; poll so a stop
                # of a queued admin start is noticed now, not after the other load ends
                while not load_lock.acquire(timeout=1.0):
                    self._check_not_stopped(slug, gen, canceled)
                acquired = True
                self._cold_load(slug, entry, gen, hf_token, progress, canceled, gen0)
            finally:
                if acquired:
                    load_lock.release()
                self._model_loading.pop(slug, None)
            self.store.touch_model(slug)
            return entry

    def _cold_load(self, slug: str, entry: dict, gen: int | None, hf_token: str | None,
                   progress, canceled=None, gen0: int = 0) -> None:
        """Create the container and wait until it serves (caller holds the load lock)."""
        self._check_not_stopped(slug, gen, canceled)
        if self._model_loading.get(slug) == "queued":
            # the world changed while we waited (the other model is resident now) -
            # re-verify before touching the GPU
            self.check_gpu_capacity(entry)
        self._model_loading[slug] = "starting container"
        if progress:
            progress("starting container")
        if not dockerctl.image_present(entry["image"]):
            engine = entry.get("engine", "vllm")
            if engine in dockerctl.ENGINE_BUILD_DIRS:
                # audio serving images are built locally, not pulled
                self._model_loading[slug] = "building image (~10+ min)"
                if progress:
                    progress("building image (~10+ min)")
                dockerctl.build_image(entry["image"], engine)
            else:
                self._model_loading[slug] = "pulling image"
                if progress:
                    progress("pulling image")
                dockerctl.pull(entry["image"], creds.resolve("NGC_API_KEY"))
        self._check_not_stopped(slug, gen, canceled)  # pulls and builds take minutes
        try:
            dockerctl.start_model(entry, hf_token=hf_token)
        except RuntimeError:
            self._check_not_stopped(slug, gen)  # a stop reads as a docker error
            raise
        if self._abandoned(slug, gen, canceled, gen0):
            dockerctl.stop_model(slug)  # stopped in the window: undo
            self._check_not_stopped(slug, gen, canceled)
        self._model_loading[slug] = "applying image patches"
        try:
            dockerctl.apply_image_patches(entry)
        except RuntimeError:
            self._check_not_stopped(slug, gen)
            raise
        self._model_loading[slug] = "loading weights"

        def _p(note):
            self._model_loading[slug] = note
            if progress:
                progress(note)
        try:
            dockerctl.wait_ready(entry, progress=_p)
        except RuntimeError:
            self._check_not_stopped(slug, gen)  # a stop reads as a crash
            raise
        if self._abandoned(slug, gen, canceled, gen0):
            dockerctl.stop_model(slug)
            self._check_not_stopped(slug, gen, canceled)

    def start_model_async(self, slug: str) -> None:
        # capacity-check synchronously so the API can reject with a clear error
        # instead of a container silently failing in the background
        entry = registry.get(slug)
        if entry and dockerctl.container_state(slug) != "running":
            self.check_gpu_capacity(entry)
        # the generation is read NOW, so a stop sent right after this call returns wins
        gen = self._stop_gen.get(slug, 0)
        threading.Thread(target=self._safe_ensure, args=(slug, gen), daemon=True).start()

    def _safe_ensure(self, slug: str, gen: int | None = None) -> None:
        try:
            self.ensure_running(slug, gen=gen)
        except (RuntimeError, OSError):
            pass  # state surfaces via model_state()/logs

    def stop_model(self, slug: str) -> None:
        with self._stop_gen_lock:
            self._stop_gen[slug] = self._stop_gen.get(slug, 0) + 1
        dockerctl.stop_model(slug)

    # ---------------- tasks ----------------

    def submit(self, kind: str, model: str | None, params: dict,
               tid: str | None = None) -> str:
        if kind in catalog.AUDIO_KINDS:
            cap = "transcribe" if kind == "transcribe" else "diarize"
            slug = model or registry.default_for_capability(cap)
            if not slug:
                raise ValueError(f"no model installed for '{kind}' - install one, e.g. "
                                 "`aisee model install parakeet-tdt-0.6b-v3` (transcribe) "
                                 "or `aisee model install pyannote/speaker-diarization-3.1`")
        else:
            slug = model or registry.default_model()
            if not slug:
                raise ValueError("no model specified and no default model installed")
        entry = registry.get(slug)
        if not entry:
            raise ValueError(f"model '{slug}' is not installed")
        caps = entry.get("capabilities") or list(catalog.VISION_KINDS)
        if kind not in caps:
            raise ValueError(f"model '{slug}' does not support '{kind}' "
                             f"(it supports: {', '.join(caps)})")
        if kind == "transcribe" and params.get("diarize") and not params.get("diarize_model"):
            # pin the diarizer at submit time so the task record names both models
            diar = registry.default_for_capability("diarize")
            if diar:
                params["diarize_model"] = diar
        return self.store.create(kind, slug, params, tid=tid)

    def _hold_in_use(self, slug: str) -> None:
        with self._in_use_lock:
            self._in_use[slug] = self._in_use.get(slug, 0) + 1

    def _release_in_use(self, slug: str) -> None:
        with self._in_use_lock:
            n = self._in_use.get(slug, 0) - 1
            if n <= 0:
                self._in_use.pop(slug, None)
            else:
                self._in_use[slug] = n

    def cancel(self, tid: str) -> bool:
        t = self.store.get(tid)
        if not t or t["status"] in TERMINAL:
            return False
        # mark terminal IMMEDIATELY and in the DB: the intent survives API restarts
        # (requeue_stale only picks up non-terminal tasks) and the UI reflects it at once;
        # a worker mid-inference notices at its next check and stops silently (the
        # terminal-state guard keeps it from flipping this back to done)
        self.store.update(tid, status="canceled",
                          progress={"step": "canceled",
                                    "detail": "canceled" if t["status"] == "queued" else
                                    "canceled; the in-flight inference stops at its "
                                    "next checkpoint"})
        self._cancel.add(tid)  # fast-path hint for the worker loop
        return True

    # ---------------- worker machinery ----------------

    def start_background(self) -> None:
        n = self.store.requeue_stale()
        if n:
            print(f"aisee: requeued {n} task(s) interrupted by a previous shutdown", flush=True)
        self._stop_superseded_audio()  # before any worker can send them a job
        threading.Thread(target=self._dispatcher, daemon=True).start()
        threading.Thread(target=self._reaper, daemon=True).start()
        threading.Thread(target=self._prune_jit, daemon=True).start()

    @staticmethod
    def _stop_superseded_audio() -> None:
        # an audio container still running a build an earlier release made serves that
        # release's app (audio-nemo:1: whole files, memory growing with the length); stop it,
        # so the next job starts the current build - a few seconds for these small models
        try:
            for entry in registry.list_installed():
                live = dockerctl.container_image(entry["slug"])
                if live in catalog.SUPERSEDED_AUDIO_BUILDS and live != entry.get("image"):
                    dockerctl.stop_model(entry["slug"])
                    print(f"aisee: stopped {entry['slug']}: it ran {live}, superseded by "
                          f"{entry.get('image')}", flush=True)
        except Exception as e:  # noqa: BLE001 - housekeeping must never break startup
            print(f"aisee: superseded audio check skipped ({e})", flush=True)

    @staticmethod
    def _prune_jit() -> None:
        # kernel caches of image builds that left the host (rmi, re-pull) are dead weight
        try:
            gone, left = dockerctl.prune_jit_caches()
        except Exception as e:  # noqa: BLE001 - housekeeping must never break startup
            print(f"aisee: kernel-cache prune skipped ({e})", flush=True)
            return
        if gone:
            print(f"aisee: pruned kernel caches of removed images: {', '.join(gone)}", flush=True)
        if left:
            print(f"aisee: kernel caches of removed images are root-owned and still there: "
                  f"{', '.join(left)} - sudo rm -rf them under {paths.home() / 'cache' / 'jit'}",
                  flush=True)

    def _dispatcher(self) -> None:
        """Keep up to `concurrency` workers per model while it has queued tasks.

        vLLM batches the concurrent requests server-side (continuous batching), so
        N workers -> N in-flight inferences on one engine.
        """
        while not self._stop.wait(0.5):
            for slug in self.store.models_with_queued():
                entry = registry.get(slug) or {}
                want = max(1, int(entry.get("concurrency", 1)))
                pool = [w for w in self._workers.get(slug, []) if w.is_alive()]
                while len(pool) < min(want, self.store.open_count(slug)):
                    w = threading.Thread(target=self._worker, args=(slug,), daemon=True)
                    pool.append(w)
                    w.start()
                self._workers[slug] = pool

    def _worker(self, slug: str) -> None:
        """FIFO, one inference at a time per model. Exits when its queue drains."""
        idle_polls = 0
        while idle_polls < 20 and not self._stop.is_set():
            task = self.store.claim_next(slug)
            if task is None:
                idle_polls += 1
                time.sleep(0.5)
                continue
            idle_polls = 0
            try:
                self._process(task)
            except Exception as e:  # never kill the worker on a task error
                self.store.update(task["id"], status="failed",
                                  error={"message": str(e)[:2000],
                                         "hint": str(getattr(e, "hint", "") or "")[:1000]})
            finally:
                self._cancel.discard(task["id"])  # a hint no check consumed (abandoned start)

    def _reaper(self) -> None:
        """Stop containers idle past their timeout; GC old tasks."""
        while not self._stop.wait(30):
            for entry in registry.list_installed():
                slug = entry["slug"]
                timeout = int(entry.get("idle_timeout") or 0)
                if timeout <= 0 or dockerctl.container_state(slug) != "running":
                    continue
                if slug in self._model_loading or self.store.open_count(slug) > 0:
                    continue
                if self._in_use.get(slug):  # helper model busy inside another task
                    continue
                last = self.store.last_used(slug)
                if last is None:
                    self.store.touch_model(slug)  # adopt unknown-running as used-now
                    continue
                if time.time() - last > timeout:
                    dockerctl.stop_model(slug)
            d = self.cfg["defaults"]
            # task_retention_days is the pre-0.6 name; honor it if a host still sets it
            task_ttl_h = (float(d["task_retention_days"]) * 24 if "task_retention_days" in d
                          else float(d.get("task_ttl_hours", 24)))
            g = self.store.gc(task_ttl_h / 24, keep_max=int(d.get("task_keep_max") or 0))
            if g["tasks"] or g["orphans"] or g["scratch"]:
                print(f"aisee: task GC removed {g['tasks']} finished task(s), "
                      f"{g['orphans']} orphan media folder(s), {g['scratch']} still-check "
                      f"scratch file(s); freed {g['freed_bytes'] / 2**20:.1f} MiB", flush=True)
            # tasks keep hardlinked copies of their media, so blob GC is always safe
            blobs.gc(float(d.get("blob_ttl_hours", 24)))

    # ---------------- task processing ----------------

    def _canceled(self, tid: str) -> bool:
        if tid in self._cancel:
            self._cancel.discard(tid)
            return True
        # authoritative check: cancel() persists the status, so this survives restarts
        t = self.store.get(tid)
        return bool(t) and t["status"] == "canceled"

    def _canceled_peek(self, tid: str) -> bool:
        """_canceled without consuming the fast-path hint (for repeated polling)."""
        if tid in self._cancel:
            return True
        t = self.store.get(tid)
        return bool(t) and t["status"] == "canceled"

    def _progress(self, tid: str, step: str, detail: str = "", pct: int | None = None,
                  **extra) -> None:
        # pct is set only where real completion is computable (chunks, lanes) -
        # never a fake spinner value
        if pct is not None:
            extra["pct"] = max(0, min(100, int(pct)))
        self.store.update(tid, progress={"step": step, "detail": detail, **extra})

    def _process(self, task: dict) -> None:
        tid, kind, slug, p = task["id"], task["kind"], task["model"], task["params"]
        d = self.cfg["defaults"]
        started = time.time()
        self.store.update(tid, timing={"started_at": started})
        entry = registry.get(slug)
        if not entry:
            raise RuntimeError(f"model '{slug}' was removed while the task was queued")
        if entry.get("thinking_toggle"):
            catalog.thinking_sampling(entry)  # a malformed TOML table fails before a cold load

        # model lifecycle (may cold-load)
        canceled = lambda: self._canceled_peek(tid)  # noqa: E731
        if self.model_state(slug) != "running":
            self.store.update(tid, status="model_loading")
            self._progress(tid, "model_loading", "model is loading")
            t0 = time.time()
            self.ensure_running(slug, canceled=canceled,
                                progress=lambda note: self._progress(tid, "model_loading", note))
            self.store.update(tid, timing={"model_load_s": round(time.time() - t0, 1)})
        else:
            # normally instant; if the container turns out to be mid-load, surface it
            def _late(note):
                self.store.update(tid, status="model_loading")
                self._progress(tid, "model_loading", note)
            self.ensure_running(slug, progress=_late, canceled=canceled)
        if self._canceled(tid):
            return

        work_dir = paths.media_dir() / tid / "derived"
        media_files = p.get("media", [])
        if kind in catalog.AUDIO_KINDS:
            timeout = float(d["request_timeout"])
            if kind == "transcribe":
                self._transcribe(tid, entry, p, work_dir, timeout=timeout)
            else:
                self._diarize(tid, entry, p, work_dir, timeout=timeout)
            self.store.touch_model(slug)
            return
        native = bool(p.get("native", False)) and entry.get("supports_native_video", True)
        frames = int(p.get("frames") or d["frames"])
        fps = float(p["fps"]) if p.get("fps") else None
        thinking = resolve_thinking(p, entry, d)
        max_tokens = resolve_max_tokens(kind, p, entry, d, thinking=thinking)
        timeout = float(d["request_timeout"])
        context = p.get("context") or None
        ts = _thinking_sampling(thinking, entry) if thinking is not None else None

        t0 = time.time()
        if kind in ("look", "assert"):
            self.store.update(tid, status="preparing_media")
            self._progress(tid, "preparing_media",
                           "sampling frames / encoding media" if any(media.is_video(m) for m in media_files)
                           else "encoding images")
            text = (vlm.with_context(p["question"], context) if kind == "look"
                    else vlm.with_context(f"Expectation to verify: {p['expectation']}", context))
            # native long videos: the engine samples video_frames anyway, so re-encode
            # down to that budget instead of shipping the whole clip at original rate
            # (an hour of full-rate MJPEG is a multi-GB request that kills the engine)
            content_fps = fps
            if native and not fps:
                durs = [media.video_duration(m) or 0
                        for m in media_files if media.is_video(m)]
                dur = max(durs, default=0)
                if dur > 90:
                    content_fps = max(0.02, entry.get("video_frames", 24) / dur)
            content = media.build_content(media_files, text, frames=frames,
                                          fps=content_fps,
                                          native=native, max_images=entry["max_images"],
                                          work_dir=work_dir)
            prep_s = round(time.time() - t0, 1)
            self.store.update(tid, status="running", timing={"media_prep_s": prep_s})
            self._progress(tid, "running", "inference in progress")
            if self._canceled(tid):
                return
            t1 = time.time()
            mm_kw = video_mm_kwargs(entry, content)
            if kind == "look":
                answer, meta = vlm.run_look(entry["port"], entry["hf_id"], content,
                                            max_tokens=max_tokens, timeout=timeout,
                                            sampling=ts, mm_kwargs=mm_kw)
                if meta.get("finish_reason") == "length":
                    answer += vlm.truncation_marker(meta)
                # conservative loop cleanup only (exact match, 4+ cycles): legitimate
                # OCR repetition must survive, degenerate loops must not
                answer, n_collapsed, unstable = textclean.collapse_repeats(
                    answer, fold_times=False, min_cycles=4)
                result = vlm.annotate({"answer": answer}, meta)
                if n_collapsed:
                    result["deduped"] = n_collapsed
                if unstable:
                    result["unstable"] = True
            else:
                result = vlm.run_assert(entry["port"], entry["hf_id"], content,
                                        max_tokens=max_tokens, timeout=timeout, sampling=ts,
                                        mm_kwargs=mm_kw)
            self.store.update(tid, status="done", result=result,
                              timing={"inference_s": round(time.time() - t1, 1),
                                      "finished_at": time.time()})
            self._progress(tid, "done", "")
        elif kind == "watch":
            self._watch(tid, entry, p, work_dir, fps=fps or float(entry.get("fps") or d["fps"]),
                        max_tokens=max_tokens, timeout=timeout, context=context,
                        thinking=thinking)
        else:
            raise RuntimeError(f"unknown task kind '{kind}'")
        self.store.touch_model(slug)

    def _still_check_claims(self, answer: str, path: str, start: float, d_s: float,
                            entry: dict, timeout_fn) -> tuple[str, list[dict], bool]:
        """Cross-check risky chunk claims (invented-looking titles, share-state stories)
        against a full-resolution still. Refuted title claims are removed; refuted
        share claims become an explicit cannot-determine line. Returns
        (answer, check_records, any_refuted)."""
        limit = int(self.cfg["defaults"].get("watch_still_checks") or 0)
        if limit <= 0:
            return answer, [], False
        claims = textclean.extract_risky_claims(answer, max_claims=limit)
        checks: list[dict] = []
        refuted_any = False
        for cl in claims:
            # claim timestamps are absolute (the prompt asks for absolute times) but
            # often mistimed by a few seconds - sample the claimed moment plus two later
            # points in the chunk, and refute only if NO sampled frame confirms
            end = start + max(d_s - 0.2, 0.1)
            ts = (cl["ts"] + 1.5) if cl["ts"] is not None else start + d_s / 2
            ts = min(max(ts, start), end)
            sample_ts = [ts] + [min(ts + (end - ts) * f, end) for f in (0.4, 0.8)]
            frame = None
            try:
                if cl["kind"] == "title":
                    # approximate match: the model may quote a real title imperfectly -
                    # only a title with no on-screen counterpart should be refuted
                    expect = ('a window, document, file, or editor is visible whose '
                              f'title or heading approximately matches "{cl["quote"]}" '
                              "(small OCR or wording differences are fine)")
                else:
                    expect = ("the on-screen content is being shared into the video "
                              "meeting as presentation/share content (presenter or "
                              "share chrome visible), rather than being merely a "
                              "local window on the desktop")
                confirmed = False
                confirmed_at = None
                tried: list[float] = []
                for t_probe in sample_ts:
                    if tried and abs(t_probe - tried[-1]) < 2.0:
                        continue  # clamping collapsed the samples
                    tried.append(t_probe)
                    if frame is not None:
                        frame.unlink(missing_ok=True)
                    frame = media.extract_frame(path, t_probe,
                                                paths.media_dir() / STILLCHECK_DIR /
                                                f"{uuid.uuid4().hex[:8]}.png")
                    content = media.build_content([str(frame)], vlm.with_context(
                        f"Expectation to verify: {expect}", None), frames=1, fps=None,
                        native=False, max_images=entry["max_images"],
                        work_dir=frame.parent / "c")
                    # thinking off on toggle models: their templates think unless told
                    # not to, and a chain of thought would overrun this small budget
                    verdict = vlm.run_assert(entry["port"], entry["hf_id"], content,
                                             max_tokens=1024,
                                             timeout=timeout_fn("a still cross-check"),
                                             sampling=(_thinking_sampling(False)
                                                       if entry.get("thinking_toggle")
                                                       else None))
                    if verdict.get("pass"):
                        confirmed = True
                        confirmed_at = t_probe
                        break
                checks.append({"kind": cl["kind"], "quote": cl.get("quote"),
                               "at_s": [round(x, 1) for x in tried],
                               "confirmed": confirmed,
                               **({"confirmed_at_s": round(confirmed_at, 1)}
                                  if confirmed_at is not None else {})})
                if (confirmed and cl["kind"] == "title" and cl["ts"] is not None
                        and confirmed_at is not None and confirmed_at - ts > 10):
                    # real content, wrong time: the model back-projected something it
                    # saw later in the chunk - correct the timeline instead of dropping
                    refuted_any = True  # timing was unreliable: surface as unstable
                    answer = (answer.rstrip() + "\n"
                              f'[Timing correction from a still-frame check: '
                              f'"{cl["quote"]}" is NOT visible at {cl["ts"]:.0f}s; it '
                              f"appears around {confirmed_at:.0f}s.]\n")
                if not confirmed:
                    refuted_any = True
                    if cl["kind"] == "title":
                        answer = textclean.drop_sentences_mentioning(
                            answer, cl["quote"],
                            f'[A still-frame check at {ts:.0f}s found no document or '
                            f'window titled "{cl["quote"]}" - that claim was removed '
                            "as unreliable.]")
                    else:
                        answer = textclean.replace_sentence(
                            answer, cl["sentence"],
                            "Cannot determine from video frames whether the content "
                            f"is shared into the meeting; a still-frame check at "
                            f"{ts:.0f}s shows no share surface (likely a local "
                            "window - low confidence). ")
            except RuntimeError:
                break  # deadline or ffmpeg trouble: keep the answer as generated
            finally:
                if frame is not None:
                    frame.unlink(missing_ok=True)
        return answer, checks, refuted_any

    def _watch(self, tid: str, entry: dict, p: dict, work_dir, *, fps: float,
               max_tokens: int, timeout: float, context: str | None,
               thinking: bool | None = None) -> None:
        """Chunked whole-video analysis. Result shape follows the query type (spec §9)."""
        question, expectation = p.get("question"), p.get("expectation")
        if (question is None) == (expectation is None):
            raise RuntimeError("watch: pass exactly one of question / expectation")
        media_files = p.get("media", [])
        if not media_files or not media.is_video(media_files[0]):
            raise RuntimeError("watch: the first media file must be a video")
        path = media_files[0]
        dur = media.video_duration(path)
        if not dur:
            raise RuntimeError(f"cannot read duration of {path}")
        native = entry.get("supports_native_video", True) and p.get("native", True)
        server_frames = int(p.get("server_frames") or entry["video_frames"])
        scale = p.get("scale")
        chunk_seconds = p.get("chunk_seconds")
        if not chunk_seconds:
            budget = server_frames if native else entry["max_images"]
            chunk_seconds = max(1.0, budget / fps)
        n = math.ceil(dur / chunk_seconds)
        # a tail shorter than one frame interval (e.g. a 360.125 s video at 60 s chunks)
        # would yield a frameless segment and crash ffmpeg - fold it into the last chunk
        if n > 1 and dur - (n - 1) * chunk_seconds < max(1.0 / fps, 0.5):
            n -= 1
        if n > 64:
            raise TaskError(
                f"watch: {n} chunks > 64 - {dur / 60:.0f} min at {fps:g} fps in "
                f"{chunk_seconds:g}-s chunks",
                watch_chunks_hint(dur, fps, native, int(entry["max_images"]),
                                  server_frames if native else int(entry["max_images"]),
                                  bool(p.get("chunk_seconds"))))

        port, hf_id = entry["port"], entry["hf_id"]
        concurrency = max(1, int(entry.get("concurrency", 1)))

        # mild anti-repetition sampling for chunk narration (config-escapable; see config)
        rp = float(self.cfg["defaults"].get("watch_repetition_penalty") or 0)
        rp_kw = {"repetition_penalty": rp} if rp and rp != 1.0 else {}
        thinking_kw = _thinking_sampling(thinking, entry) if thinking is not None else {}
        # look chunks: repetition penalty + thinking; assert chunks: thinking only
        look_sampling = {**rp_kw, **thinking_kw} or None
        assert_sampling = thinking_kw or None

        # request_timeout bounds the WHOLE watch task: every chunk and the final synthesis
        # must finish before this deadline, so each inference gets only the time still left
        deadline = time.time() + timeout

        def _remaining(what: str) -> float:
            rem = deadline - time.time()
            if rem <= 1:
                raise RuntimeError(
                    f"watch exceeded request_timeout ({int(timeout)} s) before {what} - "
                    "raise defaults.request_timeout, lower fps, or use chunk_seconds "
                    "to reduce the chunk count")
            return rem

        # per-stage accounting: prep/inference are SUMS across chunks (they overlap in
        # wall time up to `concurrency`); the chunk phase itself is reported as wall time
        stage_s = {"prep": 0.0, "infer": 0.0}
        stage_lock = threading.Lock()

        def _account(kind: str, t0: float) -> float:
            now = time.time()
            with stage_lock:
                stage_s[kind] += now - t0
            return now

        def _do_chunk(i: int) -> dict | None:
            start = i * chunk_seconds
            # the last chunk absorbs any folded-in tail (see the n adjustment above)
            d_s = (dur - start) if i == n - 1 else min(chunk_seconds, dur - start)
            if d_s <= 0.05:
                return None
            rng = f"{start:.1f}s-{min(start + d_s, dur):.1f}s"
            t_prep = time.time()
            seg = media.reencode_segment(path, start, d_s, fps, scale, work_dir,
                                         tag=f"seg{i}")
            try:
                if expectation is not None:
                    text = vlm.with_context(
                        f"Expectation to verify: {expectation} "
                        f"(This clip covers {rng} of a longer video; judge only this span.)", context)
                    content = media.build_content([str(seg)], text, frames=server_frames,
                                                  fps=None, native=native,
                                                  max_images=entry["max_images"],
                                                  work_dir=work_dir / f"c{i}")
                    t_inf = _account("prep", t_prep)
                    r = vlm.run_assert(port, hf_id, content, max_tokens=max_tokens,
                                       timeout=_remaining(f"chunk {rng}"),
                                       sampling=assert_sampling,
                                       mm_kwargs=video_mm_kwargs(entry, content))
                    _account("infer", t_inf)
                    return {"range": rng, **r}
                text = vlm.with_context(
                    f"This clip covers {rng} of a longer video (the clip's 0:00 is "
                    f"{start:.1f}s absolute). {question} Report every time as an ABSOLUTE "
                    f"position in the full video by adding {start:.1f}s to clip-local times.",
                    context)
                content = media.build_content([str(seg)], text, frames=server_frames,
                                              fps=None, native=native,
                                              max_images=entry["max_images"],
                                              work_dir=work_dir / f"c{i}")
                t_inf = _account("prep", t_prep)
                a, meta = vlm.run_look(port, hf_id, content, max_tokens=max_tokens,
                                       timeout=_remaining(f"chunk {rng}"),
                                       sampling=look_sampling,
                                       mm_kwargs=video_mm_kwargs(entry, content))
                _account("infer", t_inf)
                if meta.get("finish_reason") == "length":
                    a += vlm.truncation_marker(meta)
                a, n_collapsed, oscillated = textclean.collapse_repeats(a)
                a, checks, refuted = self._still_check_claims(
                    a, path, start, d_s, entry, timeout_fn=_remaining)
                rec = vlm.annotate({"range": rng, "answer": a}, meta)
                if n_collapsed:
                    rec["deduped"] = n_collapsed
                if oscillated or refuted:
                    rec["unstable"] = True
                if checks:
                    rec["still_checks"] = checks
                return rec
            finally:
                seg.unlink(missing_ok=True)

        # map: chunks run concurrently up to the model's concurrency (vLLM batches them);
        # results keep chunk order. Finished chunks are checkpointed so a server restart
        # mid-watch (or mid-synthesis) resumes instead of re-paying for every chunk.
        plan_key = (f"{path}|{fps}|{round(chunk_seconds, 3)}|{n}|{native}|{scale}|"
                    f"{max_tokens}|{'assert' if expectation is not None else 'question'}")
        results: dict[int, dict | None] = self.store.load_chunks(tid, plan_key)
        todo = [i for i in range(n) if i not in results]
        self.store.update(tid, status="running")
        self._progress(tid, "running",
                       (f"resuming: {n - len(todo)}/{n} chunks already analyzed, "
                        f"watching the rest (concurrency {concurrency})") if results else
                       f"watching {n} chunks (concurrency {concurrency})",
                       pct=2 + round((n - len(todo)) / n * 93),
                       chunk={"i": n - len(todo), "n": n, "t_start": 0.0, "t_end": 0.0})
        done_count = n - len(todo)
        t_chunks = time.time()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(_do_chunk, i): i for i in todo}
            for fut in as_completed(futures):
                if self._canceled(tid):
                    for f in futures:
                        f.cancel()
                    return
                i = futures[fut]
                results[i] = fut.result()
                self.store.save_chunk(tid, plan_key, i, results[i])
                done_count += 1
                self._progress(tid, "running",
                               f"watched chunk {done_count}/{n}",
                               pct=2 + round(done_count / n * 93),
                               chunk={"i": done_count, "n": n, "t_start": 0.0, "t_end": 0.0})
        chunks = [results[i] for i in sorted(results) if results[i] is not None]
        self.store.update(tid, timing={
            "chunks_wall_s": round(time.time() - t_chunks, 1),
            "media_prep_s": round(stage_s["prep"], 1),   # summed across chunks
            "inference_s": round(stage_s["infer"], 1),   # summed across chunks
        })

        out = {"mode": "assert" if expectation is not None else "question", "fps": fps,
               "chunk_seconds": round(chunk_seconds, 2), "native": native,
               "duration_s": round(dur, 2), "chunks": chunks}
        # task-level rollups so consumers need not scan chunks for coverage holes
        if any(c.get("truncated") for c in chunks):
            out["truncated"] = True
        if any(c.get("max_tokens_clamped") for c in chunks):
            out["max_tokens_clamped"] = True
        if any(c.get("deduped") for c in chunks):
            out["deduped"] = sum(c.get("deduped") or 0 for c in chunks)
        if any(c.get("unstable") for c in chunks):
            out["unstable"] = True
        if expectation is not None:
            failing = [c for c in chunks if not c.get("pass")]
            out["pass"] = not failing
            out["failing_ranges"] = [c["range"] for c in failing]
            out["reason"] = ("all chunks satisfied the expectation" if not failing else
                             "; ".join(f'[{c["range"]}] {c.get("reason", "")}' for c in failing)[:800])
        else:
            self._progress(tid, "running", "synthesizing final answer across chunks", pct=96)
            t_syn = time.time()
            notes = "\n".join(f'[{c["range"]}] {c["answer"]}' for c in chunks)
            # the synthesis condenses ALL chunks, so its output scales with chunk count -
            # budget it like a look (8192 default) instead of the per-chunk watch tier
            # (a 21-chunk detail question overflows 4096); per-call/config pins still win
            syn_tokens = resolve_max_tokens("look", p, entry, self.cfg["defaults"],
                                            thinking=thinking)
            answer, meta = vlm.chat(port, hf_id, [{"role": "user", "content": [{"type": "text", "text":
                "These are sequential observations of one continuous video. Synthesize them into a "
                "single coherent answer to the original question. Each observation's [range] prefix "
                "is its ABSOLUTE span in the full video; treat any clip-local times inside an "
                "observation as offset by that range's start. Cite absolute times only. "
                f"Original question: {question}\n\nObservations:\n{notes}"}]}],
                max_tokens=syn_tokens, timeout=_remaining("the final synthesis"),
                sampling=thinking_kw or None)
            if meta.get("finish_reason") == "length":
                answer += vlm.truncation_marker(meta)
            out["answer"] = answer
            vlm.annotate(out, meta)
            self.store.update(tid, timing={"synthesis_s": round(time.time() - t_syn, 1)})
        self.store.update(tid, status="done", result=out, timing={"finished_at": time.time()})
        self.store.clear_checkpoint(tid)
        self._progress(tid, "done", "")

    # ---------------- audio tasks ----------------

    def _prep_audio_lanes(self, tid: str, p: dict, work_dir) -> tuple[str, list[tuple[dict, Path]]]:
        """Probe + extract every audio lane (track x channel) to 16 kHz mono WAV,
        then mark lanes that carry identical audio (dual-mono, mixdown copies)."""
        media_files = p.get("media", [])
        if len(media_files) != 1:
            raise RuntimeError("transcribe/diarize take exactly one media file "
                               "(an audio file, or a video container with audio)")
        path = media_files[0]
        self.store.update(tid, status="preparing_media")
        self._progress(tid, "preparing_media", "probing audio tracks")
        lanes = audio.probe_lanes(path)
        if not lanes:
            raise RuntimeError(f"no audio track in {Path(path).name}")
        wavs: list[tuple[dict, Path]] = []
        for i, ln in enumerate(lanes):
            self._progress(tid, "preparing_media",
                           f"extracting audio lane {i + 1}/{len(lanes)} ({ln['label']})")
            wavs.append((ln, audio.extract_lane(path, ln, work_dir / f"lane{i}.wav")))
        # no length limit beside a resident vision model: the ASR app's memory is flat at
        # any length (5-min windows) and capped on unified-memory hosts, and the diarizer's
        # GPU peak (~4.5 GiB) does not grow with the length either
        # factual dedup only (no interpretation): BIT-identical lanes (equal PCM
        # hashes) are not processed twice; similar-but-distinct lanes never merge
        first_by_hash: dict[str, str] = {}
        for ln, w in wavs:
            digest = audio.pcm_sha256(w)
            if digest in first_by_hash:
                ln["duplicate_of"] = first_by_hash[digest]
            else:
                first_by_hash[digest] = ln["label"]
        return path, wavs

    def _stage_ticker(self, tid: str, detail: str, start_pct: int, end_pct: int,
                      expected_s: float):
        """Context manager: while a blocking engine call runs, advance pct from
        start toward (never onto) end using elapsed time vs the expected duration."""
        import contextlib

        @contextlib.contextmanager
        def cm():
            stop = threading.Event()

            def tick():
                t0 = time.time()
                while not stop.wait(1.0):
                    # hyperbolic approach: reaches ~77% of the stage at the expected
                    # duration and keeps creeping (never parks) when the estimate
                    # was optimistic; completion snaps it forward honestly
                    t = time.time() - t0
                    frac = t / (t + 0.3 * max(expected_s, 1.0))
                    self._progress(tid, "running", detail,
                                   pct=round(start_pct + frac * (end_pct - start_pct)))
            th = threading.Thread(target=tick, daemon=True)
            th.start()
            try:
                yield
            finally:
                stop.set()
                th.join(timeout=0.1)
        return cm()

    def _expected_rtfx(self, engine_kind: str) -> float:
        """Recently observed realtime factor per engine (conservative default)."""
        return self._rtfx_seen.get(engine_kind) or (40.0 if engine_kind == "asr" else 12.0)

    def _note_rtfx(self, engine_kind: str, rtfx) -> None:
        if rtfx:
            self._rtfx_seen[engine_kind] = float(rtfx)

    def _diarize_lane(self, p: dict, wav, diar_entry: dict, *, remaining) -> dict:
        """One lane through the diarizer, with sliver-cluster cleanup. Returns the
        lane's diarization fields (num_speakers, speakers, turns, rtfx, ...)."""
        diar_slug = diar_entry["slug"]
        self._hold_in_use(diar_slug)
        try:
            t0 = time.time()
            dia = audio.diarize(diar_entry["port"], wav,
                                timeout=remaining("diarization"),
                                min_speakers=p.get("min_speakers"),
                                max_speakers=p.get("max_speakers"),
                                num_speakers=p.get("num_speakers"))
            wall = time.time() - t0
        finally:
            self._release_in_use(diar_slug)
        self.store.touch_model(diar_slug)
        turns, n_merged = audio.merge_sliver_speakers(dia.get("turns") or [])
        talk: dict[str, float] = {}
        for tn in turns:
            talk[tn["speaker"]] = round(talk.get(tn["speaker"], 0.0)
                                        + tn["end"] - tn["start"], 1)
        out = {"num_speakers": len(talk), "speakers": talk, "turns": turns,
               "diarize_rtfx": dia.get("rtfx"), "diarize_wall_s": round(wall, 1)}
        if n_merged:
            out["sliver_speakers_merged"] = n_merged
        if (not p.get("max_speakers") and not p.get("num_speakers")
                and len(talk) > 10):
            out["suspicious_speaker_count"] = True
        return out

    def _transcribe(self, tid: str, entry: dict, p: dict, work_dir, *,
                    timeout: float) -> None:
        """Per-lane ASR; with diarize=true, per-lane diarization too.

        Every audio track - and every channel of a multi-channel track - is an
        independent mono lane with its own transcript (and speakers). AISee never
        interprets what the lanes mean or merges across them; identical lanes
        (dual-mono / mixdown copies) are the only cross-lane logic, and they are
        simply not processed twice (marked duplicate_of)."""
        deadline = time.time() + timeout

        def _remaining(what: str) -> float:
            rem = deadline - time.time()
            if rem <= 1:
                raise RuntimeError(f"transcribe exceeded request_timeout "
                                   f"({int(timeout)} s) before {what}")
            return rem

        want_diarize = bool(p.get("diarize", False))
        path, wavs = self._prep_audio_lanes(tid, p, work_dir)
        if self._canceled(tid):
            return
        live = [(ln, w) for ln, w in wavs if not ln.get("duplicate_of")]
        audio_s = max(audio.wav_duration(w) for _, w in live)
        self.store.update(tid, status="running", timing={"audio_s": round(audio_s, 1)})

        diar_entry = None
        diar_error = None
        if want_diarize:
            diar_slug = p.get("diarize_model") or registry.default_for_capability("diarize")
            if diar_slug and "diarize" not in ((registry.get(diar_slug) or {})
                                               .get("capabilities") or []):
                raise RuntimeError(f"diarize_model '{diar_slug}' is not an installed "
                                   "diarization model")
            if not diar_slug:
                diar_error = ("no diarization model installed - transcript has no "
                              "speaker labels (install pyannote/speaker-diarization-3.1)")
            elif diar_slug == entry["slug"]:
                diar_error = "diarization model cannot transcribe"
            else:
                diar_entry = self.ensure_diarizer(tid, diar_slug)

        asr_wall = diar_wall = 0.0
        lanes_out: list[dict] = []
        words_by_lane: dict[str, list[dict]] = {}
        turns_by_lane: dict[str, list[dict]] = {}  # kept out of the result; RTTM only
        # honest percent: one unit per lane stage (ASR, and diarization when on)
        total_units = max(1, len(live) * (2 if diar_entry is not None else 1))
        done_units = 0

        def _pct() -> int:
            return 4 + round(done_units / total_units * 92)
        for i, (ln, w) in enumerate(wavs):
            lane: dict = {k: ln[k] for k in
                          ("label", "stream", "channel", "title", "language") if k in ln}
            if ln.get("duplicate_of"):
                lane["duplicate_of"] = ln["duplicate_of"]
                lanes_out.append(lane)
                continue
            note = f" lane {i + 1}/{len(wavs)} ({ln['label']})" if len(wavs) > 1 else ""
            lane_s = audio.wav_duration(w)
            detail = f"transcribing{note} ({lane_s / 60:.1f} min of audio)"
            self._progress(tid, "running", detail, pct=_pct())
            next_pct = 4 + round((done_units + 1) / total_units * 92)
            with self._stage_ticker(tid, detail, _pct(), next_pct,
                                    lane_s / self._expected_rtfx("asr") + 5):
                r = audio.asr_transcribe(entry["port"], w,
                                         timeout=_remaining("transcription"))
            done_units += 1
            self._note_rtfx("asr", r.get("rtfx"))
            asr_wall += r.get("wall_s") or 0.0
            words = r.get("words") or []
            segments = r.get("segments") or []
            lane["language"] = r.get("language") or lane.get("language")
            lane["attention"] = r.get("attention")
            lane["rtfx"] = r.get("rtfx")
            if self._canceled(tid):
                return
            if diar_entry is not None:
                try:
                    next_pct = 4 + round((done_units + 1) / total_units * 92)
                    with self._stage_ticker(tid, f"diarizing{note}", _pct(), next_pct,
                                            lane_s / self._expected_rtfx("diar") + 5):
                        d = self._diarize_lane(p, w, diar_entry, remaining=_remaining)
                    done_units += 1
                    self._note_rtfx("diar", d.get("diarize_rtfx"))
                    diar_wall += d.pop("diarize_wall_s", 0.0)
                    if words:
                        words = audio.assign_speakers(words, d["turns"])
                        segments = audio.words_to_segments(words)
                    turns_by_lane[ln["label"]] = d["turns"]
                    lane.update({k: v for k, v in d.items() if k != "turns"})
                except RuntimeError as e:
                    diar_error = f"diarization failed on lane {ln['label']}: {e}"
                    diar_entry = None  # do not retry on remaining lanes
            lane["segments"] = segments
            lane["text"] = " ".join(s["text"] for s in segments).strip()
            lane["word_count"] = len(words)
            words_by_lane[ln["label"]] = words
            lanes_out.append(lane)
            if self._canceled(tid):
                return
        self.store.update(tid, timing={"asr_s": round(asr_wall, 1),
                                       **({"diarize_s": round(diar_wall, 1)}
                                          if diar_wall else {})})

        result: dict = {
            "duration_s": round(audio_s, 2),
            "asr_model": entry["slug"],
            "diarized": bool(want_diarize and not diar_error),
            "num_tracks": len(wavs),
            "tracks": lanes_out,
            "asr_rtfx": round(audio_s * len(live) / asr_wall, 1) if asr_wall > 0 else None,
        }
        if want_diarize and diar_entry is not None:
            result["diarization_model"] = diar_entry["slug"]
        if any(ln.get("duplicate_of") for ln in lanes_out):
            result["duplicate_tracks"] = True
        if diar_error:
            result["diarization_warning"] = diar_error
        if len(live) == 1:
            # single-lane convenience: flat fields, same shape consumers already use
            lone = next(ln for ln in lanes_out if not ln.get("duplicate_of"))
            for k in ("text", "segments", "word_count", "language", "attention",
                      "num_speakers", "speakers", "sliver_speakers_merged",
                      "suspicious_speaker_count", "diarize_rtfx"):
                if k in lone:
                    result[k] = lone[k]
            result["speaker_source"] = ("diarization" if result["diarized"] else "none")
        self._progress(tid, "running", "writing transcript artifacts", pct=98)
        art_dir = paths.media_dir() / tid / "artifacts"
        result["artifacts"] = audio.write_artifacts(
            art_dir, result, words_by_lane,
            turns_by_lane=turns_by_lane, uri=Path(path).stem)
        self.store.update(tid, status="done", result=result,
                          timing={"finished_at": time.time()})
        self._progress(tid, "done", "")

    def ensure_diarizer(self, tid: str, diar_slug: str) -> dict:
        """Cold-start the helper diarization model with task-visible progress."""
        if self.model_state(diar_slug) != "running":
            self._progress(tid, "running", "loading the diarization model")
        return self.ensure_running(
            diar_slug, canceled=lambda: self._canceled_peek(tid),
            progress=lambda note: self._progress(tid, "running", f"diarization model: {note}"))

    def _diarize(self, tid: str, entry: dict, p: dict, work_dir, *,
                 timeout: float) -> None:
        """Standalone diarization: who spoke when, per lane (no transcript)."""
        deadline = time.time() + timeout

        def _remaining(what: str) -> float:
            rem = deadline - time.time()
            if rem <= 1:
                raise RuntimeError(f"diarize exceeded request_timeout "
                                   f"({int(timeout)} s) before {what}")
            return rem

        path, wavs = self._prep_audio_lanes(tid, p, work_dir)
        if self._canceled(tid):
            return
        live = [(ln, w) for ln, w in wavs if not ln.get("duplicate_of")]
        audio_s = max(audio.wav_duration(w) for _, w in live)
        self.store.update(tid, status="running", timing={"audio_s": round(audio_s, 1)})
        diar_wall = 0.0
        lanes_out: list[dict] = []
        done_lanes = 0
        for i, (ln, w) in enumerate(wavs):
            lane: dict = {k: ln[k] for k in
                          ("label", "stream", "channel", "title") if k in ln}
            if ln.get("duplicate_of"):
                lane["duplicate_of"] = ln["duplicate_of"]
                lanes_out.append(lane)
                continue
            note = f" lane {i + 1}/{len(wavs)} ({ln['label']})" if len(wavs) > 1 else ""
            lane_s = audio.wav_duration(w)
            detail = f"diarizing{note} ({lane_s / 60:.1f} min of audio)"
            start_pct = 4 + round(done_lanes / len(live) * 92)
            end_pct = 4 + round((done_lanes + 1) / len(live) * 92)
            self._progress(tid, "running", detail, pct=start_pct)
            with self._stage_ticker(tid, detail, start_pct, end_pct,
                                    lane_s / self._expected_rtfx("diar") + 5):
                d = self._diarize_lane(p, w, entry, remaining=_remaining)
            done_lanes += 1
            self._note_rtfx("diar", d.get("rtfx"))
            diar_wall += d.pop("diarize_wall_s", 0.0)
            d["rtfx"] = d.pop("diarize_rtfx", None)
            lane.update(d)
            lanes_out.append(lane)
            if self._canceled(tid):
                return
        self.store.update(tid, timing={"diarize_s": round(diar_wall, 1)})
        result: dict = {"duration_s": round(audio_s, 2), "model": entry["slug"],
                        "num_tracks": len(wavs), "tracks": lanes_out}
        if any(ln.get("duplicate_of") for ln in lanes_out):
            result["duplicate_tracks"] = True
        if len(live) == 1:
            # single-lane convenience: flat fields, same shape consumers already use
            lone = next(ln for ln in lanes_out if not ln.get("duplicate_of"))
            for k in ("num_speakers", "speakers", "turns", "rtfx",
                      "sliver_speakers_merged", "suspicious_speaker_count"):
                if k in lone:
                    result[k] = lone[k]
        art_dir = paths.media_dir() / tid / "artifacts"
        result["artifacts"] = audio.write_diarization_artifacts(
            art_dir, result, uri=Path(path).stem)
        self.store.update(tid, status="done", result=result,
                          timing={"finished_at": time.time()})
        self._progress(tid, "done", "")
