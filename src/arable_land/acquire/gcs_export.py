"""Route A: Earth Engine batch export to Cloud Storage, then download to the local machine.

One task per cell: the same image as route B, exported on the cell's lattice window exactly
(``crs`` + ``crsTransform`` + ``dimensions``, no region), to ``<gcs.prefix>/<aoi name>/grid_<id>_<params_hash>``.
Before submitting, the project queue (READY + RUNNING) is counted and only the free part of
``max_queued_tasks * queue_safety_margin`` is used; a task with the same description that is already queued
or running is adopted instead of submitted again. Tasks are polled with growing intervals; finished files are
downloaded in parallel and checked (size and CRC32C against the object), Earth Engine's split files
(``-<row offset>-<col offset>.tif``) are put back together on the window, and the result is rewritten to the
output format without changing a value (checked after writing).

Masked pixels: like route B, every band is unmasked to ``sentinel`` in Earth Engine and turned to NaN here.
"""
from __future__ import annotations

import base64
import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import phenology
from ..auth import gcs_bucket, init_ee
from ..resources import detect_resources, io_threads
from . import (CellJob, Manifest, failed_row, file_tags, nan_equal, ok_row, phenology_dir, write_cell_tif)

log = logging.getLogger(__name__)
ROUTE = "gcs_export"
_DESC_RE = re.compile(r"[^A-Za-z0-9 .,:;_-]")
_ACTIVE = {"PENDING": "READY", "RUNNING": "RUNNING", "CANCELLING": "CANCEL_REQUESTED"}
_STATS_LOCK = threading.Lock()
_DESC_MAX = 100
_RESUBMIT_PATTERNS = ("internal error", "unavailable", "backend error", "deadline", "try again", "quota",
                      "too many", "rate limit", "temporarily")
_HEAVY_PATTERNS = ("memory", "timed out")      # the computation itself is too big: resubmitting rarely helps
_HEAVY_HINT = ("the cell is too heavy for one export; use a smaller grid.cell_acres (new job name) "
               "or acquisition.route: compute_pixels (splits tiles automatically)")


# ---------------------------------------------------------------- names
def object_prefix(cfg: dict, job: CellJob) -> str:
    """Object name of the cell's export without ``.tif``."""
    prefix = str(cfg["acquisition"]["gcs"]["prefix"]).strip("/")
    return f"{prefix}/{cfg['aoi']['name']}/grid_{job.grid_id}_{job.params_hash}"


def cell_blobs(blobs: list[dict], prefix: str) -> list[dict]:
    """Objects of exactly this export: ``<prefix>.tif`` or Earth Engine's split ``<prefix>-<10d>-<10d>.tif``."""
    pat = re.compile(re.escape(prefix) + r"(-\d{10}-\d{10})?\.tif$")
    return sorted((b for b in blobs if pat.fullmatch(b["name"])), key=lambda b: b["name"])


def description(cfg: dict, job: CellJob) -> str:
    """Task description (Earth Engine allows letters, digits, space and . , : ; _ - ; at most 100 chars).

    Only the AOI name part is shortened, so the cell id and params_hash always survive.
    """
    suffix = _DESC_RE.sub("_", f"_grid_{job.grid_id}_{job.params_hash}")
    name = _DESC_RE.sub("_", f"arable_{cfg['aoi']['name']}")
    return name[:_DESC_MAX - len(suffix)] + suffix


# ---------------------------------------------------------------- storage
def list_blobs(bucket, prefix: str) -> list[dict]:
    return [{"name": b.name, "size": int(b.size or 0), "crc32c": b.crc32c or ""}
            for b in bucket.client.list_blobs(bucket, prefix=prefix)]


def file_crc32c_b64(path) -> str:
    import google_crc32c

    c = google_crc32c.Checksum()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            c.update(block)
    return base64.b64encode(c.digest()).decode()


def download_verified(bucket, blob: dict, dest) -> None:
    """Download one object and check size and CRC32C against the listing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    bucket.blob(blob["name"]).download_to_filename(str(tmp), checksum="crc32c")
    if tmp.stat().st_size != blob["size"] or (blob["crc32c"] and file_crc32c_b64(tmp) != blob["crc32c"]):
        tmp.unlink(missing_ok=True)
        raise OSError(f"{blob['name']}: size or CRC32C differs after download")
    tmp.replace(dest)


def _check_piece(p, ds, win, crs: str, n_bands: int) -> tuple[int, int]:
    """(row, col) offset of an export piece in the cell window; raises when it is not on the cell lattice."""
    from rasterio.crs import CRS

    t = ds.transform
    if ds.crs is None or CRS.from_user_input(ds.crs) != CRS.from_user_input(crs):
        raise ValueError(f"{p}: CRS {ds.crs} is not the lattice CRS {crs}")
    if t.b or t.d or abs(t.a - win.res) > 1e-9 * win.res or abs(-t.e - win.res) > 1e-9 * win.res:
        raise ValueError(f"{p}: pixel size ({t.a}, {t.e}) is not the lattice pixel size {win.res}")
    col, row = (t.c - win.x0) / win.res, (win.y0 - t.f) / win.res
    if abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6 or ds.count != n_bands:
        raise ValueError(f"{p}: not on the cell lattice (offset {col}, {row}) or {ds.count} bands")
    r, c = int(round(row)), int(round(col))
    if r < 0 or c < 0 or r >= win.height or c >= win.width:
        raise ValueError(f"{p}: starts outside the cell window (offset {c}, {r})")
    return r, c


def assemble(paths: list, job: CellJob, n_bands: int, sentinel: float, crs: str) -> np.ndarray:
    """Exported file(s) placed on the cell window; the sentinel and any NaN become NaN.

    Every piece must have the lattice CRS and pixel size, and together the pieces must cover every pixel of
    the window exactly once; otherwise ``ValueError`` (the cell is failed, never written with holes).
    """
    import rasterio

    win = job.window
    out = np.full((n_bands, win.height, win.width), np.nan, dtype=np.float32)
    cover = np.zeros((win.height, win.width), dtype=np.uint16)
    for p in paths:
        with rasterio.open(p) as ds:
            r, c = _check_piece(p, ds, win, crs, n_bands)
            data = ds.read().astype(np.float32)
            h, w = min(ds.height, win.height - r), min(ds.width, win.width - c)
            if (h, w) != (ds.height, ds.width):
                outside = data[:, h:, :], data[:, :, w:]
                if any(np.any(np.isfinite(a) & (a != np.float32(sentinel))) for a in outside):
                    raise ValueError(f"{p}: valid pixels outside the cell window")
            out[:, r:r + h, c:c + w] = data[:, :h, :w]
            cover[r:r + h, c:c + w] += 1
    if (cover != 1).any():
        raise ValueError(f"grid {job.grid_id}: export pieces cover the window incompletely or twice "
                         f"({int((cover == 0).sum())} pixels missing, {int((cover > 1).sum())} covered twice)")
    out[out == np.float32(sentinel)] = np.nan
    return out


def materialise(cfg: dict, bucket, job: CellJob, blobs: list[dict], route: str) -> dict:
    """Download the cell's object(s), rewrite them to the output file, check the values; manifest row."""
    import rasterio

    raw_dir = phenology_dir(cfg) / ".raw" / f"grid_{job.grid_id}"
    paths = [raw_dir / b["name"].rsplit("/", 1)[-1] for b in blobs]
    for blob, path in zip(blobs, paths):
        download_verified(bucket, blob, path)
    n_bands = len(cfg["phenology"]["output"]["bands"])
    arr = assemble(paths, job, n_bands, float(cfg["acquisition"]["compute_pixels"]["sentinel"]),
                   cfg["phenology"]["output"]["crs"])
    write_cell_tif(job.out_path, arr, job.window, cfg, file_tags(job, route))
    with rasterio.open(job.out_path) as ds:
        if not nan_equal(ds.read(), arr):
            raise ValueError(f"{job.out_path.name}: values changed while rewriting")
    shutil.rmtree(raw_dir)
    return ok_row(job, route)


def reuse_from_gcs(cfg: dict, jobs: list[CellJob], manifest: Manifest, active: dict[str, dict]) -> set[int]:
    """Cells whose export with the same params_hash already exists on GCS: downloaded instead of fetched.

    ``active``: queued / running tasks by description (``active_tasks``). A cell whose export is still active is
    not reused (its objects may be incomplete); the export route adopts the task. A cell whose objects cannot be
    downloaded or checked is logged and left for a new fetch; the other cells continue.
    """
    bucket = gcs_bucket(cfg)
    prefix = f"{str(cfg['acquisition']['gcs']['prefix']).strip('/')}/{cfg['aoi']['name']}/"
    blobs = list_blobs(bucket, prefix)
    reused = set()
    for job in jobs:
        cb = cell_blobs(blobs, object_prefix(cfg, job))
        if not cb:
            continue
        if description(cfg, job) in active:
            log.info("grid %d: export task still %s, objects on GCS not reused", job.grid_id,
                     active[description(cfg, job)]["state"])
            continue
        try:
            manifest.put(materialise(cfg, bucket, job, cb, "gcs_copy"))
        except Exception as exc:              # noqa: BLE001 - one bad object must not stop the other cells
            log.warning("grid %d: GCS copy not usable (%s: %s); it will be fetched again", job.grid_id,
                        type(exc).__name__, exc)
            continue
        reused.add(job.grid_id)
        log.info("grid %d: source gcs (%d object(s))", job.grid_id, len(cb))
    return reused


# ---------------------------------------------------------------- Earth Engine tasks
def _list_operations_page(token: str | None) -> dict:
    import ee

    kwargs = {"name": ee.data._get_projects_path(), "pageSize": 500}          # noqa: SLF001
    if token:
        kwargs["pageToken"] = token
    return ee.data._execute_cloud_call(                                          # noqa: SLF001
        ee.data._get_cloud_projects().operations().list(**kwargs))              # noqa: SLF001


def active_tasks(cfg: dict, list_page=_list_operations_page) -> dict[str, dict]:
    """READY / RUNNING tasks of the project by description, from every page of the operation listing.

    No ordering of the listing is assumed: all pages are read, up to ``gcs_export.task_list_max_pages``; when
    more pages remain the run stops (a running task could otherwise be missed and submitted twice).
    """
    max_pages = int(cfg["acquisition"]["gcs_export"]["task_list_max_pages"])
    out, token = {}, None
    for _ in range(max_pages):
        resp = list_page(token)
        for op in resp.get("operations", []):
            md = op.get("metadata") or {}
            if md.get("state") in _ACTIVE:
                out[md.get("description", "")] = {"id": op["name"].rsplit("/", 1)[-1], "state": _ACTIVE[md["state"]]}
        token = resp.get("nextPageToken")
        if not token:
            return out
    raise RuntimeError(f"the project's task list has more than {max_pages} pages; raise "
                       "acquisition.gcs_export.task_list_max_pages so running tasks are not missed")


def headroom(cfg: dict, n_active: int) -> int:
    g = cfg["acquisition"]["gcs_export"]
    return max(0, int(float(g["max_queued_tasks"]) * float(g["queue_safety_margin"])) - n_active)


def start_task(cfg: dict, job: CellJob) -> str:
    """Submit the cell's export; returns the task id."""
    import ee

    g, cp = cfg["acquisition"]["gcs_export"], cfg["acquisition"]["compute_pixels"]
    image = phenology.build_image(job.geom, cfg).unmask(float(cp["sentinel"]), False)
    task = ee.batch.Export.image.toCloudStorage(
        image=image, description=description(cfg, job), bucket=cfg["acquisition"]["gcs"]["bucket"],
        fileNamePrefix=object_prefix(cfg, job), crs=cfg["phenology"]["output"]["crs"],
        crsTransform=job.window.transform(), dimensions=[job.window.width, job.window.height],
        maxPixels=int(float(g["max_pixels"])), fileFormat="GeoTIFF")
    task.start()
    return task.id


def task_states(ids: list[str]) -> dict[str, dict]:
    import ee

    out = {}
    for i in range(0, len(ids), 64):
        for st in ee.data.getTaskStatus(ids[i:i + 64]):
            out[st["id"]] = {"state": st.get("state", "UNKNOWN"), "error": st.get("error_message", "")}
    return out


def resubmit_decision(error: str, tries: int, heavy_tries: int, g: dict) -> tuple[bool, bool, str]:
    """(resubmit?, heavy error?, reason for a failed row). Memory / time-out errors get at most
    ``heavy_resubmits`` resubmissions, other transient errors up to ``submit_attempts`` submissions."""
    low = error.lower()
    if any(p in low for p in _HEAVY_PATTERNS):
        if heavy_tries < int(g["heavy_resubmits"]):
            return True, True, ""
        return False, True, f"{error} ({_HEAVY_HINT})"
    if any(p in low for p in _RESUBMIT_PATTERNS) and tries < int(g["submit_attempts"]):
        return True, False, ""
    return False, False, error


def fetch(cfg: dict, jobs: list[CellJob], manifest: Manifest) -> dict:
    """Submit (within the queue limit), poll, download and record every job."""
    init_ee(cfg, high_volume=False)
    g = cfg["acquisition"]["gcs_export"]
    bucket = gcs_bucket(cfg)
    threads = g["download_threads"] if isinstance(g["download_threads"], int) else io_threads(detect_resources(cfg), cfg)
    stats = {"tasks_submitted": 0, "tasks_adopted": 0, "resubmits": 0, "polls": 0, "objects": 0,
             "bytes_downloaded": 0, "cells_written": 0, "cells_failed": 0}
    waiting = list(jobs)
    running: dict[str, CellJob] = {}           # task id -> job
    tries = {j.grid_id: 0 for j in jobs}
    heavy = {j.grid_id: 0 for j in jobs}
    t0, interval = time.time(), float(g["poll_start_s"])
    with ThreadPoolExecutor(threads) as pool:
        downloads = []
        while waiting or running:
            if waiting:
                active = active_tasks(cfg)
                for job in list(waiting):
                    adopted = active.get(description(cfg, job))
                    if adopted:
                        running[adopted["id"]] = job
                        waiting.remove(job)
                        stats["tasks_adopted"] += 1
                free = headroom(cfg, len(active))
                for job in waiting[:free]:
                    running[start_task(cfg, job)] = job
                    tries[job.grid_id] += 1
                    stats["tasks_submitted"] += 1
                waiting = waiting[free:]
                log.info("queue: %d active in project, %d submitted, %d waiting", len(active),
                         stats["tasks_submitted"], len(waiting))
            time.sleep(interval)
            interval = min(float(g["poll_max_s"]), interval * 1.5)
            stats["polls"] += 1
            for tid, st in task_states(list(running)).items():
                job = running[tid]
                if st["state"] == "COMPLETED":
                    del running[tid]
                    downloads.append(pool.submit(_download_one, cfg, bucket, job, stats))
                elif st["state"] in ("FAILED", "CANCELLED"):
                    del running[tid]
                    retry, is_heavy, reason = resubmit_decision(st["error"], tries[job.grid_id],
                                                                heavy[job.grid_id], g)
                    if retry:
                        heavy[job.grid_id] += is_heavy
                        stats["resubmits"] += 1
                        waiting.append(job)
                        log.warning("grid %d task %s: %s; submitted again", job.grid_id, st["state"], st["error"])
                    else:
                        manifest.put(failed_row(job, ROUTE, f"{st['state']}: {reason}"))
                        stats["cells_failed"] += 1
            if time.time() - t0 > float(g["timeout_h"]) * 3600:
                for job in list(running.values()) + waiting:
                    manifest.put(failed_row(job, ROUTE, "timed out waiting for the export"))
                    stats["cells_failed"] += 1
                break
        for fut in downloads:
            row = fut.result()
            manifest.put(row)
            stats["cells_written" if row["status"] == "ok" else "cells_failed"] += 1
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats


def _download_one(cfg: dict, bucket, job: CellJob, stats: dict) -> dict:
    """Manifest row for a finished export (failed row when the files cannot be fetched or checked)."""
    try:
        blobs = cell_blobs(list_blobs(bucket, object_prefix(cfg, job)), object_prefix(cfg, job))
        if not blobs:
            raise FileNotFoundError(f"no exported object under {object_prefix(cfg, job)}")
        row = materialise(cfg, bucket, job, blobs, ROUTE)
        with _STATS_LOCK:
            stats["objects"] += len(blobs)
            stats["bytes_downloaded"] += sum(b["size"] for b in blobs)
        log.info("grid %d: source earth_engine (export, %d object(s))", job.grid_id, len(blobs))
        return row
    except Exception as exc:                      # noqa: BLE001 - recorded as a failed cell, run continues
        return failed_row(job, ROUTE, str(exc)[:300])
