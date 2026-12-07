"""Route B: pixels straight from Earth Engine to the local machine (``ee.data.computePixels``, high-volume endpoint).

Each cell's window is cut into square tiles of ``tile_px`` (and never more than ``max_request_bytes``).
All tiles of all cells share one pool of ``max_concurrent_requests`` threads (Earth Engine serves about 40
requests of one user at once). A tile that keeps failing with a computation error (memory, time-out, too
many concurrent aggregations) is split into 4 and fetched again, down to ``min_tile_px``; service errors
(rate limit, 5xx, network) are retried with exponential back-off.

Masked pixels: NUMPY_NDARRAY carries no mask, so a masked float pixel would arrive as a plain number.
Every band is therefore unmasked to ``sentinel`` in Earth Engine (band by band, so a pixel masked in one
band keeps its value in the others) and the sentinel becomes NaN on the local machine.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import phenology
from ..auth import init_ee
from ..grid import Window
from ..resources import detect_resources, memory_budget_bytes
from . import CellJob, Manifest, failed_row, file_tags, ok_row, write_cell_tif

log = logging.getLogger(__name__)
ROUTE = "compute_pixels"
_SPLIT_PATTERNS = ("memory", "timed out", "timeout", "too many concurrent aggregations", "computation too large",
                   "too complex", "capacity")
_RETRY_PATTERNS = ("quota", "too many requests", "rate limit", "429", "resource exhausted", "resource_exhausted",
                   "internal error", "unavailable", "backend error", "deadline", "connection", "broken pipe",
                   "try again", " 500", " 502", " 503", " 504", "temporarily")


class Stats:
    """Thread-safe counters of one fetch."""

    def __init__(self):
        self._lock = threading.Lock()
        self.c = {"requests": 0, "retries": 0, "splits": 0, "bytes_received": 0, "cells_written": 0,
                  "cells_failed": 0}

    def add(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.c[key] += n


def error_kind(message: str) -> str:
    """'split' (computation too heavy for one request), 'retry' (service / network) or 'fatal'."""
    m = (message or "").lower()
    if any(p in m for p in _RETRY_PATTERNS) and "too many concurrent aggregations" not in m:
        return "retry"
    if any(p in m for p in _SPLIT_PATTERNS):
        return "split"
    return "fatal"


def tile_side(cp: dict, n_bands: int) -> int:
    """Tile side: ``tile_px`` capped so one float32 tile of ``n_bands`` stays under ``max_request_bytes``."""
    by_bytes = int((int(cp["max_request_bytes"]) / (n_bands * 4)) ** 0.5)
    return max(1, min(int(cp["tile_px"]), by_bytes))


def tiles(width: int, height: int, side: int) -> list[tuple[int, int, int, int]]:
    """(col_off, row_off, w, h) tiles covering width x height."""
    return [(c, r, min(side, width - c), min(side, height - r))
            for r in range(0, height, side) for c in range(0, width, side)]


def quarters(t: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """A tile split into (up to) 4 parts; a 1-pixel-wide side is not split."""
    c, r, w, h = t
    w1, h1 = max(1, w // 2), max(1, h // 2)
    parts = [(c, r, w1, h1), (c + w1, r, w - w1, h1), (c, r + h1, w1, h - h1), (c + w1, r + h1, w - w1, h - h1)]
    return [p for p in parts if p[2] > 0 and p[3] > 0]


def request(image, bands: list[str], win: Window, crs: str) -> dict:
    """computePixels request for ``win`` on the shared lattice."""
    return {"expression": image, "fileFormat": "NUMPY_NDARRAY", "bandIds": bands,
            "grid": {"dimensions": {"width": win.width, "height": win.height}, "crsCode": crs,
                     "affineTransform": {"scaleX": win.res, "shearX": 0, "translateX": win.x0,
                                         "shearY": 0, "scaleY": -win.res, "translateY": win.y0}}}


def to_float_bands(arr: np.ndarray, bands: list[str], sentinel: float) -> np.ndarray:
    """Structured NUMPY_NDARRAY result -> (bands, h, w) float32 with the sentinel as NaN."""
    out = np.stack([np.asarray(arr[b], dtype=np.float32) for b in bands])
    out[out == np.float32(sentinel)] = np.nan
    return out


def fetch_tile(fetch_fn, t: tuple[int, int, int, int], cp: dict, stats: Stats, sleep=time.sleep) -> list:
    """[(tile, array)] for tile ``t``: retried, and split into 4 when a computation error persists.

    ``fetch_fn(t) -> (bands, h, w) array`` does the request (tests pass a fake).
    """
    attempts, min_side = int(cp["attempts"]), int(cp["min_tile_px"])
    last = ""
    for attempt in range(attempts):
        try:
            stats.add("requests")
            return [(t, fetch_fn(t))]
        except Exception as exc:                  # noqa: BLE001 - classified below; unknown errors re-raise
            last = str(exc)
            kind = error_kind(last)
            if kind == "fatal":
                raise
            if kind == "split" and attempt >= 1 and max(t[2], t[3]) > min_side:
                break                             # tried twice: smaller tiles instead of more waiting
            if attempt < attempts - 1:
                stats.add("retries")
                sleep(min(float(cp["backoff_max_s"]), 2.0 ** attempt) + random.uniform(0, 1))
    if error_kind(last) == "split" and max(t[2], t[3]) > min_side:
        stats.add("splits")
        log.warning("tile %s keeps failing (%s): split into 4", t, last[:120])
        return [part for q in quarters(t) for part in fetch_tile(fetch_fn, q, cp, stats, sleep)]
    raise RuntimeError(f"tile {t} failed after {attempts} attempts: {last[:300]}")


def fetch_cell(job: CellJob, cfg: dict, pool: ThreadPoolExecutor, stats: Stats) -> np.ndarray:
    """The cell's (bands, h, w) float32 array, tiles fetched in the shared pool."""
    import ee

    cp = cfg["acquisition"]["compute_pixels"]
    bands = list(cfg["phenology"]["output"]["bands"])
    crs = cfg["phenology"]["output"]["crs"]
    image = phenology.build_image(job.geom, cfg).unmask(float(cp["sentinel"]), False)
    win = job.window
    out = np.full((len(bands), win.height, win.width), np.nan, dtype=np.float32)

    def get(t):
        arr = ee.data.computePixels(request(image, bands, win.sub(*t), crs))
        stats.add("bytes_received", arr.nbytes)
        return to_float_bands(arr, bands, float(cp["sentinel"]))

    futures = [pool.submit(fetch_tile, get, t, cp, stats) for t in tiles(win.width, win.height, tile_side(cp, len(bands)))]
    for fut in futures:
        for (c, r, w, h), block in fut.result():
            out[:, r:r + h, c:c + w] = block
    return out


def fetch(cfg: dict, jobs: list[CellJob], manifest: Manifest) -> dict:
    """Fetch, write and record every job; one failed cell does not stop the others."""
    init_ee(cfg, high_volume=True)
    cp = cfg["acquisition"]["compute_pixels"]
    stats = Stats()
    n_bands = len(cfg["phenology"]["output"]["bands"])
    biggest = max(j.window.width * j.window.height for j in jobs) * n_bands * 4 * 2   # array + write copy
    cells_at_once = max(1, min(len(jobs), int(cp["max_concurrent_requests"]),
                               memory_budget_bytes(detect_resources(cfg), cfg) // biggest))
    t0 = time.time()

    def one(job: CellJob) -> None:
        try:
            arr = fetch_cell(job, cfg, pool, stats)
            write_cell_tif(job.out_path, arr, job.window, cfg, file_tags(job, ROUTE))
            manifest.put(ok_row(job, ROUTE))
            stats.add("cells_written")
            log.info("grid %d: source earth_engine (computePixels), %d x %d px", job.grid_id, job.window.width,
                     job.window.height)
        except Exception as exc:                  # noqa: BLE001 - recorded as a failed cell, run continues
            manifest.put(failed_row(job, ROUTE, str(exc)[:300]))
            stats.add("cells_failed")

    with ThreadPoolExecutor(int(cp["max_concurrent_requests"])) as pool, ThreadPoolExecutor(cells_at_once) as cells:
        list(cells.map(one, jobs))
    return {**stats.c, "wall_s": round(time.time() - t0, 1), "cells_at_once": cells_at_once}
