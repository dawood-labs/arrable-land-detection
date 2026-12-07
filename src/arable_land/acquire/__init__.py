"""Phenology acquisition: one 4-band GeoTIFF per grid cell, by either route, reusing what already exists.

Per cell, in this order (cost rule: never ask Earth Engine for what exists):
1. ``local``: ``phenology/grid_<id>.tif`` whose manifest row has the same params_hash and size, and that opens
   with the expected bands, shape and params_hash tag -> kept as it is;
2. ``gcs``: a finished export of the same params_hash under ``acquisition.gcs.prefix`` -> downloaded, checked,
   rewritten to the output format;
3. ``earth_engine``: fetched by the configured route (``compute_pixels`` or ``gcs_export``).
S3 is not searched (out of scope).

Output file format: float32, 4 bands with descriptions ``phenology.output.bands``, masked = NaN (nodata tag NaN),
EPSG:4326 on the shared lattice (see ``grid``), deflate + predictor 3, tiled 256, tag ``params_hash``.
Manifest ``phenology/manifest.csv``: one row per cell; ``path`` is relative to the manifest's folder.
"""
from __future__ import annotations

import csv
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import grid as grid_mod
from .. import phenology
from ..config import job_dir

log = logging.getLogger(__name__)
MANIFEST_COLUMNS = ["grid_id", "path", "route", "status", "bytes", "width", "height", "fetched_at", "params_hash",
                    "error"]
ROUTES = ("compute_pixels", "gcs_export")


@dataclass(frozen=True)
class CellJob:
    grid_id: int
    geom: object            # shapely geometry, EPSG:4326 vertices
    window: grid_mod.Window
    params_hash: str
    out_path: Path


def phenology_dir(cfg: dict) -> Path:
    return job_dir(cfg) / "phenology"


def manifest_path(cfg: dict) -> Path:
    return phenology_dir(cfg) / "manifest.csv"


def make_jobs(cfg: dict) -> list[CellJob]:
    """One job per grid cell: geometry in EPSG:4326, lattice window, params_hash, output path."""
    cells = grid_mod.read_cells(cfg)
    out = cfg["phenology"]["output"]
    if out["crs"] != "EPSG:4326":
        raise ValueError("phenology.output.crs must be EPSG:4326 (the lattice is defined in degrees)")
    res = grid_mod.pixel_size_deg(float(out["scale_m"]))
    jobs = []
    for gid, geom in zip(cells["grid_id"], cells.geometry):
        g4 = grid_mod.cell_geometry_4326(geom, cells.crs)
        jobs.append(CellJob(int(gid), g4, grid_mod.lattice_window(g4.bounds, res), phenology.params_hash(cfg, g4),
                            phenology_dir(cfg) / f"grid_{int(gid)}.tif"))
    return jobs


# ---------------------------------------------------------------- file format
def write_cell_tif(path: Path, arr: np.ndarray, window: grid_mod.Window, cfg: dict, tags: dict) -> None:
    """Write the (bands, height, width) float32 array atomically (tmp file + rename)."""
    import rasterio
    from rasterio.transform import Affine

    o = cfg["acquisition"]["output"]
    bands = cfg["phenology"]["output"]["bands"]
    if arr.shape != (len(bands), window.height, window.width):
        raise ValueError(f"{path.name}: array {arr.shape} does not fit window {window}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    profile = dict(driver="GTiff", width=window.width, height=window.height, count=len(bands), dtype="float32",
                   crs=cfg["phenology"]["output"]["crs"], nodata=float("nan"),
                   transform=Affine(window.res, 0.0, window.x0, 0.0, -window.res, window.y0),
                   compress=o["compress"], predictor=int(o["predictor"]), tiled=True,
                   blockxsize=int(o["block_px"]), blockysize=int(o["block_px"]))
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr.astype("float32", copy=False))
        dst.descriptions = tuple(bands)
        dst.update_tags(**{k: str(v) for k, v in tags.items()})
    tmp.replace(path)


def check_cell_file(path: Path, job: CellJob, cfg: dict) -> str:
    """'' when the file is a complete output for this job, else the reason it is not."""
    import rasterio

    if not path.exists():
        return "missing"
    try:
        with rasterio.open(path) as ds:
            if ds.count != len(cfg["phenology"]["output"]["bands"]) or ds.dtypes[0] != "float32":
                return "wrong bands"
            if (ds.width, ds.height) != (job.window.width, job.window.height):
                return "wrong shape"
            if abs(ds.transform.c - job.window.x0) > 1e-9 or abs(ds.transform.f - job.window.y0) > 1e-9:
                return "wrong origin"
            if ds.tags().get("params_hash") != job.params_hash:
                return "params_hash differs"
            ds.read(1, window=((0, 1), (0, 1)))
    except rasterio.errors.RasterioIOError as exc:
        return f"unreadable: {exc}"
    return ""


def nan_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def file_tags(job: CellJob, route: str) -> dict:
    return {"params_hash": job.params_hash, "grid_id": job.grid_id, "route": route,
            "logic_version": phenology.LOGIC_VERSION}


# ---------------------------------------------------------------- manifest
class Manifest:
    """Thread-safe manifest: rows by grid_id, rewritten atomically after every change (resumable)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.rows: dict[int, dict] = {}
        if path.exists():
            with path.open(newline="") as f:
                self.rows = {int(r["grid_id"]): r for r in csv.DictReader(f)}

    def get(self, grid_id: int) -> dict | None:
        return self.rows.get(grid_id)

    def put(self, row: dict) -> None:
        with self._lock:
            self.rows[int(row["grid_id"])] = {k: row.get(k, "") for k in MANIFEST_COLUMNS}
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
            w.writeheader()
            w.writerows(self.rows[k] for k in sorted(self.rows))
        tmp.replace(self.path)


def ok_row(job: CellJob, route: str) -> dict:
    return {"grid_id": job.grid_id, "path": job.out_path.name, "route": route, "status": "ok",
            "bytes": job.out_path.stat().st_size, "width": job.window.width, "height": job.window.height,
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "params_hash": job.params_hash}


def failed_row(job: CellJob, route: str, reason: str) -> dict:
    log.error("grid %d failed (%s): %s", job.grid_id, route, reason)
    return {"grid_id": job.grid_id, "path": job.out_path.name, "route": route, "status": "failed", "bytes": 0,
            "width": job.window.width, "height": job.window.height, "fetched_at": "", "params_hash": job.params_hash,
            "error": reason[:500]}


def local_ok(job: CellJob, row: dict | None, cfg: dict) -> bool:
    """Manifest row and file agree (params_hash, size, status) and the file passes ``check_cell_file``."""
    if not row or row.get("status") != "ok" or row.get("params_hash") != job.params_hash:
        return False
    if not job.out_path.exists() or job.out_path.stat().st_size != int(row.get("bytes") or -1):
        return False
    return check_cell_file(job.out_path, job, cfg) == ""


# ---------------------------------------------------------------- driver
def run(cfg: dict) -> Path:
    """Acquire every cell's phenology file; returns the manifest path."""
    route = cfg["acquisition"]["route"]
    if route not in ROUTES:
        raise ValueError(f"acquisition.route must be one of {ROUTES}, got {route!r}")
    t0 = time.time()
    jobs = make_jobs(cfg)
    manifest = Manifest(manifest_path(cfg))
    sources: dict[int, str] = {}
    todo = []
    for job in jobs:
        if local_ok(job, manifest.get(job.grid_id), cfg):
            sources[job.grid_id] = "local"
            log.info("grid %d: source local (%s)", job.grid_id, job.out_path.name)
        else:
            todo.append(job)
    stats: dict = {}
    if todo and cfg["acquisition"]["reuse_gcs"] and cfg["acquisition"]["gcs"].get("bucket"):
        from ..auth import init_ee
        from . import gcs_export

        init_ee(cfg, high_volume=False)
        reused = gcs_export.reuse_from_gcs(cfg, todo, manifest, gcs_export.active_tasks(cfg))
        for gid in reused:
            sources[gid] = "gcs"
        todo = [j for j in todo if j.grid_id not in reused]
    if todo:
        log.info("%d of %d cells need Earth Engine (route %s)", len(todo), len(jobs), route)
        if route == "compute_pixels":
            from . import compute_pixels as backend
        else:
            from . import gcs_export as backend
        stats = backend.fetch(cfg, todo, manifest)
        for job in todo:
            row = manifest.get(job.grid_id)
            sources[job.grid_id] = "earth_engine" if row and row["status"] == "ok" else "failed"
    metrics = {"route": route, "cells": len(jobs), "wall_s": round(time.time() - t0, 1),
               "sources": {s: sum(v == s for v in sources.values()) for s in sorted(set(sources.values()))},
               "route_stats": stats}
    (phenology_dir(cfg) / "acquire_metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    log.info("acquisition done: %s", metrics)
    failed = [gid for gid, s in sources.items() if s == "failed"]
    if failed:
        reasons = "; ".join(f"grid {gid}: {(manifest.get(gid) or {}).get('error', '')}" for gid in failed[:20])
        raise RuntimeError(f"{len(failed)} cells failed (see manifest column 'error'): {reasons}")
    return manifest.path
