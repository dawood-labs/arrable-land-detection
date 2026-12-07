"""Raster sliver chain (legacy v1.6): ordered GDAL sieve passes with conservation checks."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.features import sieve

from arable_land.layout import atomic_path, commit, resolve_run, run_paths, run_step
from arable_land.resources import detect_resources, memory_budget_bytes

log = logging.getLogger(__name__)


def _sieve_pass(data: np.ndarray, size: int, connectivity: int, nodata_value: int,
                protected_values: Optional[list[int]] = None, absorb_into_protected: bool = False) -> np.ndarray:
    """One sieve pass. agnostic: all classes take part. protected: protected pixels are masked out.
    absorb_into_protected: sieve runs agnostic, then pixels that were protected before are restored."""
    valid = data != nodata_value
    if absorb_into_protected:
        snapshot = np.isin(data, protected_values)
        out = sieve(data, size=size, mask=valid, connectivity=connectivity)
        out[snapshot] = data[snapshot]
        return out
    if protected_values:
        valid &= ~np.isin(data, protected_values)
    return sieve(data, size=size, mask=valid, connectivity=connectivity)


def _assert_conservation(pre: np.ndarray, post: np.ndarray, nodata_value: int,
                         protected_values: Optional[list[int]], absorb_into_protected: bool, pass_name: str) -> int:
    """Hard checks on class histograms; returns the number of reassigned pixels."""
    pre_valid = int(pre.sum() - pre[nodata_value])
    post_valid = int(post.sum() - post[nodata_value])
    if pre_valid != post_valid:
        raise RuntimeError(f"Pass '{pass_name}': valid pixel count changed ({pre_valid} -> {post_valid}).")
    for pv in protected_values or []:
        if absorb_into_protected:
            if post[pv] < pre[pv]:
                raise RuntimeError(f"Pass '{pass_name}': protected class {pv} lost pixels "
                                   f"({int(pre[pv])} -> {int(post[pv])}).")
        elif pre[pv] != post[pv]:
            raise RuntimeError(f"Pass '{pass_name}': protected class {pv} count changed "
                               f"({int(pre[pv])} -> {int(post[pv])}).")
    return int(np.abs(post.astype(np.int64) - pre.astype(np.int64)).sum() // 2)


def class_histogram(data: np.ndarray, chunk_px: int = 1 << 22) -> np.ndarray:
    """Pixel count per value (256 bins) of a uint8 raster, counted in chunks: ``np.bincount`` on the whole
    raster would make an 8-byte-per-pixel index copy."""
    flat = data.reshape(-1)
    hist = np.zeros(256, dtype=np.int64)
    for i in range(0, flat.size, chunk_px):
        hist += np.bincount(flat[i:i + chunk_px], minlength=256)
    return hist


def apply_sieve_chain(data: np.ndarray, scfg: dict) -> tuple[np.ndarray, list[dict]]:
    """Run all passes in order. Returns the smoothed array and the reassigned-pixel count per pass."""
    nodata = scfg["nodata_value"]
    report = []
    for p in scfg["passes"]:
        pre = class_histogram(data)
        data = _sieve_pass(data, p["size"], p["connectivity"], nodata, p.get("protected_values"),
                           p.get("absorb_into_protected", False))
        post = class_histogram(data)
        moved = _assert_conservation(pre, post, nodata, p.get("protected_values"),
                                     p.get("absorb_into_protected", False), p["name"])
        report.append({"pass": p["name"], "pixels_reassigned": moved})
        log.info("sieve pass %s: %d pixels reassigned", p["name"], moved)
    return data, report


def sieve_file(src_path: Path, out_path: Path, cfg: dict) -> dict:
    """Sieve a whole raster (clumps can span the whole image, so it is held in memory)."""
    scfg = cfg["sieve"]
    with rasterio.open(src_path) as src:
        need = src.width * src.height * scfg["memory_factor"]
        budget = memory_budget_bytes(detect_resources(cfg), cfg)
        if need > budget:
            raise MemoryError(f"sieve holds the whole raster in memory and needs about {need / 1e9:.1f} GB "
                              f"({src.width} x {src.height} px x {scfg['memory_factor']} bytes), budget is "
                              f"{budget / 1e9:.1f} GB; not started")
        data, profile = src.read(1), src.profile.copy()
    data, report = apply_sieve_chain(data, scfg)
    profile.update(compress=scfg["compress"])
    tmp = atomic_path(out_path)
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data, 1)
    commit(tmp, out_path)
    return {"passes": report}


def run(cfg: dict, run_dir: Path | None = None) -> dict:
    """Step ``sieve``: ``<run>/mosaic/<aoi>_arable_mosaic_smoothed.tif`` from the raw mosaic."""
    run_dir = run_dir or resolve_run(cfg, start_new_allowed=False)
    paths = run_paths(cfg, run_dir)
    return run_step(run_dir, "sieve", inputs=[paths["mosaic_raw"]], outputs=[paths["mosaic_smoothed"]],
                    params=cfg["sieve"], fn=lambda: sieve_file(paths["mosaic_raw"], paths["mosaic_smoothed"], cfg))
