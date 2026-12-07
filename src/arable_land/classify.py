"""Per-grid land classification (legacy v1.6 decision rule) run in parallel over grid cells."""
from __future__ import annotations

import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from arable_land.inputs import GridInput, GridSource, iter_grid_inputs
from arable_land.layout import atomic_path, commit, params_hash, resolve_run, run_paths, run_step, stats_signature
from arable_land.resources import cpu_workers, detect_resources

log = logging.getLogger(__name__)


class ClassificationError(RuntimeError):
    """Raised after all grids were tried when one or more failed (no silent holes in the mosaic)."""


def classify_block(mx, mn, sd, cur, thresholds: dict, codes: dict, nodata_max=None) -> np.ndarray:
    """Legacy rule, first match wins: trees(min) > trees(std) > target > retained > below.

    Comparisons are strict; NaN compares False, so NaN in ``max`` gives 0 and NaN in min/std/current
    falls through to the next rule (legacy behaviour, kept on purpose).
    """
    valid = (mx != nodata_max) if nodata_max is not None else None
    base = mx > thresholds["max"]
    below = mx <= thresholds["max"]
    if valid is not None:
        base &= valid
        below &= valid
    out = np.zeros(mx.shape, dtype=np.uint8)
    out[below] = codes["below"]
    out[base] = codes["retained"]
    out[base & (cur < thresholds["current"])] = codes["target"]
    out[base & (sd < thresholds["std"])] = codes["trees_std"]
    out[base & (mn > thresholds["min"])] = codes["trees_min"]
    return out


def input_signature(grid: GridInput, cfg: dict) -> str:
    """Hash of the grid's input files (name, size, mtime), their acquisition params_hash, the band mapping
    and the classification parameters."""
    ccfg = cfg["classification"]
    return params_hash([stats_signature(grid.files()), grid.params_hash, cfg["inputs"]["bands"],
                        ccfg["thresholds"], ccfg["codes"], ccfg["nodata"]])


def _profile(src: GridSource, ccfg: dict) -> dict:
    return {
        "driver": "GTiff", "height": src.shape[0], "width": src.shape[1], "count": 1, "dtype": "uint8",
        "nodata": ccfg["nodata"], "crs": src.crs, "transform": src.transform, "compress": ccfg["compress"],
        "tiled": True, "blockxsize": ccfg["tile"], "blockysize": ccfg["tile"],
    }


def classify_grid(grid: GridInput, out_path: Path, cfg: dict) -> str:
    """Classify one grid cell into ``out_path`` (atomic). Returns 'done' or 'skipped'."""
    ccfg = cfg["classification"]
    sig = input_signature(grid, cfg)
    if out_path.exists():
        with rasterio.open(out_path) as dst:
            if dst.tags().get("input_signature") == sig:
                return "skipped"
    tmp = atomic_path(out_path)
    with GridSource(grid, cfg["inputs"]["bands"]) as src, rasterio.open(tmp, "w", **_profile(src, ccfg)) as dst:
        rows = ccfg["window_rows"]
        for row in range(0, src.shape[0], rows):
            window = Window(0, row, src.shape[1], min(rows, src.shape[0] - row))
            dst.write(classify_block(*src.read(window), ccfg["thresholds"], ccfg["codes"], src.nodata_max),
                      1, window=window)
        dst.update_tags(input_signature=sig)
    commit(tmp, out_path)
    return "done"


def _worker(grid: GridInput, out_path: str, cfg: dict) -> tuple[str, str, str | None]:
    try:
        return grid.grid_id, classify_grid(grid, Path(out_path), cfg), None
    except Exception as exc:   # collected and reported together at the end, never swallowed
        return grid.grid_id, "failed", f"{type(exc).__name__}: {exc}"


def classified_name(grid_id: str) -> str:
    return f"classified_grid_{grid_id}.tif"


def classify_all(cfg: dict, grids: list[GridInput], out_dir: Path) -> dict:
    """Classify every usable grid in a process pool; raise ``ClassificationError`` listing all failed grids,
    including the ones whose inputs are missing, failed or stale (never classified)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status, failed = {}, {g.grid_id: g.problem for g in grids if g.problem}
    usable = [g for g in grids if not g.problem]
    res = detect_resources(cfg)
    per_worker = int(cfg["classification"]["worker_memory_mb"]) * 1024**2
    workers = max(1, min(len(usable), cpu_workers(res, cfg, mem_per_worker_bytes=per_worker)))
    log.info("classifying %d grids with %d worker processes", len(usable), workers)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(_worker, g, str(out_dir / classified_name(g.grid_id)), cfg) for g in usable]
        for fut in as_completed(futures):
            gid, state, err = fut.result()
            status[gid] = state
            if err:
                failed[gid] = err
    if failed:
        lines = "; ".join(f"grid {g}: {e}" for g, e in sorted(failed.items()))
        raise ClassificationError(f"{len(failed)} of {len(grids)} grids failed: {lines}")
    return {"grids": len(grids), "grids_done": sum(s == "done" for s in status.values()),
            "grids_skipped": sum(s == "skipped" for s in status.values()), "workers": workers}


def run(cfg: dict, run_dir: Path | None = None) -> dict:
    """Step ``classify``: writes ``<run>/classified/classified_grid_<id>.tif`` for every expected grid."""
    run_dir = run_dir or resolve_run(cfg)
    grids = iter_grid_inputs(cfg)
    out_dir = run_paths(cfg, run_dir)["classified"]
    ccfg = cfg["classification"]
    return run_step(
        run_dir, "classify",
        inputs=[f for g in grids for f in g.files()],
        outputs=[out_dir / classified_name(g.grid_id) for g in grids],
        params={"thresholds": ccfg["thresholds"], "codes": ccfg["codes"], "nodata": ccfg["nodata"],
                "source": cfg["inputs"]["source"], "bands": cfg["inputs"]["bands"], "n_grids": len(grids),
                "input_params_hash": params_hash(sorted((g.grid_id, g.params_hash, g.problem) for g in grids))},
        fn=lambda: classify_all(cfg, grids, out_dir),
    )
