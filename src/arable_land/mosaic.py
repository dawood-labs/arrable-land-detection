"""Mosaic of the classified grid cells (legacy: rasterio merge, method 'first', files in name order)."""
from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path

import rasterio
from rasterio.merge import merge

from arable_land.classify import classified_name
from arable_land.inputs import iter_grid_inputs
from arable_land.layout import atomic_path, commit, resolve_run, run_paths, run_step

log = logging.getLogger(__name__)


def mosaic_files(files: list[Path], out_path: Path, mcfg: dict) -> None:
    """Merge ``files`` (sorted by name, like the legacy bucket listing) into ``out_path``, windowed on disk."""
    files = sorted(files, key=lambda p: p.name)
    tmp = atomic_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwds = {"driver": "GTiff", "compress": mcfg["compress"], "BIGTIFF": mcfg["bigtiff"],
            "tiled": True, "blockxsize": mcfg["tile"], "blockysize": mcfg["tile"]}
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(f)) for f in files]
        merge(sources, dst_path=tmp, dst_kwds=kwds, mem_limit=mcfg["mem_limit_mb"])
    commit(tmp, out_path)


def run(cfg: dict, run_dir: Path | None = None) -> dict:
    """Step ``mosaic``: ``<run>/mosaic/<aoi>_arable_mosaic_raw.tif``; fails loudly if any grid is missing."""
    run_dir = run_dir or resolve_run(cfg, start_new_allowed=False)
    paths = run_paths(cfg, run_dir)
    expected = [paths["classified"] / classified_name(g.grid_id) for g in iter_grid_inputs(cfg)]
    missing = [p.name for p in expected if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} classified grids missing (no holes allowed): {missing}")
    mcfg = cfg["mosaic"]
    return run_step(
        run_dir, "mosaic", inputs=expected, outputs=[paths["mosaic_raw"]], params=mcfg,
        fn=lambda: mosaic_files(expected, paths["mosaic_raw"], mcfg) or {"input_grids": len(expected)},
    )
