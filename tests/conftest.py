from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arable_land import grid
from arable_land.acquire import Manifest, file_tags, make_jobs, manifest_path, ok_row, write_cell_tif
from arable_land.config import deep_merge, load_defaults
from synthetic_data import cells_frame, grid_transform, threshold_stats, write_aoi, irregular_aoi

GRID_H, GRID_W, GRID_ROWS, GRID_COLS = 300, 400, 2, 2


@pytest.fixture
def make_cfg(tmp_path):
    def _make(**over) -> dict:
        cfg = deep_merge(load_defaults(), {"aoi": {"name": "synthetic", "path": str(tmp_path / "aoi.gpkg")},
                                           "paths": {"work_dir": str(tmp_path / "runs")},
                                           "phenology": {"history_start": "2025-01-01", "history_end": "2026-01-01"}})
        return deep_merge(cfg, over)
    return _make


def write_stack_job(cfg: dict, seeds: dict[int, int] | None = None) -> Path:
    """Grid file (with signature), one 4-band phenology file per cell and an ok manifest, as acquire writes them."""
    job = Path(cfg["paths"]["work_dir"]) / "synthetic"
    boxes, gid = [], 0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            gid += 1
            tr = grid_transform(r, c, GRID_H, GRID_W)
            boxes.append((gid, (tr.c, tr.f - GRID_H * abs(tr.e), tr.c + GRID_W * tr.a, tr.f)))
    xs = [b[1][0] for b in boxes] + [b[1][2] for b in boxes]
    ys = [b[1][1] for b in boxes] + [b[1][3] for b in boxes]
    write_aoi(Path(cfg["aoi"]["path"]), irregular_aoi((min(xs), min(ys), max(xs), max(ys))))
    cells = cells_frame(boxes)
    grid.write_grid(grid.grid_path(cfg), cells, cells, grid.grid_meta(cfg, grid.read_aoi(cfg)))
    thr = cfg["classification"]["thresholds"]
    manifest = Manifest(manifest_path(cfg))
    for j in make_jobs(cfg):
        assert (j.window.height, j.window.width) == (GRID_H, GRID_W)
        stats = np.stack(threshold_stats((GRID_H, GRID_W), seed=(seeds or {}).get(j.grid_id, j.grid_id), thr=thr))
        write_cell_tif(j.out_path, stats, j.window, cfg, file_tags(j, "compute_pixels"))
        manifest.put(ok_row(j, "compute_pixels"))
    return job


@pytest.fixture
def stack_job(make_cfg):
    """A job folder with a grid file and one 4-band phenology file per cell (2 x 2 cells, shared lattice)."""
    cfg = make_cfg(run={"strategy": "new"})
    return cfg, write_stack_job(cfg)
