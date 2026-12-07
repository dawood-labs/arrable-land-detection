"""Classifier inputs per grid cell: one 4-band file (new) or four single-band rasters (legacy manifest).

``iter_grid_inputs`` hides the difference; ``GridSource`` reads the four statistics of any window.
"""
from __future__ import annotations

import dataclasses
import logging
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from arable_land.config import job_dir, resolve_path

log = logging.getLogger(__name__)
STATS = ("max", "min", "std", "current")   # order of the arrays returned by GridSource.read


@dataclass(frozen=True)
class GridInput:
    """Where the four statistics of one grid cell live. ``sources`` maps stat -> (raster path, band index).

    ``params_hash``: acquisition hash the file must carry (stack source). ``problem``: why the cell cannot be
    used ('' when it can); such a cell is reported as failed and never classified.
    """
    grid_id: str
    sources: dict[str, tuple[str, int]]
    params_hash: str = ""
    problem: str = ""

    def files(self) -> list[Path]:
        return sorted({Path(p) for p, _ in self.sources.values() if "://" not in p})


def _gdal_path(uri: str) -> str:
    """gs:// uris are read through GDAL's /vsigs/ (credentials come from the environment)."""
    return "/vsigs/" + uri[len("gs://"):] if uri.startswith("gs://") else uri


def stack_problem(job, row: dict | None, cfg: dict) -> str:
    """'' when the cell's 4-band file is the current acquisition output, else the reason it is not.

    Usable only if the manifest row says ok with the hash of the current config and cell geometry, and the
    file passes the acquisition check (same hash tag, bands, shape, origin) with the size the manifest recorded.
    """
    from arable_land.acquire import check_cell_file

    if row is None or not job.out_path.exists():
        return "missing (no phenology file or no manifest row; run acquire)"
    if row.get("status") != "ok":
        return f"failed (manifest status '{row.get('status')}'; run acquire)"
    if row.get("params_hash") != job.params_hash:
        return (f"stale parameters (manifest params_hash {row.get('params_hash')}, current config and cell "
                f"give {job.params_hash}; run acquire)")
    reason = check_cell_file(job.out_path, job, cfg)
    if reason == "params_hash differs":
        return f"stale parameters (file params_hash tag differs from {job.params_hash}; run acquire)"
    if reason:
        return f"file check failed: {reason}"
    if job.out_path.stat().st_size != int(row.get("bytes") or -1):
        return "file changed since acquisition (size differs from the manifest; run acquire)"
    return ""


def _stack_inputs(cfg: dict) -> list[GridInput]:
    """Every grid cell with its 4-band file; cells that are missing, failed or stale carry a ``problem``."""
    from arable_land.acquire import Manifest, make_jobs

    icfg = cfg["inputs"]
    folder = job_dir(cfg) / icfg["stack_dir"]
    manifest = Manifest(folder / "manifest.csv")
    out = []
    for job in make_jobs(cfg):
        job = dataclasses.replace(job, out_path=folder / icfg["stack_pattern"].format(grid_id=job.grid_id))
        problem = stack_problem(job, manifest.get(job.grid_id), cfg)
        if problem:
            log.error("grid %s not usable: %s", job.grid_id, problem)
        out.append(GridInput(str(job.grid_id), {stat: (str(job.out_path), 0) for stat in STATS},
                             job.params_hash, problem))
    return out


def _manifest_inputs(cfg: dict) -> list[GridInput]:
    icfg = cfg["inputs"]
    if not icfg.get("legacy_manifest"):
        raise KeyError("inputs.legacy_manifest is required when inputs.source is 'legacy_manifest'")
    df = pd.read_csv(resolve_path(cfg, icfg["legacy_manifest"]))
    cols = icfg["manifest_columns"]
    return [
        GridInput(str(row["grid_id"]), {s: (_gdal_path(str(row[cols[s]])), 1) for s in STATS})
        for _, row in df.iterrows()
    ]


def iter_grid_inputs(cfg: dict) -> list[GridInput]:
    """One ``GridInput`` per expected grid cell, in a stable order (sorted by id as text)."""
    source = cfg["inputs"]["source"]
    if source == "stack":
        items = _stack_inputs(cfg)
    elif source == "legacy_manifest":
        items = _manifest_inputs(cfg)
    else:
        raise ValueError(f"inputs.source must be 'stack' or 'legacy_manifest', got {source!r}")
    return sorted(items, key=lambda g: g.grid_id)


class GridSource:
    """Open rasters of one grid cell. Checks that all four statistics share CRS, shape and transform."""

    def __init__(self, grid: GridInput, band_names: dict[str, str]):
        self.grid, self.band_names = grid, band_names
        self._stack = ExitStack()

    def __enter__(self) -> "GridSource":
        datasets, self._index = {}, {}
        for stat in STATS:
            path, band = self.grid.sources[stat]
            if path not in datasets:
                datasets[path] = self._stack.enter_context(rasterio.open(path))
            ds = datasets[path]
            self._index[stat] = (ds, band or self._band_by_description(ds, self.band_names[stat]))
        ref = self._index["max"][0]
        for stat in STATS[1:]:
            ds = self._index[stat][0]
            if not (ds.crs == ref.crs and ds.shape == ref.shape and ds.transform == ref.transform):
                raise ValueError(f"grid {self.grid.grid_id}: '{stat}' differs from 'max' in CRS, shape or transform")
        self.crs, self.shape, self.transform = ref.crs, ref.shape, ref.transform
        self.nodata_max = ref.nodata
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    @staticmethod
    def _band_by_description(ds, name: str) -> int:
        if name not in ds.descriptions:
            raise ValueError(f"{ds.name}: no band described as '{name}' (found {ds.descriptions})")
        return ds.descriptions.index(name) + 1

    def read(self, window: Window) -> tuple[np.ndarray, ...]:
        """The four statistics of ``window`` as raw arrays (max, min, std, current)."""
        return tuple(ds.read(band, window=window) for ds, band in (self._index[s] for s in STATS))
