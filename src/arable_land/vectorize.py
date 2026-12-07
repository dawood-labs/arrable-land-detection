"""Polygonise the smoothed mosaic (legacy v1.6: connectivity 8, one feature per clump, field class_id)."""
from __future__ import annotations

import gc
import itertools
import logging
from pathlib import Path
from typing import Iterator

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
import shapely
from rasterio.features import shapes

from arable_land.layout import atomic_path, commit, resolve_run, run_paths, run_step
from arable_land.resources import detect_resources, memory_budget_bytes

log = logging.getLogger(__name__)


def polygons_from_shapes(features: list[tuple[dict, float]]) -> tuple[np.ndarray, np.ndarray]:
    """GeoJSON-like (geometry, value) pairs -> (shapely polygons, int values), built in one vectorised call."""
    rings, owner = [], []
    for i, (geom, _) in enumerate(features):
        for ring in geom["coordinates"]:
            rings.append(ring)
            owner.append(i)
    lens = np.fromiter((len(r) for r in rings), np.int64, len(rings))
    coords = np.array(list(itertools.chain.from_iterable(rings)), dtype="f8")
    linear = shapely.linearrings(coords, indices=np.repeat(np.arange(len(rings)), lens))
    polys = shapely.polygons(linear, indices=np.asarray(owner))
    return polys, np.fromiter((int(v) for _, v in features), np.int64, len(features))


def iter_polygon_batches(data: np.ndarray, transform, nodata, vcfg: dict) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(polygons, class ids) of every clump of a target class (8-connected, nodata excluded), in the order
    ``rasterio.features.shapes`` yields them (legacy order). A batch closes at ``vcfg['batch_size']`` features
    or ``vcfg['batch_max_vertices']`` vertices, whichever comes first (big outlines cost memory per vertex)."""
    mask = (data != nodata) & np.isin(data, vcfg["target_classes"])
    size, max_vertices = int(vcfg["batch_size"]), int(vcfg["batch_max_vertices"])
    batch: list = []
    vertices = 0
    gc.disable()   # millions of small lists: the cyclic collector only slows this down
    try:
        for feature in shapes(data, mask=mask, transform=transform, connectivity=vcfg["connectivity"]):
            batch.append(feature)
            vertices += sum(len(ring) for ring in feature[0]["coordinates"])
            if len(batch) == size or vertices >= max_vertices:
                yield polygons_from_shapes(batch)
                batch, vertices = [], 0
        if batch:
            yield polygons_from_shapes(batch)
    finally:
        gc.enable()


def vectorize_array(data: np.ndarray, transform, nodata, vcfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """All polygons and class ids in memory (small rasters and tests; files use ``vectorize_file``)."""
    parts = list(iter_polygon_batches(data, transform, nodata, vcfg))
    if not parts:
        return np.empty(0, object), np.empty(0, np.int64)
    return np.concatenate([g for g, _ in parts]), np.concatenate([c for _, c in parts])


def vectorize_file(src_path: Path, out_path: Path, cfg: dict) -> dict:
    """Polygonise into a GeoPackage, written batch by batch (legacy streaming); memory does not grow with the
    Python-side polygon count. The finished file replaces ``out_path`` atomically."""
    vcfg = cfg["vectorize"]
    with rasterio.open(src_path) as src:
        need = src.width * src.height * vcfg["memory_factor"]
        budget = memory_budget_bytes(detect_resources(cfg), cfg)
        if need > budget:
            raise MemoryError(f"vectorize needs about {need / 1e9:.1f} GB ({src.width} x {src.height} px x "
                              f"{vcfg['memory_factor']} bytes), budget is {budget / 1e9:.1f} GB")
        data, transform, crs, nodata = src.read(1), src.transform, src.crs, src.nodata or 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_path(out_path)
    tmp.unlink(missing_ok=True)
    counts: dict[str, int] = {}
    total, batches = 0, 0
    for geoms, classes in iter_polygon_batches(data, transform, nodata, vcfg):
        gdf = gpd.GeoDataFrame({"class_id": classes}, geometry=geoms, crs=crs.to_wkt())
        pyogrio.write_dataframe(gdf, tmp, layer=out_path.stem, driver="GPKG", append=batches > 0)
        for k, v in zip(*np.unique(classes, return_counts=True)):
            counts[str(k)] = counts.get(str(k), 0) + int(v)
        total, batches = total + len(gdf), batches + 1
        log.info("vectorize: batch %d written (%d polygons so far)", batches, total)
        del gdf, geoms, classes
    if not batches:
        empty = gpd.GeoDataFrame({"class_id": np.empty(0, np.int64)}, geometry=[], crs=crs.to_wkt())
        pyogrio.write_dataframe(empty, tmp, layer=out_path.stem, driver="GPKG")
    commit(tmp, out_path)
    return {"polygons": total, "polygons_per_class": dict(sorted(counts.items())), "batches": batches}


def run(cfg: dict, run_dir: Path | None = None) -> dict:
    """Step ``vectorize``: ``<run>/vector/<aoi>_arable_classification_raw.gpkg``."""
    run_dir = run_dir or resolve_run(cfg, start_new_allowed=False)
    paths = run_paths(cfg, run_dir)
    return run_step(run_dir, "vectorize", inputs=[paths["mosaic_smoothed"]], outputs=[paths["vector_raw"]],
                    params=cfg["vectorize"],
                    fn=lambda: vectorize_file(paths["mosaic_smoothed"], paths["vector_raw"], cfg))
