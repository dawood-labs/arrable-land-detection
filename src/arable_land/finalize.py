"""Final clip to the AOI and per-class assembly (legacy v1.6), plus `predicted` and `area_ac`."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from arable_land.config import require, resolve_path
from arable_land.grid import verify_grid
from arable_land.layout import resolve_run, run_paths, run_step, write_gpkg
from arable_land.resources import detect_resources

log = logging.getLogger(__name__)


def get_utm_epsg(bounds: tuple[float, float, float, float]) -> int:
    """UTM EPSG code of the bounding-box centre (legacy rule)."""
    minx, miny, maxx, maxy = bounds
    zone = int(((minx + maxx) / 2.0 + 180) / 6) + 1
    return 32600 + zone if (miny + maxy) / 2.0 >= 0 else 32700 + zone


def threaded_geom_op(geoms: np.ndarray, func: Callable, n_threads: int, min_items: int, chunks_per_thread: int) -> np.ndarray:
    """Apply a GIL-releasing shapely function in threads. Big geometries go first and chunks are small,
    so one slow polygon does not leave the other threads idle. Result order equals input order."""
    if len(geoms) < min_items or n_threads < 2:
        return func(geoms)
    order = np.argsort(-shapely.get_num_coordinates(geoms), kind="stable")
    chunks = np.array_split(order, n_threads * chunks_per_thread)
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        parts = list(pool.map(lambda idx: func(geoms[idx]), chunks))
    out = np.empty(len(geoms), dtype=object)
    for idx, part in zip(chunks, parts):
        out[idx] = part
    return out


def repair_polygons(geoms: np.ndarray, method: str) -> np.ndarray:
    """``shapely.make_valid`` with the configured method (``linework`` = legacy, ``structure`` = faster).

    Guaranteed for every polygon with ``structure``: the result is valid and its area equals the input
    polygon's area (relative difference <= 1e-9). Fallback: any polygon whose structure result is invalid or
    fails that area check is redone with the legacy linework method (logged with the count). On rasterised
    connectivity-8 outlines (rings that only touch at vertices) the two methods give the same pieces: equal
    normalised polygons and equal per-class area (tested on the synthetic map). Rings that cross themselves
    (not produced by polygonising a raster) can differ between methods and are the fallback case.
    """
    fixed = shapely.make_valid(geoms, method=method)
    if method != "linework":
        orig, new = shapely.area(geoms), shapely.area(fixed)
        bad = ~shapely.is_valid(fixed) | (np.abs(orig - new) > 1e-9 * np.maximum(orig, 1.0))
        if bad.any():
            log.warning("%d polygons redone with the linework repair method", int(bad.sum()))
            fixed[bad] = shapely.make_valid(geoms[bad])
    return fixed


def prepare_aoi(aoi: gpd.GeoDataFrame, crs):
    """Valid, non-empty AOI geometry in ``crs``, unioned into one geometry."""
    aoi = aoi.copy()
    aoi.geometry = aoi.geometry.make_valid()
    aoi = aoi[~aoi.geometry.is_empty & aoi.geometry.notnull()]
    if aoi.crs != crs:
        aoi = aoi.to_crs(crs)
    return aoi.geometry.union_all()


def clip_to_aoi(gdf: gpd.GeoDataFrame, aoi_geom, fcfg: dict, threads: int) -> gpd.GeoDataFrame:
    """Repair invalid polygons, keep interior ones, intersect boundary ones, return single polygons only."""
    kw = {"n_threads": threads, "min_items": fcfg["thread_min_items"], "chunks_per_thread": fcfg["chunks_per_thread"]}
    # Polygons whose bbox misses the AOI bbox can never reach the AOI: skip their repair (they would be dropped later).
    b, ab = shapely.bounds(gdf.geometry.values), shapely.bounds(aoi_geom)
    near = (b[:, 0] <= ab[2]) & (b[:, 2] >= ab[0]) & (b[:, 1] <= ab[3]) & (b[:, 3] >= ab[1])
    gdf = gdf[near]
    geoms = gdf.geometry.values.copy()
    invalid = ~shapely.is_valid(geoms)
    if invalid.any():
        geoms[invalid] = threaded_geom_op(geoms[invalid], lambda g: repair_polygons(g, fcfg["make_valid_method"]), **kw)
        gdf = gdf.set_geometry(gpd.GeoSeries(geoms, index=gdf.index, crs=gdf.crs))
        gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()]
    contained = gdf.sindex.query(aoi_geom, predicate="contains")
    boundary = np.setdiff1d(gdf.sindex.query(aoi_geom, predicate="intersects"), contained)
    interior, edge = gdf.iloc[contained], gdf.iloc[boundary].copy()
    if len(edge):
        clipped = threaded_geom_op(edge.geometry.values, lambda g: shapely.intersection(g, aoi_geom), **kw)
        edge = edge.set_geometry(gpd.GeoSeries(clipped, index=edge.index, crs=edge.crs))
        edge = edge[~edge.geometry.is_empty]
    out = pd.concat([interior, edge], ignore_index=True)
    if out.empty:
        raise ValueError("Clipping resulted in an empty GeoDataFrame. Check spatial overlap.")
    out = out.explode(index_parts=False, ignore_index=True)
    return out[out.geometry.geom_type == "Polygon"]


def assemble_classes(clipped: gpd.GeoDataFrame, classes: dict, fcfg: dict) -> gpd.GeoDataFrame:
    """One row per class_id: MultiPolygon of its parts (no union), labels, areas, `predicted`."""
    records = []
    for class_id, grp in clipped.groupby("class_id", sort=True):
        parts = grp.geometry.values
        area_m2 = float(np.sum(shapely.area(parts)))
        merged = shapely.multipolygons(parts) if len(parts) > 1 else parts[0]
        if not shapely.is_valid(merged):
            raise RuntimeError(f"class_id {class_id}: parts are not disjoint (connectivity-8 contract violated)")
        cls = classes[int(class_id)]
        records.append({
            "class_id": int(class_id), "land_cover": cls["label"],
            "area_acres": round(area_m2 * fcfg["legacy_acre_factor"], fcfg["area_decimals"]),
            "predicted": int(cls["predicted"]),
            "area_ac": round(area_m2 / fcfg["acre_m2"], fcfg["area_decimals"]),
            "geometry": merged,
        })
    gdf = gpd.GeoDataFrame(records, crs=clipped.crs)
    census = set(gdf.geometry.geom_type) - {"Polygon", "MultiPolygon"}
    if census or gdf.geometry.is_empty.any():
        raise RuntimeError(f"final output has non-polygonal or empty geometry: {sorted(census)}")
    return gdf


def finalize_files(raw_path: Path, aoi_path: Path, out_path: Path, aoi_ref_path: Path, cfg: dict) -> dict:
    fcfg, timings = cfg["finalize"], {}
    t = time.perf_counter()
    aoi = gpd.read_file(aoi_path, engine="pyogrio")
    write_gpkg(aoi, aoi_ref_path)
    data = gpd.read_file(raw_path, engine="pyogrio")
    if not data.crs or data.crs.is_geographic:
        data = data.to_crs(epsg=get_utm_epsg(data.total_bounds))
    aoi_geom = prepare_aoi(aoi, data.crs)
    timings["read_prepare_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    threads = detect_resources(cfg).cpus
    clipped = clip_to_aoi(data, aoi_geom, fcfg, threads)
    timings["repair_clip_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    final = assemble_classes(clipped, cfg["classes"], fcfg)
    write_gpkg(final, out_path)
    timings["assemble_write_s"] = round(time.perf_counter() - t, 2)
    summary: dict[str, float] = {}
    for _, r in final.iterrows():
        summary[r["land_cover"]] = round(summary.get(r["land_cover"], 0.0) + r["area_ac"], 2)
    return {"timings": timings, "crs": str(final.crs), "area_ac_by_label": summary, "rows": len(final)}


def run(cfg: dict, run_dir: Path | None = None) -> dict:
    """Step ``finalize``: ``<run>/final/<aoi>_arable_classification_final.gpkg``."""
    run_dir = run_dir or resolve_run(cfg, start_new_allowed=False)
    if cfg["inputs"]["source"] == "stack":
        verify_grid(cfg)        # the cells that were classified must come from the AOI clipped to here
    paths = run_paths(cfg, run_dir)
    aoi_path = resolve_path(cfg, require(cfg, "aoi", "path"))
    return run_step(
        run_dir, "finalize", inputs=[paths["vector_raw"], aoi_path], outputs=[paths["final"], paths["aoi_reference"]],
        params={"finalize": cfg["finalize"], "classes": cfg["classes"]},
        fn=lambda: finalize_files(paths["vector_raw"], aoi_path, paths["final"], paths["aoi_reference"], cfg),
    )
