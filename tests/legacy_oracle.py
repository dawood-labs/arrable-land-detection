"""Core computations of the legacy v1.6 notebook, with only the object-storage I/O removed.

Used as the reference ("oracle") in the equivalence tests. Code is copied from the notebook as literally
as possible: names, order of operations and parameters are unchanged.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import shapes, sieve
from rasterio.merge import merge
from shapely.geometry import shape


# ---- cell 8: classify_arable_land_chunk (loop body; the four arrays are one read window) -----------------
def classify_window(arr_max, arr_min, arr_std, arr_curr, thresholds, nodata_val=None):
    valid_mask = (arr_max != nodata_val) if nodata_val is not None else np.ones_like(arr_max, dtype=bool)
    valid_base = (arr_max > thresholds['max']) & valid_mask
    conditions = [
        valid_base & (arr_min > thresholds['min']),
        valid_base & (arr_std < thresholds['std']),
        valid_base & (arr_curr < thresholds['current']),
        valid_base,
        (arr_max <= thresholds['max']) & valid_mask,
    ]
    choices = [3, 4, 5, 2, 1]
    return np.select(conditions, choices, default=0).astype(np.uint8)


def classify_files(max_path, min_path, std_path, curr_path, out_file, thresholds):
    """The body of classify_arable_land_chunk after the downloads."""
    with rasterio.open(max_path) as src_max, rasterio.open(min_path) as src_min, \
            rasterio.open(std_path) as src_std, rasterio.open(curr_path) as src_curr:
        assert src_max.crs == src_min.crs == src_std.crs == src_curr.crs
        assert src_max.shape == src_min.shape == src_std.shape == src_curr.shape
        assert src_max.transform == src_min.transform
        profile = src_max.profile.copy()
        profile.update(dtype=rasterio.uint8, count=1, nodata=0, compress='lzw')
        nodata_val = src_max.nodata
        with rasterio.open(out_file, 'w', **profile) as dst:
            for ji, window in src_max.block_windows(1):
                out_arr = classify_window(src_max.read(1, window=window), src_min.read(1, window=window),
                                          src_std.read(1, window=window), src_curr.read(1, window=window),
                                          thresholds, nodata_val)
                dst.write(out_arr, 1, window=window)


# ---- cell 11: mosaic_chunks (merge part) ------------------------------------------------------------------
def mosaic_chunks(local_chunk_paths, out_path):
    src_files_to_mosaic = [rasterio.open(fp) for fp in local_chunk_paths]
    try:
        mosaic_data, out_trans = merge(src_files_to_mosaic)
        out_meta = src_files_to_mosaic[0].meta.copy()
        out_meta.update({"driver": "GTiff", "height": mosaic_data.shape[1], "width": mosaic_data.shape[2],
                         "transform": out_trans, "compress": "lzw", "BIGTIFF": "YES"})
        with rasterio.open(out_path, "w", **out_meta) as dest:
            dest.write(mosaic_data)
    finally:
        for src in src_files_to_mosaic:
            src.close()


# ---- cell 14: sieve chain ---------------------------------------------------------------------------------
def _sieve_pass(data, size, connectivity, nodata_value, protected_values=None, absorb_into_protected=False):
    valid = data != nodata_value
    if absorb_into_protected:
        snapshot = np.isin(data, protected_values)
        out = sieve(data, size=size, mask=valid, connectivity=connectivity)
        out[snapshot] = data[snapshot]
        return out
    if protected_values:
        valid &= ~np.isin(data, protected_values)
    return sieve(data, size=size, mask=valid, connectivity=connectivity)


def _assert_conservation(pre, post, nodata_value, protected_values, absorb_into_protected, pass_name):
    pre_valid = int(pre.sum() - pre[nodata_value])
    post_valid = int(post.sum() - post[nodata_value])
    if pre_valid != post_valid:
        raise RuntimeError(f"Pass '{pass_name}': valid pixel count changed")
    for pv in (protected_values or []):
        if absorb_into_protected:
            if post[pv] < pre[pv]:
                raise RuntimeError(f"Pass '{pass_name}': protected class {pv} lost pixels")
        elif pre[pv] != post[pv]:
            raise RuntimeError(f"Pass '{pass_name}': protected class {pv} count changed")
    return int(np.abs(post.astype(np.int64) - pre.astype(np.int64)).sum() // 2)


# cell 15 parameters, as executed
SIEVE_PARAMS = {
    "nodata_value": 0,
    "passes": [
        {"name": "p1_agnostic", "size": 9, "connectivity": 8, "protected_values": None},
        {"name": "p2_protected", "size": 12, "connectivity": 8, "protected_values": [5]},
        {"name": "p3_absorb_into_5", "size": 15, "connectivity": 8, "protected_values": [5],
         "absorb_into_protected": True},
    ],
}


def apply_global_sieve_array(data, params=SIEVE_PARAMS):
    nodata_value = params.get("nodata_value", 0)
    for p in params["passes"]:
        pre = np.bincount(data.ravel(), minlength=256)
        data = _sieve_pass(data, size=p["size"], connectivity=p["connectivity"], nodata_value=nodata_value,
                           protected_values=p.get("protected_values"),
                           absorb_into_protected=p.get("absorb_into_protected", False))
        post = np.bincount(data.ravel(), minlength=256)
        _assert_conservation(pre, post, nodata_value, p.get("protected_values"),
                             p.get("absorb_into_protected", False), p["name"])
    return data


# ---- cell 17: vectorize_classification_stream (shape generator, without the batching / fiona I/O) ----------
def vectorize_array(data, transform, crs, nodata=0, target_classes=(1, 2, 3, 4, 5)):
    valid_mask = data != nodata
    if target_classes is not None:
        valid_mask = valid_mask & np.isin(data, target_classes)
    geoms, vals = [], []
    for geom_dict, val in shapes(data, mask=valid_mask, transform=transform, connectivity=8):
        geoms.append(shape(geom_dict))
        vals.append(int(val))
    return gpd.GeoDataFrame({'class_id': vals}, geometry=geoms, crs=crs)


# ---- cell 19: execute_final_clip_and_relabel (stage A + B on in-memory frames) -------------------------------
def get_utm_epsg(bounds):
    minx, miny, maxx, maxy = bounds
    centroid_x = (minx + maxx) / 2.0
    centroid_y = (miny + maxy) / 2.0
    utm_zone = int((centroid_x + 180) / 6) + 1
    return 32600 + utm_zone if centroid_y >= 0 else 32700 + utm_zone


def _threaded_geom_op(geoms, func, n_threads=None):
    n_threads = n_threads or os.cpu_count() or 2
    if len(geoms) < 2000 or n_threads < 2:
        return func(geoms)
    chunks = np.array_split(geoms, n_threads * 4)
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        return np.concatenate(list(executor.map(func, chunks)))


CLASS_MAP = {1: "Non-Agriculturable", 2: "Historical Agri Land", 3: "Trees/Forests", 4: "Trees/Forests",
             5: "Arable Land"}


def final_clip_and_relabel(gdf_data: gpd.GeoDataFrame, gdf_aoi: gpd.GeoDataFrame):
    SQ_METERS_TO_ACRES = 0.000247105
    if not gdf_data.crs or gdf_data.crs.is_geographic:
        target_epsg = get_utm_epsg(gdf_data.total_bounds)
        gdf_data = gdf_data.to_crs(epsg=target_epsg)
    gdf_aoi = gdf_aoi.copy()
    gdf_aoi.geometry = gdf_aoi.geometry.make_valid()
    gdf_aoi = gdf_aoi[~gdf_aoi.geometry.is_empty & gdf_aoi.geometry.notnull()]
    if gdf_aoi.crs != gdf_data.crs:
        gdf_aoi = gdf_aoi.to_crs(gdf_data.crs)
    aoi_geom = gdf_aoi.geometry.union_all()

    geoms = gdf_data.geometry.values.copy()
    invalid_mask = ~shapely.is_valid(geoms)
    n_invalid = int(invalid_mask.sum())
    if n_invalid:
        geoms[invalid_mask] = _threaded_geom_op(geoms[invalid_mask], shapely.make_valid)
        gdf_data = gdf_data.set_geometry(gpd.GeoSeries(geoms, index=gdf_data.index, crs=gdf_data.crs))
        gdf_data = gdf_data[~gdf_data.geometry.is_empty & gdf_data.geometry.notnull()]

    contained_idx = gdf_data.sindex.query(aoi_geom, predicate="contains")
    intersect_idx = gdf_data.sindex.query(aoi_geom, predicate="intersects")
    boundary_idx = np.setdiff1d(intersect_idx, contained_idx)
    gdf_interior = gdf_data.iloc[contained_idx]
    gdf_boundary = gdf_data.iloc[boundary_idx].copy()
    if len(gdf_boundary):
        clipped_geoms = _threaded_geom_op(gdf_boundary.geometry.values, lambda g: shapely.intersection(g, aoi_geom))
        gdf_boundary = gdf_boundary.set_geometry(gpd.GeoSeries(clipped_geoms, index=gdf_boundary.index,
                                                               crs=gdf_boundary.crs))
        gdf_boundary = gdf_boundary[~gdf_boundary.geometry.is_empty]
    gdf_clipped = pd.concat([gdf_interior, gdf_boundary], ignore_index=True)
    if gdf_clipped.empty:
        raise ValueError("Clipping resulted in an empty GeoDataFrame.")
    gdf_clipped = gdf_clipped.explode(index_parts=False, ignore_index=True)
    gdf_clipped = gdf_clipped[gdf_clipped.geometry.geom_type == "Polygon"]

    gdf_clipped['land_cover'] = gdf_clipped['class_id'].map(CLASS_MAP)
    records = []
    for class_id, grp in gdf_clipped.groupby('class_id', sort=True):
        parts = grp.geometry.values
        area_acres = round(float(np.sum(shapely.area(parts))) * SQ_METERS_TO_ACRES, 3)
        merged = shapely.multipolygons(parts) if len(parts) > 1 else parts[0]
        if not shapely.is_valid(merged):
            raise RuntimeError(f"class_id {class_id}: parts are not disjoint")
        records.append({"class_id": int(class_id), "land_cover": CLASS_MAP.get(int(class_id)),
                        "area_acres": area_acres, "geometry": merged})
    return gpd.GeoDataFrame(records, crs=gdf_clipped.crs), gdf_clipped
