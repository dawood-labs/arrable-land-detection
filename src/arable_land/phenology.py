"""The one Earth Engine image both acquisition routes fetch: four phenology bands for one grid cell.

Bands (float32, masked outside the cell geometry and on WorldCover built-up / water):
``max_ndvi_historical``, ``min_ndvi_historical``, ``std_ndvi_historical``: per-pixel max, min and standard
deviation of every cloud / shadow masked Sentinel-2 scene's NDVI in [history_start, history_end).
``ee.Reducer.stdDev`` is the POPULATION standard deviation (divides by n; checked against a 4-value list,
see the acquisition report), so a pixel seen once has std 0.
``current_ndvi``: NDVI of the unmasked scene mosaic of one day (or two days, top drawn over bottom).

The logic is the legacy notebook's, operation by operation. One deliberate change: the three statistics come
from ONE pass over the collection with a combined reducer (shared inputs) instead of three separate
reductions; the per-pixel values are the same.
"""
from __future__ import annotations

import hashlib
import json

import shapely
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from .config import require

LOGIC_VERSION = 1     # bump when the image logic changes, so older files are never reused


def mask_s2_cloud_shadows(img, cm: dict):
    """s2cloudless cloud + projected-shadow mask on a joined S2 scene (legacy ``mask_s2_cloud_shadows``)."""
    import ee

    img = ee.Image(img)
    is_cld = ee.Image(img.get("s2cloudless")).select("probability").gt(cm["prob"])
    not_water = img.select("SCL").neq(cm["water_scl"])
    drk_px = img.select("B8").lt(cm["dark"] * 10000).multiply(not_water)
    az = ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
    cld_proj = (is_cld.directionalDistanceTransform(az, cm["dist"] * 10)
                .reproject(crs=img.select(0).projection(), scale=cm["shadow_scale"])
                .select("distance").mask())
    is_bad = is_cld.add(cld_proj.multiply(drk_px)).gt(0)
    mask = (is_bad.focal_min(cm["erode_radius"])
            .focal_max(cm["buf"] * 2 / 20.0)
            .reproject(crs=img.select(0).projection(), scale=cm["mask_scale"])
            .Not())
    return ee.Image(img.updateMask(mask).copyProperties(img, ["system:time_start"]))


def historical_stats(geom, p: dict):
    """Max, min and population std of masked per-scene NDVI over the history window, one reduction pass."""
    import ee

    start, end = require(p, "history_start"), require(p, "history_end")
    s2_sr = ee.ImageCollection(p["s2_collection"]).filterBounds(geom).filterDate(start, end)
    s2_cld = ee.ImageCollection(p["cloud_collection"]).filterBounds(geom).filterDate(start, end)
    join_filter = ee.Filter.equals(leftField="system:index", rightField="system:index")
    joined = ee.ImageCollection(ee.Join.saveFirst("s2cloudless").apply(s2_sr, s2_cld, join_filter))
    cm = p["cloud_mask"]
    ndvi = joined.map(
        lambda img: mask_s2_cloud_shadows(img, cm).normalizedDifference(["B8", "B4"]).rename("NDVI")
    ).select("NDVI")
    reducer = (ee.Reducer.max()
               .combine(ee.Reducer.min(), sharedInputs=True)
               .combine(ee.Reducer.stdDev(), sharedInputs=True))
    stats = ndvi.reduce(reducer).select(["NDVI_max", "NDVI_min", "NDVI_stdDev"])
    return stats.clip(geom).rename(["max_ndvi_historical", "min_ndvi_historical", "std_ndvi_historical"])


def current_date_settings(p: dict) -> dict:
    """The current-NDVI dates actually used (single date defaults to history_end, as in the legacy config)."""
    c = p["current"]
    if c["use_mosaic"]:
        return {"use_mosaic": True, "bottom_date": require(c, "bottom_date"), "top_date": require(c, "top_date")}
    return {"use_mosaic": False, "single_date": c.get("single_date") or require(p, "history_end")}


def _day(collection: str, geom, date: str):
    import ee

    start = ee.Date(date)
    return ee.ImageCollection(collection).filterBounds(geom).filterDate(start, start.advance(1, "day"))


def current_ndvi(geom, p: dict):
    """Legacy ``get_current_ndvi``: NDVI of the day's scene mosaic (no cloud mask); fully masked if no scene."""
    import ee

    dates = current_date_settings(p)
    if dates["use_mosaic"]:
        # merge order = mosaic order: bottom first, top drawn over it
        col = _day(p["s2_collection"], geom, dates["bottom_date"]).merge(
            _day(p["s2_collection"], geom, dates["top_date"]))
    else:
        col = _day(p["s2_collection"], geom, dates["single_date"])
    dummy = ee.Image.constant([0, 0]).rename(["B4", "B8"]).updateMask(0)
    s2_current = ee.Image(ee.Algorithms.If(col.size().gt(0), col.mosaic().clip(geom), dummy.clip(geom)))
    return s2_current.normalizedDifference(["B8", "B4"]).rename("current_ndvi")


def landcover_valid(geom, p: dict):
    """1 where the WorldCover class is not excluded (legacy: not built-up 50, not water 80)."""
    import ee

    wc = ee.ImageCollection(p["landcover_collection"]).filterBounds(geom).first().clip(geom)
    band = wc.select(p["landcover_band"])
    valid = band.neq(p["landcover_exclude"][0])
    for code in p["landcover_exclude"][1:]:
        valid = valid.And(band.neq(code))
    return valid


def ee_geometry(geom_4326: BaseGeometry):
    """Earth Engine geometry from EPSG:4326 vertices with GEODESIC edges.

    Why geodesic: the legacy cell geometry came from a table asset, and Earth Engine stores ingested
    tables in EPSG:4326 with geodesic edges and the same vertices (checked on the legacy test asset).
    Over cell-sized edges (a few km) geodesic and planar edges differ by millimetres.
    """
    import ee

    return ee.Geometry(json.loads(json.dumps(mapping(geom_4326))), "EPSG:4326", True)


def build_image(geom_4326: BaseGeometry, cfg: dict):
    """The 4-band float image for one cell (bands in ``phenology.output.bands`` order)."""
    import ee

    p = cfg["phenology"]
    geom = ee_geometry(geom_4326)
    valid = landcover_valid(geom, p)
    hist = historical_stats(geom, p)
    bands = [hist.select(b) for b in p["output"]["bands"][:3]] + [current_ndvi(geom, p)]
    return ee.Image.cat([b.updateMask(valid).toFloat() for b in bands])


def params_hash(cfg: dict, geom_4326: BaseGeometry | None = None) -> str:
    """Short hash of everything that changes pixel values: phenology settings, lattice, cell geometry."""
    p = cfg["phenology"]
    payload = {
        "logic_version": LOGIC_VERSION,
        "collections": [p["s2_collection"], p["cloud_collection"], p["landcover_collection"]],
        "landcover": [p["landcover_band"], sorted(p["landcover_exclude"])],
        "history": [require(p, "history_start"), require(p, "history_end")],
        "current": current_date_settings(p),
        "cloud_mask": p["cloud_mask"],
        "output": p["output"],
        "geometry": shapely.to_wkb(geom_4326, hex=True) if geom_4326 is not None else None,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
