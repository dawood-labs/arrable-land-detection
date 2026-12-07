"""Synthetic inputs for the processing tests (no real data, no network)."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import Polygon, box

PIXEL = 8.983152841195215e-05      # ~10 m in degrees
# Open ocean (no land within hundreds of km), snapped to the 10 m lattice so cells sit on whole pixels.
ORIGIN = (round(-140.0 / PIXEL) * PIXEL, round(20.0 / PIXEL) * PIXEL)
BAND_NAMES = ["max_ndvi_historical", "min_ndvi_historical", "std_ndvi_historical", "current_ndvi"]


def threshold_stats(shape: tuple[int, int], seed: int, thr: dict) -> list[np.ndarray]:
    """Four float32 arrays: random values, values exactly at/around each threshold, NaN in each band separately."""
    rng = np.random.default_rng(seed)
    mx = rng.uniform(0.3, 1.0, shape).astype("f4")
    mn = rng.uniform(-0.2, 0.6, shape).astype("f4")
    sd = rng.uniform(0.03, 0.25, shape).astype("f4")
    cur = rng.uniform(-0.1, 0.7, shape).astype("f4")
    for arr, key in ((mx, "max"), (mn, "min"), (sd, "std"), (cur, "current")):
        t = np.float32(thr[key])
        pick = rng.random(shape) < 0.08
        arr[pick] = rng.choice([t, np.nextafter(t, np.float32(9)), np.nextafter(t, np.float32(-9))], pick.sum())
    mx[rng.random(shape) < 0.03] = np.nan
    mn[rng.random(shape) < 0.03] = np.nan
    sd[rng.random(shape) < 0.03] = np.nan
    cur[rng.random(shape) < 0.05] = np.nan
    return [mx, mn, sd, cur]


def classified_field(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Smooth random class map (codes 1-5, with 0 nodata areas and salt-and-pepper slivers)."""
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype("f4"), 2.0)
    g = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype("f4"), 6.0)
    out = np.ones((h, w), "u1")
    out[f > np.quantile(f, .30)] = 2
    out[(f > np.quantile(f, .5)) & (g > 0)] = 5
    out[g > np.quantile(g, .8)] = 3
    out[(g < np.quantile(g, .15)) & (f > 0)] = 4
    sp = rng.random((h, w)) < 0.01
    out[sp] = rng.integers(1, 6, sp.sum()).astype("u1")
    h2 = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype("f4"), 8.0)
    out[h2 > np.quantile(h2, .96)] = 0
    return out


def clump_raster() -> np.ndarray:
    """Structured raster with clumps of exactly 8, 9, 11, 12, 14, 15 pixels of several classes and nodata beside them."""
    a = np.full((60, 120), 2, "u1")
    col = 3
    for n, cls in [(8, 1), (9, 1), (11, 3), (12, 3), (14, 4), (15, 4), (8, 5), (9, 5), (11, 5), (12, 5), (14, 5), (15, 5)]:
        a[5, col:col + n] = cls
        col += n + 2
    a[20:24, 10:13] = 0            # nodata block
    a[21, 13:15] = 1               # sliver beside nodata
    a[30:33, 30:34] = 5            # 12 px clump of class 5
    a[40:43, 40:44] = 1            # 12 px clump of class 1 in class 2
    a[50, 50:59] = 5               # 9 px of 5
    a[52:55, 50:55] = 3            # 15 px of 3
    a[2, 100:108] = 4              # 8 px diagonal-free line
    for i in range(7):             # diagonal chain of 7 px (connectivity 8)
        a[40 + i, 90 + i] = 5
    return a


def write_raster(path: Path, arrays: list[np.ndarray], transform, descriptions=None, dtype="float32",
                 nodata=None, crs="EPSG:4326", **opts) -> None:
    profile = dict(driver="GTiff", height=arrays[0].shape[0], width=arrays[0].shape[1], count=len(arrays),
                   dtype=dtype, crs=crs, transform=transform, nodata=nodata, **opts)
    with rasterio.open(path, "w", **profile) as dst:
        for i, arr in enumerate(arrays, 1):
            dst.write(arr, i)
        if descriptions:
            dst.descriptions = descriptions


def grid_transform(row: int, col: int, h: int, w: int):
    """Adjacent grid cells share one pixel lattice."""
    return from_origin(ORIGIN[0] + col * w * PIXEL, ORIGIN[1] - row * h * PIXEL, PIXEL, PIXEL)


def irregular_aoi(bounds: tuple[float, float, float, float]) -> Polygon:
    """Non-rectangular AOI polygon inside ``bounds`` (a notched hexagon-like shape)."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    pts = [(0.05, 0.10), (0.60, 0.02), (0.97, 0.30), (0.90, 0.92), (0.55, 0.60), (0.40, 0.97), (0.03, 0.80)]
    return Polygon([(x0 + px * w, y0 + py * h) for px, py in pts])


def write_aoi(path: Path, geom, crs="EPSG:4326") -> None:
    gpd.GeoDataFrame({"id": [1]}, geometry=[geom], crs=crs).to_file(path)


def cells_frame(ids_and_boxes: list[tuple[int, tuple]]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"grid_id": [i for i, _ in ids_and_boxes]},
                            geometry=[box(*b) for _, b in ids_and_boxes], crs="EPSG:4326")
