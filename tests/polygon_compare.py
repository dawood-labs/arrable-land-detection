"""Helpers to compare two polygon sets class by class (count, exact normalised shape, symmetric difference)."""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import shapely


def normalised_wkb(geoms) -> list[bytes]:
    return sorted(shapely.to_wkb(shapely.normalize(np.asarray(list(geoms), dtype=object))))


def compare_class_sets(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame, col: str = "class_id") -> dict:
    """Per class: counts, number of exactly equal normalised polygons, symmetric-difference area, area totals."""
    out = {}
    for cid in sorted(set(a[col]) | set(b[col])):
        ga, gb = a.geometry[a[col] == cid].values, b.geometry[b[col] == cid].values
        wa, wb = normalised_wkb(ga), normalised_wkb(gb)
        same = wa == wb
        symdiff = 0.0   # identical normalised polygons: nothing can differ
        if not same:    # otherwise measure it on the unions (slow, only needed when the lists differ)
            ua = shapely.union_all(shapely.make_valid(ga)) if len(ga) else shapely.Polygon()
            ub = shapely.union_all(shapely.make_valid(gb)) if len(gb) else shapely.Polygon()
            symdiff = float(shapely.symmetric_difference(ua, ub).area)
        out[int(cid)] = {
            "count_a": len(ga), "count_b": len(gb), "identical_polygons": len(set(wa) & set(wb)),
            "same_list": same, "symdiff_area": symdiff,
            "area_a": math.fsum(shapely.area(ga)), "area_b": math.fsum(shapely.area(gb)),
        }
    return out
