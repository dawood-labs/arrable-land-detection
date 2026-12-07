"""Vectorize + finalize on a synthetic classified mosaic (>= 2000 x 2000 px, non-rectangular AOI) vs the legacy code."""
from __future__ import annotations

import logging
import math
import tracemalloc

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely

import legacy_oracle as oracle
from arable_land import finalize, sieve, vectorize
from polygon_compare import compare_class_sets
from synthetic_data import classified_field, grid_transform, irregular_aoi, write_aoi, write_raster

H, W = 2000, 2100


@pytest.fixture(scope="module")
def mosaic_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("vec")
    tr = grid_transform(0, 0, H, W)
    path = d / "smoothed.tif"
    from arable_land.config import deep_merge, load_defaults
    data, _ = sieve.apply_sieve_chain(classified_field(H, W, seed=11), load_defaults()["sieve"])
    write_raster(path, [data], tr, dtype="uint8", nodata=0, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    b = rasterio.open(path).bounds
    write_aoi(d / "aoi.gpkg", irregular_aoi((b.left, b.bottom, b.right, b.top)))
    return d, path


def test_vectorize_equals_oracle(mosaic_file, make_cfg):
    d, path = mosaic_file
    cfg = make_cfg()
    out = d / "raw.gpkg"
    m = vectorize.vectorize_file(path, out, cfg)
    new = gpd.read_file(out, engine="pyogrio")
    with rasterio.open(path) as src:
        want = oracle.vectorize_array(src.read(1), src.transform, src.crs)
    assert m["polygons"] == len(want) > 10000
    assert new.crs == want.crs and list(new.columns) == ["class_id", "geometry"]
    res = compare_class_sets(new, want)
    for cid, r in res.items():
        assert r["count_a"] == r["count_b"], res
        assert r["same_list"] and r["symdiff_area"] == 0.0, res


def test_finalize_equals_oracle(mosaic_file, make_cfg, tmp_path):
    d, path = mosaic_file
    cfg = make_cfg(aoi={"path": str(d / "aoi.gpkg")})
    raw = d / "raw_final.gpkg"
    vectorize.vectorize_file(path, raw, cfg)
    final_path = tmp_path / "final.gpkg"
    m = finalize.finalize_files(raw, d / "aoi.gpkg", final_path, tmp_path / "aoi_ref.gpkg", cfg)
    new = gpd.read_file(final_path, engine="pyogrio")

    data, aoi = gpd.read_file(raw, engine="pyogrio"), gpd.read_file(d / "aoi.gpkg", engine="pyogrio")
    want, want_parts = oracle.final_clip_and_relabel(data, aoi)

    # schema: every legacy field kept, two new ones added
    assert list(new.columns) == ["class_id", "land_cover", "area_acres", "predicted", "area_ac", "geometry"]
    assert new.crs == want.crs and str(new.crs).startswith("EPSG:326")
    assert new["class_id"].tolist() == want["class_id"].tolist() == [1, 2, 3, 4, 5]
    assert new["land_cover"].tolist() == want["land_cover"].tolist()
    assert new["area_acres"].tolist() == want["area_acres"].tolist()
    assert new["predicted"].tolist() == [4, 286, 285, 285, 34]

    # same polygons per class (parts of the per-class multipolygons)
    new_parts = new.explode(index_parts=False, ignore_index=True)
    res = compare_class_sets(new_parts, want_parts)
    for cid, r in res.items():
        assert r["count_a"] == r["count_b"] and r["same_list"] and r["symdiff_area"] < 1e-6, res
        assert math.isclose(r["area_a"], r["area_b"], rel_tol=1e-12)
    assert all(shapely.equals_exact(shapely.normalize(a), shapely.normalize(b), 0) or
               shapely.symmetric_difference(a, b).area < 1e-6 for a, b in zip(new.geometry, want.geometry))

    # area_ac against an independent calculation (exact fsum of the oracle's parts in the metric CRS)
    for _, row in new.iterrows():
        m2 = math.fsum(shapely.area(want_parts.geometry[want_parts["class_id"] == row["class_id"]].values))
        assert row["area_ac"] == round(m2 / 4046.8564224, 3)
        assert abs(row["area_ac"] - row["area_acres"]) < 0.001 + 5e-6 * row["area_ac"]   # legacy factor is rounded
    assert m["rows"] == 5 and set(m["area_ac_by_label"]) == set(oracle.CLASS_MAP.values())
    # the AOI reference file is a copy of the AOI
    assert len(gpd.read_file(tmp_path / "aoi_ref.gpkg")) == 1


def test_threaded_op_keeps_order():
    rng = np.random.default_rng(0)
    geoms = shapely.buffer(shapely.points(rng.random((5000, 2))), rng.random(5000) * 0.01, quad_segs=int(1))
    got = finalize.threaded_geom_op(geoms, shapely.centroid, 4, 10, 8)
    assert shapely.equals_exact(got, shapely.centroid(geoms), 0).all()


def test_repair_methods_agree_on_pinched_and_crossing_rings():
    pinched = shapely.Polygon([(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1)])   # touches itself at (1,1)
    bowtie = shapely.Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])                                          # crosses itself
    geoms = np.array([pinched, bowtie], dtype=object)
    assert not shapely.is_valid(geoms).any()
    fast = finalize.repair_polygons(geoms, "structure")
    slow = shapely.make_valid(geoms)
    assert shapely.is_valid(fast).all()
    for a, b in zip(fast, slow):
        assert shapely.symmetric_difference(a, b).area < 1e-12


def test_vectorize_streams_in_batches_with_legacy_order(mosaic_file, make_cfg, tmp_path):
    d, path = mosaic_file
    whole_cfg = make_cfg(vectorize={"batch_size": 10**9, "batch_max_vertices": 10**12})
    small_cfg = make_cfg(vectorize={"batch_size": 3000, "batch_max_vertices": 200000})
    peaks = {}
    for name, cfg in (("whole", whole_cfg), ("small", small_cfg)):
        tracemalloc.start()
        m = vectorize.vectorize_file(path, tmp_path / f"{name}.gpkg", cfg)
        peaks[name] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        peaks[name + "_batches"] = m["batches"]
    assert peaks["whole_batches"] == 1 and peaks["small_batches"] > 5
    assert peaks["small"] < 0.35 * peaks["whole"], peaks            # Python-side memory bounded by the batch
    a, b = gpd.read_file(tmp_path / "whole.gpkg"), gpd.read_file(tmp_path / "small.gpkg")
    with rasterio.open(path) as src:
        want = oracle.vectorize_array(src.read(1), src.transform, src.crs)   # legacy feature order
    assert list(b.columns) == ["class_id", "geometry"] and b.crs == want.crs
    assert pyogrio_schema(tmp_path / "small.gpkg") == pyogrio_schema(tmp_path / "whole.gpkg")
    for got in (a, b):
        assert got["class_id"].tolist() == want["class_id"].tolist()
        assert shapely.equals_exact(got.geometry.values, want.geometry.values, 0).all()


def pyogrio_schema(path):
    import pyogrio
    info = pyogrio.read_info(path)
    return info["geometry_type"], list(info["fields"]), list(info["dtypes"])


def test_finalize_methods_agree_on_synthetic_map(mosaic_file, make_cfg, tmp_path, caplog):
    d, path = mosaic_file
    raw = tmp_path / "raw.gpkg"
    vectorize.vectorize_file(path, raw, make_cfg())
    out = {}
    for method in ("structure", "linework"):
        cfg = make_cfg(finalize={"make_valid_method": method})
        with caplog.at_level(logging.WARNING, logger="arable_land.finalize"):
            finalize.finalize_files(raw, d / "aoi.gpkg", tmp_path / f"{method}.gpkg", tmp_path / "ref.gpkg", cfg)
        out[method] = gpd.read_file(tmp_path / f"{method}.gpkg")
    assert "redone with the linework" not in caplog.text            # no fallback needed on raster outlines
    s, l = out["structure"], out["linework"]
    assert s["class_id"].tolist() == l["class_id"].tolist()
    assert s["area_ac"].tolist() == l["area_ac"].tolist() and s["area_acres"].tolist() == l["area_acres"].tolist()
    res = compare_class_sets(s.explode(index_parts=False, ignore_index=True),
                             l.explode(index_parts=False, ignore_index=True))
    for cid, r in res.items():
        assert r["same_list"] and math.isclose(r["area_a"], r["area_b"], rel_tol=1e-12), (cid, r)   # ring start differs


def test_structure_fallback_on_crossing_ring(caplog):
    bowtie = shapely.Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
    with caplog.at_level(logging.WARNING, logger="arable_land.finalize"):
        fixed = finalize.repair_polygons(np.array([bowtie], dtype=object), "structure")
    assert shapely.is_valid(fixed).all()
    assert "1 polygons redone with the linework" in caplog.text      # shoelace area 0 -> 2: area check fails
    assert shapely.equals(fixed[0], shapely.make_valid(bowtie, method="linework"))
