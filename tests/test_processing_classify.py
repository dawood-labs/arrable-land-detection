"""Classifier: equal to the legacy rule on synthetic arrays and through both input paths."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio

import legacy_oracle as oracle
from arable_land import classify, inputs
from arable_land.layout import run_paths
from conftest import GRID_H, GRID_W
from synthetic_data import threshold_stats, write_raster, grid_transform

THR = {"max": 0.7, "min": 0.3, "std": 0.10, "current": 0.275}
CODES = {"trees_min": 3, "trees_std": 4, "target": 5, "retained": 2, "below": 1}


@pytest.mark.parametrize("nodata", [None, -9999.0, float("nan")])
def test_block_equals_oracle(nodata):
    for seed in range(5):
        arrs = threshold_stats((500, 500), seed, THR)
        if nodata is not None and nodata == nodata:
            arrs[0][::17, ::13] = np.float32(nodata)
        got = classify.classify_block(*arrs, THR, CODES, nodata)
        want = oracle.classify_window(*arrs, THR, nodata)
        assert got.dtype == np.uint8 and np.array_equal(got, want)


def test_each_band_nan_and_exact_thresholds():
    t = {k: np.float32(v) for k, v in THR.items()}
    base = dict(mx=0.8, mn=0.1, sd=0.2, cur=0.5)
    cases = []
    for key, vals in {"mx": [t["max"], np.nan, 0.8], "mn": [t["min"], np.nan, 0.5], "sd": [t["std"], np.nan, 0.05],
                      "cur": [t["current"], np.nan, 0.1]}.items():
        for v in vals:
            cases.append({**base, key: v})
    a = [np.array([c[k] for c in cases], dtype="f4").reshape(1, -1) for k in ("mx", "mn", "sd", "cur")]
    assert np.array_equal(classify.classify_block(*a, THR, CODES), oracle.classify_window(*a, THR))
    # legacy NaN behaviour kept: NaN current on a green pixel is class 2, NaN max is 0
    nan_cur = classify.classify_block(*[np.array([[x]], "f4") for x in (0.8, 0.1, 0.2, np.nan)], THR, CODES)
    nan_max = classify.classify_block(*[np.array([[x]], "f4") for x in (np.nan, 0.1, 0.2, 0.1)], THR, CODES)
    assert nan_cur[0, 0] == 2 and nan_max[0, 0] == 0


def test_stack_run_equals_oracle_and_resumes(stack_job):
    cfg, job = stack_job
    run_dir = job / "run_1"
    run_dir.mkdir()
    m = classify.run(cfg, run_dir=run_dir)
    assert m["grids"] == 4 and m["grids_done"] == 4 and not m.get("skipped")
    for gid in range(1, 5):
        with rasterio.open(job / "phenology" / f"grid_{gid}.tif") as src:
            a = [src.read(i) for i in range(1, 5)]
        with rasterio.open(run_dir / "classified" / f"classified_grid_{gid}.tif") as out:
            assert out.nodata == 0 and out.dtypes[0] == "uint8"
            assert np.array_equal(out.read(1), oracle.classify_window(*a, THR))
    again = classify.run(cfg, run_dir=run_dir)
    assert again["skipped"] is True


def test_legacy_manifest_path_equals_oracle(tmp_path, make_cfg):
    rows, paths = [], tmp_path / "legacy"
    paths.mkdir()
    for gid in (7, 8):
        tr = grid_transform(0, gid, GRID_H, GRID_W)
        stats = threshold_stats((GRID_H, GRID_W), gid, THR)
        row = {"grid_id": gid}
        for stat, col, arr in zip(("max", "min", "std", "current"),
                                  ("max_ndvi_historical_uri", "min_ndvi_historical_uri", "std_ndvi_historical_uri",
                                   "current_ndvi_uri"), stats):
            f = paths / f"g{gid}_{stat}.tif"
            write_raster(f, [arr], tr, tiled=True, blockxsize=256, blockysize=256, compress="lzw")
            row[col] = str(f)
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = make_cfg(inputs={"source": "legacy_manifest", "legacy_manifest": str(tmp_path / "manifest.csv")})
    grids = inputs.iter_grid_inputs(cfg)
    assert [g.grid_id for g in grids] == ["7", "8"]
    out_dir = tmp_path / "classified"
    classify.classify_all(cfg, grids, out_dir)
    for gid, row in zip((7, 8), rows):
        want = tmp_path / f"oracle_{gid}.tif"
        oracle.classify_files(row["max_ndvi_historical_uri"], row["min_ndvi_historical_uri"],
                              row["std_ndvi_historical_uri"], row["current_ndvi_uri"], want, THR)
        with rasterio.open(want) as a, rasterio.open(out_dir / f"classified_grid_{gid}.tif") as b:
            assert np.array_equal(a.read(1), b.read(1)) and a.transform == b.transform and a.crs == b.crs


def test_failed_grids_are_reported_loudly(stack_job):
    cfg, job = stack_job
    (job / "phenology" / "grid_2.tif").unlink()
    (job / "phenology" / "grid_3.tif").write_bytes(b"not a raster")
    run_dir = job / "run_1"
    run_dir.mkdir()
    with pytest.raises(classify.ClassificationError) as err:
        classify.run(cfg, run_dir=run_dir)
    assert "2 of 4 grids failed" in str(err.value) and "grid 2" in str(err.value) and "grid 3" in str(err.value)
    assert (run_dir / "classified" / "classified_grid_1.tif").exists()   # good grids are kept for the resume


def test_band_lookup_by_description(stack_job):
    cfg, job = stack_job
    grid = inputs.iter_grid_inputs(cfg)[0]
    with inputs.GridSource(grid, cfg["inputs"]["bands"]) as src:
        assert src.shape == (GRID_H, GRID_W)
    bad = {**cfg["inputs"]["bands"], "std": "no_such_band"}
    with pytest.raises(ValueError, match="no band described"):
        inputs.GridSource(grid, bad).__enter__()
