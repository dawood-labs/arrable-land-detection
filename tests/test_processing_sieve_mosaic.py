"""Mosaic and sieve chain: equal to the legacy code on synthetic rasters."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio

import legacy_oracle as oracle
from arable_land import mosaic, sieve
from synthetic_data import classified_field, clump_raster, grid_transform, write_raster


def _scfg(cfg_fn):
    return cfg_fn()["sieve"]


@pytest.mark.parametrize("kind", ["field0", "field1", "field2", "clumps", "noise"])
def test_sieve_chain_equals_oracle(make_cfg, kind):
    if kind.startswith("field"):
        data = classified_field(400, 500, seed=int(kind[-1]))
    elif kind == "clumps":
        data = clump_raster()
    else:
        data = np.random.default_rng(3).integers(0, 6, (200, 200)).astype("u1")
    got, report = sieve.apply_sieve_chain(data.copy(), _scfg(make_cfg))
    want = oracle.apply_global_sieve_array(data.copy())
    assert np.array_equal(got, want)
    assert len(report) == 3


def test_sieve_sizes_are_9_12_15(make_cfg):
    passes = make_cfg()["sieve"]["passes"]
    assert [p["size"] for p in passes] == [9, 12, 15]
    # a clump of exactly 8 px goes at size 9, a clump of exactly 9 px stays
    a = np.full((20, 40), 2, "u1")
    a[3, 2:10] = 1      # 8 px
    a[8, 2:11] = 1      # 9 px
    out = sieve._sieve_pass(a, 9, 8, 0)
    assert (out[3, 2:10] == 2).all() and (out[8, 2:11] == 1).all()


def test_sieve_conservation_check_raises():
    pre = np.bincount(np.array([1, 1, 2, 5], "u1"), minlength=256)
    post = np.bincount(np.array([1, 2, 2, 5], "u1"), minlength=256)
    assert sieve._assert_conservation(pre, post, 0, [5], False, "ok") == 1
    with pytest.raises(RuntimeError, match="protected class 5"):
        sieve._assert_conservation(pre, np.bincount(np.array([1, 1, 2, 2], "u1"), minlength=256), 0, [5], False, "x")


def test_sieve_file_roundtrip(tmp_path, make_cfg):
    data = classified_field(300, 300, seed=4)
    src, out = tmp_path / "raw.tif", tmp_path / "smooth.tif"
    write_raster(src, [data], grid_transform(0, 0, 300, 300), dtype="uint8", nodata=0, compress="lzw")
    sieve.sieve_file(src, out, make_cfg())
    with rasterio.open(out) as ds:
        assert np.array_equal(ds.read(1), oracle.apply_global_sieve_array(data.copy()))


def test_mosaic_equals_oracle_including_overlap_and_name_order(tmp_path, make_cfg):
    """Cells 1..12 (so that name order 1, 10, 11, 12, 2, ... differs from numeric order), with 3 px overlaps."""
    rng = np.random.default_rng(1)
    files = []
    h = w = 64
    for gid in range(1, 13):
        r, c = divmod(gid - 1, 4)
        base = grid_transform(0, 0, h, w)
        tr = rasterio.Affine(base.a, 0, base.c + c * (w - 3) * base.a, 0, base.e, base.f + r * (h - 3) * base.e)
        arr = rng.integers(0, 6, (h, w)).astype("u1")
        f = tmp_path / f"classified_grid_{gid}.tif"
        write_raster(f, [arr], tr, dtype="uint8", nodata=0, compress="lzw")
        files.append(f)
    want = tmp_path / "oracle.tif"
    oracle.mosaic_chunks(sorted(files, key=lambda p: p.name), want)
    got = tmp_path / "new.tif"
    mosaic.mosaic_files(files[::-1], got, make_cfg()["mosaic"])     # input order must not matter
    with rasterio.open(want) as a, rasterio.open(got) as b:
        assert a.shape == b.shape and a.transform == b.transform and a.crs == b.crs and b.nodata == 0
        assert np.array_equal(a.read(1), b.read(1))


def test_histogram_does_not_copy_the_raster():
    import tracemalloc
    data = classified_field(1500, 1500, seed=3)
    tracemalloc.start()
    hist = sieve.class_histogram(data, chunk_px=1 << 16)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(hist, np.bincount(data.ravel(), minlength=256))
    assert peak < 0.5 * data.size                       # np.bincount on the whole raster: 8 bytes per pixel


def test_sieve_guard_refuses_with_numbers(tmp_path, monkeypatch):
    from arable_land.config import load_defaults
    src = tmp_path / "raw.tif"
    write_raster(src, [classified_field(100, 120, seed=1)], grid_transform(0, 0, 100, 120), dtype="uint8", nodata=0)
    monkeypatch.setattr(sieve, "memory_budget_bytes", lambda res, cfg: 1000)
    with pytest.raises(MemoryError, match=r"120 x 100 px x 12 bytes.*not started"):
        sieve.sieve_file(src, tmp_path / "out.tif", load_defaults())
    assert not (tmp_path / "out.tif").exists()
