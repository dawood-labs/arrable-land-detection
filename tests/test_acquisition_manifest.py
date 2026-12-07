"""Manifest resume logic, output file format and reassembly of split export files."""
import numpy as np
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from arable_land.acquire import CellJob, Manifest, check_cell_file, local_ok, ok_row, write_cell_tif, file_tags
from arable_land.acquire.gcs_export import assemble, cell_blobs
from arable_land.config import deep_merge, load_defaults
from arable_land.grid import Window, pixel_size_deg

RES = pixel_size_deg(10)


def make(tmp_path, h="abc"):
    cfg = deep_merge(load_defaults(), {"aoi": {"name": "t"}, "paths": {"work_dir": str(tmp_path)}})
    win = Window(col=1000, row=500, width=40, height=30, res=RES)
    job = CellJob(7, box(0, 0, 1, 1), win, h, tmp_path / "t" / "phenology" / "grid_7.tif")
    arr = np.random.default_rng(0).uniform(-1, 1, (4, 30, 40)).astype(np.float32)
    arr[0, :3] = np.nan
    arr[3, 5, 5] = np.nan                       # masked in one band only
    return cfg, job, arr


def test_written_file_format(tmp_path):
    cfg, job, arr = make(tmp_path)
    write_cell_tif(job.out_path, arr, job.window, cfg, file_tags(job, "compute_pixels"))
    with rasterio.open(job.out_path) as ds:
        assert ds.descriptions == ("max_ndvi_historical", "min_ndvi_historical", "std_ndvi_historical",
                                   "current_ndvi")
        assert ds.dtypes[0] == "float32" and ds.crs.to_epsg() == 4326 and np.isnan(ds.nodata)
        assert ds.transform.c == 1000 * RES and ds.transform.f == 500 * RES
        assert ds.compression.name.lower() == "deflate" and ds.block_shapes[0] == (256, 256)
        assert ds.tags()["params_hash"] == "abc"
        assert np.array_equal(ds.read(), arr, equal_nan=True)
    assert check_cell_file(job.out_path, job, cfg) == ""


def test_resume_rules(tmp_path):
    cfg, job, arr = make(tmp_path)
    m = Manifest(tmp_path / "manifest.csv")
    assert not local_ok(job, m.get(7), cfg)                    # nothing yet
    write_cell_tif(job.out_path, arr, job.window, cfg, file_tags(job, "compute_pixels"))
    m.put(ok_row(job, "compute_pixels"))
    m2 = Manifest(tmp_path / "manifest.csv")                    # re-read from disk
    assert local_ok(job, m2.get(7), cfg)
    _, job_new_hash, _ = make(tmp_path, h="xyz")
    assert not local_ok(job_new_hash, m2.get(7), cfg)           # parameters changed -> refetch
    m2.put({**m2.get(7), "status": "failed"})
    assert not local_ok(job, m2.get(7), cfg)                    # failed row is never reused
    m2.put(ok_row(job, "compute_pixels"))
    with open(job.out_path, "r+b") as f:                        # truncated / damaged file
        f.truncate(job.out_path.stat().st_size - 100)
    assert not local_ok(job, m2.get(7), cfg)


def test_split_export_files_are_reassembled(tmp_path):
    cfg, job, arr = make(tmp_path)
    sentinel = -9999.0
    sent = np.where(np.isnan(arr), sentinel, arr).astype(np.float32)
    paths = []
    for i, (r0, c0, h, w) in enumerate([(0, 0, 30, 25), (0, 25, 30, 15)]):
        p = tmp_path / f"part{i}.tif"
        tr = Affine(RES, 0, (1000 + c0) * RES, 0, -RES, (500 - r0) * RES)
        with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=4, dtype="float32", crs="EPSG:4326",
                           transform=tr) as ds:
            ds.write(sent[:, r0:r0 + h, c0:c0 + w])
        paths.append(p)
    assert np.array_equal(assemble(paths, job, 4, sentinel, "EPSG:4326"), arr, equal_nan=True)


def test_cell_blob_names():
    names = ["p/a/grid_1_h.tif", "p/a/grid_1_h-0000000000-0000000256.tif", "p/a/grid_11_h.tif",
             "p/a/grid_1_h_s0.tif", "p/a/grid_1_hx.tif"]
    got = [b["name"] for b in cell_blobs([{"name": n} for n in names], "p/a/grid_1_h")]
    assert got == ["p/a/grid_1_h-0000000000-0000000256.tif", "p/a/grid_1_h.tif"]
