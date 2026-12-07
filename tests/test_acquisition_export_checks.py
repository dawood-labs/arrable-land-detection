"""Export route safety: split pieces must tile the window, reuse skips running exports and bad objects,
heavy errors are resubmitted once, descriptions keep id and hash, the task listing reads every page."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from arable_land.acquire import CellJob, Manifest, gcs_export
from arable_land.config import deep_merge, load_defaults
from arable_land.grid import Window, pixel_size_deg

RES = pixel_size_deg(10)
WIN = Window(col=1000, row=500, width=40, height=30, res=RES)
ARR = np.random.default_rng(0).uniform(-1, 1, (4, 30, 40)).astype("f4")


def piece(tmp_path, name, c0, w, res=RES, crs="EPSG:4326"):
    p = tmp_path / name
    with rasterio.open(p, "w", driver="GTiff", width=w, height=30, count=4, dtype="float32", crs=crs,
                       transform=Affine(res, 0, (1000 + c0) * RES, 0, -res, 500 * RES)) as ds:
        ds.write(ARR[:, :, c0:c0 + w])
    return p


@pytest.fixture
def job(tmp_path):
    return CellJob(7, box(0, 0, 1, 1), WIN, "h", tmp_path / "grid_7.tif")


def test_complete_pieces_pass(tmp_path, job):
    paths = [piece(tmp_path, "a.tif", 0, 25), piece(tmp_path, "b.tif", 25, 15)]
    assert np.array_equal(gcs_export.assemble(paths, job, 4, -9999.0, "EPSG:4326"), ARR)


@pytest.mark.parametrize("case,match", [
    ("missing", "450 pixels missing"), ("twice", "covered twice"),
    ("res", "pixel size"), ("crs", "not the lattice CRS")])
def test_bad_pieces_raise(tmp_path, job, case, match):
    if case == "missing":
        paths = [piece(tmp_path, "a.tif", 0, 25)]
    elif case == "twice":
        paths = [piece(tmp_path, "a.tif", 0, 25), piece(tmp_path, "b.tif", 20, 20)]
    elif case == "res":
        paths = [piece(tmp_path, "a.tif", 0, 40, res=RES * 2)]
    else:
        paths = [piece(tmp_path, "a.tif", 0, 40, crs="EPSG:3857")]
    with pytest.raises(ValueError, match=match):
        gcs_export.assemble(paths, job, 4, -9999.0, "EPSG:4326")


def _cfg(tmp_path, name="t"):
    return deep_merge(load_defaults(), {"aoi": {"name": name}, "paths": {"work_dir": str(tmp_path)},
                                        "acquisition": {"gcs": {"bucket": "b", "prefix": "p"}}})


def test_reuse_skips_active_exports_and_survives_bad_objects(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    jobs = [CellJob(i, box(0, 0, 1, 1), WIN, f"h{i}", tmp_path / f"grid_{i}.tif") for i in (1, 2, 3)]
    blobs = [{"name": f"{gcs_export.object_prefix(cfg, j)}.tif", "size": 1, "crc32c": ""} for j in jobs]
    monkeypatch.setattr(gcs_export, "gcs_bucket", lambda cfg: object())
    monkeypatch.setattr(gcs_export, "list_blobs", lambda bucket, prefix: blobs)
    done = []

    def fake_materialise(cfg, bucket, job, cb, route):
        if job.grid_id == 3:
            raise ValueError("export pieces cover the window incompletely")
        done.append(job.grid_id)
        return {"grid_id": job.grid_id, "status": "ok"}

    monkeypatch.setattr(gcs_export, "materialise", fake_materialise)
    active = {gcs_export.description(cfg, jobs[1]): {"id": "x", "state": "RUNNING"}}
    m = Manifest(tmp_path / "manifest.csv")
    assert gcs_export.reuse_from_gcs(cfg, jobs, m, active) == {1}
    assert done == [1] and m.get(3) is None              # cell 3 left for a new fetch, cell 2 for adoption


def test_heavy_errors_resubmitted_once_with_hint():
    g = load_defaults()["acquisition"]["gcs_export"]
    assert gcs_export.resubmit_decision("User memory limit exceeded.", 1, 0, g)[:2] == (True, True)
    retry, heavy, reason = gcs_export.resubmit_decision("Computation timed out.", 2, 1, g)
    assert (retry, heavy) == (False, True) and "Computation timed out." in reason and "cell_acres" in reason
    assert gcs_export.resubmit_decision("503 Service Unavailable", 4, 0, g)[0] is True
    assert gcs_export.resubmit_decision("503 Service Unavailable", 5, 0, g)[0] is False
    assert gcs_export.resubmit_decision("Image.select: band not found", 1, 0, g) == (
        False, False, "Image.select: band not found")


def test_long_name_keeps_id_and_hash(tmp_path):
    cfg = _cfg(tmp_path, name="n" * 150)
    j = CellJob(123456, box(0, 0, 1, 1), WIN, "0123456789abcdef", tmp_path / "x.tif")
    d = gcs_export.description(cfg, j)
    assert len(d) == 100 and d.endswith("_grid_123456_0123456789abcdef")
    short = _cfg(tmp_path, name="small")
    assert gcs_export.description(short, j) == "arable_small_grid_123456_0123456789abcdef"


def _op(desc, state):
    return {"name": f"projects/x/operations/{desc}", "metadata": {"state": state, "description": desc}}


def test_active_tasks_reads_every_page(tmp_path):
    cfg = _cfg(tmp_path)
    pages = {None: {"operations": [_op("old", "SUCCEEDED"), _op("a", "RUNNING")], "nextPageToken": "2"},
             "2": {"operations": [_op("older", "FAILED")], "nextPageToken": "3"},
             "3": {"operations": [_op("b", "PENDING")]}}
    got = gcs_export.active_tasks(cfg, list_page=lambda t: pages[t])
    assert got == {"a": {"id": "a", "state": "RUNNING"}, "b": {"id": "b", "state": "READY"}}
    cfg["acquisition"]["gcs_export"]["task_list_max_pages"] = 2
    with pytest.raises(RuntimeError, match="task_list_max_pages"):
        gcs_export.active_tasks(cfg, list_page=lambda t: pages[t])
