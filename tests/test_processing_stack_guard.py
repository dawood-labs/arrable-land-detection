"""Stack inputs are used only when the acquisition manifest says ok with the current params_hash."""
from __future__ import annotations

import pytest
import rasterio

from arable_land import classify, inputs
from arable_land.acquire import Manifest, manifest_path
from conftest import write_stack_job


def _run(cfg, job):
    run_dir = job / "run_1"
    run_dir.mkdir(exist_ok=True)
    return classify.run(cfg, run_dir=run_dir)


def test_failed_manifest_row_is_not_classified(stack_job):
    cfg, job = stack_job
    m = Manifest(manifest_path(cfg))
    m.put({**m.get(2), "status": "failed"})             # failed re-fetch keeps the old file on disk
    with pytest.raises(classify.ClassificationError) as err:
        _run(cfg, job)
    msg = str(err.value)
    assert "1 of 4 grids failed" in msg and "grid 2: failed (manifest status 'failed'" in msg
    assert not (job / "run_1" / "classified" / "classified_grid_2.tif").exists()


def test_changed_dates_make_every_cell_stale(stack_job):
    cfg, job = stack_job
    cfg["phenology"]["history_end"] = "2026-02-01"      # user changed dates, ran only classify
    with pytest.raises(classify.ClassificationError) as err:
        _run(cfg, job)
    assert "4 of 4 grids failed" in str(err.value) and str(err.value).count("stale parameters") == 4


def test_file_tag_must_match(stack_job):
    cfg, job = stack_job
    with rasterio.open(job / "phenology" / "grid_3.tif", "r+") as ds:
        ds.update_tags(params_hash="0000000000000000")
    m = Manifest(manifest_path(cfg))
    m.put({**m.get(3), "bytes": (job / "phenology" / "grid_3.tif").stat().st_size})
    grids = {g.grid_id: g for g in inputs.iter_grid_inputs(cfg)}
    assert grids["3"].problem.startswith("stale parameters (file params_hash tag")
    assert not grids["1"].problem and grids["1"].params_hash


def test_missing_manifest_row(stack_job):
    cfg, job = stack_job
    manifest_path(cfg).unlink()
    assert all(g.problem.startswith("missing") for g in inputs.iter_grid_inputs(cfg))


def test_hash_and_bands_enter_the_resume_signature(stack_job):
    cfg, job = stack_job
    g = inputs.iter_grid_inputs(cfg)[0]
    base = classify.input_signature(g, cfg)
    other_hash = inputs.GridInput(g.grid_id, g.sources, "ffffffffffffffff")
    assert classify.input_signature(other_hash, cfg) != base
    swapped = {**cfg, "inputs": {**cfg["inputs"], "bands": {**cfg["inputs"]["bands"], "min": "std_ndvi_historical",
                                                          "std": "min_ndvi_historical"}}}
    assert classify.input_signature(g, swapped) != base


def test_reacquired_inputs_are_classified_again(stack_job):
    cfg, job = stack_job
    assert _run(cfg, job)["grids_done"] == 4
    cfg["phenology"]["history_end"] = "2026-02-01"
    write_stack_job(cfg, seeds={1: 11, 2: 12, 3: 13, 4: 14})   # acquire with the new dates
    again = _run(cfg, job)
    assert not again.get("skipped") and again["grids_done"] == 4
