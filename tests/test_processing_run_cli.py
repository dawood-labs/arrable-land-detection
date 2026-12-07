"""Run numbering, resumable steps with metrics, and the whole processing chain through the CLI helpers."""
from __future__ import annotations

import json

import geopandas as gpd
import pytest

from arable_land import cli, layout


def test_run_numbering(make_cfg):
    cfg = make_cfg()
    job = layout.job_dir(cfg)
    assert layout.resolve_run(cfg).name == "run_1"                       # new, nothing there yet
    assert layout.resolve_run(cfg).name == "run_2"                       # new again -> next number
    assert layout.resolve_run(cfg, start_new_allowed=False).name == "run_2"   # later steps use the latest run
    resume = make_cfg(run={"strategy": "resume_latest"})
    assert layout.resolve_run(resume).name == "run_2"
    (job / "run_10").mkdir()
    (job / "run_x").mkdir()
    assert layout.resolve_run(resume).name == "run_10"                   # numeric, not text, order
    with pytest.raises(ValueError):
        layout.resolve_run(make_cfg(run={"strategy": "bogus"}))


def test_later_step_without_run_fails(make_cfg):
    with pytest.raises(FileNotFoundError):
        layout.resolve_run(make_cfg(), start_new_allowed=False)


def test_run_step_skips_only_when_unchanged(tmp_path):
    run = tmp_path / "run_1"
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("a")
    calls = []

    def fn():
        calls.append(1)
        out.write_text("x")

    first = layout.run_step(run, "demo", inputs=[src], outputs=[out], params={"p": 1}, fn=fn)
    assert first["wall_time_s"] >= 0 and first["output_bytes"] == 1 and first["peak_memory_gb"] > 0
    assert layout.run_step(run, "demo", inputs=[src], outputs=[out], params={"p": 1}, fn=fn)["skipped"] is True
    layout.run_step(run, "demo", inputs=[src], outputs=[out], params={"p": 2}, fn=fn)     # parameters changed
    src.write_text("changed")
    layout.run_step(run, "demo", inputs=[src], outputs=[out], params={"p": 2}, fn=fn)     # input changed
    out.unlink()
    layout.run_step(run, "demo", inputs=[src], outputs=[out], params={"p": 2}, fn=fn)     # output missing
    assert len(calls) == 4
    assert {"step", "wall_time_s", "peak_memory_gb", "output_bytes", "parameters"} <= set(
        json.loads((run / "logs" / "demo_metrics.json").read_text()))


def test_full_chain_on_stack_input(stack_job):
    cfg, job = stack_job
    run_dir = cli.run_processing(cfg, cli.PROCESSING_STEPS)
    assert run_dir == job / "run_1"
    paths = layout.run_paths(cfg, run_dir)
    assert all(paths[k].exists() for k in ("mosaic_raw", "mosaic_smoothed", "vector_raw", "final", "aoi_reference"))
    final = gpd.read_file(paths["final"])
    assert {"class_id", "land_cover", "area_acres", "predicted", "area_ac"} <= set(final.columns)
    for step in cli.PROCESSING_STEPS:
        assert (run_dir / "logs" / f"{step}_metrics.json").exists()
    # a second run command with resume_latest finds everything done
    cfg["run"]["strategy"] = "resume_latest"
    again = cli.run_processing(cfg, cli.PROCESSING_STEPS)
    assert again == run_dir
    assert json.loads((run_dir / "logs" / "finalize_metrics.json").read_text())["step"] == "finalize"


def test_mosaic_refuses_missing_grid(stack_job):
    cfg, job = stack_job
    run_dir = job / "run_1"
    (run_dir / "classified").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no holes"):
        __import__("arable_land.mosaic", fromlist=["run"]).run(cfg, run_dir)
