"""Config: defaults deep-merged with the user file; relative paths from the config's folder."""
from pathlib import Path

import yaml

from arable_land.config import deep_merge, job_dir, load_config, resolve_path


def test_deep_merge_keeps_siblings_and_replaces_lists():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 1}
    out = deep_merge(base, {"a": {"c": [3]}, "e": 2})
    assert out == {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    assert base["a"]["c"] == [1, 2]                 # input untouched


def test_load_config_merges_defaults(tmp_path):
    p = tmp_path / "job.yaml"
    p.write_text(yaml.safe_dump({"aoi": {"name": "x", "path": "aoi.gpkg"},
                                 "phenology": {"cloud_mask": {"prob": 60}}}))
    cfg = load_config(p)
    assert cfg["phenology"]["cloud_mask"]["prob"] == 60
    assert cfg["phenology"]["cloud_mask"]["dark"] == 0.15           # sibling default kept
    assert cfg["acquisition"]["route"] == "compute_pixels"
    assert resolve_path(cfg, cfg["aoi"]["path"]) == tmp_path / "aoi.gpkg"
    assert job_dir(cfg) == (tmp_path / "runs" / "x").resolve()
    assert resolve_path(cfg, "/abs/file") == Path("/abs/file")
