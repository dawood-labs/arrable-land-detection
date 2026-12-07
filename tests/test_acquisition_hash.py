"""params_hash: stable, sensitive to everything that changes pixels, blind to everything else."""
from shapely.geometry import box

from arable_land.config import deep_merge, load_defaults
from arable_land.phenology import params_hash

GEOM = box(0.001, 0.002, 0.011, 0.012)


def cfg(**phen):
    base = deep_merge(load_defaults(), {"phenology": {"history_start": "2025-01-01", "history_end": "2026-01-01"}})
    return deep_merge(base, {"phenology": phen})


def test_stable_and_short():
    assert params_hash(cfg(), GEOM) == params_hash(cfg(), GEOM)
    assert len(params_hash(cfg(), GEOM)) == 16


def test_known_value_does_not_drift():
    # a change here means every existing file would be re-fetched: only on purpose (bump LOGIC_VERSION)
    assert params_hash(cfg(), GEOM) == "f8e86fc01664f39a"


def test_not_changed_by_acquisition_or_output_folder_settings():
    a = cfg()
    b = deep_merge(a, {"acquisition": {"route": "gcs_export", "compute_pixels": {"tile_px": 128}},
                       "aoi": {"name": "other"}, "paths": {"work_dir": "/elsewhere"}})
    assert params_hash(a, GEOM) == params_hash(b, GEOM)


def test_implicit_current_date_equals_explicit_history_end():
    assert params_hash(cfg(), GEOM) == params_hash(cfg(current={"single_date": "2026-01-01"}), GEOM)


def test_changed_by_pixel_parameters_and_geometry():
    h = params_hash(cfg(), GEOM)
    assert params_hash(cfg(history_end="2026-01-02"), GEOM) != h
    assert params_hash(cfg(cloud_mask={"prob": 60}), GEOM) != h
    assert params_hash(cfg(landcover_exclude=[50]), GEOM) != h
    assert params_hash(cfg(current={"single_date": "2025-12-01"}), GEOM) != h
    assert params_hash(cfg(), box(0.001, 0.002, 0.011, 0.0121)) != h
