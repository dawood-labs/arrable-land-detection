"""The grid file remembers the AOI content and grid settings; a change stops the job instead of mixing cells."""
from __future__ import annotations

import geopandas as gpd
import pyogrio
import pytest
from shapely.affinity import translate

from arable_land import grid
from synthetic_data import ORIGIN, irregular_aoi, write_aoi

AOI = irregular_aoi((ORIGIN[0], ORIGIN[1], ORIGIN[0] + 0.05, ORIGIN[1] + 0.04))


@pytest.fixture
def cfg(make_cfg, tmp_path):
    c = make_cfg(grid={"cell_acres": 500})
    write_aoi(tmp_path / "aoi.gpkg", AOI)
    return c


def test_signature_written_and_same_inputs_pass(cfg):
    path = grid.build_grid(cfg)
    meta = pyogrio.read_info(path, layer="cells")["layer_metadata"]
    assert meta[grid.SIGNATURE_KEY] == grid.grid_signature(grid.read_aoi(cfg), 500)
    assert len(grid.read_cells(cfg)) > 1


@pytest.mark.parametrize("change", ["aoi", "cell_acres"])
def test_changed_aoi_or_cell_size_stops(cfg, tmp_path, change):
    path = grid.build_grid(cfg)
    before = path.read_bytes()
    if change == "aoi":
        write_aoi(tmp_path / "aoi.gpkg", translate(AOI, xoff=0.001))
    else:
        cfg["grid"]["cell_acres"] = 1000
    for fn in (grid.read_cells, grid.build_grid):
        with pytest.raises(grid.GridMismatchError, match="changed for job 'synthetic'"):
            fn(cfg)
    assert path.read_bytes() == before                   # nothing rebuilt or deleted


def test_old_grid_without_signature_is_adopted_only_when_equal(cfg, tmp_path):
    aoi = grid.read_aoi(cfg)
    cells, squares = grid.make_cells(aoi, 500)
    path = grid.grid_path(cfg)
    path.parent.mkdir(parents=True)
    cells.to_file(path, layer="cells", driver="GPKG")       # as written before signatures existed
    squares.to_file(path, layer="squares", driver="GPKG")
    assert len(grid.read_cells(cfg)) == len(cells)
    assert grid.SIGNATURE_KEY in pyogrio.read_info(path, layer="cells")["layer_metadata"]
    path.unlink()
    cells.to_file(path, layer="cells", driver="GPKG")
    squares.to_file(path, layer="squares", driver="GPKG")
    write_aoi(tmp_path / "aoi.gpkg", translate(AOI, yoff=0.002))
    with pytest.raises(grid.GridMismatchError):
        grid.read_cells(cfg)
    assert gpd.read_file(path, layer="cells").geometry.geom_equals(cells.geometry).all()
