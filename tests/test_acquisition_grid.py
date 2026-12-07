"""Grid cells: legacy construction and grid_id numbering on a hand-made AOI."""
import math

import geopandas as gpd
from shapely.geometry import Polygon, box

from arable_land.grid import ACRE_M2, make_cells, utm_crs_for

CRS = "EPSG:32607"            # synthetic AOI in metres, open Pacific Ocean (UTM zone 7N)


def side(acres: float) -> float:
    return math.sqrt(acres * ACRE_M2)


def test_utm_rule():
    assert utm_crs_for(-140.0, 20.0) == "EPSG:32607"
    assert utm_crs_for(-0.1, -5.0) == "EPSG:32730"


def test_numbering_is_column_major_and_counts_empty_cells():
    s = side(100)                                   # ~636 m
    x0, y0 = 500000.0, 2200000.0
    # L-shaped AOI over a 3 x 2 cell bbox: the top-right cell (col 2, row 1) holds no AOI
    aoi = Polygon([(x0, y0), (x0 + 2.5 * s, y0), (x0 + 2.5 * s, y0 + 0.9 * s), (x0 + 1.5 * s, y0 + 0.9 * s),
                   (x0 + 1.5 * s, y0 + 1.6 * s), (x0, y0 + 1.6 * s)])
    cells, squares = make_cells(gpd.GeoDataFrame(geometry=[aoi], crs=CRS), 100)
    # cols = 3, rows = 2 -> id = col * 2 + row + 1; cell (2, 1) = id 6 is missing
    assert list(cells.grid_id) == [1, 2, 3, 4, 5]
    assert str(cells.crs) == CRS
    expected_square_2 = box(x0, y0 + s, x0 + s, y0 + 1.6 * s)        # col 0, row 1, truncated at the bbox top
    got = squares.set_index("grid_id").geometry[2]
    assert got.symmetric_difference(expected_square_2).area < 1e-6
    # pieces dissolve to the AOI exactly
    assert abs(cells.geometry.union_all().area - aoi.area) < 1e-3


def test_cell_keeps_only_the_aoi_part_dissolved():
    s = side(100)
    x0, y0 = 500000.0, 2200000.0
    a = box(x0, y0, x0 + 0.4 * s, y0 + 0.4 * s)
    b = box(x0 + 0.5 * s, y0, x0 + 0.9 * s, y0 + 0.4 * s)       # two AOI features in the same cell
    cells, _ = make_cells(gpd.GeoDataFrame(geometry=[a, b], crs=CRS), 100)
    assert list(cells.grid_id) == [1]
    assert abs(cells.geometry.iloc[0].area - (a.area + b.area)) < 1e-6
