"""Output lattice: pixel size, window snapping, alignment of adjacent cells."""
import math

from shapely.geometry import box

from arable_land.grid import Window, lattice_window, pixel_size_deg

RES = pixel_size_deg(10)


def test_pixel_size_is_earth_engine_value():
    # the value Earth Engine writes for scale 10 m in EPSG:4326 (read from legacy rasters)
    assert RES == 8.983152841195215e-05


def test_window_covers_bounds_and_origin_is_on_lattice():
    bounds = (100.3 * RES, 20.7 * RES, 150.2 * RES, 60.1 * RES)
    w = lattice_window(bounds, RES)
    assert (w.col, w.row, w.width, w.height) == (100, 61, 51, 41)
    assert w.x0 == 100 * RES and w.y0 == 61 * RES
    assert w.x0 <= bounds[0] and w.x0 + w.width * RES >= bounds[2]
    assert w.y0 >= bounds[3] and w.y0 - w.height * RES <= bounds[1]


def test_bound_on_pixel_edge_adds_no_extra_pixel():
    w = lattice_window((10 * RES, 5 * RES, 20 * RES, 9 * RES), RES)
    assert (w.col, w.row, w.width, w.height) == (10, 9, 10, 4)


def test_negative_coordinates_snap_outwards():
    w = lattice_window((-20.5 * RES, -9.5 * RES, -10.5 * RES, -5.5 * RES), RES)
    assert (w.col, w.row, w.width, w.height) == (-21, -5, 11, 5)


def test_adjacent_cells_share_pixel_edges():
    left, right = box(30.3 * RES, 1.2 * RES, 70.6 * RES, 40.9 * RES), box(70.6 * RES, 1.2 * RES, 99.1 * RES, 40.9 * RES)
    a, b = lattice_window(left.bounds, RES), lattice_window(right.bounds, RES)
    # same rows, and the column offset between the two is a whole number of pixels
    assert (a.row, a.height) == (b.row, b.height)
    shift = (b.x0 - a.x0) / RES
    assert shift == round(shift) == 40
    # the boundary falls inside one pixel column: both cells hold it (one shared column)
    assert a.col + a.width - 1 == b.col


def test_sub_window_and_transform():
    w = Window(col=100, row=50, width=30, height=20, res=RES)
    s = w.sub(10, 5, 8, 4)
    assert (s.col, s.row, s.width, s.height) == (110, 45, 8, 4)
    assert w.transform() == [RES, 0.0, 100 * RES, 0.0, -RES, 50 * RES]
    assert math.isclose(s.x0 - w.x0, 10 * RES)
