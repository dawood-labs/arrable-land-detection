"""Grid cells over the AOI (legacy numbering) and the one output pixel lattice shared by every cell.

Grid (same construction as the legacy notebook): a UTM zone from the centre of the AOI's bounding box, square
cells of ``grid.cell_acres`` laid from the bounding box's lower-left corner, ids column by column starting at 1
and counting cells that miss the AOI (so ids are not contiguous). Each cell keeps the AOI part inside it, dissolved.

Lattice: the legacy export used ``crs='EPSG:4326', scale=10``. Earth Engine turns 10 m into
``degrees(10 / 6378137)`` = 8.983152841195215e-05 degrees and puts pixel edges on whole multiples of it, counted
from (0, 0). Every cell raster here sits on that lattice: its origin is ``(col * res, row * res)`` with integer
col / row, so adjacent cells and both acquisition routes share pixel edges exactly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pyogrio
import shapely
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from .config import job_dir, require, resolve_path

log = logging.getLogger(__name__)
ACRE_M2 = 4046.8564224
EARTH_RADIUS_M = 6378137.0     # the sphere Earth Engine uses to convert metres to degrees
_EDGE_EPS = 1e-6               # pixels; a bound this close to a pixel edge is taken as on the edge
GRID_LOGIC_VERSION = 1         # bump when the cell construction changes
SIGNATURE_KEY = "grid_signature"
_SAME_CELL_TOL = 1e-6          # metres; cells this close are the same cells


class GridMismatchError(RuntimeError):
    """The grid file of this job was built from another AOI or other grid settings."""


@dataclass(frozen=True)
class Window:
    """A block of the global lattice: top-left pixel (col, row) where x = col * res and y = row * res."""
    col: int
    row: int
    width: int
    height: int
    res: float

    @property
    def x0(self) -> float:
        return self.col * self.res

    @property
    def y0(self) -> float:
        return self.row * self.res

    def transform(self) -> list[float]:
        """Affine as [scaleX, shearX, translateX, shearY, scaleY, translateY] (Earth Engine order)."""
        return [self.res, 0.0, self.x0, 0.0, -self.res, self.y0]

    def sub(self, col_off: int, row_off: int, width: int, height: int) -> "Window":
        """Part of this window, offsets in pixels from its top-left corner."""
        return Window(self.col + col_off, self.row - row_off, width, height, self.res)


def pixel_size_deg(scale_m: float) -> float:
    """Degrees per pixel Earth Engine uses for ``scale_m`` metres in EPSG:4326."""
    return math.degrees(scale_m / EARTH_RADIUS_M)


def lattice_window(bounds: tuple[float, float, float, float], res: float) -> Window:
    """Smallest lattice window covering ``bounds`` (minx, miny, maxx, maxy in degrees)."""
    minx, miny, maxx, maxy = (v / res for v in bounds)
    col0, col1 = math.floor(minx + _EDGE_EPS), math.ceil(maxx - _EDGE_EPS)
    row0, row1 = math.floor(miny + _EDGE_EPS), math.ceil(maxy - _EDGE_EPS)
    return Window(col=col0, row=row1, width=max(1, col1 - col0), height=max(1, row1 - row0), res=res)


def utm_crs_for(lon: float, lat: float) -> str:
    """Legacy UTM rule: zone from longitude, north / south from latitude."""
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def make_cells(aoi: gpd.GeoDataFrame, cell_acres: float) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """(AOI parts per cell dissolved by grid_id, full grid squares that hold AOI) in the legacy UTM CRS."""
    bbox = box(*aoi.total_bounds)
    if aoi.crs and aoi.crs.to_epsg() != 4326:
        centre = gpd.GeoSeries([bbox.centroid], crs=aoi.crs).to_crs(4326).iloc[0]
    else:
        centre = bbox.centroid
    utm = utm_crs_for(centre.x, centre.y)
    aoi_utm = aoi.to_crs(utm)
    xmin, ymin, xmax, ymax = gpd.GeoSeries([bbox], crs=aoi.crs).to_crs(utm).iloc[0].bounds
    side = math.sqrt(cell_acres * ACRE_M2)
    cols, rows = math.ceil((xmax - xmin) / side), math.ceil((ymax - ymin) / side)
    ids, squares = [], []
    for i in range(cols):                      # column-major ids, like the legacy loop
        for j in range(rows):
            x1, y1 = xmin + i * side, ymin + j * side
            squares.append(box(x1, y1, min(x1 + side, xmax), min(y1 + side, ymax)))
            ids.append(i * rows + j + 1)
    grid = gpd.GeoDataFrame({"grid_id": ids}, geometry=squares, crs=utm)
    pieces = gpd.overlay(aoi_utm[["geometry"]], grid, how="intersection", keep_geom_type=True)
    pieces = pieces[~pieces.geometry.is_empty]
    cells = pieces.dissolve(by="grid_id", as_index=False)[["grid_id", "geometry"]].sort_values("grid_id")
    used = grid[grid.grid_id.isin(cells.grid_id)].reset_index(drop=True)
    log.info("grid: %s, cell side %.1f m, %d x %d cells, %d hold AOI", utm, side, cols, rows, len(cells))
    return cells.reset_index(drop=True), used


def grid_path(cfg: dict) -> Path:
    return job_dir(cfg) / "grid" / cfg["grid"]["file"]


def read_aoi(cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(resolve_path(cfg, require(cfg, "aoi", "path")))


def grid_signature(aoi: gpd.GeoDataFrame, cell_acres: float) -> str:
    """Hash of what decides the cells: AOI geometry content (vertices, CRS), cell size, construction version."""
    wkb = shapely.to_wkb(aoi.geometry.values, hex=True)
    payload = {"logic": GRID_LOGIC_VERSION, "cell_acres": float(cell_acres),
               "crs": aoi.crs.to_wkt() if aoi.crs else None,
               "aoi": hashlib.sha256(",".join(w or "" for w in wkb).encode()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def write_grid(out: Path, cells: gpd.GeoDataFrame, squares: gpd.GeoDataFrame, meta: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp{out.suffix}")
    tmp.unlink(missing_ok=True)
    cells.to_file(tmp, layer="cells", driver="GPKG", layer_metadata={k: str(v) for k, v in meta.items()})
    squares.to_file(tmp, layer="squares", driver="GPKG")
    tmp.replace(out)


def grid_meta(cfg: dict, aoi: gpd.GeoDataFrame) -> dict:
    acres = float(require(cfg, "grid", "cell_acres"))
    return {SIGNATURE_KEY: grid_signature(aoi, acres), "cell_acres": acres, "aoi_path": require(cfg, "aoi", "path")}


def build_grid(cfg: dict) -> Path:
    """Write ``grid/grid_cells.gpkg`` (layer ``cells``: AOI part per cell; layer ``squares``: full cells).

    The ``cells`` layer carries the grid signature (AOI content + grid settings) as layer metadata.
    An existing grid file is never rebuilt over: it is checked against the current AOI and settings instead.
    """
    out = grid_path(cfg)
    if out.exists():
        verify_grid(cfg)
        return out
    aoi = read_aoi(cfg)
    meta = grid_meta(cfg, aoi)
    cells, squares = make_cells(aoi, meta["cell_acres"])
    write_grid(out, cells, squares, meta)
    log.info("wrote %s (%d cells)", out, len(cells))
    return out


def _same_cells(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame) -> bool:
    if a.crs != b.crs or list(a.grid_id) != list(b.grid_id):
        return False
    ga, gb = shapely.normalize(a.geometry.values), shapely.normalize(b.geometry.values)
    return bool(shapely.equals_exact(ga, gb, tolerance=_SAME_CELL_TOL).all())


def verify_grid(cfg: dict) -> None:
    """Stop with ``GridMismatchError`` when the stored grid was built from another AOI or other grid settings.

    A grid file written before signatures existed is compared cell by cell with a fresh in-memory build;
    when identical, the signature is added (same cells, rewritten atomically), otherwise it is a mismatch.
    Nothing is ever deleted or rebuilt over.
    """
    path = grid_path(cfg)
    aoi = read_aoi(cfg)
    meta = grid_meta(cfg, aoi)
    stored = pyogrio.read_info(path, layer="cells").get("layer_metadata") or {}
    if stored.get(SIGNATURE_KEY) == meta[SIGNATURE_KEY]:
        return
    if SIGNATURE_KEY not in stored:
        old = gpd.read_file(path, layer="cells")
        fresh, _ = make_cells(aoi, meta["cell_acres"])
        if _same_cells(old, fresh.reset_index(drop=True)):
            write_grid(path, old, gpd.read_file(path, layer="squares"), meta)
            log.info("%s had no grid signature; cells equal the current AOI and settings, signature added", path)
            return
    raise GridMismatchError(
        f"the grid file {path} was built from another AOI or other grid settings "
        f"(stored: cell_acres={stored.get('cell_acres', 'unknown')}, aoi={stored.get('aoi_path', 'unknown')}; "
        f"now: cell_acres={meta['cell_acres']}, aoi={meta['aoi_path']}). The AOI file content or "
        f"grid.cell_acres changed for job '{cfg['aoi']['name']}'. Nothing was changed or deleted. Restore the "
        f"original AOI / settings, or give the new AOI its own aoi.name (new job folder).")


def read_cells(cfg: dict) -> gpd.GeoDataFrame:
    """The ``cells`` layer: built first when missing, else checked against the current AOI and settings."""
    path = grid_path(cfg)
    if path.exists():
        verify_grid(cfg)
    else:
        build_grid(cfg)
    return gpd.read_file(path, layer="cells")


def cell_geometry_4326(geom: BaseGeometry, crs) -> BaseGeometry:
    """Cell geometry with its vertices in EPSG:4326 (no densification)."""
    return gpd.GeoSeries([geom], crs=crs).to_crs(4326).iloc[0]
