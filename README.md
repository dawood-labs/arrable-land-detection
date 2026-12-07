# Arable Land Detection

Finds land that has been cropped before but is bare now, from Sentinel-2 satellite images.
The output is a polygon map with five classes and the area of each class in acres.

The pipeline started as a set of notebooks (kept in [`legacy/`](legacy/)). This package runs the same
logic as one command, on any area, and can be stopped and resumed.

## How it works

For every 10 m pixel the pipeline looks at NDVI (a greenness index, from -1 to 1) in two ways:

- **History**: the highest, the lowest and the spread (standard deviation) of NDVI over a long period,
  for example 18 months, after removing clouds and cloud shadows.
- **Now**: NDVI on one recent date.

A short list of rules then gives each pixel a class. The first rule that matches wins.

| Order | Rule | `class_id` | Meaning | `predicted` |
|---|---|---|---|---|
| 1 | never green (max NDVI at or below 0.7) | 1 | Non-agricultural | 4 |
| 2 | green all the time (min NDVI above 0.3) | 3 | Trees / forest | 285 |
| 3 | green and stable (std below 0.10) | 4 | Trees / forest | 285 |
| 4 | green in the past, bare now (current NDVI below 0.275) | 5 | **Arable land (the target)** | 34 |
| 5 | green in the past, green now | 2 | Historical agricultural land | 286 |

All thresholds and the `predicted` codes are config values.

## Pipeline steps

| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `grid` | Splits the area into square cells | `grid/grid_cells.gpkg` |
| 2 | `acquire` | Gets one 4-band raster per cell: max, min, std of historical NDVI and current NDVI | `phenology/grid_<id>.tif` |
| 3 | `classify` | Applies the rules above to every cell, in parallel | `run_<N>/classified/` |
| 4 | `mosaic` | Joins the cells into one raster | `run_<N>/mosaic/..._raw.tif` |
| 5 | `sieve` | Removes tiny specks in three passes (9, 12, 15 pixels) | `run_<N>/mosaic/..._smoothed.tif` |
| 6 | `vectorize` | Turns the raster into polygons | `run_<N>/vector/` |
| 7 | `finalize` | Clips to the area, merges per class, adds `predicted` and `area_ac` | `run_<N>/final/..._final.gpkg` |

`run` does all seven in order.

## Two ways to get the data

The statistics are computed inside Google Earth Engine, so only four small bands per cell travel to
your machine. Both routes build the image with the same function and write the same file.

| `acquisition.route` | How | Good for |
|---|---|---|
| `compute_pixels` | Direct download in parallel tiles (`ee.data.computePixels`) | Small and medium areas: no queue, no bucket |
| `gcs_export` | Batch export to Cloud Storage, then parallel download with checksum check | Very large areas and unattended runs |

Before any Earth Engine request the pipeline looks for a matching file on disk, then in the bucket.
A file is reused only if it was made with exactly the same settings (dates, cloud-mask values, cell
shape), so stale data is never mixed in.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/dawood-labs/arrable-land-detection.git
cd arrable-land-detection
pip install -e ".[test]"
```

You also need a Google Cloud service account with Earth Engine access (and Cloud Storage access for
the `gcs_export` route). Keep the key file outside the repository.

## Run

1. Copy `configs/config.example.yaml` to `configs/local/my_area.yaml` and fill in the area file, the
   dates, the key file and the route. `configs/local/` is git-ignored.
2. Run everything:

```bash
python -m arable_land run --config configs/local/my_area.yaml
```

Or one step at a time:

```bash
python -m arable_land grid      --config configs/local/my_area.yaml
python -m arable_land acquire   --config configs/local/my_area.yaml
python -m arable_land classify  --config configs/local/my_area.yaml
python -m arable_land mosaic    --config configs/local/my_area.yaml
python -m arable_land sieve     --config configs/local/my_area.yaml
python -m arable_land vectorize --config configs/local/my_area.yaml
python -m arable_land finalize  --config configs/local/my_area.yaml
```

A step that already finished with the same inputs and settings is skipped. Each step writes its
time, peak memory and output size to `run_<N>/logs/`.

To classify rasters made by the old notebooks (four single-band files per cell), set
`inputs.source: legacy_manifest` and point `inputs.legacy_manifest` to the manifest CSV.

## Output

`run_<N>/final/<name>_arable_classification_final.gpkg`, one row per class, in the local UTM zone:

| Field | Meaning |
|---|---|
| `class_id` | 1 to 5, see the table above |
| `land_cover` | Class name |
| `predicted` | Standard class code used in deliverables |
| `area_ac` | Area in acres, 3 decimals (1 acre = 4046.8564224 m²) |
| `area_acres` | Area with the factor the notebooks used, kept for comparison with old runs |

## Checked against the notebooks

- **Same input rasters.** On a test area (5 cells), both routes gave identical rasters, and every pixel
  that has data in both the new and the old rasters has the same value (167,058 pixels, 4 bands).
  The only differences are 0 to 10 masked pixels per cell on the area boundary.
- **Same processing.** Run on the old rasters, every step gives the same result as the notebook code:
  0 differing pixels, 0 m² difference in the final polygons.
- **Full size.** On a 723,000-acre area (99 cells) the polygon count (127,168) and the total mapped area
  match the notebook run, and processing took about 4.5 minutes on 15 cores with under 3 GB of memory.
- 83 automated tests, including the notebook logic as a reference (`tests/legacy_oracle.py`).

```bash
python -m pytest -q
```

## Known limits

- The "current" image is not cloud-masked (as in the notebooks). A cloudy current date gives wrong
  results, so pick a clear date.
- A pixel with no current value is labelled class 2, not class 5 (as in the notebooks).
- Historical values near a cell edge depend slightly on the cell size, because of how the cloud mask
  is evaluated per cell. Keep `grid.cell_acres` fixed when comparing runs.
- The sieve step holds the whole mosaic in memory; it stops with a clear message if the machine is
  too small.

## Repository layout

```
src/arable_land/     the package (config, grid, phenology, acquire/, classify, mosaic, sieve, vectorize, finalize, cli)
configs/             example config; your own configs go in configs/local/ (git-ignored)
tests/               automated tests on synthetic data
legacy/              the original notebooks, for reference
```

## License

MIT
