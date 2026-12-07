# Legacy notebooks

The original notebook version of the pipeline, kept for reference only. Outputs are stripped and all
names, paths and credentials are replaced by placeholders such as `<AOI_NAME>` or `<GCS_BUCKET>`, so
these notebooks do not run as they are.

| Notebook | What it does |
|---|---|
| `export_ndvi_stack_gee.ipynb` | First acquisition version: grid the AOI, export a 5-day NDVI stack per grid cell from Earth Engine |
| `export_phenology_gee.ipynb` | Later acquisition version: per grid cell, export max / min / std historical NDVI and current NDVI |
| `classification_v1.3_a.ipynb`, `classification_v1.3_b.ipynb` | Classification with three polygon elimination passes |
| `classification_4class_v1.ipynb` | Four-class variant without current NDVI |
| `classification_v1.6.ipynb` | Latest logic: classification, mosaic, raster sieve chain, vectorise, final clip. Baseline of the package |
| `current_ndvi_mosaic.ipynb` | Side tool: mosaic of the current NDVI rasters |
