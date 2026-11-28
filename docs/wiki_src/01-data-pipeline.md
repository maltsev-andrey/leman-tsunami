# 01 · Data pipeline

Phase 1: download the swisstopo source data and build the computational DEM.

## Sources

| Dataset | What | Format as delivered |
|---|---|---|
| swissBATHY3D, Lac Leman | lake bathymetry, 2 m, EPSG:2056 (LV95), vertical datum LN02, absolute elevations in m a.s.l. | one zip (409 MB) with 693 one-km ESRI ASCII Grid tiles; French part covered only below ~5 m depth (nodata holes nearshore) |
| swissALTI3D | terrain, 2 m, 1 km GeoTIFF (COG) tiles | STAC query by bbox returned 3455 items: 1953 unique tiles plus 1502 older-survey duplicates (year is part of the item id) |

Both are served through the STAC API at `data.geo.admin.ch` (collections
`ch.swisstopo.swissbathy3d`, `ch.swisstopo.swissalti3d`). swissALTI3D covers
Swiss territory only: there is no French onshore terrain in the source data.

## Environment

```bash
# srv-tesla-bme
python3.11 -m venv ~/leman-tsunami
source ~/leman-tsunami/bin/activate
pip install requests rasterio numpy matplotlib

mkdir -p /nfs/shared/projects/leman-tsunami/{data/raw,src/py,src/cuda,scenarios,results,docs}
```

rasterio wheels bundle GDAL; no system GDAL is needed on RHEL 9.5.

## Step 1: download (fetch_dem.py)

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/data
python fetch_dem.py
```

Idempotent: re-running skips files already on disk. Expect ~30-60 min
(bathy zip + ~2000 alti tiles, 4-6 GB total under `data/raw/`).

{{CODE:data/fetch_dem.py}}

## Step 2: build the DEM (build_dem.py)

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/data
python build_dem.py
```

Pipeline: mosaic bathy and alti separately onto the target grids (area
average, one pass over all tiles, latest survey year wins among alti
duplicates) -> combine with bathy priority (alti over water shows the flat
lake surface and must not win) -> fill the French nearshore nodata strip by
iterative neighbour averaging capped at 60 cells -> everything still unknown
(French inland) becomes a 450 m wall.

{{CODE:data/build_dem.py}}

## Outputs and verification (actual run, 2026-11-22)

| Check | 50 m grid | 20 m grid | Reference |
|---|---|---|---|
| Grid size | 1280 x 760 | 3200 x 1900 | |
| Bathy value range | 62.3 .. 372.0 | 62.2 .. 372.0 | absolute elevation, LN02 |
| Lake area (z < 372) | 605 km2 | 585 km2 | ~580 km2 |
| Max depth | 310 m | 310 m | ~310 m |
| Gap-filled cells | 118332 | 387765 | French <5 m strip |
| Wall cells (450 m) | 250864 | 1922571 | French inland only |

Per resolution the builder writes `dem_<res>m.npz` (z + src_mask + meta),
`dem_<res>m.tif` (QC in QGIS), `dem_<res>m.bin` + `dem_<res>m.json`
(row-major float32 little-endian, row 0 = north; input format of the CUDA
solver), plus `dem_quicklook.png`.

Image: `dem_quicklook.png` (upload via editor) - top: DEM with lake basin;
bottom: data source per cell (bathy / alti / gap-filled / wall).

## Gotchas learned here

- swissBATHY3D is NOT one grid: 693 ASCII tiles, some with partial extents
  and non-km origins. The mosaic must handle arbitrary tile bounds.
- Multiple survey years per alti tile: deduplicate by tile coordinate,
  latest year wins, or shorelines get mixed vintages.
- Bathy values are absolute elevations (LN02), not depths. The builder
  auto-detects and normalizes; verify `raw value range` in the log.
- Lake level for initial conditions: eta0 = 372.0 m a.s.l.
- matplotlib must be in the venv (quicklook step).
- French onshore terrain does not exist in swissALTI3D: run-up on the
  French shore is a documented v1 limitation (wall at 450 m); candidate
  fix for later: Copernicus GLO-30.
