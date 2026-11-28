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

**`data/fetch_dem.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 1: fetch source DEM data.

Downloads:
  1. swissBATHY3D bathymetry of Lac Leman (one ESRI ASCII Grid, 2 m, EPSG:2056, LN02)
  2. swissALTI3D 2 m terrain tiles (1 km tiles) in a bbox around the lake,
     needed later for shoreline run-up (wetting/drying onto land)

Data: Federal Office of Topography swisstopo, terms of use require attribution.

Idempotent: already-downloaded files are skipped, safe to re-run after a failure.
"""

import sys
import time
import zipfile
from pathlib import Path

import requests

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DATA_DIR = Path("/nfs/shared/projects/leman-tsunami/data/raw")

STAC_API = "https://data.geo.admin.ch/api/stac/v0.9"

BATHY_URL = ("https://data.geo.admin.ch/ch.swisstopo.swissbathy3d/"
             "swissbathy3d_lacleman/swissbathy3d_lacleman_2056_5728.esriasciigrid.zip")

ALTI_COLLECTION = "ch.swisstopo.swissalti3d"
# lon_min, lat_min, lon_max, lat_max (WGS84): Lac Leman + ~1-2 km buffer
ALTI_BBOX = (6.13, 46.19, 6.95, 46.58)
ALTI_RES_TAG = "_2_2056"          # keep only 2 m tiles in EPSG:2056
SKIP_ALTI = False                 # True = bathymetry only

TIMEOUT = 60
RETRIES = 3
# --------------------------------------------------------------------------


def download(url: str, dest: Path) -> bool:
    """Stream url to dest. Returns True if downloaded, False if skipped."""
    if dest.exists() and dest.stat().st_size > 0:
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=TIMEOUT) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.rename(dest)
            return True
        except Exception as e:
            print(f"  attempt {attempt}/{RETRIES} failed: {e}", file=sys.stderr)
            time.sleep(5 * attempt)
    raise RuntimeError(f"giving up on {url}")


def fetch_bathy() -> Path:
    bathy_dir = DATA_DIR / "bathy"
    bathy_dir.mkdir(parents=True, exist_ok=True)
    dest = bathy_dir / BATHY_URL.rsplit("/", 1)[-1]
    print(f"[bathy] {dest.name}")
    if download(BATHY_URL, dest):
        print(f"[bathy] downloaded {dest.stat().st_size / 1e6:.0f} MB")
    else:
        print("[bathy] already present, skipped")

    # unpack
    with zipfile.ZipFile(dest) as z:
        members = z.namelist()
        missing = [m for m in members if not (bathy_dir / m).exists()]
        if missing:
            z.extractall(bathy_dir, members=missing)
            print(f"[bathy] extracted: {', '.join(missing)}")
    asc = sorted(bathy_dir.glob("*.asc")) + sorted(bathy_dir.glob("*.txt"))
    print(f"[bathy] grid file(s): {[p.name for p in asc]}")
    return bathy_dir


def stac_items(collection: str, bbox) -> list:
    """All STAC items of a collection intersecting bbox (follows pagination)."""
    items = []
    url = f"{STAC_API}/collections/{collection}/items"
    params = {"bbox": ",".join(map(str, bbox)), "limit": 100}
    while url:
        r = requests.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        items.extend(data.get("features", []))
        url = next((l["href"] for l in data.get("links", []) if l.get("rel") == "next"), None)
        params = None  # next-href already carries the query
    return items


def fetch_alti():
    alti_dir = DATA_DIR / "alti3d"
    alti_dir.mkdir(parents=True, exist_ok=True)
    print(f"[alti] querying STAC, bbox={ALTI_BBOX}")
    items = stac_items(ALTI_COLLECTION, ALTI_BBOX)
    print(f"[alti] {len(items)} tiles in bbox")

    n_new, n_skip = 0, 0
    for i, item in enumerate(items, 1):
        assets = item.get("assets", {})
        tifs = [a for k, a in assets.items() if ALTI_RES_TAG in k and k.endswith(".tif")]
        if not tifs:
            continue
        href = tifs[0]["href"]
        dest = alti_dir / href.rsplit("/", 1)[-1]
        if download(href, dest):
            n_new += 1
        else:
            n_skip += 1
        if i % 100 == 0:
            print(f"[alti] {i}/{len(items)} processed ({n_new} new, {n_skip} skipped)")
    print(f"[alti] done: {n_new} downloaded, {n_skip} already present")


def verify_bathy(bathy_dir: Path):
    """Print grid geometry; needs rasterio (header read only, cheap)."""
    try:
        import rasterio
    except ImportError:
        print("[verify] rasterio not installed, skipping grid check")
        return
    grids = sorted(bathy_dir.glob("*.asc")) + sorted(bathy_dir.glob("*.txt"))
    for g in grids:
        with rasterio.open(g) as src:
            print(f"[verify] {g.name}: {src.width} x {src.height} cells, "
                  f"res={src.res}, nodata={src.nodata}")
            print(f"[verify] extent LV95: {src.bounds}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bathy_dir = fetch_bathy()
    verify_bathy(bathy_dir)
    if not SKIP_ALTI:
        fetch_alti()
    print("[done]")


if __name__ == "__main__":
    main()
```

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

**`data/build_dem.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 1: build the computational DEM from raw swisstopo data.

Input (produced by fetch_dem.py):
  raw/bathy/*.asc     swissBATHY3D 1 km tiles, 2 m, EPSG:2056, LN02, nodata -9999
  raw/alti3d/*.tif    swissALTI3D 1 km tiles, 2 m, EPSG:2056 (several survey
                      years may exist per tile -> latest year wins)

Output (per working resolution):
  dem/dem_<res>m.npz  z (float32, row 0 = north), x0, y0, dx, lake_level, masks
  dem/dem_<res>m.tif  same grid as GeoTIFF (QC in QGIS)
  dem/dem_<res>m.bin  raw little-endian float32, row-major, row 0 = north
  dem/dem_<res>m.json header for the CUDA solver
  dem/dem_quicklook.png  visual QC (finest resolution)

Pipeline:
  1. mosaic bathy and alti separately onto the target grid (area average)
  2. combine: bathy wins where present (alti over water is lake surface),
     alti fills the land
  3. fill remaining gaps near the data edge by iterative neighbour averaging
     (French < 5 m strip has no bathy data), capped at FILL_MAX_ITERS cells
  4. anything still unknown (French inland, no swissALTI3D there) -> ELEV_WALL

Data: Federal Office of Topography swisstopo.
"""

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
RAW_DIR = Path("/nfs/shared/projects/leman-tsunami/data/raw")
OUT_DIR = Path("/nfs/shared/projects/leman-tsunami/data/dem")

# LV95 domain: bathy extent + ~1.5 km onshore margin for run-up
X0, Y0 = 2498000.0, 1116000.0          # lower-left
X1, Y1 = 2562000.0, 1154000.0          # upper-right

RESOLUTIONS = [50.0, 20.0]             # m; last one is used for the quicklook

LAKE_LEVEL = 372.0                     # m a.s.l., mean level of Lac Leman
BATHY_MODE = "auto"                    # auto | absolute | depth
FILL_MAX_ITERS = 60                    # gap-fill reach in cells (60 * 20 m = 1.2 km)
ELEV_WALL = 450.0                      # unknown terrain (French inland) -> wall

CRS_LV95 = CRS.from_epsg(2056)
# --------------------------------------------------------------------------


class Grid:
    def __init__(self, res):
        self.res = res
        self.nx = int(round((X1 - X0) / res))
        self.ny = int(round((Y1 - Y0) / res))
        self.transform = Affine(res, 0.0, X0, 0.0, -res, Y1)  # row 0 = north
        self.bathy = np.full((self.ny, self.nx), np.nan, np.float32)
        self.alti = np.full((self.ny, self.nx), np.nan, np.float32)


def mosaic_tile(src, target, grid):
    """Reproject one tile onto its window of the global grid (area average)."""
    b = src.bounds
    c0 = max(0, int(np.floor((b.left - X0) / grid.res)))
    c1 = min(grid.nx, int(np.ceil((b.right - X0) / grid.res)))
    r0 = max(0, int(np.floor((Y1 - b.top) / grid.res)))
    r1 = min(grid.ny, int(np.ceil((Y1 - b.bottom) / grid.res)))
    if c0 >= c1 or r0 >= r1:
        return
    dest = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
    dst_transform = Affine(grid.res, 0.0, X0 + c0 * grid.res,
                           0.0, -grid.res, Y1 - r0 * grid.res)
    reproject(
        source=rasterio.band(src, 1),
        destination=dest,
        src_transform=src.transform,
        src_crs=src.crs or CRS_LV95,        # .asc has no CRS info
        src_nodata=src.nodata if src.nodata is not None else -9999.0,
        dst_transform=dst_transform,
        dst_crs=CRS_LV95,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    sub = target[r0:r1, c0:c1]
    m_new = np.isfinite(dest)
    m_old = np.isfinite(sub)
    only_new = m_new & ~m_old
    both = m_new & m_old
    sub[only_new] = dest[only_new]
    sub[both] = 0.5 * (sub[both] + dest[both])  # tile seams: average


def latest_alti_tiles(alti_dir):
    """One file per 1 km tile: the latest survey year wins."""
    pat = re.compile(r"swissalti3d_(\d{4})_(\d+)-(\d+)_")
    best = {}
    for p in sorted(alti_dir.glob("*.tif")):
        m = pat.search(p.name)
        if not m:
            continue
        year, e, n = int(m.group(1)), m.group(2), m.group(3)
        if (e, n) not in best or year > best[(e, n)][0]:
            best[(e, n)] = (year, p)
    dupes = len(list(alti_dir.glob("*.tif"))) - len(best)
    print(f"[alti] {len(best)} unique tiles ({dupes} older duplicates ignored)")
    return [p for _, p in best.values()]


def normalize_bathy(z):
    """Return bathy as absolute elevation (m a.s.l., LN02)."""
    v = z[np.isfinite(z)]
    if v.size == 0:
        sys.exit("[bathy] no valid cells in domain, aborting")
    print(f"[bathy] raw value range: min={v.min():.1f} max={v.max():.1f} "
          f"median={np.median(v):.1f}")
    mode = BATHY_MODE
    if mode == "auto":
        if np.median(v) < 0:
            mode = "depth_negative"
        elif v.max() < 350.0:
            mode = "depth_positive"
        else:
            mode = "absolute"
    if mode == "absolute":
        print("[bathy] interpreted as absolute elevation (LN02)")
        return z
    if mode == "depth_negative":
        print("[bathy] interpreted as negative depth -> lake_level + z")
        return LAKE_LEVEL + z
    print("[bathy] interpreted as positive depth -> lake_level - z")
    return LAKE_LEVEL - z


def fill_gaps(z, max_iters):
    """Iterative 4-neighbour averaging into NaN cells, capped reach."""
    z = z.copy()
    filled = np.zeros(z.shape, bool)
    for _ in range(max_iters):
        nanm = np.isnan(z)
        if not nanm.any():
            break
        zp = np.pad(z, 1, constant_values=np.nan)
        stack = np.stack([zp[:-2, 1:-1], zp[2:, 1:-1],
                          zp[1:-1, :-2], zp[1:-1, 2:]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            neigh = np.nanmean(stack, axis=0)
        target = nanm & np.isfinite(neigh)
        if not target.any():
            break
        z[target] = neigh[target].astype(np.float32)
        filled |= target
    return z, filled


def write_outputs(grid, z, src_mask, out_dir):
    """src_mask codes: 0 bathy, 1 alti, 2 gap-filled, 3 wall."""
    res_tag = f"{grid.res:g}m"
    meta = dict(nx=grid.nx, ny=grid.ny, dx=grid.res,
                x0=X0, y0=Y0, x1=X1, y1=Y1,
                crs="EPSG:2056", vertical_datum="LN02",
                lake_level=LAKE_LEVEL, elev_wall=ELEV_WALL,
                layout="row-major float32 little-endian, row 0 = north",
                source="swisstopo swissBATHY3D + swissALTI3D")

    np.savez_compressed(out_dir / f"dem_{res_tag}.npz",
                        z=z, src_mask=src_mask.astype(np.uint8),
                        meta=json.dumps(meta))
    z.astype("<f4").tofile(out_dir / f"dem_{res_tag}.bin")
    (out_dir / f"dem_{res_tag}.json").write_text(json.dumps(meta, indent=2))

    with rasterio.open(out_dir / f"dem_{res_tag}.tif", "w", driver="GTiff",
                       width=grid.nx, height=grid.ny, count=1,
                       dtype="float32", crs=CRS_LV95,
                       transform=grid.transform, compress="lzw") as dst:
        dst.write(z, 1)
    print(f"[out] dem_{res_tag}: {grid.nx} x {grid.ny} cells "
          f"({grid.nx * grid.ny / 1e6:.1f} M)")


def quicklook(grid, z, src_mask, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, TwoSlopeNorm

    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    extent = (X0 / 1000, X1 / 1000, Y0 / 1000, Y1 / 1000)

    norm = TwoSlopeNorm(vmin=float(np.nanmin(z)), vcenter=LAKE_LEVEL,
                        vmax=float(np.nanmax(z)))
    im = axes[0].imshow(z, cmap="terrain", norm=norm, extent=extent)
    axes[0].set_title("DEM, m a.s.l. (LN02); lake level %.1f m" % LAKE_LEVEL)
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    cmap = ListedColormap(["#1f77b4", "#8c8c5a", "#ff7f0e", "#d62728"])
    im2 = axes[1].imshow(src_mask, cmap=cmap, vmin=-0.5, vmax=3.5,
                         extent=extent, interpolation="nearest")
    cb = fig.colorbar(im2, ax=axes[1], ticks=[0, 1, 2, 3], shrink=0.8)
    cb.ax.set_yticklabels(["bathy", "alti", "gap-filled", "wall"])
    axes[1].set_title("Data source per cell")
    for ax in axes:
        ax.set_xlabel("LV95 E, km")
        ax.set_ylabel("LV95 N, km")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"[out] {out_png}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bathy_files = sorted((RAW_DIR / "bathy").glob("*.asc"))
    alti_files = latest_alti_tiles(RAW_DIR / "alti3d")
    if not bathy_files:
        sys.exit("[bathy] no .asc tiles found, run fetch_dem.py first")
    print(f"[bathy] {len(bathy_files)} tiles")

    grids = [Grid(r) for r in RESOLUTIONS]

    for i, p in enumerate(bathy_files, 1):
        with rasterio.open(p) as src:
            for g in grids:
                mosaic_tile(src, g.bathy, g)
        if i % 100 == 0:
            print(f"[bathy] {i}/{len(bathy_files)} mosaicked")
    for i, p in enumerate(alti_files, 1):
        with rasterio.open(p) as src:
            for g in grids:
                mosaic_tile(src, g.alti, g)
        if i % 500 == 0:
            print(f"[alti] {i}/{len(alti_files)} mosaicked")

    for g in grids:
        print(f"--- resolution {g.res:g} m ---")
        g.bathy = normalize_bathy(g.bathy)

        m_bathy = np.isfinite(g.bathy)
        m_alti = np.isfinite(g.alti)
        z = np.where(m_bathy, g.bathy, g.alti).astype(np.float32)
        src_mask = np.full(z.shape, 3, np.uint8)       # 3 = unknown/wall
        src_mask[m_alti & ~m_bathy] = 1
        src_mask[m_bathy] = 0

        n_gap_before = int(np.isnan(z).sum())
        z, filled = fill_gaps(z, FILL_MAX_ITERS)
        src_mask[filled] = 2
        n_wall = int(np.isnan(z).sum())
        z[np.isnan(z)] = ELEV_WALL

        wet = z < LAKE_LEVEL
        area_km2 = wet.sum() * g.res * g.res / 1e6
        print(f"[check] lake cells (z < {LAKE_LEVEL}): {wet.sum()} "
              f"-> area {area_km2:.0f} km2 (reference: Leman ~580 km2)")
        print(f"[check] deepest point: {np.nanmin(z):.1f} m a.s.l. "
              f"-> max depth {LAKE_LEVEL - np.nanmin(z):.0f} m (reference: ~310 m)")
        print(f"[check] gaps: {n_gap_before} nan before fill, "
              f"{int(filled.sum())} filled, {n_wall} set to wall {ELEV_WALL} m")

        write_outputs(g, z, src_mask, OUT_DIR)
        if g.res == min(RESOLUTIONS):
            quicklook(g, z, src_mask, OUT_DIR / "dem_quicklook.png")
    print("[done]")


if __name__ == "__main__":
    main()
```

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
