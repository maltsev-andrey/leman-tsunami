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
