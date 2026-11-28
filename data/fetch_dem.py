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
