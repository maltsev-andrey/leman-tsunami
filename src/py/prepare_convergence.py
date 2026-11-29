#!/usr/bin/env python3
"""leman-tsunami: pack the three grid-convergence runs (100 / 50 / 20 m).

Canonical Tauredunum scenario on all three grids, identical machinery:
frames OFF, solver gauges at TWO depths per station:
  <name>       8 m isobath  - shore convention, comparable to Kremer et al.
  <name>_d30   30 m isobath - never dries during drawdown, so crest-to-trough
                              there is a clean convergence metric (the 8 m
                              cells dry out: trough = local bed, not the wave)

Then run each with swe_cuda; analyze with convergence_report.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
PROJ = Path("/nfs/shared/projects/leman-tsunami")

# (label, dem npz, coarsen, run dir)
CASES = [
    ("100m", PROJ / "data/dem/dem_50m.npz", 2, PROJ / "runs/conv_100m"),
    ("50m",  PROJ / "data/dem/dem_50m.npz", 1, PROJ / "runs/conv_50m"),
    ("20m",  PROJ / "data/dem/dem_20m.npz", 1, PROJ / "runs/conv_20m"),
]

T_END = 5400.0
FRAME_DT = 0.0           # no frames: metrics come from gauges
SAMPLE_DT = 5.0

SRC_CENTER = (2557500.0, 1140500.0)
SRC_AZIMUTH_DEG = 290.0
SRC_OFFSET = 2500.0
SRC_SIGMA = 1500.0
SRC_AMP = 30.0
FRICTION_N = 0.03

GAUGES = {
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
DEPTHS = {"": 8.0, "_d30": 30.0}   # suffix -> min resting depth, m
# --------------------------------------------------------------------------


def snap(h0, meta, res, gE, gN, min_depth):
    ny, nx = h0.shape
    c0 = int((gE - meta["x0"]) / res)
    r0 = int((meta["y1"] - gN) / res)
    for rad in range(0, 600):
        r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
        c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
        ok = h0[r1:r2, c1:c2] >= min_depth
        if ok.any():
            rr, cc = np.nonzero(ok)
            k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
            return int(rr[k] + r1), int(cc[k] + c1)
    return None


def main():
    dem_cache = {}
    for label, dem_npz, coarsen, run_dir in CASES:
        if dem_npz not in dem_cache:
            d = np.load(dem_npz)
            dem_cache[dem_npz] = (json.loads(str(d["meta"])),
                                  d["z"].astype(np.float64))
        meta, z0 = dem_cache[dem_npz]
        z = z0
        res = float(meta["dx"])
        if coarsen > 1:
            ny = z.shape[0] // coarsen * coarsen
            nx = z.shape[1] // coarsen * coarsen
            z = z[:ny, :nx].reshape(ny // coarsen, coarsen,
                                    nx // coarsen, coarsen).mean(axis=(1, 3))
            res *= coarsen
        ny, nx = z.shape
        lake_level = float(meta["lake_level"])
        print(f"\n[{label}] {nx} x {ny} cells at {res:g} m -> {run_dir.name}")

        wet0 = z < lake_level
        ii, jj = np.indices(z.shape, dtype=np.float64)
        E = meta["x0"] + (jj + 0.5) * res
        N = meta["y1"] - (ii + 0.5) * res
        az = np.deg2rad(SRC_AZIMUTH_DEG)
        hx = SRC_CENTER[0] + SRC_OFFSET * np.sin(az)
        hy = SRC_CENTER[1] + SRC_OFFSET * np.cos(az)
        pert = SRC_AMP * (
            np.exp(-((E - hx) ** 2 + (N - hy) ** 2) / SRC_SIGMA ** 2)
            - np.exp(-((E - SRC_CENTER[0]) ** 2 + (N - SRC_CENTER[1]) ** 2)
                     / SRC_SIGMA ** 2))
        pert = np.where(wet0, pert, 0.0)
        print(f"[src] volume: +{pert[pert > 0].sum() * res * res / 1e6:.0f}"
              f" / -{-pert[pert < 0].sum() * res * res / 1e6:.0f} Mm3")
        # NEVER bake raw z into w0 (phantom-puddle lesson)
        w0 = np.where(wet0, lake_level + pert, lake_level)

        run_dir.mkdir(parents=True, exist_ok=True)
        z.astype("<f8").tofile(run_dir / "B.bin")
        w0.astype("<f8").tofile(run_dir / "w0.bin")
        (run_dir / "params.txt").write_text(
            f"nx={nx}\nny={ny}\ndx={res}\ndy={res}\nt_end={T_END}\n"
            f"frame_dt={FRAME_DT}\nsample_dt={SAMPLE_DT}\n"
            f"friction={FRICTION_N}\n")
        (run_dir / "grid.json").write_text(json.dumps(
            dict(nx=nx, ny=ny, dx=res, x0=meta["x0"], y0=meta["y0"],
                 x1=meta["x1"], y1=meta["y1"], lake_level=lake_level),
            indent=2))

        h0 = np.maximum(lake_level - z, 0.0)
        lines = []
        for name, (gE, gN) in GAUGES.items():
            for suffix, min_depth in DEPTHS.items():
                best = snap(h0, meta, res, gE, gN, min_depth)
                if best is None:
                    sys.exit(f"[gauge] {name}{suffix}: no cell >= "
                             f"{min_depth} m found")
                print(f"[gauge] {name}{suffix}: cell {best}, "
                      f"depth {h0[best]:.1f} m")
                lines.append(f"{name}{suffix} {best[0]} {best[1]}")
        (run_dir / "gauges.txt").write_text("\n".join(lines) + "\n")
    print("\n[out] three run directories ready; run each with swe_cuda")


if __name__ == "__main__":
    main()
