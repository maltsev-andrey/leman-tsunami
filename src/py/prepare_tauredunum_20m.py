#!/usr/bin/env python3
"""leman-tsunami: grid-convergence run, canonical Tauredunum scenario at 20 m.

Third point of the convergence study (100 m / 50 m / 20 m). Differences vs
the production 50 m run:
  - dem_20m.npz, COARSEN=1  -> 3200 x 1900 cells
  - frames OFF (frame_dt=0): metrics come from solver gauges, not frames
  - gauges snapped to the 8 m isobath (GAUGE_MIN_DEPTH=8), identical to the
    calibration-scan convention, so the series is directly comparable to
    crest_structure.py inputs

Then:  ./swe_cuda <run_dir>   (expect ~37k steps, ~20 min on the P100)
"""

import json
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DEM_NPZ = Path("/nfs/shared/projects/leman-tsunami/data/dem/dem_20m.npz")
RUN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/tauredunum_20m")

COARSEN = 1              # native 20 m grid
T_END = 5400.0           # 90 min: lets the wave reach Geneva
FRAME_DT = 0.0           # frames OFF (would be ~33 GB at 20 m)
SAMPLE_DT = 5.0          # s gauge sampling

SRC_CENTER = (2557500.0, 1140500.0)
SRC_AZIMUTH_DEG = 290.0
SRC_OFFSET = 2500.0
SRC_SIGMA = 1500.0
SRC_AMP = 30.0           # canonical Tauredunum scenario
FRICTION_N = 0.03        # Manning bottom friction (0 = off)

GAUGES = {
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
GAUGE_MIN_DEPTH = 8.0
# --------------------------------------------------------------------------


def main():
    d = np.load(DEM_NPZ)
    meta = json.loads(str(d["meta"]))
    z = d["z"].astype(np.float64)
    res = float(meta["dx"])
    if COARSEN > 1:
        ny = z.shape[0] // COARSEN * COARSEN
        nx = z.shape[1] // COARSEN * COARSEN
        z = z[:ny, :nx].reshape(ny // COARSEN, COARSEN,
                                nx // COARSEN, COARSEN).mean(axis=(1, 3))
        res *= COARSEN
    ny, nx = z.shape
    lake_level = float(meta["lake_level"])
    print(f"[dem] {nx} x {ny} cells at {res:g} m")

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
    print(f"[src] displaced volume: +{pert[pert > 0].sum() * res * res / 1e6:.0f}"
          f" / -{-pert[pert < 0].sum() * res * res / 1e6:.0f} Mm3")
    # NOTE: do NOT bake raw z into w0 (np.maximum(w0, z) was a bug): the
    # solver floors w to its own corner-averaged Bc, and wherever raw z sits
    # above Bc that would create phantom puddles on every mountain slope,
    # whose draining films drive amax to ~1e5 and collapse dt. Land cells
    # get w0 = lake_level and are floored to Bc (exactly dry) by the solver.
    w0 = np.where(wet0, lake_level + pert, lake_level)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    z.astype("<f8").tofile(RUN_DIR / "B.bin")
    w0.astype("<f8").tofile(RUN_DIR / "w0.bin")
    (RUN_DIR / "params.txt").write_text(
        f"nx={nx}\nny={ny}\ndx={res}\ndy={res}\nt_end={T_END}\n"
        f"frame_dt={FRAME_DT}\nsample_dt={SAMPLE_DT}\n"
        f"friction={FRICTION_N}\n")
    # grid metadata for the rendering stage (not read by the solver)
    (RUN_DIR / "grid.json").write_text(json.dumps(
        dict(nx=nx, ny=ny, dx=res, x0=meta["x0"], y0=meta["y0"],
             x1=meta["x1"], y1=meta["y1"], lake_level=lake_level), indent=2))

    h0 = np.maximum(lake_level - z, 0.0)
    lines = []
    for name, (gE, gN) in GAUGES.items():
        c0 = int((gE - meta["x0"]) / res)
        r0 = int((meta["y1"] - gN) / res)
        best = None
        for rad in range(0, 400):
            r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
            c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
            sub = h0[r1:r2, c1:c2]
            ok = sub >= GAUGE_MIN_DEPTH
            if ok.any():
                rr, cc = np.nonzero(ok)
                k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
                best = (int(rr[k] + r1), int(cc[k] + c1))
                break
        if best is None:
            sys.exit(f"[gauge] {name}: no wet cell found")
        print(f"[gauge] {name}: cell {best}, depth {h0[best]:.1f} m")
        lines.append(f"{name} {best[0]} {best[1]}")
    (RUN_DIR / "gauges.txt").write_text("\n".join(lines) + "\n")
    print(f"[out] run directory ready: {RUN_DIR}")


if __name__ == "__main__":
    main()
