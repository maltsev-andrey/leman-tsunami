#!/usr/bin/env python3
"""leman-tsunami, Phase 4: extract gauge series from saved frames.

Reads frames/*.f32 of a finished run and samples the surface at given LV95
positions, snapped to the nearest cell whose RESTING depth is at least
MIN_DEPTH. Lets us evaluate a finished run at calibration-compatible
gauge locations (e.g. the 8 m isobath) regardless of where the run's own
gauges sat. Temporal resolution = frame_dt (10 s), adequate for crest and
trough of a multi-minute wave.
"""

import csv
import json
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
RUN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/tauredunum_50m")
MIN_DEPTH = 8.0            # m, same as the calibration scan gauges
GAUGES = {                 # LV95, identical to scan_source.py
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
# --------------------------------------------------------------------------


def main():
    grid = json.loads((RUN_DIR / "grid.json").read_text())
    nx, ny, res = grid["nx"], grid["ny"], grid["dx"]
    lake_level = grid["lake_level"]
    B = np.fromfile(RUN_DIR / "B.bin", "<f8").reshape(ny, nx)
    h0 = np.maximum(lake_level - B, 0.0)

    cells = {}
    for name, (gE, gN) in GAUGES.items():
        c0 = int((gE - grid["x0"]) / res)
        r0 = int((grid["y1"] - gN) / res)
        best = None
        for rad in range(0, 400):
            r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
            c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
            ok = h0[r1:r2, c1:c2] >= MIN_DEPTH
            if ok.any():
                rr, cc = np.nonzero(ok)
                k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
                best = (int(rr[k] + r1), int(cc[k] + c1))
                break
        cells[name] = best
        print(f"[gauge] {name}: cell {best}, resting depth {h0[best]:.1f} m")

    frames = []
    with open(RUN_DIR / "frames" / "index.csv") as f:
        for row in csv.DictReader(f):
            frames.append((int(row["frame"]), float(row["t_s"])))
    t = np.array([fr[1] for fr in frames])
    series = {n: np.empty(len(frames)) for n in GAUGES}
    for k, (fno, _) in enumerate(frames):
        w = np.fromfile(RUN_DIR / "frames" / f"w_{fno:05d}.f32",
                        "<f4").reshape(ny, nx)
        for n, rc in cells.items():
            series[n][k] = w[rc] - lake_level

    print(f"\n[frames] {len(frames)} frames, t = 0 .. {t[-1]:.0f} s")
    print(f"{'gauge':10s} {'crest':>7s} {'trough':>8s} {'height':>7s} "
          f"{'t_crest':>8s} {'t_trough':>9s}")
    for n in GAUGES:
        e = series[n]
        print(f"{n:10s} {e.max():+7.2f} {e.min():+8.2f} "
              f"{e.max() - e.min():7.2f} {t[e.argmax()] / 60:7.1f}m "
              f"{t[e.argmin()] / 60:8.1f}m")

    with open(RUN_DIR / "gauges_8m_isobath.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s"] + list(GAUGES))
        for k in range(len(frames)):
            wr.writerow([f"{t[k]:.1f}"] +
                        [f"{series[n][k]:.4f}" for n in GAUGES])
    print(f"\n[out] {RUN_DIR}/gauges_8m_isobath.csv")


if __name__ == "__main__":
    main()
