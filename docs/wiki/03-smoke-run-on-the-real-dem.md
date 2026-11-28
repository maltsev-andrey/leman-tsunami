# 03 · Smoke run on the real DEM

Phase 2.5: the CPU reference solver on the real Lake Geneva DEM with a trial
source at the Rhone delta. Purpose: prove DEM + solver produce a physically
sane wave before investing in the CUDA port. This is NOT the calibrated
science run (Phase 4): trial dipole amplitude, no friction, coarse grid.

## Setup

- grid: dem_50m.npz block-averaged to 200 m (320 x 190 cells)
- initial state: lake at rest at 372.0 m plus a dipole at the delta front:
  depression at LV95 (2557500, 1140500), hump 2.5 km away at azimuth 300,
  sigma 1.5 km, amplitude 5 m, displaced volume +-27 Mm3
- gauges snapped to the nearest cell deeper than 2 m: Lausanne, Evian,
  Thonon, Nyon, Geneva
- 30 min of model time

```bash
# srv-tesla-bme
source ~/leman-tsunami/bin/activate
cd /nfs/shared/projects/leman-tsunami/src/py
python run_phase25_leman.py
```

## Results (actual run, 2026-11-23)

6459 steps, 449 s wall on one CPU core, relative mass drift -3.2e-15.

| Gauge | max eta | min eta | arrival (|eta| > 5 cm) |
|---|---|---|---|
| Lausanne | +1.06 m | -1.39 m | 6.1 min |
| Evian | +0.22 m | -0.29 m | 6.8 min |
| Thonon | +0.24 m | -0.22 m | 10.7 min |
| Nyon | +0.16 m | -0.40 m | 19.0 min |
| Geneva | - | - | beyond 30 min (expected: ~70 min in Kremer et al.) |

Images: `gauges.png`, `snapshots.png` (upload via editor).

Interpretation: arrival ordering follows distance from the delta; amplitude
~1 m at Lausanne from a source several times smaller than the published
collapse volume is the right order of magnitude. The Geneva gauge needs a
longer run (T_END 4800-5400 s) and sits in the narrow Petit Lac, which is
poorly resolved at 200 m.

Known artifacts at 200 m: thin dry ridges on the southern (French)
nearshore shelf, remnants of the gap-filled strip after coarsening; they
disappear on the 20-50 m production grids.

## Code

**`src/py/run_phase25_leman.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 2.5: smoke run of the CPU reference solver on the
real Lake Geneva DEM with a trial Tauredunum-like source at the Rhone delta.

Purpose: verify that DEM + solver produce a physically sane wave before the
CUDA port. NOT the calibrated science run (that is Phase 4):
  - trial dipole source (depression + hump), amplitude/volume uncalibrated
  - no bottom friction
  - coarsened grid for CPU speed

Outputs into RESULTS_DIR:
  gauges.csv, gauges.png         surface elevation time series at cities
  snapshots.png                  wave field at several times
  console summary                arrival times, extremes, mass drift
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from swe_ref import Solver

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DEM_NPZ = Path("/nfs/shared/projects/leman-tsunami/data/dem/dem_50m.npz")
RESULTS_DIR = Path("/nfs/shared/projects/leman-tsunami/results/phase25")

COARSEN = 4              # block-average factor on the 50 m DEM: 4 -> 200 m
                         # (~15 min CPU); 2 -> 100 m (~1.5 h CPU, prettier field)
T_END = 1800.0           # s of model time (30 min)
SAMPLE_DT = 5.0          # s, gauge sampling
SNAP_TIMES = [60, 300, 600, 900, 1200, 1800]   # s, field snapshots

# trial source at the Rhone delta front (LV95), Kremer-style delta collapse:
# a depression on the upper slope and a hump displaced into the deep basin
SRC_CENTER = (2557500.0, 1140500.0)   # E, N of the depression
SRC_AZIMUTH_DEG = 300.0               # direction towards the hump (0=N, 90=E)
SRC_OFFSET = 2500.0                   # m between depression and hump
SRC_SIGMA = 1500.0                    # m, Gaussian radius of each lobe
SRC_AMP = 5.0                         # m, trial amplitude (calibration: Phase 4)

GAUGES = {                            # LV95 E, N (snapped to nearest deep cell)
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
GAUGE_MIN_DEPTH = 2.0                 # m, snap gauges to cells at least this deep
ARRIVAL_THRESH = 0.05                 # m, |eta| defining wave arrival
# --------------------------------------------------------------------------


def load_dem():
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
    print(f"[dem] grid {z.shape[1]} x {z.shape[0]} cells at {res:g} m")
    return z, res, meta


def cell_of(E, N, meta, res):
    col = int((E - meta["x0"]) / res)
    row = int((meta["y1"] - N) / res)
    return row, col


def snap_gauge(name, E, N, h0, meta, res):
    """Nearest cell with resting depth >= GAUGE_MIN_DEPTH."""
    r0, c0 = cell_of(E, N, meta, res)
    ny, nx = h0.shape
    best = None
    for rad in range(0, 100):
        r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
        c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
        sub = h0[r1:r2, c1:c2]
        ok = sub >= GAUGE_MIN_DEPTH
        if ok.any():
            rr, cc = np.nonzero(ok)
            dr, dc = rr + r1 - r0, cc + c1 - c0
            k = np.argmin(dr * dr + dc * dc)
            best = (int(rr[k] + r1), int(cc[k] + c1))
            break
    if best is None:
        sys.exit(f"[gauge] {name}: no wet cell near ({E:.0f},{N:.0f})")
    moved = np.hypot(best[0] - r0, best[1] - c0) * res
    print(f"[gauge] {name}: cell {best}, depth {h0[best]:.1f} m, "
          f"snapped {moved:.0f} m from nominal")
    return best


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z, res, meta = load_dem()
    lake_level = float(meta["lake_level"])

    s = Solver(z, res, res, w0=np.full_like(z, lake_level))
    h0 = s.h.copy()
    wet0 = h0 > 0.0
    print(f"[init] lake cells: {int(wet0.sum())} "
          f"({wet0.sum() * res * res / 1e6:.0f} km2), "
          f"max depth {h0.max():.0f} m")

    # ---- trial source -----------------------------------------------------
    ii, jj = np.indices(z.shape, dtype=np.float64)
    E = meta["x0"] + (jj + 0.5) * res
    N = meta["y1"] - (ii + 0.5) * res
    az = np.deg2rad(SRC_AZIMUTH_DEG)
    hx, hy = SRC_CENTER[0] + SRC_OFFSET * np.sin(az), \
             SRC_CENTER[1] + SRC_OFFSET * np.cos(az)
    r2_dep = (E - SRC_CENTER[0]) ** 2 + (N - SRC_CENTER[1]) ** 2
    r2_hum = (E - hx) ** 2 + (N - hy) ** 2
    pert = SRC_AMP * (np.exp(-r2_hum / SRC_SIGMA ** 2)
                      - np.exp(-r2_dep / SRC_SIGMA ** 2))
    pert = np.where(wet0, pert, 0.0)
    vol_pos = pert[pert > 0].sum() * res * res
    vol_neg = -pert[pert < 0].sum() * res * res
    print(f"[src] displaced volume: +{vol_pos / 1e6:.0f} / -{vol_neg / 1e6:.0f} Mm3")
    s.w = np.maximum(s.w + pert, s.w - s.h)   # never below the bottom
    m0 = s.h.sum()

    # ---- gauges -----------------------------------------------------------
    cells = {n: snap_gauge(n, *EN, h0=h0, meta=meta, res=res)
             for n, EN in GAUGES.items()}
    series = {n: [] for n in GAUGES}
    times = []

    # ---- time loop --------------------------------------------------------
    snaps = []
    snap_left = sorted(SNAP_TIMES)
    next_sample = 0.0
    wall0 = time.time()
    nstep = 0
    while s.t < T_END:
        if s.t >= next_sample:
            times.append(s.t)
            for n, rc in cells.items():
                series[n].append(s.w[rc] - lake_level)
            next_sample += SAMPLE_DT
        if snap_left and s.t >= snap_left[0]:
            snaps.append((s.t, (s.w - lake_level).copy()))
            snap_left.pop(0)
        s.step()
        nstep += 1
        if nstep % 200 == 0:
            print(f"[run] t={s.t:7.1f} s  step {nstep}  "
                  f"({(time.time() - wall0):.0f} s wall)")
    snaps.append((s.t, (s.w - lake_level).copy()))
    drift = (s.h.sum() - m0) / m0
    print(f"[run] done: {nstep} steps, {time.time() - wall0:.0f} s wall, "
          f"mass drift {drift:+.2e}")

    # ---- summary ----------------------------------------------------------
    t_arr = np.array(times)
    print(f"{'gauge':10s} {'max eta':>8s} {'min eta':>8s} {'arrival':>8s}")
    for n in GAUGES:
        eta = np.array(series[n])
        idx = np.nonzero(np.abs(eta) > ARRIVAL_THRESH)[0]
        arr = f"{t_arr[idx[0]] / 60:.1f} min" if idx.size else "-"
        print(f"{n:10s} {eta.max():+7.2f}m {eta.min():+7.2f}m {arr:>8s}")

    # ---- outputs ----------------------------------------------------------
    with open(RESULTS_DIR / "gauges.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s"] + list(GAUGES))
        for k, t in enumerate(times):
            wr.writerow([f"{t:.1f}"] + [f"{series[n][k]:.4f}" for n in GAUGES])

    fig, ax = plt.subplots(figsize=(11, 5))
    for n in GAUGES:
        ax.plot(t_arr / 60, series[n], label=n, lw=1.3)
    ax.set_xlabel("t, min")
    ax.set_ylabel("surface elevation, m")
    ax.set_title(f"Trial source at Rhone delta (A={SRC_AMP} m), {res:g} m grid")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "gauges.png", dpi=150)

    land = ~wet0
    ncol = 3
    nrow = (len(snaps) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.4 * nrow))
    for ax, (t, eta) in zip(np.ravel(axes), snaps):
        field = np.ma.masked_where(land, eta)
        ax.imshow(np.where(land, 0.5, np.nan), cmap="gray", vmin=0, vmax=1,
                  extent=(meta["x0"] / 1e3, meta["x1"] / 1e3,
                          meta["y0"] / 1e3, meta["y1"] / 1e3))
        im = ax.imshow(field, cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                       extent=(meta["x0"] / 1e3, meta["x1"] / 1e3,
                               meta["y0"] / 1e3, meta["y1"] / 1e3))
        ax.set_title(f"t = {t / 60:.0f} min")
    for ax in np.ravel(axes)[len(snaps):]:
        ax.axis("off")
    fig.colorbar(im, ax=np.ravel(axes).tolist(), shrink=0.7,
                 label="surface elevation, m")
    fig.suptitle("Phase 2.5 smoke run: trial Rhone delta source")
    fig.savefig(RESULTS_DIR / "snapshots.png", dpi=150)
    print(f"[out] {RESULTS_DIR}/gauges.png, snapshots.png, gauges.csv")


if __name__ == "__main__":
    main()
```
