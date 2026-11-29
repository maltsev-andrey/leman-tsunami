# 05 · Calibration and the final run

Phases 4 and 5: find a source that reproduces the published reconstruction,
run it at production resolution, render the video. Status: DONE (2026-11-28).

The validation targets, from Kremer, Simpson and Girardclos (Nature
Geoscience 2012): a wave of about 13 m near the Lausanne shore roughly
15 minutes after the collapse, and about 8 m at Geneva after roughly
70 minutes.

## Source model

The AD 563 collapse is modelled as an instantaneous dipole displacement of
the lake surface at the Rhone delta front: a Gaussian depression (the
collapsed delta material leaving) plus a Gaussian hump offset 2.5 km in the
propagation direction (the displaced water). Free parameters:

| Parameter | Meaning | Scan values |
|---|---|---|
| A | dipole amplitude, m | 10, 20, 30, 40 |
| sigma | Gaussian half-width, m | 1500, 2500 |
| azimuth | direction from depression to hump, deg | 290, 300, 310 |

Center fixed at LV95 (2557500, 1140500), on the delta front where Kremer's
seismic profiles place the collapse scar. 4 x 2 x 3 = 24 cases.

## The scan

`scan_source.py` builds all 24 run directories, runs the CUDA solver on
each (100 m grid, 90 min of lake time, gauges sampled every 5 s, frames
off), and ranks the cases. Idempotent: finished cases are skipped, so an
interrupted scan resumes where it stopped.

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/py
gpu-run.sh scan -- env CUDA_VISIBLE_DEVICES=GPU-c73ac867-1803-892d-13b7-343ee2069a26 \
    ~/leman-tsunami/bin/python scan_source.py
```

The whole 24-case scan is one P100 reservation; per-case runtime on the
100 m grid is tens of seconds, the scan is minutes, not hours.

### Scoring, first pass and the rescore

The first scoring used the FIRST-CREST amplitude (eta of the leading crest
at 60% of peak threshold). Best case by that metric: A=40, sigma=2500,
az=290. Inspection of the gauge series showed the metric was wrong: the
published 13 m / 8 m figures are wave heights in the usual crest-to-trough
convention, and at Lausanne the leading trough (the drawdown before the
crest) carries almost half the signal.

`rescore_scan.py` re-scores the existing gauges.csv files (no GPU needed)
with height = crest - trough per target window. Winner:

| Case | Lausanne height (target 13 m) | Geneva height (target 8 m) |
|---|---|---|
| A=30, sigma=1500, az=290 | 12.9 m | 9.9 m |

Lesson for the wiki: fix the metric convention against the source
publication before scanning, not after. The rescore rescued the scan only
because gauges.csv stores the full series, not a precomputed score.

## Robustness upgrade v1.1

The winner was then re-run at 50 m (COARSEN=1) and the solver got sick:
dt collapsed to milliseconds, 16.2 million steps and 10+ hours of wall time
to reach t=3664 s. The same binary had just passed the bit-identical
verification suite and ran the 100 m case in seconds, so this was physics,
not a bug: thin-film runaway. Cells with h just above the old
H_DRY = 1 mm on steep 50 m shore slopes (and on the artificial French wall
cliffs) get u = q/h velocities of hundreds of m/s; each one drags the
global CFL dt down.

Three fixes, applied identically to swe_ref.py and solver.cu:

| Fix | Implementation |
|---|---|
| Manning bottom friction, n = 0.03 | semi-implicit in stage_clamp: q /= 1 + dt g n^2 u / h^(4/3); unconditionally stable, kills thin-film momentum without touching deep-water dynamics |
| H_DRY: 1 mm -> 5 cm | velocity desingularization and momentum-zeroing threshold; 5 cm is far below any wave of interest and far above numerical films |
| U_MAX = 50 m/s | hard speed cap in desingularization; sqrt(g*310 m) = 55 m/s is the physical ceiling in the lake |

Re-verification after the change, same contract as Phase 3:

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/cuda && make clean && make compare && make
cd ../py && python run_phase2_tests.py     # 4/4 PASS
python compare_vs_ref.py                   # max diff 0.000e+00, all 4 cases
```

Side effect: healthy dt everywhere made every run 60-800x faster in wall
time. The 100 m winner case now finishes in about 6 s, and the 50 m
production run that previously needed 10+ hours without finishing runs in
70 s.

The historical 24-case scan ran before v1.1, without friction. With
friction on, the winner was re-validated at 100 m (`validate_fric.py` +
`rescore_fric.py`, same machinery pointed at one case): Lausanne 12.4 m,
Geneva 6.7 m. The scan_source.py archived below already carries
FRICTION_N = 0.03 (retrofitted after v1.1), so a fresh scan reproduces
the canonical physics directly. Friction costs some amplitude;
the scenario was accepted as canonical rather than re-tuned, because the
50 m grid-convergence check (below) showed the Lausanne number moving back
onto the target.

## Canonical scenario

| Parameter | Value |
|---|---|
| Dipole amplitude A | 30 m |
| sigma | 1500 m |
| Azimuth | 290 deg |
| Center | LV95 (2557500, 1140500), offset 2500 m |
| Manning n | 0.03 |
| Displaced volume | +161 / -157 Mm3 (hump/depression) |
| Kremer's slide estimate | ~250 Mm3 of delta sediment |

The displaced-water volume landing at ~65% of the estimated slide volume is
physically sensible: not all slide volume converts to surface displacement.

## Final 50 m production run

`prepare_tauredunum.py` is `prepare_run.py` with the config block set to
the canonical scenario: RUN_DIR=runs/tauredunum_50m, COARSEN=1 (1280 x 760
cells at 50 m), FRAME_DT=10.0, SRC_AMP=30, SRC_SIGMA=1500,
SRC_AZIMUTH_DEG=290, FRICTION_N=0.03.

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/py
~/leman-tsunami/bin/python prepare_tauredunum.py
gpu-run.sh tauredunum -- env CUDA_VISIBLE_DEVICES=GPU-c73ac867-1803-892d-13b7-343ee2069a26 \
    ../cuda/swe_cuda /nfs/shared/projects/leman-tsunami/runs/tauredunum_50m
```

Result: 14903 steps, 69.6 s wall on the P100, 208.2 Mcell-steps/s fp64,
relative mass drift -8.6e-15 over 90 min of lake time.

## Validation against Kremer et al. and grid convergence

The run's own nearshore gauges (2-3 m resting depth at 50 m resolution)
read LOWER than the calibration gauges: drying clips the trough and
nearshore friction eats amplitude. For a like-for-like comparison,
`gauges_from_frames.py` samples the saved frames at the same LV95
positions snapped to the 8 m isobath, exactly as the calibration scan
gauges were placed.

| Gauge (8 m isobath) | 100 m grid | 50 m grid | Kremer 2012 |
|---|---|---|---|
| Lausanne, height | 12.4 m | 13.0 m | ~13 m |
| Lausanne, first crest | 10.4 min | 15.5 min | ~15 min |
| Geneva, height | 6.7 m | 6.7 m | ~8 m |
| Geneva, first crest | ~50 min | 50.2 min | ~70 min |

This first comparison read as a direct hit: 13.0 m at 15.5 min against the
published ~13 m at ~15 min. The follow-up convergence study (next section)
showed that reading was partly luck: the "first crest" numbers above are
argmax-based and the Lausanne signal has three near-equal crests, so the
reported time flips between grids without any physical change; and the
trough at the 8 m isobath is clipped by drying, so crest-to-trough there
measures the gauge cell's depth as much as the wave. The honest, converged
statement of the comparison is at the end of the next section. The
remaining gauges on the 50 m grid: Evian 4.0 m at 16.5 min, Thonon 3.6 m
at 21.8 min, Nyon 4.6 m at 31.2 min.

### Documented misses and limitations

- All arrival times are systematically EARLY. The wave reaches Lausanne at
  ~7 min (Kremer: ~15 min) and Geneva at ~50 min (Kremer: ~70 min). The
  instantaneous dipole releases all energy at t=0; the real collapse (and
  Kremer's model of it) is a dynamic slide feeding the wave over minutes,
  which delays and reshapes the whole signal. This is one limitation seen
  consistently at both ends of the lake, not two separate misses.
- Geneva height -16% (6.7 vs ~8 m), same root cause: the far end of the
  basin is most sensitive to the slow part of the source signal that an
  instantaneous dipole lacks.
- A single Manning n = 0.03 for the whole lake is a blunt instrument.
- The bathymetry is the modern lake floor; the AD 563 delta front differed
  by definition (the event itself rebuilt it).
- French inland terrain does not exist in swissALTI3D; the shore wall
  there means French run-up is out of scope (documented since Phase 1).

## Grid convergence and metric robustness

Added 2026-11-29. Trigger: the "first crest" time at Lausanne appeared to
move from 10.4 min (100 m) to 15.5 min (50 m) while the height converged.
If real, that would be grid dependence in the physics; it turned out to be
two lessons about metrics, closed with a three-grid study.

### Lesson 1: argmax is a fragile crest metric

`crest_structure.py` overlays the full Lausanne eta(t) from both runs and
detects every crest with one identical procedure
(results/lausanne_crest_structure.png). The signal is multi-crested:
crests at ~7, ~10.5, ~15 and ~18 min on BOTH grids, positions matching
within a fraction of a minute. The three leading crests are nearly equal
(within ~0.3 m), so "time of the global maximum" flips between them from
grid to grid. Metrics that do not flip:

| Metric | 100 m | 50 m | 20 m |
|---|---|---|---|
| t_arrival (first up-crossing of +1 m) | 6.3 min | 6.5 min | 6.6 min |
| t_first (first crest >= 50% of max) | 6.8 min | 7.0 min | 7.1 min |

### Lesson 2: the 8 m isobath clips the trough

At Lausanne the drawdown dries the shore shelf entirely: on every grid the
gauge trough equals the local bed elevation (flagged by the clipped test
in `convergence_report.py`), so crest-to-trough at the 8 m isobath
measures the gauge cell's depth as much as the wave. The 20 m Geneva
shore gauge shows the other face of the same problem: fine resolution
resolves a sheltered harbour cell (3.8 m height where coarser grids read
6.7 m). Shore gauges are geometry-dominated; convergence must be judged
in deeper water. Physically the clipping is itself a result: the model
predicts the lakebed off Lausanne exposed beyond the 8 m isobath during
the drawdown.

### Three-grid study

`prepare_convergence.py` packs the canonical scenario on all three grids
(100 / 50 / 20 m) with gauges at TWO depths per station: the 8 m isobath
(shore convention) and the 30 m isobath, which never dries.
`convergence_report.py` computes one identical metric set everywhere.
Wave heights at the 30 m isobath:

| Station | 100 m | 50 m | 20 m | spread |
|---|---|---|---|---|
| Lausanne | 10.4 m | 11.0 m | 10.1 m | ±4% |
| Thonon | 3.58 m | 3.57 m | 3.71 m | ±2% |
| Nyon | 4.25 m | 4.35 m | 4.52 m | ±3% |
| Geneva | 4.11 m | 3.92 m | 3.94 m | ±3% |
| Evian | 3.67 m | 3.91 m | 4.48 m | +15%, nearest the source: the 20 m grid still refines the delta front |

First-crest times at the 30 m isobath: Lausanne 6.8 / 6.8 / 7.0 min,
Geneva 35.6 / 35.6 / 35.5 min across the three grids. Overlay:
results/convergence_lausanne.png. A side observation: at the Geneva 30 m
gauge the global maximum arrives at ~89 min, the Petit-Lac keeps seiching
long after the first wave.

### Converged statement of the validation

- Wave height near the Lausanne shore: 11.7-12.4 m crest-to-trough at the
  8 m isobath (100/50 m grids; the exact figure is set by the gauge
  cell's depth because the shelf dries), vs Kremer's ~13 m. At the 30 m
  isobath the converged height is 10-11 m.
- Geneva: 6.7 m at the 8 m isobath (100/50 m) vs ~8 m published.
- Arrival times converge across grids but are systematically early vs the
  published reconstruction (Lausanne ~7 vs ~15 min, Geneva ~50 vs ~70
  min): the single documented limitation of the instantaneous source.
- GPU throughput of the three convergence runs, for the Phase 6 record:
  356 / 424 / 453 Mcell-steps/s fp64 on 0.24 / 0.97 / 6.1 Mcell grids,
  the P100 reaching full occupancy only on the largest grid.

## Video

Phase 5 renders the saved frames (541 frames at 10 s cadence) to a 36 s
mp4: matplotlib per-frame PNGs piped to ffmpeg (static binary from
imageio-ffmpeg), hillshade DEM background, eta colormap +-1.5 m, gauge
markers, MM:SS clock.

One rendering bug worth recording: the first render masked wet cells
against the RAW DEM z, which on mountain cells differs from the solver's
corner-averaged Bc; cells where w sits on Bc but below z by centimeters
rendered as red "veins" on the mountains. Same root cause family as the
phantom-puddle incident of Phase 3: anything that touches solver state
must be compared against the solver's own Bc, never against raw z. The
renderer now reconstructs Bc with the exact corner-averaging stencil of
the solver and masks w - Bc <= 0.1 m. `render_tauredunum.py` is
`render_video.py` with RUN_DIR and the title set for the production run.

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/py
~/leman-tsunami/bin/python render_tauredunum.py   # -> tsunami.mp4, 36 s, 3.4 MB
```

The README hero GIF is made from the mp4 with ffmpeg palettegen/paletteuse
(720 px, 10 fps, 128 colors, bayer dither, 7.5 MB).

## Code

**`src/py/scan_source.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 4: Tauredunum source calibration scan.

Builds a batch of run directories over a (amplitude, sigma, azimuth) grid,
runs the CUDA solver on each, extracts wave height and timing at the
Lausanne and Geneva gauges, and ranks the cases against the published
reconstruction (Kremer, Simpson, Girardclos, Nature Geoscience 2012):
  ~13 m near the Lausanne shore about 15 min after the collapse
  ~8 m at Geneva about 70 min after the collapse

Run the WHOLE script under one gpu-run reservation:
  gpu-run.sh scan -- env CUDA_VISIBLE_DEVICES=<uuid> \
      ~/leman-tsunami/bin/python scan_source.py

Idempotent: cases whose gauges.csv already exists are skipped, so an
interrupted scan continues where it stopped. Frames are OFF during the
scan; render the winner separately with frames on.
"""

import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DEM_NPZ = Path("/nfs/shared/projects/leman-tsunami/data/dem/dem_50m.npz")
SCAN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/scan_tauredunum")
CUDA_BIN = Path("/nfs/shared/projects/leman-tsunami/src/cuda/swe_cuda")

COARSEN = 2                      # 100 m grid for the scan; refine winner at 50 m
T_END = 5400.0                   # 90 min
SAMPLE_DT = 5.0

# parameter grid
AMPLITUDES = [10.0, 20.0, 30.0, 40.0]       # m
SIGMAS = [1500.0, 2500.0]                   # m
AZIMUTHS = [290.0, 300.0, 310.0]            # deg, direction to the hump

SRC_CENTER = (2557500.0, 1140500.0)         # LV95, depression at the delta front
SRC_OFFSET = 2500.0                         # m, depression -> hump distance
FRICTION_N = 0.03        # Manning bottom friction (0 = off)

GAUGES = {
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
GAUGE_MIN_DEPTH = 8.0            # m; comparable to published nearshore heights

# targets: (gauge, target height m, target first-crest time s, search window s)
TARGETS = [
    ("Lausanne", 13.0, 900.0, (0.0, 1800.0)),
    ("Geneva",   8.0, 4200.0, (0.0, 5400.0)),
]
W_HEIGHT, W_TIME = 1.0, 0.25     # score weights (heights dominate)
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
    return z, res, meta


def snap_gauges(z, res, meta, lake_level):
    h0 = np.maximum(lake_level - z, 0.0)
    ny, nx = z.shape
    out = []
    for name, (gE, gN) in GAUGES.items():
        c0 = int((gE - meta["x0"]) / res)
        r0 = int((meta["y1"] - gN) / res)
        best = None
        for rad in range(0, 200):
            r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
            c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
            ok = h0[r1:r2, c1:c2] >= GAUGE_MIN_DEPTH
            if ok.any():
                rr, cc = np.nonzero(ok)
                k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
                best = (int(rr[k] + r1), int(cc[k] + c1))
                break
        if best is None:
            sys.exit(f"[gauge] {name}: no cell deeper than {GAUGE_MIN_DEPTH} m")
        out.append((name, best[0], best[1], float(h0[best])))
    return out


def build_case(case_dir, z, res, meta, lake_level, gauges, A, sigma, az_deg):
    case_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = z.shape
    wet0 = z < lake_level
    ii, jj = np.indices(z.shape, dtype=np.float64)
    E = meta["x0"] + (jj + 0.5) * res
    N = meta["y1"] - (ii + 0.5) * res
    az = np.deg2rad(az_deg)
    hx = SRC_CENTER[0] + SRC_OFFSET * np.sin(az)
    hy = SRC_CENTER[1] + SRC_OFFSET * np.cos(az)
    pert = A * (np.exp(-((E - hx) ** 2 + (N - hy) ** 2) / sigma ** 2)
                - np.exp(-((E - SRC_CENTER[0]) ** 2
                           + (N - SRC_CENTER[1]) ** 2) / sigma ** 2))
    pert = np.where(wet0, pert, 0.0)
    vol = pert[pert > 0].sum() * res * res / 1e6
    # NEVER bake raw z into w0 (the phantom-puddle lesson): land stays at
    # lake_level and the solver floors it to its own Bc (exactly dry)
    w0 = np.where(wet0, lake_level + pert, lake_level)
    z.astype("<f8").tofile(case_dir / "B.bin")
    w0.astype("<f8").tofile(case_dir / "w0.bin")
    (case_dir / "params.txt").write_text(
        f"nx={nx}\nny={ny}\ndx={res}\ndy={res}\nt_end={T_END}\n"
        f"frame_dt=0\nsample_dt={SAMPLE_DT}\n"
        f"friction={FRICTION_N}\n")
    (case_dir / "gauges.txt").write_text(
        "\n".join(f"{n} {r} {c}" for n, r, c, _ in gauges) + "\n")
    return vol


def first_crest(t, eta, window):
    """Height and time of the first major crest inside the window."""
    m = (t >= window[0]) & (t <= window[1])
    tt, ee = t[m], eta[m]
    if ee.size == 0 or ee.max() <= 0.0:
        return 0.0, float("nan")
    peak = ee.max()
    # first local max reaching at least 60 percent of the window maximum
    for k in range(1, len(ee) - 1):
        if ee[k] >= 0.6 * peak and ee[k] >= ee[k - 1] and ee[k] >= ee[k + 1]:
            return float(ee[k]), float(tt[k])
    k = int(ee.argmax())
    return float(peak), float(tt[k])


def score_case(case_dir, lake_level):
    rows = list(csv.DictReader(open(case_dir / "gauges.csv")))
    t = np.array([float(r["t_s"]) for r in rows])
    out = {}
    score = 0.0
    for gauge, h_tgt, t_tgt, window in TARGETS:
        eta = np.array([float(r[gauge]) for r in rows]) - lake_level
        h, tc = first_crest(t, eta, window)
        out[gauge] = (h, tc)
        score += W_HEIGHT * abs(h - h_tgt) / h_tgt
        if np.isfinite(tc):
            score += W_TIME * abs(tc - t_tgt) / t_tgt
        else:
            score += W_TIME
    return score, out


def main():
    if not CUDA_BIN.exists():
        sys.exit(f"CUDA binary not found: {CUDA_BIN}")
    z, res, meta = load_dem()
    lake_level = float(json.loads(str(np.load(DEM_NPZ)["meta"]))["lake_level"])
    gauges = snap_gauges(z, res, meta, lake_level)
    print(f"[scan] grid {z.shape[1]} x {z.shape[0]} at {res:g} m")
    for n, r, c, d in gauges:
        print(f"[gauge] {n}: cell ({r},{c}), depth {d:.1f} m")

    cases = list(itertools.product(AMPLITUDES, SIGMAS, AZIMUTHS))
    print(f"[scan] {len(cases)} cases, t_end {T_END:.0f} s each")
    results = []
    wall0 = time.time()
    for k, (A, sigma, az) in enumerate(cases, 1):
        cid = f"A{A:g}_s{sigma:g}_az{az:g}"
        cdir = SCAN_DIR / cid
        if not (cdir / "gauges.csv").exists():
            vol = build_case(cdir, z, res, meta, lake_level, gauges,
                             A, sigma, az)
            print(f"[run {k}/{len(cases)}] {cid} (+{vol:.0f} Mm3) ...",
                  flush=True)
            r = subprocess.run([str(CUDA_BIN), str(cdir)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:])
                print(r.stderr[-2000:], file=sys.stderr)
                sys.exit(f"[scan] case {cid} failed")
        else:
            print(f"[run {k}/{len(cases)}] {cid}: already done, skipped")
        score, metrics = score_case(cdir, lake_level)
        results.append((score, cid, metrics))

    results.sort()
    print(f"\n[scan] done in {(time.time() - wall0) / 60:.0f} min")
    print(f"{'case':22s} {'score':>6s}  "
          + "  ".join(f"{g}: h/target t/target" for g, *_ in TARGETS))
    lines = ["case,score," + ",".join(
        f"{g}_h,{g}_t_min" for g, *_ in TARGETS)]
    for score, cid, m in results:
        cols = []
        txt = []
        for gauge, h_tgt, t_tgt, _ in TARGETS:
            h, tc = m[gauge]
            txt.append(f"{gauge}: {h:5.1f}/{h_tgt:g} m "
                       f"{tc / 60 if np.isfinite(tc) else -1:5.1f}/{t_tgt / 60:g} min")
            cols += [f"{h:.2f}", f"{tc / 60:.1f}" if np.isfinite(tc) else ""]
        print(f"{cid:22s} {score:6.3f}  " + "  ".join(txt))
        lines.append(f"{cid},{score:.4f}," + ",".join(cols))
    (SCAN_DIR / "scan_results.csv").write_text("\n".join(lines) + "\n")
    print(f"\n[scan] best: {results[0][1]}  -> {SCAN_DIR}/scan_results.csv")


if __name__ == "__main__":
    main()
```

**`src/py/rescore_scan.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 4: re-score an existing scan with wave-HEIGHT metrics.

Reads the gauges.csv files already produced by scan_source.py (no GPU
needed) and reports, per case and target gauge:
  crest   max eta in the window (what the first scoring used)
  trough  min eta in the window
  height  crest - trough (the usual "wave height" convention, which is
          most likely what the published 13 m / 8 m figures mean)

Ranking: weighted relative error of HEIGHT against the targets.
"""

import csv
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
SCAN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/scan_tauredunum")
LAKE_LEVEL = 372.0

# (gauge, target wave height m, window s)
TARGETS = [
    ("Lausanne", 13.0, (0.0, 1800.0)),
    ("Geneva",   8.0, (0.0, 5400.0)),
]
# --------------------------------------------------------------------------


def main():
    cases = sorted(p.parent for p in SCAN_DIR.glob("*/gauges.csv"))
    print(f"[rescore] {len(cases)} cases in {SCAN_DIR}")
    results = []
    for cdir in cases:
        rows = list(csv.DictReader(open(cdir / "gauges.csv")))
        t = np.array([float(r["t_s"]) for r in rows])
        metrics = {}
        score = 0.0
        for gauge, h_tgt, window in TARGETS:
            eta = np.array([float(r[gauge]) for r in rows]) - LAKE_LEVEL
            m = (t >= window[0]) & (t <= window[1])
            crest = float(eta[m].max())
            trough = float(eta[m].min())
            height = crest - trough
            t_crest = float(t[m][eta[m].argmax()])
            metrics[gauge] = (crest, trough, height, t_crest)
            score += abs(height - h_tgt) / h_tgt
        results.append((score, cdir.name, metrics))

    results.sort()
    hdr = f"{'case':22s} {'score':>6s}"
    for g, h_tgt, _ in TARGETS:
        hdr += f"  | {g}: crest trough height/{h_tgt:g} t_crest"
    print(hdr)
    lines = ["case,score," + ",".join(
        f"{g}_crest,{g}_trough,{g}_height,{g}_tcrest_min" for g, *_ in TARGETS)]
    for score, cid, mtr in results:
        txt = f"{cid:22s} {score:6.3f}"
        cols = []
        for gauge, h_tgt, _ in TARGETS:
            c, tr, h, tc = mtr[gauge]
            txt += (f"  | {c:+6.1f} {tr:+6.1f} {h:5.1f}/{h_tgt:g} m "
                    f"{tc / 60:5.1f} min")
            cols += [f"{c:.2f}", f"{tr:.2f}", f"{h:.2f}", f"{tc / 60:.1f}"]
        print(txt)
        lines.append(f"{cid},{score:.4f}," + ",".join(cols))
    (SCAN_DIR / "rescore_results.csv").write_text("\n".join(lines) + "\n")
    print(f"\n[rescore] best by wave height: {results[0][1]}")
    print(f"[rescore] -> {SCAN_DIR}/rescore_results.csv")


if __name__ == "__main__":
    main()
```

**`src/py/gauges_from_frames.py`**

```python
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
```

**`src/py/crest_structure.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami: crest structure of the Lausanne signal, 100 m vs 50 m.

Why: the "first crest" times reported so far are argmax-based and came from
two different scripts (rescore_fric: argmax in a 0-30 min window;
gauges_from_frames: argmax over the full run). If the Lausanne signal has
several crests of similar amplitude, argmax flips between them from grid to
grid and the reported time jumps without any real non-convergence.

This script overlays the full eta(t) series from both runs, detects ALL
significant crests with one identical procedure, and prints three metrics
computed the same way for both grids:
  t_arrival   first up-crossing of ARRIVAL_ETA (tsunami arrival convention)
  t_first     first local crest with eta >= 50% of the global crest
  t_argmax    time of the global crest (the fragile metric used before)

No GPU needed; reads existing CSVs only.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
PROJ = Path("/nfs/shared/projects/leman-tsunami")

# (label, csv path, values_are_absolute_w)
# 100 m: gauges.csv written by the CUDA binary during the validate_fric run
#        (absolute w, 5 s sampling). Adjust the path if your run dir differs;
#        if the file is missing the script lists every gauges.csv it can find.
# 50 m:  gauges_8m_isobath.csv from gauges_from_frames.py (eta, 10 s frames).
SERIES = [
    ("100 m", PROJ / "runs/validate_fric/A30_s1500_az290/gauges.csv", True),
    ("50 m",  PROJ / "runs/tauredunum_50m/gauges_8m_isobath.csv",     False),
]

GAUGE = "Lausanne"
LAKE_LEVEL = 372.0
SMOOTH_S = 30.0          # boxcar window, s (kills sampling-rate noise)
PEAK_MIN_FRAC = 0.30     # report crests >= this fraction of the global crest
PEAK_MERGE_S = 120.0     # merge local maxima closer than this, keep higher
ARRIVAL_ETA = 1.0        # m, arrival = first up-crossing of this level
OUT_PNG = PROJ / "results/lausanne_crest_structure.png"
# --------------------------------------------------------------------------


def load(path, absolute):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    tcol = "t_s" if "t_s" in rows[0] else "t"
    t = np.array([float(r[tcol]) for r in rows])
    e = np.array([float(r[GAUGE]) for r in rows])
    if absolute:
        e = e - LAKE_LEVEL
    return t, e


def smooth(t, e, win_s):
    dt = np.median(np.diff(t))
    n = max(1, int(round(win_s / dt)))
    if n > 1:
        k = np.ones(n) / n
        e = np.convolve(e, k, mode="same")
    return e


def peaks(t, e):
    """Local maxima above PEAK_MIN_FRAC of the global crest, merged."""
    cand = [k for k in range(1, len(e) - 1)
            if e[k] >= e[k - 1] and e[k] >= e[k + 1]
            and e[k] >= PEAK_MIN_FRAC * e.max()]
    merged = []
    for k in cand:
        if merged and t[k] - t[merged[-1]] < PEAK_MERGE_S:
            if e[k] > e[merged[-1]]:
                merged[-1] = k
        else:
            merged.append(k)
    return merged


def main():
    missing = [p for _, p, _ in SERIES if not p.exists()]
    if missing:
        for p in missing:
            print(f"[error] not found: {p}")
        print("\ncandidate gauges.csv files under runs/:")
        for p in sorted(PROJ.glob("runs/**/gauges*.csv")):
            print(f"  {p}")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    for label, path, absolute in SERIES:
        t, e_raw = load(path, absolute)
        e = smooth(t, e_raw, SMOOTH_S)
        pk = peaks(t, e)

        up = np.nonzero((e[1:] >= ARRIVAL_ETA) & (e[:-1] < ARRIVAL_ETA))[0]
        t_arr = t[up[0] + 1] if len(up) else float("nan")
        big = [k for k in pk if e[k] >= 0.5 * e.max()]
        t_first = t[big[0]] if big else float("nan")
        t_amax = t[e.argmax()]

        print(f"\n[{label}] {path.name}: dt={np.median(np.diff(t)):.0f} s, "
              f"crest {e.max():+.2f} m, trough {e.min():+.2f} m, "
              f"height {e.max() - e.min():.2f} m")
        print(f"  t_arrival(+{ARRIVAL_ETA:g} m) = {t_arr / 60:6.1f} min")
        print(f"  t_first  (>=50% crest)  = {t_first / 60:6.1f} min")
        print(f"  t_argmax (global crest) = {t_amax / 60:6.1f} min")
        print(f"  crests >= {PEAK_MIN_FRAC:.0%} of max:")
        for k in pk:
            print(f"    t = {t[k] / 60:6.1f} min   eta = {e[k]:+6.2f} m")

        (line,) = ax.plot(t / 60, e, label=f"{label} grid")
        ax.plot(t[pk] / 60, e[pk], "o", color=line.get_color(), ms=5)

    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(ARRIVAL_ETA, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("t, min")
    ax.set_ylabel("eta at %s (8 m isobath), m" % GAUGE)
    ax.set_title("Lausanne crest structure: 100 m vs 50 m grid "
                 "(dots = detected crests)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    print(f"\n[out] {OUT_PNG}")


if __name__ == "__main__":
    main()
```

**`src/py/prepare_convergence.py`**

```python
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
```

**`src/py/convergence_report.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami: final grid-convergence report, 100 / 50 / 20 m.

Reads the three conv_* runs made by prepare_convergence.py, computes one
identical metric set per station and depth, flags gauge cells whose trough
is clipped by drying (w reaches the local bed), overlays the Lausanne
series at both depths, and prints a markdown-ready table.

No GPU needed.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
PROJ = Path("/nfs/shared/projects/leman-tsunami")
RUNS = [
    ("100 m", PROJ / "runs/conv_100m"),
    ("50 m",  PROJ / "runs/conv_50m"),
    ("20 m",  PROJ / "runs/conv_20m"),
]
STATIONS = ["Lausanne", "Evian", "Thonon", "Nyon", "Geneva"]
DEPTH_SUFFIXES = ["", "_d30"]       # 8 m shore gauge, 30 m deep gauge
PLOT_STATION = "Lausanne"

SMOOTH_S = 30.0
ARRIVAL_ETA = 1.0
CLIP_TOL = 0.5                      # m: trough within this of the bed = clipped
OUT_PNG = PROJ / "results/convergence_lausanne.png"
# --------------------------------------------------------------------------


def load_run(run_dir):
    params = dict(line.split("=") for line in
                  (run_dir / "params.txt").read_text().split())
    nx, ny = int(params["nx"]), int(params["ny"])
    grid = json.loads((run_dir / "grid.json").read_text())
    B = np.fromfile(run_dir / "B.bin", "<f8").reshape(ny, nx)
    cells = {}
    for line in (run_dir / "gauges.txt").read_text().split("\n"):
        if line.strip():
            name, r, c = line.split()
            cells[name] = (int(r), int(c))
    with open(run_dir / "gauges.csv") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows])
    series = {n: np.array([float(r[n]) for r in rows]) - grid["lake_level"]
              for n in cells}
    bed = {n: B[rc] - grid["lake_level"] for n, rc in cells.items()}
    return t, series, bed


def metrics(t, e_raw):
    dt = np.median(np.diff(t))
    n = max(1, int(round(SMOOTH_S / dt)))
    e = np.convolve(e_raw, np.ones(n) / n, mode="same") if n > 1 else e_raw
    up = np.nonzero((e[1:] >= ARRIVAL_ETA) & (e[:-1] < ARRIVAL_ETA))[0]
    t_arr = t[up[0] + 1] / 60 if len(up) else float("nan")
    cand = [k for k in range(1, len(e) - 1)
            if e[k] >= e[k - 1] and e[k] >= e[k + 1]
            and e[k] >= 0.5 * e.max()]
    t_first = t[cand[0]] / 60 if cand else float("nan")
    return (e.max(), e.min(), e.max() - e.min(),
            t_arr, t_first, t[e.argmax()] / 60, e)


def main():
    data = {}
    for label, run_dir in RUNS:
        data[label] = load_run(run_dir)

    for suffix, title in [("", "8 m isobath (shore convention)"),
                          ("_d30", "30 m isobath (unclipped waveform)")]:
        print(f"\n== {title} ==")
        print(f"{'station':9s} {'grid':>6s} {'crest':>7s} {'trough':>8s} "
              f"{'height':>7s} {'t_arr':>6s} {'t_first':>8s} {'t_amax':>7s}"
              f"  clipped")
        for st in STATIONS:
            name = st + suffix
            for label, _ in RUNS:
                t, series, bed = data[label]
                cr, tr, h, ta, tf, tm, _ = metrics(t, series[name])
                clip = "YES" if tr - bed[name] < CLIP_TOL else "no"
                print(f"{st:9s} {label:>6s} {cr:+7.2f} {tr:+8.2f} {h:7.2f} "
                      f"{ta:6.1f} {tf:8.1f} {tm:7.1f}  {clip}"
                      f"  (bed {bed[name]:+.1f})")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, suffix, title in [
            (axes[0], "", f"{PLOT_STATION}, 8 m isobath"),
            (axes[1], "_d30", f"{PLOT_STATION}, 30 m isobath")]:
        for label, _ in RUNS:
            t, series, bed = data[label]
            *_, e = metrics(t, series[PLOT_STATION + suffix])
            ax.plot(t / 60, e, label=f"{label} grid")
            ax.axhline(bed[PLOT_STATION + suffix], color="gray",
                       lw=0.5, ls=":")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("eta, m")
        ax.set_title(title + "  (dotted gray = local bed)")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("t, min")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    print(f"\n[out] {OUT_PNG}")


if __name__ == "__main__":
    main()
```

**`src/py/render_video.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 5 (preview): render an mp4 from solver frames.

Input: a CUDA run directory with grid.json, B.bin, gauges.txt and
frames/*.f32 + frames/index.csv (written by swe_cuda when frame_dt > 0).

Output: tsunami.mp4 (H.264, yuv420p) in the run directory.
ffmpeg comes from the imageio-ffmpeg pip package (static binary),
so no system ffmpeg is needed:   pip install imageio-ffmpeg
"""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
RUN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/gpu_smoke_100m")
OUT_MP4 = RUN_DIR / "tsunami.mp4"

FPS = 15                   # playback frames per second
ETA_LIM = 1.5              # m, color scale for surface elevation
H_WET = 0.1                # m, cell counts as water when w - B exceeds this
# The wet mask is computed against the solver's own corner-averaged bottom
# Bc (reconstructed below exactly as in swe_ref/solver.cu). Dry cells hold
# w == Bc identically, so phantom "water" on steep terrain cannot appear at
# any elevation; masking against raw B would fake wetness wherever Bc != B.
DPI = 110                  # with the default figure size -> ~1500 px wide
TITLE = "Lake Geneva tsunami, trial source at the Rhone delta (smoke run)"
CRF = 20                   # H.264 quality (lower = better/larger)
# --------------------------------------------------------------------------


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"        # fall back to a system binary if present


def main():
    grid = json.loads((RUN_DIR / "grid.json").read_text())
    nx, ny = grid["nx"], grid["ny"]
    lake_level = grid["lake_level"]
    extent = (grid["x0"] / 1e3, grid["x1"] / 1e3,
              grid["y0"] / 1e3, grid["y1"] / 1e3)
    B = np.fromfile(RUN_DIR / "B.bin", "<f8").reshape(ny, nx)
    # solver-consistent cell-center bottom: symmetric pad -> corner average
    Bp = np.pad(B, 1, mode="symmetric")
    Bk = 0.25 * (Bp[:-1, :-1] + Bp[:-1, 1:] + Bp[1:, :-1] + Bp[1:, 1:])
    Bc = 0.25 * (Bk[:-1, :-1] + Bk[:-1, 1:] + Bk[1:, :-1] + Bk[1:, 1:])

    frames = []
    with open(RUN_DIR / "frames" / "index.csv") as f:
        for row in csv.DictReader(f):
            frames.append((int(row["frame"]), float(row["t_s"])))
    print(f"[render] {len(frames)} frames, grid {nx} x {ny}")

    gauges = []
    gfile = RUN_DIR / "gauges.txt"
    if gfile.exists():
        for line in gfile.read_text().split("\n"):
            parts = line.split()
            if len(parts) == 3:
                name, r, c = parts[0], int(parts[1]), int(parts[2])
                gauges.append((name,
                               grid["x0"] / 1e3 + (c + 0.5) * grid["dx"] / 1e3,
                               grid["y1"] / 1e3 - (r + 0.5) * grid["dx"] / 1e3))

    # static background: hillshaded terrain, flat gray tint for the lake bed
    ls = LightSource(azdeg=315, altdeg=45)
    shade = ls.hillshade(B, vert_exag=0.1,
                         dx=grid["dx"], dy=grid["dx"])

    fig, ax = plt.subplots(figsize=(13.44, 8.4))   # *DPI -> even pixel dims
    ax.imshow(shade, cmap="gray", vmin=0, vmax=1, extent=extent)
    im = ax.imshow(np.zeros((ny, nx)), cmap="RdBu_r",
                   vmin=-ETA_LIM, vmax=ETA_LIM, extent=extent)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("surface elevation, m")
    for name, gx, gy in gauges:
        ax.plot(gx, gy, "o", ms=4, color="black", mfc="yellow")
        ax.annotate(name, (gx, gy), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, color="black",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.7))
    ax.set_xlabel("LV95 E, km")
    ax.set_ylabel("LV95 N, km")
    ax.set_title(TITLE)
    timer = ax.text(0.015, 0.03, "", transform=ax.transAxes, fontsize=14,
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="none", alpha=0.8))
    fig.tight_layout()

    tmp = Path(tempfile.mkdtemp(prefix="frames_png_"))
    for k, (fno, t) in enumerate(frames):
        w = np.fromfile(RUN_DIR / "frames" / f"w_{fno:05d}.f32",
                        "<f4").reshape(ny, nx)
        eta = np.ma.masked_where(w - Bc <= H_WET, w - lake_level)
        im.set_data(eta)
        timer.set_text(f"t = {int(t) // 60:02d}:{int(t) % 60:02d}")
        fig.savefig(tmp / f"f_{k:05d}.png", dpi=DPI)
        if (k + 1) % 50 == 0:
            print(f"[render] {k + 1}/{len(frames)} frames drawn")
    plt.close(fig)

    cmd = [ffmpeg_exe(), "-y", "-framerate", str(FPS),
           "-i", str(tmp / "f_%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(CRF),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
           str(OUT_MP4)]
    print("[render]", " ".join(cmd))
    subprocess.run(cmd, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dur = len(frames) / FPS
    print(f"[render] done: {OUT_MP4} ({dur:.0f} s of video, "
          f"{OUT_MP4.stat().st_size / 1e6:.1f} MB)")
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
```
