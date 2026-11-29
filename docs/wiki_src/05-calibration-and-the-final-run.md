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

{{CODE:src/py/scan_source.py}}

{{CODE:src/py/rescore_scan.py}}

{{CODE:src/py/gauges_from_frames.py}}

{{CODE:src/py/crest_structure.py}}

{{CODE:src/py/prepare_convergence.py}}

{{CODE:src/py/convergence_report.py}}

{{CODE:src/py/render_video.py}}
