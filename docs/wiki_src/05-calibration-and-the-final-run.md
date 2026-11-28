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

Heights are grid-converged within 5% between 100 m and 50 m. On the 50 m
grid Lausanne hits both published figures simultaneously: 13.0 m at
15.5 min against ~13 m at ~15 min. The remaining gauges on the 50 m grid:
Evian 4.0 m at 16.5 min, Thonon 3.6 m at 21.8 min, Nyon 4.6 m at 31.2 min.

### Documented misses and limitations

- Geneva height -16% (6.7 vs ~8 m) and first crest at 50 vs ~70 min. The
  instantaneous dipole releases all energy at t=0; the real collapse (and
  Kremer's model of it) is a dynamic slide feeding the wave over minutes,
  which shifts energy toward the later, slower part of the signal that the
  far Geneva end is most sensitive to.
- A single Manning n = 0.03 for the whole lake is a blunt instrument.
- The bathymetry is the modern lake floor; the AD 563 delta front differed
  by definition (the event itself rebuilt it).
- French inland terrain does not exist in swissALTI3D; the shore wall
  there means French run-up is out of scope (documented since Phase 1).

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

{{CODE:src/py/render_video.py}}
