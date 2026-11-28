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

{{CODE:src/py/run_phase25_leman.py}}
