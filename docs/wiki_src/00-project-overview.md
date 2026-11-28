# 00 · Project overview

## Goal

GPU simulation of the AD 563 Tauredunum tsunami on Lake Geneva (Lac Leman):
a CUDA shallow-water solver on real swisstopo bathymetry, producing a video
of the wave crossing the lake and a quantitative comparison against the
published reconstruction of the event.

## The historical event

In AD 563 a rockfall (the Tauredunum event) triggered a collapse of the
Rhone delta in the east end of Lake Geneva. Kremer, Simpson and Girardclos
(Nature Geoscience, 2012) identified a 10 km x 5 km x 5 m turbidite deposit
on the lake floor and reconstructed the tsunami with a shallow-water model:
a wave of about 13 m reached the Lausanne shore roughly 15 minutes after the
collapse, and about 8 m reached Geneva after roughly 70 minutes. These two
numbers are the validation targets of this project.

## Physics and numerics

- 2D shallow water equations, finite volume, regular grid
- Kurganov-Petrova central-upwind scheme, 2nd order, well-balanced
- wet/dry shore treatment (Liang/Audusse bottom clamping, thin-wall
  blocking, donor-cell mass limiter); details and derivation history in
  [02 · Reference solver](/books/leman-tsunami/page/02-reference-solver)
- SSP-RK2 time integration, adaptive CFL time step
- source model: dipole surface displacement at the Rhone delta front
  (depression + hump), volume calibrated in Phase 4

## Phases

| Phase | Scope | Status |
|---|---|---|
| 1 | Data pipeline: swissBATHY3D + swissALTI3D -> computational DEM | done |
| 2 | CPU reference solver + validation suite (4 tests) | done |
| 2.5 | Smoke run on the real DEM, trial source | done |
| 3 | CUDA port, bit-identical vs reference, GPU smoke run on P100 | done |
| 4 | Tauredunum scenario: source calibration vs Kremer et al. | done |
| 5 | Rendering: 50 m production run -> mp4 video | done |
| 6 | Benchmarks: CPU vs GPU, fp64 vs fp32, grid scaling | planned (raw numbers already collected) |
| 7 | Docs close-out, public GitHub release | planned |

Headline result (Phase 4/5, details in
[05 · Calibration and the final run](/books/leman-tsunami/page/05-calibration-and-the-final-run)):
on the 50 m grid the calibrated scenario reproduces Kremer's Lausanne
reconstruction directly, 13.0 m crest-to-trough at 15.5 min vs the published
~13 m at ~15 min; Geneva comes in at 6.7 m at 50 min vs ~8 m at ~70 min,
with the misses understood and documented.

## Architecture

```
swisstopo STAC API
      |
  fetch_dem.py          (download bathy + alti tiles)
      |
  build_dem.py          (mosaic, merge, gap fill -> dem_{50,20}m.{npz,tif,bin})
      |
      +------------------------------+
      |                              |
  swe_ref.py (CPU, fp64)        prepare_run.py -> run dir
  run_phase2_tests.py                |
  run_phase25_leman.py          solver.cu -> swe_cuda (V100)
      |                              |
      +---- compare_vs_ref.py -------+
                                     |
                              frames/*.f32 -> rendering (Phase 5)
```

## Infrastructure

| Item | Value |
|---|---|
| Compute host | srv-tesla-bme (RHEL 9.5, CUDA 12.4, driver 550) |
| GPU | Tesla V100 16GB (free compute card); P100 serves other workloads |
| Python env | `~/leman-tsunami` venv, python3.11, pip from pypi.org |
| Project data | `/nfs/shared/projects/leman-tsunami/` |
| Repo layout | `data/` `src/py/` `src/cuda/` `scenarios/` `results/` `docs/` |

## Data attribution

Bathymetry and terrain: Federal Office of Topography swisstopo
(swissBATHY3D, swissALTI3D). Source must be acknowledged in all
publications of results.

## Pages in this book

- [01 · Data pipeline](/books/leman-tsunami/page/01-data-pipeline)
- [02 · Reference solver](/books/leman-tsunami/page/02-reference-solver)
- [03 · Smoke run on the real DEM](/books/leman-tsunami/page/03-smoke-run-on-the-real-dem)
- [04 · CUDA port](/books/leman-tsunami/page/04-cuda-port)
- [05 · Calibration and the final run](/books/leman-tsunami/page/05-calibration-and-the-final-run)
