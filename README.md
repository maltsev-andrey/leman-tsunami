# leman-tsunami

**GPU reconstruction of the AD 563 Tauredunum tsunami on Lake Geneva: a CUDA
shallow-water solver on real swisstopo bathymetry.**

![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-Tesla%20P100%2016GB-blue)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scheme](https://img.shields.io/badge/scheme-Kurganov--Petrova%20FV-orange)
![Data](https://img.shields.io/badge/data-swisstopo%20open%20data-red)
![Status](https://img.shields.io/badge/status-phase%205%20of%207-brightgreen)

<p align="center">
  <img src="results/tsunami.gif" width="900"
       alt="Calibrated AD 563 Tauredunum tsunami crossing Lake Geneva, 50 m grid">
</p>
<p align="center"><i>The calibrated reconstruction on the 50 m grid: 90 minutes
of lake time, rendered from the simulation frames. Near the Lausanne shore the
wave reaches 12-12.5 m crest-to-trough against the published ~13 m, and the
drawdown exposes the lakebed beyond the 8 m isobath.</i></p>

## Highlights

| | |
|---|---|
| Real event, real data | In AD 563 a rockfall collapsed the Rhone delta and sent a ~13 m wave to Lausanne and ~8 m to Geneva (Kremer et al., Nature Geoscience 2012). The simulation runs on the actual lake floor: swissBATHY3D at 2 m resolution. |
| Validated against the published event | Near the Lausanne shore the calibrated scenario gives 11.7-12.4 m crest-to-trough vs Kremer's ~13 m, and 6.7 m at Geneva vs ~8 m. Wave heights are grid-converged within ~5% at the 30 m isobath across three grids (100/50/20 m); arrival times converge too but run systematically early, the documented limitation of the instantaneous source. |
| Validated numerics | Kurganov-Petrova central-upwind finite volumes, 2nd order, exactly well-balanced: lake-at-rest residual 1e-15 m with dry islands, mass conserved to 1e-16 through wetting/drying, dam break within 5 mm L1 of the analytical Stoker solution. |
| Ground-truth-first GPU port | The CUDA solver is a line-by-line transcription of a float64 CPU reference and reproduces it bit-identically (max diff 0.0 on the whole validation suite, fmad=false build). |
| Fast | 90 minutes of lake time in 70 seconds on the production 50 m grid (208 Mcell-steps/s fp64 on a 2016 Tesla P100; 305 Mcell-steps/s at 100 m), roughly 350x a single CPU core. Mass drift over the full run: -8.6e-15 relative. |
| Honest shoreline physics | Liang/Audusse bottom clamping, thin-wall blocking with one-sided wall pressure, donor-cell mass limiter: the shore neither leaks, creates, nor swallows water. |

## Table of contents

- [The event](#the-event)
- [Results so far](#results-so-far)
- [Method](#method)
- [Data pipeline](#data-pipeline)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Roadmap](#roadmap)
- [References and data attribution](#references-and-data-attribution)

## The event

In AD 563 the Tauredunum rockfall triggered a collapse of the Rhone delta at
the east end of Lake Geneva. Sediment cores and seismic profiling (Kremer,
Simpson, Girardclos 2012) revealed a giant turbidite, and shallow-water
modelling of the delta collapse reproduced a tsunami that reached Lausanne
within about 15 minutes at ~13 m and Geneva within about 70 minutes at ~8 m.
Those two numbers are this project's validation targets.

## Results so far

### The calibrated Tauredunum scenario vs Kremer et al. 2012

Source: an instantaneous dipole displacement at the Rhone delta front
(A = 30 m, sigma = 1.5 km, azimuth 290 deg, displaced volume +-160 Mm3
against Kremer's ~250 Mm3 slide estimate), Manning n = 0.03. Calibrated by
a 24-case GPU scan at 100 m; verified by a three-grid convergence study
(100 / 50 / 20 m) with gauges at two depths per station.

| Quantity | Model | Kremer et al. 2012 |
|---|---|---|
| Lausanne, wave height near shore (8 m isobath) | 11.7-12.4 m | ~13 m |
| Lausanne, wave height at the 30 m isobath | 10-11 m (grids agree within 4%) | - |
| Lausanne, wave arrival | ~7 min | ~15 min |
| Geneva, wave height (8 m isobath) | 6.7 m | ~8 m |
| Geneva, first crest | ~50 min | ~70 min |

Wave heights are grid-converged within ~5% at the 30 m isobath (Lausanne,
Thonon, Nyon, Geneva; Evian, nearest the source, still moves +15% at 20 m).
Arrival times converge across grids but run systematically early against
the published reconstruction: the instantaneous dipole releases all energy
at t = 0, while the real collapse fed the wave over minutes. That is the
one documented limitation, visible at both ends of the lake. Two bonus
findings: the drawdown dries the Lausanne shelf beyond the 8 m isobath on
every grid (the trough at shore gauges is bed-limited, which is why the
height is quoted as a range), and the Petit-Lac off Geneva keeps seiching
for an hour after the first wave, peaking near t = 89 min.
Remaining shores at 50 m: Evian 3.9 m, Thonon 3.6 m, Nyon 4.4 m
(30 m isobath).

### Computational DEM from swisstopo open data

<p align="center">
  <img src="data/dem/dem_quicklook.png" width="900" alt="DEM and data sources">
</p>
<p align="center"><i>Merged DEM (swissBATHY3D + swissALTI3D) and per-cell data
provenance. Lake area on the 20 m grid: 585 km2 (reference ~580), max depth
310 m, bathymetry confirmed as absolute LN02 elevations.</i></p>

### Reference solver validation

<p align="center">
  <img src="results/phase2/dambreak_profile.png" width="800"
       alt="Dam break vs Stoker analytical solution">
</p>
<p align="center"><i>Stoker dam break: shock and rarefaction vs the analytical
solution, L1 = 0.0048 m. Full suite: exact lake-at-rest with dry islands
(1.8e-15 m), exact x/y symmetry (0.0), mass drift 2.4e-16 through flooding.</i></p>

### First wave on the real lake

<p align="center">
  <img src="results/phase25/gauges.png" width="800"
       alt="Gauge records of the trial run">
</p>
<p align="center"><i>Trial dipole source at the delta (27 Mm3, uncalibrated):
arrival ordering and timing follow the basin geometry; Lausanne sees the wave
after 6 minutes.</i></p>

## Method

- 2D shallow water equations, finite volumes on a regular LV95-aligned grid
- Kurganov-Petrova central-upwind flux (2007), generalized minmod (theta 1.3)
- KP07 corner-based bathymetry so both sweep directions share one cell bottom
- wet/dry shores: interface-bottom clamping (Liang/Audusse), bottom-following
  reconstruction in empty cells, thin-wall blocking with one-sided pressure,
  donor-cell mass limiter
- SSP-RK2, adaptive CFL time step; reflective walls mirrored about the
  boundary interface
- CUDA: 7 kernels (ghost fill x2, x/y interface sweeps, bed source, RHS
  assembly, stage+clamp), fp64 default, fp32 build for benchmarks, wave-speed
  reduction via atomicMax on integer bit patterns

The debugging war stories behind the shoreline treatment (phantom water from
inconsistent bottom references, the numpy reflect-vs-symmetric mass leak, and
friends) are documented in the project wiki.

## Data pipeline

1. `data/fetch_dem.py` downloads swissBATHY3D (Lac Leman, 693 ASCII tiles)
   and swissALTI3D (1953 unique 1 km GeoTIFF tiles) through the STAC API
2. `data/build_dem.py` mosaics both onto 50 m and 20 m grids, merges with
   bathy priority, fills the French nearshore data gap, and exports
   npz + GeoTIFF + raw binary for the CUDA solver

French onshore terrain does not exist in swissALTI3D; v1 closes the French
inland with a wall and documents run-up there as out of scope.

## Repository layout

```
data/        fetch_dem.py, build_dem.py          (DEM not committed)
src/py/      swe_ref.py            CPU reference solver (ground truth)
             run_phase2_tests.py   validation suite
             run_phase25_leman.py  CPU smoke run on the real DEM
             prepare_run.py        packs CUDA run directories
             compare_vs_ref.py     CUDA vs reference verification
             scan_source.py        24-case source calibration scan
             rescore_scan.py       crest-to-trough re-scoring of a scan
             gauges_from_frames.py gauge extraction at the 8 m isobath
             crest_structure.py    crest-by-crest metric robustness check
             prepare_convergence.py packs the 100/50/20 m convergence runs
             convergence_report.py  dual-isobath convergence tables + figure
             render_video.py       frames -> mp4 (matplotlib + ffmpeg)
src/cuda/    solver.cu, Makefile   GPU solver (sm_60 / sm_70)
results/     figures used above
docs/        wiki pages
```

## Quickstart

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install requests rasterio numpy matplotlib

cd data && python fetch_dem.py && python build_dem.py   # ~1 h, ~10 GB
cd ../src/py && python run_phase2_tests.py              # 4/4 PASS expected

cd ../cuda && make compare && make                      # CUDA 12.4
cd ../py && python compare_vs_ref.py                    # CUDA vs reference
python prepare_run.py && ../cuda/swe_cuda <run_dir>     # GPU smoke run

python scan_source.py && python rescore_scan.py         # 24-case calibration
python prepare_tauredunum.py && ../cuda/swe_cuda runs/tauredunum_50m
python render_tauredunum.py                             # -> tsunami.mp4
```

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Data pipeline (swisstopo -> DEM) | done |
| 2 | CPU reference solver + validation suite | done |
| 2.5 | Smoke run on the real DEM | done |
| 3 | CUDA port + verification | done |
| 4 | Tauredunum source calibration vs Kremer et al. | done |
| 5 | Video rendering (50 m production run -> mp4/GIF) | done |
| 6 | Benchmarks: CPU vs GPU, fp64 vs fp32, grid scaling | planned |
| 7 | Release | planned |

## References and data attribution

- K. Kremer, G. Simpson, S. Girardclos, "Giant Lake Geneva tsunami in
  AD 563", Nature Geoscience 5, 756-757 (2012)
- A. Kurganov, G. Petrova, "A second-order well-balanced positivity
  preserving central-upwind scheme for the Saint-Venant system",
  Commun. Math. Sci. 5 (2007)
- E. Audusse et al., SIAM J. Sci. Comput. 25 (2004); Q. Liang, F. Marche,
  Adv. Water Resour. 32 (2009)
- Bathymetry and terrain: Federal Office of Topography swisstopo
  (swissBATHY3D, swissALTI3D), swisstopo open data

## License

MIT for the code in this repository. swisstopo data terms apply to the
downloaded datasets.
