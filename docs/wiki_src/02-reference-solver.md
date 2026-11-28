# 02 · Reference solver

Phase 2: CPU reference implementation of the 2D shallow-water solver.
This module is the ground truth for the CUDA port: float64, no shortcuts.
The CUDA binary must reproduce it to ~1e-12 before any optimization.

## Scheme

- Kurganov-Petrova central-upwind flux (Commun. Math. Sci. 5, 2007),
  2nd order, generalized minmod reconstruction (theta = 1.3)
- KP07 geometry: bathymetry at cell corners, interface values are corner
  averages, cell centers are 4-corner averages, so the x- and y-sweeps see
  the same cell-center bottom identically
- wet/dry shores: interface bottom clamped to the cell's reconstructed
  surface (Liang/Audusse), empty cells reconstruct the surface along the
  bottom, thin-wall blocking with one-sided wall pressure, donor-cell mass
  limiter (a cell exports at most half its mass per direction per step)
- SSP-RK2, CFL 0.4, adaptive dt from the max wave speed
- reflective walls: 'symmetric' mirror about the boundary interface

State: w = h + B (free surface), qx = h u, qy = h v.

## Validation suite (run_phase2_tests.py)

```bash
# srv-tesla-bme
source ~/leman-tsunami/bin/activate
cd /nfs/shared/projects/leman-tsunami/src/py
python run_phase2_tests.py
```

Results (2026-11-23):

| Test | What it proves | Result |
|---|---|---|
| lake_at_rest | exact well-balance over bumpy bottom with a dry island | max dw 1.8e-15 m, max q 6.2e-14 |
| stoker_dam_break | shock + rarefaction vs analytical Stoker solution | L1 = 0.0048 m at dx = 1 m |
| radial_symmetry | x/y symmetry (one sweep + transposition) | asymmetry exactly 0.0 |
| flooding_mass | mass conservation through wetting/drying | relative drift 2.4e-16 |

Images: `dambreak_profile.png`, `radial_wave.png` (upload via editor).

## Lessons learned (each cost a debugging round)

1. One bottom reference only. Independently averaged per-direction center
   bottoms (Bcx != Bcy on curved terrain) made dry cells look wet to one
   sweep, creating phantom centimeter-scale water on dry islands. The KP07
   corner-based geometry makes both sweeps agree identically.
2. KP positivity redistribution conflicts with bottom clamping. With the
   clamped interface bottoms, non-negative face depths are already
   guaranteed; the KP correction (wE = 2w - BL) skews the opposite face of
   cells pinned against a shore and generates spurious flux between wet
   cells at rest. Removed.
3. Walls must push one-sidedly. A blocked (thin-wall) interface initially
   fed the pressure flux to BOTH cells; the dry cell behind the wall
   received momentum from water it cannot see. Split Hn into Hn_minus
   (seen by the left cell) and Hn_plus (right cell).
4. numpy pad mode 'reflect' vs 'symmetric'. 'reflect' mirrors about the
   edge cell CENTER, which places the wall half a cell inside the domain
   and silently leaks mass through the boundary (-1.4e-4 relative per
   flooding transient, CFL-independent). 'symmetric' puts the mirror plane
   on the boundary interface; wall fluxes of mirrored states cancel
   exactly. Without a mass-conservation test this class of bug lives
   forever.

Also: the empty-cell threshold for reconstruction/blocking (H_EMPTY =
1e-10) must be distinct from the velocity desingularization threshold
(H_DRY). Film cells with 0 < h <= H_DRY hold real water at the resting
surface; treating them as "dry" breaks the balance. H_DRY started at
1 mm; the v1.1 robustness upgrade (Manning friction, H_DRY = 5 cm,
U_MAX = 50 m/s) raised it after thin-film runaway on the 50 m
production grid, see
[05 · Calibration and the final run](/books/leman-tsunami/page/05-calibration-and-the-final-run).
The code below is the current v1.1.

## Code

{{CODE:src/py/swe_ref.py}}

{{CODE:src/py/run_phase2_tests.py}}
