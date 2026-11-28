# 04 · CUDA port

Phase 3: the GPU solver. Status: DONE (2026-11-24). Verified bit-identical
against the CPU reference; first healthy Lake Geneva run on the Tesla P100.

Note: the code listings below are the current v1.1 (semi-implicit Manning
friction in stage_clamp, H_DRY = 5 cm, U_MAX = 50 m/s), added in Phase 4
and re-verified with the same procedure: 4/4 CPU tests PASS, CUDA vs
reference max diff 0.000e+00. The v1.1 story is in
[05 · Calibration and the final run](/books/leman-tsunami/page/05-calibration-and-the-final-run).

## Design

Direct transcription of swe_ref.py; no algorithmic changes.

| Kernel | Work |
|---|---|
| bc_cols, bc_rows | reflective ghosts: 'symmetric' mirror in two passes (columns for interior rows, then rows across all columns, so corners compose exactly like numpy 2D pad); wall-normal momentum negated |
| sweep_x | one thread per x-interface: reconstruct both adjacent cells (minmod, dry override, bottom clamp), central-upwind flux, thin-wall blocking with one-sided Hn_m/Hn_p, donor limiter, atomicMax wave speed |
| sweep_y | same along rows; qn = qy, qt = qx |
| source_kernel | per cell: well-balanced bed source from the cell's own reconstruction, both directions |
| assemble_rhs | per cell: flux divergence (one-sided Hn at blocked walls) + source |
| stage_clamp | SSP-RK2 stage update + clamp (w floored to Bc, momenta zeroed below H_DRY) |

Details:

- fp64 by default (`real` typedef); `-DUSE_FLOAT` builds the fp32 variant
  for benchmarks
- amax reduction via atomicMax on the integer bit pattern of nonnegative
  doubles (order-preserving for positives), one 8-byte D2H copy per rhs
- padded layout (2 ghost layers), row 0 = north; geometry (corner-based
  Bxf/Byf/Bc with symmetric padding) built on the host exactly as in
  swe_ref.__init__
- time loop mirrors swe_ref.step/run: bootstrap rhs for wave speeds,
  dt = CFL * min(dx,dy) / amax, k1 limited with dt, dt capped by fresh
  CFL, two stages with clamp
- frames: interior w downcast to float32, `frames/w_NNNNN.f32` +
  `frames/index.csv` (Phase 5 rendering input)

## Verification results (2026-11-24)

compare_vs_ref.py, swe_cuda_cmp (fp64, -fmad=false), 4 Phase-2 cases:

```
[PASS] lake_at_rest_island: max|diff|=0.000e+00
[PASS] dam_break:           max|diff|=0.000e+00
[PASS] radial:              max|diff|=0.000e+00
[PASS] flooding:            max|diff|=0.000e+00
```

Not merely within tolerance: bit-identical to numpy float64. With FMA
contraction enabled (-O3) the adaptive dt sequence drifts slightly
(21074 vs 21111 steps on an identical input), which is why the comparison
build pins -fmad=false.

GPU smoke run (runs/gpu_smoke_100m, trial source, 100 m grid, 90 min
model time) on the P100 via gpu-run.sh:

```
44327 steps, 35.3 s wall, 305.6 Mcell-steps/s, mass drift -1.4e-14
```

Reference point: the Phase 2.5 CPU run managed 0.87 Mcell-steps/s on one
core, i.e. the P100 delivers roughly 350x a single CPU core at fp64.
Gauges: Lausanne wave arrival 6.4 min (matches the CPU run), Geneva first
signal ~38 min with strong shallow-water amplification at the Petit Lac
tip. Signals smooth, no high-frequency noise.

## Incident: phantom puddles from the run packer (lesson)

The first Lake Geneva GPU run collapsed to dt ~0.45 ms (amax ~1e5 m/s)
while the same binary was bit-identical on all synthetic tests and the CPU
reference was healthy on the same grid. Cause: prepare_run.py baked the raw
DEM z into the initial surface (np.maximum(w0, z)). The solver floors w to
its own corner-averaged Bc, and wherever raw z sits above Bc that created a
phantom puddle on virtually every mountain cell in the domain; their
draining films drove runaway velocities. Fix: never bake raw z into initial
conditions; land cells get w0 = lake_level and the solver floors them to Bc
(exactly dry). This is the second appearance of the same trap (first: the
Phase-2 lake-at-rest test), now promoted to a rule:

Initial conditions must be built against the solver's own cell-center
bathymetry Bc, never against the raw DEM.

## Verification contract

The comparison build disables FMA contraction so rounding matches numpy:

| Build | Flags | Expectation vs swe_ref |
|---|---|---|
| swe_cuda_cmp | -O2 -fmad=false, fp64 | max diff ~1e-12 on all 4 tests |
| swe_cuda | -O3, fp64 | ~1e-9 (FMA changes rounding, hence the adaptive dt sequence) |
| swe_cuda_f32 | -O3 -DUSE_FLOAT | benchmark only, verified qualitatively |

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/cuda
make compare
source ~/leman-tsunami/bin/activate
cd ../py && python compare_vs_ref.py
```

## GPU smoke run on Lake Geneva

```bash
# srv-tesla-bme
cd /nfs/shared/projects/leman-tsunami/src/cuda && make
nvidia-smi -L                        # pick the V100 index
cd ../py && python prepare_run.py    # packs runs/gpu_smoke_100m
CUDA_VISIBLE_DEVICES=<V100 index> ../cuda/swe_cuda /nfs/shared/projects/leman-tsunami/runs/gpu_smoke_100m
```

Scenario: 100 m grid (1600 x 950), 90 min model time, frames every 20 s,
same trial source and gauges as Phase 2.5. The binary reports
Mcell-steps/s (benchmark metric for Phase 6) and the relative mass drift.

## Run directory format

```
params.txt    nx= ny= dx= dy= t_end= frame_dt= sample_dt= [cfl=]
B.bin         float64 ny*nx cell-center bathymetry, row 0 = north
w0.bin        float64 initial surface (optional; default dry/rest)
qx0.bin qy0.bin  optional initial momenta
gauges.txt    lines: name row col (interior indices)
```

Outputs: `w_final.bin qx_final.bin qy_final.bin` (float64 interior),
`gauges.csv`, `frames/`.

## Code

{{CODE:src/cuda/solver.cu}}

{{CODE:src/cuda/Makefile}}

{{CODE:src/py/compare_vs_ref.py}}

{{CODE:src/py/prepare_run.py}}
