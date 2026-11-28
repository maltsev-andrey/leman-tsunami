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

**`src/cuda/solver.cu`**

```cpp
// leman-tsunami, Phase 3: CUDA port of the CPU reference solver (swe_ref.py).
//
// Scheme (identical to the reference, by construction):
//   Kurganov-Petrova central-upwind, 2nd order, generalized minmod (theta=1.3)
//   corner-based bathymetry (KP07 geometry), Liang/Audusse interface-bottom
//   clamping, empty-cell bottom-following reconstruction, thin-wall blocking
//   with one-sided wall pressure, donor-cell mass limiter, SSP-RK2,
//   reflective walls ('symmetric' mirror about the boundary interface).
//
// Verification contract: compiled with -fmad=false in double precision this
// binary must reproduce swe_ref.py to ~1e-12 on the Phase 2 test suite
// (compare_vs_ref.py). Only then is -use_fast_math / float allowed for
// benchmarks.
//
// Run directory layout (created by prepare_run.py):
//   params.txt   key=value: nx ny dx dy t_end frame_dt sample_dt
//   B.bin        float64 ny*nx, cell-center bathymetry, row 0 = north
//   w0.bin       float64 ny*nx, initial surface (optional; default: dry/rest)
//   qx0.bin, qy0.bin  optional initial momenta
//   gauges.txt   optional lines: name row col   (interior indices)
// Outputs (into the run directory):
//   w_final.bin, qx_final.bin, qy_final.bin   float64 interior state
//   gauges.csv                                 if gauges.txt present
//   frames/w_NNNNN.f32 + frames/index.csv      if frame_dt > 0

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <chrono>

#ifdef USE_FLOAT
typedef float real;
#define RSQRT sqrtf
#else
typedef double real;
#define RSQRT sqrt
#endif

#define G_GRAV 9.81
#define THETA 1.3
#define H_DRY 5e-2
#define U_MAX 50.0
#define H_EMPTY 1e-10
#define CFL_DEFAULT 0.4
#define NG 2

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), \
            __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ real minmod3(real a, real b) {
    // generalized minmod of (THETA*a, (a+b)/2, THETA*b); 0 on sign change
    if (a > 0.0 && b > 0.0) {
        real m = (real)THETA * a;
        real c = (real)0.5 * (a + b);
        if (c < m) m = c;
        real tb = (real)THETA * b;
        if (tb < m) m = tb;
        return m;
    }
    if (a < 0.0 && b < 0.0) {
        real m = (real)THETA * a;
        real c = (real)0.5 * (a + b);
        if (c > m) m = c;
        real tb = (real)THETA * b;
        if (tb > m) m = tb;
        return m;
    }
    return (real)0.0;
}

__device__ __forceinline__ real desing(real q, real h) {
    if (h <= (real)H_DRY) return (real)0.0;
    real u = q / h;
    if (u > (real)U_MAX) u = (real)U_MAX;
    if (u < -(real)U_MAX) u = -(real)U_MAX;
    return u;
}

__device__ __forceinline__ real cuflux(real ap, real am, real inv,
                                       real FL, real FR, real UL, real UR) {
    return (ap * FL - am * FR + ap * am * (UR - UL)) * inv;
}

// atomic max for nonnegative doubles/floats via integer bit patterns
__device__ __forceinline__ void atomicMaxPos(unsigned long long *addr, double v) {
    atomicMax(addr, (unsigned long long)__double_as_longlong(v));
}
__device__ __forceinline__ void atomicMaxPos(unsigned int *addr, float v) {
    atomicMax(addr, __float_as_uint(v));
}
#ifdef USE_FLOAT
typedef unsigned int amax_t;
__host__ float amax_decode(unsigned int u) { float f; memcpy(&f, &u, 4); return f; }
#else
typedef unsigned long long amax_t;
__host__ double amax_decode(unsigned long long u) {
    double d; memcpy(&d, &u, 8); return d;
}
#endif

// ---------------------------------------------------------------------------
// geometry/state container (all pointers device unless noted)
// ---------------------------------------------------------------------------
struct Grid {
    int nx, ny;        // interior cells
    int nxp, nyp;      // padded: n + 2*NG
    real dx, dy, cfl, n_man;
    real *Bxf;         // nyp x (nxp+1)  x-interface bottoms
    real *Byf;         // (nyp+1) x nxp  y-interface bottoms
    real *Bc;          // nyp x nxp      cell-center bottoms
    real *w, *qx, *qy;         // padded state
    real *w1, *qx1, *qy1;      // padded stage state
    real *dw, *dqx, *dqy;      // interior rhs (ny x nx)
    real *Hx0, *Hxn_m, *Hxn_p, *Hxt;   // ny x (nx+1)
    real *Hy0, *Hyn_m, *Hyn_p, *Hyt;   // (ny+1) x nx
    real *Sx, *Sy;             // interior ny x nx
    amax_t *amax_dev;          // reduction target
};

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------
__global__ void bc_cols(real *w, real *qx, real *qy, int nxp, int nyp, int nx) {
    int r = NG + blockIdx.x * blockDim.x + threadIdx.x;   // interior rows only
    if (r >= nyp - NG) return;
    for (int k = 0; k < NG; k++) {
        int jl = k, sl = 2 * NG - 1 - k;                  // symmetric mirror
        int jr = NG + nx + k, sr = 2 * (NG + nx) - 1 - jr;
        w [r * nxp + jl] =  w [r * nxp + sl];
        qx[r * nxp + jl] = -qx[r * nxp + sl];
        qy[r * nxp + jl] =  qy[r * nxp + sl];
        w [r * nxp + jr] =  w [r * nxp + sr];
        qx[r * nxp + jr] = -qx[r * nxp + sr];
        qy[r * nxp + jr] =  qy[r * nxp + sr];
    }
}

__global__ void bc_rows(real *w, real *qx, real *qy, int nxp, int nyp, int ny) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;        // ALL columns
    if (c >= nxp) return;
    for (int k = 0; k < NG; k++) {
        int rt = k, st = 2 * NG - 1 - k;
        int rb = NG + ny + k, sb = 2 * (NG + ny) - 1 - rb;
        w [rt * nxp + c] =  w [st * nxp + c];
        qx[rt * nxp + c] =  qx[st * nxp + c];
        qy[rt * nxp + c] = -qy[st * nxp + c];
        w [rb * nxp + c] =  w [sb * nxp + c];
        qx[rb * nxp + c] =  qx[sb * nxp + c];
        qy[rb * nxp + c] = -qy[sb * nxp + c];
    }
}

// one cell-side reconstruction along +dir (stride st in the flat index)
struct Face {
    real wE, wW, hE, hW, BLc, BRc, qnE, qnW, qtE, qtW;
    bool dry;
};

__device__ __forceinline__ Face recon(const real *w, const real *qn,
                                      const real *qt, const real *Bc,
                                      real BL, real BR, int i, int st) {
    Face f;
    real wc = w[i];
    f.dry = (wc - Bc[i]) <= (real)H_EMPTY;
    real sw = minmod3(wc - w[i - st], w[i + st] - wc);
    f.wE = wc + (real)0.5 * sw;
    f.wW = wc - (real)0.5 * sw;
    if (f.dry) { f.wE = BR; f.wW = BL; }
    f.BLc = BL < f.wW ? BL : f.wW;
    f.BRc = BR < f.wE ? BR : f.wE;
    f.hW = f.wW - f.BLc; if (f.hW < 0.0) f.hW = 0.0;
    f.hE = f.wE - f.BRc; if (f.hE < 0.0) f.hE = 0.0;
    real sqn = minmod3(qn[i] - qn[i - st], qn[i + st] - qn[i]);
    real sqt = minmod3(qt[i] - qt[i - st], qt[i + st] - qt[i]);
    f.qnE = f.dry ? (real)0.0 : qn[i] + (real)0.5 * sqn;
    f.qnW = f.dry ? (real)0.0 : qn[i] - (real)0.5 * sqn;
    f.qtE = f.dry ? (real)0.0 : qt[i] + (real)0.5 * sqt;
    f.qtW = f.dry ? (real)0.0 : qt[i] - (real)0.5 * sqt;
    return f;
}

// shared body for one interface, given left/right cell faces
__device__ __forceinline__ void interface_flux(
        const Face &L, const Face &R, real BcL, real BcR,
        real d, real dt, real hcL, real hcR,
        real *H0o, real *Hnmo, real *Hnpo, real *Hto, real *spo) {
    real hL = L.hE, hR = R.hW;
    real uL = desing(L.qnE, hL), uR = desing(R.qnW, hR);
    real vL = desing(L.qtE, hL), vR = desing(R.qtW, hR);
    real qnL = hL * uL, qnR = hR * uR;
    real qtL = hL * vL, qtR = hR * vR;
    real cL = RSQRT((real)G_GRAV * hL), cR = RSQRT((real)G_GRAV * hR);
    real ap = uL + cL; if (uR + cR > ap) ap = uR + cR; if (ap < 0.0) ap = 0.0;
    real am = uL - cL; if (uR - cR < am) am = uR - cR; if (am > 0.0) am = 0.0;
    real denom = ap - am;
    real inv = denom > (real)1e-12 ? (real)1.0 / denom : (real)0.0;

    real H0 = cuflux(ap, am, inv, qnL, qnR, hL, hR);
    real Hn = cuflux(ap, am, inv,
                     qnL * uL + (real)0.5 * (real)G_GRAV * hL * hL,
                     qnR * uR + (real)0.5 * (real)G_GRAV * hR * hR, qnL, qnR);
    real Ht = cuflux(ap, am, inv, qnL * vL, qnR * vR, qtL, qtR);

    // thin-wall blocking with one-sided wall pressure
    bool block = (R.dry && BcR > L.wE) || (L.dry && BcL > R.wW);
    real Hn_m = Hn, Hn_p = Hn;
    if (block) {
        H0 = 0.0; Ht = 0.0;
        Hn_m = (real)0.5 * (real)G_GRAV * hL * hL;
        Hn_p = (real)0.5 * (real)G_GRAV * hR * hR;
    }

    // donor-cell mass limiter (needs dt)
    if (dt > 0.0) {
        real scale = 1.0;
        if (H0 > 0.0) {
            real cap = (real)0.5 * hcL * d / dt;
            real s = cap / H0; if (s < scale) scale = s;
        } else if (H0 < 0.0) {
            real cap = (real)0.5 * hcR * d / dt;
            real s = cap / (-H0); if (s < scale) scale = s;
        }
        H0 *= scale; Hn_m *= scale; Hn_p *= scale; Ht *= scale;
    }
    *H0o = H0; *Hnmo = Hn_m; *Hnpo = Hn_p; *Hto = Ht;
    real sp = ap > -am ? ap : -am;
    *spo = sp;
}

__global__ void sweep_x(const real *w, const real *qx, const real *qy,
                        const real *Bxf, const real *Bc,
                        int nx, int ny, int nxp, real dx, real dt,
                        real *Hx0, real *Hxn_m, real *Hxn_p, real *Hxt,
                        amax_t *amax_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // interface 0..nx
    int rr = blockIdx.y * blockDim.y + threadIdx.y;  // 0..ny-1
    if (i > nx || rr >= ny) return;
    int r = NG + rr;
    int cL = NG - 1 + i, cR = cL + 1;
    int iL = r * nxp + cL, iR = r * nxp + cR;
    int fb = r * (nxp + 1);                          // Bxf row base
    Face L = recon(w, qx, qy, Bc, Bxf[fb + cL], Bxf[fb + cL + 1], iL, 1);
    Face R = recon(w, qx, qy, Bc, Bxf[fb + cR], Bxf[fb + cR + 1], iR, 1);
    real hcL = w[iL] - Bc[iL]; if (hcL < 0.0) hcL = 0.0;
    real hcR = w[iR] - Bc[iR]; if (hcR < 0.0) hcR = 0.0;
    real H0, Hnm, Hnp, Ht, sp;
    interface_flux(L, R, Bc[iL], Bc[iR], dx, dt,
                   hcL, hcR, &H0, &Hnm, &Hnp, &Ht, &sp);
    int o = rr * (nx + 1) + i;
    Hx0[o] = H0; Hxn_m[o] = Hnm; Hxn_p[o] = Hnp; Hxt[o] = Ht;
    if (sp > 0.0) atomicMaxPos(amax_dev, sp);
}

__global__ void sweep_y(const real *w, const real *qx, const real *qy,
                        const real *Byf, const real *Bc,
                        int nx, int ny, int nxp, real dy, real dt,
                        real *Hy0, real *Hyn_m, real *Hyn_p, real *Hyt,
                        amax_t *amax_dev) {
    int cc = blockIdx.x * blockDim.x + threadIdx.x;  // 0..nx-1
    int j = blockIdx.y * blockDim.y + threadIdx.y;   // interface 0..ny
    if (cc >= nx || j > ny) return;
    int c = NG + cc;
    int rT = NG - 1 + j, rB = rT + 1;                // "left"=smaller row index
    int iT = rT * nxp + c, iB = rB * nxp + c;
    // y-interface bottoms: Byf[r*nxp+c] = interface between rows r-1 and r
    Face L = recon(w, qy, qx, Bc, Byf[rT * nxp + c], Byf[(rT + 1) * nxp + c],
                   iT, nxp);
    Face R = recon(w, qy, qx, Bc, Byf[rB * nxp + c], Byf[(rB + 1) * nxp + c],
                   iB, nxp);
    real hcL = w[iT] - Bc[iT]; if (hcL < 0.0) hcL = 0.0;
    real hcR = w[iB] - Bc[iB]; if (hcR < 0.0) hcR = 0.0;
    real H0, Hnm, Hnp, Ht, sp;
    interface_flux(L, R, Bc[iT], Bc[iB], dy, dt,
                   hcL, hcR, &H0, &Hnm, &Hnp, &Ht, &sp);
    int o = j * nx + cc;
    Hy0[o] = H0; Hyn_m[o] = Hnm; Hyn_p[o] = Hnp; Hyt[o] = Ht;
    if (sp > 0.0) atomicMaxPos(amax_dev, sp);
}

__global__ void source_kernel(const real *w, const real *qx, const real *qy,
                              const real *Bxf, const real *Byf, const real *Bc,
                              int nx, int ny, int nxp, real dx, real dy,
                              real *Sx, real *Sy) {
    int cc = blockIdx.x * blockDim.x + threadIdx.x;
    int rr = blockIdx.y * blockDim.y + threadIdx.y;
    if (cc >= nx || rr >= ny) return;
    int r = NG + rr, c = NG + cc;
    int i = r * nxp + c;
    Face fx = recon(w, qx, qy, Bc, Bxf[r * (nxp + 1) + c],
                    Bxf[r * (nxp + 1) + c + 1], i, 1);
    Face fy = recon(w, qy, qx, Bc, Byf[r * nxp + c],
                    Byf[(r + 1) * nxp + c], i, nxp);
    int o = rr * nx + cc;
    Sx[o] = -(real)G_GRAV * (real)0.5 * (fx.hE + fx.hW) * (fx.BRc - fx.BLc) / dx;
    Sy[o] = -(real)G_GRAV * (real)0.5 * (fy.hE + fy.hW) * (fy.BRc - fy.BLc) / dy;
}

__global__ void assemble_rhs(const real *Hx0, const real *Hxn_m,
                             const real *Hxn_p, const real *Hxt,
                             const real *Hy0, const real *Hyn_m,
                             const real *Hyn_p, const real *Hyt,
                             const real *Sx, const real *Sy,
                             int nx, int ny, real dx, real dy,
                             real *dw, real *dqx, real *dqy) {
    int cc = blockIdx.x * blockDim.x + threadIdx.x;
    int rr = blockIdx.y * blockDim.y + threadIdx.y;
    if (cc >= nx || rr >= ny) return;
    int o = rr * nx + cc;
    int xl = rr * (nx + 1) + cc, xr = xl + 1;        // left/right x-interfaces
    int yt = rr * nx + cc, yb = (rr + 1) * nx + cc;  // top/bottom y-interfaces
    dw[o]  = -(Hx0[xr] - Hx0[xl]) / dx - (Hy0[yb] - Hy0[yt]) / dy;
    dqx[o] = -(Hxn_m[xr] - Hxn_p[xl]) / dx - (Hyt[yb] - Hyt[yt]) / dy + Sx[o];
    dqy[o] = -(Hxt[xr] - Hxt[xl]) / dx - (Hyn_m[yb] - Hyn_p[yt]) / dy + Sy[o];
}

// stage==1: out = in + dt*k ; stage==2: out = 0.5*(w0 + w1 + dt*k)
__global__ void stage_clamp(const real *w0, const real *qx0, const real *qy0,
                            const real *w1, const real *qx1, const real *qy1,
                            const real *dw, const real *dqx, const real *dqy,
                            const real *Bc, int nx, int ny, int nxp,
                            real dt, int stage, real n_manning,
                            real *wo, real *qxo, real *qyo) {
    int cc = blockIdx.x * blockDim.x + threadIdx.x;
    int rr = blockIdx.y * blockDim.y + threadIdx.y;
    if (cc >= nx || rr >= ny) return;
    int i = (NG + rr) * nxp + (NG + cc);
    int o = rr * nx + cc;
    real wv, qxv, qyv;
    if (stage == 1) {
        wv = w0[i] + dt * dw[o];
        qxv = qx0[i] + dt * dqx[o];
        qyv = qy0[i] + dt * dqy[o];
    } else {
        wv = (real)0.5 * (w0[i] + w1[i] + dt * dw[o]);
        qxv = (real)0.5 * (qx0[i] + qx1[i] + dt * dqx[o]);
        qyv = (real)0.5 * (qy0[i] + qy1[i] + dt * dqy[o]);
    }
    real B = Bc[i];
    if (wv - B < 0.0) wv = B;
    real h = wv - B;
    if (h <= (real)H_DRY) { qxv = 0.0; qyv = 0.0; }
    else if (n_manning > 0.0 && dt > 0.0) {
        // semi-implicit Manning friction: q /= 1 + dt g n^2 |u| / h^(4/3)
        real u = desing(qxv, h), v = desing(qyv, h);
        real spd = RSQRT(u * u + v * v);
        real fac = (real)1.0 + dt * (real)G_GRAV * n_manning * n_manning
                   * spd / pow(h, (real)(4.0 / 3.0));
        qxv /= fac; qyv /= fac;
    }
    wo[i] = wv; qxo[i] = qxv; qyo[i] = qyv;
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
static std::map<std::string, std::string> read_params(const std::string &path) {
    std::map<std::string, std::string> p;
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        p[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return p;
}

static std::vector<double> read_bin(const std::string &path, size_t n,
                                    bool required) {
    std::vector<double> v;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (required) { fprintf(stderr, "missing %s\n", path.c_str()); exit(1); }
        return v;
    }
    v.resize(n);
    f.read((char *)v.data(), n * sizeof(double));
    if ((size_t)f.gcount() != n * sizeof(double)) {
        fprintf(stderr, "short read %s\n", path.c_str()); exit(1);
    }
    return v;
}

struct Host {
    int nx, ny, nxp, nyp;
    double dx, dy;
    std::vector<double> Bc_in;     // interior cell-center bottoms (for mass)
};

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: swe_cuda <run_dir>\n"); return 1; }
    std::string dir = argv[1];
    auto P = read_params(dir + "/params.txt");
    int nx = atoi(P["nx"].c_str()), ny = atoi(P["ny"].c_str());
    double dx = atof(P["dx"].c_str()), dy = atof(P["dy"].c_str());
    double t_end = atof(P["t_end"].c_str());
    double frame_dt = P.count("frame_dt") ? atof(P["frame_dt"].c_str()) : 0.0;
    double sample_dt = P.count("sample_dt") ? atof(P["sample_dt"].c_str()) : 0.0;
    double cfl = P.count("cfl") ? atof(P["cfl"].c_str()) : CFL_DEFAULT;
    double n_man = P.count("friction") ? atof(P["friction"].c_str()) : 0.0;
    int nxp = nx + 2 * NG, nyp = ny + 2 * NG;
    printf("[cuda] %d x %d cells, dx=%g dy=%g, t_end=%g, friction n=%g, %s\n",
           nx, ny, dx, dy, t_end, n_man, sizeof(real) == 8 ? "fp64" : "fp32");

    // ---- geometry on host: corners -> interfaces -> centers (as swe_ref) --
    std::vector<double> B = read_bin(dir + "/B.bin", (size_t)nx * ny, true);
    int pnx = nx + 2 * (NG + 1), pny = ny + 2 * (NG + 1);
    std::vector<double> Bp((size_t)pnx * pny);
    for (int r = 0; r < pny; r++) {
        int sr = r - (NG + 1);                      // symmetric pad
        if (sr < 0) sr = -1 - sr;
        if (sr >= ny) sr = 2 * ny - 1 - sr;
        for (int c = 0; c < pnx; c++) {
            int sc = c - (NG + 1);
            if (sc < 0) sc = -1 - sc;
            if (sc >= nx) sc = 2 * nx - 1 - sc;
            Bp[(size_t)r * pnx + c] = B[(size_t)sr * nx + sc];
        }
    }
    int knx = nxp + 1, kny = nyp + 1;               // corners
    std::vector<double> Bk((size_t)knx * kny);
    for (int r = 0; r < kny; r++)
        for (int c = 0; c < knx; c++)
            Bk[(size_t)r * knx + c] = 0.25 *
                (Bp[(size_t)r * pnx + c] + Bp[(size_t)r * pnx + c + 1] +
                 Bp[(size_t)(r + 1) * pnx + c] + Bp[(size_t)(r + 1) * pnx + c + 1]);
    std::vector<double> hBxf((size_t)nyp * (nxp + 1));
    for (int r = 0; r < nyp; r++)
        for (int c = 0; c <= nxp; c++)
            hBxf[(size_t)r * (nxp + 1) + c] = 0.5 *
                (Bk[(size_t)r * knx + c] + Bk[(size_t)(r + 1) * knx + c]);
    std::vector<double> hByf((size_t)(nyp + 1) * nxp);
    for (int r = 0; r <= nyp; r++)
        for (int c = 0; c < nxp; c++)
            hByf[(size_t)r * nxp + c] = 0.5 *
                (Bk[(size_t)r * knx + c] + Bk[(size_t)r * knx + c + 1]);
    std::vector<double> hBc((size_t)nyp * nxp);
    for (int r = 0; r < nyp; r++)
        for (int c = 0; c < nxp; c++)
            hBc[(size_t)r * nxp + c] = 0.5 *
                (hBxf[(size_t)r * (nxp + 1) + c] + hBxf[(size_t)r * (nxp + 1) + c + 1]);

    // ---- initial state ----------------------------------------------------
    std::vector<double> w0 = read_bin(dir + "/w0.bin", (size_t)nx * ny, false);
    std::vector<double> qx0 = read_bin(dir + "/qx0.bin", (size_t)nx * ny, false);
    std::vector<double> qy0 = read_bin(dir + "/qy0.bin", (size_t)nx * ny, false);
    std::vector<double> hw((size_t)nyp * nxp, 0.0), hqx = hw, hqy = hw;
    for (int r = 0; r < ny; r++)
        for (int c = 0; c < nx; c++) {
            size_t ip = (size_t)(NG + r) * nxp + (NG + c);
            double Bcc = hBc[ip];
            double wv = w0.empty() ? Bcc : w0[(size_t)r * nx + c];
            hw[ip] = wv > Bcc ? wv : Bcc;
            hqx[ip] = qx0.empty() ? 0.0 : qx0[(size_t)r * nx + c];
            hqy[ip] = qy0.empty() ? 0.0 : qy0[(size_t)r * nx + c];
        }
    double mass0 = 0.0;
    for (int r = 0; r < ny; r++)
        for (int c = 0; c < nx; c++) {
            size_t ip = (size_t)(NG + r) * nxp + (NG + c);
            mass0 += hw[ip] - hBc[ip];
        }

    // ---- gauges -----------------------------------------------------------
    std::vector<std::string> g_names;
    std::vector<int> g_cells;
    {
        std::ifstream gf(dir + "/gauges.txt");
        std::string name; int gr, gc;
        while (gf >> name >> gr >> gc) {
            g_names.push_back(name);
            g_cells.push_back((NG + gr) * nxp + NG + gc);
        }
    }

    // ---- device allocation ------------------------------------------------
    Grid g;
    g.nx = nx; g.ny = ny; g.nxp = nxp; g.nyp = nyp;
    g.dx = (real)dx; g.dy = (real)dy; g.cfl = (real)cfl;
    g.n_man = (real)n_man;
    size_t np = (size_t)nyp * nxp, ni = (size_t)ny * nx;
    auto dalloc = [](size_t n) {
        real *p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(real))); return p; };
    g.Bxf = dalloc((size_t)nyp * (nxp + 1));
    g.Byf = dalloc((size_t)(nyp + 1) * nxp);
    g.Bc = dalloc(np);
    g.w = dalloc(np); g.qx = dalloc(np); g.qy = dalloc(np);
    g.w1 = dalloc(np); g.qx1 = dalloc(np); g.qy1 = dalloc(np);
    g.dw = dalloc(ni); g.dqx = dalloc(ni); g.dqy = dalloc(ni);
    g.Hx0 = dalloc((size_t)ny * (nx + 1)); g.Hxn_m = dalloc((size_t)ny * (nx + 1));
    g.Hxn_p = dalloc((size_t)ny * (nx + 1)); g.Hxt = dalloc((size_t)ny * (nx + 1));
    g.Hy0 = dalloc((size_t)(ny + 1) * nx); g.Hyn_m = dalloc((size_t)(ny + 1) * nx);
    g.Hyn_p = dalloc((size_t)(ny + 1) * nx); g.Hyt = dalloc((size_t)(ny + 1) * nx);
    g.Sx = dalloc(ni); g.Sy = dalloc(ni);
    CUDA_CHECK(cudaMalloc(&g.amax_dev, sizeof(amax_t)));

    auto upload = [&](real *dst, const std::vector<double> &src) {
        std::vector<real> tmp(src.size());
        for (size_t k = 0; k < src.size(); k++) tmp[k] = (real)src[k];
        CUDA_CHECK(cudaMemcpy(dst, tmp.data(), tmp.size() * sizeof(real),
                              cudaMemcpyHostToDevice));
    };
    upload(g.Bxf, hBxf); upload(g.Byf, hByf); upload(g.Bc, hBc);
    upload(g.w, hw); upload(g.qx, hqx); upload(g.qy, hqy);

    // ---- launch configs ---------------------------------------------------
    dim3 b2(32, 8);
    dim3 grX((nx + 1 + b2.x - 1) / b2.x, (ny + b2.y - 1) / b2.y);
    dim3 grY((nx + b2.x - 1) / b2.x, (ny + 1 + b2.y - 1) / b2.y);
    dim3 grC((nx + b2.x - 1) / b2.x, (ny + b2.y - 1) / b2.y);
    int bcB = 128;
    int bcColsG = (ny + bcB - 1) / bcB;
    int bcRowsG = (nxp + bcB - 1) / bcB;

    double amax_host = 0.0;
    auto rhs = [&](real *w, real *qx, real *qy, double dt) {
        amax_t zero = 0;
        CUDA_CHECK(cudaMemcpy(g.amax_dev, &zero, sizeof(amax_t),
                              cudaMemcpyHostToDevice));
        bc_cols<<<bcColsG, bcB>>>(w, qx, qy, nxp, nyp, nx);
        bc_rows<<<bcRowsG, bcB>>>(w, qx, qy, nxp, nyp, ny);
        sweep_x<<<grX, b2>>>(w, qx, qy, g.Bxf, g.Bc, nx, ny, nxp,
                             g.dx, (real)dt, g.Hx0, g.Hxn_m, g.Hxn_p, g.Hxt,
                             g.amax_dev);
        sweep_y<<<grY, b2>>>(w, qx, qy, g.Byf, g.Bc, nx, ny, nxp,
                             g.dy, (real)dt, g.Hy0, g.Hyn_m, g.Hyn_p, g.Hyt,
                             g.amax_dev);
        source_kernel<<<grC, b2>>>(w, qx, qy, g.Bxf, g.Byf, g.Bc,
                                   nx, ny, nxp, g.dx, g.dy, g.Sx, g.Sy);
        assemble_rhs<<<grC, b2>>>(g.Hx0, g.Hxn_m, g.Hxn_p, g.Hxt,
                                  g.Hy0, g.Hyn_m, g.Hyn_p, g.Hyt,
                                  g.Sx, g.Sy, nx, ny, g.dx, g.dy,
                                  g.dw, g.dqx, g.dqy);
        amax_t enc;
        CUDA_CHECK(cudaMemcpy(&enc, g.amax_dev, sizeof(amax_t),
                              cudaMemcpyDeviceToHost));
        amax_host = (double)amax_decode(enc);
    };
    auto max_dt = [&]() {
        if (amax_host <= 0.0) return 1e-2;
        double d = dx < dy ? dx : dy;
        return (double)g.cfl * d / amax_host;
    };

    // ---- outputs ----------------------------------------------------------
    std::vector<std::vector<double>> g_series(g_names.size());
    std::vector<double> g_times;
    FILE *frame_index = nullptr;
    int frame_no = 0;
    std::vector<real> dl_pad(np);
    std::vector<float> frame_buf(ni);
    auto write_frame = [&](double t) {
        if (frame_dt <= 0.0) return;
        if (!frame_index) {
            std::string fd = dir + "/frames";
            std::string cmd = "mkdir -p '" + fd + "'";
            if (system(cmd.c_str()) != 0) {}
            frame_index = fopen((fd + "/index.csv").c_str(), "w");
            fprintf(frame_index, "frame,t_s\n");
        }
        CUDA_CHECK(cudaMemcpy(dl_pad.data(), g.w, np * sizeof(real),
                              cudaMemcpyDeviceToHost));
        for (int r = 0; r < ny; r++)
            for (int c = 0; c < nx; c++)
                frame_buf[(size_t)r * nx + c] =
                    (float)dl_pad[(size_t)(NG + r) * nxp + NG + c];
        char path[512];
        snprintf(path, sizeof path, "%s/frames/w_%05d.f32", dir.c_str(), frame_no);
        FILE *ff = fopen(path, "wb");
        fwrite(frame_buf.data(), sizeof(float), ni, ff);
        fclose(ff);
        fprintf(frame_index, "%d,%.3f\n", frame_no, t);
        frame_no++;
    };
    auto sample_gauges = [&](double t) {
        if (g_names.empty() || sample_dt <= 0.0) return;
        g_times.push_back(t);
        for (size_t k = 0; k < g_cells.size(); k++) {
            real v;
            CUDA_CHECK(cudaMemcpy(&v, g.w + g_cells[k], sizeof(real),
                                  cudaMemcpyDeviceToHost));
            g_series[k].push_back((double)v);
        }
    };

    // ---- time loop (mirrors swe_ref.step/run) -----------------------------
    double t = 0.0, next_sample = 0.0, next_frame = 0.0;
    long nstep = 0;
    auto wall0 = std::chrono::steady_clock::now();
    while (t < t_end - 1e-12) {
        if (sample_dt > 0.0 && t >= next_sample) {
            sample_gauges(t); next_sample += sample_dt;
        }
        if (frame_dt > 0.0 && t >= next_frame) {
            write_frame(t); next_frame += frame_dt;
        }
        if (amax_host <= 0.0) rhs(g.w, g.qx, g.qy, 0.0);   // bootstrap
        double dt = max_dt();
        double rem = t_end - t;
        if (rem < dt) dt = rem;
        rhs(g.w, g.qx, g.qy, dt);                           // k1
        double fresh = max_dt();
        if (fresh < dt) dt = fresh;
        stage_clamp<<<grC, b2>>>(g.w, g.qx, g.qy, nullptr, nullptr, nullptr,
                                 g.dw, g.dqx, g.dqy, g.Bc, nx, ny, nxp,
                                 (real)dt, 1, g.n_man, g.w1, g.qx1, g.qy1);
        rhs(g.w1, g.qx1, g.qy1, dt);                        // k2
        stage_clamp<<<grC, b2>>>(g.w, g.qx, g.qy, g.w1, g.qx1, g.qy1,
                                 g.dw, g.dqx, g.dqy, g.Bc, nx, ny, nxp,
                                 (real)dt, 2, g.n_man, g.w, g.qx, g.qy);
        t += dt;
        nstep++;
        if (nstep % 500 == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double wall = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall0).count();
            printf("[cuda] t=%8.1f s  step %ld  (%.0f s wall, %.1f Mcell-steps/s)\n",
                   t, nstep, wall, (double)nstep * nx * ny / wall / 1e6);
            fflush(stdout);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (sample_dt > 0.0) sample_gauges(t);
    if (frame_dt > 0.0) write_frame(t);
    double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall0).count();

    // ---- final dumps ------------------------------------------------------
    auto dump = [&](const char *name, real *src) {
        CUDA_CHECK(cudaMemcpy(dl_pad.data(), src, np * sizeof(real),
                              cudaMemcpyDeviceToHost));
        std::vector<double> out(ni);
        for (int r = 0; r < ny; r++)
            for (int c = 0; c < nx; c++)
                out[(size_t)r * nx + c] =
                    (double)dl_pad[(size_t)(NG + r) * nxp + NG + c];
        std::ofstream f(dir + "/" + name, std::ios::binary);
        f.write((const char *)out.data(), out.size() * sizeof(double));
        return out;
    };
    auto wf = dump("w_final.bin", g.w);
    dump("qx_final.bin", g.qx);
    dump("qy_final.bin", g.qy);
    double mass1 = 0.0;
    for (int r = 0; r < ny; r++)
        for (int c = 0; c < nx; c++) {
            size_t ip = (size_t)(NG + r) * nxp + (NG + c);
            mass1 += wf[(size_t)r * nx + c] - hBc[ip];
        }
    if (!g_names.empty() && sample_dt > 0.0) {
        std::ofstream f(dir + "/gauges.csv");
        f << "t_s";
        for (auto &n : g_names) f << "," << n;
        f << "\n";
        for (size_t k = 0; k < g_times.size(); k++) {
            f << g_times[k];
            for (size_t m = 0; m < g_names.size(); m++)
                f << "," << g_series[m][k];
            f << "\n";
        }
    }
    if (frame_index) fclose(frame_index);
    printf("[cuda] done: %ld steps, %.1f s wall, %.1f Mcell-steps/s, "
           "mass drift %+.3e (relative)\n",
           nstep, wall, (double)nstep * nx * ny / wall / 1e6,
           mass0 != 0.0 ? (mass1 - mass0) / mass0 : 0.0);
    return 0;
}
```

**`src/cuda/Makefile`**

```makefile
# leman-tsunami CUDA solver
# targets:
#   make            -> swe_cuda      (fp64, -O3, fast math allowed to fuse)
#   make compare    -> swe_cuda_cmp  (fp64, -fmad=false: bit-close to swe_ref)
#   make float      -> swe_cuda_f32  (fp32 benchmark build)
# CUDA 12.4, V100 (sm_70) + P100 (sm_60)

NVCC    ?= nvcc
ARCH    := -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70
CXXSTD  := -std=c++14

all: swe_cuda

swe_cuda: solver.cu
	$(NVCC) $(CXXSTD) -O3 $(ARCH) -o $@ $<

compare: swe_cuda_cmp
swe_cuda_cmp: solver.cu
	$(NVCC) $(CXXSTD) -O2 -fmad=false $(ARCH) -o $@ $<

float: swe_cuda_f32
swe_cuda_f32: solver.cu
	$(NVCC) $(CXXSTD) -O3 -DUSE_FLOAT $(ARCH) -o $@ $<

clean:
	rm -f swe_cuda swe_cuda_cmp swe_cuda_f32

.PHONY: all compare float clean
```

**`src/py/compare_vs_ref.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 3: verify the CUDA solver against the CPU reference.

For each Phase-2 test case:
  1. build a run directory (B.bin, w0.bin, params.txt)
  2. run the CUDA binary on it
  3. run swe_ref.Solver to the same t_end
  4. compare final w/qx/qy fields

Expectation with the -fmad=false fp64 build (swe_cuda_cmp): max|diff| ~ 1e-12.
The -O3 build may differ at ~1e-9 (FMA contraction changes rounding and
thereby the adaptive dt sequence); that is still a PASS at the loose level.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from swe_ref import Solver

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
CUDA_BIN = Path(__file__).resolve().parents[1] / "cuda" / "swe_cuda_cmp"
WORK_DIR = Path(__file__).resolve().parents[2] / "results" / "phase3_compare"
TIGHT = 1e-11            # threshold for the -fmad=false build
LOOSE = 1e-6             # threshold if only the -O3 build is available
# --------------------------------------------------------------------------

failures = []


def make_case(name):
    """Returns (B, dx, w0, t_end) for the Phase-2 derived cases."""
    if name == "lake_at_rest_island":
        nx = ny = 100
        dx = 10.0
        x = (np.arange(nx) + 0.5) * dx
        xx, yy = np.meshgrid(x, x)
        B = (5.0 * np.sin(xx / 120.0) * np.cos(yy / 90.0)
             + 14.0 * np.exp(-((xx - 700) ** 2 + (yy - 300) ** 2) / 150.0 ** 2))
        return B, dx, np.full_like(B, 10.0), 20.0
    if name == "dam_break":
        nx, ny = 400, 8
        dx = 1.0
        x = (np.arange(nx) + 0.5) * dx
        B = np.zeros((ny, nx))
        w0 = np.where(x < 200.0, 10.0, 1.0)[None, :].repeat(ny, axis=0)
        return B, dx, w0, 8.0
    if name == "radial":
        nx = ny = 150
        dx = 10.0
        x = (np.arange(nx) + 0.5) * dx
        xx, yy = np.meshgrid(x, x)
        r2 = (xx - 750.0) ** 2 + (yy - 750.0) ** 2
        B = np.zeros((ny, nx))
        return B, dx, 50.0 + 2.0 * np.exp(-r2 / 150.0 ** 2), 20.0
    if name == "flooding":
        B, dx, w0, _ = make_case("lake_at_rest_island")
        s = Solver(B, dx, dx, w0=w0)                 # to know wet cells
        w0 = np.where(s.h > 1e-3, w0 + 3.0, w0)
        return B, dx, w0, 30.0
    raise ValueError(name)


def run_case(name):
    B, dx, w0, t_end = make_case(name)
    ny, nx = B.shape
    rd = WORK_DIR / name
    rd.mkdir(parents=True, exist_ok=True)
    B.astype("<f8").tofile(rd / "B.bin")
    w0.astype("<f8").tofile(rd / "w0.bin")
    (rd / "params.txt").write_text(
        f"nx={nx}\nny={ny}\ndx={dx}\ndy={dx}\nt_end={t_end}\n"
        "frame_dt=0\nsample_dt=0\n")

    r = subprocess.run([str(CUDA_BIN), str(rd)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        failures.append(name)
        print(f"[FAIL] {name}: CUDA binary exited {r.returncode}")
        return
    wg = np.fromfile(rd / "w_final.bin", "<f8").reshape(ny, nx)
    qxg = np.fromfile(rd / "qx_final.bin", "<f8").reshape(ny, nx)
    qyg = np.fromfile(rd / "qy_final.bin", "<f8").reshape(ny, nx)

    s = Solver(B, dx, dx, w0=w0)
    s.run(t_end)

    dmax = max(np.abs(wg - s.w).max(),
               np.abs(qxg - s.qx).max(),
               np.abs(qyg - s.qy).max())
    tight = CUDA_BIN.name.endswith("_cmp")
    thr = TIGHT if tight else LOOSE
    ok = dmax < thr
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max|diff|={dmax:.3e} "
          f"(threshold {thr:g}, {'fmad=false' if tight else 'O3'} build)")
    if not ok:
        failures.append(name)


if __name__ == "__main__":
    if not CUDA_BIN.exists():
        sys.exit(f"CUDA binary not found: {CUDA_BIN}\n"
                 "build it first:  cd src/cuda && make compare")
    for case in ("lake_at_rest_island", "dam_break", "radial", "flooding"):
        run_case(case)
    print("---")
    if failures:
        sys.exit(f"{len(failures)} case(s) failed: {', '.join(failures)}")
    print("all comparisons passed")
```

**`src/py/prepare_run.py`**

```python
#!/usr/bin/env python3
"""leman-tsunami, Phase 3: pack a Lake Geneva scenario into a CUDA run dir.

Reuses the Phase 2.5 setup (DEM, trial Rhone-delta dipole source, gauges)
but writes the plain-binary inputs the CUDA solver reads:
  params.txt, B.bin, w0.bin, gauges.txt

Then:  ./swe_cuda <run_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DEM_NPZ = Path("/nfs/shared/projects/leman-tsunami/data/dem/dem_50m.npz")
RUN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/gpu_smoke_100m")

COARSEN = 2              # 2 -> 100 m grid (GPU eats this easily)
T_END = 5400.0           # 90 min: lets the wave reach Geneva
FRAME_DT = 20.0          # s between saved frames (video material)
SAMPLE_DT = 5.0          # s gauge sampling

SRC_CENTER = (2557500.0, 1140500.0)
SRC_AZIMUTH_DEG = 300.0
SRC_OFFSET = 2500.0
SRC_SIGMA = 1500.0
SRC_AMP = 5.0            # trial amplitude; calibration happens in Phase 4
FRICTION_N = 0.03        # Manning bottom friction (0 = off)

GAUGES = {
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
GAUGE_MIN_DEPTH = 2.0
# --------------------------------------------------------------------------


def main():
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
    ny, nx = z.shape
    lake_level = float(meta["lake_level"])
    print(f"[dem] {nx} x {ny} cells at {res:g} m")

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
    print(f"[src] displaced volume: +{pert[pert > 0].sum() * res * res / 1e6:.0f}"
          f" / -{-pert[pert < 0].sum() * res * res / 1e6:.0f} Mm3")
    # NOTE: do NOT bake raw z into w0 (np.maximum(w0, z) was a bug): the
    # solver floors w to its own corner-averaged Bc, and wherever raw z sits
    # above Bc that would create phantom puddles on every mountain slope,
    # whose draining films drive amax to ~1e5 and collapse dt. Land cells
    # get w0 = lake_level and are floored to Bc (exactly dry) by the solver.
    w0 = np.where(wet0, lake_level + pert, lake_level)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    z.astype("<f8").tofile(RUN_DIR / "B.bin")
    w0.astype("<f8").tofile(RUN_DIR / "w0.bin")
    (RUN_DIR / "params.txt").write_text(
        f"nx={nx}\nny={ny}\ndx={res}\ndy={res}\nt_end={T_END}\n"
        f"frame_dt={FRAME_DT}\nsample_dt={SAMPLE_DT}\n"
        f"friction={FRICTION_N}\n")
    # grid metadata for the rendering stage (not read by the solver)
    (RUN_DIR / "grid.json").write_text(json.dumps(
        dict(nx=nx, ny=ny, dx=res, x0=meta["x0"], y0=meta["y0"],
             x1=meta["x1"], y1=meta["y1"], lake_level=lake_level), indent=2))

    h0 = np.maximum(lake_level - z, 0.0)
    lines = []
    for name, (gE, gN) in GAUGES.items():
        c0 = int((gE - meta["x0"]) / res)
        r0 = int((meta["y1"] - gN) / res)
        best = None
        for rad in range(0, 200):
            r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
            c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
            sub = h0[r1:r2, c1:c2]
            ok = sub >= GAUGE_MIN_DEPTH
            if ok.any():
                rr, cc = np.nonzero(ok)
                k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
                best = (int(rr[k] + r1), int(cc[k] + c1))
                break
        if best is None:
            sys.exit(f"[gauge] {name}: no wet cell found")
        print(f"[gauge] {name}: cell {best}, depth {h0[best]:.1f} m")
        lines.append(f"{name} {best[0]} {best[1]}")
    (RUN_DIR / "gauges.txt").write_text("\n".join(lines) + "\n")
    print(f"[out] run directory ready: {RUN_DIR}")


if __name__ == "__main__":
    main()
```
