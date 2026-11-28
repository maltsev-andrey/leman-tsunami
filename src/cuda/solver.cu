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
