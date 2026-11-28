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
