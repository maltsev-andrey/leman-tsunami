#!/usr/bin/env python3
"""leman-tsunami, Phase 2: validation suite for the CPU reference solver.

Tests:
  1. lake at rest over a bumpy bottom with a dry island (well-balancedness)
  2. Stoker dam break vs the analytical solution (shock + rarefaction)
  3. radial wave on a flat bottom (x/y symmetry of the scheme)

Outputs PASS/FAIL per test and QC figures into RESULTS_DIR.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from swe_ref import Solver, stoker_solution

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "phase2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

failures = []


def report(name, ok, detail):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {detail}")
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------- test 1
def test_lake_at_rest():
    nx = ny = 100
    dx = 10.0
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    xx, yy = np.meshgrid(x, y)
    # bumpy bottom, one bump pierces the surface (dry island)
    B = (5.0 * np.sin(xx / 120.0) * np.cos(yy / 90.0)
         + 14.0 * np.exp(-((xx - 700) ** 2 + (yy - 300) ** 2) / 150.0 ** 2))
    # flat surface at 10 m; the solver floors w to its own cell-center
    # bathymetry, so dry island cells start exactly dry
    s = Solver(B, dx, dx, w0=np.full_like(B, 10.0))
    s.run(60.0)
    wet = s.h > 1e-6
    dw = np.abs(s.w[wet] - 10.0).max()
    dq = max(np.abs(s.qx).max(), np.abs(s.qy).max())
    report("lake_at_rest", dw < 1e-10 and dq < 1e-10,
           f"max|w-w0|={dw:.2e} m, max|q|={dq:.2e} m2/s after t=60 s")


# ---------------------------------------------------------------- test 2
def test_dam_break():
    nx, ny = 1000, 4
    dx = 1.0
    hl, hr, x0 = 10.0, 1.0, 500.0
    x = (np.arange(nx) + 0.5) * dx
    B = np.zeros((ny, nx))
    w0 = np.where(x < x0, hl, hr)[None, :].repeat(ny, axis=0)
    s = Solver(B, dx, dx, w0=w0)
    t_end = 20.0
    s.run(t_end)
    h_num = s.h[ny // 2, :]
    h_ref = stoker_solution(x, s.t, x0, hl, hr)
    l1 = np.abs(h_num - h_ref).mean()
    report("stoker_dam_break", l1 < 0.05,
           f"L1 error {l1:.4f} m at t={s.t:.2f} s (dx={dx} m)")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, h_ref, "k-", lw=1.5, label="Stoker analytical")
    ax.plot(x, h_num, "r--", lw=1.2, label="KP scheme")
    ax.set_xlabel("x, m")
    ax.set_ylabel("h, m")
    ax.set_title(f"Dam break hl={hl} hr={hr}, t={s.t:.1f} s, L1={l1:.4f} m")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "dambreak_profile.png", dpi=150)


# ---------------------------------------------------------------- test 3
def test_radial_symmetry():
    nx = ny = 300
    dx = 10.0
    x = (np.arange(nx) + 0.5) * dx
    xx, yy = np.meshgrid(x, x)
    cx = cy = nx * dx / 2.0
    B = np.zeros((ny, nx))
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    w0 = 50.0 + 2.0 * np.exp(-r2 / 150.0 ** 2)      # Gaussian hump
    s = Solver(B, dx, dx, w0=w0)
    snaps = []
    s.run(60.0, callback=lambda sv: snaps.append((sv.t, sv.w.copy())),
          callback_every=20.0)
    w = s.w
    asym = max(np.abs(w - w[::-1, :]).max(),      # N-S mirror
               np.abs(w - w[:, ::-1]).max(),      # E-W mirror
               np.abs(w - w.T).max())             # diagonal (x<->y)
    report("radial_symmetry", asym < 1e-10,
           f"max asymmetry {asym:.2e} m after t={s.t:.1f} s")

    fig, axes = plt.subplots(1, len(snaps), figsize=(4 * len(snaps), 3.6))
    for ax, (t, wsnap) in zip(np.atleast_1d(axes), snaps):
        im = ax.imshow(wsnap - 50.0, cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                       extent=(0, nx * dx, 0, ny * dx))
        ax.set_title(f"t = {t:.0f} s")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Radial wave, surface displacement (m)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "radial_wave.png", dpi=150)


# ---------------------------------------------------------------- test 4
def test_flooding_mass():
    """Raise the lake 3 m over the island case: shoreline must advance,
    mass must be conserved through wetting/drying."""
    nx = ny = 100
    dx = 10.0
    x = (np.arange(nx) + 0.5) * dx
    xx, yy = np.meshgrid(x, x)
    B = (5.0 * np.sin(xx / 120.0) * np.cos(yy / 90.0)
         + 14.0 * np.exp(-((xx - 700) ** 2 + (yy - 300) ** 2) / 150.0 ** 2))
    s = Solver(B, dx, dx, w0=np.full_like(B, 10.0))
    wet0 = int((s.h > 1e-3).sum())
    s.w = np.where(s.h > 1e-3, s.w + 3.0, s.w)
    m0 = s.h.sum()
    s.run(120.0)
    wet1 = int((s.h > 1e-3).sum())
    drift = abs(s.h.sum() - m0) / m0
    report("flooding_mass", wet1 > wet0 and drift < 1e-12,
           f"wet cells {wet0} -> {wet1}, relative mass drift {drift:.2e}")


if __name__ == "__main__":
    test_lake_at_rest()
    test_dam_break()
    test_radial_symmetry()
    test_flooding_mass()
    print("---")
    if failures:
        sys.exit(f"{len(failures)} test(s) failed: {', '.join(failures)}")
    print("all tests passed")
