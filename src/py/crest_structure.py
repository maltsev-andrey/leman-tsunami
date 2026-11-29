#!/usr/bin/env python3
"""leman-tsunami: crest structure of the Lausanne signal, 100 m vs 50 m.

Why: the "first crest" times reported so far are argmax-based and came from
two different scripts (rescore_fric: argmax in a 0-30 min window;
gauges_from_frames: argmax over the full run). If the Lausanne signal has
several crests of similar amplitude, argmax flips between them from grid to
grid and the reported time jumps without any real non-convergence.

This script overlays the full eta(t) series from both runs, detects ALL
significant crests with one identical procedure, and prints three metrics
computed the same way for both grids:
  t_arrival   first up-crossing of ARRIVAL_ETA (tsunami arrival convention)
  t_first     first local crest with eta >= 50% of the global crest
  t_argmax    time of the global crest (the fragile metric used before)

No GPU needed; reads existing CSVs only.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
PROJ = Path("/nfs/shared/projects/leman-tsunami")

# (label, csv path, values_are_absolute_w)
# 100 m: gauges.csv written by the CUDA binary during the validate_fric run
#        (absolute w, 5 s sampling). Adjust the path if your run dir differs;
#        if the file is missing the script lists every gauges.csv it can find.
# 50 m:  gauges_8m_isobath.csv from gauges_from_frames.py (eta, 10 s frames).
SERIES = [
    ("100 m", PROJ / "runs/validate_fric/A30_s1500_az290/gauges.csv", True),
    ("50 m",  PROJ / "runs/tauredunum_50m/gauges_8m_isobath.csv",     False),
]

GAUGE = "Lausanne"
LAKE_LEVEL = 372.0
SMOOTH_S = 30.0          # boxcar window, s (kills sampling-rate noise)
PEAK_MIN_FRAC = 0.30     # report crests >= this fraction of the global crest
PEAK_MERGE_S = 120.0     # merge local maxima closer than this, keep higher
ARRIVAL_ETA = 1.0        # m, arrival = first up-crossing of this level
OUT_PNG = PROJ / "results/lausanne_crest_structure.png"
# --------------------------------------------------------------------------


def load(path, absolute):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    tcol = "t_s" if "t_s" in rows[0] else "t"
    t = np.array([float(r[tcol]) for r in rows])
    e = np.array([float(r[GAUGE]) for r in rows])
    if absolute:
        e = e - LAKE_LEVEL
    return t, e


def smooth(t, e, win_s):
    dt = np.median(np.diff(t))
    n = max(1, int(round(win_s / dt)))
    if n > 1:
        k = np.ones(n) / n
        e = np.convolve(e, k, mode="same")
    return e


def peaks(t, e):
    """Local maxima above PEAK_MIN_FRAC of the global crest, merged."""
    cand = [k for k in range(1, len(e) - 1)
            if e[k] >= e[k - 1] and e[k] >= e[k + 1]
            and e[k] >= PEAK_MIN_FRAC * e.max()]
    merged = []
    for k in cand:
        if merged and t[k] - t[merged[-1]] < PEAK_MERGE_S:
            if e[k] > e[merged[-1]]:
                merged[-1] = k
        else:
            merged.append(k)
    return merged


def main():
    missing = [p for _, p, _ in SERIES if not p.exists()]
    if missing:
        for p in missing:
            print(f"[error] not found: {p}")
        print("\ncandidate gauges.csv files under runs/:")
        for p in sorted(PROJ.glob("runs/**/gauges*.csv")):
            print(f"  {p}")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    for label, path, absolute in SERIES:
        t, e_raw = load(path, absolute)
        e = smooth(t, e_raw, SMOOTH_S)
        pk = peaks(t, e)

        up = np.nonzero((e[1:] >= ARRIVAL_ETA) & (e[:-1] < ARRIVAL_ETA))[0]
        t_arr = t[up[0] + 1] if len(up) else float("nan")
        big = [k for k in pk if e[k] >= 0.5 * e.max()]
        t_first = t[big[0]] if big else float("nan")
        t_amax = t[e.argmax()]

        print(f"\n[{label}] {path.name}: dt={np.median(np.diff(t)):.0f} s, "
              f"crest {e.max():+.2f} m, trough {e.min():+.2f} m, "
              f"height {e.max() - e.min():.2f} m")
        print(f"  t_arrival(+{ARRIVAL_ETA:g} m) = {t_arr / 60:6.1f} min")
        print(f"  t_first  (>=50% crest)  = {t_first / 60:6.1f} min")
        print(f"  t_argmax (global crest) = {t_amax / 60:6.1f} min")
        print(f"  crests >= {PEAK_MIN_FRAC:.0%} of max:")
        for k in pk:
            print(f"    t = {t[k] / 60:6.1f} min   eta = {e[k]:+6.2f} m")

        (line,) = ax.plot(t / 60, e, label=f"{label} grid")
        ax.plot(t[pk] / 60, e[pk], "o", color=line.get_color(), ms=5)

    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(ARRIVAL_ETA, color="gray", lw=0.5, ls="--")
    ax.set_xlabel("t, min")
    ax.set_ylabel("eta at %s (8 m isobath), m" % GAUGE)
    ax.set_title("Lausanne crest structure: 100 m vs 50 m grid "
                 "(dots = detected crests)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    print(f"\n[out] {OUT_PNG}")


if __name__ == "__main__":
    main()
