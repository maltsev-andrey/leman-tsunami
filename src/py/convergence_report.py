#!/usr/bin/env python3
"""leman-tsunami: final grid-convergence report, 100 / 50 / 20 m.

Reads the three conv_* runs made by prepare_convergence.py, computes one
identical metric set per station and depth, flags gauge cells whose trough
is clipped by drying (w reaches the local bed), overlays the Lausanne
series at both depths, and prints a markdown-ready table.

No GPU needed.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
PROJ = Path("/nfs/shared/projects/leman-tsunami")
RUNS = [
    ("100 m", PROJ / "runs/conv_100m"),
    ("50 m",  PROJ / "runs/conv_50m"),
    ("20 m",  PROJ / "runs/conv_20m"),
]
STATIONS = ["Lausanne", "Evian", "Thonon", "Nyon", "Geneva"]
DEPTH_SUFFIXES = ["", "_d30"]       # 8 m shore gauge, 30 m deep gauge
PLOT_STATION = "Lausanne"

SMOOTH_S = 30.0
ARRIVAL_ETA = 1.0
CLIP_TOL = 0.5                      # m: trough within this of the bed = clipped
OUT_PNG = PROJ / "results/convergence_lausanne.png"
# --------------------------------------------------------------------------


def load_run(run_dir):
    params = dict(line.split("=") for line in
                  (run_dir / "params.txt").read_text().split())
    nx, ny = int(params["nx"]), int(params["ny"])
    grid = json.loads((run_dir / "grid.json").read_text())
    B = np.fromfile(run_dir / "B.bin", "<f8").reshape(ny, nx)
    cells = {}
    for line in (run_dir / "gauges.txt").read_text().split("\n"):
        if line.strip():
            name, r, c = line.split()
            cells[name] = (int(r), int(c))
    with open(run_dir / "gauges.csv") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows])
    series = {n: np.array([float(r[n]) for r in rows]) - grid["lake_level"]
              for n in cells}
    bed = {n: B[rc] - grid["lake_level"] for n, rc in cells.items()}
    return t, series, bed


def metrics(t, e_raw):
    dt = np.median(np.diff(t))
    n = max(1, int(round(SMOOTH_S / dt)))
    e = np.convolve(e_raw, np.ones(n) / n, mode="same") if n > 1 else e_raw
    up = np.nonzero((e[1:] >= ARRIVAL_ETA) & (e[:-1] < ARRIVAL_ETA))[0]
    t_arr = t[up[0] + 1] / 60 if len(up) else float("nan")
    cand = [k for k in range(1, len(e) - 1)
            if e[k] >= e[k - 1] and e[k] >= e[k + 1]
            and e[k] >= 0.5 * e.max()]
    t_first = t[cand[0]] / 60 if cand else float("nan")
    return (e.max(), e.min(), e.max() - e.min(),
            t_arr, t_first, t[e.argmax()] / 60, e)


def main():
    data = {}
    for label, run_dir in RUNS:
        data[label] = load_run(run_dir)

    for suffix, title in [("", "8 m isobath (shore convention)"),
                          ("_d30", "30 m isobath (unclipped waveform)")]:
        print(f"\n== {title} ==")
        print(f"{'station':9s} {'grid':>6s} {'crest':>7s} {'trough':>8s} "
              f"{'height':>7s} {'t_arr':>6s} {'t_first':>8s} {'t_amax':>7s}"
              f"  clipped")
        for st in STATIONS:
            name = st + suffix
            for label, _ in RUNS:
                t, series, bed = data[label]
                cr, tr, h, ta, tf, tm, _ = metrics(t, series[name])
                clip = "YES" if tr - bed[name] < CLIP_TOL else "no"
                print(f"{st:9s} {label:>6s} {cr:+7.2f} {tr:+8.2f} {h:7.2f} "
                      f"{ta:6.1f} {tf:8.1f} {tm:7.1f}  {clip}"
                      f"  (bed {bed[name]:+.1f})")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, suffix, title in [
            (axes[0], "", f"{PLOT_STATION}, 8 m isobath"),
            (axes[1], "_d30", f"{PLOT_STATION}, 30 m isobath")]:
        for label, _ in RUNS:
            t, series, bed = data[label]
            *_, e = metrics(t, series[PLOT_STATION + suffix])
            ax.plot(t / 60, e, label=f"{label} grid")
            ax.axhline(bed[PLOT_STATION + suffix], color="gray",
                       lw=0.5, ls=":")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("eta, m")
        ax.set_title(title + "  (dotted gray = local bed)")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("t, min")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    print(f"\n[out] {OUT_PNG}")


if __name__ == "__main__":
    main()
