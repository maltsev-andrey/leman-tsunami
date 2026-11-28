#!/usr/bin/env python3
"""leman-tsunami, Phase 4: Tauredunum source calibration scan.

Builds a batch of run directories over a (amplitude, sigma, azimuth) grid,
runs the CUDA solver on each, extracts wave height and timing at the
Lausanne and Geneva gauges, and ranks the cases against the published
reconstruction (Kremer, Simpson, Girardclos, Nature Geoscience 2012):
  ~13 m near the Lausanne shore about 15 min after the collapse
  ~8 m at Geneva about 70 min after the collapse

Run the WHOLE script under one gpu-run reservation:
  gpu-run.sh scan -- env CUDA_VISIBLE_DEVICES=<uuid> \
      ~/leman-tsunami/bin/python scan_source.py

Idempotent: cases whose gauges.csv already exists are skipped, so an
interrupted scan continues where it stopped. Frames are OFF during the
scan; render the winner separately with frames on.
"""

import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
DEM_NPZ = Path("/nfs/shared/projects/leman-tsunami/data/dem/dem_50m.npz")
SCAN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/scan_tauredunum")
CUDA_BIN = Path("/nfs/shared/projects/leman-tsunami/src/cuda/swe_cuda")

COARSEN = 2                      # 100 m grid for the scan; refine winner at 50 m
T_END = 5400.0                   # 90 min
SAMPLE_DT = 5.0

# parameter grid
AMPLITUDES = [10.0, 20.0, 30.0, 40.0]       # m
SIGMAS = [1500.0, 2500.0]                   # m
AZIMUTHS = [290.0, 300.0, 310.0]            # deg, direction to the hump

SRC_CENTER = (2557500.0, 1140500.0)         # LV95, depression at the delta front
SRC_OFFSET = 2500.0                         # m, depression -> hump distance
FRICTION_N = 0.03        # Manning bottom friction (0 = off)

GAUGES = {
    "Lausanne": (2538000.0, 1151500.0),
    "Evian":    (2533700.0, 1140200.0),
    "Thonon":   (2526000.0, 1137000.0),
    "Nyon":     (2507500.0, 1138500.0),
    "Geneva":   (2500800.0, 1118500.0),
}
GAUGE_MIN_DEPTH = 8.0            # m; comparable to published nearshore heights

# targets: (gauge, target height m, target first-crest time s, search window s)
TARGETS = [
    ("Lausanne", 13.0, 900.0, (0.0, 1800.0)),
    ("Geneva",   8.0, 4200.0, (0.0, 5400.0)),
]
W_HEIGHT, W_TIME = 1.0, 0.25     # score weights (heights dominate)
# --------------------------------------------------------------------------


def load_dem():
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
    return z, res, meta


def snap_gauges(z, res, meta, lake_level):
    h0 = np.maximum(lake_level - z, 0.0)
    ny, nx = z.shape
    out = []
    for name, (gE, gN) in GAUGES.items():
        c0 = int((gE - meta["x0"]) / res)
        r0 = int((meta["y1"] - gN) / res)
        best = None
        for rad in range(0, 200):
            r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
            c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
            ok = h0[r1:r2, c1:c2] >= GAUGE_MIN_DEPTH
            if ok.any():
                rr, cc = np.nonzero(ok)
                k = np.argmin((rr + r1 - r0) ** 2 + (cc + c1 - c0) ** 2)
                best = (int(rr[k] + r1), int(cc[k] + c1))
                break
        if best is None:
            sys.exit(f"[gauge] {name}: no cell deeper than {GAUGE_MIN_DEPTH} m")
        out.append((name, best[0], best[1], float(h0[best])))
    return out


def build_case(case_dir, z, res, meta, lake_level, gauges, A, sigma, az_deg):
    case_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = z.shape
    wet0 = z < lake_level
    ii, jj = np.indices(z.shape, dtype=np.float64)
    E = meta["x0"] + (jj + 0.5) * res
    N = meta["y1"] - (ii + 0.5) * res
    az = np.deg2rad(az_deg)
    hx = SRC_CENTER[0] + SRC_OFFSET * np.sin(az)
    hy = SRC_CENTER[1] + SRC_OFFSET * np.cos(az)
    pert = A * (np.exp(-((E - hx) ** 2 + (N - hy) ** 2) / sigma ** 2)
                - np.exp(-((E - SRC_CENTER[0]) ** 2
                           + (N - SRC_CENTER[1]) ** 2) / sigma ** 2))
    pert = np.where(wet0, pert, 0.0)
    vol = pert[pert > 0].sum() * res * res / 1e6
    # NEVER bake raw z into w0 (the phantom-puddle lesson): land stays at
    # lake_level and the solver floors it to its own Bc (exactly dry)
    w0 = np.where(wet0, lake_level + pert, lake_level)
    z.astype("<f8").tofile(case_dir / "B.bin")
    w0.astype("<f8").tofile(case_dir / "w0.bin")
    (case_dir / "params.txt").write_text(
        f"nx={nx}\nny={ny}\ndx={res}\ndy={res}\nt_end={T_END}\n"
        f"frame_dt=0\nsample_dt={SAMPLE_DT}\n"
        f"friction={FRICTION_N}\n")
    (case_dir / "gauges.txt").write_text(
        "\n".join(f"{n} {r} {c}" for n, r, c, _ in gauges) + "\n")
    return vol


def first_crest(t, eta, window):
    """Height and time of the first major crest inside the window."""
    m = (t >= window[0]) & (t <= window[1])
    tt, ee = t[m], eta[m]
    if ee.size == 0 or ee.max() <= 0.0:
        return 0.0, float("nan")
    peak = ee.max()
    # first local max reaching at least 60 percent of the window maximum
    for k in range(1, len(ee) - 1):
        if ee[k] >= 0.6 * peak and ee[k] >= ee[k - 1] and ee[k] >= ee[k + 1]:
            return float(ee[k]), float(tt[k])
    k = int(ee.argmax())
    return float(peak), float(tt[k])


def score_case(case_dir, lake_level):
    rows = list(csv.DictReader(open(case_dir / "gauges.csv")))
    t = np.array([float(r["t_s"]) for r in rows])
    out = {}
    score = 0.0
    for gauge, h_tgt, t_tgt, window in TARGETS:
        eta = np.array([float(r[gauge]) for r in rows]) - lake_level
        h, tc = first_crest(t, eta, window)
        out[gauge] = (h, tc)
        score += W_HEIGHT * abs(h - h_tgt) / h_tgt
        if np.isfinite(tc):
            score += W_TIME * abs(tc - t_tgt) / t_tgt
        else:
            score += W_TIME
    return score, out


def main():
    if not CUDA_BIN.exists():
        sys.exit(f"CUDA binary not found: {CUDA_BIN}")
    z, res, meta = load_dem()
    lake_level = float(json.loads(str(np.load(DEM_NPZ)["meta"]))["lake_level"])
    gauges = snap_gauges(z, res, meta, lake_level)
    print(f"[scan] grid {z.shape[1]} x {z.shape[0]} at {res:g} m")
    for n, r, c, d in gauges:
        print(f"[gauge] {n}: cell ({r},{c}), depth {d:.1f} m")

    cases = list(itertools.product(AMPLITUDES, SIGMAS, AZIMUTHS))
    print(f"[scan] {len(cases)} cases, t_end {T_END:.0f} s each")
    results = []
    wall0 = time.time()
    for k, (A, sigma, az) in enumerate(cases, 1):
        cid = f"A{A:g}_s{sigma:g}_az{az:g}"
        cdir = SCAN_DIR / cid
        if not (cdir / "gauges.csv").exists():
            vol = build_case(cdir, z, res, meta, lake_level, gauges,
                             A, sigma, az)
            print(f"[run {k}/{len(cases)}] {cid} (+{vol:.0f} Mm3) ...",
                  flush=True)
            r = subprocess.run([str(CUDA_BIN), str(cdir)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:])
                print(r.stderr[-2000:], file=sys.stderr)
                sys.exit(f"[scan] case {cid} failed")
        else:
            print(f"[run {k}/{len(cases)}] {cid}: already done, skipped")
        score, metrics = score_case(cdir, lake_level)
        results.append((score, cid, metrics))

    results.sort()
    print(f"\n[scan] done in {(time.time() - wall0) / 60:.0f} min")
    print(f"{'case':22s} {'score':>6s}  "
          + "  ".join(f"{g}: h/target t/target" for g, *_ in TARGETS))
    lines = ["case,score," + ",".join(
        f"{g}_h,{g}_t_min" for g, *_ in TARGETS)]
    for score, cid, m in results:
        cols = []
        txt = []
        for gauge, h_tgt, t_tgt, _ in TARGETS:
            h, tc = m[gauge]
            txt.append(f"{gauge}: {h:5.1f}/{h_tgt:g} m "
                       f"{tc / 60 if np.isfinite(tc) else -1:5.1f}/{t_tgt / 60:g} min")
            cols += [f"{h:.2f}", f"{tc / 60:.1f}" if np.isfinite(tc) else ""]
        print(f"{cid:22s} {score:6.3f}  " + "  ".join(txt))
        lines.append(f"{cid},{score:.4f}," + ",".join(cols))
    (SCAN_DIR / "scan_results.csv").write_text("\n".join(lines) + "\n")
    print(f"\n[scan] best: {results[0][1]}  -> {SCAN_DIR}/scan_results.csv")


if __name__ == "__main__":
    main()
