#!/usr/bin/env python3
"""leman-tsunami, Phase 4: re-score an existing scan with wave-HEIGHT metrics.

Reads the gauges.csv files already produced by scan_source.py (no GPU
needed) and reports, per case and target gauge:
  crest   max eta in the window (what the first scoring used)
  trough  min eta in the window
  height  crest - trough (the usual "wave height" convention, which is
          most likely what the published 13 m / 8 m figures mean)

Ranking: weighted relative error of HEIGHT against the targets.
"""

import csv
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
SCAN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/scan_tauredunum")
LAKE_LEVEL = 372.0

# (gauge, target wave height m, window s)
TARGETS = [
    ("Lausanne", 13.0, (0.0, 1800.0)),
    ("Geneva",   8.0, (0.0, 5400.0)),
]
# --------------------------------------------------------------------------


def main():
    cases = sorted(p.parent for p in SCAN_DIR.glob("*/gauges.csv"))
    print(f"[rescore] {len(cases)} cases in {SCAN_DIR}")
    results = []
    for cdir in cases:
        rows = list(csv.DictReader(open(cdir / "gauges.csv")))
        t = np.array([float(r["t_s"]) for r in rows])
        metrics = {}
        score = 0.0
        for gauge, h_tgt, window in TARGETS:
            eta = np.array([float(r[gauge]) for r in rows]) - LAKE_LEVEL
            m = (t >= window[0]) & (t <= window[1])
            crest = float(eta[m].max())
            trough = float(eta[m].min())
            height = crest - trough
            t_crest = float(t[m][eta[m].argmax()])
            metrics[gauge] = (crest, trough, height, t_crest)
            score += abs(height - h_tgt) / h_tgt
        results.append((score, cdir.name, metrics))

    results.sort()
    hdr = f"{'case':22s} {'score':>6s}"
    for g, h_tgt, _ in TARGETS:
        hdr += f"  | {g}: crest trough height/{h_tgt:g} t_crest"
    print(hdr)
    lines = ["case,score," + ",".join(
        f"{g}_crest,{g}_trough,{g}_height,{g}_tcrest_min" for g, *_ in TARGETS)]
    for score, cid, mtr in results:
        txt = f"{cid:22s} {score:6.3f}"
        cols = []
        for gauge, h_tgt, _ in TARGETS:
            c, tr, h, tc = mtr[gauge]
            txt += (f"  | {c:+6.1f} {tr:+6.1f} {h:5.1f}/{h_tgt:g} m "
                    f"{tc / 60:5.1f} min")
            cols += [f"{c:.2f}", f"{tr:.2f}", f"{h:.2f}", f"{tc / 60:.1f}"]
        print(txt)
        lines.append(f"{cid},{score:.4f}," + ",".join(cols))
    (SCAN_DIR / "rescore_results.csv").write_text("\n".join(lines) + "\n")
    print(f"\n[rescore] best by wave height: {results[0][1]}")
    print(f"[rescore] -> {SCAN_DIR}/rescore_results.csv")


if __name__ == "__main__":
    main()
