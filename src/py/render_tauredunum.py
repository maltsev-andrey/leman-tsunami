#!/usr/bin/env python3
"""leman-tsunami, Phase 5 (preview): render an mp4 from solver frames.

Input: a CUDA run directory with grid.json, B.bin, gauges.txt and
frames/*.f32 + frames/index.csv (written by swe_cuda when frame_dt > 0).

Output: tsunami.mp4 (H.264, yuv420p) in the run directory.
ffmpeg comes from the imageio-ffmpeg pip package (static binary),
so no system ffmpeg is needed:   pip install imageio-ffmpeg
"""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

# --------------------------------------------------------------------------
# Config (edit here, no CLI args)
# --------------------------------------------------------------------------
RUN_DIR = Path("/nfs/shared/projects/leman-tsunami/runs/tauredunum_50m")
OUT_MP4 = RUN_DIR / "tsunami.mp4"

FPS = 15                   # playback frames per second
ETA_LIM = 1.5              # m, color scale for surface elevation
H_WET = 0.1                # m, cell counts as water when w - B exceeds this
# The wet mask is computed against the solver's own corner-averaged bottom
# Bc (reconstructed below exactly as in swe_ref/solver.cu). Dry cells hold
# w == Bc identically, so phantom "water" on steep terrain cannot appear at
# any elevation; masking against raw B would fake wetness wherever Bc != B.
DPI = 110                  # with the default figure size -> ~1500 px wide
TITLE = "Lake Geneva tsunami, AD 563 Tauredunum event (calibrated reconstruction, 50 m grid)"
CRF = 20                   # H.264 quality (lower = better/larger)
# --------------------------------------------------------------------------


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"        # fall back to a system binary if present


def main():
    grid = json.loads((RUN_DIR / "grid.json").read_text())
    nx, ny = grid["nx"], grid["ny"]
    lake_level = grid["lake_level"]
    extent = (grid["x0"] / 1e3, grid["x1"] / 1e3,
              grid["y0"] / 1e3, grid["y1"] / 1e3)
    B = np.fromfile(RUN_DIR / "B.bin", "<f8").reshape(ny, nx)
    # solver-consistent cell-center bottom: symmetric pad -> corner average
    Bp = np.pad(B, 1, mode="symmetric")
    Bk = 0.25 * (Bp[:-1, :-1] + Bp[:-1, 1:] + Bp[1:, :-1] + Bp[1:, 1:])
    Bc = 0.25 * (Bk[:-1, :-1] + Bk[:-1, 1:] + Bk[1:, :-1] + Bk[1:, 1:])

    frames = []
    with open(RUN_DIR / "frames" / "index.csv") as f:
        for row in csv.DictReader(f):
            frames.append((int(row["frame"]), float(row["t_s"])))
    print(f"[render] {len(frames)} frames, grid {nx} x {ny}")

    gauges = []
    gfile = RUN_DIR / "gauges.txt"
    if gfile.exists():
        for line in gfile.read_text().split("\n"):
            parts = line.split()
            if len(parts) == 3:
                name, r, c = parts[0], int(parts[1]), int(parts[2])
                gauges.append((name,
                               grid["x0"] / 1e3 + (c + 0.5) * grid["dx"] / 1e3,
                               grid["y1"] / 1e3 - (r + 0.5) * grid["dx"] / 1e3))

    # static background: hillshaded terrain, flat gray tint for the lake bed
    ls = LightSource(azdeg=315, altdeg=45)
    shade = ls.hillshade(B, vert_exag=0.1,
                         dx=grid["dx"], dy=grid["dx"])

    fig, ax = plt.subplots(figsize=(13.44, 8.4))   # *DPI -> even pixel dims
    ax.imshow(shade, cmap="gray", vmin=0, vmax=1, extent=extent)
    im = ax.imshow(np.zeros((ny, nx)), cmap="RdBu_r",
                   vmin=-ETA_LIM, vmax=ETA_LIM, extent=extent)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("surface elevation, m")
    for name, gx, gy in gauges:
        ax.plot(gx, gy, "o", ms=4, color="black", mfc="yellow")
        ax.annotate(name, (gx, gy), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, color="black",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.7))
    ax.set_xlabel("LV95 E, km")
    ax.set_ylabel("LV95 N, km")
    ax.set_title(TITLE)
    timer = ax.text(0.015, 0.03, "", transform=ax.transAxes, fontsize=14,
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec="none", alpha=0.8))
    fig.tight_layout()

    tmp = Path(tempfile.mkdtemp(prefix="frames_png_"))
    for k, (fno, t) in enumerate(frames):
        w = np.fromfile(RUN_DIR / "frames" / f"w_{fno:05d}.f32",
                        "<f4").reshape(ny, nx)
        eta = np.ma.masked_where(w - Bc <= H_WET, w - lake_level)
        im.set_data(eta)
        timer.set_text(f"t = {int(t) // 60:02d}:{int(t) % 60:02d}")
        fig.savefig(tmp / f"f_{k:05d}.png", dpi=DPI)
        if (k + 1) % 50 == 0:
            print(f"[render] {k + 1}/{len(frames)} frames drawn")
    plt.close(fig)

    cmd = [ffmpeg_exe(), "-y", "-framerate", str(FPS),
           "-i", str(tmp / "f_%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(CRF),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
           str(OUT_MP4)]
    print("[render]", " ".join(cmd))
    subprocess.run(cmd, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dur = len(frames) / FPS
    print(f"[render] done: {OUT_MP4} ({dur:.0f} s of video, "
          f"{OUT_MP4.stat().st_size / 1e6:.1f} MB)")
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
