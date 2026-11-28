#!/usr/bin/env python
"""Report figure for Implementation B: held-out Lego and Chair view 12 (ground truth, 100-view, 8-view vanilla, 8-view
FreeNeRF) with expected-depth rows, read from the committed evaluation examples and per-view metrics.
    python scripts/make_pytorch_nerf_figure.py      -> report/figures/pytorch_nerf_heldout.png"""
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "pytorch_nerf/results/recovery"
RUNS = ROOT / "results/pytorch_nerf/runs"
V = 0          # first held-out view (not selected by score); means over all 25 views are in the table


def from_zip(zp, name):
    with zipfile.ZipFile(zp) as z:
        hit = [n for n in z.namelist() if n.endswith(name)]
        im = Image.open(io.BytesIO(z.read(hit[0])))
    if im.mode.startswith("I"):                       # 16-bit expected depth: scale to [0, 1] for a colormap
        import numpy as np
        a = np.asarray(im, dtype=np.float32) / 65535.0
        return a
    return im.convert("RGB")


def lego(arm, kind):
    return from_zip(REC / "lego/seed-42/held-out-examples.zip", f"{arm}/eval/view-{V:03d}-{kind}.png")


def chair(arm, kind):
    return from_zip(REC / "chair/seed-42/held-out-examples.zip", f"{arm}/view-{V:03d}-{kind}.png")


def view_psnr(scene, arm):
    f = RUNS / scene / arm / "seed-42/eval/metrics.json"
    if not f.exists():
        zp = REC / f"{scene}/seed-42/held-out-examples.zip"
        with zipfile.ZipFile(zp) as z:
            m = json.loads(z.read(next(n for n in z.namelist() if n.startswith(arm) and n.endswith("metrics.json"))))
    else:
        m = json.loads(f.read_text())
    return m["frames"][V]["psnr"]


cols = ["Ground truth", "100 views, vanilla", "8 views, vanilla", "8 views, FreeNeRF"]
arms = ["dense-vanilla", "sparse-vanilla", "sparse-regularized"]
rows = [("Lego", [lego("dense-vanilla", "target")] + [lego(a, "rgb") for a in arms], [None] + [view_psnr("lego", a) for a in arms]),
        ("Lego depth", [None] + [lego(a, "depth") for a in arms], [None] * 4),
        ("Chair", [chair("dense-vanilla", "target"), chair("dense-vanilla", "rgb"), chair("sparse-vanilla", "rgb"), chair("sparse-vanilla", "depth")],
         [None, view_psnr("chair", "dense-vanilla"), view_psnr("chair", "sparse-vanilla"), None])]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"]})
fig, axes = plt.subplots(3, 4, figsize=(7.0, 5.6), dpi=300, gridspec_kw={"wspace": 0.03, "hspace": 0.16})
for r, (lab, ims, ps) in enumerate(rows):
    for c in range(4):
        ax = axes[r, c]; ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        im = ims[c]
        if im is None:
            ax.axis("off"); continue
        ax.imshow(im, cmap="viridis", vmin=0.15, vmax=1.0) if getattr(im, "ndim", 3) == 2 else ax.imshow(im)
        if r == 0:
            ax.set_title(cols[c], fontsize=9, pad=3)
        if c == 0:
            ax.set_ylabel(lab, fontsize=9)
        if ps[c] is not None:
            ax.text(0.97, 0.03, f"{ps[c]:.2f} dB", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
axes[2, 3].set_title("8 views, vanilla: depth", fontsize=9, pad=3)
axes[1, 0].text(0.5, 0.5, "expected depth\n(dark = near,\nyellow = far)", ha="center", va="center", fontsize=9, transform=axes[1, 0].transAxes)
out = ROOT / "report/figures/pytorch_nerf_heldout.png"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print("wrote", out)
