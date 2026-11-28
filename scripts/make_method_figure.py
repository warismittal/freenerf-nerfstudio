#!/usr/bin/env python
"""Method overview figure for the report: one training step of vanilla NeRF, with the two FreeNeRF additions
highlighted, and the two independent implementations underneath.
    python scripts/make_method_figure.py      -> report/figures/method_overview.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report/figures/method_overview.png"
TEAL_D, TEAL, MINT, GREY, PALE = "#0E5E6F", "#1B7F8E", "#5CC6C0", "#5A666C", "#E4F1F2"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=300)
ax.set_xlim(0, 14); ax.set_ylim(0, 5.1); ax.axis("off")


def box(x, y, w, h, title, sub, free=False):
    fc, ec = ("#FFF4EC", "#C8642D") if free else (PALE, TEAL)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=8.2, weight="bold", color=ec if free else TEAL_D)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.4, color="#222")


def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=GREY))


row = [(0.1, "Rays", "8 posed views,\n4096 or 512 / step", False), (2.35, "Encoding", r"$\gamma(\mathbf{x})$" + "\n10 bands", False),
       (4.6, "Freq. mask", r"$\alpha_k(t)$: low" + "\nbands first", True), (6.85, "MLP", "8x256, skip at 5\n" + r"$\to(\sigma,\mathbf{c})$", False),
       (9.1, "Render", "64 coarse +\n128 fine samples", False), (11.35, "Loss", "photometric +\n" + r"$0.01\,\mathcal{L}_{occ}$ (first 20)", True)]
for x, t, s_, f in row:
    box(x, 2.75, 2.05, 1.55, t, s_, f)
for k in range(len(row) - 1):
    arrow(row[k][0] + 2.05, row[k + 1][0], 3.52)
ax.text(12.375, 4.62, "FreeNeRF", ha="center", fontsize=8, color="#C8642D", style="italic")
ax.text(5.625, 4.62, "FreeNeRF", ha="center", fontsize=8, color="#C8642D", style="italic")
for x, t, s_ in [(0.1, "Implementation A (nerfstudio)", "vanilla-nerf reused; mask, occlusion, RegNeRF term,\nevaluator implemented; 7k it x 4096 rays, AMP, seeds 0-2"),
                 (7.15, "Implementation B (plain PyTorch)", "no framework code; softplus density, finite intervals;\n75k it x 512 rays, seed 42, same split and test views")]:
    ax.add_patch(FancyBboxPatch((x, 0.15), 6.75, 1.95, boxstyle="round,pad=0.02,rounding_size=0.18", fc="white", ec=TEAL_D, lw=1.1))
    ax.text(x + 3.375, 1.68, t, ha="center", va="center", fontsize=8.6, weight="bold", color=TEAL_D)
    ax.text(x + 3.375, 0.82, s_, ha="center", va="center", fontsize=7.4, color="#222")
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print("wrote", OUT)
