"""Teaser figure: one held-out Lego view, ground truth vs vanilla and FreeNeRF at 4 and 8 input views.

Panels are cropped from the evaluator's preview sheets; the per-view PSNR under each panel is read from the run JSON
(the same numbers the tables use).

    python scripts/make_teaser.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
VIEW_ROW, VIEW_IDX = 1, 12          # preview row 1 is test view 12
INK, ORANGE, GREY = "#262626", "#C8743C", "#8A847A"


def panel(run, col):
    im = Image.open(R / "previews" / f"{run}.png").convert("RGB")
    y0 = 28 + VIEW_ROW * 400 + 22
    return im.crop((col * 400 + 11, y0, col * 400 + 389, y0 + 378))


def view_psnr(run):
    d = json.loads((R / "runs" / f"{run}.json").read_text())
    return d["test"]["psnr"][VIEW_IDX]


def main():
    cols = [("lego_A_n4_s0", 0, "Ground truth", None, INK),
            ("lego_A_n4_s0", 1, "Vanilla, 4 views", "lego_A_n4_s0", GREY),
            ("lego_D_n4_s0", 1, "FreeNeRF, 4 views", "lego_D_n4_s0", ORANGE),
            ("lego_A_n8_s0", 1, "Vanilla, 8 views", "lego_A_n8_s0", GREY),
            ("lego_D_n8_s0", 1, "FreeNeRF, 8 views", "lego_D_n8_s0", ORANGE)]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"]})
    fig, axes = plt.subplots(1, 5, figsize=(10.0, 2.55), dpi=300, gridspec_kw={"wspace": 0.04})
    for ax, (run, col, title, prun, colr) in zip(axes, cols):
        ax.imshow(panel(run, col))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#D8D2C6"); sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=11, color=INK, pad=4)
        if prun:
            ax.text(0.5, -0.07, f"{view_psnr(prun):.2f} dB", transform=ax.transAxes, ha="center", va="top",
                    fontsize=11, color=colr, fontweight="bold")
        if colr == ORANGE:
            ax.add_patch(Rectangle((0, -0.015), 1, 0.012, transform=ax.transAxes, color=ORANGE, clip_on=False))
    fig.savefig(ROOT / "report/figures/teaser.png", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(ROOT / "report/long/fig/teaser.png", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    print("wrote report/figures/teaser.png")


if __name__ == "__main__":
    main()
