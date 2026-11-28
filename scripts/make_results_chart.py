#!/usr/bin/env python
"""Report figure with the two headline graphs, built only from committed result tables:
  (a) Lego test PSNR against the number of training views (Implementation A, from results/tables/summary.csv)
  (b) share of the sparse-view gap recovered (rho) with paired-bootstrap 95% intervals, for every arm of
      Implementation A (results/tables/gap_recovery.csv) and for Implementation B (results/tables/pytorch_nerf_table.json)
    python scripts/make_results_chart.py      -> report/figures/results_chart.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"
OUT = ROOT / "report/figures/results_chart.png"
TEAL_D, TEAL, ORANGE, GREY = "#0E5E6F", "#1B7F8E", "#C8642D", "#8A8A8A"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})

summary = pd.read_csv(T / "summary.csv")
lego = summary[summary.scene == "lego"]
psnr = lambda arm, n: float(lego[(lego.arm == arm) & (lego.n == n)].psnr.iloc[0])
dense = psnr("A", 100)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.2), dpi=300, gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.85})
views = [4, 8]
a1.plot(views, [psnr("A", v) for v in views], "s--", color=GREY, lw=1.4, ms=4, mfc="white", label="vanilla NeRF")
a1.plot(views, [psnr("D", v) for v in views], "o-", color=ORANGE, lw=1.6, ms=4, label="FreeNeRF")
a1.axhline(dense, color=TEAL_D, lw=0.9, ls=":")
a1.text(4.05, dense + 0.6, f"all 100 views: {dense:.2f} dB", color=TEAL_D, fontsize=7.5)
a1.text(4.12, psnr("A", 4) - 1.2, f"{psnr('A', 4):.2f}", color=GREY, fontsize=7.5)
a1.text(4.05, psnr("D", 4) + 1.0, f"{psnr('D', 4):.2f}", color=ORANGE, fontsize=7.5)
a1.text(8.12, psnr("A", 8) - 1.6, f"{psnr('A', 8):.2f}", color=GREY, fontsize=7.5)
a1.text(7.9, psnr("D", 8) + 0.6, f"{psnr('D', 8):.2f}", color=ORANGE, fontsize=7.5, ha="right")
a1.set_xticks(views); a1.set_xlim(3.5, 8.9); a1.set_ylim(7, 28)
a1.set_xlabel("training views"); a1.set_ylabel("Lego test PSNR (dB)")
a1.legend(frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.3), fontsize=7.5); a1.set_title("(a) quality against views (A)", fontsize=8.5)

gap = pd.read_csv(T / "gap_recovery.csv")
names = {"B": "A: mask only", "C": "A: occlusion only", "D": "A: FreeNeRF", "E": "A: RegNeRF smooth."}
rows = [(names[r.arm], r.rho_psnr, r.rho_psnr_lo, r.rho_psnr_hi, ORANGE if r.arm == "D" else TEAL)
        for r in gap[gap.scene == "lego"].itertuples() if r.arm in names]
b = json.loads((T / "pytorch_nerf_table.json").read_text())
for scene, label in [("lego", "B: FreeNeRF, Lego"), ("personal", "B: FreeNeRF, cubes")]:
    p = b[scene]["paired_psnr"]
    rows.append((label, p["recovery_pct"] / 100, p["recovery_pct_ci95"][0] / 100, p["recovery_pct_ci95"][1] / 100, TEAL_D))
for i, (lab, m, lo, hi, c) in enumerate(rows):
    y = len(rows) - 1 - i
    a2.plot([lo, hi], [y, y], color=c, lw=1.6)
    a2.plot(m, y, "o", color=c, ms=4.5)
    a2.text(0.66, y, f"{m:+.2f}", va="center", ha="right", fontsize=7.5, color=c)
a2.axvline(0, color="black", lw=0.7)
a2.axvline(0.30, color=ORANGE, lw=0.9, ls="--")
a2.text(0.29, len(rows) - 0.45, "target 0.30", color=ORANGE, fontsize=7.5, ha="right")
a2.set_yticks(range(len(rows))); a2.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5)
a2.set_xlim(-1.15, 0.7); a2.set_ylim(-0.6, len(rows) - 0.1)
a2.set_xlabel(r"gap recovered $\rho$ (Lego, 8 views unless noted), 95% CI")
a2.set_title("(b) share of the gap recovered", fontsize=8.5)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print("wrote", OUT)
