#!/usr/bin/env python
"""Table of the independent PyTorch implementation (crosscheck_pytorch/, 75k steps, seed 42), built from its committed
evaluation files results/crosscheck_pytorch/runs/<scene>/<arm>/seed-42/eval/metrics.json and the paired bootstrap in
results/crosscheck_pytorch/comparison.json.   python scripts/crosscheck_table.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
D = R / "crosscheck_pytorch"
ARMS = [("dense-vanilla", "dense vanilla"), ("sparse-vanilla", "8-view vanilla"), ("sparse-regularized", "8-view FreeNeRF")]
NAMES = {"lego": "Lego", "chair": "Chair", "personal": "Cubes (own)"}

rows = ["| Scene | Arm | Train views | Test views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train PSNR |", "|---|---|---|---|---|---|---|---|"]
for scene in ["lego", "chair", "personal"]:
    for arm, label in ARMS:
        f = D / "runs" / scene / arm / "seed-42" / "eval" / "metrics.json"
        if not f.exists():
            rows.append(f"| {NAMES[scene]} | {label} | - | - | not in this repository | | | |")
            continue
        m = json.loads(f.read_text())
        t = m["mean"]
        tr = m.get("training_views", {}).get("mean_psnr")
        nt = len(m["frames"]) if isinstance(m["frames"], list) else m["frames"]
        trs = f"{tr:.2f}" if tr is not None else "-"
        rows.append(f"| {NAMES[scene]} | {label} | {m['train_views']} | {nt} | {t['psnr']:.2f} | {t['ssim']:.3f} | "
                    f"{t['lpips']:.3f} | {trs} |")
out = ["Independent PyTorch implementation, 75,000 steps x 512 rays, seed 42 (fixed), one T4 per run.", ""] + rows
c = json.loads((D / "comparison.json").read_text())
for s in c["scenes"]:
    p = s["paired"]["psnr"]
    out += ["", f"Paired bootstrap on {NAMES.get(s['scene'], s['scene'])} ({c['bootstrap_resamples']} resamples, seed {c['bootstrap_seed']}): "
            f"FreeNeRF gain {p['gain']:+.2f} dB [{p['gain_ci95'][0]:+.2f}, {p['gain_ci95'][1]:+.2f}], "
            f"gap recovery {p['recovery_pct']:.1f}% [{p['recovery_pct_ci95'][0]:.1f}, {p['recovery_pct_ci95'][1]:.1f}]."]
out += ["", "Lego's all-view reference run of this implementation is not among the committed logs, so no Lego gap is reported here.",
        "Chair's 8-view FreeNeRF run of this implementation was not completed."]
(R / "tables").mkdir(exist_ok=True)
(R / "tables" / "crosscheck_table.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
