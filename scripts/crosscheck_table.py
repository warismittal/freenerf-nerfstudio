#!/usr/bin/env python
"""Implementation B (plain PyTorch, crosscheck_pytorch/recovery, 75k updates x 512 rays, seed 42) results table, rebuilt from
committed files only:
  results/crosscheck_pytorch/runs/<scene>/<arm>/seed-42/eval/metrics.json      per-run held-out metrics (Kaggle output)
  crosscheck_pytorch/results/recovery/lego/seed-42/comparison.json             Lego arms + paired bootstrap (incl. dense)
  results/crosscheck_pytorch/comparison.json                                   cubes (personal) arms + paired bootstrap
Writes results/tables/crosscheck_table.md and results/tables/crosscheck_table.json.   python scripts/crosscheck_table.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RUNS = R / "crosscheck_pytorch" / "runs"
COMP = {"lego": ROOT / "crosscheck_pytorch/results/recovery/lego/seed-42/comparison.json",
        "personal": R / "crosscheck_pytorch/comparison.json"}
ARMS = [("dense-vanilla", "all views, vanilla"), ("sparse-vanilla", "8 views, vanilla"), ("sparse-regularized", "8 views, FreeNeRF")]
NAMES = {"lego": "Lego", "chair": "Chair", "personal": "Cubes (own)"}


def load(p):
    return json.loads(Path(p).read_text())


table = {}
for scene in ["lego", "chair", "personal"]:
    comp = None
    if scene in COMP and COMP[scene].exists():
        comp = next(s for s in load(COMP[scene])["scenes"] if s["scene"] == scene)
    rows = {}
    for arm, _ in ARMS:
        f = RUNS / scene / arm / "seed-42" / "eval" / "metrics.json"
        if f.exists():
            m = load(f)
            rows[arm] = {"psnr": m["mean"]["psnr"], "ssim": m["mean"]["ssim"], "lpips": m["mean"]["lpips"],
                         "views": m["train_views"], "train_psnr": m.get("training_views", {}).get("mean_psnr"), "src": str(f.relative_to(ROOT))}
        elif comp and arm in comp["arms"]:
            a = comp["arms"][arm]
            rows[arm] = {"psnr": a["psnr"]["mean"], "ssim": a["ssim"]["mean"], "lpips": a["lpips"]["mean"],
                         "views": comp["train_views"][arm], "train_psnr": None, "src": str(COMP[scene].relative_to(ROOT))}
    paired = comp["paired"]["psnr"] if comp else None
    table[scene] = {"arms": rows, "paired_psnr": paired}

md = ["Implementation B (plain PyTorch `crosscheck_pytorch/recovery`): 75,000 updates x 512 rays, softplus density, seed 42, one T4 per run.",
      "", "| Scene | Arm | Train views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train PSNR |", "|---|---|---|---|---|---|---|"]
for scene, t in table.items():
    for arm, label in ARMS:
        r = t["arms"].get(arm)
        if r is None:
            md.append(f"| {NAMES[scene]} | {label} | 8 | stopped early (not scored) | | | |")
            continue
        tp = f"{r['train_psnr']:.2f}" if r["train_psnr"] is not None else "-"
        md.append(f"| {NAMES[scene]} | {label} | {r['views']} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['lpips']:.3f} | {tp} |")
md += ["", "Paired bootstrap over held-out views (10,000 resamples, seed 42), conditional on one trained model per arm:", ""]
for scene, t in table.items():
    p = t["paired_psnr"]
    if p is None:
        a = t["arms"]
        if "dense-vanilla" in a and "sparse-vanilla" in a:
            md.append(f"- {NAMES[scene]}: dense advantage {a['dense-vanilla']['psnr'] - a['sparse-vanilla']['psnr']:.2f} dB; "
                      "FreeNeRF arm stopped early, so no recovery is reported.")
        continue
    md.append(f"- {NAMES[scene]}: dense advantage {p['gap']:.2f} dB [{p['gap_ci95'][0]:.2f}, {p['gap_ci95'][1]:.2f}]; "
              f"FreeNeRF gain {p['gain']:+.2f} dB [{p['gain_ci95'][0]:+.2f}, {p['gain_ci95'][1]:+.2f}]; "
              f"gap recovery {p['recovery_pct']:+.1f}% [{p['recovery_pct_ci95'][0]:+.1f}, {p['recovery_pct_ci95'][1]:+.1f}].")
(R / "tables").mkdir(exist_ok=True)
(R / "tables" / "crosscheck_table.md").write_text("\n".join(md) + "\n")
(R / "tables" / "crosscheck_table.json").write_text(json.dumps(table, indent=1))
print("\n".join(md))
