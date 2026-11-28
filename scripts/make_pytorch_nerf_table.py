#!/usr/bin/env python
"""Implementation B (plain PyTorch, pytorch_nerf/recovery, 75k updates x 512 rays, seed 42) results table, rebuilt from
committed files only:
  results/pytorch_nerf/runs/<scene>/<arm>/seed-42/eval/metrics.json      per-run held-out metrics (Kaggle output)
  pytorch_nerf/results/recovery/lego/seed-42/comparison.json             Lego arms + paired bootstrap (incl. dense)
  results/pytorch_nerf/comparison.json                                   cubes (personal) arms + paired bootstrap
Writes results/tables/pytorch_nerf_table.md and results/tables/pytorch_nerf_table.json.   python scripts/pytorch_nerf_table.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RUNS = R / "pytorch_nerf" / "runs"
COMP = {"lego": ROOT / "pytorch_nerf/results/recovery/lego/seed-42/comparison.json",
        "personal": R / "pytorch_nerf/comparison.json"}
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

md = ["Implementation B (plain PyTorch `pytorch_nerf/recovery`): 75,000 updates x 512 rays, softplus density, seed 42, one T4 per run.",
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
              f"FreeNeRF gain {p['gain']:+.2f} dB [{p['gain_ci95'][0]:+.3f}, {p['gain_ci95'][1]:+.3f}]; "
              f"gap recovery {p['recovery_pct']:+.1f}% [{p['recovery_pct_ci95'][0]:+.2f}, {p['recovery_pct_ci95'][1]:+.2f}].")
(R / "tables").mkdir(exist_ok=True)
(R / "tables" / "pytorch_nerf_table.md").write_text("\n".join(md) + "\n")
(R / "tables" / "pytorch_nerf_table.json").write_text(json.dumps(table, indent=1))
print("\n".join(md))

# ---- LaTeX for the report (report/generated/pytorch_nerf_table.tex, pytorch_nerf_numbers.tex); numbers are never typed by hand
G = ROOT / "report" / "generated"
G.mkdir(parents=True, exist_ok=True)
tex = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
       r"\caption{Implementation B (plain PyTorch, 75k updates, 512 rays, seed 42): held-out means; $\Delta$ = FreeNeRF $-$ vanilla at 8 views with paired 95\% interval.}",
       r"\label{tab:implB}", r"\resizebox{\columnwidth}{!}{\begin{tabular}{lcccc}\toprule",
       r"Scene & 100/64 views & 8 vanilla & 8 FreeNeRF & $\Delta$ PSNR \\ \midrule"]
mac = []
for scene, t in table.items():
    a = t["arms"]; p = t["paired_psnr"]
    d = f"{a['dense-vanilla']['psnr']:.2f}"; v = f"{a['sparse-vanilla']['psnr']:.2f}"
    f = f"{a['sparse-regularized']['psnr']:.2f}" if "sparse-regularized" in a else "stopped"
    dl = (f"${p['gain']:+.2f}$ {{\\scriptsize[{p['gain_ci95'][0]:+.3f}, {p['gain_ci95'][1]:+.3f}]}}" if p else "--")
    tex.append(f"{NAMES[scene].replace('(own)', '(ours)')} & {d} & {v} & {f} & {dl} \\\\")
    key = {"lego": "Lego", "chair": "Chair", "personal": "Cubes"}[scene]
    mac += [rf"\newcommand{{\B{key}Dense}}{{{d}}}", rf"\newcommand{{\B{key}Van}}{{{v}}}", rf"\newcommand{{\B{key}Free}}{{{f}}}",
            rf"\newcommand{{\B{key}Gap}}{{{a['dense-vanilla']['psnr'] - a['sparse-vanilla']['psnr']:.2f}}}"]
    if a["sparse-vanilla"].get("train_psnr"):
        mac.append(rf"\newcommand{{\B{key}VanTrain}}{{{a['sparse-vanilla']['train_psnr']:.2f}}}")
    if "sparse-regularized" in a and a["sparse-regularized"].get("train_psnr"):
        mac.append(rf"\newcommand{{\B{key}FreeTrain}}{{{a['sparse-regularized']['train_psnr']:.2f}}}")
    if p:
        mac += [rf"\newcommand{{\B{key}Gain}}{{{p['gain']:+.2f}}}",
                rf"\newcommand{{\B{key}Rec}}{{{p['recovery_pct']:+.1f}\%}}",
                rf"\newcommand{{\B{key}RecCI}}{{[{p['recovery_pct_ci95'][0]:+.2f}, {p['recovery_pct_ci95'][1]:+.2f}]\%}}"]
tex += [r"\bottomrule\end{tabular}}\end{table}"]
(G / "pytorch_nerf_table.tex").write_text("\n".join(tex) + "\n")
(G / "pytorch_nerf_numbers.tex").write_text("\n".join(mac) + "\n")
