"""Collect every number the long report quotes into report/long/data.json (no number is typed by hand)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
nums = json.loads((ROOT / "report/generated/numbers.json").read_text())


def mean_test(p):
    d = json.loads(p.read_text())
    t = d["test"]
    m = {k: (sum(v) / len(v) if isinstance(v, list) and v else v) for k, v in t.items()}
    m["train_min"] = round(d.get("train_time_s", 0) / 60)
    m["omega_M"] = (d.get("diag") or {}).get("omega_M")
    return m


def cell(scene, arm, n=8, dense=False):
    for c in nums["cells"]:
        if c["scene"] == scene and c["arm"] == arm and (int(c["n"]) > 8 if dense else int(c["n"]) == n):
            return {k: c.get(k) for k in ("psnr", "psnr_sd", "ssim", "lpips_alex", "seeds", "omega_M", "n")}
    return None


def gap(scene, arm="D"):
    g = next((g for g in nums["gap"] if g["scene"] == scene and g["arm"] == arm), None)
    return None if g is None or g["rho_psnr"] != g["rho_psnr"] else g


out = {"iters": json.loads((R / "iters.json").read_text()), "cells": {}, "gaps": {}, "hyp": nums["hypotheses"],
       "verdict": nums["verdict"]}
for s in ("lego", "chair", "real", "drums"):
    for a in ("A", "B", "C", "D", "E", "Aprime"):
        c = cell(s, a)
        if c:
            out["cells"][f"{s}_{a}"] = c
        for n in (4, 16):
            c = cell(s, a, n)
            if c:
                out["cells"][f"{s}_{a}_n{n}"] = c
        g = gap(s, a)
        if g:
            out["gaps"][f"{s}_{a}"] = g
    c = cell(s, "A", dense=True)
    if c:
        out["cells"][f"{s}_dense"] = c
v1 = {}
for p in sorted((R / "real_v1_laptop").glob("real_*_s0.json")):
    v1[p.stem] = mean_test(p)
out["real_v1"] = v1
for name, p in (("colmap_v1", R / "real_v1_laptop/real_colmap_report.json"), ("colmap_v2", R / "real_colmap_report.json")):
    if p.exists():
        out[name] = json.loads(p.read_text())
# v2 counts as available only when its COLMAP report differs from v1's
out["has_v2"] = bool(out.get("colmap_v2")) and out.get("colmap_v2") != out.get("colmap_v1") and "real_D" in out["cells"]
out["n_runs"] = len(list((R / "runs").glob("*.json"))) + len(v1)
(Path(__file__).parent / "data.json").write_text(json.dumps(out, indent=1, default=float))
print("runs", out["n_runs"], "has_v2", out["has_v2"], "cells", sorted(out["cells"]))

# figure sizes for the .docx builder
from PIL import Image  # noqa: E402
HERE = Path(__file__).parent
paths = {"arch": "fig/pipeline.png", "method": "fig/trainstep.png", "kaggle": "fig/kaggle.png", "capture2": "fig/capture2_sheet.jpg",
         "ablation": "fig/ablation2.png", "capture_flow": "fig/capture.png", "mask": "fig/mask_schedule.png", "perview": "fig/perview.png",
         "rho": "fig/rho_forest.png", "scatter": "fig/psnr_lpips.png", "paired": "fig/paired_lego.png", "omega": "fig/omega.png",
         "budget": "fig/budget.png", "timeline": "fig/timeline.png", "evalflow": "fig/evalflow.png", "views": "fig/views.png", "qual_lego": "../../results/figures/R5_qualitative_lego.png",
         "qual_real_v1": "../../results/real_v1_laptop/R5_qualitative_real.png",
         "qual_real_v2": "../../results/figures/R5_qualitative_real.png", "gap": "../../results/figures/R1_gap_recovery.png",
         "cross": "../figures/crosscheck_lego.png", "teaser": "fig/teaser.png"}
figs = {}
for e in ("eq_render", "eq_pe", "eq_mask", "eq_occ", "eq_total", "eq_psnr", "eq_rho"):
    paths[e] = f"fig/{e}.png"
for k, p in paths.items():
    if (HERE / p).exists():
        w, h = Image.open(HERE / p).size
        figs[k] = {"path": p, "w": w, "h": h}
out["figs"] = figs
(HERE / "data.json").write_text(json.dumps(out, indent=1, default=float))
