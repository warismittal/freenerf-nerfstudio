"""All diagrams and charts for the long report and the deck, in one consistent style.

Diagrams are Graphviz; charts are Matplotlib and read the logged runs (results/runs, results/real_v1_laptop).
    python report/long/figs.py
"""
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
OUT = HERE / "fig"
OUT.mkdir(exist_ok=True)
INK, BEIGE, GREEN, ORANGE, GREY, LIGHT = "#262626", "#E4DDCF", "#2E5E4E", "#C8743C", "#8A847A", "#F4F0E8"
ARM_COL = {"A": GREY, "D": ORANGE, "B": GREEN, "C": "#6E8FA8", "E": "#8C5A8C", "dense": INK}
ARM_NAME = {"A": "Vanilla", "D": "FreeNeRF", "B": "Mask only", "C": "Occlusion only", "E": "RegNeRF smooth.", "dense": "All views"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "savefig.dpi": 220, "savefig.bbox": "tight"})


# ------------------------------------------------------------------ data
def load_runs():
    runs = []
    for p in sorted((RES / "runs").glob("*.json")):
        d = json.loads(p.read_text())
        runs.append(d)
    for p in sorted((RES / "real_v1_laptop").glob("real_*_s*.json")):
        d = json.loads(p.read_text())
        if "test" in d:
            d = dict(d, scene="desk", run_id=d["run_id"].replace("real_", "desk_"))
            runs.append(d)
    has_v2 = (RES / "real_colmap_report.json").exists() and (RES / "real_v1_laptop/real_colmap_report.json").exists() and \
        json.loads((RES / "real_colmap_report.json").read_text()) != json.loads((RES / "real_v1_laptop/real_colmap_report.json").read_text())
    out = []
    for d in runs:
        if d["scene"] == "real" and not has_v2:
            continue          # results/runs still hold the first capture; it is already counted as 'desk'
        if d["scene"] == "real":
            d = dict(d, scene="cubes")
        d["arm_key"] = "dense" if int(d["n"]) > 8 and d["arm"] == "A" else d["arm"]
        out.append(d)
    return out


SCENE_NAME = {"lego": "Lego", "chair": "Chair", "drums": "Drums", "desk": "Desk (ours)", "cubes": "Cubes (ours)"}


def mean(v):
    return float(np.mean(v)) if isinstance(v, list) else float(v)


# ------------------------------------------------------------------ diagrams
def dot(name, src):
    (OUT / f"{name}.dot").write_text(src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(OUT / f"{name}.dot"), "-o", str(OUT / f"{name}.png")], check=True)


NODE = 'node [shape=box, style="rounded,filled", fillcolor="#F4F0E8", color="#262626", fontname="Helvetica", fontsize=12, penwidth=1.2, margin="0.18,0.10"];'
EDGE = 'edge [color="#555555", arrowsize=0.7, penwidth=1.1, fontname="Helvetica", fontsize=10];'


def diagrams():
    dot("evalflow", f"""digraph G {{ rankdir=TB; nodesep=0.3; ranksep=0.3; {NODE} {EDGE}
  r [label="Exported test renders\\n(25 views x runs)"]; m [label="Per-view PSNR, SSIM, LPIPS"];
  p [label="Pair views across arms\\n(same seed, same view)"]; b1 [label="Resample seeds\\n(outer bootstrap)"]; b2 [label="Resample views\\n(inner bootstrap)"];
  rho [label="rho = (D - A) / (Dense - A)\\nfor each resample", fillcolor="#C8743C", fontcolor="white"];
  ci [label="2.5% / 97.5% percentiles\\n= 95% interval"]; h [label="Compare with pre-declared\\nthresholds (H1-H6)", shape=diamond, style="filled", fillcolor="#F4F0E8"];
  sup [label="supported", fillcolor="#2E5E4E", fontcolor="white"]; ref [label="refuted / unresolved", fillcolor="#262626", fontcolor="white"];
  r -> m -> p -> b1 -> b2 -> rho -> ci -> h; h -> sup [label="meets"]; h -> ref [label="misses"]; }}""")

    dot("pipeline", f"""digraph G {{ rankdir=LR; nodesep=0.35; ranksep=0.45; bgcolor="white"; {NODE} {EDGE}
  subgraph cluster0 {{ label="1  Data"; fontname="Helvetica-Bold"; style="rounded"; color="#2E5E4E";
    syn [label="NeRF-synthetic\\nLego, Chair, Drums"]; ph [label="Phone photos\\n(our scenes)"]; col [label="COLMAP\\nposes"];
    sp [label="Fixed split\\n8 train | 25 test", fillcolor="#2E5E4E", fontcolor="white"]; ph -> col -> sp; syn -> sp; }}
  subgraph cluster1 {{ label="2  Training (nerfstudio)"; fontname="Helvetica-Bold"; style="rounded"; color="#C8743C";
    a [label="A  Vanilla"]; d [label="D  FreeNeRF", fillcolor="#C8743C", fontcolor="white"]; bc [label="B, C  Ablations"]; dn [label="All-view\\nreference"]; }}
  subgraph cluster2 {{ label="3  Evaluation (evalkit)"; fontname="Helvetica-Bold"; style="rounded"; color="#262626";
    ex [label="Export renders\\nRGB, depth, opacity"]; me [label="PSNR  SSIM  LPIPS"]; rho [label="Gap recovery rho\\n+ paired bootstrap"]; }}
  rep [label="Tables, figures,\\nreport & slides", fillcolor="#262626", fontcolor="white"];
  sp -> a; sp -> d; sp -> bc; sp -> dn; a -> ex; d -> ex; bc -> ex; dn -> ex; ex -> me -> rho -> rep; }}""")

    dot("trainstep", f"""digraph G {{ rankdir=TB; nodesep=0.3; ranksep=0.32; {NODE} {EDGE}
  ray [label="Camera ray r(t) = o + t d"]; samp [label="64 coarse + 128 fine samples"]; pe [label="Positional encoding\\n10 bands (position), 4 (direction)"];
  mask [label="Frequency mask  m_k(t)\\nopen band k when t > k / (L * T)", fillcolor="#C8743C", fontcolor="white"];
  mlp [label="MLP  ->  density sigma, colour c"]; vr [label="Volume rendering  C(r) = sum w_i c_i"];
  lp [label="Photometric loss  ||C - C_gt||^2"]; occ [label="Occlusion loss  sum of sigma\\nover first M = 20 samples", fillcolor="#C8743C", fontcolor="white"];
  tot [label="L = L_photo + 0.01 L_occ", fillcolor="#262626", fontcolor="white"];
  ray -> samp -> pe -> mask -> mlp -> vr -> lp -> tot; mlp -> occ -> tot; }}""")

    dot("capture", f"""digraph G {{ rankdir=TB; nodesep=0.3; ranksep=0.4; {NODE} {EDGE}
  p [label="77 phone photos\\n2 loops around object"]; c [label="EXIF fix, centre crop,\\nresize to 800 px"];
  f [label="SIFT features\\n+ exhaustive matching"]; s [label="Incremental SfM\\n(pycolmap)", fillcolor="#2E5E4E", fontcolor="white"];
  q [label="Quality report\\nregistered, reprojection error"]; t [label="OpenCV -> OpenGL\\ncamera-to-world"];
  b [label="Blender layout\\n400 x 400"]; sp [label="8 train | pool | test\\nmanifests"];
  p -> c -> f -> s -> t -> b -> sp; s -> q [style=dashed]; }}""")

    dot("kaggle", f"""digraph G {{ rankdir=TB; nodesep=0.35; ranksep=0.3; {NODE} {EDGE}
  start [label="Kaggle notebook, 2x Tesla T4", fillcolor="#262626", fontcolor="white"]; pull [label="git pull + install"];
  ci [label="choose_iters.py\\nmeasure s/iter (AMP, NaN check)\\n-> one budget for all arms"]; plan [label="Plan in priority order\\nmain > real > ablation > seeds > extras"];
  done [label="Final checkpoint\\nalready on disk?", shape=diamond, style="filled", fillcolor="#F4F0E8"];
  skip [label="Skip training,\\nre-use checkpoint"]; train [label="Train on GPU 0 / GPU 1\\n(two shards in parallel)", fillcolor="#C8743C", fontcolor="white"];
  dl [label="Time left before\\ndeadline?", shape=diamond, style="filled", fillcolor="#F4F0E8"];
  stage [label="Export 4,096-ray chunks\\nmetrics, preview, PROGRESS.md"]; fin [label="Aggregate, figures,\\nvideos, results.zip", fillcolor="#2E5E4E", fontcolor="white"];
  start -> pull -> ci -> plan -> done; done -> skip [label="yes"]; done -> train [label="no"]; skip -> stage; train -> stage -> dl;
  dl -> done [label="yes, next run"]; dl -> fin [label="no / all done"]; }}""")


# ------------------------------------------------------------------ charts
def chart_mask():
    L, T = 10, 0.7
    t = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cm = plt.get_cmap("copper")
    for k in range(L):
        m = np.clip(t / T * L - k, 0, 1)
        ax.plot(t * 100, m + 0 * k, color=cm(k / (L - 1)), lw=1.8, label=f"band {k}" if k in (0, 4, 9) else None)
    ax.axvline(T * 100, color=INK, ls="--", lw=1)
    ax.text(T * 100 + 1, 0.5, "all bands open\nat 70% of training", fontsize=10)
    ax.set_xlabel("training progress (%)")
    ax.set_ylabel("mask value")
    ax.set_title("Frequency mask: low bands open first", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "mask_schedule.png")
    plt.close(fig)


def chart_perview(runs):
    scenes = [s for s in ("lego", "desk", "cubes") if any(r["scene"] == s for r in runs)]
    fig, axes = plt.subplots(1, len(scenes), figsize=(3.3 * len(scenes), 3.6), squeeze=False)
    for ax, s in zip(axes[0], scenes):
        groups = []
        for k in ("A", "D", "dense"):
            vals = [v for r in runs if r["scene"] == s and r["arm_key"] == k and int(r["seed"]) == 0 for v in r["test"]["psnr"]]
            if vals:
                groups.append((k, vals))
        bp = ax.boxplot([g[1] for g in groups], widths=0.55, patch_artist=True, showfliers=False)
        for patch, (k, _) in zip(bp["boxes"], groups):
            patch.set_facecolor(ARM_COL[k])
            patch.set_alpha(0.85)
        for med in bp["medians"]:
            med.set_color("white")
        for i, (k, v) in enumerate(groups):
            ax.scatter(np.random.default_rng(0).normal(i + 1, 0.05, len(v)), v, s=8, color=INK, alpha=0.5, zorder=3)
        ax.set_xticks(range(1, len(groups) + 1), [ARM_NAME[g[0]] for g in groups], fontsize=9)
        ax.set_title(SCENE_NAME[s], loc="left", fontweight="bold")
        ax.set_ylabel("PSNR per test view (dB)")
    fig.suptitle("Every held-out view, seed 0", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "perview.png")
    plt.close(fig)


def chart_rho():
    nums = json.loads((ROOT / "report/generated/numbers.json").read_text())
    rows = [g for g in nums["gap"] if g["rho_psnr"] is not None and g["rho_psnr"] == g["rho_psnr"]]
    desk = None
    v1 = {p.stem: json.loads(p.read_text()) for p in (RES / "real_v1_laptop").glob("real_*_s0.json")}
    if {"real_A_n8_s0", "real_D_n8_s0", "real_A_ndense_s0"} <= set(v1):
        m = {k: mean(v["test"]["psnr"]) for k, v in v1.items()}
        desk = (m["real_D_n8_s0"] - m["real_A_n8_s0"]) / (m["real_A_ndense_s0"] - m["real_A_n8_s0"])
    labels, vals, lo, hi, cols = [], [], [], [], []
    for g in rows:
        sc = "cubes" if g["scene"] == "real" else g["scene"]
        if sc == "cubes" and not (RES / "real_v1_laptop").exists():
            continue
        if sc == "cubes" and not chart_rho.has_v2:
            continue
        labels.append(f"{SCENE_NAME.get(sc, sc)} · {ARM_NAME[g['arm']]}")
        vals.append(g["rho_psnr"]); lo.append(g["rho_psnr_lo"]); hi.append(g["rho_psnr_hi"]); cols.append(ARM_COL[g["arm"]])
    if desk is not None:
        labels.append("Desk (ours) · FreeNeRF"); vals.append(desk); lo.append(np.nan); hi.append(np.nan); cols.append(ARM_COL["D"])
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(labels) + 1.2))
    for yi, v, l, h, c in zip(y, vals, lo, hi, cols):
        if l == l:
            ax.plot([l, h], [yi, yi], color=c, lw=3, alpha=0.6, solid_capstyle="round")
        ax.scatter(v, yi, color=c, s=60, zorder=3, edgecolor="white")
        ax.text(v, yi - 0.32, f"{v:.2f}", ha="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(0.30, color=ORANGE, ls="--", lw=1)
    ax.text(0.305, -0.75, "target 0.30", color=ORANGE, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlabel("share of the sparse-to-dense PSNR gap recovered (rho)")
    ax.set_title("Gap recovery with 95% bootstrap intervals", loc="left", fontweight="bold", pad=12)
    ax.set_ylim(-1.0, y.max() + 0.6)
    fig.savefig(OUT / "rho_forest.png")
    plt.close(fig)


def chart_scatter(runs):
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    marks = {"lego": "o", "desk": "s", "cubes": "D", "chair": "x", "drums": "^"}
    for r in runs:
        if r["scene"] == "chair":
            continue
        ax.scatter(mean(r["test"]["psnr"]), mean(r["test"]["lpips_alex"]), color=ARM_COL.get(r["arm_key"], GREY),
                   marker=marks.get(r["scene"], "o"), s=55, edgecolor="white", linewidth=0.6)
    for k in ("A", "D", "B", "C", "E", "dense"):
        if any(r["arm_key"] == k for r in runs):
            ax.scatter([], [], color=ARM_COL[k], label=ARM_NAME[k], s=40)
    for s, m in marks.items():
        if any(r["scene"] == s for r in runs) and s != "chair":
            ax.scatter([], [], marker=m, color=INK, label=SCENE_NAME[s], s=30)
    ax.set_xlabel("PSNR (dB)  ↑")
    ax.set_ylabel("LPIPS  ↓")
    ax.set_title("Every run: fidelity vs perceptual error", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.savefig(OUT / "psnr_lpips.png")
    plt.close(fig)


def chart_paired(runs):
    a = next((r for r in runs if r["run_id"] == "lego_A_n8_s0"), None)
    d = next((r for r in runs if r["run_id"] == "lego_D_n8_s0"), None)
    if not (a and d):
        return
    diff = np.array(d["test"]["psnr"]) - np.array(a["test"]["psnr"])
    order = np.argsort(diff)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar(range(len(diff)), diff[order], color=[ORANGE if v > 0 else GREY for v in diff[order]])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("held-out Lego views, sorted")
    ax.set_ylabel("PSNR(FreeNeRF) − PSNR(vanilla)")
    ax.set_title(f"FreeNeRF is better on {int((diff > 0).sum())} of {len(diff)} views", loc="left", fontweight="bold")
    fig.savefig(OUT / "paired_lego.png")
    plt.close(fig)


def chart_omega(runs):
    pairs = []
    for s in ("lego", "desk", "cubes", "drums"):
        a = next((r for r in runs if r["scene"] == s and r["arm_key"] == "A" and int(r["seed"]) == 0), None)
        d = next((r for r in runs if r["scene"] == s and r["arm_key"] == "D" and int(r["seed"]) == 0), None)
        if a and d and a.get("diag") and d.get("diag"):
            pairs.append((SCENE_NAME[s], a["diag"]["omega_M"], d["diag"]["omega_M"]))
    if not pairs:
        return
    x = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(x - 0.18, [p[1] for p in pairs], 0.36, color=GREY, label="Vanilla")
    ax.bar(x + 0.18, [p[2] for p in pairs], 0.36, color=ORANGE, label="FreeNeRF")
    for i, p in enumerate(pairs):
        ax.text(i - 0.18, p[1] + 0.005, f"{p[1]:.3f}", ha="center", fontsize=9)
        ax.text(i + 0.18, p[2] + 0.005, f"{p[2]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [p[0] for p in pairs])
    ax.set_ylabel("rendering weight in first 20 samples")
    ax.set_title("Near-camera wall (Ω_M): removed by FreeNeRF", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(OUT / "omega.png")
    plt.close(fig)


def chart_ablation(runs):
    vals = []
    for k in ("A", "C", "B", "D", "E"):
        v = [mean(r["test"]["psnr"]) for r in runs if r["scene"] == "lego" and r["arm_key"] == k and int(r["n"]) == 8]
        if v:
            vals.append((k, np.mean(v), np.std(v) if len(v) > 1 else 0))
    dense = [mean(r["test"]["psnr"]) for r in runs if r["scene"] == "lego" and r["arm_key"] == "dense"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.bar([ARM_NAME[k].replace(" ", "\n") for k, _, _ in vals], [m for _, m, _ in vals], yerr=[s for _, _, s in vals], capsize=4,
           color=[ARM_COL[k] for k, _, _ in vals], width=0.6)
    for i, (_, m, _) in enumerate(vals):
        ax.text(i + 0.32, m + 0.08, f"{m:.2f}", ha="left", fontsize=9)
    if dense:
        ax.axhline(dense[0], color=INK, ls="--", lw=1)
        ax.text(len(vals) - 0.5, dense[0] - 0.1, f"all 100 views  {dense[0]:.2f}", ha="right", va="top", fontsize=9)
    ax.set_ylim(min(m for _, m, _ in vals) - 1.0, (dense[0] if dense else 0) + 0.5)
    ax.set_ylabel("Lego PSNR at 8 views (dB)")
    ax.set_title("Ablation: the frequency mask carries the gain", loc="left", fontweight="bold")
    fig.savefig(OUT / "ablation2.png")
    plt.close(fig)


def chart_views(runs):
    pts = {}
    for r in runs:
        if r["scene"] == "lego" and r["arm_key"] in ("A", "D") and int(r["seed"]) == 0:
            pts.setdefault(r["arm_key"], []).append((int(r["n"]), mean(r["test"]["psnr"])))
    if not any(len(v) > 1 for v in pts.values()):
        return False
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for k, v in pts.items():
        v.sort()
        ax.plot([p[0] for p in v], [p[1] for p in v], marker="o", color=ARM_COL[k], label=ARM_NAME[k], lw=2)
    dense = [mean(r["test"]["psnr"]) for r in runs if r["scene"] == "lego" and r["arm_key"] == "dense"]
    if dense:
        ax.axhline(dense[0], color=INK, ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16], ["4", "8", "16"])
    ax.set_xlabel("input views")
    ax.set_ylabel("Lego PSNR (dB)")
    ax.set_title("More views or a regulariser?", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(OUT / "views.png")
    plt.close(fig)
    return True


def chart_budget(runs):
    rows = sorted([(r["run_id"], r.get("train_time_s", 0) / 60) for r in runs if r.get("train_time_s")], key=lambda x: x[0])
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(rows) + 1.0))
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=GREEN)
    ax.set_xlabel("training time on a Tesla T4 (minutes)")
    ax.set_title(f"Compute budget: {len(rows)} runs, {sum(r[1] for r in rows) / 60:.1f} GPU-hours of training", loc="left", fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    fig.savefig(OUT / "budget.png")
    plt.close(fig)


def chart_timeline():
    ev = [("Oct", "Proposal, mapping,\nflowcharts"), ("20 Nov", "PyTorch cross-check\n(Tanishq's PC)"), ("23 Nov", "nerfstudio method\n+ evaluation kit"),
          ("24 Nov", "Desk capture,\n14 Kaggle runs"), ("25 Nov", "Cubes capture,\novernight runs"), ("25 Nov", "Report and\nslides")]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    ax.axhline(0, color=INK, lw=1.5)
    for i, (d, t) in enumerate(ev):
        ax.scatter(i, 0, s=160, color=ORANGE if i in (1, 4) else GREEN, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(i, 0.35, d, ha="center", fontsize=10, fontweight="bold")
        ax.text(i, -0.35, t, ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.6, len(ev) - 0.4); ax.set_ylim(-1.4, 0.8); ax.axis("off")
    ax.set_title("Project timeline (from git history, file and photo timestamps)", loc="left", fontweight="bold", fontsize=11)
    fig.savefig(OUT / "timeline.png")
    plt.close(fig)


EQUATIONS = {
    "eq_render": r"$\hat{C}(\mathbf{r})=\sum_{i=1}^{N} w_i\,\mathbf{c}_i,\quad w_i=T_i\,(1-e^{-\sigma_i\delta_i}),\quad T_i=\exp\left(-\sum_{j<i}\sigma_j\delta_j\right)$",
    "eq_pe": r"$\gamma(x)=\left[x,\ \sin(2^{0}\pi x),\ \cos(2^{0}\pi x),\ \ldots,\ \sin(2^{L-1}\pi x),\ \cos(2^{L-1}\pi x)\right]$",
    "eq_mask": r"$\gamma'(x)=\gamma(x)\odot\alpha(t),\qquad \alpha_k(t)=\mathrm{clip}\left(\frac{t\,L}{T}-k,\ 0,\ 1\right),\qquad T=0.7\,t_{\max}$",
    "eq_occ": r"$\mathcal{L}_{occ}=\frac{1}{K}\sum_{\mathbf{r}}\ \sum_{k=1}^{M}\sigma_k(\mathbf{r}),\qquad M=20$",
    "eq_total": r"$\mathcal{L}=\sum_{\mathbf{r}}\left\|\hat{C}(\mathbf{r})-C(\mathbf{r})\right\|_2^2+\lambda\,\mathcal{L}_{occ},\qquad \lambda=0.01$",
    "eq_psnr": r"$\mathrm{PSNR}=10\,\log_{10}\frac{1}{\mathrm{MSE}},\qquad \mathrm{MSE}=\frac{1}{|P|}\sum_{p\in P}\left\|\hat{C}_p-C_p\right\|^2$",
    "eq_rho": r"$\rho=\frac{\mathrm{PSNR}_{D}-\mathrm{PSNR}_{A}}{\mathrm{PSNR}_{dense}-\mathrm{PSNR}_{A}},\qquad \Omega_M=\mathrm{mean}_{\mathbf{r}}\left[\sum_{i=1}^{M} w_i\right]$",
}


def equations():
    plt.rcParams["mathtext.fontset"] = "cm"
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=17)
        fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.06, transparent=False, facecolor="white")
        plt.close(fig)


def main():
    equations()
    chart_timeline()
    diagrams()
    runs = load_runs()
    chart_rho.has_v2 = any(r["scene"] == "cubes" for r in runs)
    chart_mask(); chart_perview(runs); chart_rho(); chart_scatter(runs); chart_paired(runs); chart_omega(runs)
    chart_ablation(runs); v = chart_views(runs); chart_budget(runs)
    print("figures in", OUT, "| runs", len(runs), "| views chart", v, "| cubes", chart_rho.has_v2)


if __name__ == "__main__":
    main()
