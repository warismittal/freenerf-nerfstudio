"""Presentation deck in an editorial beige/black style (10 slides, every font >= 24 pt).

Numbers come from report/generated/numbers.json and results/runs/*.json, so the deck cannot disagree with the report.

    python scripts/make_deck.py --out results/UCS532_P16_slides.pptx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
BEIGE, DARK, INK, LIGHT, MID = (RGBColor(0xE4, 0xDD, 0xCF), RGBColor(0x26, 0x26, 0x26),
                                RGBColor(0x1E, 0x1E, 0x1E), RGBColor(0xEE, 0xE8, 0xDC), RGBColor(0x6B, 0x66, 0x5E))
HEAD, BODY = "Impact", "Arial"
MIN_PT = 24


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=26, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = line
        r.font.size, r.font.name, r.font.bold = Pt(size), font, bold
        r.font.color.rgb = color
    return tb


def title(slide, s, color=INK, size=60, y=0.45):
    return text(slide, 0.7, y, 11.5, 1.2, s.upper(), size=size, color=color, font=HEAD)


def picture(slide, path, x, y, w=None, h=None):
    if path and Path(path).exists():
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                        width=Inches(w) if w else None, height=Inches(h) if h else None)
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w or 4), Inches(h or 3))
    box.fill.solid()
    box.fill.fore_color.rgb = DARK
    box.line.fill.background()
    text(slide, x + 0.2, y + (h or 3) / 2 - 0.4, (w or 4) - 0.4, 0.8, "pending", 24, LIGHT, align=PP_ALIGN.CENTER)


def stat(slide, x, y, big, small, color=INK, sub=MID):
    text(slide, x, y, 3.0, 1.1, big, 54, color, HEAD)
    text(slide, x, y + 1.05, 3.0, 1.0, small, 24, sub)


def circle_num(slide, x, y, n, fill=LIGHT, fg=DARK):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.9), Inches(0.9))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    tf = c.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run()
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    r.text, r.font.size, r.font.name, r.font.color.rgb = f"{n:02d}", Pt(26), HEAD, fg


def _mean(t):
    return {k: (sum(v) / len(v) if isinstance(v, list) and v else v) for k, v in t.items()}


def load(results: Path):
    nums = json.loads((ROOT / "report/generated/numbers.json").read_text())
    runs = {}
    for p in (results / "runs").glob("*.json"):
        d = json.loads(p.read_text())
        runs[d["run_id"]] = _mean(d["test"])
    v1 = {}
    for p in (results / "real_v1_laptop").glob("real_*.json"):
        d = json.loads(p.read_text())
        if "test" in d:
            v1[d["run_id"]] = _mean(d["test"])
    return nums, runs, v1


def cell(nums, scene, arm, dense=False):
    for c in nums["cells"]:
        if c["scene"] == scene and c["arm"] == arm and ((int(c["n"]) > 8) == dense) and (dense or int(c["n"]) == 8):
            return c
    return None


def gap(nums, scene, arm="D"):
    return next((g for g in nums["gap"] if g["scene"] == scene and g["arm"] == arm), None)


def ablation_chart(nums, path):
    arms = [("A", "Vanilla"), ("C", "Occlusion\nonly"), ("B", "Mask\nonly"), ("D", "FreeNeRF\n(both)")]
    vals = [(lab, cell(nums, "lego", a)) for a, lab in arms]
    vals = [(lab, c["psnr"]) for lab, c in vals if c]
    dense = cell(nums, "lego", "A", dense=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    fig.patch.set_facecolor("#E4DDCF")
    ax.set_facecolor("#E4DDCF")
    ax.bar([v[0] for v in vals], [v[1] for v in vals], color=["#8A847A", "#8A847A", "#262626", "#262626"], width=0.62)
    for i, (_, v) in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=17, color="#1E1E1E")
    lo = min(v for _, v in vals) - 0.8
    if dense:
        ax.axhline(dense["psnr"], color="#1E1E1E", ls="--", lw=1.4)
        ax.text(3.4, dense["psnr"] - 0.08, f"100 views {dense['psnr']:.1f}", ha="right", va="top", fontsize=15)
    ax.set_ylim(lo, (dense["psnr"] if dense else max(v for _, v in vals)) + 0.4)
    ax.set_ylabel("Lego PSNR (dB), 8 views", fontsize=15)
    ax.tick_params(labelsize=15)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def build(results: Path, out: Path):
    nums, runs, v1 = load(results)
    it = json.loads((results / "iters.json").read_text())
    work = out.parent / "deck_assets"
    work.mkdir(parents=True, exist_ok=True)
    ablation_chart(nums, work / "ablation.png")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    la, ld, lden, gl = cell(nums, "lego", "A"), cell(nums, "lego", "D"), cell(nums, "lego", "A", True), gap(nums, "lego")
    ra, rd, gr = cell(nums, "real", "A"), cell(nums, "real", "D"), gap(nums, "real")
    nruns = len(runs) + len(v1)

    # 1 title
    s = prs.slides.add_slide(blank)
    bg(s, DARK)
    text(s, 0.7, 0.5, 8, 0.6, "UCS532 COMPUTER VISION  ·  TOPIC 16", 24, LIGHT)
    text(s, 0.7, 1.4, 12, 2.0, "SPARSE-VIEW NERF", 110, LIGHT, HEAD)
    text(s, 0.7, 3.25, 12, 1.2, "WITH A FREQUENCY PRIOR", 54, LIGHT, HEAD)
    text(s, 0.7, 5.5, 4.2, 1.2, ["Waris", "1024170155"], 24, LIGHT)
    text(s, 4.9, 5.5, 4.2, 1.2, ["Tanishq", "1024170156"], 24, LIGHT)
    text(s, 9.1, 5.5, 4.0, 1.2, ["Guide", "Dr. Shailendra Tiwari"], 24, LIGHT)

    # 2 problem
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "The problem")
    text(s, 0.7, 2.0, 6.0, 4.5, ["100 photos: NeRF renders sharp new views.",
                                  "8 photos: it fits them, then fails from new angles - floaters, haze.",
                                  "Our question: how much of that gap does one regulariser win back?"], 28)
    picture(s, results / "previews/lego_A_n8_s0.png", 7.4, 1.7, h=4.3)
    text(s, 7.0, 6.25, 5.9, 0.9, "Vanilla NeRF, 8 views: truth | render | depth", 24, MID)

    # 3 approach
    s = prs.slides.add_slide(blank)
    bg(s, DARK)
    title(s, "Our approach", LIGHT)
    items = [("Frequency mask", "open positional-encoding bands slowly, over 70% of training"),
             ("Occlusion loss", "penalise density in the first 20 samples of each ray"),
             ("Fair protocol", "same split, budget and seeds for every arm"),
             ("Our own scenes", "phone photos posed with COLMAP")]
    for i, (h, b) in enumerate(items):
        x, y = 0.7 + (i % 2) * 6.2, 2.0 + (i // 2) * 2.4
        circle_num(s, x, y, i + 1)
        text(s, x + 1.15, y - 0.05, 4.9, 0.6, h, 28, LIGHT, bold=True)
        text(s, x + 1.15, y + 0.6, 4.9, 1.4, b, 24, LIGHT)

    # 4 setup
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "Experiment setup")
    stat(s, 0.7, 2.1, "8", "input views (DietNeRF split)")
    stat(s, 3.9, 2.1, "25", "held-out test views")
    stat(s, 7.1, 2.1, f"{int(it['iters']):,}", "iterations per run, AMP")
    stat(s, 10.3, 2.1, f"{nruns}", "logged, seeded runs")
    text(s, 0.7, 4.9, 12, 2.0, ["Kaggle 2x Tesla T4, one run per GPU, resumable.",
                                 "Metric: rho = share of the 8-to-100-view PSNR gap recovered, with bootstrap 95% CI."], 26)

    # 5 results
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "Main result")
    if gl:
        stat(s, 0.7, 2.0, f"{gl['rho_psnr']:.2f}", f"Lego rho  [{gl['rho_psnr_lo']:.2f}, {gl['rho_psnr_hi']:.2f}]")
    if la and ld:
        text(s, 0.7, 4.3, 5.2, 1.6, [f"Lego: {la['psnr']:.2f} -> {ld['psnr']:.2f} dB", f"100 views: {lden['psnr']:.2f} dB"], 26)
    if gr and ra and rd:
        stat(s, 6.9, 2.0, f"{gr['rho_psnr']:.2f}", f"Our scene rho  [{gr['rho_psnr_lo']:.2f}, {gr['rho_psnr_hi']:.2f}]")
        text(s, 6.9, 4.3, 6.0, 1.6, [f"Our scene: {ra['psnr']:.2f} -> {rd['psnr']:.2f} dB",
                                     f"LPIPS {ra['lpips_alex']:.3f} -> {rd['lpips_alex']:.3f}"], 26)
    text(s, 0.7, 6.25, 12, 0.8, "A real gain, smaller than the paper's: pre-declared target rho >= 0.30 was not met.", 24, MID)

    # 6 ablation
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "Which half does the work?")
    picture(s, work / "ablation.png", 0.7, 1.75, h=5.3)
    text(s, 8.3, 2.2, 4.6, 4.5, ["The frequency mask carries the gain.",
                                  "The occlusion loss alone adds almost nothing.",
                                  "Single seed for B and C."], 26)

    # 7 qualitative
    s = prs.slides.add_slide(blank)
    bg(s, DARK)
    title(s, "What the model sees", LIGHT)
    picture(s, results / "figures/R5_qualitative_lego.png", 0.7, 1.7, h=4.8)
    text(s, 9.2, 1.9, 3.8, 4.8, ["Truth, A, D, B, C.", "Rows: colour, depth, opacity.",
                                  "Floaters in A and C disappear with the mask."], 24, LIGHT)

    # 8 own scenes
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "Our own scenes")
    picture(s, results / "real_v1_laptop/R5_qualitative_real.png", 0.7, 1.8, h=4.1)
    v2 = results / "figures/R5_qualitative_real.png"
    picture(s, v2 if ra is not None else None, 6.9, 1.8, h=4.1, w=None if ra is not None else 4.1)
    a1, d1 = v1.get("real_A_n8_s0"), v1.get("real_D_n8_s0")
    text(s, 0.7, 6.05, 6.0, 1.0, f"Desk, 62/76 posed: {a1['psnr']:.1f} -> {d1['psnr']:.1f} dB" if a1 and d1 else "Desk scene", 24, MID)
    text(s, 6.9, 6.05, 6.0, 1.0, f"Cubes: {ra['psnr']:.1f} -> {rd['psnr']:.1f} dB" if ra and rd else "Cubes scene", 24, MID)

    # 9 lessons
    s = prs.slides.add_slide(blank)
    bg(s, BEIGE)
    title(s, "What we learned")
    rows = [("Chair collapsed in every arm", "even with 100 views and a random background"),
            ("Budget shapes the result", f"{int(it['iters']):,} iterations on a free T4, not the paper's schedule"),
            ("Second code base agrees", "our plain PyTorch NeRF shows the same floater removal")]
    for i, (h, b) in enumerate(rows):
        y = 2.0 + i * 1.6
        circle_num(s, 0.7, y, i + 1, DARK, LIGHT)
        text(s, 1.85, y - 0.05, 10.8, 0.6, h, 28, INK, bold=True)
        text(s, 1.85, y + 0.6, 10.8, 0.8, b, 24, MID)

    # 10 end
    s = prs.slides.add_slide(blank)
    bg(s, DARK)
    text(s, 0.7, 1.0, 12, 2.2, "THANK YOU", 120, LIGHT, HEAD)
    text(s, 0.7, 3.5, 12, 2.6, ["Waris & Tanishq: design, capture, PyTorch implementation, debugging, analysis",
                                 "AI assistance (declared): nerfstudio code, Kaggle runs, drafting help",
                                 "github.com/warismittal/freenerf-nerfstudio"], 24, LIGHT)
    return prs


def check(prs):
    bad = [(i + 1, r.font.size.pt) for i, s in enumerate(prs.slides) for sh in s.shapes if sh.has_text_frame
           for p in sh.text_frame.paragraphs for r in p.runs if r.font.size is not None and r.font.size.pt < MIN_PT]
    assert len(prs.slides) <= 10, "brief: at most 10 slides"
    assert not bad, f"fonts below {MIN_PT} pt: {bad}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results/UCS532_P16_slides.pptx"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    prs = build(Path(a.results), out)
    check(prs)
    prs.save(out)
    print(f"wrote {out} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
