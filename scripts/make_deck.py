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
FIG = ROOT / "report/long/fig"
# navy / white "creative studio" palette: BEIGE is the light slide background, DARK the navy one
BEIGE, DARK, INK, LIGHT, MID = (RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x1F, 0x35, 0x57),
                                RGBColor(0x1B, 0x24, 0x33), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x5B, 0x6B, 0x85))
SOFT, PALE = RGBColor(0xA9, 0xB8, 0xD6), RGBColor(0xE9, 0xED, 0xF3)
HEAD, BODY = "Arial", "Arial"
MIN_PT = 24


def _disc(slide, x, y, d, color):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = color
    c.line.fill.background()
    return c


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color
    if color == BEIGE:          # light slide: navy and soft-blue discs bleeding off the edges
        _disc(slide, 11.9, -0.9, 2.2, DARK)
        _disc(slide, -0.7, 6.6, 1.5, SOFT)
    else:                       # navy slide: lighter navy disc bottom-right
        _disc(slide, 11.6, 6.0, 2.4, RGBColor(0x2C, 0x46, 0x6E))


def circle_image(src, out, size=900, crop=None):
    from PIL import Image, ImageDraw
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    side = min(im.size)
    im = im.crop(((im.width - side) // 2, (im.height - side) // 2, (im.width + side) // 2, (im.height + side) // 2)).resize((size, size))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    out_im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out_im.paste(im, (0, 0), mask)
    out_im.save(out)
    return out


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


def title(slide, s, color=INK, size=44, y=0.5):
    tb = text(slide, 0.7, y, 11.0, 1.0, s, size=size, color=color, font=HEAD, bold=True)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.72), Inches(y + 1.0), Inches(0.9), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = SOFT if color == LIGHT else DARK
    bar.line.fill.background()
    return tb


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
    text(slide, x, y, 3.0, 1.1, big, 48, color, HEAD, bold=True)
    text(slide, x, y + 1.05, 3.0, 1.0, small, 24, sub)


def circle_num(slide, x, y, n, fill=SOFT, fg=DARK):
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


def cell(nums, scene, arm, dense=False, n=8):
    for c in nums["cells"]:
        if c["scene"] == scene and c["arm"] == arm and ((int(c["n"]) > 8) == dense) and (dense or int(c["n"]) == n):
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


def table_slide(slide, x, y, w, rows, col_w):
    from pptx.util import Emu
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.62 * len(rows)))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = DARK if i == 0 else (LIGHT if i % 2 else BEIGE)
            tf = c.text_frame
            tf.paragraphs[0].text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.size, r.font.name = Pt(24), BODY
            r.font.bold = i == 0
            r.font.color.rgb = LIGHT if i == 0 else INK
            tf.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER


def build(results: Path, out: Path):
    nums, runs, v1 = load(results)
    it = json.loads((results / "iters.json").read_text())
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    la, ld, lden, gl = cell(nums, "lego", "A"), cell(nums, "lego", "D"), cell(nums, "lego", "A", True), gap(nums, "lego")
    lb, lc, le = cell(nums, "lego", "B"), cell(nums, "lego", "C"), cell(nums, "lego", "E")
    a1, d1, n1 = v1.get("real_A_n8_s0"), v1.get("real_D_n8_s0"), v1.get("real_A_ndense_s0")
    v2 = json.loads((results / "real_colmap_report.json").read_text()) if (results / "real_colmap_report.json").exists() else None
    v1rep = json.loads((results / "real_v1_laptop/real_colmap_report.json").read_text()) if (results / "real_v1_laptop/real_colmap_report.json").exists() else None
    has_v2 = v2 is not None and v2 != v1rep
    ra, rd, rn, gr = (cell(nums, "real", "A"), cell(nums, "real", "D"), cell(nums, "real", "A", True), gap(nums, "real")) if has_v2 else (None,) * 4
    seeds = sorted({int(r.split("_s")[-1]) for r in runs if r.startswith("lego_A_n8")})
    I = f"{int(it['iters']):,}"

    # 1 title
    s = prs.slides.add_slide(blank)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BEIGE
    panel = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.5), Inches(4.6), Inches(6.5))
    panel.fill.solid(); panel.fill.fore_color.rgb = DARK; panel.line.fill.background()
    work = out.parent / "deck_assets"; work.mkdir(parents=True, exist_ok=True)
    hero = circle_image(results / "previews/lego_D_n8_s0.png", work / "hero.png", crop=(400, 0, 800, 400))
    _disc(s, 1.0, 1.0, 5.6, PALE)
    picture(s, hero, 1.2, 1.2, w=5.2)
    text(s, 7.2, 1.6, 6.0, 0.6, "UCS532  ·  PROBLEM 16", 24, MID)
    text(s, 7.2, 2.2, 6.0, 1.0, "Sparse-View NeRF", 48, INK, HEAD, bold=True)
    text(s, 7.2, 3.15, 6.0, 1.0, "with a Frequency Prior", 36, INK)
    text(s, 7.2, 4.5, 6.0, 1.6, ["Waris 1024170155  ·  Tanishq 1024170156", "Guide: Dr. Shailendra Tiwari"], 24, MID)

    # 2 problem
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "The problem")
    text(s, 0.7, 2.0, 6.2, 4.5, ["• 100 photos: NeRF renders sharp new views",
                                  "• 8 photos: fits them, fails elsewhere",
                                  "• Floaters, haze, walls at the camera",
                                  "• Question: how much of the gap does one regulariser recover?"], 28)
    picture(s, results / "previews/lego_A_n8_s0.png", 7.4, 1.7, h=4.3)
    text(s, 7.0, 6.25, 5.9, 0.9, "Vanilla, 8 views: truth | render | depth", 24, MID)

    # 3 baseline and the gap
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "Baseline and the gap")
    stat(s, 0.7, 1.9, f"{lden['psnr'] - la['psnr']:.2f} dB", f"Lego gap: {la['psnr']:.2f} vs {lden['psnr']:.2f}")
    if a1 and n1:
        stat(s, 0.7, 4.2, f"{n1['psnr'] - a1['psnr']:.2f} dB", f"Desk gap: {a1['psnr']:.2f} vs {n1['psnr']:.2f}")
    picture(s, FIG / "perview.png", 5.2, 1.8, w=7.8)
    text(s, 5.2, 6.4, 7.8, 0.8, "• Baseline: nerfstudio vanilla-nerf, same budget", 24, MID)

    # 4 method
    s = prs.slides.add_slide(blank); bg(s, DARK); title(s, "Method", LIGHT)
    items = [("Frequency mask", "open encoding bands linearly until 70% of training"),
             ("Occlusion loss", "0.01 x density of the first 20 samples per ray"),
             ("Implemented by us", "nerfstudio method, evaluator, capture pipeline"),
             ("Reused", "nerfstudio vanilla-nerf, COLMAP, LPIPS")]
    for i, (h, b) in enumerate(items):
        x, y = 0.7 + (i % 2) * 6.2, 2.0 + (i // 2) * 2.4
        circle_num(s, x, y, i + 1)
        text(s, x + 1.15, y - 0.05, 4.9, 0.6, h, 28, LIGHT, bold=True)
        text(s, x + 1.15, y + 0.6, 4.9, 1.4, b, 24, LIGHT)

    # 5 setup
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "Setup")
    stat(s, 0.7, 1.8, "8", "train views (DietNeRF)")
    stat(s, 3.9, 1.8, "25", "held-out test views")
    stat(s, 7.1, 1.8, I, "iterations, AMP")
    stat(s, 10.3, 1.8, f"{len(seeds)}", f"seeds ({', '.join(map(str, seeds))})")
    text(s, 0.7, 4.3, 12, 2.8, ["• Data: Lego, Chair, Drums + 2 scenes we captured",
                                 "• Metrics: PSNR, SSIM, LPIPS, gap recovery rho + bootstrap CI",
                                 f"• Hardware: Kaggle 2x Tesla T4, {it['s_per_iter']:.2f} s/iter"], 26)

    # 6 main table
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "Main table")
    rows = [["Scene", "Vanilla", "FreeNeRF", "All views", "rho"],
            ["Lego (PSNR)", f"{la['psnr']:.2f}", f"{ld['psnr']:.2f}", f"{lden['psnr']:.2f}", f"{gl['rho_psnr']:.2f}"],
            ["Lego (LPIPS)", f"{la['lpips_alex']:.3f}", f"{ld['lpips_alex']:.3f}", f"{lden['lpips_alex']:.3f}", "–"]]
    if a1 and d1 and n1:
        rows.append(["Desk (PSNR)", f"{a1['psnr']:.2f}", f"{d1['psnr']:.2f}", f"{n1['psnr']:.2f}",
                     f"{(d1['psnr'] - a1['psnr']) / (n1['psnr'] - a1['psnr']):.2f}"])
    if ra and rd:
        rows.append(["Cubes (PSNR)", f"{ra['psnr']:.2f}", f"{rd['psnr']:.2f}", "not run", "–"])
    l4a, l4d = cell(nums, "lego", "A", n=4), cell(nums, "lego", "D", n=4)
    if l4a and l4d:
        rows.append(["Lego, 4 views", f"{l4a['psnr']:.2f}", f"{l4d['psnr']:.2f}", f"{lden['psnr']:.2f}",
                     f"{(l4d['psnr'] - l4a['psnr']) / (lden['psnr'] - l4a['psnr']):.2f}"])
    table_slide(s, 0.7, 1.7, 11.9, rows, [3.1, 2.2, 2.2, 2.2, 2.2])
    text(s, 0.7, 6.5, 12, 0.8, f"• Lego rho 95% CI [{gl['rho_psnr_lo']:.2f}, {gl['rho_psnr_hi']:.2f}]; target 0.30 not met", 24, MID)

    # 7 ablation
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "Ablation")
    picture(s, FIG / "ablation2.png", 0.6, 1.8, w=7.5)
    text(s, 8.5, 2.0, 4.4, 4.8, [f"• Mask only: {lb['psnr']:.2f} dB", f"• Occlusion only: {lc['psnr']:.2f} dB",
                                  f"• Both: {ld['psnr']:.2f} dB"] + ([f"• RegNeRF smooth: {le['psnr']:.2f} dB"] if le else []) + ["• The mask does the work"], 26)

    # 8 failure cases
    s = prs.slides.add_slide(blank); bg(s, DARK); title(s, "Failure cases", LIGHT)
    picture(s, results / "previews/chair_D_n8_s0.png", 8.4, 1.6, h=4.6)
    text(s, 0.7, 2.0, 7.4, 4.8, ["• Chair, Drums: every arm learned an empty image",
                                  "• Random background did not fix it",
                                  f"• Lego LPIPS worse: {la['lpips_alex']:.3f} -> {ld['lpips_alex']:.3f}",
                                  "• Cubes: wall removed, geometry still wrong"], 26, LIGHT)

    # 9 extension
    s = prs.slides.add_slide(blank); bg(s, BEIGE); title(s, "Our extension")
    picture(s, results / "real_v1_laptop/R5_qualitative_real.png", 0.7, 1.75, h=3.6)
    if has_v2:
        picture(s, results / "figures/R5_qualitative_real.png", 4.4, 1.75, h=3.6)
    picture(s, FIG / "omega.png", 8.3, 1.9, w=4.6)
    text(s, 0.7, 5.6, 12, 1.6, ["• Desk and cubes: vanilla builds a wall at the camera, FreeNeRF removes it",
                                 "• Independent PyTorch NeRF agrees: floaters removed"], 24)

    # 10 limitations + repo
    s = prs.slides.add_slide(blank); bg(s, DARK); title(s, "Limitations", LIGHT)
    text(s, 0.7, 1.9, 12, 3.0, [f"• {I} iterations on a free T4, not the paper's schedule",
                                 "• One seed for ablations, sweep and real scenes",
                                 "• Chair, Drums collapsed: one synthetic scene for H2",
                                 "• No 16-view point, no cubes dense reference"], 26, LIGHT)
    text(s, 0.7, 5.0, 12, 2.3, ["github.com/warismittal/freenerf-nerfstudio",
                                 "Waris & Tanishq (equal): design, capture, PyTorch impl., analysis",
                                 "AI assistance (declared): nerfstudio code, Kaggle runs, drafting help"], 24, LIGHT)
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
