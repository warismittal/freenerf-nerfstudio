"""Presentation deck: 10 slides in the brief's order, every font >= 24 pt, bullets only.

Design: warm editorial palette shared with the report's charts (charcoal ink, paper, burnt orange for FreeNeRF,
warm grey for vanilla), Georgia for display type and Arial for text, real renders cropped from our runs, and
native (editable) PowerPoint charts. Every number is read from report/generated/numbers.json and results/, so the
deck cannot disagree with the report.

    python scripts/make_deck.py --out results/UCS532_P16_slides.pptx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/long/fig"


def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


INK, INK2, PAPER, SAND = rgb("#1C1B19"), rgb("#2A2825"), rgb("#F4F0E8"), rgb("#E4DDCF")
ORANGE, GREY, GREEN, BLUE, PLUM = rgb("#C8743C"), rgb("#8A847A"), rgb("#2E5E4E"), rgb("#6E8FA8"), rgb("#8C5A8C")
MUTED, DIM, WHITE = rgb("#6B655C"), rgb("#A39C90"), rgb("#FFFFFF")
HEAD, BODY = "Georgia", "Arial"
MIN_PT = 24
W, H = 13.333, 7.5


# ---------------------------------------------------------------- primitives
def box(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.shadow.inherit = False
    if fill is None:
        r.fill.background()
    else:
        r.fill.solid()
        r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(1.5)
    return r


def line(s, x1, y1, x2, y2, color, wt=1.5):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(wt)
    return c


def text(s, x, y, w, h, runs, size=26, color=INK, font=BODY, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=10, spacing=None):
    """runs: a string, a list of strings (one paragraph each), or a list of lists of (text, overrides) tuples."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        for seg in (para if isinstance(para, list) else [(para, {})]):
            t, o = seg if isinstance(seg, tuple) else (seg, {})
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.name = o.get("font", font)
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
            if spacing or o.get("spacing"):
                r._r.get_or_add_rPr().set("spc", str(int((o.get("spacing") or spacing) * 100)))
    return tb


def bullets(s, x, y, w, h, items, color=INK, size=26, dot=ORANGE, space=14):
    return text(s, x, y, w, h, [[("▪  ", {"color": dot}), (t, {})] for t in items],
                size=size, color=color, space=space)


def picture(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), Inches(x), Inches(y),
                                width=Inches(w) if w else None, height=Inches(h) if h else None)


def background(s, color):
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = color


def header(s, num, kicker, title, dark=False):
    """Kicker (number + section in orange caps), Georgia title, and a short orange rule."""
    background(s, INK if dark else PAPER)
    text(s, 0.75, 0.45, 9.0, 0.45, [[(f"{num:02d}", {"bold": True}), ("   " + kicker.upper(), {})]],
         size=24, color=ORANGE, spacing=2)
    text(s, 0.75, 0.95, 11.9, 0.9, title, size=40, color=PAPER if dark else INK, font=HEAD)
    box(s, 0.77, 1.88, 0.7, 0.06, ORANGE)
    # quiet corner mark: course code, keeps every slide anchored to the project
    text(s, 9.6, 0.45, 3.0, 0.45, "UCS532 · P16", size=24, color=DIM if dark else GREY, align=PP_ALIGN.RIGHT)


def arrow(s, x1, y1, x2, y2, color=ORANGE, wt=2.25):
    c = line(s, x1, y1, x2, y2, color, wt)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def flow(s, x, y, h, chips, dark=False, gap=0.36):
    """Horizontal chain of labelled chips joined by arrows; chips flagged True are FreeNeRF's additions."""
    cx = x
    for i, (t, hot) in enumerate(chips):
        w = 0.45 + 0.155 * len(t)
        fill = ORANGE if hot else (INK2 if dark else WHITE)
        b = box(s, cx, y, w, h, fill, line=None if hot else (rgb("#4A4640") if dark else SAND), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        b.adjustments[0] = 0.3
        text(s, cx, y, w, h, t, size=24, color=INK if hot else (PAPER if dark else INK), bold=hot,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if i < len(chips) - 1:
            arrow(s, cx + w + 0.05, y + h / 2, cx + w + gap - 0.05, y + h / 2, color=DIM if dark else GREY, wt=1.75)
        cx += w + gap
    return cx


def label(s, x, y, w, t, color=INK, align=PP_ALIGN.LEFT, bold=False, size=24):
    return text(s, x, y, w, 0.45, t, size=size, color=color, align=align, bold=bold)


# ---------------------------------------------------------------- images
def tile(preview, row, col, out, aspect=1.0):
    """Crop one panel (row, col) of an evaluator preview sheet (3x3 panels of 400 px under a 28 px title),
    dropping the panel's own 22 px caption; aspect < 1 crops to a wider-than-tall window around the centre."""
    im = Image.open(preview).convert("RGB")
    x0, y0 = col * 400, 28 + row * 400 + 22
    im = im.crop((x0, y0, x0 + 400, y0 + 378))
    if aspect != 1.0:
        hh = int(400 * aspect)
        top = (378 - hh) // 2
        im = im.crop((0, top, 400, top + hh))
    im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    im.save(out, quality=92)
    return out


def pair(preview, row, out):
    """Ground truth (col 0) and render (col 1) of one preview row, side by side, cropped to a 3.8:2.6 card."""
    im = Image.open(preview).convert("RGB")
    y0 = 28 + row * 400 + 22
    a = im.crop((57, y0, 343, y0 + 378))
    b = im.crop((457, y0, 743, y0 + 378))
    card = Image.new("RGB", (a.width * 2 + 6, a.height), (28, 27, 25))
    card.paste(a, (0, 0))
    card.paste(b, (a.width + 6, 0))
    w = card.width
    hh = int(w * 2.6 / 3.8)
    top = max(0, (card.height - hh) // 2)
    card = card.crop((0, top, w, top + hh)).resize((w * 2, hh * 2), Image.LANCZOS)
    card.save(out, quality=92)
    return out


def framed(s, path, x, y, w, h, caption=None, cap_color=INK, accent=None, dark=False):
    """Image with a thin keyline; optional caption under it and an orange accent bar for the 'winner'."""
    picture(s, path, x, y, w, h)
    box(s, x, y, w, h, None, line=rgb("#3A3733") if dark else SAND)
    if accent:
        box(s, x, y + h + 0.06, w, 0.07, accent)
    if caption:
        label(s, x, y + h + 0.18, w, caption, color=cap_color)


# ---------------------------------------------------------------- data
def _mean(t):
    return {k: (sum(v) / len(v) if isinstance(v, list) and v else v) for k, v in t.items()}


def load(results: Path):
    nums = json.loads((ROOT / "report/generated/numbers.json").read_text())
    v1 = {}
    for p in (results / "real_v1_laptop").glob("real_*.json"):
        d = json.loads(p.read_text())
        if "test" in d:
            v1[d["run_id"]] = {**_mean(d["test"]), "omega_M": (d.get("diag") or {}).get("omega_M")}
    cubes = {}
    for p in (results / "runs").glob("real_*_n8_s0.json"):
        d = json.loads(p.read_text())
        cubes[d["run_id"]] = {**_mean(d["test"]), "omega_M": (d.get("diag") or {}).get("omega_M")}
    return nums, v1, cubes


def cell(nums, scene, arm, dense=False, n=8):
    for c in nums["cells"]:
        if c["scene"] == scene and c["arm"] == arm and ((int(c["n"]) > 8) == dense) and (dense or int(c["n"]) == n):
            return c
    return None


def gap(nums, scene, arm="D"):
    return next((g for g in nums["gap"] if g["scene"] == scene and g["arm"] == arm), None)


# ---------------------------------------------------------------- charts
def style_chart(ch, dark=False, size=24):
    ch.font.size = Pt(size)
    ch.font.name = BODY
    ch.font.color.rgb = PAPER if dark else INK


def hbar_chart(s, x, y, w, h, cats, vals, colors, lo, hi, fmt='0.00', dark=False):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("PSNR", vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, dark)
    ch.has_legend = False
    ch.has_title = False
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold = Pt(24), True
    ser = plot.series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = lo, hi
    va.has_major_gridlines = False
    va.visible = False
    ca = ch.category_axis
    ca.reverse_order = True                    # first category on top
    ca.format.line.fill.background()
    ca.tick_labels.font.size = Pt(24)
    return ch


def column_pairs(s, x, y, w, h, cats, series, lo=0, hi=None, fmt="0.000", dark=False):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, dark)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(24)
    for ser, (_, _, col) in zip(plot.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(24)
    va = ch.value_axis
    va.minimum_scale = lo
    if hi:
        va.maximum_scale = hi
    va.visible = False
    va.has_major_gridlines = False
    ch.category_axis.tick_labels.font.size = Pt(24)
    ch.category_axis.format.line.color.rgb = GREY
    return ch


# ---------------------------------------------------------------- slides
def build(results: Path, out: Path):
    nums, v1, cubes = load(results)
    it = json.loads((results / "iters.json").read_text())
    I = f"{int(it['iters']):,}"
    work = out.parent / "deck_assets"
    work.mkdir(parents=True, exist_ok=True)
    P = results / "previews"

    la, ld, lden, gl = cell(nums, "lego", "A"), cell(nums, "lego", "D"), cell(nums, "lego", "A", True), gap(nums, "lego")
    lb, lc, le = cell(nums, "lego", "B"), cell(nums, "lego", "C"), cell(nums, "lego", "E")
    l4a, l4d = cell(nums, "lego", "A", n=4), cell(nums, "lego", "D", n=4)
    a1, d1, n1 = v1.get("real_A_n8_s0"), v1.get("real_D_n8_s0"), v1.get("real_A_ndense_s0")
    ca, cdd = cubes.get("real_A_n8_s0"), cubes.get("real_D_n8_s0")
    seeds = sorted(int(p.stem.split("_s")[-1]) for p in (results / "runs").glob("lego_A_n8_s*.json"))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]

    # ---- 1 cover ---------------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, INK)
    text(s, 0.75, 0.75, 6.0, 0.5, "UCS532  ·  PROBLEM 16", size=24, color=ORANGE, spacing=2)
    text(s, 0.75, 1.4, 6.2, 2.2, [[("Sparse-View", {})], [("NeRF", {})]], size=60, color=PAPER, font=HEAD, space=0)
    text(s, 0.75, 3.45, 6.0, 0.8, "with a frequency prior", size=36, color=SAND, font=HEAD, italic=True)
    box(s, 0.77, 4.45, 0.7, 0.06, ORANGE)
    text(s, 0.75, 4.85, 5.6, 2.4, ["Waris  ·  1024170155", "Tanishq  ·  1024170156", "Guide: Dr. Shailendra Tiwari"],
         size=24, color=DIM, space=8)
    tx, ty, tw = 6.6, 1.75, 2.0
    shots = [(tile(P / "lego_A_n4_s0.png", 1, 0, work / "c_gt.jpg"), "Truth", None),
             (tile(P / "lego_A_n4_s0.png", 1, 1, work / "c_van.jpg"), "Vanilla", None),
             (tile(P / "lego_D_n4_s0.png", 1, 1, work / "c_free.jpg"), "FreeNeRF", ORANGE)]
    for i, (pth, cap, acc) in enumerate(shots):
        x = tx + i * (tw + 0.12)
        framed(s, pth, x, ty, tw, tw * 378 / 400, cap, cap_color=ORANGE if acc else PAPER, accent=acc, dark=True)
    text(s, tx, 4.85, 6.3, 1.4,
         [[("Only 4 input photos. ", {"color": PAPER}), ("Unseen view.", {"color": DIM})],
          [(f"{l4a['psnr']:.2f} dB", {"color": GREY, "bold": True}), ("  →  ", {"color": DIM}),
           (f"{l4d['psnr']:.2f} dB", {"color": ORANGE, "bold": True})]], size=24)

    # ---- 2 problem -------------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 1, "Problem", "Eight photos are not enough")
    bullets(s, 0.75, 2.4, 5.6, 4.6, ["NeRF learns a 3D scene from posed photos",
                                     "100 views: sharp new viewpoints",
                                     "8 views: fits the photos, fails in between",
                                     "Our question: how much of that gap can one prior win back?"])
    pv = P / "lego_A_n8_s0.png"
    for i, (r, c, cap) in enumerate([(1, 0, "Truth"), (1, 1, "Vanilla"), (1, 2, "Its depth")]):
        framed(s, tile(pv, r, c, work / f"p_{i}.jpg"), 6.75 + i * 2.07, 2.45, 1.95, 1.95 * 378 / 400, cap)
    text(s, 6.75, 5.15, 6.1, 1.6, [[("Vanilla NeRF, 8 views. ", {"bold": True, "color": INK}),
                                     ("Floaters", {"bold": True, "color": ORANGE}),
                                     (" in the depth: blobs that only look right from the training cameras.", {})]],
         size=24, color=MUTED)

    # ---- 3 baseline and the gap ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 2, "Baseline and the gap", "The gap we are trying to close")
    lo, hi, x0, x1, yb = 22.0, 25.8, 0.9, 12.4, 3.75

    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    box(s, x0, yb - 0.05, x1 - x0, 0.1, SAND)
    box(s, X(la["psnr"]), yb - 0.09, X(lden["psnr"]) - X(la["psnr"]), 0.18, GREY)
    box(s, X(la["psnr"]), yb - 0.09, X(ld["psnr"]) - X(la["psnr"]), 0.18, ORANGE)
    for v, col, d in ((la["psnr"], GREY, 0.42), (ld["psnr"], ORANGE, 0.42), (lden["psnr"], INK, 0.42)):
        box(s, X(v) - d / 2, yb - d / 2, d, d, col, line=PAPER, shape=MSO_SHAPE.OVAL)
    text(s, X(la["psnr"]) - 1.6, yb + 0.4, 3.2, 1.0, [f"{la['psnr']:.2f}", "Vanilla, 8 views"], size=24, color=MUTED,
         align=PP_ALIGN.CENTER, space=0)
    text(s, X(ld["psnr"]) - 0.2, yb - 1.25, 3.4, 1.0, [[(f"{ld['psnr']:.2f}", {"bold": True})], "FreeNeRF, 8 views"],
         size=24, color=ORANGE, space=0)
    text(s, X(lden["psnr"]) - 3.2, yb - 1.25, 3.4, 1.0, [[(f"{lden['psnr']:.2f}", {"bold": True})], "All 100 views"],
         size=24, color=INK, align=PP_ALIGN.RIGHT, space=0)
    stats = [(f"{lden['psnr'] - la['psnr']:.2f} dB", "PSNR gap on Lego", INK),
             (f"ρ = {gl['rho_psnr']:.2f}", "share of the gap recovered", ORANGE),
             (f"[{gl['rho_psnr_lo']:.2f}, {gl['rho_psnr_hi']:.2f}]", "95% bootstrap interval", INK)]
    for i, (big, small, col) in enumerate(stats):
        x = 0.75 + i * 4.15
        if i:
            line(s, x - 0.3, 5.3, x - 0.3, 6.75, SAND, 1.25)
        text(s, x, 5.2, 3.9, 0.9, big, size=40, color=col, font=HEAD)
        text(s, x, 6.1, 3.9, 0.6, small, size=24, color=MUTED)

    # ---- 4 method --------------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 3, "Method", "Two small changes to vanilla NeRF", dark=True)
    # left: frequency mask, three snapshots of the 10 encoding bands
    text(s, 0.75, 2.2, 6.0, 0.5, [[("1  ", {"color": ORANGE, "bold": True}), ("Frequency mask", {"bold": True}),
                                   ("  low bands first", {"color": DIM})]], size=26, color=PAPER)
    L, bw, gx = 10, 0.15, 0.06
    for j, (frac, cap) in enumerate(((0.15, "start"), (0.5, "mid"), (1.0, "70%+"))):
        bx = 0.75 + j * 2.05
        for k in range(L):
            a_ = max(0.0, min(1.0, frac * L - k))
            hgt = 0.3 + 0.1 * k
            box(s, bx + k * (bw + gx), 4.25 - hgt, bw, hgt, ORANGE if a_ >= 1 else (rgb("#7A5236") if a_ > 0 else rgb("#3A3733")))
        label(s, bx, 4.32, 1.9, cap, color=DIM)
    # right: occlusion penalty on the first samples of each ray
    text(s, 7.1, 2.2, 5.6, 0.5, [[("2  ", {"color": ORANGE, "bold": True}), ("Occlusion penalty", {"bold": True}),
                                  ("  no walls", {"color": DIM})]], size=26, color=PAPER)
    cam = box(s, 7.1, 3.15, 0.55, 0.55, PAPER, shape=MSO_SHAPE.ISOSCELES_TRIANGLE)
    cam.rotation = 90
    line(s, 7.75, 3.43, 12.6, 3.43, rgb("#5A5650"), 1.25)
    for k in range(32):
        box(s, 7.85 + k * 0.148, 3.37, 0.12, 0.12, ORANGE if k < 10 else rgb("#5A5650"), shape=MSO_SHAPE.OVAL)
    line(s, 7.85, 3.75, 7.85 + 9 * 0.148 + 0.12, 3.75, ORANGE, 2)
    label(s, 7.1, 3.92, 5.6, "first 20 of 64 samples: density × 0.01", color=DIM)
    line(s, 6.75, 2.3, 6.75, 4.75, rgb("#3A3733"), 1.25)
    # bottom: one training step as a flow, FreeNeRF's two insertions in orange
    text(s, 0.75, 4.98, 8.0, 0.45, "ONE TRAINING STEP", size=24, color=DIM, spacing=2)
    flow(s, 0.75, 5.5, 0.62, [("Ray samples", False), ("Encoding", False), ("Mask", True), ("MLP", False),
                               ("Render", False), ("Loss + occlusion", True)], dark=True, gap=0.33)
    text(s, 0.75, 6.55, 12.0, 0.6, [[("Ours  ", {"color": ORANGE, "bold": True}), ("method, evaluator, capture      ", {}),
                                     ("Reused  ", {"color": ORANGE, "bold": True}), ("nerfstudio, COLMAP, LPIPS", {})]],
         size=24, color=SAND)

    # ---- 5 setup: the experiment pipeline as a two-row flowchart ---------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 4, "Setup", "From photos to a confidence interval")
    steps = [("Data", ["Lego, Chair, Drums", "+ 2 scenes we shot"]),
             ("Poses", ["Blender cameras;", "COLMAP for photos"]),
             ("Split", ["8 train views", "25 held-out views"]),
             ("Train", [f"5 arms × {I} iters", "seeds " + ", ".join(map(str, seeds))]),
             ("Render", ["unseen test views", "+ depth, opacity"]),
             ("Score", ["PSNR/SSIM/LPIPS", "ρ + bootstrap CI"])]
    bw_, bh_, xs, ys = 3.6, 1.55, (0.75, 4.87, 8.99), (2.3, 4.55)
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[2], ys[1]), (xs[1], ys[1]), (xs[0], ys[1])]
    for i, ((head, body), (x, y)) in enumerate(zip(steps, pos)):
        hot = head == "Train"
        box(s, x, y, bw_, bh_, INK if hot else WHITE, line=ORANGE if hot else SAND, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
        text(s, x + 0.22, y + 0.14, bw_ - 0.3, 0.45, [[(f"{i + 1}  ", {"color": ORANGE, "bold": True}),
                                                       (head, {"bold": True, "color": PAPER if hot else INK})]], size=24)
        text(s, x + 0.22, y + 0.6, bw_ - 0.3, 0.9, body, size=24, color=SAND if hot else MUTED, space=0)
    for (x1, y1), (x2, y2) in zip(pos[:-1], pos[1:]):
        if y1 == y2 and x2 > x1:
            arrow(s, x1 + bw_ + 0.08, y1 + bh_ / 2, x2 - 0.08, y2 + bh_ / 2)
        elif y1 == y2:
            arrow(s, x1 - 0.08, y1 + bh_ / 2, x2 + bw_ + 0.08, y2 + bh_ / 2)
        else:
            arrow(s, x1 + bw_ / 2, y1 + bh_ + 0.08, x2 + bw_ / 2, y2 - 0.08)
    text(s, 0.75, 6.5, 12.0, 0.6, [[("Same budget for every arm.  ", {"bold": True, "color": INK}),
                                    (f"Kaggle 2× T4, {it['s_per_iter']:.2f} s per iteration", {})]],
         size=24, color=MUTED)

    # ---- 6 main table ----------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 5, "Main result", "A little help at 8 views, a lot at 4")
    rows = [("Scene", "Vanilla", "FreeNeRF", "All views", "ρ"),
            ("Lego · PSNR", f"{la['psnr']:.2f}", f"{ld['psnr']:.2f}", f"{lden['psnr']:.2f}", f"{gl['rho_psnr']:.2f}"),
            ("Lego · LPIPS", f"{la['lpips_alex']:.3f}", f"{ld['lpips_alex']:.3f}", f"{lden['lpips_alex']:.3f}", "–")]
    if a1 and d1 and n1:
        rows.append(("Desk · PSNR", f"{a1['psnr']:.2f}", f"{d1['psnr']:.2f}", f"{n1['psnr']:.2f}",
                     f"{(d1['psnr'] - a1['psnr']) / (n1['psnr'] - a1['psnr']):.2f}"))
    if ca and cdd:
        rows.append(("Cubes · PSNR", f"{ca['psnr']:.2f}", f"{cdd['psnr']:.2f}", "not run", "–"))
    rows.append(("Lego, 4 views", f"{l4a['psnr']:.2f}", f"{l4d['psnr']:.2f}", f"{lden['psnr']:.2f}",
                 f"{(l4d['psnr'] - l4a['psnr']) / (lden['psnr'] - l4a['psnr']):.2f}"))
    cw = [2.55, 1.55, 1.85, 1.75, 1.0]
    ty0, rh = 2.3, 0.66
    for i, row in enumerate(rows):
        y = ty0 + i * rh
        if i == len(rows) - 1:
            box(s, 0.65, y - 0.04, sum(cw) + 0.2, rh, SAND)
        x = 0.75
        for j, v in enumerate(row):
            col = ORANGE if j == 2 and i else (MUTED if i == 0 else INK)
            text(s, x, y + 0.08, cw[j], rh, v, size=24, color=col, bold=(i == 0 or j == 2),
                 align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
            x += cw[j]
        line(s, 0.75, y + rh - 0.04, 0.75 + sum(cw), y + rh - 0.04, INK if i == 0 else SAND, 1.5 if i == 0 else 1)
    # callout card
    box(s, 9.95, 2.3, 2.7, 3.95, INK)
    box(s, 9.95, 2.3, 0.09, 3.95, ORANGE)
    text(s, 10.25, 2.55, 2.3, 0.5, "4 VIEWS", size=24, color=DIM, spacing=2)
    text(s, 10.25, 3.05, 2.3, 1.0, f"+{l4d['psnr'] - l4a['psnr']:.2f}", size=54, color=ORANGE, font=HEAD)
    text(s, 10.25, 4.05, 2.3, 2.0, ["dB on Lego", f"{l4a['psnr']:.2f} → {l4d['psnr']:.2f}"], size=24, color=PAPER, space=4)
    text(s, 0.75, 6.65, 12.0, 0.5, f"Lego 8-view ρ interval [{gl['rho_psnr_lo']:.2f}, {gl['rho_psnr_hi']:.2f}]: "
         "our 0.30 target is not met", size=24, color=MUTED)

    # ---- 7 ablation ------------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 6, "Ablation", "The frequency mask does the work")
    arms = [("Vanilla", la, GREY), ("Occlusion only", lc, BLUE), ("Mask only", lb, GREEN), ("FreeNeRF", ld, ORANGE)]
    if le:
        arms.append(("RegNeRF", le, PLUM))
    hbar_chart(s, 0.55, 2.2, 7.4, 4.9, [a[0] for a in arms], [a[1]["psnr"] for a in arms], [a[2] for a in arms],
               lo=19.5, hi=24.2)
    dv = lambda c: f'{c["psnr"] - la["psnr"]:+.2f}'.replace("-", "−")  # noqa: E731
    items = [f"Mask only {dv(lb)} dB", f"Occlusion only {dv(lc)} dB", f"Both {dv(ld)} dB"]
    if le:
        items.append(f"RegNeRF {dv(le)} dB, 1.4× slower")
    bullets(s, 8.35, 2.45, 4.4, 3.4, items, size=24)
    text(s, 8.35, 5.75, 4.4, 1.2, f"Lego, 8 views, PSNR in dB. All 100 views: {lden['psnr']:.2f}", size=24, color=MUTED)

    # ---- 8 failure cases -------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 7, "Failure cases", "Where it breaks", dark=True)
    cards = [(pair(P / "chair_A_ndense_s0.png", 1, work / "f_chair.jpg"), "Chair, Drums",
              "Empty field in every arm, even with 100 views"),
             (pair(P / "real_D_n8_s0.png", 1, work / "f_cubes.jpg"), "Cubes",
              "Wall removed, geometry still wrong"),
             (pair(P / "lego_D_n8_s0.png", 2, work / "f_lego.jpg"), "Lego",
              f"PSNR up, LPIPS worse: {la['lpips_alex']:.3f} → {ld['lpips_alex']:.3f}")]
    for i, (pth, head, body) in enumerate(cards):
        x = 0.75 + i * 4.1
        framed(s, pth, x, 2.3, 3.8, 2.6, dark=True)
        text(s, x, 5.1, 3.8, 0.5, head, size=26, color=ORANGE, bold=True)
        text(s, x, 5.65, 3.8, 1.4, body, size=24, color=PAPER)
    text(s, 0.75, 6.75, 12.0, 0.5, "Each image: ground truth left, our render right", size=24, color=DIM)

    # ---- 9 extension -----------------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 8, "Our extension", "We photographed our own scenes")
    sheet = FIG / "capture2_sheet.jpg"
    if sheet.exists():
        im = Image.open(sheet)
        framed(s, sheet, 0.75, 2.3, 3.7, 3.7 * im.height / im.width, "77 phone photos")
    framed(s, tile(P / "real_A_n8_s0.png", 1, 2, work / "e_vd.jpg"), 4.75, 2.3, 1.75, 1.75 * 378 / 400, "Vanilla")
    text(s, 4.75, 4.85, 3.7, 1.0, "Depth. Dark = a wall at the lens", size=24, color=MUTED)
    framed(s, tile(P / "real_D_n8_s0.png", 1, 2, work / "e_fd.jpg"), 6.65, 2.3, 1.75, 1.75 * 378 / 400, "FreeNeRF", accent=ORANGE,
           cap_color=ORANGE)
    cats, van, fre = [], [], []
    if a1 and d1:
        cats.append("Desk"); van.append(a1["omega_M"]); fre.append(d1["omega_M"])
    if ca and cdd:
        cats.append("Cubes"); van.append(ca["omega_M"]); fre.append(cdd["omega_M"])
    if cats:
        column_pairs(s, 8.75, 2.0, 4.1, 3.6, cats, [("Vanilla", van, GREY), ("FreeNeRF", fre, ORANGE)], lo=0, hi=0.42,
                     fmt="0.00")
        text(s, 8.75, 5.6, 4.1, 0.5, "Weight in first 20 samples", size=24, color=MUTED, align=PP_ALIGN.CENTER)
    bullets(s, 0.75, 6.05, 12.2, 1.3, ["Vanilla builds a wall at the camera; FreeNeRF removes it in both scenes",
                                        "Our own PyTorch NeRF agrees: the mask removes floaters"], size=24, space=6)

    # ---- 10 limitations + repo -------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, 9, "Limitations", "What we could not show", dark=True)
    bullets(s, 0.75, 2.3, 7.0, 4.2, [f"{I} iterations on a free T4, not the paper's schedule",
                                      "One seed for ablations, sweep and real scenes",
                                      "Chair and Drums collapsed: H2 rests on Lego alone",
                                      "No 16-view point, no cubes all-view reference"], color=PAPER, size=24, space=16)
    box(s, 8.2, 2.3, 4.4, 3.75, INK2)
    box(s, 8.2, 2.3, 4.4, 0.08, ORANGE)
    text(s, 8.5, 2.6, 3.9, 0.5, "CODE AND RESULTS", size=24, color=DIM, spacing=2)
    text(s, 8.5, 3.15, 3.9, 1.2, ["github.com/", "warismittal/", "freenerf-nerfstudio"], size=24, color=ORANGE,
         font=HEAD, bold=True, space=0)
    text(s, 8.5, 4.55, 3.9, 1.4, ["bash run_all.sh", "seeds fixed and logged"], size=24, color=SAND, space=6)
    text(s, 0.75, 6.4, 12.0, 0.9, [[("Waris & Tanishq, equal work. ", {"color": PAPER, "bold": True}),
                                      ("AI assistance declared: nerfstudio code, Kaggle runs, drafting.", {"color": DIM})]],
         size=24)
    return prs


def check(prs):
    bad = []
    for i, sl in enumerate(prs.slides):
        for sh in sl.shapes:
            if sh.has_text_frame:
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if r.font.size is not None and r.font.size < Pt(MIN_PT):
                            bad.append((i + 1, r.text[:30], r.font.size.pt))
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
