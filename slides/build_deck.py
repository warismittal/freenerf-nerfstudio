"""UCS532 P16 final deck, teal hexagon design. 10 slides, every text run >= 24 pt, numbers taken from the report."""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

A = Path(__file__).parent / "images"          # written by make_slide_images.py
OUT = Path(__file__).resolve().parents[1] / "docs/UCS532_P16_slides.pptx"
W, H = 13.333, 7.5
TEAL_D, TEAL, TEAL_L, MINT = RGBColor(0x0E, 0x5E, 0x6F), RGBColor(0x1B, 0x7F, 0x8E), RGBColor(0x2F, 0xA4, 0xA9), RGBColor(0x5C, 0xC6, 0xC0)
PALE, INK, GREY, WHITE, LINE = RGBColor(0xE4, 0xF1, 0xF2), RGBColor(0x1E, 0x2A, 0x30), RGBColor(0x5A, 0x66, 0x6C), RGBColor(255, 255, 255), RGBColor(0xC9, 0xDD, 0xDF)
HEAD, BODY = "Arial Black", "Arial"
MIN = 24

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]

# ------------------------------------------------------------------ logo (crop white margins once)
logo_src = Image.open(Path(__file__).parent / "tiet_logo.png").convert("RGB")
import numpy as np
arr = np.asarray(logo_src); ys, xs = np.where(arr.min(axis=2) < 235)
logo_src.crop((xs.min() - 8, ys.min() - 8, xs.max() + 8, ys.max() + 8)).save(A / "logo.png")


def pic(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(str(A / path), Inches(x), Inches(y), **kw)


def shape(s, kind, x, y, w, h, fill=None, line=None, lw=1.25, grad=None, rot=0):
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if grad:
        sh.fill.gradient(); sh.fill.gradient_angle = grad[2]
        st = sh.fill.gradient_stops
        st[0].color.rgb, st[0].position = grad[0], 0.0
        st[1].color.rgb, st[1].position = grad[1], 1.0
    elif fill is not None:
        sh.fill.solid(); sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    if rot: sh.rotation = rot
    return sh


def text(s, x, y, w, h, runs, size=MIN, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space)
        items = para if isinstance(para, list) else [(para, {})]
        for t, o in items:
            r = p.add_run(); r.text = t
            f = r.font; f.size = Pt(max(MIN, o.get("size", size))); f.bold = o.get("bold", bold)
            f.name = o.get("font", font); f.color.rgb = o.get("color", color)
    return tb


def bullets(s, x, y, w, h, items, color=INK, size=MIN, mark="▪", mark_color=None, space=10):
    return text(s, x, y, w, h, [[(f"{mark}  ", {"color": mark_color or TEAL, "bold": True}), *([(it, {})] if isinstance(it, str) else it)]
                                for it in items], color=color, size=size, space=space)


def title(s, t, x=0.75, y=0.55, w=8.5, align=PP_ALIGN.LEFT, size=38, color=TEAL_D):
    return text(s, x, y, w, 1.4, [[(line, {})] for line in t.split("\n")], size=size, color=color, font=HEAD, align=align, space=0)


def dots(s, x, y, c=TEAL_D, d=0.2):
    for k in range(3):
        shape(s, MSO_SHAPE.OVAL, x + k * (d + 0.1), y, d, d, fill=c)


def hexes(s, where):
    """Decorative hexagons (native, editable): outlines + gradient fills partly off the slide."""
    hx = MSO_SHAPE.HEXAGON
    g = (TEAL_L, TEAL_D, 90)
    if where == "tr":
        shape(s, hx, W - 2.3, -0.55, 2.0, 1.73, line=TEAL_L, lw=2.5)
        shape(s, hx, W - 1.15, -0.2, 1.6, 1.39, grad=g)
        shape(s, hx, W - 3.6, -0.9, 1.6, 1.39, line=LINE, lw=1.5)
    if where == "bl":
        shape(s, hx, -0.9, H - 1.25, 2.0, 1.73, grad=g)
        shape(s, hx, 0.45, H - 0.85, 1.4, 1.21, line=TEAL_L, lw=2.5)
    if where == "tl":
        shape(s, hx, -0.8, -0.6, 1.9, 1.64, grad=g)
        shape(s, hx, 0.6, -0.75, 1.5, 1.3, line=TEAL_L, lw=2.0)
    if where == "br":
        shape(s, hx, W - 1.6, H - 1.2, 2.2, 1.9, grad=g)
        shape(s, hx, W - 2.9, H - 0.75, 1.5, 1.3, line=TEAL_L, lw=2.5)
        shape(s, hx, W - 0.9, H - 2.35, 1.3, 1.13, line=LINE, lw=1.5)


def base(n=None):
    s = prs.slides.add_slide(BLANK)
    s.shapes.add_picture(str(A / "bg.png"), 0, 0, prs.slide_width, prs.slide_height)
    return s


def morph_fade(s):
    from lxml import etree
    xml = ('<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" spd="med">'
           '<p:fade/></p:transition>')
    el = s._element
    el.insert(2, etree.fromstring(xml))


# ================================================================== 1  TITLE
s = base()
hexes(s, "br")
pic(s, "logo.png", 0.7, 0.3, h=1.45)
text(s, 2.4, 0.22, 5.2, 1.6, [[("Thapar Institute of Engineering", {"bold": True, "color": TEAL_D})],
                               [("and Technology", {"bold": True, "color": TEAL_D})],
                               [("(Deemed to be University)", {"color": GREY})], [("Patiala 147004", {"color": GREY})]], space=0)
title(s, "SPARSE-VIEW NERF\nWITH FREENERF", y=1.95, w=7.4, size=40)
text(s, 0.75, 3.3, 7.0, 0.9, "How much of the 100-to-8-view gap does a frequency prior win back?", size=24, color=GREY)
bar = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, 4.3, 6.4, 1.15, grad=(TEAL_L, TEAL_D, 0)); bar.adjustments[0] = 0.15
text(s, 0.95, 4.3, 6.1, 1.15, [[("Waris", {"bold": True}), ("   1024170155", {})], [("Tanishq", {"bold": True}), ("   1024170156", {})]],
     color=WHITE, anchor=MSO_ANCHOR.MIDDLE, space=2)
dots(s, 0.8, 5.7)
text(s, 0.75, 6.05, 7.0, 0.5, [[("Guide: ", {"bold": True, "color": TEAL_D}), ("Dr. Shailendra Tiwari", {})]])
text(s, 0.75, 6.6, 7.0, 0.5, "UCS532 Computer Vision · Problem 16", color=GREY)
pic(s, "h_lego_gt.png", 7.85, 0.55, w=3.6)
pic(s, "h_lego_f4.png", 10.05, 2.5, w=3.0)
pic(s, "h_cubes_gt.png", 7.6, 3.75, w=3.1)
shape(s, MSO_SHAPE.HEXAGON, 11.25, 0.45, 1.3, 1.13, line=TEAL_L, lw=2.5)

# ================================================================== 2  PROBLEM
s = base()
hexes(s, "tr")
title(s, "THE PROBLEM", y=0.55)
bullets(s, 0.75, 1.65, 6.0, 4.2, [
    [("NeRF ", {}), ("(Mildenhall et al., ECCV 2020)", {"color": GREY}), (" learns a 3D scene from posed photos", {})],
    "100 views: sharp images from new viewpoints",
    "8 views: fits the 8 photos, fails in between",
    [("Topic 16: ", {"bold": True, "color": TEAL_D}), ("how much of that gap can one prior recover?", {})]])
pic(s, "r_problem.png", 6.95, 2.15, w=5.95)
for k, lab in enumerate(["Truth", "Vanilla", "Its depth"]):
    text(s, 6.95 + k * 2.0, 4.25, 1.95, 0.5, lab, color=TEAL_D, bold=True, align=PP_ALIGN.CENTER)
text(s, 6.95, 4.9, 5.95, 1.3, "Lego, 8 views: floaters in the depth look right only from the training cameras",
     color=GREY, align=PP_ALIGN.CENTER)
dots(s, 0.8, 6.75)

# ================================================================== 3  BASELINE AND THE GAP
s = base()
hexes(s, "tl")
title(s, "BASELINE AND THE GAP", x=4.2, w=8.4, align=PP_ALIGN.RIGHT)
text(s, 4.2, 1.35, 8.4, 0.6, "Lego, Implementation A, 3 seeds, 25 test views", color=GREY, align=PP_ALIGN.RIGHT)
shape(s, MSO_SHAPE.RECTANGLE, 6.2, 2.05, 6.4, 0.05, fill=TEAL_L)
stats = [("22.53", "Vanilla", "8 views"), ("23.02", "FreeNeRF", "8 views"), ("25.31", "Vanilla", "all 100 views")]
for k, (v, a, b) in enumerate(stats):
    x = 0.9 + k * 4.05
    shape(s, MSO_SHAPE.OVAL, x, 2.35, 1.8, 1.8, fill=WHITE, line=TEAL, lw=3)
    text(s, x, 2.35, 1.8, 1.8, v, size=28, color=TEAL_D, font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.9, 2.6, 2.1, 1.4, [[(a, {"bold": True, "color": TEAL_D})], [(b + ", dB", {"color": GREY})]], space=2)
# gap bar
x0, x1, y = 0.9, 12.4, 4.75
lo, hi = 22.0, 25.8
X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x0, y, x1 - x0, 0.32, fill=PALE).adjustments[0] = 0.5
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, X(22.53), y, X(25.31) - X(22.53), 0.32, grad=(MINT, TEAL_D, 0)).adjustments[0] = 0.5
for v, c in [(22.53, GREY), (23.02, TEAL_D), (25.31, TEAL_D)]:
    shape(s, MSO_SHAPE.OVAL, X(v) - 0.2, y - 0.04, 0.4, 0.4, fill=WHITE, line=c, lw=3)
text(s, X(22.53) - 0.2, y + 0.45, 4.2, 0.5, [[("gap 2.78 dB", {"bold": True, "color": TEAL_D})]])
bullets(s, 0.9, 5.85, 11.6, 1.4, [
    [("ρ = 0.18 ", {"bold": True, "color": TEAL_D}), ("of the gap recovered, 95% interval [0.04, 0.30]", {})],
    "Pre-declared target ρ ≥ 0.30 with better LPIPS: not met"], space=6)

# ================================================================== 4  METHOD
s = base()
hexes(s, "tr")
title(s, "METHOD", y=0.55)
text(s, 0.75, 1.35, 5.0, 1.0, "FreeNeRF (Yang et al., CVPR 2023): two small changes to vanilla NeRF", color=GREY)
pic(s, "h_lego_f4.png", 0.65, 2.7, w=4.2)
shape(s, MSO_SHAPE.HEXAGON, 4.3, 5.4, 1.2, 1.04, line=TEAL_L, lw=2.5)
for k, (head, items) in enumerate([
        ("1   Frequency mask", ["Low frequencies first, all bands open by 70% (A) / 50% (B) of training"]),
        ("2   Occlusion penalty", ["Density in the first 20 samples × 0.01: no wall at the lens"])]):
    y = 1.35 + k * 2.55
    hb = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 5.75, y, 6.85, 0.65, grad=(TEAL_L, TEAL_D, 0)); hb.adjustments[0] = 0.15
    text(s, 5.95, y, 6.5, 0.65, head, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    shape(s, MSO_SHAPE.RECTANGLE, 5.75, y + 0.75, 6.85, 1.45, fill=WHITE, line=TEAL_L, lw=1.5)
    bullets(s, 5.95, y + 0.85, 6.5, 1.3, items, mark="✓")
text(s, 5.75, 6.5, 6.9, 0.6, [[("Ours: ", {"bold": True, "color": TEAL_D}), ("method, evaluator, captures.  ", {}),
                               ("Reused: ", {"bold": True, "color": TEAL_D}), ("nerfstudio, COLMAP, LPIPS", {})]])

# ================================================================== 5  SETUP
s = base()
hexes(s, "tl"); hexes(s, "br")
title(s, "SETUP", x=0.75, w=11.8, align=PP_ALIGN.CENTER, y=0.45)
steps = [("Data", "Lego, Chair, Drums + 2 own scenes"), ("Split", "8 train views, 25 test"),
         ("Train", "A: 7k it, seeds 0-2  B: 75k, seed 42"), ("Render", "held-out views + depth"), ("Score", "PSNR, SSIM, LPIPS, ρ + CI")]
cw, gx = 2.42, 0.75
for k, (h_, b_) in enumerate(steps):
    x = gx + k * cw
    ch = shape(s, MSO_SHAPE.CHEVRON if k else MSO_SHAPE.PENTAGON, x, 1.75, cw + 0.12, 0.95, grad=(TEAL_L, TEAL_D, 90))
    ch.adjustments[0] = 0.28
    text(s, x + 0.25, 1.75, cw - 0.3, 0.95, h_, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    shape(s, MSO_SHAPE.RECTANGLE, x + 0.08, 2.95, cw - 0.16, 2.75, fill=RGBColor(0xEE, 0xF2, 0xF3))
    text(s, x + 0.14, 3.05, cw - 0.28, 2.6, b_, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
dots(s, W / 2 - 0.4, 6.0)
text(s, 1.6, 6.35, 9.6, 0.6, "Same budget per arm · Kaggle Tesla T4 · seeds in every log", color=GREY, align=PP_ALIGN.CENTER)

# ================================================================== 6  MAIN TABLE
s = base()
hexes(s, "tr")
title(s, "MAIN RESULT", y=0.5)
text(s, 0.75, 1.3, 8.6, 0.6, "PSNR (dB), 8 views · A: nerfstudio · B: PyTorch", color=GREY)
rows = [("Scene", "Impl.", "Vanilla", "FreeNeRF", "All views"),
        ("Lego", "A", "22.53", "23.02", "25.31"), ("Lego", "B", "25.62", "25.35", "29.65"),
        ("Chair", "B", "24.93", "stopped", "31.71"), ("Cubes", "A", "11.97", "12.06", "not run"),
        ("Cubes", "B", "16.43", "16.52", "20.05"), ("Lego, 4 views", "A", "9.69", "18.90", "25.31")]
cws = [2.3, 1.0, 1.6, 2.05, 1.6]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.75), Inches(2.05), Inches(sum(cws)), Inches(0.6 * len(rows))).table
for j, w_ in enumerate(cws):
    tbl.columns[j].width = Inches(w_)
for i, r in enumerate(rows):
    tbl.rows[i].height = Inches(0.6)
    for j, v in enumerate(r):
        c = tbl.cell(i, j); c.text = v
        c.fill.solid(); c.fill.fore_color.rgb = TEAL_D if i == 0 else (PALE if i % 2 == 0 else WHITE)
        c.margin_left = c.margin_right = Inches(0.06); c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        f = p.runs[0].font; f.size = Pt(24); f.name = BODY
        f.bold = i == 0 or (j == 3 and i == 6); f.color.rgb = WHITE if i == 0 else (TEAL_D if (j == 3 and i == 6) else INK)
tblpr = tbl._tbl.tblPr; tblpr.set("bandRow", "0"); tblpr.set("firstRow", "0")
panel = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 9.45, 2.05, 3.2, 4.2, grad=(TEAL_L, TEAL_D, 90)); panel.adjustments[0] = 0.08
text(s, 9.6, 2.2, 2.9, 3.95, [[("4 views", {"bold": True})], [("9.69 → 18.90", {"font": HEAD, "size": 26})],
                              [("8 views", {"bold": True})], [("A: ρ = 0.18", {})], [("B: −6.6% of gap", {})]],
     color=WHITE, space=8)

# ================================================================== 7  ABLATION
s = base()
hexes(s, "tl")
title(s, "ABLATION", x=4.0, w=8.6, align=PP_ALIGN.RIGHT)
text(s, 4.0, 1.3, 8.6, 0.6, "Lego, 8 views (A): which term does the work?", color=GREY, align=PP_ALIGN.RIGHT)
cd = CategoryChartData(); cd.categories = ["Vanilla", "Mask", "Occl.", "Both", "RegNeRF"]
cd.add_series("PSNR (dB)", (22.53, 23.16, 22.72, 23.02, 20.56))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(2.0), Inches(7.0), Inches(4.9), cd)
ch = gf.chart; ch.has_legend = False; ch.has_title = False; ch.font.size = Pt(24); ch.font.name = BODY
va = ch.value_axis; va.minimum_scale = 19; va.maximum_scale = 24; va.has_major_gridlines = False; va.visible = False
ca = ch.category_axis; ca.tick_labels.font.size = Pt(24); ca.format.line.color.rgb = LINE
plot = ch.plots[0]; plot.gap_width = 55; plot.has_data_labels = True
dl = plot.data_labels; dl.font.size = Pt(24); dl.font.bold = True; dl.font.color.rgb = TEAL_D; dl.number_format = "0.00"
dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
for i, pt in enumerate(plot.series[0].points):
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = [GREY, TEAL_D, TEAL_L, TEAL, MINT][i]
bullets(s, 7.9, 2.3, 4.8, 4.5, [
    [("Mask only ", {"bold": True, "color": TEAL_D}), ("+0.63 dB", {})],
    [("Occlusion only ", {"bold": True, "color": TEAL_D}), ("+0.19 dB", {})],
    [("Both ", {"bold": True, "color": TEAL_D}), ("+0.49 dB", {})],
    [("RegNeRF ", {"bold": True, "color": TEAL_D}), ("(Niemeyer et al., CVPR 2022) ", {"color": GREY}), ("−1.97 dB, 1.4× time", {})],
    "The frequency mask carries the gain"], space=14)

# ================================================================== 8  FAILURE CASES
s = base()
hexes(s, "tr")
dots(s, W / 2 - 0.4, 0.35)
pnl = shape(s, MSO_SHAPE.RECTANGLE, 0.55, 0.75, W - 1.1, 6.3, grad=(TEAL, TEAL_D, 90))
title(s, "FAILURE CASES", x=0.55, y=0.95, w=W - 1.1, align=PP_ALIGN.CENTER, color=WHITE, size=36)
cards = [("r_fail_chair.png", "Empty field", "Chair, Drums (A): every arm, even 100 views"),
         ("r_fail_cubes.png", "Wall at the lens", "Cubes (A): vanilla blurs; depth is all near"),
         ("r_fail_float.png", "Floaters", "Chair, 8 views (B): density cloud in depth")]
for k, (img, h_, b_) in enumerate(cards):
    x = 1.0 + k * 3.85
    shape(s, MSO_SHAPE.RECTANGLE, x, 2.05, 3.55, 4.75, line=WHITE, lw=1.5)
    pic(s, img, x + 0.15, 2.2, w=3.25)
    text(s, x + 0.1, 3.95, 3.35, 0.6, h_, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 4.6, 3.35, 2.1, b_, color=WHITE, align=PP_ALIGN.CENTER)

# ================================================================== 9  OUR EXTENSION
s = base()
hexes(s, "tr")
title(s, "OUR EXTENSION", x=4.6, y=0.55, w=7.5)
shape(s, MSO_SHAPE.RECTANGLE, 0, 1.75, 2.6, 4.8, grad=(TEAL, TEAL_D, 0))
pic(s, "h_cubes_gt.png", 0.45, 2.15, w=4.6)
pnl = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 5.55, 1.55, 7.25, 5.35, grad=(TEAL_L, TEAL_D, 90)); pnl.adjustments[0] = 0.06
tri = shape(s, MSO_SHAPE.ISOSCELES_TRIANGLE, 5.05, 3.85, 0.75, 0.6, fill=TEAL); tri.rotation = 270
text(s, 0.3, 6.65, 4.9, 0.6, "Our cubes capture, test view", color=GREY, align=PP_ALIGN.CENTER)
bullets(s, 5.8, 1.8, 6.8, 5.0, [
    "2 own scenes: 76 + 77 phone photos, posed with COLMAP",
    "Vanilla builds a wall at the lens: 0.327 / 0.295 of weight in the first 20 samples",
    "FreeNeRF removes it: 0.002 / 0.035",
    "Second implementation (B, PyTorch) trains Chair: 24.93 dB at 8 views"],
    color=WHITE, mark="▪", mark_color=WHITE, space=12)

# ================================================================== 10  LIMITATIONS + REPO
s = base()
hexes(s, "br")
pic(s, "logo.png", 0.75, 0.4, h=0.85)
title(s, "LIMITATIONS", y=1.35, size=38)
bullets(s, 0.75, 2.2, 7.2, 2.6, [
    "Short budget (A: 7,000 it); one seed for B, ablation, own scenes",
    "Chair, Drums collapsed in A; Chair FreeNeRF stopped in B",
    "ρ ≥ 0.30 target not met in either implementation"], space=8)
for k, (lab, val) in enumerate([("", "github.com/warismittal/freenerf-nerfstudio"), ("Run", "bash run_all.sh --tables-only"),
                                ("Team", "Waris & Tanishq; AI use declared")]):
    y = 4.95 + k * 0.72
    b = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.75, y, 7.55, 0.6, grad=(TEAL_L, TEAL_D, 0)); b.adjustments[0] = 0.2
    tb = text(s, 0.9, y, 7.35, 0.6, [[((lab + "   ") if lab else "", {"bold": True}), (val, {})]], color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    if k == 0:
        tb.text_frame.paragraphs[0].runs[1].hyperlink.address = "https://github.com/warismittal/freenerf-nerfstudio"
        tb.text_frame.paragraphs[0].runs[1].font.color.rgb = WHITE
pic(s, "h_lego_b.png", 8.55, 0.7, w=3.7)
pic(s, "h_chair_b.png", 9.65, 3.45, w=3.2)
shape(s, MSO_SHAPE.HEXAGON, 8.3, 3.9, 1.3, 1.13, line=TEAL_L, lw=2.5)

for s in prs.slides:
    morph_fade(s)
prs.core_properties.title = "UCS532 P16 - Sparse-View NeRF with FreeNeRF"
prs.core_properties.author = "Waris, Tanishq"
prs.save(OUT)
import re, shutil, zipfile
tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(OUT) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        d = zin.read(it.filename)
        if it.filename.startswith("ppt/theme/") and it.filename.endswith(".xml"):
            x = d.decode("utf8")
            for tag in ("hlink", "folHlink"):
                x = re.sub(rf"<a:{tag}>.*?</a:{tag}>", f'<a:{tag}><a:srgbClr val="FFFFFF"/></a:{tag}>', x, flags=re.S)
            d = x.encode("utf8")
        zout.writestr(it, d)
shutil.move(tmp, OUT)
print("wrote", OUT, len(prs.slides), "slides")
