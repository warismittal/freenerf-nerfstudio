"""Image assets for the teal-hexagon CV deck: crops of our renders, hexagon-framed versions, soft background."""
import io, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.cm as cm

R = Path(__file__).resolve().parents[2]
A = Path(__file__).parent / "a"
A.mkdir(exist_ok=True)
TEAL_D, TEAL, TEAL_L, MINT = (14, 94, 111), (27, 127, 142), (47, 164, 169), (92, 198, 192)


def panel(run, col, row):
    im = Image.open(R / "results/previews" / f"{run}.png").convert("RGB")
    y0 = 28 + row * 400 + 22
    return im.crop((col * 400 + 11, y0, col * 400 + 389, y0 + 378))


def zimg(zp, name, depth=False):
    with zipfile.ZipFile(R / zp) as z:
        n = next(x for x in z.namelist() if x.endswith(name))
        im = Image.open(io.BytesIO(z.read(n)))
    if depth:
        a = np.clip((np.asarray(im, dtype=np.float32) / 65535.0 - 0.15) / 0.85, 0, 1)
        return Image.fromarray((cm.viridis(a)[..., :3] * 255).astype(np.uint8))
    return im.convert("RGB")


def white_bg(im):
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); return bg
    return im.convert("RGB")


def hexpoly(w, h, inset=0.0):
    i = inset
    return [(0.25 * w + i * 0.6, i), (0.75 * w - i * 0.6, i), (w - i, h / 2), (0.75 * w - i * 0.6, h - i), (0.25 * w + i * 0.6, h - i), (i, h / 2)]


def grad(w, h, c1, c2):
    t = np.linspace(0, 1, h)[:, None, None]
    a = (np.array(c1)[None, None, :] * (1 - t) + np.array(c2)[None, None, :] * t).astype(np.uint8)
    return Image.fromarray(np.repeat(a, w, axis=1))


def hexframe(img, out, width=1200, ring=0.045, zoom=1.0):
    """Flat-top hexagon photo with a teal gradient rim and a thin white inner ring (transparent outside)."""
    S = 3; w = width * S; h = int(w * 0.866)
    img = white_bg(img)
    # cover-crop to the hexagon box
    tw, th = w, h
    r = max(tw / img.width, th / img.height) * zoom
    im = img.resize((int(img.width * r), int(img.height * r)), Image.LANCZOS)
    x0, y0 = (im.width - tw) // 2, (im.height - th) // 2
    im = im.crop((x0, y0, x0 + tw, y0 + th))
    base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).polygon(hexpoly(w, h), fill=255)
    base.paste(grad(w, h, TEAL_L, TEAL_D), (0, 0), m)
    rw = ring * w
    m2 = Image.new("L", (w, h), 0); ImageDraw.Draw(m2).polygon(hexpoly(w, h, rw * 0.55), fill=255)
    base.paste(Image.new("RGB", (w, h), "white"), (0, 0), m2)
    m3 = Image.new("L", (w, h), 0); ImageDraw.Draw(m3).polygon(hexpoly(w, h, rw), fill=255)
    base.paste(im, (0, 0), m3)
    base = base.resize((width, int(width * 0.866)), Image.LANCZOS)
    base.save(A / out)


def rounded(img, out, width=1400, radius=0.05, aspect=None):
    img = white_bg(img)
    if aspect:
        w0, h0 = img.size; th = int(w0 / aspect)
        if th <= h0:
            img = img.crop((0, (h0 - th) // 2, w0, (h0 - th) // 2 + th))
        else:
            tw = int(h0 * aspect); img = img.crop(((w0 - tw) // 2, 0, (w0 - tw) // 2 + tw, h0))
    S = 3; w = width * S; h = int(w * img.height / img.width)
    im = img.resize((w, h), Image.LANCZOS)
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=int(radius * w), fill=255)
    o = Image.new("RGBA", (w, h), (0, 0, 0, 0)); o.paste(im, (0, 0), m)
    o.resize((width, int(width * img.height / img.width)), Image.LANCZOS).save(A / out)


def strip(ims, gap=14):
    h = min(i.height for i in ims); ims = [white_bg(i).resize((int(i.width * h / i.height), h)) for i in ims]
    W = sum(i.width for i in ims) + gap * (len(ims) - 1)
    c = Image.new("RGB", (W, h), "white"); x = 0
    for i in ims:
        c.paste(i, (x, 0)); x += i.width + gap
    return c


def zoomc(im, f):
    w, h = im.size; cw, ch = int(w * f), int(h * f)
    return im.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))


def background():
    W, H = 2667, 1500
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.ones((H, W, 3), np.float32) * np.array([250, 252, 252])
    for (cx, cy, rad, col, s) in [(0.05, 0.1, 0.55, (230, 244, 244), 1.0), (0.95, 0.95, 0.6, (226, 242, 242), 1.0),
                                  (0.55, 0.0, 0.5, (250, 236, 236), 0.6)]:
        d = np.sqrt((x / W - cx) ** 2 + (y / H - cy) ** 2) / rad
        wgt = np.clip(1 - d, 0, 1) ** 2 * s
        base = base * (1 - wgt[..., None]) + np.array(col) * wgt[..., None]
    Image.fromarray(base.astype(np.uint8)).save(A / "bg.png")


if __name__ == "__main__":
    background()
    lego_gt, lego_v4, lego_f4 = panel("lego_A_n4_s0", 0, 1), panel("lego_A_n4_s0", 1, 1), panel("lego_D_n4_s0", 1, 1)
    lego_v8, lego_v8d = panel("lego_A_n8_s0", 1, 1), panel("lego_A_n8_s0", 2, 1)
    cubes_gt, cubes_v, cubes_vd = panel("real_A_n8_s0", 0, 0), panel("real_A_n8_s0", 1, 0), panel("real_A_n8_s0", 2, 0)
    cubes_f, cubes_fd = panel("real_D_n8_s0", 1, 0), panel("real_D_n8_s0", 2, 0)
    chair_gt, chair_empty = panel("chair_A_ndense_s0", 0, 0), panel("chair_A_ndense_s0", 1, 0)
    zc = "crosscheck_pytorch/results/recovery/chair/seed-42/held-out-examples.zip"
    zl = "crosscheck_pytorch/results/recovery/lego/seed-42/held-out-examples.zip"
    b_chair_d = zimg(zc, "dense-vanilla/view-000-rgb.png"); b_chair_s = zimg(zc, "sparse-vanilla/view-000-rgb.png")
    b_chair_sd = zimg(zc, "sparse-vanilla/view-000-depth.png", depth=True)
    b_lego_d = zimg(zl, "dense-vanilla/eval/view-024-rgb.png")
    sheet = Image.open(R / "report/long/fig/capture2_sheet.jpg").convert("RGB"); sw, sh = sheet.size
    photo = sheet.crop((0, 0, sw // 6, sh // 2))
    hexframe(lego_gt, "h_lego_gt.png", zoom=1.25); hexframe(photo, "h_photo.png"); hexframe(lego_f4, "h_lego_f4.png", zoom=1.25)
    hexframe(b_chair_d, "h_chair_b.png", zoom=1.3); hexframe(b_lego_d, "h_lego_b.png", zoom=1.2)
    hexframe(cubes_gt, "h_cubes_gt.png"); rounded(strip([zoomc(chair_gt, .62), zoomc(chair_empty, .62)]), "r_fail_chair.png")
    rounded(strip([cubes_v, cubes_vd]), "r_fail_cubes.png"); rounded(strip([zoomc(b_chair_s, .7), zoomc(b_chair_sd, .7)]), "r_fail_float.png")
    hexframe(lego_v8d, "h_lego_depth.png", zoom=1.2)
    rounded(strip([lego_gt, lego_v8, lego_v8d]), "r_problem.png")
    rounded(strip([lego_gt, lego_v4, lego_f4]), "r_title.png")
    rounded(strip([cubes_gt, cubes_vd, cubes_fd]), "r_cubes.png")
    print("ok")
