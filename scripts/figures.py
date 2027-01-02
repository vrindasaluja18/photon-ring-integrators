"""Figures for the README: two animations and one static plot.

Paths are integrated once and revealed frame by frame, so the cost is physics.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from limence import geodesic as g

W, H = 980, 440
BG = (12, 14, 20)
FG = (226, 232, 240)
DIM = (110, 122, 140)
ACC = (255, 118, 87)
ACC2 = (94, 214, 255)
GOLD = (255, 200, 87)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    return ImageFont.load_default()


F, FS, FM = font(19), font(14), font(13)


def panel(d, x0, y0, x1, y1, title=None):
    d.rectangle([x0, y0, x1, y1], outline=(40, 46, 58), width=1)
    if title:
        d.text((x0 + 10, y0 + 8), title, font=FS, fill=DIM)


def world(x, y, cx, cy, scale):
    return cx + x * scale, cy - y * scale


def draw_bh(d, cx, cy, scale):
    r2, r3 = 2 * scale, 3 * scale
    d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(0, 0, 0), outline=ACC, width=2)
    for k in range(0, 360, 12):
        a0, a1 = np.radians(k), np.radians(k + 6)
        d.line([cx + r3 * np.cos(a0), cy - r3 * np.sin(a0),
                cx + r3 * np.cos(a1), cy - r3 * np.sin(a1)], fill=GOLD, width=1)


def integrate_path(b, dt=0.5, D=120.0, lam_max=4000.0, keep_v=True):
    x, v = g.initial_conditions(b, D)
    h, _ = g.conserved(x, v)
    P, V = [x.copy()], [v.copy()]
    lam = 0.0
    while lam < lam_max and not (np.linalg.norm(x) < g.R_HORIZON or
                                 (np.linalg.norm(x) > D and x @ v > 0)):
        x, v = g._step("rk4", x, v, h, dt)
        lam += dt
        P.append(x.copy())
        V.append(v.copy())
    return np.array(P), np.array(V)


def cross_width(P, V):
    """Separation of each ray from the base ray, perpendicular to the base ray."""
    base, vbase = P[0], V[0]
    w = np.full((len(base), len(P)), np.nan)
    for i in range(len(P)):
        n = min(len(P[i]), len(base), len(vbase))
        t = vbase[:n] / np.linalg.norm(vbase[:n], axis=1, keepdims=True)
        dvec = P[i][:n] - base[:n]
        dperp = dvec - np.sum(dvec * t, axis=1, keepdims=True) * t
        w[:n, i] = np.linalg.norm(dperp, axis=1)
    return w


def fig_footprint(out="docs/img/footprint.gif", frames=70, dt=0.5):
    """One ray, with the pixel footprint det J traced along it.

    The footprint starts at +1 (no lens), grows as the ray dives towards the hole,
    and changes sign each time it crosses a fold: the two colours are two sheets.
    """
    from limence import tangent as t
    b = 1.15 * g.B_CRIT
    P, _ = integrate_path(b, dt=dt, lam_max=4000.0)
    r = t.ray_differential(b, dt=dt, D=120.0, lam_max=4000.0)
    tr = r["trace"]
    cx, cy, scale = 300, 220, 4.6
    N = min(len(P), len(tr))
    imgs = []
    for f in range(frames):
        k = int((f + 1) / frames * N)
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        panel(d, 8, 8, 600, 432, f"one ray, b = {b:.3f}  ({b / g.B_CRIT:.2f} b_c)")
        panel(d, 616, 8, 972, 432, "det J along the ray  (pixel footprint)")
        draw_bh(d, cx, cy, scale)
        sub = P[:k]
        d.line([world(p[0], p[1], cx, cy, scale) for p in sub], fill=FG, width=2)
        d.text((20, 396), f"affine parameter {k*dt:,.0f}", font=FS, fill=DIM)

        if k > 2:
            sign = np.sign(tr[:k, 1])
            ly = np.clip(np.log10(np.abs(tr[:k, 1]) + 1e-300), -6, 6)
            xs = np.linspace(640, 950, k)
            ys = 400 - (ly + 6) / 12.0 * 330
            for i in range(k - 1):
                d.line([xs[i], ys[i], xs[i + 1], ys[i + 1]],
                       fill=ACC if sign[i] > 0 else ACC2, width=2)
            d.ellipse([xs[k-1] - 3, ys[k-1] - 3, xs[k-1] + 3, ys[k-1] + 3], fill=GOLD)
            d.text((630, 40), "orange/blue = opposite sides of a fold", font=FM, fill=DIM)
            d.text((630, 60), f"det J = {tr[k-1, 1]:+.2e}", font=FS, fill=GOLD)
            for val, lab in ((-4, "1e-4"), (0, "1"), (4, "1e4")):
                yy = 400 - (val + 6) / 12.0 * 330
                d.line([640, yy, 660, yy], fill=DIM)
                d.text((664, yy - 7), lab, font=FM, fill=DIM)
        imgs.append(im)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=80, loop=0, optimize=True)
    print("wrote", out, "folds", r["folds"], "detJ", "%.2e" % r["detJ"])


def fig_folds(out="docs/img/folds.gif", frames=36):
    from limence import tangent as t
    cx, cy, scale = 300, 220, 9.0
    eps = np.geomspace(3e-2, 1e-6, frames)
    imgs = []
    for e in eps:
        b = g.B_CRIT * (1 + e)
        P, _ = integrate_path(b, dt=0.25, lam_max=6000.0)
        r = t.ray_differential(b, dt=0.5, D=120.0, lam_max=6000.0)
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        panel(d, 8, 8, 600, 432, "one ray, walking towards b_c")
        panel(d, 616, 8, 972, 432, "det J along that ray")
        draw_bh(d, cx, cy, scale)
        d.line([world(p[0], p[1], cx, cy, scale) for p in P], fill=FG, width=1)
        d.text((20, 44), f"b - b_c = {b - g.B_CRIT:.1e}", font=F, fill=GOLD)
        d.text((20, 74), f"fold crossings: {r['folds']}", font=F, fill=ACC)
        d.text((20, 104), f"steps: {r['steps']:,}", font=FS, fill=DIM)
        tr = r["trace"]
        if len(tr) > 4:
            sign = np.sign(tr[:, 1])
            xs = np.linspace(640, 950, len(tr))
            ly = np.clip(np.log10(np.abs(tr[:, 1]) + 1e-300), -8, 12)
            ys = 400 - (ly + 8) / 20.0 * 330
            for i in range(len(tr) - 1):
                d.line([xs[i], ys[i], xs[i + 1], ys[i + 1]],
                       fill=ACC if sign[i] > 0 else ACC2, width=2)
            d.text((630, 40), "orange = sheet A, blue = sheet B", font=FM, fill=DIM)
            d.text((630, 60), "each colour change is a fold", font=FM, fill=DIM)
        imgs.append(im)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=140, loop=0, optimize=True)
    print("wrote", out)


def fig_audit(out="docs/img/audit.png"):
    from limence import injectivity as inj
    r = inj.audit(n=160, dt=1.0, mode="linear")
    im = Image.new("RGB", (900, 420), BG)
    d = ImageDraw.Draw(im)
    panel(d, 8, 8, 892, 412, "compression = d(sky) / d(screen);  1.0 = no lens")
    y = np.log10(r["compression"])
    xs = np.linspace(60, 860, len(y))
    ys = 330 - (y - y.min()) / (y.max() - y.min() + 1e-12) * 250
    d.line([60, 330, 860, 330], fill=DIM)
    d.text((62, 338), "1x, no lens", font=FM, fill=DIM)
    d.line(list(zip(xs, ys)), fill=ACC2, width=2)
    d.text((60, 40), f"min {10**y.min():.1f}x   max {10**y.max():.1f}x   "
                     f"screen pairs surviving 0.1x: {100*r['resolved_fraction']:.0f}%",
           font=FS, fill=GOLD)
    d.text((60, 380), "screen angle, from the shadow edge (left) outwards (right)",
           font=FM, fill=DIM)
    im.save(out)
    print("wrote", out)


if __name__ == "__main__":
    fig_footprint()
    fig_folds()
    fig_audit()
