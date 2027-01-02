"""The fold ring, from the camera's side and from the map's side.

A camera at radius `r0` looks at the hole. Screen angle is `theta`, sky angle is
`beta`; the map between them folds wherever `d beta / d theta` changes sign, and
each fold is one more copy of the sky stacked into the same screen.

The loop does one thing: it moves the camera. Nothing is morphed. Every frame is
re-rendered from the same universal table of `beta(b)`, integrated by
`limence.geodesic` once, because the map depends on `r0` only through

    b = r0 sin(theta) / sqrt(1 - 2/r0)

so a camera at a different radius samples the same curve at different impact
parameters. That is the whole content of the animation: the shadow grows as you
fall in, the folds slide outward, and the sky on the far side of a fold is the
same sky, mirrored.

Two panels, one loop:

    top     the view, with the fold ring drawn where det J changes sign
    bottom  the map, beta against warped screen angle, with a dot for one fixed
            screen position -- watch the dot cross a fold

Run:  PYTHONPATH=src python scripts/animation_fold_ring.py     (~90 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence.geodesic as g  # noqa: E402

W, H = 640, 520
VIEW_H = 420
MAP_Y = 432
FOV = 0.80            # half-angle of the camera, radians (92 deg across)
FRAMES = 30
FPS = 12
R_NEAR, R_FAR = 16.0, 40.0
MARK_THETA = 0.185    # the fixed screen position tracked in the map panel
STAR_KEEP = 0.9960    # fraction of the hash space that is not a star

INK = np.array([0x05, 0x07, 0x0B], dtype=np.float64) / 255.0
FOLD = np.array([0xFF, 0x4D, 0x8F], dtype=np.float64) / 255.0
MINT = np.array([0x4F, 0xE3, 0xC4], dtype=np.float64) / 255.0
PAPER = (0xE8, 0xEF, 0xF6)


def table(n=360, b_hi=26.0):
    """beta(b) and the half-orbit count, from the library's own integrator.

    The sample is logarithmic in `b - b_c`, because the folds are equally spaced
    in `log(b - b_c)` and nowhere near equally spaced in `b`.
    """
    bs = g.B_CRIT + np.geomspace(1e-4, b_hi - g.B_CRIT, n)
    beta, swept = np.full(n, np.nan), np.full(n, np.nan)
    for i, b in enumerate(bs):
        ray = g.path(b, D=800.0)
        if np.linalg.norm(ray["P"][-1]) < 700.0:      # truncated near the photon sphere
            beta[i], swept[i] = np.nan, np.nan
            continue
        swept[i] = g.winding(ray)
    ok = np.isfinite(swept)
    # deflection from infinity to infinity, and the half-orbit count that labels
    # the sheet. The sky angle is theta - deflection, computed per frame because
    # theta is where the camera is.
    alpha = swept[ok] - np.pi
    return bs[ok], alpha, alpha / (2 * np.pi)


def theta_c(r0):
    return np.arcsin(np.clip(g.B_CRIT * np.sqrt(1 - 2 / r0) / r0, -1, 1))


def impact(theta, r0):
    return r0 * np.sin(theta) / np.sqrt(1 - 2 / r0)


def sky(ux, uy, beta):
    """A star field and a band, evaluated at the sky direction for this pixel."""
    sb, cb = np.sin(beta), np.cos(beta)
    dx, dy, dz = sb * ux, sb * uy, cb
    band = np.exp(-((0.36 * dx + 0.86 * dy - 0.36 * dz) / 0.30) ** 2)

    q = np.stack([np.floor(dx * 900), np.floor(dy * 900), np.floor(dz * 900)], 1).astype(np.int64)
    h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
    h = np.abs(h) % 1000003
    star = np.clip((h / 1000003.0 - STAR_KEEP) / (1.0 - STAR_KEEP), 0, 1) ** 1.5
    warm = 0.75 + 0.25 * ((h // 7) % 3) / 2.0

    col = INK + 0.22 * band[..., None] * np.array([0.28, 0.42, 0.70])
    col = col + (star * warm)[..., None] * np.array([1.0, 0.97, 0.93]) * 1.15
    return col


def frame(r0, bs, beta_t, sheet_t):
    """One image: the view on top, the map underneath."""
    yy, xx = np.mgrid[0:VIEW_H, 0:W]
    focal = (W / 2) / np.tan(FOV)          # one focal length, so circles stay circles
    ux = (xx - W / 2) / focal
    uy = (yy - VIEW_H / 2) / focal
    rad = np.hypot(ux, uy) + 1e-9
    ux, uy = ux / rad, uy / rad
    theta = np.arctan(rad)

    b = impact(theta, r0)
    alpha = np.interp(b, bs, beta_t)
    sheet = np.interp(b, bs, sheet_t)
    # signed sky angle: the ray is bent toward the hole, so the image lands on the
    # far side of the axis. Folds are where it crosses a multiple of pi -- sin(beta)
    # = 0 kills the tangential factor of det J.
    beta = alpha - theta
    delta = 4e-3
    beta_next = np.interp(impact(theta + delta, r0), bs, beta_t) - (theta + delta)
    inside = (b > bs[0]) & (impact(theta + delta, r0) < bs[-1])
    fold = inside & (np.floor(beta / np.pi) != np.floor(beta_next / np.pi))

    captured = theta < theta_c(r0)
    col = sky(ux, uy, beta)
    tint = np.array([0.30, 0.38, 0.50])
    col = np.where((np.abs(sheet - 1) < 0.5)[..., None],
                   col * np.array([0.66, 1.80, 1.55]), col)
    col = np.where((np.abs(sheet - 2) < 0.5)[..., None],
                   col * np.array([1.25, 1.15, 2.00]), col)
    col = np.where(captured[..., None], np.zeros(3), col)
    glow = np.exp(-((theta - theta_c(r0)) / 0.035) ** 2)[..., None]
    col = col + 0.10 * glow * np.array([0.35, 0.45, 0.70])
    col = np.where(fold[..., None], np.maximum(col, FOLD * 0.80), col)
    del tint

    fold = (fold | np.roll(fold, 1, 0) | np.roll(fold, -1, 0)
            | np.roll(fold, 1, 1) | np.roll(fold, -1, 1))
    view = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    view = view.filter(ImageFilter.GaussianBlur(0.6))
    img = Image.new("RGB", (W, H), tuple((INK * 255).astype(int)))
    img.paste(view, (0, 0))
    draw = ImageDraw.Draw(img)

    mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 10)
    draw.text((16, 12), "SCHWARZSCHILD  M = 1", font=small, fill=(0x7C, 0x8B, 0x9C))
    draw.text((16, 26), f"r0 = {r0:5.1f}      theta_c = {np.degrees(theta_c(r0)):4.1f} deg",
              font=mono, fill=PAPER)

    # ---- the map panel: beta against warped theta, the same picture the page draws
    pad_l, pad_r = 58, 18
    iw = W - pad_l - pad_r
    ih = H - MAP_Y - 34
    draw.line([(pad_l, MAP_Y), (W - pad_r, MAP_Y)], fill=(0x24, 0x30, 0x40))

    w = 0.02
    a0 = np.arcsinh((theta_c(R_NEAR) - theta_c(R_NEAR)) / w)
    a1 = np.arcsinh((1.6 - theta_c(R_NEAR)) / w)
    th = np.linspace(theta_c(r0), 1.6, 900)
    bta = np.interp(impact(th, r0), bs, beta_t) - th
    xs = pad_l + iw * (np.arcsinh((th - theta_c(r0)) / w) - a0) / (a1 - a0)
    ymax, ymin = 1.35 * np.pi, -1.7
    ys = MAP_Y + ih * (1 - (bta - ymin) / (ymax - ymin))

    for k, tag in ((0, "beta = 0"), (1, "beta = pi")):
        y = MAP_Y + ih * (1 - (k * np.pi - ymin) / (ymax - ymin))
        draw.line([(pad_l, y), (W - pad_r, y)], fill=(0x2C, 0x3A, 0x4E))
        draw.text((W - pad_r - 6, y - 11), tag, font=small, fill=(0x7C, 0x8B, 0x9C),
                  anchor="ra")

    pts = [(float(x), float(min(MAP_Y + ih, max(MAP_Y, y)))) for x, y in zip(xs, ys)]
    draw.line(pts, fill=(0x4F, 0xE3, 0xC4), width=2)

    d = np.sin(bta)
    for i in np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0] + 1:
        if MAP_Y - 2 < ys[i] < MAP_Y + ih + 2:
            draw.ellipse([xs[i] - 3, ys[i] - 3, xs[i] + 3, ys[i] + 3], fill=(0xFF, 0x4D, 0x8F))

    bm_beta = float(np.interp(impact(MARK_THETA, r0), bs, beta_t)) - MARK_THETA
    xm = pad_l + iw * (np.arcsinh((MARK_THETA - theta_c(r0)) / w) - a0) / (a1 - a0)
    ym = MAP_Y + ih * (1 - (bm_beta - ymin) / (ymax - ymin))
    live = theta_c(r0) < MARK_THETA
    if live:
        draw.line([(xm, MAP_Y), (xm, MAP_Y + ih)], fill=(0x3A, 0x4A, 0x5E))
        draw.ellipse([xm - 3, ym - 3, xm + 3, ym + 3], fill=PAPER)

    draw.text((pad_l, MAP_Y + ih + 12), "sky angle beta", font=small, fill=(0x7C, 0x8B, 0x9C))
    draw.text((W - pad_r, MAP_Y + ih + 12), "screen angle, warped", font=small,
              fill=(0x7C, 0x8B, 0x9C), anchor="ra")
    draw.text((W - pad_r, 26),
              f"beta at theta = {MARK_THETA:.3f}:  " + (f"{bm_beta:+.2f} rad" if live else "in shadow"),
              font=mono, fill=PAPER if live else (0x7C, 0x8B, 0x9C), anchor="ra")

    n_fold = int(np.sum(np.sign(d[:-1]) != np.sign(d[1:])))
    draw.text((W - pad_r, 44), f"folds on screen: {n_fold}", font=mono,
              fill=(0xFF, 0x4D, 0x8F), anchor="ra")
    return img


def main() -> int:
    bs, beta_t, sheet_t = table()
    print(f"table: {len(bs)} rays, beta {np.nanmin(beta_t):+.2f} .. {np.nanmax(beta_t):+.2f}")

    imgs = []
    for i in range(FRAMES):
        s = 0.5 - 0.5 * np.cos(2 * np.pi * i / FRAMES)
        r0 = R_FAR * (R_NEAR / R_FAR) ** s
        imgs.append(frame(r0, bs, beta_t, sheet_t))

    # One palette for the whole loop, built from frames plus a swatch strip: the
    # accent colours cover too few pixels to survive a median cut on their own,
    # and without them the fold ring comes out grey.
    swatch = np.zeros((H, W, 3), dtype=np.uint8)
    ramps = [FOLD, MINT, np.array(PAPER) / 255.0]
    for k, c in enumerate(ramps):
        for j in range(8):
            f = j / 7.0
            band = np.clip(INK + (c - INK) * f, 0, 1)
            x0 = (k * 8 + j) * W // 24
            swatch[:, x0:(k * 8 + j + 1) * W // 24] = (band * 255).astype(np.uint8)
    montage = np.vstack([np.asarray(imgs[0]), np.asarray(imgs[FRAMES // 2]), swatch])
    base = Image.fromarray(montage).quantize(colors=48, method=Image.MEDIANCUT)
    frames = [im.quantize(palette=base, dither=Image.Dither.NONE) for im in imgs]

    out = ROOT / "docs" / "img" / "fold-ring.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000 // FPS,
                   loop=0, optimize=True, disposal=1)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB, {FRAMES} frames)")

    still = ROOT / "docs" / "img" / "fold-ring.png"
    frame(24.0, bs, beta_t, sheet_t).save(still)
    print(f"wrote {still}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
