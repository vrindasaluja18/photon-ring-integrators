"""The README animations, generated from the library's own numbers.

Two small SVGs in the idiom of the profile README: a dark card, CSS keyframes,
`prefers-reduced-motion` honoured, no script (GitHub strips it), no external
assets, no fonts to fetch.

  docs/img/fold-sampling.svg    why a uniform screen grid cannot see a fold
  docs/img/fold-traversal.svg   the index: prune, descend, bisect

Run:  PYTHONPATH=src python scripts/animations.py     (~40 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prt import foldtree as ft  # noqa: E402

OUT = ROOT / "docs" / "img"

BG = "#0d1117"
INK = "#c9d1d9"
DIM = "#8b949e"
RULE = "#21262d"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

D = 800.0
DT = 0.5
U_LO = -12.0
U_HI = ft.U_HI


def head(w, h, title, css):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">\n'
            f"<style>{css}</style>\n"
            f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>\n')


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, size=12, fill=INK, font=SANS, anchor="start", weight="400"):
    return (f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">'
            f"{esc(s)}</text>\n")


# --------------------------------------------------------------- 1. the target
def fold_sampling(n_rays=64):
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=1024, dt=DT, D=D)
    zeros = ft.query(tree, tol=1e-3)["zeros_u"]
    u, det = tree["u"][::3], tree["detJ"][::3]

    x0, x1, y0, y1 = 34.0, 626.0, 84.0, 184.0
    lo, hi = -3.0, 10.5

    def X(uu):
        return x0 + (np.asarray(uu) - U_LO) / (U_HI - U_LO) * (x1 - x0)

    def Y(dd):
        ly = np.clip(np.log10(np.maximum(np.abs(dd), 1e-300)), lo, hi)
        return y1 - (ly - lo) / (hi - lo) * (y1 - y0)

    s = np.sign(det)
    seg = "".join(
        f'<line x1="{X(u[i]):.2f}" y1="{Y(det[i]):.2f}" x2="{X(u[i+1]):.2f}" '
        f'y2="{Y(det[i+1]):.2f}" stroke="{BLUE if s[i] > 0 else AMBER}" stroke-width="1.5"/>'
        for i in range(len(u) - 1))

    b = np.linspace(ft.b_of_u(U_LO), ft.b_of_u(U_HI), n_rays)
    ub = ft.u_of_b(b)
    uu = np.linspace(U_LO, U_HI, n_rays)

    def ticks(us, y, colour, t0):
        return "".join(
            f'<line x1="{X(v):.2f}" y1="{y - 6:.2f}" x2="{X(v):.2f}" y2="{y + 6:.2f}" '
            f'stroke="{colour}" stroke-width="1.7" '
            f'style="animation-delay:{t0 + 0.03 * i:.2f}s"/>'
            for i, v in enumerate(us) if U_LO - 0.05 <= v <= U_HI + 0.05)

    def brackets(us, y, colour, t0):
        """Where the sample set sees a sign change: the width is the resolution."""
        us = np.sort(us)
        d = np.sign(np.interp(us, u, det))
        out, widths = [], []
        for k in np.flatnonzero(d[:-1] * d[1:] < 0.0):
            w = us[k + 1] - us[k]
            widths.append(w)
            out.append(f'<rect x="{X(us[k]):.2f}" y="{y:.1f}" '
                       f'width="{max(X(us[k+1]) - X(us[k]), 1.5):.2f}" height="5" rx="2.5" '
                       f'fill="{colour}" fill-opacity="0.55" '
                       f'style="animation-delay:{t0 + 0.03 * k:.2f}s"/>')
        return "".join(out), widths

    br_b, w_b = brackets(ub, 232, AMBER, 0.0)
    br_u, w_u = brackets(uu, 298, GREEN, 2.6)

    css = """
@keyframes pop {0%{opacity:0}6%{opacity:1}86%{opacity:1}100%{opacity:0}}
@keyframes fade {0%,4%{opacity:0}10%,86%{opacity:1}100%{opacity:0}}
#s line,#s rect{opacity:0;animation:pop 7s infinite}
#folds line{opacity:0;animation:fade 7s infinite}
@media (prefers-reduced-motion:reduce){#s line,#s rect,#folds line{animation:none;opacity:1}}
"""
    svg = head(660, 374,
               "Uniform screen sampling brackets every fold in one wide interval; "
               "sampling in log(b/b_c-1) resolves each one.", css)
    svg += txt(34, 40, "The fold is a thin target", 20, INK, weight="600")
    svg += txt(34, 60, f"{n_rays} rays on the same screen, two coordinates. "
                       "det J = 0 only where b - b_c is exponentially small.", 12, DIM)
    svg += (f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" '
            f'stroke="{RULE}" stroke-width="1"/>\n')
    for ly, lab in ((10, "1e10"), (4, "1e4"), (-2, "1e-2")):
        yy = Y(10.0 ** ly)
        svg += (f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                f'stroke="{RULE}" stroke-width="0.7"/>\n')
        svg += txt(x0 - 4, yy + 3, lab, 9, DIM, MONO, "end")
    svg += '<g id="folds">\n'
    for k, z in enumerate(zeros):
        svg += (f'<line x1="{X(z):.2f}" y1="{y0}" x2="{X(z):.2f}" y2="304" '
                f'stroke="{GREEN}" stroke-width="1" stroke-dasharray="3 3" opacity="0.5" '
                f'style="animation-delay:{0.35*k:.2f}s"/>\n')
    svg += "</g>\n"
    svg += f'<g id="curve">{seg}</g>\n'
    svg += txt(x0, 206, "uniform in b", 10, AMBER, MONO)
    svg += txt(x0, 272, "uniform in log(b/b_c-1)", 10, GREEN, MONO)
    svg += f'<g id="s">{ticks(ub, 220, AMBER, 0.0)}{br_b}</g>\n'
    svg += f'<g id="s">{ticks(uu, 286, GREEN, 2.6)}{br_u}</g>\n'
    svg += txt(x1, 250, f"{len(w_b)} bracket" + ("s" if len(w_b) != 1 else "")
               + f", {max(w_b) if w_b else 0:.1f} wide in u", 11, AMBER, MONO, "end", "600")
    svg += txt(x1, 316, f"{len(w_u)} brackets, {max(w_u) if w_u else 0:.2f} wide in u",
               11, GREEN, MONO, "end", "600")
    svg += f'<line x1="34" y1="332" x2="626" y2="332" stroke="{RULE}" stroke-width="1"/>\n'
    gaps = np.diff(zeros)
    svg += txt(34, 350, f"folds at u = {', '.join(f'{z:.2f}' for z in zeros)}"
                        f"  ·  spacing {np.mean(gaps):.2f}, constant in u", 10.5, DIM, MONO)
    svg += txt(34, 366, "so the fold density in b grows like 1/(b-b_c)", 10.5, DIM, MONO)
    svg += "</svg>\n"
    (OUT / "fold-sampling.svg").write_text(svg)
    print(f"  fold-sampling.svg: folds {np.round(zeros, 3)}, brackets b={len(w_b)} "
          f"(widest {max(w_b) if w_b else 0:.2f}) u={len(w_u)} "
          f"(widest {max(w_u) if w_u else 0:.2f})")
    return zeros


# ------------------------------------------------------------ 2. the traversal
def fold_traversal(n=32):
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=n, dt=DT, D=D)
    q = ft.query(tree, tol=1e-4)
    zeros = q["zeros_u"]
    lo_lv, hi_lv = tree["lo"], tree["hi"]

    x0, x1 = 34.0, 626.0
    top, step = 92.0, 28.0
    n_rows = len(lo_lv)

    def X(uu):
        return x0 + (np.asarray(uu) - U_LO) / (U_HI - U_LO) * (x1 - x0)

    css = """
@keyframes lv {0%{opacity:0}6%{opacity:1}92%{opacity:1}100%{opacity:0}}
@keyframes fin {0%,62%{opacity:0}72%,94%{opacity:1}100%{opacity:0}}
@media (prefers-reduced-motion:reduce){g{animation:none!important;opacity:1!important}}
"""
    svg = head(660, 322,
               "A fold index: intervals whose det J enclosure excludes zero are pruned; "
               "the rest are bisected.", css)
    svg += txt(34, 42, "Traversal is pruning", 20, INK, weight="600")
    svg += txt(34, 62, "each bar is a span of screen angles: amber = a sign change is "
                       "possible, grey = pruned", 12, DIM)

    for row, lev in enumerate(list(range(n_rows))[::-1]):
        y = top + row * step
        a_lo, a_hi = lo_lv[lev], hi_lv[lev]
        span = (U_HI - U_LO) / a_lo.size
        nodes = "".join(
            f'<rect x="{X(U_LO + i * span):.2f}" y="{y:.1f}" '
            f'width="{max(X(U_LO + (i + 1) * span) - X(U_LO + i * span) - 1.0, 0.7):.2f}" '
            f'height="9" rx="1.5" fill="{AMBER if a_lo[i] <= 0.0 <= a_hi[i] else RULE}"/>'
            for i in range(a_lo.size))
        svg += (f'<g style="animation:lv 6s infinite;animation-delay:{0.55*row:.2f}s;'
                f'opacity:0">{nodes}</g>\n')
        svg += txt(x0 - 6, y + 8, f"L{row}", 9, DIM, MONO, "end")

    svg += '<g style="animation:fin 6s infinite;opacity:0">\n'
    for z in zeros:
        svg += (f'<line x1="{X(z):.2f}" y1="{top - 12}" x2="{X(z):.2f}" '
                f'y2="{top + n_rows*step}" stroke="{GREEN}" stroke-width="1.2" '
                f'stroke-dasharray="3 3"/>\n')
    svg += "</g>\n"
    base = top + n_rows * step + 8
    svg += f'<line x1="{x0}" y1="{base}" x2="{x1}" y2="{base}" stroke="{RULE}" stroke-width="1"/>\n'
    svg += txt(x0, base + 16, "u = log(b / b_c - 1)  →", 10, DIM, MONO)
    svg += txt(x1, base + 16, f"{len(zeros)} folds", 10, GREEN, MONO, "end")
    sweep = ft.sweep(tree)
    pruned = sum(r["pruned"] for r in sweep)
    total = sum(r["nodes"] for r in sweep)
    svg += txt(34, base + 40, f"build {n+1} rays  ·  prune {pruned} of {total} nodes  ·  "
                              f"bisect {q['traced']} rays to |du| < 1e-4", 10.5, DIM, MONO)
    svg += "</svg>\n"
    (OUT / "fold-traversal.svg").write_text(svg)
    print(f"  fold-traversal.svg: pruned {pruned}/{total}, traced {q['traced']}, "
          f"{len(zeros)} folds")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("generating README animations")
    fold_sampling()
    fold_traversal()
    print("done")
