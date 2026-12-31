"""One black hole, three ways of looking at it.

A plate in three zones, each answering a different question about the same object:

    space   the metric, embedded: circles of circumference 2 pi r, further apart
            than they look, meeting at a throat
    light   real null geodesics in the orbital plane, integrated by `prt.geodesic`,
            with a photon travelling each one, coloured by the redshift at its own
            position and dimmed by g^4
    the sky what a camera at infinity sees: a shadow of angular radius b_c, the
            photon ring where light wound, and nothing else

Every curve is computed, not drawn: the funnel is Flamm's paraboloid
`z = 2 sqrt(2M (r - 2M))`, the trajectories come out of the integrator, and the
colour is a blackbody at `g * T_emit` with `g = sqrt(1 - 2M/r)` from `prt.energy`.

Nothing morphs and nothing is interpolated between physics: space is still, light
moves, and the sky is the boundary condition the light obeys.

Run:  PYTHONPATH=src python scripts/animation_space_light.py     (~25 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prt import energy as en  # noqa: E402
from prt import geodesic as g  # noqa: E402

OUT = ROOT / "docs" / "img"

W, H = 760, 474
BG = "#08090c"
INK = "#d6dde6"
DIM = "#7d8794"
FAINT = "#242c36"
RULE = "#161c24"
AMBER = "#e0a44b"
BLUE = "#8fb8e8"
WHITE = "#f2f7ff"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

DT = 0.25
B_C = 3.0 * np.sqrt(3.0)          # the shadow edge, 5.19615

# the plate: one scale per zone, stated so the reader can check it
A_CX, A_THROAT, A_S = 134.0, 344.0, 10.6       # funnel
A_KZ = 1.55                                    # vertical exaggeration, labelled
B_CX, B_CY, B_S = 396.0, 230.0, 9.6            # orbital plane
C_CX, C_CY, C_S = 636.0, 230.0, 15.2           # sky
R_VIEW = 10.5


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, size=12, fill=INK, font=SANS, anchor="start", weight="400",
        extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{extra}>'
            f"{esc(s)}</text>\n")


def blackbody_rgb(t, gamma=1.0):
    """Tanner Helland's approximation: enough to see a blackbody cool, and exact enough
    that the ramp is the physics rather than a taste."""
    t = float(np.clip(t, 1000.0, 40000.0)) / 100.0
    if t <= 66:
        r = 255.0
        gg = 99.4708025861 * np.log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60) ** -0.1332047592
        gg = 288.1221695283 * (t - 60) ** -0.0755148492
        b = 255.0
    out = np.array([r, gg, b]) / 255.0
    return tuple(np.clip(out, 0.0, 1.0) ** (1.0 / gamma))


def rgb(c):
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in c)


def colour_at(r, t_emit=6500.0):
    """A blackbody emitted at `r` at `t_emit`, seen at infinity."""
    return rgb(blackbody_rgb(en.temperature(r, t_emit)))


# ------------------------------------------------------------------ zone A: space
def funnel():
    """Flamm's paraboloid, drawn as a surface: constant-r rings plus meridians."""
    r_max = 10.0
    rs = np.linspace(2.0, r_max, 90)
    z = A_KZ * 2.0 * np.sqrt(2.0 * (rs - 2.0))   # embedding height, units of M
    rings = [2.0, 2.6, 3.0, 3.8, 5.0, 6.5, 8.0, 10.0]
    meridians = np.linspace(0.0, np.pi, 9)        # half turn is enough for a drawing

    out = [f'<defs><linearGradient id="well" x1="0" y1="0" x2="0" y2="1">'
           f'<stop offset="0" stop-color="#10161e"/><stop offset="1" stop-color="#04060a"/>'
           f'</linearGradient></defs>\n']
    # the surface, as a filled silhouette: the funnel is a bowl seen from the side
    top = [(A_CX + A_S * rr * np.cos(t), A_THROAT - A_S * zz + 0.30 * A_S * rr * np.sin(t))
           for rr, zz, t in ((r_max, z[-1], 0.0),)]
    left = [(A_CX - A_S * rr, A_THROAT - A_S * zz) for rr, zz in zip(rs, z)]
    right = [(A_CX + A_S * rr, A_THROAT - A_S * zz) for rr, zz in zip(rs[::-1], z[::-1])]
    d = ("M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in left) + " L "
         + " L ".join(f"{x:.1f},{y:.1f}" for x, y in right) + " Z")
    out.append(f'<path d="{d}" fill="url(#well)" stroke="none"/>\n')

    out.append(f'<g stroke="#2b3543" fill="none" stroke-width="0.9">\n')
    for rr in rings:
        zz = A_KZ * 2.0 * np.sqrt(2.0 * (rr - 2.0))
        cy = A_THROAT - A_S * zz
        rx, ry = A_S * rr, 0.30 * A_S * rr
        if rr in (2.0, 3.0):
            continue
        out.append(f'<ellipse cx="{A_CX}" cy="{cy:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" '
                   f'stroke-opacity="{0.25 + 0.55 * (rr / r_max):.2f}"/>\n')
    for th in meridians:
        pts = []
        for rr, zz in zip(rs, z):
            cy = A_THROAT - A_S * zz
            rx, ry = A_S * rr, 0.30 * A_S * rr
            pts.append((A_CX + rx * np.cos(th), cy + ry * np.sin(th)))
        d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts[::3])
        out.append(f'<path d="{d}" stroke-opacity="0.55"/>\n')
    out.append("</g>\n")

    # the throat: where r = 2M, and where the light orbits
    cy2 = A_THROAT
    out.append(f'<ellipse cx="{A_CX}" cy="{cy2:.1f}" rx="{A_S*2:.1f}" ry="{0.30*A_S*2:.1f}" '
               f'fill="#000" stroke="{DIM}" stroke-width="1.2"/>\n')
    z3 = A_KZ * 2.0 * np.sqrt(2.0 * 1.0)
    out.append(f'<ellipse cx="{A_CX}" cy="{A_THROAT - A_S*z3:.1f}" rx="{A_S*3:.1f}" '
               f'ry="{0.30*A_S*3:.1f}" fill="none" stroke="{AMBER}" stroke-width="1" '
               f'stroke-dasharray="3 3" stroke-opacity="0.75"/>\n')
    # a label column with leader lines: the plate should be readable, not decorative
    col = A_CX + A_S * r_max + 10
    out.append(txt(A_CX + A_S * r_max, A_THROAT - A_S * A_KZ * 2 * np.sqrt(2 * (r_max - 2)) - 15,
                   "\u00d71.55 vertical", 8.5, "#4a5462", MONO, "end"))
    for rr, colour in ((2.0, DIM), (3.0, AMBER), (6.0, DIM)):
        zz = A_KZ * 2.0 * np.sqrt(2.0 * (rr - 2.0))
        cy = A_THROAT - A_S * zz
        ex = A_CX + A_S * rr
        out.append(f'<line x1="{ex:.1f}" y1="{cy:.1f}" x2="{col - 3:.1f}" y2="{cy:.1f}" '
                   f'stroke="{colour}" stroke-width="0.6" stroke-opacity="0.5"/>\n')
        out.append(txt(col, cy + 3.2, f"{rr:.0f}M", 9.5, colour, MONO))
    return "".join(out)


# ------------------------------------------------------------------ zone B: light
def geodesic(b, n_pts=140):
    """The part of one null geodesic that lies inside the view, in plate coordinates."""
    p = g.path(b, dt=DT)["P"]
    r = np.hypot(p[:, 0], p[:, 1])
    inside = r < R_VIEW
    if not inside.any():
        return None
    # longest contiguous run: a ray can leave the disc and come back
    idx = np.flatnonzero(inside)
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    idx = max(splits, key=len)
    if idx.size < 4:
        return None
    step = max(1, idx.size // n_pts)
    idx = idx[::step]
    x = B_CX + B_S * p[idx, 0]
    y = B_CY - B_S * p[idx, 1]
    rr = np.hypot(p[idx, 0], p[idx, 1])
    return dict(b=b, x=x, y=y, r=rr, path="M " + " L ".join(f"{a:.1f},{c:.1f}"
                                                            for a, c in zip(x, y)))


def light():
    rays = [2.4, 4.9, 5.19, 5.22, 6.2, 8.4]
    out = [f'<defs><radialGradient id="halo" cx="50%" cy="50%" r="50%">'
           f'<stop offset="0" stop-color="{AMBER}" stop-opacity="0.13"/>'
           f'<stop offset="1" stop-color="{AMBER}" stop-opacity="0"/>'
           f"</radialGradient></defs>\n"]
    out.append(f'<circle cx="{B_CX}" cy="{B_CY}" r="{B_S*B_C:.1f}" fill="url(#halo)"/>\n')
    # the hole, drawn once, behind everything
    out.append(f'<circle cx="{B_CX}" cy="{B_CY}" r="{B_S*2:.1f}" fill="#000" '
               f'stroke="{DIM}" stroke-width="1.1"/>\n')
    out.append(f'<circle cx="{B_CX}" cy="{B_CY}" r="{B_S*3:.1f}" fill="none" '
               f'stroke="{AMBER}" stroke-width="1" stroke-dasharray="3 3" '
               f'stroke-opacity="0.7"/>\n')
    out.append(f'<circle cx="{B_CX}" cy="{B_CY}" r="{B_S*B_C:.1f}" fill="none" '
               f'stroke="{BLUE}" stroke-width="0.8" stroke-dasharray="1 4" '
               f'stroke-opacity="0.55"/>\n')

    for k, b in enumerate(rays):
        geo = geodesic(b)
        if geo is None:
            continue
        hot = 1.0 if b >= B_C else 0.55
        out.append(f'<path d="{geo["path"]}" fill="none" stroke="{WHITE}" '
                   f'stroke-opacity="{0.20 + 0.20*hot:.2f}" stroke-width="1.1"/>\n')

        # the photon: position from animateMotion, colour and brightness from g(r)
        cols, ops, times = [], [], []
        n = geo["r"].size
        for i in range(0, n, max(1, n // 26)):
            gg = en.redshift_factor(geo["r"][i])
            cols.append(colour_at(geo["r"][i]))
            ops.append(f"{0.10 + 0.90 * en.observed_flux(gg):.3f}")
            times.append(f"{i / (n - 1):.3f}")
        if times[-1] != "1.000":
            gg = en.redshift_factor(geo["r"][-1])
            cols.append(colour_at(geo["r"][-1]))
            ops.append(f"{0.10 + 0.90 * en.observed_flux(gg):.3f}")
            times.append("1.000")
        # fade in and out at the edges so the loop point is invisible
        ops[0] = "0.000"
        ops[-1] = "0.000"
        ops[1] = f"{min(float(ops[1]), 0.9):.3f}"
        ops[-2] = f"{min(float(ops[-2]), 0.9):.3f}"

        dur = 5.0 + 2.2 * k
        begin = -1.1 * k
        # a halo and a core travel together: one animateMotion on the group
        out.append(
            f'<g opacity="0">\n'
            f'  <circle r="7" fill="{cols[0]}" opacity="0.16"/>\n'
            f'  <circle r="2.6" fill="{cols[0]}"/>\n'
            f'  <animateMotion dur="{dur:.2f}s" begin="{begin:.2f}s" '
            f'repeatCount="indefinite" path="{geo["path"]}"/>\n'
            f'  <animate attributeName="opacity" dur="{dur:.2f}s" begin="{begin:.2f}s" '
            f'repeatCount="indefinite" calcMode="linear" '
            f'values="{";".join(ops)}" keyTimes="{";".join(times)}"/>\n'
            f'  <animate attributeName="fill" dur="{dur:.2f}s" begin="{begin:.2f}s" '
            f'repeatCount="indefinite" calcMode="linear" '
            f'values="{";".join(cols)}" keyTimes="{";".join(times)}"/>\n'
            f"</g>\n")

    out.append(txt(B_CX, B_CY + 3.2, "2M", 8.5, "#5d6673", MONO, "middle"))
    ex = B_CX + B_S * 3 * np.cos(2.45)
    ey = B_CY + B_S * 3 * np.sin(2.45)
    out.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{ex-12:.1f}" y2="{ey+11:.1f}" '
               f'stroke="{AMBER}" stroke-width="0.6" stroke-opacity="0.5"/>\n')
    out.append(txt(ex - 13, ey + 21, "3M", 9.5, AMBER, MONO, "end"))
    ex = B_CX + B_S * B_C * np.cos(2.05)
    ey = B_CY + B_S * B_C * np.sin(2.05)
    out.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{ex+2:.1f}" y2="{ey+20:.1f}" '
               f'stroke="{BLUE}" stroke-width="0.6" stroke-opacity="0.5"/>\n')
    out.append(txt(ex + 4, ey + 30, "b\u1d04", 9, BLUE, MONO))
    return "".join(out), [r["b"] for r in (geodesic(b) for b in rays) if r]


# ------------------------------------------------------------------ zone C: the sky
def sky():
    out = []
    r_sh = C_S * B_C
    out.append(f'<defs><radialGradient id="glow" cx="50%" cy="50%" r="50%">'
               f'<stop offset="{r_sh / 118:.3f}" stop-color="{WHITE}" stop-opacity="0"/>'
               f'<stop offset="{(r_sh + 1) / 118:.3f}" stop-color="{colour_at(3.0, 7200.0)}" stop-opacity="0.55"/>'
               f'<stop offset="{(r_sh + 7) / 118:.3f}" stop-color="{AMBER}" stop-opacity="0.16"/>'
               f'<stop offset="1" stop-color="{AMBER}" stop-opacity="0"/>'
               f"</radialGradient></defs>\n")
    out.append(f'<circle cx="{C_CX}" cy="{C_CY}" r="118" fill="url(#glow)"/>\n')
    out.append(f'<circle cx="{C_CX}" cy="{C_CY}" r="{r_sh:.2f}" fill="#000"/>\n')
    ring_c = colour_at(3.0, 7200.0)
    out.append(f'<circle cx="{C_CX}" cy="{C_CY}" r="{r_sh:.2f}" fill="none" '
               f'stroke="{ring_c}" stroke-width="1.7" stroke-opacity="0.92"/>\n')
    out.append(f'<circle cx="{C_CX}" cy="{C_CY}" r="{r_sh + 3.4:.2f}" fill="none" '
               f'stroke="{AMBER}" stroke-width="0.8" stroke-opacity="0.35"/>\n')
    ex = C_CX + r_sh * np.cos(2.30)
    ey = C_CY + r_sh * np.sin(2.30)
    out.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{ex-26:.1f}" y2="{ey+18:.1f}" '
               f'stroke="{WHITE}" stroke-width="0.6" stroke-opacity="0.6"/>\n')
    out.append(txt(ex - 28, ey + 22, "b\u1d04 = 3\u221a3", 9.5, WHITE, MONO, "end"))
    return "".join(out)


def main():
    rng = np.random.default_rng(7)
    stars = "".join(
        f'<circle cx="{rng.uniform(0, W):.0f}" cy="{rng.uniform(70, 380):.0f}" '
        f'r="{rng.uniform(0.5, 1.25):.1f}" fill="#ffffff" '
        f'opacity="{rng.uniform(0.06, 0.30):.2f}"/>' for _ in range(120))

    css = """
@media (prefers-reduced-motion:reduce){animate,animateMotion{display:none}}
"""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img" aria-label="A black hole drawn three '
           f'ways: the embedded metric, the null geodesics coloured by redshift, '
           f'and the shadow seen from infinity.">\n'
           f"<style>{css}</style>\n"
           f'<rect width="{W}" height="{H}" rx="14" fill="{BG}"/>\n')
    svg += stars + "\n"

    svg += txt(28, 38, "One black hole, three ways of looking at it", 20, INK, weight="600")
    svg += txt(28, 58, "the same object as a metric, as light, and as a photograph",
               12, DIM)

    # zone labels
    for x, name in ((28, "SPACE"), (B_CX - 108, "LIGHT"), (C_CX - 96, "THE SKY")):
        svg += txt(x, 92, name, 9.5, DIM, MONO, extra=' letter-spacing="2.4"')
    for x in (B_CX - 122, C_CX - 110):
        svg += (f'<line x1="{x}" y1="80" x2="{x}" y2="392" stroke="{RULE}" '
                f'stroke-width="1"/>\n')

    svg += funnel()
    body, _ = light()
    svg += body
    svg += sky()

    # captions, one per zone, in the same voice
    caps = ((28, ("circumference 2\u03c0r,", "but longer to cross")),
            (B_CX - 108, ("photons coloured by", "g = \u221a(1 \u2212 2M/r) here")),
            (C_CX - 96, ("a shadow, and the ring", "where light wound twice")))
    for x, lines in caps:
        for k, line in enumerate(lines):
            svg += txt(x, 368 + 13 * k, line, 9.5, DIM, MONO)

    # the energy legend: one ramp, the whole story
    x0, x1, y = 296, 496, 412
    stops = "".join(
        f'<stop offset="{i/40:.3f}" stop-color="{colour_at(2.0001 + i / 40 * 30)}"/>'
        for i in range(41))
    svg += (f'<defs><linearGradient id="ramp" x1="0" x2="1">{stops}</linearGradient>'
            f"</defs>\n")
    svg += f'<rect x="{x0}" y="{y}" width="{x1-x0}" height="7" rx="3.5" fill="url(#ramp)"/>\n'
    svg += txt(x0 - 9, y + 7.5, "r \u2192 2M", 9, DIM, MONO, "end")
    svg += txt(x1 + 9, y + 7.5, "r \u2192 \u221e", 9, DIM, MONO)
    svg += txt(W / 2, y + 27,
               "emitted at r, arrives as a blackbody at g\u00b7T, dimmed by g\u2074: "
               "g = 0.58 at 3M, 0.82 at 6M, 0 at the horizon", 9.5, DIM, MONO, "middle")
    svg += "</svg>\n"
    (OUT / "space-and-light.svg").write_text(svg)
    print(f"wrote {OUT / 'space-and-light.svg'}  ({len(svg)/1024:.0f} kB)")


if __name__ == "__main__":
    main()
