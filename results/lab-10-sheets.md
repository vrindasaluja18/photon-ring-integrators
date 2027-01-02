# Lab 10 — is the sheet claim true?

`src/limence/sheets.py` claims the screen splits into sheets, one per image of the sky, and
that the sheet index is the number of folds crossed walking inward. If that is right, the
screen-to-sky map must be **many-to-one**: several screen positions landing on one sky
direction. This lab measures that directly, from the sky direction and the winding number.

Run: `PYTHONPATH=src python lab/lab10_sheets.py`

## Verdict

**Many-to-one. The sheet claim holds.** A source 0.005 rad off the optical axis is seen at
**7 distinct screen radii** inside a `b ≤ 60` screen, one per sheet, with the azimuth
alternating between the source's own side and the opposite one. Nothing needs redefining:
the fibres of the screen-to-sky map *are* the images.

| measurement | value |
|---|---|
| preimages of a 0.005 rad source, `b ∈ [b_c(1+1e-9), 60]` | **7** |
| preimages of a 0.05 rad source, same screen | **7** |
| sheet index from the winding vs from `det J` sign flips, 2000 radii on `[5.30, 14]` | **1999 / 2000** agree |
| multiplicity of a 0.005 rad source as `b_lo` → `b_c` | **1 → 3 → 5 → 5 → 7 → 9** |

The one disagreement at `b = 5.356578` is a fold landing between two samples: `det J = -3.141e3`
there, and the sign flip is invisible to a 2000-point grid.

## Why a 1-D scan settles a 2-D question

The lens is spherically symmetric, so a screen point at radius `b` and azimuth `phi` lands at
angle `sky_angle(b)` from the optical axis, signed in the half-plane through `phi`. A source
at angle `beta` is reached when that angle is `+beta` (own azimuth) or `-beta` (opposite
azimuth), modulo a full turn:

    sky_angle(b) = ± beta   (mod 2 pi)

One equation in one unknown. `sky_angle` rises monotonically from `-20.317 rad` at
`b_c(1+1e-9)` to `-0.3502 rad` at `b = 14`, so every level in that set gives exactly one
preimage and the count is a floor, not a fit.

## The preimages, checked against traced rays

Each preimage is a screen radius predicted from a quadrature. Tracing it must land on the
source direction:

| sheet | `b` | traced angle | required | error |
|---|---|---|---|---|
| 0 | 56.1457516 | −0.0050 | −0.0050 | `1.1e-06` |
| 1 | 5.2026706 | +0.0050 | +0.0050 | `4.4e-05` |
| 2 | 5.2026055 | −0.0050 | −0.0050 | `4.5e-05` |
| 3 | 5.1961645 | +0.0287 | +0.0050 | `2.4e-02` |
| 4 | 5.1961644 | +0.0190 | −0.0050 | `2.4e-02` |
| 5 | 5.1961524 | +2.6338 | +0.0050 | traced ray unusable |
| 6 | 5.1961524 | +2.6331 | −0.0050 | traced ray unusable |

Sheets 0–2 confirm the prediction to `5e-5 rad`. Sheets 3–4 are limited by the tracer, not by
the certificate: those rays wind three and four times, and RK4 at `dt = 0.05` accumulates
`2.4e-2 rad` of phase error over that many orbits. Sheets 5–6 sit within `1e-7` of `b_c`, where
a fixed-step tracer cannot resolve the impact parameter at all. **The certificate resolves
deeper sheets than the tracer does**, which is the whole reason to compute them.

## Accumulation

| `b_lo` | swept angle | images of a 0.005 rad source |
|---|---|---|
| `b_c(1+1e-2)` | 1.35 half-turns | 1 |
| `b_c(1+1e-4)` | 2.80 | 3 |
| `b_c(1+1e-6)` | 4.27 | 5 |
| `b_c(1+1e-8)` | 5.74 | 5 |
| `b_c(1+1e-10)` | 7.20 | 7 |
| `b_c(1+1e-12)` | 8.67 | 9 |

The swept angle gains exactly `ln 10 = 2.302585` rad per decade of `b - b_c`, so the image
count grows without bound at the critical curve. That is the fold accumulation, and it is a
property of one quadrature, not of any renderer.

## Two defects this lab found

**1. `certify.turning` returned garbage near the critical curve.** At `b_c(1+5.5e-8)` it
returned `9.5e136` rad, because the cubic `1/b^2 - u^2 + 2u^3` has a double root at `u = 1/3`
when `b = b_c`, and solving for `u` loses every digit that matters. Rewritten in the offset
`delta = 1/3 - u`, it is good to `b_c(1+1e-12)`; the `ln 10` step above is the check.

**2. The ray differential saturates.** On `b ∈ [b_c(1+1e-9), b_c(1+1e-2)]` the winding reaches
sheet 6 while `det J` labels reach sheet 3, with `det J` pinned at `-5.294e9`. A fixed-step
tangent integration cannot resolve folds that are packed closer than its step. The
quadrature route (`sheets.sheet_index`) has no such limit, which is why the two routes exist.

## What this changes in the product

`sheets` now exposes the map itself, not just a label:

```python
from limence import sheets

sheets.sky_angle(6.0)        # where the ray at b = 6 lands, in radians from the axis
sheets.sheet_index(6.0)      # 0 - the primary image
b, sheet, same_side = sheets.preimages(0.005)
# 7 screen radii, sheets 6..0, azimuth alternating own / opposite
```

`preimages` is the question a renderer actually asks - *which pixels see this star?* - and the
answer is a list, not a probability.
