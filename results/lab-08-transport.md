# Lab 08 — the fold as a change of variables

*pbr-book 4ed, [§13.5 Transforming between Distributions](https://pbr-book.org/4ed/Monte_Carlo_Integration/Transforming_between_Distributions).*

If `y = T(x)` and `T` is a bijection,

```
    p_Y(y) = p_X(T⁻¹y) / |det J_T(T⁻¹y)|
```

and in the sampling direction: draw `x ~ p_X`, push it through `T`, and the density
arrives divided by the Jacobian. This repository has been computing `det J` as a
**detector** — where does it vanish — when the useful reading is that one: a
**transport factor**. Taking it seriously explains three things that were each
being treated separately.

```bash
python lab/lab08_transport.py        # ~20 s
```

| | the book's object | the object here |
|---|---|---|
| density ratio | `p_Y / p_X = 1/|det J_T|` | pixel brightness = `emission / |det J|` |
| footprint | `det J_T` = area scaling of `T` | `det J` = area of the pixel's footprint on the sky |
| warp to flatten a density | CDF of the target, applied to uniforms | `u = log(b/b_c − 1)`, the coordinate where folds are evenly spaced |
| solid angle ↔ area | `dω = cosθ dA / r²` | the same Jacobian read backwards: magnification |

## 1. Brightness is a density ratio, and the ratio is per preimage

A pixel's brightness is not a material property, it is how much sky the pixel
collects: `p_sky/p_screen = 1/|det J|`. That is the identity above with `T` = the
geodesic flow from screen to sky.

The book's hypothesis — `T` is a bijection — fails here, and it fails on the
pixels anyone looks at. A pixel inside the photon ring sees `n` preimages, so

```
    p_sky(β) = Σ_i p_screen(α_i(β)) / |det J(α_i(β))|          (sum over sheets)
```

and the number of terms is the integer from lab 07 (`floor(turning/π)`). Measured
at the outer fold, the two branches do not even share a Jacobian:

| | measured |
|---|---|
| zero, from the lattice (0 rays) | `u_k = −3.475474` |
| zero, refined on traced samples | `u₀ = −3.482489` |
| slope below the fold | `c_L = −7.1097e+05` |
| slope above the fold | `c_R = −6.2264e+05` |

The sides differ by **14 %**. A single `|det J|` for both is exactly the
single-valued assumption that a learned field makes, and it is wrong at the fold
by construction, not by training.

## 2. The transported density is not integrable, and the coefficient is predictable

With `det J = c(u − u₀)`, the transported density goes like `1/|u − u₀|`:

```
    M(ε) = ∫_{|u−u₀| > ε} du / |det J|   ≈   (1/|c_L| + 1/|c_R|) ln(1/ε)
```

| `ε` | `M(ε)` | `M / (pred · ln(1/ε))` |
|---:|---:|---:|
| 3e-2 | 1.1238e-05 | 1.064 |
| 1e-2 | 1.4488e-05 | 1.044 |
| 3e-3 | 1.7950e-05 | 1.026 |
| 1e-3 | 2.0902e-05 | 1.004 |
| 3e-4 | 2.2618e-05 | 0.926 |
| 1e-4 | 2.9298e-05 | 1.056 |

Measured log slope `2.927e-06` against the prediction `1/|c_L| + 1/|c_R| =
3.013e-06` — **3 % agreement**, from two slopes and a zero. Using one averaged
slope instead predicts it to 17 %: that 14 % is the sheet sum, and the sheet sum
is the book's hypothesis being violated.

So the flux through a fold is not a number. It is `ln(1/ε)` times a coefficient,
which means it is set by whatever cuts the integral off.

## 3. The cutoff is the pixel, which closes with lab 07

`ε` has a physical value: the pixel width measured in `u`, `ε_pix = Δb_pix/(b − b_c)`.

| fold | `b − b_c` | 2°/1080 px | 0.1°/1080 px |
|---:|---:|---|---|
| 2 | 1.61e-01 | cuts the log off at `ε = 0.16` | resolves 1.1 decades |
| 3 | 6.53e-03 | purely sub-pixel | cuts the log off inside the pixel |
| 4 | 2.81e-04 | purely sub-pixel | purely sub-pixel |

The same `e^-π` per order that makes folds *blind* (lab 07) makes the divergent
integral *saturate* (here). Two apparently different results are one statement
about the pixel pitch: it decides which folds exist and how much flux the fold
carries.

## What this buys, concretely

1. **A per-sheet Jacobian.** Any estimator that weights samples by magnification
   needs one `|det J|` per preimage; the sheet count is an integer certificate,
   so the sum is closed-form rather than guessed.
2. **A resolution-normalised field.** Brightness scales as `ln(ε_far/ε_pix)`. Divide
   it out and the target is resolution-independent by construction — one model,
   any resolution, instead of a model per render setting.
3. **A reason the singularity is not learnable.** A network fit to the field is
   fitting `1/|u − u₀|` with a branch-dependent amplitude and a logarithmic
   normalisation that depends on the render settings. Three facts, all certified,
   none of them a property of the scene.

## The honest diagnosis of why this took so long

Labs 04–07 asked *where* the folds are. That is a detection problem, and it has a
clean answer (`turning = nπ`), which is why the answer arrived late and looked
like a trick. The question that carries an algorithm is *how the density moves
across them*, and that is a change-of-variables problem: one factor per preimage,
a singular factor at the fold, and a normalisation that depends on the detector.
The book's chapter is the bookkeeping for exactly that, and it is the piece that
turns "we know where the folds are" into "we can sample and integrate across
them".
