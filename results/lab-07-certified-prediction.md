# Lab 07 — the neural renderer predicts; this library certifies

The slogan is not a division of labour, it is a claim about *what is worth
learning*. A learned field spends parameters on the shape of its own answer. Near
a black hole the shape is not learnable and does not need to be: the number of
images is an integer, the place they merge is a root of an integral, the way the
field blows up there is a determinant, and most of the fold set is below the
pixel pitch. `src/limence/certify.py` returns those four things, and each one deletes
work rather than predicting it.

```bash
python lab/lab07_certify.py       # ~40 s, needs scipy
python -m pytest tests/test_certify.py -q
```

**Machine.** AMD EPYC 9B14, numpy 2.6.0, scipy, Python 3.13. Camera at `D = 800`,
`M = 1`, 2° field, 1080 pixels unless stated.

| certificate | the number | what it removes |
|---|---|---|
| multiplicity | 0.87 % of the screen is multi-image (1.01 % of the annulus) | a per-sheet model on 0.9 % of pixels; a single-valued model is *provably* right on the other 99 % |
| image count | an integer, one quadrature | any learned multiplicity, and any loss that tries to fit a count |
| singular form | `det J ~ c (u − u₀)`, exponent measured `p = 1.000` | the 1/d blow-up: the field is smooth once divided by it |
| blindness | at 2°/1080 px **2 of 5 folds** are above one pixel | training labels that no detector could produce |

## 1. Multiplicity — the map is single-valued almost everywhere

The `n`-th image exists for every `n` with `nπ < turning(b)`, so the count is a
floor of a monotone function. It is an integer, and the certificate is one
quadrature:

| region | images | fraction of screen | fraction of visible annulus |
|---|---:|---:|---:|
| `b < b_c` | 0 (captured) | 13.9 % | — |
| `b_c < b < b_2 = 5.357` | ≥ 2 | 0.87 % | 1.01 % |
| `b < b_3 = 5.203` | ≥ 3 | 0.03 % | 0.04 % |
| `b < b_4 = 5.196` | ≥ 4 | 0.003 % | 0.003 % |

That 0.87 % is the photon ring, and it is the whole picture. A single-valued
network is therefore not merely "approximate" on 99 % of the screen — it is
*exactly right* there, and the library can say which 99 % before a model is
trained. A tile certificate costs **874 µs against 27.4 ms** for the ray it
replaces (32× cheaper), and it is sound over the tile, not at a sample of it.

## 2. The singular form — factor out what the map already knows

`det J` vanishes at a fold, so brightness = emission/|det J| has a `1/d`
singularity that a smooth model cannot represent. The exponent is measurable and
it is what theory says:

```
    |det J| ~ |u - u0|^p        p = 1.000      (a fold is a simple zero)
    u0 from the lattice: -3.475474   refined on 16 traced samples: -3.482502
```

The lattice gives the fold for free; 16 already-traced samples refine the zero to
`7e-3` (the finite-camera offset from lab 06). Then fit only the smooth factor
`emission = brightness × |u − u0|` at degree 12, on 400 samples, and predict 600
untraced points:

| `|u − u₀|` | fit the field | fit emission + certified zero | ratio |
|---|---:|---:|---:|
| 0 … 5e-3 | 9.74e-01 | 4.05e-01 | 2.4× |
| 5e-3 … 2e-2 | 2.69e-02 | **8.57e-04** | 31× |
| 2e-2 … 5e-2 | 1.47e-02 | **6.14e-05** | 240× |
| 5e-2 … 0.2 | 1.38e-02 | **6.70e-06** | 2 062× |
| 0.2 … 2.0 | 6.79e-03 | **7.24e-07** | 9 377× |

Same samples, same degree, same model class. The certificate is worth three
orders of magnitude in the outer bins and it costs nothing: `det J` rides along
with the ray the renderer already traced.

The innermost bin is the honest part. There the reconstruction is limited by the
*zero's* precision — dividing by `|u − u₀|` at `|u − u₀| ~ 10⁻³` needs `u₀` known
to better than that — and no fit can supply it. Which is the useful conclusion
rather than a defect:

```
    |u - u0| < 5e-3     singular    trace it     (1.0 % of the span, plain fit 0.97 wrong)
    5e-3 .. 4e-2        modelled    certified    8.57e-04
    > 4e-2              smooth      plain fit    1.47e-02
```

**The certificate's product is a partition, not a prediction.** One traced
sample on the 1 % of the span where the field is singular, a certified model on
the next 20 %, and a cheap fit on the rest — worst modelled error `1.5e-2`
against `0.97` for a model that has to eat the fold.

## 3. Blindness — labels the detector cannot produce

At 2° and 1080 pixels the pixel pitch is `2.6e-2` in `b`, and consecutive folds
are `e^-π` apart, so:

| field of view | pixels | folds with a label |
|---|---:|---|
| 2° | 1080 | `n=2, 3` — **2 of 5** |
| 2° | 4096 | `n=2, 3` — 2 of 5 |
| 0.1° | 1080 | `n=2, 3, 4` — 3 of 5 |

A fold below the pixel pitch is not a hard target, it is an unobservable one. No
sampler finds it, no loss can score it, and a network trained to predict it is
being taught to fit the noise floor. Two of five folds belong in the label space
at the resolution anyone actually renders at.

## 4. What this is *not*

It is not a faster predictor, and it is not a world model. Nothing here competes
with a learned renderer on radiance: the emission, the texture, the disk,
whatever fills the frame is exactly what the model should learn. The certificates
only refuse to let a model guess at things that are decidable, and the four above
- count, location, exponent, visibility - are decidable in closed form.

It is also not free of assumptions:

- the emission in §2 is a smooth stand-in (`1 + 0.25 sin(2.7u + 0.4)`), because
  the point is the singular factor, not the disk model;
- the lattice is exact only up to the finite-camera leg (`2b/D = 0.004 π`), which
  is why §2 refines `u₀` from traced samples rather than trusting it;
- and at **Kerr** the screen is not axisymmetric, `turning(b)` does not exist, and
  the fold set is a 2-D curve — there the certificate itself becomes the thing
  you would learn, and the Schwarzschild law is the ground truth to validate it
  against.
