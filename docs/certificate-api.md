# Certificates as data

`limence.certificate` turns the five questions into a container that can be computed for a
whole screen, stored, audited and tested. It knows nothing about physics.

```python
from limence import certificate as C

m = C.Map(f, lo, hi, dim=1, jac=None, name="map")   # a callable and, optionally, its Jacobian
cert = C.certify_sweep(m, xs, value=None, pitch=None)
audit = C.audit(cert)
```

## The three structures

| | fields | rule |
|---|---|---|
| `Map` | `f, lo, hi, dim, jac, name` | `f` is vectorised; `jac` is exact or omitted |
| `Certificate` | `x, det_j, sheet, count, margin, status, folds, pitch` | one row per query point, all `np.ndarray` |
| `Audit` | counts and fractions derived from a `Certificate` | never re-evaluates the map |

`Certificate` is columnar, so a screen is one object: slice it, store it, diff two of them.

## The invariants, enforced in `__post_init__`

1. **`-1` is never an answer.** `count == -1` means the count was not computable;
   `count >= 1` everywhere else. A count of `0` raises. So does a `sheet` of `0` on an
   undefined row.
2. **`status` is `OK` only where the map is finite.** Everywhere else `det_j == 0.0`,
   `sheet == -1`, and the row is excluded from every audit fraction. `sheet >= 0` is
   exactly the set of rows the certificate stands behind.
3. **A count is a claim of local invertibility.** Where `det J` vanishes the map has a
   continuum of preimages, so the count is refused (`-1`) even when a global count exists.
4. **`margin` is branch separation, not slope.** It is the distance, in the query domain,
   between a row and the nearest *other* preimage of the same value, divided by the pitch.
   At a fold it is exactly `0`. `blind = margin < 1`: the two branches are closer than one
   sample, so no sampler at that pitch can label them apart.
5. **`singular` is not `fold`.** A fold is a point where the sign of `det J` changes and the
   branches remain countable. A map singular over an interval has no inverse anywhere and
   no count; the threshold is `|det J| <= 1e-12 * max|det J|` on the certificate.

## What each question costs

| question | field | how |
|---|---|---|
| how many branches | `count` | `certify_map.branch_count` over the folds, refused where singular |
| where the count changes | `folds` | sign changes of `det J`, bisected to `1e-15` relative |
| how the branches separate | `margin` | nearest other preimage, bisected; `0` at a fold |
| is it above the sampling scale | `blind` | `margin < 1`, an inequality |
| the Jacobian weight | `det_j` | exact if supplied, else central differences with a measured step |

The difference step is not a constant: `_difference_step` balances truncation `h^2|f'''|/6`
against roundoff `eps|f|/h` at `h = (eps|f|/|f'''|)^(1/3)`, with both factors measured on
the map being differentiated.

## Three instances, measured

`PYTHONPATH=src python lab/lab11_world_models.py`

| instance | folds | max sheet | blind | singular | counts refused |
|---|---|---|---|---|---|
| rollout endpoint vs one physical parameter | 1 at `p = 1.000000` | 1 | 5 | 1 | 1 |
| depth against albedo, same image for every member | 0 | 0 | 0 | 201 of 201 | 201 |
| height field at a grazing angle | 2 at `±0.3539` | 2 | 4 | 0 | 0 |

The middle row is the shape-radiance trade-off written as a map: `albedo / depth^2` is
constant along `albedo = (d/D0)^2`, so every depth explains the pixel. The certificate does
not report "1 image" or a fold; it reports **201 singular rows and no count**, because a
continuum of explanations is not a countable ambiguity.

The first row is the parameter ambiguity: two values, `0.5` and `1.5`, produce the same
rollout endpoint `-0.25`. The fold is at `1.0`; inside `|p - 1| < 0.1581` the two branches are
closer than the pitch, and the certificate says so rather than choosing.

## Tests

`tests/test_certificate.py` — 12 tests, including: a count of zero is refused, a sheet on an
undefined row is refused, the sheet index equals the number of folds before the row, an
unanswerable count is `-1` and never `0`, a rank-deficient map is `singular` and not merely
folded, a 2-D rotation preserves area, and a degenerate 2-D map has determinant zero.
