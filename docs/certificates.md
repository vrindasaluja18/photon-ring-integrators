# Certificates: the part of a prediction that is not learnable

The black hole in this repository is **instance #1**. The claim being tested is
domain-independent, and this page states it without any astrophysics in it.

## The claim

A predictor is a map `p: query → answer`. Some of what it is asked to predict is
not a property of the scene; it is a property of the map, and it is computable
before any model exists:

| # | certificate | what it is | how it is obtained |
|---|---|---|---|
| 1 | **count** | how many branches pass through a query | integer, from the map's monotonicity |
| 2 | **critical set** | where that count changes | bracketed root of a callable |
| 3 | **order** | how branches separate there | local exponent, fitted |
| 4 | **observability** | whether branches are above the sampling scale | an inequality |
| 5 | **transport** | the Jacobian weight, per branch | derivative of the map |

A learned model is admissible only where 1, 4 and 5 are trivial: one branch,
above the pixel, finite Jacobian. Everywhere else the map decides.

## Two mechanisms, and why the difference matters

A count changes for one of two reasons, and they are not interchangeable:

```
folding target    the map has a critical point    -> two branches born/die together   order 2
periodic target   the map's value crosses a period -> one branch opens, no criticality  order 1
```

Instance #1 has the second (the sky wraps; the count is `floor(Φ/π)`). Instance
#2 has the first. Both are roots of a callable, so both cost one bisection - but
the certificate must say which, because it decides whether the count is a floor
or a square-root branch.

## Instance #2: a height field at a grazing angle

No physics, no camera, no black hole. A surface `z = h(x)` seen from a direction
`θ` off the surface:

```
s(x)  = h(x) cos θ − x sin θ          the image coordinate of surface point x
s'(x) = h'(x) cos θ − sin θ           folds where h'(x) = tan θ
det J  = dx/ds = 1/s'
```

That is the structure of layered depth, occlusion layers, and any oblique
projection. Run `python lab/lab09_two_instances.py`:

| | instance #1 (black hole) | instance #2 (grazing surface) |
|---|---|---|
| count | `floor(Φ/π)` | branches of `s(x)` |
| critical set | `Φ(b) = nπ` | `s'(x) = 0` (6 turning points) |
| order, measured | **1.000** | **2.000** |
| observability | `e^{-nπ}` vs pixel | `sqrt(Δs)` vs pixel |
| transport | `|det J| → 0` (brightness → ∞) | `|det J| → ∞` (brightness → 0) |
| multi-branch share of the image | **0.87 %** | **2.95 %** (1.45 % two, 1.50 % three) |

Same five questions, same functions, opposite singular limit. The certificate is
what tells you which case you are in - and that is exactly the information a
model cannot infer from data, because in both cases the data looks like a
smooth image.

The sparsity is the same too: **97 % single-valued, ~1-3 % carrying the
multiplicity**, and the multi-branch part is where the picture is interesting.

## Where this lands in a world model

A world model is a map too - `observation → state`, or `state → next observation`.
The certificate layer applies to the **observation map** `π: state → image`,
because that is where multiplicitiy and criticality live (occlusion, silhouettes,
grazing surfaces, any non-injective projection).

Three consequences that are not metaphors:

1. **The loss measure is a change of variables.** Pixel-space MSE weights by area
   in *image* space; the quantity you care about weights by area in *state*
   space. The correction factor is `|det J|`. An unweighted loss over an oblique
   projection is systematically wrong on the foreshortened regions - which is
   the same statement as `p_state = p_image / |det J|`.
2. **The target normalisation must be factored out.** Any quantity that scales
   with the sampling scale (here `ln(ε_far/ε_pix)`) is a moving target: the same
   scene has a different value at a different resolution. Factor it and the
   model is resolution-independent by construction.
3. **The abstain region is computable.** Where the count is not one, or the
   feature is below the pixel, the target is either an integer you can compute
   or a value you cannot observe. Either way it does not belong in a regression.

The interface that follows is three arrays, not one:

```
certificate(map, query) -> partition   which branch, or "trace it"
                           measure     |det J| per branch  (the loss weight)
                           normalisation  the scale-dependent factor to divide out
```

The model is then defined on the complement of the partition, with a bounded,
smooth, resolution-independent target - the emission, not the geometry.

## What is and is not claimed

**Claimed, with numbers:** the five certificates are computable for both
instances from the map alone; the two mechanisms are distinguishable by a fitted
exponent (1.000 vs 2.000); the multiplicitiy is sparse in both (0.87 %, 2.95 %);
and in instance #1 factoring out the certified singularity is worth 31x to
9377x at equal samples.

**Not claimed:** that this improves a world model on a benchmark. Instance #2 is
a proxy for layered depth, not a dataset. The next experiment is the one that
would turn the framework into a result: take a layered-depth or occlusion-heavy
dataset, compute certificates for the observation map, and compare a model
trained on `image` against one trained on `image × |det J|` with the count and
normalisation supplied. If the second is not better on the multi-branch region,
the framework is wrong where it matters.
