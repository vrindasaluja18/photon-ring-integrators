# Raycast audit: what is real, what I got wrong, and what is left

Superseded draft: an earlier version of this file reported a 21.9 % cone miss rate
and 5.6 % off-surface barrel hits. **Both numbers were wrong**, and the reason is
worth keeping: my referee modelled the *infinite* cone and the *infinite* barrel
surface, not the truncated solids the engine actually uses. A ray that leaves the
solid below its base satisfied my `F = 0` and was counted as a missed hit. The
referee has to be the same set as the code, including the truncation:

```
F_truncated(p) = max( lateral(p), |p_z| - half_height )
```

With that fix the numbers drop by 4x. Lesson: when a test disagrees with the code,
check the test's definition of the object first.

## Corrected results (4000 random rays each)

| primitive | hit/miss disagreements | worst \|t - t_ref\| | off-surface hits | worst residual |
|---|---|---|---|---|
| cone `r=0.5 hh=0.5` | **228 (5.7 %)** | 1.1e-14 | 0 | 7.1e-15 |
| cylinder `r=0.5 h=0.5` | 0 | 1.8e-15 | 0 | 6.7e-16 |
| barrel `r=0.4 h=0.4 br=1` | **79 (2.0 %)** | 2.0e-03 | 51 (1.3 %) | 1.3e-04 |
| ellipsoid `0.3/0.5/0.7` | 0 | 8.9e-15 | 0 | 2.1e-14 |
| box `0.5/0.4/0.3` | 0 | 1.8e-15 | 0 | 2.8e-16 |

## The cone is real, and already being fixed

Current `main`: 347 false misses in 6000 rays (5.8 %), zero false hits, every
reported distance exact to 1e-14 - the selection is wrong, not the geometry.

That is issue **#5814**, and PR **#5815** rewrites the routine. I transcribed the
PR's version and ran the same harness:

| cone | false misses | false hits | worst \|dt\| | off-surface |
|---|---|---|---|---|
| `main` | 347 / 6000 (5.8 %) | 0 | 1.1e-14 | 0 |
| PR #5815 | **0 / 6000** | 0 | 2.4e-15 | 0 |

So the PR is correct, and this harness is an independent confirmation of it. That
is a useful comment on the PR, not a new issue - the user was right that this is
already known work.

## The barrel is the only thing not covered

The barrel path approximates the circular side profile with a truncated ellipsoid
plus one Newton step (documented). Measured against the correct truncated solid:

* distance error: **2.0e-03** worst case, residual **1.3e-04** - the approximation
  is good, much better than the docstring's caution implies;
* but **2.0 % of rays get the hit/miss decision wrong** - grazing rays where the
  approximated surface sits on the other side of the tangent.

No open issue mentions it (the search for `barrel` returns only #5814). If anything
here is worth filing, it is this, and it is a small thing.

## What to do with this

1. **Do not file the cone.** Comment on #5815 with the before/after table above.
2. **Offer the conformance test** as `newton/tests/test_raycast_conformance.py`:
   surface residual + sampling reference, random rays, every primitive. The
   existing tests are ~8 hand-picked rays per primitive; this is the property that
   generalises, and it is what would have caught #5814 in CI.
3. **Barrel**: mention the 2 % hit/miss rate in that test PR rather than opening a
   third issue.
4. **Level 3** (exact removal of recomputation) stands and is untouched by this:
   `map_ray_to_local` recomputes `transform_inverse(geom_to_world)` per (ray,
   shape), which is ray-independent, so hoisting it is bit-identical.

## The honest summary of this exercise

Two of my three claims were artefacts of my own referee. The one that survived
(the cone) was already reported by someone else. The durable output is not the
bug report - it is the **harness**: a property-based check that validated an open
PR in one run, and that would catch this class of defect in CI. That is worth more
than the bug, and it is the thing to offer.
