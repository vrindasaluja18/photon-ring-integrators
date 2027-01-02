# The whole project, explained from scratch

Written for someone who knows algebra and a little geometry, and wants the actual
mathematics rather than an analogy. Every claim here is measured somewhere in this
repository; the file names are given as we go.

---

## Part 0. The one sentence

> A camera near a black hole is a **machine that moves points around**: you choose a
> pixel, light comes out of it, and it lands somewhere on the sky. We study the
> *derivative* of that machine - how much the landing point moves when you nudge the
> pixel - because that derivative is what decides how bright the pixel is, and where
> images fold over themselves.

Everything else is detail.

---

## Part 1. What a ray is, and why it bends

A ray is a curve through space, `x(s)`, where `s` is just a parameter that says how
far along you are. Light moves along curves that are "as straight as possible" in a
curved space; the rule for the black hole we use (a Schwarzschild black hole, mass
`M`) turns out to be exactly

```
    x''  =  - 3 M h^2 x / r^5          r = |x|,   h = |x cross v|
```

Read it slowly. `x''` is acceleration (change of velocity). The right side points
opposite to `x` - back towards the black hole - and gets enormous when `r` is small,
because `r^5` is in the denominator. `h` is the angular momentum of the ray; for one
ray it never changes, so it is a *constant* of that ray.

Three numbers fall out of this equation, and they are the whole story:

| number | meaning | value (with `M = 1`) |
|---|---|---|
| `r = 2M` | the horizon: nothing comes back | 2 |
| `r = 3M` | the photon sphere: light can orbit here | 3 |
| `b_c = 3√3 M` | the shadow edge: closer than this and the ray is eaten | 5.19615 |

`b` is the *impact parameter*: how far off-centre the ray was aimed. Rays with
`b < b_c` fall in. Rays with `b` slightly bigger than `b_c` loop around the photon
sphere once, twice, three times before escaping. That is why the shadow has a
bright thin ring around it: those looping rays.

*(code: `src/limence/geodesic.py`)*

---

## Part 2. The idea of a derivative

If `y = f(x)`, the derivative answers: **if I nudge `x` by a tiny `dx`, how much
does `y` move?**

```
    dy = f'(x) dx          f'(x) = lim  (f(x+dx) - f(x)) / dx
                                    dx->0
```

For one pixel and one sky coordinate that is all you need. But our machine has
**two** inputs (the pixel's horizontal and vertical position, call them `θ₁, θ₂`)
and **two** outputs (where on the sky you land, `β₁, β₂`). So the derivative is not
one number: it is a table of four numbers,

```
        [ dβ₁/dθ₁   dβ₁/dθ₂ ]        "if I nudge right, how much do I move
    J = [                  ]   =     right and up?"
        [ dβ₂/dθ₁   dβ₂/dθ₂ ]
```

That table is called the **Jacobian**. Each entry is an ordinary derivative.

---

## Part 3. Why `det J` is an area

Take a tiny square on the screen, one pixel by one pixel. Push it through the
machine. It comes out as a tiny **parallelogram** on the sky. The Jacobian tells you
exactly how the square's two edges get stretched and rotated, and the
**determinant** tells you the area of that parallelogram:

```
    area of the image of one pixel  =  |det J| x (area of the pixel)
```

For a 2×2 matrix, `det J = a d - b c` where the matrix is `[[a,b],[c,d]]`. If
`det J = 2`, one pixel of sky is smeared over two pixels' worth of area. If
`det J = 0.5`, it is squeezed into half. If `det J = 0`, the square has been
flattened to a line: **that is a fold**.

Brightness works the other way round. Squeezing light into a smaller area makes it
brighter, so

```
    magnification  μ = 1 / |det J|
```

This is not a rendering trick; it is conservation of energy written as an area
statement. *(code: `src/limence/tangent.py`)*

---

## Part 4. Folds, sheets, and the two things people call "caustics"

Picture folding a paper map. Most of the paper is fine: nearby points stay nearby.
Along the crease, the paper is doubled over, and the crease casts a shadow on the
table.

* **Crease** = where `det J = 0`. The map is *singular*. This is the shadow edge.
* **Sheet** = the map is many-to-one but locally perfect: two different pixels land
  on the same sky point. The photon ring is a stack of sheets, `n = 0, 1, 2, ...`
  windings.

The difference matters enormously. A detector that looks for `det J → 0` sees the
crease and is **blind** to the sheets. And a map can be many-to-one without ever
being singular: `z → z²` is perfectly smooth everywhere except at `0`, yet it is
two-to-one. The photon ring is the `z²` case, not the crease case.

**Measured:** walking a ray towards `b_c`, the number of folds grows like
`log(1/(b - b_c))` - 4, 5, 5, 6, 6 crossings as `b/b_c - 1` goes from `1e-2` to
`1e-6`. The folds do not stop; they accumulate. *(table 5 of `results/first-run.md`)*

---

## Part 5. Two ways to move a curve forward, and why it matters

To actually compute the curve you cannot solve the equation on paper, so you step
forward in small jumps `dt`. Two schemes:

**RK4** takes four sample slopes per step and averages them cleverly. It is accurate
to order `dt⁴`, which is excellent. But it has no memory of the structure of the
problem.

**Verlet** (and its 4th-order cousin, Yoshida) does something different:

```
    v <- v + (dt/2) a(x)        half a kick
    x <- x + dt v               a full drift
    v <- v + (dt/2) a(x)        half a kick
```

Because it is built out of pieces that are each *exact* solutions of the physics, it
preserves the geometry of the motion: it conserves a quantity (energy) exactly, not
approximately. That property is called being **symplectic**.

**Measured** (`results/first-run.md`, table 2): the symplectic pair holds energy to
`1e-14`, RK4 drifts to `1.1e-3` near the photon sphere. And yet (table 4) RK4 gets
the shadow edge right to `0.007%` while plain Verlet is `18.6%` off at the same step
size.

So "structure preserving" and "accurate" are **different promises**, and this
project's first result was that the accurate one wins for images. That was a
falsified hypothesis, and it is recorded as such.

---

## Part 6. Propagating the derivative instead of re-shooting rays

The brute-force way to get `J` is: shoot a ray, shoot a nudged ray, subtract,
divide. That is a finite difference, and it has a noise floor: at distances around
800 the subtraction loses about 8 digits.

The smarter way is to carry the derivative **along with** the ray. If the ray
satisfies `x'' = a(x)`, then a small offset `δx` satisfies

```
    δx'' = A(x) δx           where  A = da/dx   (a 3x3 matrix)
```

So you integrate six more numbers per ray (two columns of `δ`) and get the exact
derivative. This is Igehy's "ray differential", and it is the difference between
estimating a derivative and knowing it.

**The trap that cost a day.** Our force depends on `h = |x × v|`, and `h` is itself
a function of the ray. So the chain rule needs one more term:

```
    δa = A δx + (da/dh) δh,        δh = ( δL . (δx cross v + x cross dv) ) / h
```

Forgetting `δh` makes the derivative wrong by a factor of **2.8** near the hole
(`det J` = -343.6 instead of -102.5). The lesson generalises: **if a force depends
on a conserved quantity, the derivative of that quantity is part of the derivative
of the force.** *(code: `src/limence/tangent.py`, test: `tests/test_tangent.py`)*

---

## Part 7. Stretching over many steps: the cocycle and QR

If one step has Jacobian `J₁`, two steps have `J₂J₁`, and `n` steps have
`J_n ... J₁`. That product is called a **cocycle**. Its growth rates are the
**Lyapunov exponents** - how fast a tiny uncertainty grows.

Naively multiplying matrices fails: every column collapses onto the same direction
within a few dozen steps, and the numbers overflow. The fix (Benettin) is to
re-orthonormalise every step with a **QR decomposition** `A = QR`, accumulate
`log|R_ii|`, and keep going. Then

```
    det(J_n ... J_1) = exp( sum of all log|R_ii| )
```

which is another way to get the magnification, this time stable over thousands of
steps. *(code: `src/limence/tangent.py::lyapunov_qr`)*

---

## Part 8. Injective or not: the question that pairs ask

A map is **injective** if different inputs always give different outputs. `z → z²`
is not injective. The lens map is not injective either: several pixels land on the
same sky point.

You cannot test injectivity by looking at one point - it is a statement about
**pairs**. So we measure it with pairs:

* take two pixels next to each other on the screen. They **must not** land in the
  same texel; if they do, the image lost resolution there.
* take two pixels far apart. If they land in the same texel, that is a **multiple
  image** - correct, not a defect.

**Measured** (table 6): with no lens, collisions start exactly when one texel
becomes bigger than one pixel - that is the ruler. With the black hole, the lens
stays resolved *past* that point: it spreads the image rather than crushing it.
*(code: `src/limence/injectivity.py`)*

---

## Part 9. From points to mass: three integrals

A physics engine cannot use points; it needs **volume**, **centre of mass**, and
**inertia**. All three are integrals over the solid `V`:

```
    volume        V  = ∫ 1 dV
    centre        c  = (1/V) ∫ x dV
    inertia       I  = ∫ ( |x|^2 · 1 - x x^T ) dV        (a 3x3 matrix)
```

`I` is the thing that says how hard the object is to spin, and in which directions.
A tall thin object is easy to spin about its long axis and hard about the others.

How do you compute an integral over a complicated shape? You chop it into
**tetrahedra** (triangular pyramids) and use a closed formula for each one. For a
tetrahedron with vertices `a, b, c, d` and volume `V`:

```
    centre of that tetra   = (a + b + c + d) / 4
    second moment          = (V/20) ( a a^T + b b^T + c c^T + d d^T + S S^T )
                             where S = a + b + c + d
```

Sum over all tetrahedra and you have exact answers, not estimates. We check them
against shapes whose answers are known: a cube must give `m a²/6`, a `1×2×3` box
must give `(2.5, 5, 6.5)`. *(code: `src/limence/shape.py`, `tests/test_shape.py`)*

---

## Part 10. Why a physics engine needs "convex"

A **convex** shape is one where the straight line between any two of its points
stays inside. A ball is convex; a donut is not; a chair is definitely not.

Collision detection is easy and fast for convex shapes and hard for everything
else, so engines decompose objects into convex pieces. MuJoCo goes further: a mesh
you hand it is treated as its **convex hull** - the tight rubber band around it.

That is why a perfectly reconstructed donut becomes a **solid puck**: the hull
fills the hole. Measured: drop a ball through a torus's hole.

| what the engine was given | where the ball ends up |
|---|---|
| one mesh (convex hull) | z = 0.640 - rests on top |
| 14 capsules around the ring | z = 0.140 - falls through |

No amount of extra triangles fixes this. Only a **decomposition** does.
*(code: `scripts/physics_study.py`, `docs/gaussians-to-physics.md`)*

---

## Part 11. What we actually measured

| question | answer |
|---|---|
| Does a symplectic integrator make better images? | **No.** RK4 wins the shadow edge 0.007% vs 18.6% |
| Does it conserve energy? | Yes, at roundoff, 10 orders better than RK4 |
| How many folds at the shadow edge? | Infinitely many, accumulating like `log(1/(b-b_c))` |
| Does the lens lose information? | No - it duplicates it across sheets |
| Is a box proxy good enough for physics? | No: 1.7x wrong inertia (cylinder), 2.4x (torus) |
| Does a settle test catch that? | No - every representation rests at 0.4999 m |
| Does the visual mesh matter for physics? | Not at all |

---

## Part 12. The mistakes, kept on purpose

1. **A hypothesis that died.** "Symplectic integration preserves image flux" -
   falsified by every metric we could measure. It stays in the README with a badge.
2. **A derivative that was wrong by 2.8x.** The missing `δh` term (Part 6).
3. **A validation test that lied.** The settle test passes for every
   representation, including ones with 2.4x wrong inertia (Part 11).
4. **A box fit that was ill-defined.** PCA on eight cube corners gives arbitrary
   axes; the "min-volume box" needs the convex hull's face normals instead.

Knowing which check would have caught which mistake is most of the engineering.
