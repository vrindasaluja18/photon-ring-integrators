/* Scalar RK4 null-geodesic kernel, struct-of-arrays.
 *
 * Same expression tree as src/limence/geodesic.py::_integrate_many_numpy, one ray
 * per iteration: the batched numpy kernel compacts the active set every step,
 * this one simply exits each ray's loop when it is done. Built -O3 -march=native
 * by limence/backends_c.py at first use; nothing here is hand-vectorised, and
 * results/lab02-c-kernel.md explains why that is deliberate.
 *
 * Units: G = c = M = 1. Horizon r = 2m, "escaped" when r > D moving outward.
 */

#include <math.h>
#include <stdint.h>

#define PRT_ESCAPED 0
#define PRT_CAPTURED 1
#define PRT_TRUNCATED 2

static inline double prt_norm3(double a, double b, double c) {
    return sqrt(a * a + b * b + c * c);
}

void prt_trace(const double *bs, int64_t n,
               double dt, double D, double lam_max, double m,
               double *x, double *v, double *h, double *E,
               int32_t *steps, double *lam, int8_t *status)
{
    const double r_h = 2.0 * m;

    for (int64_t i = 0; i < n; ++i) {
        double x0 = -D, x1 = bs[i], x2 = 0.0;
        double v0 = 1.0, v1 = 0.0, v2 = 0.0;

        const double c0 = x1 * v2 - x2 * v1;
        const double c1 = x2 * v0 - x0 * v2;
        const double c2 = x0 * v1 - x1 * v0;
        const double hh = prt_norm3(c0, c1, c2);
        const double r0 = prt_norm3(x0, x1, x2);
        E[i] = (v0 * v0 + v1 * v1 + v2 * v2) - 2.0 * m * hh * hh / pow(r0, 3.0);
        h[i] = hh;

        const double cc = ((-3.0 * m) * hh) * hh;
        int32_t nstep = 0;
        double elapsed = 0.0;
        int8_t st = PRT_TRUNCATED;

        while (elapsed < lam_max) {
            double r = prt_norm3(x0, x1, x2);
            double r5 = pow(r, 5.0);
            const double a0 = (cc * x0) / r5, a1 = (cc * x1) / r5, a2 = (cc * x2) / r5;

            const double y0 = x0 + 0.5 * dt * v0;
            const double y1 = x1 + 0.5 * dt * v1;
            const double y2 = x2 + 0.5 * dt * v2;
            const double w0 = v0 + 0.5 * dt * a0;
            const double w1 = v1 + 0.5 * dt * a1;
            const double w2 = v2 + 0.5 * dt * a2;

            r = prt_norm3(y0, y1, y2);
            r5 = pow(r, 5.0);
            const double b0 = (cc * y0) / r5, b1 = (cc * y1) / r5, b2 = (cc * y2) / r5;

            const double z0 = x0 + 0.5 * dt * w0;
            const double z1 = x1 + 0.5 * dt * w1;
            const double z2 = x2 + 0.5 * dt * w2;
            const double u0 = v0 + 0.5 * dt * b0;
            const double u1 = v1 + 0.5 * dt * b1;
            const double u2 = v2 + 0.5 * dt * b2;

            r = prt_norm3(z0, z1, z2);
            r5 = pow(r, 5.0);
            const double d0 = (cc * z0) / r5, d1 = (cc * z1) / r5, d2 = (cc * z2) / r5;

            const double q0 = x0 + dt * u0;
            const double q1 = x1 + dt * u1;
            const double q2 = x2 + dt * u2;
            const double p0 = v0 + dt * d0;
            const double p1 = v1 + dt * d1;
            const double p2 = v2 + dt * d2;

            r = prt_norm3(q0, q1, q2);
            r5 = pow(r, 5.0);
            const double e0 = (cc * q0) / r5, e1 = (cc * q1) / r5, e2 = (cc * q2) / r5;

            x0 = x0 + dt / 6.0 * (v0 + 2 * w0 + 2 * u0 + p0);
            x1 = x1 + dt / 6.0 * (v1 + 2 * w1 + 2 * u1 + p1);
            x2 = x2 + dt / 6.0 * (v2 + 2 * w2 + 2 * u2 + p2);
            v0 = v0 + dt / 6.0 * (a0 + 2 * b0 + 2 * d0 + e0);
            v1 = v1 + dt / 6.0 * (a1 + 2 * b1 + 2 * d1 + e1);
            v2 = v2 + dt / 6.0 * (a2 + 2 * b2 + 2 * d2 + e2);

            elapsed += dt;
            nstep += 1;

            r = prt_norm3(x0, x1, x2);
            if (r < r_h) { st = PRT_CAPTURED; break; }
            if (r > D && (x0 * v0 + x1 * v1 + x2 * v2) > 0.0) { st = PRT_ESCAPED; break; }
        }

        x[3 * i + 0] = x0; x[3 * i + 1] = x1; x[3 * i + 2] = x2;
        v[3 * i + 0] = v0; v[3 * i + 1] = v1; v[3 * i + 2] = v2;
        steps[i] = nstep;
        lam[i] = nstep * dt;   /* same accumulation rule as the numpy kernel */
        status[i] = st;
    }
}
