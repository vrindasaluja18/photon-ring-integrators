# Gaussians -> physics: what survives MuJoCo

density = 1, timestep 2 ms, 4 s per run.

## 1. Rest height after a drop (analytic vs hull vs box)

| object | analytic | convex hull | OBB | expected rest height |
|---|---|---|---|---|
| cube | 0.4999 | 0.4999 | 0.4999 | 0.5 |
| cylinder | 0.4999 | 0.4999 | 0.4999 | 0.5 |

## 2. Mass properties of the same three representations

| object | rep | volume | I1 | I2 | I3 |
|---|---|---|---|---|---|
| cube | analytic | 1.0000 | 0.1667 | 0.1667 | 0.1667 |
| cube | hull | 1.0000 | 0.1667 | 0.1667 | 0.1667 |
| cube | OBB | 1.0000 | 0.1667 | 0.1667 | 0.1667 |
| cylinder | analytic | 0.7832 | 0.0976 | 0.1141 | 0.1141 |
| cylinder | hull | 0.7832 | 0.0976 | 0.1141 | 0.1141 |
| cylinder | OBB | 0.9957 | 0.1652 | 0.1656 | 0.1656 |
| torus | analytic | 0.7297 | 0.1591 | 0.1591 | 0.2957 |
| torus | hull | 0.9929 | 0.1780 | 0.1780 | 0.3197 |
| torus | OBB | 1.4450 | 0.3781 | 0.3781 | 0.6960 |

## 3. Topology: does a ball dropped through the hole get through?

MuJoCo mesh geoms are convex, so a mesh torus *is* its convex hull.

- single convex hull (mesh geom): ball ends at z = 0.640 -> **rests on top**
- 14 capsules, convex decomposition: ball ends at z = 0.140 -> **passes through**
