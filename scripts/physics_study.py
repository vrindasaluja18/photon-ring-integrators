"""Does the reconstructed shape survive contact with a real physics engine?

MuJoCo is the engine here, not a stand-in for one: the same scenes a robotics
pipeline would load. Three representations of each object are compared.

    analytic   the native primitive (box, cylinder) with its exact inertia
    hull       the convex hull of the points a Gaussian scene would give you -
               and MuJoCo's mesh geoms *are* convex hulls, so this is what a mesh
               geom actually does
    decomposed the object split into convex parts, which is the only way an engine
               can represent a hole

Two measurements, both of which a renderer cannot make:
    1. where the object comes to rest (geometry and inertia together)
    2. whether a ball dropped through the hole gets through (topology)
"""

from __future__ import annotations

import os
import tempfile

import mujoco
import numpy as np

from limence import shape as sh

DT = 0.002
STEPS = 2000


def _obj(vertices, faces, tag):
    d = tempfile.mkdtemp(prefix="prt_")
    p = os.path.join(d, tag + ".obj")
    sh.write_obj(p, vertices, faces)
    return p


def run(xml, track=("obj",)):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(STEPS):
        mujoco.mj_step(m, d)
    out = {}
    for name in track:
        b = m.body(name).id
        out[name] = d.xpos[b].copy()
    out["qvel_max"] = float(np.max(np.abs(d.qvel)))
    return out


def scene(geoms, inertial=None, extra="", z0=1.0, asset=""):
    body_inertial = f"<inertial {inertial}/>" if inertial else ""
    return f"""
<mujoco>
  <asset>{asset}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 .1" rgba=".3 .3 .35 1"/>
    <body name="obj" pos="0 0 {z0}">
      <freejoint/>
      {body_inertial}
      {geoms}
    </body>
    {extra}
  </worldbody>
</mujoco>"""


def settle(rep, shape_name, vertices, faces, inertial=None, z0=1.0):
    if rep == "analytic":
        geoms = {
            "cube": '<geom type="box" size=".5 .5 .5" density="1"/>',
            "cylinder": '<geom type="cylinder" size=".5 .5" density="1"/>',
        }[shape_name]
        xml = scene(geoms, inertial, z0=z0)
    elif rep == "hull":
        p = _obj(vertices, faces, "hull")
        xml = scene('<geom type="mesh" mesh="m" density="1"/>', inertial, z0=z0,
                    asset=f'<mesh name="m" file="{p}"/>')
    elif rep == "obb":
        xml = scene('<geom type="box" size=".5 .5 .5" density="1"/>', inertial, z0=z0)
    r = run(xml)
    return r["obj"], r["qvel_max"]


def hole_test(rep, vertices, faces, R=0.6, r=0.25):
    ball = """
    <body name="ball" pos="0 0 {zb}">
      <freejoint/>
      <geom type="sphere" size=".14" density="1" rgba=".9 .5 .3 1"/>
    </body>""".format(zb=1.6)
    asset = ""
    if rep == "hull":
        p = _obj(vertices, faces, "torus")
        asset = f'<mesh name="m" file="{p}"/>'
        geoms = '<geom type="mesh" mesh="m" density="1" rgba=".5 .7 .9 1"/>'
    else:  # decomposed ring of capsules around the centreline
        n = 14
        geoms = ""
        for i in range(n):
            a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
            geoms += (f'<geom type="capsule" fromto="{R*np.cos(a0):.4f} {R*np.sin(a0):.4f} 0 '
                      f'{R*np.cos(a1):.4f} {R*np.sin(a1):.4f} 0" size="{r}" '
                      f'density="1" rgba=".5 .7 .9 1"/>\n')
    # torus lies flat on the floor at z = r
    inert = f'pos="0 0 0" mass="{2*np.pi**2*R*r**2}" diaginertia="0.178 0.178 0.32"'
    xml = scene(geoms, inert, extra=ball, z0=r, asset=asset)
    r_ = run(xml, track=("obj", "ball"))
    return r_["ball"][2]


def main():
    print("# Gaussians -> physics: what survives MuJoCo\n")
    print("density = 1, timestep 2 ms, 4 s per run.\n")

    Vc, Fc = sh.cube_mesh(1.0)
    Vy, Fy = sh.cylinder_mesh(0.5, 1.0)
    Vt, Ft = sh.torus_mesh(0.6, 0.25)

    print("## 1. Rest height after a drop (analytic vs hull vs box)\n")
    print("| object | analytic | convex hull | OBB | expected rest height |")
    print("|---|---|---|---|---|")
    rows = [("cube", Vc, Fc, 0.5), ("cylinder", Vy, Fy, 0.5)]
    for name, V, F, expect in rows:
        cells = []
        for rep in ("analytic", "hull", "obb"):
            pos, qv = settle(rep, name, V, F)
            cells.append(f"{pos[2]:.4f}")
        print(f"| {name} | " + " | ".join(cells) + f" | {expect} |")

    print("\n## 2. Mass properties of the same three representations\n")
    print("| object | rep | volume | I1 | I2 | I3 |")
    print("|---|---|---|---|---|---|")
    for name, V, F in (("cube", Vc, Fc), ("cylinder", Vy, Fy), ("torus", Vt, Ft)):
        a = sh.polyhedron_properties(V, F)
        h = sh.hull_properties(V)
        o = sh.obb_properties(V)
        for rep, p in (("analytic", a), ("hull", h), ("OBB", o)):
            e = p["inertia_eig"]
            print(f"| {name} | {rep} | {p['volume']:.4f} | {e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} |")

    print("\n## 3. Topology: does a ball dropped through the hole get through?\n")
    print("MuJoCo mesh geoms are convex, so a mesh torus *is* its convex hull.\n")
    for rep, label in (("hull", "single convex hull (mesh geom)"),
                       ("decomposed", "14 capsules, convex decomposition")):
        z = hole_test(rep, Vt, Ft)
        verdict = "passes through" if z < 0.2 else "rests on top"
        print(f"- {label}: ball ends at z = {z:.3f} -> **{verdict}**")


if __name__ == "__main__":
    main()
