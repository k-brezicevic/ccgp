"""Proportions: the female's shoulders raised, in female_base.blend and base_shared.blend's Body_Sex (run after
build_uvs.py, before build_rig.py, so the skeleton is fitted to the result).

  blender -b --factory-startup -P scripts/build_proportions.py

The hull follows the full-body photos, whose woman has sloping shoulders: the acromion ~132.5 cm against the ANSUR II
female mean of 82 % of stature (135 cm at 165 cm); with her slender neck (thickened in build_jaw.py: NECK_THICK) it
reads long. Female only (the male mesh is not touched; no new vertices, the topology stays): the shoulders raised by
LIFT: the arms (point attribute "arm") rigidly, the torso by a field that is full outside LIFT_X[1] sideways (none
inside LIFT_X[0]: the neck's front and the chest's middle stay, a long ramp between: no shear fold at the neck's
base), from LIFT_Z[1] up to the neck's base (faded out between LIFT_TOP), fading out down to LIFT_Z[0]; the torso near
the arms (within LIFT_ARM) goes up with them; the field is smoothed over LIFT_SMOOTH.
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector, kdtree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

LIFT = 1.5                  # cm
LIFT_X = (2.0, 10.0)        # cm sideways: none inside the first, full outside the second
LIFT_Z = (117.0, 130.0)     # cm: none below the first, full above the second
LIFT_TOP = (139.0, 144.0)   # cm: faded out between these (up the neck)
LIFT_ARM = (2.0, 5.0)       # cm from the arm: the torso full within the first, none beyond the second
LIFT_SMOOTH = 1.5           # cm (Gaussian)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def moves(P, arm):
    """the female's moves (cm) for positions P (cm)"""
    x, z = P[:, 0], P[:, 2]
    kd = kdtree.KDTree(int(arm.sum()))
    for k, i in enumerate(np.nonzero(arm)[0]):
        kd.insert(P[i], k)
    kd.balance()
    d_arm = np.array([0.0 if a else kd.find(p)[2] for p, a in zip(P, arm)])
    ws = smoothstep((np.abs(x) - LIFT_X[0]) / (LIFT_X[1] - LIFT_X[0])) * \
        smoothstep((z - LIFT_Z[0]) / (LIFT_Z[1] - LIFT_Z[0])) * \
        (1 - smoothstep((z - LIFT_TOP[0]) / (LIFT_TOP[1] - LIFT_TOP[0])))
    wa = (1 - smoothstep((d_arm - LIFT_ARM[0]) / (LIFT_ARM[1] - LIFT_ARM[0]))) * smoothstep((z - LIFT_Z[0] + 6) / 6)
    lift = np.where(arm, 1.0, np.maximum(ws, wa))
    kt = kdtree.KDTree(len(P))
    for i, p in enumerate(P):
        kt.insert(p, i)
    kt.balance()
    ls = lift.copy()
    for i in np.nonzero(~arm & (z > LIFT_Z[0] - 10))[0]:      # smoothed over the torso (the arms stay rigid)
        h = kt.find_range(P[i], 3 * LIFT_SMOOTH)
        j = np.array([e[1] for e in h])
        g = np.exp(-0.5 * (np.array([e[2] for e in h]) / LIFT_SMOOTH) ** 2)
        ls[i] = g @ lift[j] / g.sum()
    ls[arm] = 1.0
    D = np.zeros_like(P)
    D[:, 2] = LIFT * ls
    return D


def report(P, D):
    Q = P + D
    out = []
    for xx in (6, 8, 10, 12, 14, 16, 17, 18, 19, 20):
        s = (np.abs(np.abs(P[:, 0]) - xx) < 0.4) & (P[:, 2] < 150)
        out.append("%d:%.2f->%.2f" % (xx, P[s, 2].max(), Q[s, 2].max()))
    print("proportions female: shoulder top z by |x| %s" % " ".join(out), flush=True)


def main():
    done = None
    for blend, obj in (("female_base", "female_base"), ("base_shared", "base")):
        bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
        me = bpy.data.objects[obj].data
        if blend == "female_base":
            arm = np.array([d.value > 0 for d in me.attributes["arm"].data])
            P = np.array([v.co for v in me.vertices]) * 100
            done = moves(P, arm)
            report(P, done)
            for v, d in zip(me.vertices, done):
                v.co = v.co + Vector(d / 100)
        else:
            kb = me.shape_keys.key_blocks["Body_Sex"]
            assert len(kb.data) == len(done), "base_shared: %d verts, female_base %d" % (len(kb.data), len(done))
            for p, d in zip(kb.data, done):
                p.co = p.co + Vector(d / 100)
        me.update()
        bpy.ops.wm.save_mainfile()
        print("proportions: saved %s.blend" % blend, flush=True)


if __name__ == "__main__":
    main()
