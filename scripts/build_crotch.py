"""Female crotch: round inner thighs that meet only along a narrow strip under the briefs (run after
build_expressions.py, before build_params.py).

  blender -b --factory-startup -P scripts/build_crotch.py

The hull cuts the leg gap as a straight slot (build_hull.py: a constant half-width at each height, its front and
back corners chamfered), so on the female, whose thighs nearly touch for ~6 cm under the crotch, the inner thighs are
two flat parallel walls ~1.1 cm apart along their whole depth (y -5.5..+7.5 cm), closed at the top by a sharp V.
Seen from the front and from below and behind, the thighs read as joined by a skin web. In the photos they are
round: they come closest only around the middle of their depth, and the gap ends at the top in a rounded arch right
under the briefs' gusset.

This step moves the female's vertices only (no new vertices, so the topology and the UE bindings stay; the male
is not changed):
  - the inner-thigh walls (|x| < WALL_X, z WALL_Z) out to a round contour in plan: the half-gap at the closest
    point (GAP: z -> cm, a little wider toward the top, an arch under the strip) + an ellipse quadrant ROUND
    (semi-axes along y and x) about the middle of the thighs' depth (ROUND_YC); the roundness fades in over
    ROUND_FADE (z) from the lower thighs, where the gap opens anyway. Walls only move outward.
  - the top row of the walls up toward the strip by up to LIFT (cm), over LIFT_Z: the strip's edges become the
    leg creases, so the underside between the legs is a narrow strip (~2.3 cm wide), rounded into the thighs.
  - the thigh beyond the wall follows with a falloff (FALLOFF cm in x), so the thigh stays smooth.
female_base: every shape key gets the same offsets (the Basis and the expressions); base_shared: Body_Sex. The
offsets of the last run are kept (point attribute "crotch_d", cm), so a rerun replaces them instead of adding up.
The FBX files are re-exported.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

ZONE_Y = (-9.0, 12.5)            # cm: the crotch's depth (front of the thighs .. the gluteal folds)
WALL_X = 1.6                     # cm: vertices nearer the midline than this (and off it) are the inner-thigh walls
WALL_Z = (69.0, 78.0)            # cm: the walls' height range (the strip, at ~78.4, stays)
ROUND_YC = 1.0                   # cm: the thighs come closest here (the middle of the walls' depth)
ROUND = (10.0, 3.5)              # cm: semi-axes of the round inner thigh in plan (along y, along x)
ROUND_FADE = (70.0, 73.0)        # cm: the roundness fades in over this (z)
LIFT, LIFT_Z = 0.45, (76.5, 77.7)   # cm: the walls' top row is lifted toward the strip by up to this, over this z
FALLOFF = 4.0                    # cm: the push fades out over this distance outward from the wall
SIGMA = 1.5                      # cm: spreading the walls' push to the thigh beyond (in y, z)


def smooth(a, b, z):
    t = np.clip((z - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gap(z):
    """half-gap (cm) at the thighs' closest point: the photos' ~0.7 cm, widening to the arch under the strip"""
    return 0.72 + 0.43 * smooth(75.5, 77.7, z)


def offsets(P):
    """per-vertex offsets (cm) for the female positions P (cm)"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    ax = np.abs(x)
    zone = (y > ZONE_Y[0]) & (y < ZONE_Y[1]) & (z > WALL_Z[0] - 3) & (z < WALL_Z[1] + 1) & (ax < 8)
    wall = zone & (ax > 0.3) & (ax < WALL_X) & (z > WALL_Z[0]) & (z < WALL_Z[1])
    dy = np.clip((y - ROUND_YC) / ROUND[0], -1, 1)
    xt = gap(z) + ROUND[1] * (1 - np.sqrt(1 - dy ** 2)) * smooth(*ROUND_FADE, z)
    push = np.where(wall, np.maximum(xt - ax, 0), 0)
    lift = np.where(wall, LIFT * smooth(*LIFT_Z, z), 0)
    D = np.zeros_like(P)
    iw = np.nonzero(wall)[0]
    D[iw, 0] = np.sign(x[iw]) * push[iw]
    D[iw, 2] = lift[iw]
    # the thigh beyond each wall: the walls' push, spread in (y, z) and fading outward
    io = np.nonzero(zone & ~wall & (ax > 0.3))[0]
    if len(io) and len(iw):
        d2 = (y[io, None] - y[None, iw]) ** 2 + (z[io, None] - z[None, iw]) ** 2
        same = np.sign(x[io, None]) == np.sign(x[None, iw])
        g = np.exp(-d2 / (2 * SIGMA ** 2)) * same
        gs = np.maximum(g.sum(1), 1e-9)
        p_o = g @ push[iw] / gs
        l_o = g @ lift[iw] / gs
        xw = g @ ax[iw] / gs
        near = np.clip(g.sum(1) / 0.5, 0, 1)         # fades where no wall vertex is near in (y, z)
        f = np.clip(1 - (ax[io] - xw) / FALLOFF, 0, 1) * near
        D[io, 0] = np.sign(x[io]) * p_o * f
        D[io, 2] = l_o * f
    return D


def apply(me, D, keys):
    """D (cm) added to the given shape keys (all if None), replacing the last run's offsets"""
    if "crotch_d" not in me.attributes:
        me.attributes.new("crotch_d", "FLOAT_VECTOR", "POINT")
    att = me.attributes["crotch_d"]
    old = np.zeros(len(me.vertices) * 3)
    att.data.foreach_get("vector", old)
    old = old.reshape(-1, 3)
    delta = (D - old) / 100
    for kb in me.shape_keys.key_blocks:
        if keys is not None and kb.name not in keys:
            continue
        co = np.zeros(len(kb.data) * 3)
        kb.data.foreach_get("co", co)
        kb.data.foreach_set("co", (co.reshape(-1, 3) + delta).ravel())
    if keys is None:                                   # (the Basis is the mesh's own position)
        co = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        me.vertices.foreach_set("co", (co.reshape(-1, 3) + delta).ravel())
    att.data.foreach_set("vector", D.ravel())
    me.update()


def positions(me, key=None):
    a = np.zeros(len(me.vertices) * 3)
    (me.shape_keys.key_blocks[key].data if key else me.vertices).foreach_get("co", a)
    return a.reshape(-1, 3) * 100


# female_base: the female's own positions (before this step's last offsets) -> the offsets
bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, "female_base.blend"))
ob = bpy.data.objects["female_base"]
me = ob.data
pre = positions(me)
if "crotch_d" in me.attributes:
    old = np.zeros(len(me.vertices) * 3)
    me.attributes["crotch_d"].data.foreach_get("vector", old)
    pre -= old.reshape(-1, 3)
D = offsets(pre)
n = int((np.abs(D).max(1) > 1e-4).sum())
print("crotch: %d verts moved, up to %.2f cm out, %.2f cm up" % (n, np.abs(D[:, 0]).max(), D[:, 2].max()), flush=True)
apply(me, D, None)
bpy.ops.wm.save_mainfile()
export_ue_fbx(ob, ob.parent, os.path.join(C.OUTPUT, "female_base.fbx"))

# base_shared: the same offsets in Body_Sex
bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, "base_shared.blend"))
ob = bpy.data.objects["base"]
apply(ob.data, D, ("Body_Sex",))
bpy.ops.wm.save_mainfile()
export_ue_fbx(ob, ob.parent, os.path.join(C.OUTPUT, "base_shared.fbx"))
print("saved female_base, base_shared (.blend, .fbx)", flush=True)
