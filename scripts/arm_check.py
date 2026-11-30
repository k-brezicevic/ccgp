"""Arm topology check: edge alignment with the arm axis (twist) and vertices around the arm.
Run: blender -b <blend> --factory-startup -P scripts/arm_check.py -- <sex> [object]"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import numpy as np
from mathutils import Vector
import common as C
a = sys.argv[sys.argv.index("--") + 1:]
sex = a[0]; obn = a[1] if len(a) > 1 else f"{sex}_base"
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
sh = Vector((lm["shoulder"][0], lm["arm_y"], lm["shoulder"][1])) * 0.01
wr = Vector((lm["wrist"][0], lm["arm_y"], lm["wrist"][1])) * 0.01
axis = (sh - wr); Lr = axis.length; d = axis.normalized()
bm = bmesh.new(); bm.from_mesh(bpy.data.objects[obn].data)
def arm_param(co):
    q = co - wr; s = q.dot(d); r = (q - d * s).length
    return s / Lr, r
devs = {"forearm": [], "upper": []}
for e in bm.edges:
    c = (e.verts[0].co + e.verts[1].co) / 2
    s, r = arm_param(c)
    if r > 0.07 or c.x < 0:
        continue
    seg = "forearm" if 0.12 < s < 0.45 else ("upper" if 0.55 < s < 0.85 else None)
    if not seg:
        continue
    v = (e.verts[1].co - e.verts[0].co).normalized()
    ang = math.degrees(math.acos(min(1.0, abs(v.dot(d)))))
    devs[seg].append(min(ang, 90 - ang))
def ring(sf):
    p0 = wr + d * (sf * Lr); n = 0
    for e in bm.edges:
        a0 = (e.verts[0].co - p0).dot(d); a1 = (e.verts[1].co - p0).dot(d)
        if a0 * a1 < 0:
            c = (e.verts[0].co + e.verts[1].co) / 2
            q = c - p0
            if (q - d * q.dot(d)).length < 0.07 and c.x > 0:
                n += 1
    return n
print("ARM %s twist(mean deg off-axis): forearm %.1f upper %.1f | verts around: forearm %d upper %d" % (
    sex, np.mean(devs["forearm"]), np.mean(devs["upper"]), ring(0.3), ring(0.7)), flush=True)
