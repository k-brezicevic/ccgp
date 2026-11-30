"""Count folded faces near the nose: normal opposite to the hull's surface normal (or near-degenerate).
Run: blender -b output/<sex>_base.blend --factory-startup -P scripts/fold_check.py -- <sex>
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import common as C, head
sex = sys.argv[sys.argv.index("--") + 1]
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
d = head.head_model(sex, lm)["dbg"]
hb = bmesh.new(); hb.from_mesh(bpy.data.objects[f"{sex}_hull"].data); tree = BVHTree.FromBMesh(hb)
bm = bmesh.new(); bm.from_mesh(bpy.data.objects[f"{sex}_base"].data)
zc = d["z_sub"] * 0.01
bad = []
for e in bm.edges:
    if len(e.link_faces) != 2:
        continue
    c = (e.verts[0].co + e.verts[1].co) / 2
    if abs(c.x) > 0.03 or abs(c.z - zc) > 0.02 or c.y > -0.05:
        continue
    f1, f2 = e.link_faces
    dt = f1.normal.dot(f2.normal)
    if dt < -0.3:                      # neighbours face opposite ways: a fold / crease > ~107 deg
        bad.append((round(c.x * 100, 2), round(c.y * 100, 2), round((c.z - zc) * 100, 2), round(dt, 2)))
print("FOLDS", sex, len(bad))
for b in sorted(bad)[:24]:
    print("  FOLD x=%.2f y=%.2f dz=%.2f dot=%.2f" % b)
