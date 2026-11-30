"""Compare centre-line profile: reference (head_side) vs hull vs low-poly. Prints mm deviations (+ = model too shallow).
Run: blender -b output/<sex>_base.blend --factory-startup -P scripts/profile_check.py -- <sex>
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import common as C
import head

sex = sys.argv[sys.argv.index("--") + 1]
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
hm = head.head_model(sex, lm)
d = hm["dbg"]


def front_y(ob, z):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    t = BVHTree.FromBMesh(bm)
    out = []
    for zz in z:
        hit = t.ray_cast(Vector((0.0005, -1.0, zz * 0.01)), Vector((0, 1, 0)))[0]
        out.append(hit.y * 100 if hit else np.nan)
    bm.free()
    return np.array(out)


zs = np.arange(d["z_men"] - 1, d["z_nas"] + 4, 0.25)
ref = np.interp(zs, hm["zs"], hm["yf_raw"])
obs = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
hull = obs[f"{sex}_hull"]; base = obs[f"{sex}_base"]
yh, yl = front_y(hull, zs), front_y(base, zs)
marks = {"nasion": d["z_nas"], "nose_tip": d["z_nose"], "subnasale": d["z_sub"], "pogonion": d["z_pog"]}
for name, z in marks.items():
    i = int(np.argmin(np.abs(zs - z)))
    print(f"PROF {sex} {name:10s} z={z:6.2f}  ref={ref[i]:7.2f}  hull={(yh[i]-ref[i])*10:+5.1f}mm  lowpoly={(yl[i]-ref[i])*10:+5.1f}mm")
# nose tip: most forward point of each
for nm, y in (("ref", ref), ("hull", yh), ("lowpoly", yl)):
    i = int(np.nanargmin(y))
    print(f"PROF {sex} tip[{nm}] z={zs[i]:.2f} y={y[i]:.2f}")
