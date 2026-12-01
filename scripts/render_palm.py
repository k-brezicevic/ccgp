"""Render the left hand (+X) from the palm side over hand_palm.png (thumb shown on the right; photos with the thumb on
the left are mirrored). The palm photo is measured like hand_back (hand_measure) for scale and placement.

Run: blender -b output/<sex>_base.blend --factory-startup -P scripts/render_palm.py -- <sex> <tag>
Prints IOU-palm (hand + 0.25 L of forearm) and IOU-thumb (the thumb side beyond the palm edge, above the wrist).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector, Matrix
import common as C
import imgutil as iu
import hand_measure as HM
import hand_build

args = sys.argv[sys.argv.index("--") + 1:]
sex, tag = args[0], args[1]
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
hb = json.load(open(os.path.join(C.WORK, "hands.json")))[sex]
mask = C.load_mask(sex, "hand_palm")
ref = iu.load_rgb(os.path.join(C.REF, sex, "hand_palm.png"))
# thumb side: the thumb tip is the lowest finger tip; mirror so it is on the right like hand_back
tr = HM.track_fingers(mask)
thumb = max(tr, key=lambda t: t["rows"][0])
others = [t for t in tr if t is not thumb]
if np.mean(thumb["segs"][0]) < np.mean([np.mean(t["segs"][0]) for t in others]):
    mask, ref = mask[:, ::-1].copy(), ref[:, ::-1].copy()
    tr = HM.track_fingers(mask)
    thumb = max(tr, key=lambda t: t["rows"][0])
fingers = sorted([t for t in tr if t is not thumb], key=lambda t: np.mean(t["segs"][0]))
wr = HM.wrist_row(mask)
L_px = wr - min(t["rows"][0] for t in tr)
xs_base = [np.mean(f["segs"][-1]) for f in fingers]
cx = (xs_base[0] + xs_base[-1]) / 2
Hp, Wp = mask.shape

sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.render.film_transparent = True
sc.display.shading.color_type = "OBJECT"
for ob in [o for o in sc.objects if o.type == "MESH" and not o.hide_render]:
    ob.color = (0.85, 0.75, 0.68, 1)
    w = ob.copy(); w.data = ob.data; sc.collection.objects.link(w)
    m = w.modifiers.new("wf", "WIREFRAME"); m.thickness = 0.0004; m.use_replace = True
    w.color = (0.1, 0.1, 0.1, 1)
d, Lw, W, T, _lean = hand_build.hand_frame(lm)      # same frame the hand was placed with
wrist = Vector((lm["wrist"][0], lm["arm_y"], lm["wrist"][1])) * 0.01
hl = lm["hand_len"]
cm_per_px = hl / L_px
x = ((Wp - 1) / 2 - cx) * cm_per_px * 0.01
E = np.array(hb["edges"]); F_ = hand_build.FOREARM
fc = float(np.mean([(np.interp(y, E[:, 0], E[:, 1]) + np.interp(y, E[:, 0], E[:, 2])) / 2 for y in (-F_, -F_ / 2)]))
x -= fc * hl * 0.01
y = (wr - (Hp - 1) / 2) * cm_per_px * 0.01
cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = max(Wp, Hp) * cm_per_px * 0.01
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
# from the palm side (-T): camera x = -W, so the render is mirrored back afterwards (thumb on the right)
cam.matrix_world = Matrix.Translation(wrist + W * x + Lw * y - T * 1.0) @ Matrix((-W, Lw, -T)).transposed().to_4x4()
cd.clip_start, cd.clip_end = 1.0 - 0.06, 1.0 + 0.06          # only the hand slab
sc.render.resolution_x, sc.render.resolution_y = Wp, Hp
p = os.path.join(C.WORK, "renders", "_p.png")
sc.render.filepath = p
bpy.ops.render.render(write_still=True)
rgba = iu.load_rgba(p)[:, ::-1].copy(); os.remove(p)
a = rgba[:, :, 3:4]
comp = ref * (1 - 0.6 * a) + rgba[:, :, :3] * 0.6 * a
e = mask ^ (iu.box_blur(mask.astype(np.float32), 1) > 0.99)
if os.environ.get("OUTLINE", "0") != "0":   # red photo-silhouette line (off by default; OUTLINE=1: draw)
    comp[iu.box_blur(e.astype(np.float32), 1) > 0.2] = (1, 0.1, 0.1)
iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_{tag}_palm.png"), iu.downscale(comp, 2))
model = rgba[:, :, 3] > 0.5
crop = slice(0, int(min(Hp, wr + 0.25 * L_px)))
iou = (model[crop] & mask[crop]).sum() / max((model[crop] | mask[crop]).sum(), 1)
# thumb region: right of the index finger's base, between the wrist and the index base
c0 = int(np.mean(fingers[-1]["segs"][-1]) + 0.05 * L_px)
r0, r1 = int(min(thumb["rows"][0], fingers[-1]["merged_at"] or wr) - 0.05 * L_px), wr
mt, pt = model[r0:r1, c0:], mask[r0:r1, c0:]
iou_t = (mt & pt).sum() / max((mt | pt).sum(), 1)
print("IOU-palm", sex, tag, "%.3f" % iou, "IOU-thumb %.3f" % iou_t,
      "model-only px %d photo-only px %d" % ((mt & ~pt).sum(), (pt & ~mt).sum()), flush=True)
