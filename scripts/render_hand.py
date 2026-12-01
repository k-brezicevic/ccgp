"""Render the left hand (+X) from the dorsal side over hand_back.png.

Run: blender -b output/<sex>_base.blend --factory-startup -P scripts/render_hand.py -- <sex> <tag>
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector, Matrix
import common as C
import imgutil as iu
import hand_build

args = sys.argv[sys.argv.index("--") + 1:]
sex, tag = args[0], args[1]
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
hm = json.load(open(os.path.join(C.WORK, "hands.json")))[sex]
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
cm_per_px = hl / hm["L_px"]
Wp, Hp = hm["img_w"], hm["img_h"]
x = ((Wp - 1) / 2 - hm["cx_px"]) * cm_per_px * 0.01
# the hand cage is shifted so its forearm stub is centred on the arm axis (hand_build): shift the photo too
E = np.array(hm["edges"]); F_ = hand_build.FOREARM
fc = float(np.mean([(np.interp(y, E[:, 0], E[:, 1]) + np.interp(y, E[:, 0], E[:, 2])) / 2 for y in (-F_, -F_ / 2)]))
if not os.environ.get("NO_FC"):
    x -= fc * hl * 0.01
y = (hm["wrist_row"] - (Hp - 1) / 2) * cm_per_px * 0.01

cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = max(Wp, Hp) * cm_per_px * 0.01
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
cam.matrix_world = Matrix.Translation(wrist + W * x + Lw * y + T * 1.0) @ Matrix((W, Lw, T)).transposed().to_4x4()
cd.clip_end = 3
if os.environ.get('HAND_ONLY'):   # clip to a slab around the hand: body behind it is not rendered
    cd.clip_start, cd.clip_end = 1.0 - 0.06, 1.0 + 0.06
sc.render.resolution_x, sc.render.resolution_y = Wp, Hp
p = os.path.join(C.WORK, "renders", "_h.png")
sc.render.filepath = p
bpy.ops.render.render(write_still=True)
rgba = iu.load_rgba(p); os.remove(p)
ref = iu.load_rgb(os.path.join(C.REF, sex, "hand_back.png"))
a = rgba[:, :, 3:4]
comp = ref * (1 - 0.6 * a) + rgba[:, :, :3] * 0.6 * a
mask = C.load_mask(sex, "hand_back")
e = mask ^ (iu.box_blur(mask.astype(np.float32), 1) > 0.99)
if os.environ.get("OUTLINE", "0") != "0":   # red photo-silhouette line (off by default; OUTLINE=1: draw)
    comp[iu.box_blur(e.astype(np.float32), 1) > 0.2] = (1, 0.1, 0.1)
iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_{tag}_hand.png"), iu.downscale(comp, 2))
model = rgba[:, :, 3] > 0.5
crop = slice(0, int(min(Hp, hm["wrist_row"] + 0.25 * hm["L_px"])))   # ignore the arm beyond the photo's forearm
iou = (model[crop] & mask[crop]).sum() / max((model[crop] | mask[crop]).sum(), 1)
# thumb region (as render_palm): right of the index finger's base, between the wrist and the index base
import hand_measure as HM
tr = HM.track_fingers(mask)
thumb = max(tr, key=lambda t: t["rows"][0])
fingers = sorted([t for t in tr if t is not thumb], key=lambda t: np.mean(t["segs"][0]))
L_px = hm["L_px"]
c0 = int(np.mean(fingers[-1]["segs"][-1]) + 0.05 * L_px)
r0, r1 = int(min(thumb["rows"][0], fingers[-1]["merged_at"] or hm["wrist_row"]) - 0.05 * L_px), hm["wrist_row"]
mt, pt = model[r0:r1, c0:], mask[r0:r1, c0:]
iou_t = (mt & pt).sum() / max((mt | pt).sum(), 1)
print("IOU-hand", sex, tag, "%.3f" % iou, "IOU-thumb %.3f" % iou_t,
      "model-only px %d photo-only px %d" % ((mt & ~pt).sum(), (pt & ~mt).sum()), flush=True)
