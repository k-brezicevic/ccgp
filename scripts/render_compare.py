"""Render a .blend's mesh objects over the normalised reference photos.

Run: blender -b <file.blend> --factory-startup -P scripts/render_compare.py -- <sex> <tag> [wire] [head]
Out: work/renders/<sex>_<tag>.png (front | side | back overlay strip) + IoU printout.
     with 'head': work/renders/<sex>_<tag>_head.png against the head close-ups.
"""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
import common as C
import imgutil as iu

args = sys.argv[sys.argv.index("--") + 1:]
sex, tag = args[0], args[1]
wire = "wire" in args
do_head = "head" in args
OUT = os.path.join(C.WORK, "renders")
os.makedirs(OUT, exist_ok=True)

sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "SINGLE"
sc.display.shading.single_color = (0.85, 0.75, 0.68)
sc.display.shading.show_cavity = True
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"

if wire:
    for ob in [o for o in sc.objects if o.type == "MESH"]:
        w = ob.copy(); w.data = ob.data
        sc.collection.objects.link(w)
        m = w.modifiers.new("wf", "WIREFRAME"); m.thickness = 0.0012; m.use_replace = True
        w.color = (0.1, 0.1, 0.1, 1)
    sc.display.shading.color_type = "OBJECT"
    for ob in sc.objects:
        if ob.type == "MESH" and not ob.modifiers.get("wf"):
            ob.color = (0.85, 0.75, 0.68, 1)

cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"; cam_data.clip_end = 100
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam


def shot(ref_path, mask, s, centre_u, centre_z, direction):
    """direction: 'front' (from -Y), 'right' (from +X), 'back' (from +Y), 'left' (from -X)."""
    Hh, W = mask.shape
    sc.render.resolution_x, sc.render.resolution_y = W, Hh
    cam_data.ortho_scale = max(W, Hh) * s * 0.01
    u, z = centre_u * 0.01, centre_z * 0.01
    if direction == "front":
        cam.location = (u, -20, z); cam.rotation_euler = (math.pi / 2, 0, 0)
    elif direction == "right":
        cam.location = (20, u, z); cam.rotation_euler = (math.pi / 2, 0, math.pi / 2)
    elif direction == "back":
        cam.location = (-u, 20, z); cam.rotation_euler = (math.pi / 2, 0, math.pi)
    else:  # left: screen right = -Y
        cam.location = (-20, u, z); cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    p = os.path.join(OUT, "_tmp.png")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    rgba = iu.load_rgba(p); os.remove(p)
    ref = iu.load_rgb(ref_path)
    a = rgba[:, :, 3:4]
    comp = ref * (1 - 0.6 * a) + rgba[:, :, :3] * 0.6 * a
    e = mask ^ (iu.box_blur(mask.astype(np.float32), 1) > 0.99)
    e = iu.box_blur(e.astype(np.float32), 1) > 0.2
    if os.environ.get("OUTLINE", "0") != "0":   # red photo-silhouette line (off by default; OUTLINE=1: draw)
        comp[e] = (1, 0.1, 0.1)
    model = a[:, :, 0] > 0.5
    iou = (model & mask).sum() / max((model | mask).sum(), 1)
    return comp, iou


def strip(panels, path, f=2):
    panels = [iu.downscale(p, f) for p in panels]
    hmax = max(pp.shape[0] for pp in panels)
    panels = [np.pad(pp, ((0, hmax - pp.shape[0]), (0, 0), (0, 0))) for pp in panels]
    iu.save_rgb(path, np.concatenate(panels, axis=1))


panels, ious = [], []
for view, direction in (("front", "front"), ("side", "right"), ("back", "back")):
    rv = C.RefView(sex, view)
    comp, iou = shot(os.path.join(C.REF, sex, view + ".png"), rv.mask, rv.s,
                     rv.u_of_col((rv.w_px - 1) / 2), rv.z_of_row((rv.h_px - 1) / 2), direction)
    panels.append(comp); ious.append((view, iou))
strip(panels, os.path.join(OUT, f"{sex}_{tag}.png"))
print("IOU", sex, tag, " ".join(f"{v}={i:.3f}" for v, i in ious), flush=True)

if do_head:
    import head
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    d = head.head_model(sex, lm)["dbg"]
    H = lm["H"]
    fm, sm = d["front_map"], d["side_map"]
    mf = C.load_mask(sex, "head_front")
    s = d["s_front"]
    c1, i1 = shot(os.path.join(C.REF, sex, "head_front.png"), mf, s,
                  ((fm["W"] - 1) / 2 - fm["cx"]) * s, H - ((fm["Hpx"] - 1) / 2 - fm["top"]) * s, "front")
    ms = C.load_mask(sex, "head_side")
    s = d["s_side"]
    cu = ((sm["W"] - 1) / 2 - sm["off"]) * s + sm["yc"]
    c2, i2 = shot(os.path.join(C.REF, sex, "head_side.png"), ms, s, cu,
                  H - ((sm["Hpx"] - 1) / 2 - sm["top"]) * s, "left" if sm["flipped"] else "right")
    strip([c1, c2], os.path.join(OUT, f"{sex}_{tag}_head.png"))
    # full-res ear crops with a 20 px grid (labels every 100 px in the crop corner text-free: thicker lines)
    FL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")))[sex]
    def grid_crop(img, c0, c1_, r0, r1_):
        c0, r0 = max(0, c0), max(0, r0)
        cr = img[r0:r1_, c0:c1_].copy()
        for c in range(c0 - c0 % 20 + 20, c1_, 20):
            cr[:, c - c0] = cr[:, c - c0] * 0.6 + (0.3 if c % 100 else 0.9) * 0.4
        for r in range(r0 - r0 % 20 + 20, r1_, 20):
            cr[r - r0, :] = cr[r - r0, :] * 0.6 + (0.3 if r % 100 else 0.9) * 0.4
        return cr
    s_ = FL["side"]
    cs = [s_["ear_back"][0], s_["ear_front"][0]]; rs = [s_["ear_top"][1], s_["ear_bottom"][1]]
    ear_side = grid_crop(c2, min(cs) - 60, max(cs) + 60, min(rs) - 60, max(rs) + 60)
    f_ = FL["front"]
    ear_front = grid_crop(c1, max(f_["ear_outer_col"]) - 160, max(f_["ear_outer_col"]) + 50,
                          f_["ear_top_row"] - 60, f_["ear_bottom_row"] + 60)
    h = max(ear_side.shape[0], ear_front.shape[0])
    pad = lambda a: np.pad(a, ((0, h - a.shape[0]), (0, 10), (0, 0)))
    iu.save_rgb(os.path.join(OUT, f"{sex}_{tag}_ears.png"), np.concatenate([pad(ear_side), pad(ear_front)], 1))
    print("EARCROP", sex, "side origin", (min(cs) - 60, min(rs) - 60), "front origin",
          (max(f_["ear_outer_col"]) - 160, f_["ear_top_row"] - 60), flush=True)
    print("IOU-head", sex, tag, f"front={i1:.3f} side={i2:.3f}", flush=True)
