"""Quick look at a head change against the front close-up, without the textures / groom steps (scripts/stages.py
--preview; or by hand):

  blender -b --factory-startup -P scripts/render_preview.py -- <sex> <out_dir> <region,...> <after.blend> [<before.blend>]

For each region (REGIONS: crops of the front close-up, from face_landmarks.json) a 2 x 2 sheet <out_dir>/<sex>_<region>.png:
  photo                         | photo with the openings' outline: the visible eyeball and mouth interior
                                  (red: after, blue: before; green dots: the traced lower lid edge,
                                  front.lower_lid, which build_eyes.py fits the lower lid to)
  before (or after blended 50 % | after
  with the photo, if no before) |
The model is rendered front orthographic on the photo's pixel grid (the textures' photo <-> world mapping, as
build_refs.py places the photo empties), flat, with its textures (the .blend's textures folder).
The outline comes from a second render: Eye and Mouth slots white, the rest black, without the brow, lash and hair
cards (so lashes in front of the ball don't break the edge).
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import head as HEAD  # noqa: E402

PAD = 40            # photo px around the landmarks
MIN_W = 900         # sheet cell width (px): small crops are scaled up
OPENINGS = ("Eye", "Mouth")
CARDS = ("Brow", "Lash", "Hair")


def regions(lm_px):
    """name -> (c0, r0, c1, r1) photo px (end exclusive)"""
    f = lm_px["front"]
    eo, ei = f["eye_outer"], f["eye_inner"]
    mc = f["mouth_corner"]
    eye_w = abs(eo[0][0] - ei[0][0])
    r = {
        "eyes": (min(p[0] for p in eo) - PAD, f["brow_row"] - PAD // 2, max(p[0] for p in eo) + PAD,
                 f["lid_bottom_row"] + 2 * PAD),
        "nose": (f["ala"][0][0] - 2 * PAD, f["lid_bottom_row"], f["ala"][1][0] + 2 * PAD, f["lip_top_row"] + PAD // 2),
        "mouth": (mc[0][0] - 2 * PAD, f["ala"][0][1] - PAD // 2, mc[1][0] + 2 * PAD, f["lip_bottom_row"] + 2 * PAD),
        "face": (f["ear_outer_col"][0] - PAD, f["brow_row"] - 4 * PAD, f["ear_outer_col"][1] + PAD,
                 f["lip_bottom_row"] + 5 * PAD),
    }
    for side, k in (("eye_r", 0), ("eye_l", 1)):      # the character's right eye is on the image left
        c0, c1 = sorted((eo[k][0], ei[k][0]))
        r[side] = (c0 - eye_w // 3, f["brow_row"] - PAD // 2, c1 + eye_w // 3, f["lid_bottom_row"] + PAD)
    return {k: tuple(int(round(x)) for x in v) for k, v in r.items()}


def mapping(sex):
    """photo px -> world cm of the front close-up: (s cm/px, cx, top, H)"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    dbg = HEAD.head_model(sex, lm)["dbg"]
    fm = dbg["front_map"]
    return dbg["s_front"], fm["cx"], fm["top"], lm["H"]


def body(sex):
    ob = bpy.data.objects.get(f"{sex}_base") or bpy.data.objects.get("base")
    assert ob is not None, "no CCGP base mesh in " + bpy.data.filepath
    return ob


def setup(scene, ob):
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False
    scene.world = scene.world or bpy.data.worlds.new("w")
    scene.world.color = (0, 0, 0)
    for o in scene.objects:
        o.hide_render = o != ob and o.type in ("MESH", "CURVES")


def camera(scene, box, mp, zoom):
    s, cx, top, H = mp
    c0, r0, c1, r1 = box
    cd = bpy.data.cameras.new("preview")
    cd.type = "ORTHO"
    cd.ortho_scale = max(c1 - c0, r1 - r0) * s / 100
    cd.clip_end = 10
    cam = bpy.data.objects.new("preview", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    x = ((c0 + c1 - 1) / 2 - cx) * s / 100
    z = (H - ((r0 + r1 - 1) / 2 - top) * s) / 100
    cam.matrix_world = Matrix.Translation(Vector((x, -3, z))) @ \
        Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))).transposed().to_4x4()
    scene.render.resolution_x = (c1 - c0) * zoom
    scene.render.resolution_y = (r1 - r0) * zoom
    scene.render.resolution_percentage = 100
    return cam


def render(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return load(path)


def load(path):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
    bpy.data.images.remove(im)
    return a


def save(path, a):
    h, w = a.shape[:2]
    im = bpy.data.images.new("sheet", w, h)
    rgba = np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], 2)
    im.pixels = rgba.ravel()
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def photo_crop(sex, box, zoom):
    im = bpy.data.images.load(os.path.join(C.REF, sex, "head_front.png"), check_existing=False)
    W, H = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1, :, :3]
    bpy.data.images.remove(im)
    c0, r0, c1, r1 = box
    out = np.zeros((r1 - r0, c1 - c0, 3), np.float32)
    rs, cs = slice(max(r0, 0), min(r1, H)), slice(max(c0, 0), min(c1, W))
    out[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0] = a[rs, cs]
    return np.repeat(np.repeat(out, zoom, 0), zoom, 1)


def renders(blend, sex, boxes, mp, zoom, tmp, tag):
    """{region: (textured, openings mask)} of the model in blend"""
    bpy.ops.wm.open_mainfile(filepath=blend)
    scene = bpy.context.scene
    ob = body(sex)
    setup(scene, ob)
    out = {}
    for name, box in boxes.items():
        camera(scene, box, mp, zoom[name])
        scene.display.shading.color_type = "TEXTURE"
        out[name] = [render(scene, os.path.join(tmp, f"{tag}_{sex}_{name}.png"))]
    # openings mask: drop the cards, the Eye / Mouth slots white, the rest black
    me = ob.data
    names = [s.material.name if s.material else "" for s in ob.material_slots]
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if any(c in names[f.material_index] for c in CARDS)],
                     context="FACES")
    bm.to_mesh(me)
    bm.free()
    if me.shape_keys:          # the edited mesh: the Basis shape (Body_Sex etc. at 0, as in the textured render)
        ob.shape_key_clear()
    for i, n in enumerate(names):
        m = bpy.data.materials.new(f"mask{i}")
        m.diffuse_color = (1, 1, 1, 1) if any(n.startswith(o) for o in OPENINGS) else (0, 0, 0, 1)
        ob.material_slots[i].material = m
    scene.display.shading.color_type = "MATERIAL"
    for name, box in boxes.items():
        camera(scene, box, mp, zoom[name])
        out[name].append(render(scene, os.path.join(tmp, f"{tag}_{sex}_{name}_mask.png"))[..., 0] > 0.5)
    return out


def edge(m):
    e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    return e | np.roll(e, 1, 0) | np.roll(e, 1, 1)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    sex, out_dir, names, after = args[:4]
    before = args[4] if len(args) > 4 else None
    out_dir, after = os.path.abspath(out_dir), os.path.abspath(after)    # open_mainfile moves the base of
    before = before and os.path.abspath(before)                             # relative paths
    lm_px = json.load(open(os.path.join(HERE, "face_landmarks.json")))[sex]
    all_boxes = regions(lm_px)
    names = [n for n in names.split(",") if n]
    bad = [n for n in names if n not in all_boxes]
    assert not bad, f"unknown region(s) {bad}: {sorted(all_boxes)}"
    boxes = {n: all_boxes[n] for n in names}
    zoom = {n: max(1, int(np.ceil(MIN_W / (b[2] - b[0])))) for n, b in boxes.items()}
    mp = mapping(sex)
    tmp = os.path.join(out_dir, "frames")
    os.makedirs(tmp, exist_ok=True)
    A = renders(after, sex, boxes, mp, zoom, tmp, "after")
    B = renders(before, sex, boxes, mp, zoom, tmp, "before") if before else None
    for n, box in boxes.items():
        ph = photo_crop(sex, box, zoom[n])
        tex, mask = A[n]
        ol = ph.copy()
        if B:
            ol[edge(B[n][1])] = (0.2, 0.4, 1.0)
        ol[edge(mask)] = (1.0, 0.1, 0.1)
        z = zoom[n]
        for x, y in (p for eye in lm_px["front"].get("lower_lid", []) for p in eye):
            r, c = int((y - box[1]) * z + z / 2), int((x - box[0]) * z + z / 2)
            if 2 <= r < ol.shape[0] - 2 and 2 <= c < ol.shape[1] - 2:
                ol[r - 2:r + 3, c - 2:c + 3] = (0.1, 0.9, 0.2)
        low = B[n][0] if B else 0.5 * tex + 0.5 * ph
        gap = np.ones((ph.shape[0], 4, 3), np.float32)
        top = np.concatenate([ph, gap, ol], 1)
        bot = np.concatenate([low, gap, tex], 1)
        sheet = np.concatenate([top, np.ones((4, top.shape[1], 3), np.float32), bot], 0)
        p = os.path.join(out_dir, f"{sex}_{n}.png")
        save(p, np.clip(sheet, 0, 1))
        print(f"preview: {p}", flush=True)


main()
