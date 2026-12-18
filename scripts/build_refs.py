"""Reference photos in base_shared.blend, aligned with the mesh, for a direct comparison in the viewport.

  blender -b output/base_shared.blend --factory-startup -P scripts/build_refs.py

Adds image empties (collections CCGP_Refs_Head and CCGP_Refs_Body) for both sexes: the head close-ups
(head_front.png, head_side.png) and the full-body shots (front_skin.png, side_skin.png, warped onto front.png's /
side.png's silhouette, which the mesh was fitted to, as for the textures: saved to work/refs/). Each is placed with the
same pixel <-> world mapping the textures are projected with, and shows only in the matching orthographic view (Front:
numpad 1; side: numpad 3 or Ctrl+numpad 3, whichever side the photo was taken from). The male photos fade out and the
female ones in as the Sex slider (the Body_Sex shape key) goes from 0 to 1; the custom property "opacity" on the
CCGP_Refs empty scales both (0..1). The images are linked, not packed: References/ and work/ stay local.
"""
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import head as HEAD  # noqa: E402
import imgutil as iu  # noqa: E402
import json  # noqa: E402

OPACITY = 1.0            # default of the CCGP_Refs empty's "opacity"
DEPTH = {"head": -40.0, "body": -36.0}   # cm in front of the mesh (towards the camera): the head close-ups nearest
VIEW_CLIP = (0.001, 10.0)  # m: the saved file's 3D view clip start / end (see main)

# the texture build's photo loading (the _skin re-shoots warped onto the fitted silhouette), without running it
_src = open(os.path.join(HERE, "build_textures.py"), encoding="utf-8").read()
_src = _src[:_src.index("\nARGS = sys.argv")]
TX = {"__file__": os.path.join(HERE, "build_textures.py"), "__name__": "build_textures_lib"}
exec(compile(_src, TX["__file__"], "exec"), TX)


def place(ob, img_px, s, centre, axes):
    """image empty: img_px (W, H) pixels of s cm, pixel ((W-1)/2, (H-1)/2) at centre (cm), image x / y / normal along
    axes (world unit vectors)"""
    W, H = img_px
    ob.empty_display_type = "IMAGE"
    ob.empty_display_size = max(W, H) * s * 0.01
    ob.empty_image_offset = (-0.5, -0.5)
    ob.empty_image_depth = "DEFAULT"
    ob.empty_image_side = "FRONT"
    ob.show_empty_image_only_axis_aligned = True
    ob.show_empty_image_orthographic = True
    ob.show_empty_image_perspective = False
    ob.use_empty_image_alpha = True
    ex, ey, en = (Vector(a) for a in axes)
    R = Matrix((ex, ey, en)).transposed()
    ob.matrix_world = Matrix.Translation(Vector(centre) * 0.01) @ R.to_4x4()


def fade(ob, key, ctrl, female):
    fc = ob.driver_add("color", 3)
    d = fc.driver
    d.type = "SCRIPTED"
    for v in list(d.variables):
        d.variables.remove(v)
    v = d.variables.new(); v.name = "sex"; v.type = "SINGLE_PROP"
    v.targets[0].id_type = "KEY"; v.targets[0].id = key; v.targets[0].data_path = 'key_blocks["Body_Sex"].value'
    v = d.variables.new(); v.name = "op"; v.type = "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"; v.targets[0].id = ctrl; v.targets[0].data_path = '["opacity"]'
    d.expression = "op * min(max(sex, 0), 1)" if female else "op * (1 - min(max(sex, 0), 1))"


def image(path, name):
    """the image at path (linked, relative to the .blend), named name"""
    im = None
    for i in bpy.data.images:
        if i.filepath and os.path.normcase(os.path.abspath(bpy.path.abspath(i.filepath))) == os.path.normcase(path):
            im = i
    if im is None:
        im = bpy.data.images.load(path)
    im.filepath = bpy.path.relpath(path)
    im.name = name
    im.reload()
    return im


def main():
    base = bpy.data.objects["base"]
    key = base.data.shape_keys
    # start clean (a rerun replaces the previous set)
    for n in ("CCGP_Refs_Head", "CCGP_Refs_Body", "CCGP_Refs"):
        col = bpy.data.collections.get(n)
        if col:
            for ob in list(col.objects):
                bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.collections.remove(col)
    old = bpy.data.objects.get("CCGP_Refs")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    top = bpy.data.collections.new("CCGP_Refs")
    bpy.context.scene.collection.children.link(top)
    cols = {k: bpy.data.collections.new(f"CCGP_Refs_{k.title()}") for k in ("head", "body")}
    for c in cols.values():
        top.children.link(c)
    ctrl = bpy.data.objects.new("CCGP_Refs", None)
    ctrl.empty_display_size = 0.05
    ctrl.hide_render = True
    top.objects.link(ctrl)
    ctrl["opacity"] = OPACITY
    ctrl.id_properties_ui("opacity").update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, default=OPACITY,
                                            description="Opacity of the reference photos (CCGP_Refs)")
    out_dir = os.path.join(C.WORK, "refs")
    os.makedirs(out_dir, exist_ok=True)
    FRONT = ((1, 0, 0), (0, 0, 1), (0, -1, 0))          # seen from -Y (Front view)
    RIGHT = ((0, 1, 0), (0, 0, 1), (1, 0, 0))           # seen from +X (Right view)
    LEFT = ((0, -1, 0), (0, 0, 1), (-1, 0, 0))          # seen from -X (Left view)

    def add(name, kind, path, s, centre, axes, sex):
        im = image(path, name)
        ob = bpy.data.objects.new(name, None)
        cols[kind].objects.link(ob)
        ob.data = im
        place(ob, im.size[:], s, centre, axes)
        ob.hide_render = True
        ob.hide_select = True
        fade(ob, key, ctrl, sex == "female")
        print(f"   {name}: {im.size[0]} x {im.size[1]} px, {s:.4f} cm/px", flush=True)

    for sex in ("male", "female"):
        # full-body shots: the _skin re-shoot warped onto the fitted silhouette (as projected for the textures)
        for view in ("front", "side"):
            rv = C.RefView(sex, view)
            img, _ = TX["load_photo"](sex, view)
            p = os.path.join(out_dir, f"{sex}_{view}_skin.png")
            iu.save_rgb(p, img)
            Hp, Wp = img.shape[:2]
            u = ((Wp - 1) / 2 - rv.cx) * rv.s
            z = (rv.bottom - (Hp - 1) / 2) * rv.s
            if view == "front":
                add(f"Ref_{sex}_front_skin", "body", p, rv.s, (u, DEPTH["body"], z), FRONT, sex)
            else:
                add(f"Ref_{sex}_side_skin", "body", p, rv.s, (-DEPTH["body"], u, z), RIGHT, sex)
        # head close-ups (the mapping of head.py's head model, as for the textures)
        lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
        dbg = HEAD.head_model(sex, lm)["dbg"]
        H = lm["H"]
        fm, sm, s, s2 = dbg["front_map"], dbg["side_map"], dbg["s_front"], dbg["s_side"]
        p = os.path.join(C.REF, sex, "head_front.png")
        Wp, Hp = iu.load_rgb(p).shape[1::-1]
        add(f"Ref_{sex}_head_front", "head", p, s,
            (((Wp - 1) / 2 - fm["cx"]) * s, DEPTH["head"], H - ((Hp - 1) / 2 - fm["top"]) * s), FRONT, sex)
        p = os.path.join(C.REF, sex, "head_side.png")
        Wp, Hp = iu.load_rgb(p).shape[1::-1]
        zc = H - ((Hp - 1) / 2 - sm["top"]) * s2
        if sm["flipped"]:        # the photo shows the right side (camera at -X), face to the image right
            y = sm["yc"] + ((Wp - 1) - sm["off"] - (Wp - 1) / 2) * s2
            add(f"Ref_{sex}_head_side", "head", p, s2, (DEPTH["head"], y, zc), LEFT, sex)
        else:
            y = sm["yc"] + ((Wp - 1) / 2 - sm["off"]) * s2
            add(f"Ref_{sex}_head_side", "head", p, s2, (-DEPTH["head"], y, zc), RIGHT, sex)
    # the 3D views' clip range: Blender's default (0.01-1000 m; orthographic views span -1000..1000 m) leaves the
    # depth buffer ~0.1 mm steps, so up close every shallow crossing of two surfaces (the lids' white rim faces
    # entering the eyeball) showed as a sawtooth; the photos (DEPTH) and the whole body stay well inside
    for scr in bpy.data.screens:
        for area in scr.areas:
            for sp in area.spaces:
                if sp.type == "VIEW_3D":
                    sp.clip_start, sp.clip_end = VIEW_CLIP
    bpy.ops.wm.save_mainfile(filepath=bpy.data.filepath, relative_remap=True)
    print("refs: saved", bpy.data.filepath, "(3D view clip %g-%g m)" % VIEW_CLIP, flush=True)


main()
