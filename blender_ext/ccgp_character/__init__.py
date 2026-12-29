# SPDX-License-Identifier: GPL-3.0-or-later
"""CCGP Character: the base mesh's parameters as grouped sliders in the 3D view sidebar (N panel, "CCGP" tab).

Parameters are shape keys on the active mesh (they export to FBX / UE5 as morph targets). Their groups, labels,
ranges and defaults come from the parameter file:
  1. params/ccgp_params.json in the CCGP repo, found by walking up from the open .blend (live edits, no rebuild)
  2. else the copy bundled with the extension (params.json, put there by scripts/build_extension.sh)
Shape keys that the file does not list are still shown, grouped by their name prefix ("Face_Jaw" -> "Face").
The skin material's controls (object custom properties Melanin, Haemoglobin, Roughness) are shown under "Skin", the
hair groom's (HairStyle, a menu; HairLength, HairDensity, HairClump, HairFrizz, HairWave; HairColor, a menu;
HairMelanin, HairRedness, greyed out unless HairColor is Custom; HairLockColor, HairLocks, HairTips) under "Hair".
"Compare" has two opacity sliders: "Model" (the scene's materials, through their Principled BSDF's Alpha; 1 opaque)
and, in a file with reference photos (scripts/build_refs.py), "Photos" (the CCGP_Refs empty's opacity property); the
checkbox before each hides it in the viewport (Model: the shown meshes and hair curves; Photos: collection CCGP_Refs).
In a stages.sh --preview file (CCGP_Refs has "model_opacity": the photos behind the model, a copy over it) "Model" is
that property instead, and Compare shows whichever object is active.

Whenever a .blend file is opened (and for the file Blender starts with), every 3D view shows its sidebar on the "CCGP"
tab, and if the active object is not a CCGP mesh, the CCGP mesh becomes the active object.

CCGP Screenshot (Ctrl+Shift+F12, or the camera button on the panel) saves the Blender window as
CCGP_<date>_<time>.png in <repo>/work/CCGPScreenshots (local, not pushed), or, if no CCGP repo is found above the open
.blend, in the Blender user config folder's ccgp_screenshots.
"""
import json
import os
import time

import bpy
from bpy.app.handlers import persistent

PARAMS_REL = os.path.join("params", "ccgp_params.json")
SKIN_PROPS = ("Melanin", "Haemoglobin", "Roughness")   # object custom properties (scripts/build_materials.py)
# object custom properties (scripts/build_hair_groom.py) and their labels
HAIR_PROPS = (("HairStyle", "Style"), ("HairLength", "Length (cm)"), ("HairDensity", "Viewport Density"), ("HairClump", "Clumps"),
              ("HairFrizz", "Frizz"), ("HairWave", "Waves"), ("HairColor", "Colour"), ("HairMelanin", "Melanin"),
              ("HairRedness", "Redness"), ("HairLockColor", "Lock Colour"), ("HairLocks", "Locks"),
              ("HairTips", "Lighter Tips"))
CUSTOM_COLOR = ("HairMelanin", "HairRedness")   # used only with HairColor 0 (Custom): greyed out otherwise
CATEGORY = "CCGP"
REFS = "CCGP_Refs"                    # the reference photos' controller empty (scripts/build_refs.py)
OPACITY_NODE = "CCGP_ModelOpacity"    # multiplies a linked Alpha (brow / lash / hair cards)
_cache = {"path": None, "mtime": None, "data": {"groups": []}}


def params_path():
    d = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ""
    while d:
        p = os.path.join(d, PARAMS_REL)
        if os.path.isfile(p):
            return p
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    p = os.path.join(os.path.dirname(__file__), "params.json")
    return p if os.path.isfile(p) else None


def load_params():
    """parameter file contents, re-read when the file (or which file) changes"""
    p = params_path()
    if p is None:
        _cache.update(path=None, mtime=None, data={"groups": []})
        return _cache["data"]
    m = os.path.getmtime(p)
    if p != _cache["path"] or m != _cache["mtime"]:
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            data = {"groups": [], "error": str(e)}
        _cache.update(path=p, mtime=m, data=data)
    return _cache["data"]


def all_params():
    return {p["key"]: p for g in load_params().get("groups", []) for p in g.get("params", [])}


def shape_keys(ob):
    if ob is None or ob.type != "MESH" or ob.data.shape_keys is None:
        return None
    return ob.data.shape_keys


def repo_dir():
    """the CCGP repo holding the open .blend (has params/ccgp_params.json), or None"""
    p = params_path()
    if p and p.endswith(PARAMS_REL):
        return os.path.dirname(os.path.dirname(p))
    return None


def screenshot_dir():
    r = repo_dir()
    if r:
        return os.path.join(r, "work", "CCGPScreenshots")
    return os.path.join(bpy.utils.user_resource("CONFIG"), "ccgp_screenshots")


class CCGP_OT_screenshot(bpy.types.Operator):
    """Save the Blender window as a PNG in the CCGP screenshot folder (Ctrl+Shift+F12)"""
    bl_idname = "ccgp.screenshot"
    bl_label = "CCGP Screenshot"

    def execute(self, context):
        d = screenshot_dir()
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, "CCGP_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
        f, n = base + ".png", 1
        while os.path.exists(f):
            f, n = f"{base}_{n}.png", n + 1
        try:
            r = bpy.ops.screen.screenshot("EXEC_DEFAULT", filepath=f, check_existing=False)
        except RuntimeError as e:
            self.report({"ERROR"}, f"CCGP Screenshot failed: {e}")
            return {"CANCELLED"}
        if "FINISHED" not in r or not os.path.isfile(f):
            self.report({"ERROR"}, "CCGP Screenshot failed")
            return {"CANCELLED"}
        self.report({"INFO"}, "CCGP Screenshot: " + f)
        return {"FINISHED"}


class CCGP_OT_reset_params(bpy.types.Operator):
    """Set the parameter(s) back to their default values"""
    bl_idname = "ccgp.reset_params"
    bl_label = "Reset"
    bl_options = {"REGISTER", "UNDO"}

    key: bpy.props.StringProperty(description="Shape key to reset (empty: all parameters)")
    group: bpy.props.StringProperty(description="Group to reset (empty: all groups)")

    @classmethod
    def poll(cls, context):
        return shape_keys(ccgp_object(context)) is not None

    def execute(self, context):
        sk = shape_keys(ccgp_object(context))
        listed = all_params()
        groups = {g.get("id"): g for g in load_params().get("groups", [])}
        n = 0
        for kb in sk.key_blocks:
            if kb == sk.reference_key:
                continue
            if self.key and kb.name != self.key:
                continue
            if self.group:
                g = groups.get(self.group)
                in_group = g is not None and any(p["key"] == kb.name for p in g.get("params", []))
                if not in_group and not (g is None and kb.name.split("_", 1)[0] == self.group):
                    continue
            kb.value = float(listed.get(kb.name, {}).get("default", 0.0))
            n += 1
        self.report({"INFO"}, f"Reset {n} parameter(s)")
        return {"FINISHED"}


class CCGP_OT_sync_ranges(bpy.types.Operator):
    """Set each shape key's slider range from the parameter file"""
    bl_idname = "ccgp.sync_ranges"
    bl_label = "Apply Ranges"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return shape_keys(ccgp_object(context)) is not None

    def execute(self, context):
        sk = shape_keys(ccgp_object(context))
        n = 0
        for key, p in all_params().items():
            kb = sk.key_blocks.get(key)
            if kb is None:
                continue
            lo, hi = float(p.get("min", 0.0)), float(p.get("max", 1.0))
            # set the side that does not clash with the current range first
            if lo >= kb.slider_max:
                kb.slider_max, kb.slider_min = hi, lo
            else:
                kb.slider_min, kb.slider_max = lo, hi
            n += 1
        self.report({"INFO"}, f"Ranges set on {n} parameter(s)")
        return {"FINISHED"}


def set_model_opacity(scene, _context=None):
    """every material on the scene's meshes and hair curves: Principled BSDF Alpha = the model opacity (a linked
    Alpha through a multiply node)"""
    v = scene.ccgp_model_opacity
    mats = {s.material for o in scene.objects if o.type in ("MESH", "CURVES") and not o.name.startswith("Ref_")
            for s in o.material_slots if s.material is not None and s.material.node_tree is not None}
    for m in mats:
        nt = m.node_tree
        for n in [n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"]:
            a = n.inputs["Alpha"]
            if not a.is_linked:
                a.default_value = v
                continue
            src = a.links[0].from_node
            if src.name.startswith(OPACITY_NODE):
                src.inputs[1].default_value = v
            elif v < 1.0:
                mul = nt.nodes.new("ShaderNodeMath")
                mul.name = mul.label = OPACITY_NODE
                mul.operation = "MULTIPLY"
                mul.location = (n.location.x - 200, n.location.y - 500)
                nt.links.new(a.links[0].from_socket, mul.inputs[0])
                mul.inputs[1].default_value = v
                nt.links.new(mul.outputs[0], a)
        if v < 1.0 and m.surface_render_method != "DITHERED":
            m.surface_render_method = "DITHERED"


HIDDEN_KEY = "ccgp_model_hidden"      # scene property: the objects the Model checkbox hid


def model_objects(scene):
    return [o for o in scene.objects if o.type in ("MESH", "CURVES") and not o.name.startswith("Ref_")]


def get_model_shown(scene):
    return not scene.get(HIDDEN_KEY)


def set_model_shown(scene, shown):
    vl = bpy.context.view_layer
    if shown:
        for name in scene.get(HIDDEN_KEY) or []:
            o = scene.objects.get(name)
            if o is not None and o.name in vl.objects:
                o.hide_set(False)
        scene[HIDDEN_KEY] = []
    elif not scene.get(HIDDEN_KEY):
        hid = [o for o in model_objects(scene) if o.name in vl.objects and o.visible_get()]
        for o in hid:
            o.hide_set(True)
        scene[HIDDEN_KEY] = [o.name for o in hid]


def refs_layer(layer):
    if layer.name == REFS:
        return layer
    for c in layer.children:
        r = refs_layer(c)
        if r is not None:
            return r
    return None


def get_photos_shown(_scene):
    lc = refs_layer(bpy.context.view_layer.layer_collection)
    return lc is not None and not lc.hide_viewport


def set_photos_shown(_scene, shown):
    lc = refs_layer(bpy.context.view_layer.layer_collection)
    if lc is not None:
        lc.hide_viewport = not shown


def draw_compare(layout, context):
    """the model's and the reference photos' opacity, each with a show / hide checkbox"""
    header, body = layout.panel("ccgp_compare", default_closed=False)
    header.label(text="Compare")
    if body is None:
        return
    sc = context.scene
    col = body.column(align=True)
    row = col.row(align=True)
    row.prop(sc, "ccgp_model_shown", text="")
    sub = row.row(align=True)
    sub.active = sc.ccgp_model_shown
    refs = bpy.data.objects.get(REFS)
    if refs is not None and "model_opacity" in refs.keys():     # a preview file: the photos fade over the model
        sub.prop(refs, '["model_opacity"]', text="Model", slider=True)
    else:
        sub.prop(sc, "ccgp_model_opacity", text="Model", slider=True)
    if refs is not None and "opacity" in refs.keys():
        row = col.row(align=True)
        row.prop(sc, "ccgp_photos_shown", text="")
        sub = row.row(align=True)
        sub.active = sc.ccgp_photos_shown
        sub.prop(refs, '["opacity"]', text="Photos", slider=True)


def draw_param(layout, kb, p):
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(kb, "value", text=p.get("label", kb.name), slider=True)
    op = row.operator(CCGP_OT_reset_params.bl_idname, text="", icon="LOOP_BACK")
    op.key, op.group = kb.name, ""
    lo, hi = p.get("min_label"), p.get("max_label")
    if lo or hi:
        r = col.row()
        r.scale_y = 0.6
        r.label(text=lo or "")
        r2 = r.row()
        r2.alignment = "RIGHT"
        r2.label(text=hi or "")
    lo_v, hi_v = float(p.get("min", kb.slider_min)), float(p.get("max", kb.slider_max))
    if (kb.slider_min, kb.slider_max) != (lo_v, hi_v):
        col.label(text=f"Slider range {kb.slider_min:g}..{kb.slider_max:g}, file says {lo_v:g}..{hi_v:g}",
                  icon="INFO")


def draw_props(layout, ob, props, label):
    """a group of object custom properties ((name, label) pairs); False if the object has none of them"""
    have = [(p, t) for p, t in props if ob is not None and p in ob.keys()]
    if not have:
        return False
    header, body = layout.panel(f"ccgp_{label.lower()}", default_closed=False)
    header.label(text=label)
    if body is not None:
        col = body.column(align=True)
        for p, t in have:
            row = col.row(align=True)
            row.active = not (p in CUSTOM_COLOR and ob.get("HairColor", 0) != 0)
            row.prop(ob, f'["{p}"]', text=t, slider=True)   # (an integer property with items: a menu)
    return True


def draw_skin(layout, ob):
    """the skin and hair object properties; False if the object has none"""
    skin = draw_props(layout, ob, [(p, p) for p in SKIN_PROPS], "Skin")
    hair = draw_props(layout, ob, HAIR_PROPS, "Hair")
    return skin or hair


def ccgp_object(context):
    """the active object, or the CCGP mesh if it is not one; a hidden object (the Model checkbox) is not the
    context's active object"""
    ob = context.active_object
    if not is_ccgp(ob):
        ob = context.view_layer.objects.active
        if not is_ccgp(ob):
            ob = next((o for o in context.scene.objects if is_ccgp(o)), ob)
    return ob


def is_ccgp(ob):
    return ob is not None and ob.type == "MESH" and         any(p in ob.keys() for p in SKIN_PROPS + tuple(p for p, _ in HAIR_PROPS))


_tries = [0]


def show_panel():
    """every 3D view: the sidebar open on the CCGP tab; the CCGP mesh active (if the active object is not one).
    Retried until every sidebar is on the tab (its tabs exist only once it has been drawn)"""
    done = True
    try:
        ctx = bpy.context
        vl = ctx.view_layer
        if vl is not None and not is_ccgp(vl.objects.active):
            ob = next((o for o in vl.objects if is_ccgp(o) and o.visible_get()), None)
            if ob is not None:
                vl.objects.active = ob
                ob.select_set(True)
        for win in ctx.window_manager.windows:
            for area in win.screen.areas:
                if area.type != "VIEW_3D":
                    continue
                area.spaces.active.show_region_ui = True
                for region in area.regions:
                    if region.type == "UI":
                        try:
                            region.active_panel_category = CATEGORY
                        except (AttributeError, TypeError, ValueError):
                            pass
                        if region.active_panel_category != CATEGORY:
                            done = False
                area.tag_redraw()
    except (AttributeError, ReferenceError):
        done = False
    _tries[0] += 1
    if done or _tries[0] >= 25:
        return None
    return 0.2


@persistent
def on_load(_dummy):
    # after the file's UI is set up (the sidebar's tabs exist once it has been drawn)
    _tries[0] = 0
    if not bpy.app.timers.is_registered(show_panel):
        bpy.app.timers.register(show_panel, first_interval=0.1)


class CCGP_PT_character(bpy.types.Panel):
    bl_label = "Character"
    bl_idname = "CCGP_PT_character"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY

    def draw_header_preset(self, context):
        self.layout.operator(CCGP_OT_screenshot.bl_idname, text="", icon="RESTRICT_RENDER_OFF", emboss=False)

    def draw(self, context):
        layout = self.layout
        ob = ccgp_object(context)
        sk = shape_keys(ob)
        if sk is None:
            shown = draw_skin(layout, ob)
            if bpy.data.objects.get(REFS) is not None:     # a file with reference photos: Compare whatever is active
                draw_compare(layout, context)
                shown = True
            if not shown:
                layout.label(text="Select the CCGP base mesh", icon="INFO")
            return
        data = load_params()
        if data.get("error"):
            layout.label(text="Parameter file error:", icon="ERROR")
            layout.label(text=data["error"][:60])
        draw_skin(layout, ob)                 # first: hair and skin, always in view
        draw_compare(layout, context)
        shown = {sk.reference_key.name}
        for g in data.get("groups", []):
            header, body = layout.panel(f"ccgp_group_{g.get('id')}", default_closed=False)
            header.label(text=g.get("label", g.get("id", "")))
            if body is None:
                continue
            for p in g.get("params", []):
                kb = sk.key_blocks.get(p["key"])
                shown.add(p["key"])
                if kb is None:
                    body.label(text=f"{p.get('label', p['key'])}: no shape key '{p['key']}'", icon="ERROR")
                    continue
                draw_param(body, kb, p)
        # shape keys the file does not list, grouped by name prefix
        other = {}
        for kb in sk.key_blocks:
            if kb.name not in shown:
                pre, _, rest = kb.name.partition("_")
                other.setdefault(pre if rest else "Other", []).append(kb)
        for pre, kbs in sorted(other.items()):
            header, body = layout.panel(f"ccgp_other_{pre}", default_closed=False)
            header.label(text=f"{pre} (not in the parameter file)")
            if body is None:
                continue
            for kb in kbs:
                draw_param(body, kb, {"label": kb.name.partition("_")[2] or kb.name})
        row = layout.row(align=True)
        op = row.operator(CCGP_OT_reset_params.bl_idname, text="Reset All", icon="LOOP_BACK")
        op.key, op.group = "", ""
        row.operator(CCGP_OT_sync_ranges.bl_idname, icon="ARROW_LEFTRIGHT")
        src = _cache["path"]
        if src:
            sub = layout.row()
            sub.scale_y = 0.6
            sub.enabled = False
            sub.label(text="Parameters: " + ("repo file" if src.endswith(PARAMS_REL) else "bundled file"))


classes = (CCGP_OT_screenshot, CCGP_OT_reset_params, CCGP_OT_sync_ranges, CCGP_PT_character)
_keymaps = []


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.ccgp_model_opacity = bpy.props.FloatProperty(
        name="Model Opacity", description="Opacity of the model's materials (viewport comparison with the photos; "
        "keep 1 for export)", default=1.0, min=0.0, max=1.0, update=set_model_opacity)
    bpy.types.Scene.ccgp_model_shown = bpy.props.BoolProperty(
        name="Show Model", description="Show the model's meshes and hair in the viewport",
        get=get_model_shown, set=set_model_shown)
    bpy.types.Scene.ccgp_photos_shown = bpy.props.BoolProperty(
        name="Show Photos", description="Show the reference photos (collection CCGP_Refs) in the viewport",
        get=get_photos_shown, set=set_photos_shown)
    if on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_load)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:                                # None in background mode
        km = kc.keymaps.new(name="Window", space_type="EMPTY")
        _keymaps.append((km, km.keymap_items.new(CCGP_OT_screenshot.bl_idname, "F12", "PRESS", ctrl=True, shift=True)))
    if not bpy.app.background:
        on_load(None)                     # the file Blender started with (or the one open when enabling)


def unregister():
    for km, kmi in _keymaps:
        km.keymap_items.remove(kmi)
    _keymaps.clear()
    if on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load)
    del bpy.types.Scene.ccgp_model_opacity, bpy.types.Scene.ccgp_model_shown, bpy.types.Scene.ccgp_photos_shown
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
