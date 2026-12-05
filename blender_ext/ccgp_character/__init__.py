# SPDX-License-Identifier: GPL-3.0-or-later
"""CCGP Character: all of the base mesh's parameters as grouped sliders in the 3D view sidebar (N panel), in its "Item"
tab: the tab the sidebar opens on (a script cannot choose the sidebar's tab).

Two ways to get it:
  - installed as a Blender extension (scripts/build_extension.sh), for every file;
  - embedded in the output .blend files as the text block "ccgp_character_panel.py" (scripts/build_panel.py), marked
    Register: it loads with the file once Python scripts may run (Blender asks: "Allow Execution", or allow Auto Run
    Python Scripts in the preferences). When the extension is installed, the embedded copy does nothing.

The panel shows the CCGP mesh: the active object if it is one, else the scene's (no selection needed).
Parameters are shape keys (they export to FBX / UE5 as morph targets). Their groups, labels, ranges and defaults come
from the parameter file:
  1. params/ccgp_params.json in the CCGP repo, found by walking up from the open .blend (live edits, no rebuild)
  2. else the copy bundled with the extension (params.json, put there by scripts/build_extension.sh), or the copy
     embedded in the text block
Shape keys that the file does not list are still shown, grouped by their name prefix ("Face_Jaw" -> "Face"); those
without one (the ARKit expressions) under "Expressions".
The materials' controls are object custom properties (scripts/build_materials.py): Melanin, Haemoglobin, Roughness
under "Skin"; HairLength, HairDensity, Baldness under "Hair", with the Hair_Curl shape key.
"""
import json
import os

import bpy

PARAMS_REL = os.path.join("params", "ccgp_params.json")
SKIN_PROPS = ("Melanin", "Haemoglobin", "Roughness")   # object custom properties (scripts/build_materials.py)
HAIR_PROPS = ("HairLength", "HairDensity", "Baldness")
PROP_GROUPS = {"Hair": HAIR_PROPS}                      # parameter-file group id -> object properties drawn in it
EMBEDDED_PARAMS = None                                  # the parameter file, in the embedded text block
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
    here = globals().get("__file__")
    p = os.path.join(os.path.dirname(here), "params.json") if here else ""
    return p if p and os.path.isfile(p) else None


def load_params():
    """parameter file contents, re-read when the file (or which file) changes"""
    p = params_path()
    if p is None:
        data = EMBEDDED_PARAMS or {"groups": []}
        _cache.update(path="embedded" if EMBEDDED_PARAMS else None, mtime=None, data=data)
        return data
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


def is_ccgp(ob):
    return shape_keys(ob) is not None and any(p in ob.keys() for p in SKIN_PROPS + HAIR_PROPS)


def target(context):
    """the CCGP mesh: the active object if it is one, else the first in the scene"""
    ob = context.active_object
    if is_ccgp(ob):
        return ob
    return next((o for o in context.scene.objects if is_ccgp(o)), ob if shape_keys(ob) else None)


def reset_props(ob, props):
    n = 0
    for p in props:
        if p in ob.keys():
            ob[p] = ob.id_properties_ui(p).as_dict().get("default", ob[p])
            n += 1
    return n


class CCGP_OT_reset_params(bpy.types.Operator):
    """Set the parameter(s) back to their default values"""
    bl_idname = "ccgp.reset_params"
    bl_label = "Reset"
    bl_options = {"REGISTER", "UNDO"}

    key: bpy.props.StringProperty(description="Shape key or object property to reset (empty: all parameters)")
    group: bpy.props.StringProperty(description="Group to reset (empty: all groups)")

    @classmethod
    def poll(cls, context):
        return target(context) is not None

    def execute(self, context):
        ob = target(context)
        sk = shape_keys(ob)
        listed = all_params()
        groups = {g.get("id"): g for g in load_params().get("groups", [])}
        n = 0
        if self.key in SKIN_PROPS + HAIR_PROPS:
            n = reset_props(ob, (self.key,))
            self.report({"INFO"}, f"Reset {n} parameter(s)")
            return {"FINISHED"}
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
        if not self.key:
            props = SKIN_PROPS + HAIR_PROPS if not self.group else PROP_GROUPS.get(self.group, ())
            n += reset_props(ob, props)
        self.report({"INFO"}, f"Reset {n} parameter(s)")
        return {"FINISHED"}


class CCGP_OT_sync_ranges(bpy.types.Operator):
    """Set each shape key's slider range from the parameter file"""
    bl_idname = "ccgp.sync_ranges"
    bl_label = "Apply Ranges"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return shape_keys(target(context)) is not None

    def execute(self, context):
        sk = shape_keys(target(context))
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


def draw_props(layout, ob, props):
    """object properties as sliders with a reset button each"""
    col = layout.column(align=True)
    for p in props:
        if ob is not None and p in ob.keys():
            row = col.row(align=True)
            row.prop(ob, f'["{p}"]', text=p, slider=True)
            op = row.operator(CCGP_OT_reset_params.bl_idname, text="", icon="LOOP_BACK")
            op.key, op.group = p, ""


class CCGP_PT_character(bpy.types.Panel):
    bl_label = "CCGP Character"
    bl_idname = "CCGP_PT_character"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Item"

    def draw(self, context):
        layout = self.layout
        ob = target(context)
        if ob is None:
            layout.label(text="No CCGP base mesh in the scene", icon="INFO")
            return
        layout.label(text=ob.name, icon="OUTLINER_OB_MESH")
        sk = shape_keys(ob)
        data = load_params()
        if data.get("error"):
            layout.label(text="Parameter file error:", icon="ERROR")
            layout.label(text=data["error"][:60])
        shown = {sk.reference_key.name} if sk else set()
        drawn_props = set()
        for g in data.get("groups", []):
            gid = g.get("id")
            # the file's parameters this mesh has (male_base / female_base have no body parameters: base_shared does)
            have = [(p, sk.key_blocks[p["key"]]) for p in g.get("params", []) if sk and p["key"] in sk.key_blocks]
            props = [p for p in PROP_GROUPS.get(gid, ()) if p in ob.keys()]
            for p in g.get("params", []):
                shown.add(p["key"])
            drawn_props.update(PROP_GROUPS.get(gid, ()))
            if not have and not props:
                continue
            header, body = layout.panel(f"ccgp_group_{gid}", default_closed=False)
            header.label(text=g.get("label", gid or ""))
            if body is None:
                continue
            for p, kb in have:
                draw_param(body, kb, p)
            draw_props(body, ob, props)
        rest = [p for p in HAIR_PROPS if p not in drawn_props and p in ob.keys()]
        if rest:
            header, body = layout.panel("ccgp_hair_props", default_closed=False)
            header.label(text="Hair")
            if body is not None:
                draw_props(body, ob, rest)
        if any(p in ob.keys() for p in SKIN_PROPS):
            header, body = layout.panel("ccgp_skin", default_closed=False)
            header.label(text="Skin")
            if body is not None:
                draw_props(body, ob, SKIN_PROPS)
        # shape keys the file does not list: by name prefix; without one (the ARKit expressions) "Expressions"
        other = {}
        for kb in (sk.key_blocks if sk else ()):
            if kb.name not in shown:
                pre, _, rest_name = kb.name.partition("_")
                other.setdefault(pre if rest_name else "Expressions", []).append(kb)
        for pre, kbs in sorted(other.items(), key=lambda t: (t[0] != "Expressions", t[0])):
            header, body = layout.panel(f"ccgp_other_{pre}", default_closed=True)
            header.label(text=f"{pre} ({len(kbs)})")
            if body is None:
                continue
            for kb in kbs:
                draw_param(body, kb, {"label": kb.name.partition("_")[2] or kb.name})
        row = layout.row(align=True)
        op = row.operator(CCGP_OT_reset_params.bl_idname, text="Reset All", icon="LOOP_BACK")
        op.key, op.group = "", ""
        if sk:
            row.operator(CCGP_OT_sync_ranges.bl_idname, icon="ARROW_LEFTRIGHT")
        src = _cache["path"]
        if src:
            sub = layout.row()
            sub.scale_y = 0.6
            sub.enabled = False
            kind = "repo file" if src.endswith(PARAMS_REL) else ("embedded" if src == "embedded" else "bundled file")
            sub.label(text="Parameters: " + kind)


classes = (CCGP_OT_reset_params, CCGP_OT_sync_ranges, CCGP_PT_character)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
