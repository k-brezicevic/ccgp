"""The hair grooms (build_hair_groom.py) as Alembic files for UE5's groom importer (run after build_hair_groom.py).

  blender -b --factory-startup -P scripts/export_grooms.py

Writes output/grooms/<Mesh>_<style>.abc, one per style (STYLES) at its full length, for the two meshes UE imports
(CCGPSetup): Base (base_shared.blend at Body Sex 0, the male hair: SKM_CCGP_Base) and Female (female_base.blend:
SKM_CCGP_Female). Every strand (the render amount, not the viewport's), in the rest pose, metres, Alembic's Y up
(UE's import converts: rotation and x100). Resampled to a point per cm (POINT_SPACING, at least MIN_POINTS).
Blender's Alembic writes the positions and one width per strand (the root's: UE's TipScale tapers it, tip_scale
below) and no other attributes, so the colour is UE's material's (CCGPSetup, M_CCGP_HairStrands), not the file's:
output/grooms/hair_colors.json has its presets and constants (the Blender material's).
The files are large (tens of MB) and regenerable: output/grooms is not in git.
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import build_hair_groom as G  # noqa: E402

MESHES = (("Base", "base_shared", "base"), ("Female", "female_base", "female_base"))
OUT = os.path.join(C.OUTPUT, "grooms")
POINT_SPACING = 0.01      # m: strands resampled to a point per cm (at least MIN_POINTS; the groom has CHAIN per strand)
MIN_POINTS = 6


def resample(hair):
    """a Resample Curve modifier after the groom: count = length / POINT_SPACING, at least MIN_POINTS"""
    nt = bpy.data.node_groups.new("CCGP_GroomExport", "GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = nt.nodes.new("NodeGroupInput"), nt.nodes.new("NodeGroupOutput")
    rs = nt.nodes.new("GeometryNodeResampleCurve")
    rs.inputs["Mode"].default_value = "Count"
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    nt.links.new(nt.nodes.new("GeometryNodeSplineLength").outputs["Length"], div.inputs[0])
    div.inputs[1].default_value = POINT_SPACING
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    nt.links.new(div.outputs[0], mx.inputs[0])
    mx.inputs[1].default_value = MIN_POINTS
    nt.links.new(mx.outputs[0], rs.inputs["Count"])
    nt.links.new(gi.outputs[0], rs.inputs["Curve"])
    nt.links.new(rs.outputs[0], go.inputs[0])
    hair.modifiers.new("Export", "NODES").node_group = nt


def export(mesh, blend, body_name):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    hair = bpy.data.objects[G.HAIR]
    body = bpy.data.objects[body_name]
    # the inputs set here, not by the body's properties (drivers do not always run in the background)
    if hair.animation_data:
        for fc in list(hair.animation_data.drivers):
            hair.animation_data.drivers.remove(fc)
    for kb in body.data.shape_keys.key_blocks[1:]:
        kb.value = 0.0
    mod = hair.modifiers["Groom"]
    items = mod.node_group.interface.items_tree
    mod[items["Hair Length"].identifier] = 60.0
    mod[items["Body Sex"].identifier] = 0.0
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
    resample(hair)
    for o in bpy.context.scene.objects:
        o.select_set(o == hair)
    bpy.context.view_layer.objects.active = hair
    for i, st in enumerate(G.STYLES):
        mod[items["Style"].identifier] = i
        hair.update_tag()
        bpy.context.view_layer.update()
        ev = hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        path = os.path.join(OUT, "%s_%s.abc" % (mesh, st["key"]))
        bpy.ops.wm.alembic_export(filepath=path, selected=True, flatten=True, start=1, end=1, uvs=False,
                                  normals=False, evaluation_mode="RENDER", export_hair=False, export_particles=False)
        print("%s: %s, %d viewport strands, %.1f points each, %.0f MB" % (
            path, st["name"], len(ev.curves), len(ev.points) / max(len(ev.curves), 1),
            os.path.getsize(path) / 2 ** 20), flush=True)


def colors():
    """output/grooms/hair_colors.json: the styles (the files' order, the menu's), the material's colour presets (linear RGB) and constants, for UE's
    M_CCGP_HairStrands (the same colours as the Blender material, build_hair_groom.py's hair_material)"""
    presets = [{"name": n, "rgb": [round(float(x), 6) for x in (G.srgb_to_linear(c[1]) if c[0] == "srgb"
                                                                 else G.melanin_rgb(*c))]} for n, c in G.COLORS]
    data = {"styles": [{"key": st["key"], "name": st["name"]} for st in G.STYLES], "meshes": [m[0] for m in MESHES],
            "presets": presets, "eumelanin": G.EUMELANIN, "pheomelanin": G.PHEOMELANIN,
            "absorption_base": float(np.exp(-G.roughness_fac())), "strand_var": G.STRAND_VAR, "tip_scale": G.TIP, "tip_light": G.TIP_LIGHT,
            "lock_size_cm": G.LOCK_SIZE * 100, "roughness": G.ROUGHNESS,
            "defaults": {p[1]: p[2] for p in G.PROPS if p[0] in ("HairColor", "HairMelanin", "HairRedness",
                                                                  "HairLockColor", "HairLocks", "HairTips")}}
    with open(os.path.join(OUT, "hair_colors.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def main():
    os.makedirs(OUT, exist_ok=True)
    colors()
    for mesh, blend, body in MESHES:
        export(mesh, blend, body)


if __name__ == "__main__":
    main()
