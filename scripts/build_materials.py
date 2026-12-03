"""Skin materials for the three outputs (run after build_textures.py; the rig step keeps them).

  blender -b --factory-startup -P scripts/build_materials.py

The Head and Body materials: the photo colour map (output/textures/<sex>_<set>_BaseColor.png) -> skin tone ->
Principled BSDF with subsurface scattering. In base_shared the male and female maps are blended by the Body_Sex
shape key (driver), like the mesh and the joints. The eyes (R of output/textures/<sex>_Head_Mask.png) keep the photo
colour (no skin tone), have a faint gloss and no subsurface scattering (both washed the iris out milky).

Skin tone (custom properties on the mesh object, drawn by the CCGP extension; 0 = as in the photos):
  Melanin       multiplies the colour by exp(-m x (0.88, 1.00, 1.18)): + darker and browner, - lighter. From the
                light photo skin: 1 tan, 2 brown, 4 dark brown (calibration to come with darker-skinned subjects)
  Haemoglobin   exp(-h x (0.0, 1.0, 0.6)): + redder / flushed, - paler / sallow
  Roughness     skin roughness (0.5)
The same parameters exist in the UE material (CCGPSetup commandlet).
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

SETS = ("Head", "Body")
MELANIN = (0.88, 1.00, 1.18)
HAEMOGLOBIN = (0.0, 1.0, 0.6)
PROPS = {"Melanin": (0.0, -1.0, 4.0, "Skin pigment: + darker / browner, - lighter (0 = as photographed)"),
         "Haemoglobin": (0.0, -0.5, 0.5, "Blood in the skin: + redder, - paler (0 = as photographed)"),
         "Roughness": (0.5, 0.2, 0.9, "Skin roughness")}
GROUP = "CCGP Skin Tone"
SUBSURFACE = 0.2
EYE_ROUGHNESS = 0.15         # the eye surface (Head mask R): glossy, but faint: the photo has its own catchlights,
EYE_SPECULAR = 0.1           # and a broad reflection of the lights across the low-poly eye surface reads as milky
SKIN_SPECULAR = 0.5


def tone_group():
    """Color, Melanin, Haemoglobin -> Color x exp(-(m A_mel + h A_hb)) per channel"""
    ng = bpy.data.node_groups.get(GROUP)
    if ng:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(GROUP, "ShaderNodeTree")
    ng.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket("Melanin", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Haemoglobin", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    n = ng.nodes
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    gi.location, go.location = (-800, 0), (600, 0)
    sep = n.new("ShaderNodeSeparateColor"); sep.location = (-500, 200)
    comb = n.new("ShaderNodeCombineColor"); comb.location = (400, 0)
    ng.links.new(gi.outputs["Color"], sep.inputs[0])
    for k, ch in enumerate("RGB"):
        a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY"; a.inputs[1].default_value = -MELANIN[k]
        b = n.new("ShaderNodeMath"); b.operation = "MULTIPLY_ADD"; b.inputs[1].default_value = -HAEMOGLOBIN[k]
        e = n.new("ShaderNodeMath"); e.operation = "EXPONENT"
        mul = n.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
        for j, nd in enumerate((a, b, e, mul)):
            nd.location = (-500 + 200 * j, -150 - 200 * k)
        ng.links.new(gi.outputs["Melanin"], a.inputs[0])
        ng.links.new(gi.outputs["Haemoglobin"], b.inputs[0])
        ng.links.new(a.outputs[0], b.inputs[2])                 # h x -A_hb + m x -A_mel
        ng.links.new(b.outputs[0], e.inputs[0])
        ng.links.new(sep.outputs[k], mul.inputs[0])
        ng.links.new(e.outputs[0], mul.inputs[1])
        ng.links.new(mul.outputs[0], comb.inputs[k])
    ng.links.new(comb.outputs[0], go.inputs["Color"])
    return ng


def drive(socket_owner, path, ob, prop, index=-1):
    fc = socket_owner.driver_add(path, index) if index >= 0 else socket_owner.driver_add(path)
    dr = fc.driver
    dr.type = "AVERAGE"
    v = dr.variables.new()
    v.name = "p"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = ob
    v.targets[0].data_path = '["%s"]' % prop
    return fc


def image(path):
    rel = bpy.path.relpath(path)
    for im in bpy.data.images:
        if bpy.path.abspath(im.filepath) == bpy.path.abspath(rel):
            return im
    im = bpy.data.images.load(path)
    im.filepath = rel
    return im


def sex_texture(nt, ob, set_name, sexes, kind, y, colour=True):
    """the per-sex <sex>_<set>_<kind>.png maps; in base_shared blended by the Body_Sex shape key -> socket"""
    texs = []
    for i, sx in enumerate(sexes):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image(os.path.join(C.OUTPUT, "textures", f"{sx}_{set_name}_{kind}.png"))
        if not colour:
            t.image.colorspace_settings.name = "Non-Color"
        t.location = (-900, y - 300 * i)
        t.label = f"{sx} {set_name} {kind}"
        texs.append(t)
    if len(texs) == 1:
        return texs[0].outputs["Color"]
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.location = (-600, y)
    nt.links.new(texs[0].outputs["Color"], mix.inputs[6])
    nt.links.new(texs[1].outputs["Color"], mix.inputs[7])
    fc = mix.inputs[0].driver_add("default_value")
    v = fc.driver.variables.new()
    v.name = "s"
    v.targets[0].id_type = "KEY"
    v.targets[0].id = ob.data.shape_keys
    v.targets[0].data_path = 'key_blocks["Body_Sex"].value'
    fc.driver.expression = "s"
    return mix.outputs[2]


def skin_material(mat, ob, set_name, sexes):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links.new
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    col = sex_texture(nt, ob, set_name, sexes, "BaseColor", 300)
    tone = nt.nodes.new("ShaderNodeGroup"); tone.node_tree = bpy.data.node_groups[GROUP]; tone.location = (-300, 300)
    L(col, tone.inputs["Color"])
    drive(tone.inputs["Melanin"], "default_value", ob, "Melanin")
    drive(tone.inputs["Haemoglobin"], "default_value", ob, "Haemoglobin")
    rough = nt.nodes.new("ShaderNodeValue"); rough.location = (-300, -100); rough.label = "Roughness"
    drive(rough.outputs[0], "default_value", ob, "Roughness")
    sss = nt.nodes.new("ShaderNodeValue"); sss.location = (-300, -250); sss.label = "Subsurface"
    sss.outputs[0].default_value = SUBSURFACE
    base, rough_out, sss_out = tone.outputs["Color"], rough.outputs[0], sss.outputs[0]
    if set_name == "Head":       # eyes (mask R): photo colour (no skin tone), wet, no subsurface
        sep = nt.nodes.new("ShaderNodeSeparateColor"); sep.location = (-300, -450)
        L(sex_texture(nt, ob, set_name, sexes, "Mask", -450, colour=False), sep.inputs[0])
        m = sep.outputs[0]
        mc = nt.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"; mc.location = (200, 300); mc.label = "eyes: photo colour"
        L(m, mc.inputs[0]); L(base, mc.inputs[6]); L(col, mc.inputs[7])
        mr = nt.nodes.new("ShaderNodeMix"); mr.data_type = "FLOAT"; mr.location = (200, -100); mr.label = "eyes: wet"
        L(m, mr.inputs[0]); L(rough_out, mr.inputs[2]); mr.inputs[3].default_value = EYE_ROUGHNESS
        ms = nt.nodes.new("ShaderNodeMix"); ms.data_type = "FLOAT"; ms.location = (200, -250); ms.label = "eyes: no subsurface"
        L(m, ms.inputs[0]); L(sss_out, ms.inputs[2]); ms.inputs[3].default_value = 0.0
        mp = nt.nodes.new("ShaderNodeMix"); mp.data_type = "FLOAT"; mp.location = (200, -400); mp.label = "eyes: faint specular"
        L(m, mp.inputs[0]); mp.inputs[2].default_value = SKIN_SPECULAR; mp.inputs[3].default_value = EYE_SPECULAR
        L(mp.outputs[0], bsdf.inputs["Specular IOR Level"])
        base, rough_out, sss_out = mc.outputs[2], mr.outputs[0], ms.outputs[0]
    L(base, bsdf.inputs["Base Color"])
    L(rough_out, bsdf.inputs["Roughness"])
    L(sss_out, bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    bsdf.inputs["Subsurface Scale"].default_value = 0.012              # metres
    bsdf.inputs["Specular IOR Level"].default_value = SKIN_SPECULAR     # Body; Head: from the eye mix
    L(bsdf.outputs[0], out.inputs[0])


def build(blend, obj_name, sexes):
    path = os.path.join(C.OUTPUT, blend + ".blend")
    bpy.ops.wm.open_mainfile(filepath=path)
    ob = bpy.data.objects[obj_name]
    for p, (default, lo, hi, desc) in PROPS.items():
        if p not in ob.keys():
            ob[p] = default
        ui = ob.id_properties_ui(p)
        ui.update(min=lo, max=hi, soft_min=lo, soft_max=hi, default=default, description=desc)
    tone_group()
    for i, set_name in enumerate(SETS):
        mat = ob.material_slots[i].material
        assert mat and mat.name.startswith(set_name), "slot %d is %s" % (i, mat and mat.name)
        skin_material(mat, ob, set_name, sexes)
    bpy.ops.wm.save_mainfile()
    print("materials: %s (%s)" % (blend, ", ".join(sexes)), flush=True)


build("male_base", "male_base", ("male",))
build("female_base", "female_base", ("female",))
build("base_shared", "base", ("male", "female"))
