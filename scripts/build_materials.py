"""Skin materials for the three outputs (run after build_textures.py; the rig step keeps them).

  blender -b --factory-startup -P scripts/build_materials.py

The Head and Body materials: the photo colour map (output/textures/<sex>_<set>_BaseColor.png) -> skin tone ->
Principled BSDF with subsurface scattering. In base_shared the male and female maps are blended by the Body_Sex
shape key (driver), like the mesh and the joints. The Eye material (the eyeballs, build_eyes.py): the eye map
(<sex>_Eye_BaseColor.png), no skin tone, under a glossy clear coat (the wet cornea). The Brow material (the brow
cards, build_brows.py) and the Lash material (the lash cards, build_lashes.py; two-sided): the strand maps
(<sex>_<Brow|Lash>_BaseColor.png, alpha = hair), dithered alpha. The Hair material (the scalp hair shell,
build_hair.py): the same with the hair map (<sex>_Hair_BaseColor.png, alpha = the hairline). The Mouth material (the
mouth bag, teeth and tongue, build_mouth.py): the mouth map (<sex>_Mouth_BaseColor.png), no skin tone, wet (glossy),
a little subsurface scattering.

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
EYE_ROUGHNESS = 0.35         # eyeball (slot "Eye", build_eyes.py): satin sclera / iris under a glossy coat
EYE_COAT_ROUGHNESS = 0.03
BROW_ROUGHNESS = 0.55        # brow cards (slot "Brow", build_brows.py)
HAIR_ROUGHNESS = 0.6         # scalp hair shell (slot "Hair", build_hair.py)
MOUTH_ROUGHNESS = 0.3        # mouth interior (slot "Mouth", build_mouth.py): wet
MOUTH_SUBSURFACE = 0.15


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


def body_sex_driver(socket, ob):
    fc = socket.driver_add("default_value")
    v = fc.driver.variables.new()
    v.name = "s"
    v.targets[0].id_type = "KEY"
    v.targets[0].id = ob.data.shape_keys
    v.targets[0].data_path = 'key_blocks["Body_Sex"].value'
    fc.driver.expression = "s"


def sex_texture(nt, ob, set_name, sexes, kind, y, colour=True, alpha=False):
    """the per-sex <sex>_<set>_<kind>.png maps; in base_shared blended by the Body_Sex shape key -> colour socket
    (alpha: -> (colour, alpha) sockets)"""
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
        return (texs[0].outputs["Color"], texs[0].outputs["Alpha"]) if alpha else texs[0].outputs["Color"]
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.location = (-600, y)
    nt.links.new(texs[0].outputs["Color"], mix.inputs[6])
    nt.links.new(texs[1].outputs["Color"], mix.inputs[7])
    body_sex_driver(mix.inputs[0], ob)
    if not alpha:
        return mix.outputs[2]
    mixa = nt.nodes.new("ShaderNodeMix"); mixa.data_type = "FLOAT"; mixa.location = (-600, y - 250)
    nt.links.new(texs[0].outputs["Alpha"], mixa.inputs[2])
    nt.links.new(texs[1].outputs["Alpha"], mixa.inputs[3])
    body_sex_driver(mixa.inputs[0], ob)
    return mix.outputs[2], mixa.outputs[0]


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
    L(tone.outputs["Color"], bsdf.inputs["Base Color"])
    drive(bsdf.inputs["Roughness"], "default_value", ob, "Roughness")
    bsdf.inputs["Subsurface Weight"].default_value = SUBSURFACE
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    bsdf.inputs["Subsurface Scale"].default_value = 0.012              # metres
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    L(bsdf.outputs[0], out.inputs[0])


def eye_material(mat, ob, sexes):
    """eyeball: the eye map, no skin tone; a glossy clear coat (the wet cornea) over a satin sclera / iris"""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    nt.links.new(sex_texture(nt, ob, "Eye", sexes, "BaseColor", 300), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = EYE_ROUGHNESS
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = EYE_COAT_ROUGHNESS
    bsdf.inputs["Coat IOR"].default_value = 1.376                     # cornea
    bsdf.inputs["Specular IOR Level"].default_value = 0.1             # the reflection is the coat's (cornea, tear film)
    nt.links.new(bsdf.outputs[0], out.inputs[0])


def mouth_material(mat, ob, sexes):
    """mouth bag, teeth, tongue: the mouth map, no skin tone; wet, a little subsurface scattering"""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    nt.links.new(sex_texture(nt, ob, "Mouth", sexes, "BaseColor", 300), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = MOUTH_ROUGHNESS
    bsdf.inputs["Subsurface Weight"].default_value = MOUTH_SUBSURFACE
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    bsdf.inputs["Subsurface Scale"].default_value = 0.005             # metres
    nt.links.new(bsdf.outputs[0], out.inputs[0])


def hair_material(mat, ob, sexes, set_name, two_sided, roughness=None):
    """brow / lash cards, the scalp hair shell: the hair map's colour and alpha (alpha-tested in UE: masked), skin
    tone not applied"""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    col, alpha = sex_texture(nt, ob, set_name, sexes, "BaseColor", 300, alpha=True)
    nt.links.new(col, bsdf.inputs["Base Color"])
    nt.links.new(alpha, bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = BROW_ROUGHNESS if roughness is None else roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = not two_sided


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
    mat = ob.material_slots[2].material
    assert mat and mat.name.startswith("Eye"), "slot 2 is %s" % (mat and mat.name)
    eye_material(mat, ob, sexes)
    mat = ob.material_slots[3].material
    assert mat and mat.name.startswith("Brow"), "slot 3 is %s" % (mat and mat.name)
    hair_material(mat, ob, sexes, "Brow", False)
    mat = ob.material_slots[4].material
    assert mat and mat.name.startswith("Lash"), "slot 4 is %s" % (mat and mat.name)
    hair_material(mat, ob, sexes, "Lash", True)
    mat = ob.material_slots[5].material
    assert mat and mat.name.startswith("Hair"), "slot 5 is %s" % (mat and mat.name)
    hair_material(mat, ob, sexes, "Hair", False, HAIR_ROUGHNESS)
    mat = ob.material_slots[6].material
    assert mat and mat.name.startswith("Mouth"), "slot 6 is %s" % (mat and mat.name)
    mouth_material(mat, ob, sexes)
    bpy.ops.wm.save_mainfile()
    print("materials: %s (%s)" % (blend, ", ".join(sexes)), flush=True)


build("male_base", "male_base", ("male",))
build("female_base", "female_base", ("female",))
build("base_shared", "base", ("male", "female"))
