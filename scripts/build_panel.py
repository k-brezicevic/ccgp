"""The CCGP Character panel embedded in the three output .blend files (run last, after build_materials.py).

  blender -b --factory-startup -P scripts/build_panel.py

Writes the panel's code (blender_ext/ccgp_character/__init__.py, the same as the extension) into each file as the text
block TEXT_NAME, with the parameter file (params/ccgp_params.json) embedded as its fallback, marked Register: Blender
runs it when the file is opened, if Python scripts may run (it asks with "Allow Execution"; or Preferences > Save &
Load > Auto Run Python Scripts). When the CCGP Character extension is installed, the embedded copy does nothing.
Every 3D view of the file is saved with its sidebar open, in Material Preview, framed on the character, with the mesh
active (not selected): the sidebar opens on its "Item" tab, where the panel follows the Transform panel (a script cannot choose the
tab or the panel order). The panel shows the scene's CCGP mesh even when something else is selected.
"""
import json
import math
import os
import sys

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "blender_ext", "ccgp_character", "__init__.py")
PARAMS = os.path.join(ROOT, "params", "ccgp_params.json")
TEXT_NAME = "ccgp_character_panel.py"
BLENDS = ("male_base", "female_base", "base_shared")
FOOTER = '''

# embedded in the .blend (scripts/build_panel.py): registered when the file loads, unless the CCGP Character extension
# (or the copy from a file opened earlier in this session) already is
if not hasattr(bpy.types, "CCGP_PT_character"):
    register()
'''


def panel_code():
    src = open(SOURCE, encoding="utf-8").read().replace("\r\n", "\n")
    params = json.load(open(PARAMS, encoding="utf-8"))
    marker = "EMBEDDED_PARAMS = None"
    assert src.count(marker) == 1, "no EMBEDDED_PARAMS line in " + SOURCE
    src = src.replace(marker, "EMBEDDED_PARAMS = json.loads(%r)" % json.dumps(params), 1)
    return src + FOOTER


CODE = panel_code()
for name in BLENDS:
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, name + ".blend"))
    txt = bpy.data.texts.get(TEXT_NAME) or bpy.data.texts.new(TEXT_NAME)
    txt.clear()
    txt.write(CODE)
    txt.use_module = True
    exec(compile(CODE, TEXT_NAME, "exec"), {"__name__": TEXT_NAME})     # a syntax check
    # the mesh active (the sidebar opens on its Item tab; with nothing active it would open on Tool), not selected (the
    # selection outline would trace the hidden hair cards at full length)
    mesh = next((o for o in bpy.data.objects if o.type == "MESH" and o.parent and o.data.shape_keys), None)
    for ob in bpy.data.objects:
        ob.select_set(False)
    bpy.context.view_layer.objects.active = mesh
    views = 0
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            sp = area.spaces[0]
            sp.show_region_ui = True
            sp.shading.type = "MATERIAL"             # the sliders that act in the materials show (skin, hair)
            if mesh is not None:                 # framed on the character, from the front-left, a little above
                z = max((mesh.matrix_world @ mathutils.Vector(c)).z for c in mesh.bound_box)
                r3 = sp.region_3d
                r3.view_location = (0.0, 0.0, 0.55 * z)
                r3.view_distance = 2.6 * z
                r3.view_rotation = mathutils.Euler((math.radians(80), 0.0, math.radians(-25))).to_quaternion()
                r3.view_perspective = "PERSP"
            views += 1
    bpy.ops.wm.save_mainfile()
    print("panel: %s (text block %s, %d lines; sidebar open in %d 3D views)" % (
        name, TEXT_NAME, CODE.count("\n") + 1, views), flush=True)
