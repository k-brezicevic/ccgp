"""Perspective 3/4 beauty renders (body + head close-up), wire optional.

Run: blender -b <file.blend> --factory-startup -P scripts/render_views.py -- <out_prefix> [wire] [obj=<name>]
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector
import common as C
import imgutil as iu

args = sys.argv[sys.argv.index("--") + 1:]
prefix = args[0]
wire = "wire" in args
only = [a[4:] for a in args if a.startswith("obj=")]
sc = bpy.context.scene
for o in sc.objects:
    if o.type == "MESH":
        vis = (o.name in only) if only else not o.hide_render
        o.hide_render = not vis
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.show_cavity = True
sc.display.shading.cavity_type = "WORLD"
sc.display.shading.color_type = "OBJECT"
sc.render.film_transparent = False
sc.world = sc.world or bpy.data.worlds.new("w")
meshes = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
for ob in meshes:
    ob.color = (0.82, 0.72, 0.65, 1)
    if wire:
        w = ob.copy(); w.data = ob.data; sc.collection.objects.link(w)
        m = w.modifiers.new("wf", "WIREFRAME"); m.thickness = 0.0006; m.use_replace = True
        w.color = (0.12, 0.12, 0.12, 1)
zmax = max((ob.matrix_world @ Vector(c)).z for ob in meshes for c in ob.bound_box)
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
sc.render.resolution_x, sc.render.resolution_y = 900, 1200
out = []
for name, target, dist, lens, az in (("body34", Vector((0, 0, zmax * 0.5)), 3.4, 50, -35),
                                      ("bodyback34", Vector((0, 0, zmax * 0.5)), 3.4, 50, 145),
                                      ("head34", Vector((0, 0.02, zmax - 0.12)), 0.9, 70, -35),
                                      ("headside", Vector((0, 0.02, zmax - 0.12)), 0.9, 70, -90)):
    a = math.radians(az)
    cam.location = target + Vector((math.sin(a) * dist, -math.cos(a) * dist, 0.05 * dist))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cd.lens = lens
    p = os.path.join(C.WORK, "renders", f"_v_{name}.png")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    out.append(iu.load_rgba(p)[:, :, :3]); os.remove(p)
iu.save_rgb(os.path.join(C.WORK, "renders", f"{prefix}_views.png"),
            iu.downscale(np.concatenate(out, axis=1), 2))
# face close-ups: front ortho + 3/4 ortho-ish, 1000x1000, for topology inspection
sc.render.resolution_x, sc.render.resolution_y = 1000, 1000
cd.type = "ORTHO"; cd.ortho_scale = 0.2
fc = []
for az in (0, -40, -90):
    a = math.radians(az)
    tgt = Vector((0, 0, zmax - 0.12))
    cam.location = tgt + Vector((math.sin(a) * 2, -math.cos(a) * 2, 0))
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    p = os.path.join(C.WORK, "renders", "_f.png"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    fc.append(iu.load_rgba(p)[:, :, :3]); os.remove(p)
iu.save_rgb(os.path.join(C.WORK, "renders", f"{prefix}_face.png"), iu.downscale(np.concatenate(fc, axis=1), 1))
