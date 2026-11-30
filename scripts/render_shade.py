"""Matcap-free curvature check: headless renders with flat grey + strong side light, no wireframe.
Run: blender -b <blend> --factory-startup -P scripts/render_shade.py -- <out> <obj> <x> <z> <scale> az:el [...]"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Vector
import common as C, imgutil as iu
a = sys.argv[sys.argv.index("--") + 1:]
out, obn, X, Z, S = a[0], a[1], float(a[2]), float(a[3]), float(a[4])
views = [tuple(float(t) for t in v.split(":")) for v in a[5:]]
sc = bpy.context.scene
for o in sc.objects:
    if o.type == "MESH":
        o.hide_render = o.name != obn
        o.hide_set(False)
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.studio_light = "paint.sl" if "paint.sl" in [l.name for l in bpy.context.preferences.studio_lights] else sc.display.shading.studio_light
sc.display.shading.color_type = "SINGLE"; sc.display.shading.single_color = (0.75, 0.75, 0.75)
sc.display.shading.show_cavity = True; sc.display.shading.cavity_type = "BOTH"
sc.display.shading.curvature_ridge_factor = 2.0; sc.display.shading.curvature_valley_factor = 2.0
cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = S; cd.clip_end = 10
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
sc.render.resolution_x = sc.render.resolution_y = 800
imgs = []
for az, el in views:
    r, e = math.radians(az), math.radians(el)
    t = Vector((X, float(os.environ.get("ZY", "0")), Z))
    cam.location = t + Vector((math.sin(r) * math.cos(e) * 2, -math.cos(r) * math.cos(e) * 2, math.sin(e) * 2))
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    p = os.path.join(C.WORK, "renders", "_s.png"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    imgs.append(iu.load_rgba(p)[:, :, :3]); os.remove(p)
iu.save_rgb(os.path.join(C.WORK, "renders", out + ".png"), np.concatenate(imgs, 1))
