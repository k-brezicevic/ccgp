"""Zoomed ortho wire renders of a region. Run: blender -b <blend> -P render_zoom.py -- <out> <x> <z> <scale_m> [az...]"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector
import common as C
import imgutil as iu

a = sys.argv[sys.argv.index("--") + 1:]
out, X, Z, S = a[0], float(a[1]), float(a[2]), float(a[3])
azs = [tuple(float(x) for x in v.split(':')) if ':' in v else (float(v), 0.0) for v in a[4:]] or [(0, 0), (-45, 0)]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "OBJECT"
for ob in [o for o in sc.objects if o.type == "MESH" and not o.hide_render]:
    ob.color = (0.82, 0.72, 0.65, 1)
    w = ob.copy(); w.data = ob.data; sc.collection.objects.link(w)
    m = w.modifiers.new("wf", "WIREFRAME"); m.thickness = 0.00025; m.use_replace = True
    w.color = (0.05, 0.05, 0.05, 1)
cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = S; cd.clip_end = 10
cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
sc.render.resolution_x = sc.render.resolution_y = 900
imgs = []
for az, el in azs:
    r, e = math.radians(az), math.radians(el)
    t = Vector((X, float(os.environ.get("ZY", "0")), Z))
    cam.location = t + Vector((math.sin(r) * math.cos(e) * 2, -math.cos(r) * math.cos(e) * 2, math.sin(e) * 2))
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    p = os.path.join(C.WORK, "renders", "_z.png"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    imgs.append(iu.load_rgba(p)[:, :, :3]); os.remove(p)
iu.save_rgb(os.path.join(C.WORK, "renders", out + ".png"), np.concatenate(imgs, 1))
