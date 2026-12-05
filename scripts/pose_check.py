"""Deformation check: the rig posed in extreme poses, the skinned mesh checked for faces crossing (skin only, pairs
already crossing at rest left out) and for volume lost at the joints, and rendered.

  blender -b output/<sex>_base.blend --factory-startup -P scripts/pose_check.py -- [pose,...]
  env: POSE_RENDER=<name> (render each pose, front and side, to work/renders/<name>_<pose>.png, and a close-up)
       POSE_FOCUS=<bone>,<size m>,<azimuth>,... (that close-up, for every pose)
       POSE_DQS=1 (dual quaternion skinning instead of linear, for comparison: UE skins linearly)

A pose is a list of (bone, toward, degrees): the bone turned about its head so that its direction moves towards the
world direction `toward` (or, for "twist", about its own axis), in order (parents first). Directions are the
character's: +x left, -y front, +z up; "L" bones are mirrored for the right side.
Per pose: crossing face pairs (by the bone that moves the faces most), and per joint the skin within JOINT_R of it:
the smallest ratio of posed to rest distance from the joint (a collapsing inner elbow / knee), and faces whose area
shrinks below AREA_MIN (pinched).
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

JOINT_R = 0.06       # m: the skin around a joint checked for collapse
AREA_MIN = 0.25      # faces shrinking below this fraction of their rest area: pinched
FRONT, BACK, UP, DOWN, OUT, IN = (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0)

FINGERS = ("index", "middle", "ring", "pinky")
POSES = {
    "arms_up": [("clavicle_L", UP, 25), ("upperarm_L", UP, 100), ("lowerarm_L", UP, 10)],   # (clavicle: ~1/4 of it)
    "arms_up_arm": [("upperarm_L", UP, 120), ("lowerarm_L", UP, 10)],                       # (the shoulder joint alone)
    "arms_forward": [("upperarm_L", FRONT, 80), ("lowerarm_L", UP, 90)],
    "arms_across": [("clavicle_L", FRONT, 15), ("upperarm_L", FRONT, 70), ("upperarm_L", IN, 45)],
    "arms_back": [("upperarm_L", BACK, 50)],
    "elbow_full": [("lowerarm_L", "flex", 145)],
    "wrist": [("hand_L", "palm", 70), ("lowerarm_twist_01_L", "twist", 50), ("lowerarm_twist_02_L", "twist", 25),
              ("hand_L", "twist", 80)],
    "fist": [(f"{f}_{k}_L", "palm", 85) for f in FINGERS for k in ("01", "02", "03")]
            + [("thumb_01_L", "palm", 30), ("thumb_02_L", "palm", 40), ("thumb_03_L", "palm", 50)],
    "squat": [("thigh_L", FRONT, 95), ("calf_L", "knee", 120), ("foot_L", UP, 20)],
    "kick": [("thigh_L", FRONT, 90)],
    "leg_back": [("thigh_L", BACK, 35), ("calf_L", "knee", 90)],
    "split": [("thigh_L", OUT, 55)],
    "bend": [("spine_01", FRONT, 15), ("spine_02", FRONT, 15), ("spine_03", FRONT, 15), ("spine_04", FRONT, 10),
             ("spine_05", FRONT, 5)],
    "arch": [("spine_01", BACK, 10), ("spine_02", BACK, 10), ("spine_03", BACK, 10), ("spine_04", BACK, 5)],
    "twist": [("spine_01", "twist", 10), ("spine_02", "twist", 10), ("spine_03", "twist", 10),
              ("spine_04", "twist", 10), ("spine_05", "twist", 5)],
    "side_bend": [("spine_01", OUT, 8), ("spine_02", OUT, 8), ("spine_03", OUT, 8), ("spine_04", OUT, 6)],
    "head_turn": [("neck_01", "twist", 25), ("neck_02", "twist", 20), ("head", "twist", 25)],
    "head_up": [("neck_01", BACK, 15), ("neck_02", BACK, 15), ("head", BACK, 15)],
    "head_down": [("neck_01", FRONT, 15), ("neck_02", FRONT, 15), ("head", FRONT, 15)],
}
FOCUS = {"arms_up": ("upperarm_l", 0.35, (0, 60, 120)), "arms_forward": ("lowerarm_l", 0.3, (0, 90, 180)),
         "arms_across": ("upperarm_l", 0.4, (0, 90, 150)), "elbow_full": ("lowerarm_l", 0.3, (0, 90, 180)),
         "wrist": ("hand_l", 0.22, (0, 90, 180)), "fist": ("hand_l", 0.2, (0, 90, 180)),
         "squat": ("calf_l", 0.5, (0, 90, 180)), "kick": ("thigh_l", 0.45, (0, 60, 180)),
         "leg_back": ("calf_l", 0.4, (0, 90, 180)), "split": ("thigh_l", 0.45, (0, 30, 180)),
         "head_down": ("neck_01", 0.35, (0, 90, 180)), "twist": ("spine_03", 0.6, (0, 90, 180))}
if os.environ.get("POSE_FOCUS"):                    # bone,size,az,az,... : the close-up for every pose
    _f = os.environ["POSE_FOCUS"].split(",")
    FOCUS = {n: (_f[0], float(_f[1]), tuple(float(x) for x in _f[2:])) for n in POSES}
TWIST_SIGNED = ("spine", "neck", "head")   # (turned the same way on both sides: a twist of the whole body)
JOINTS = ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "spine_03", "neck_01", "index_02", "index_01")

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
want = a[0].split(",") if a and a[0] else list(POSES)
render_name = os.environ.get("POSE_RENDER")

arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
ob = next(o for o in bpy.data.objects if o.type == "MESH" and o.parent is arm)
me = ob.data
skin_faces = [list(p.vertices) for p in me.polygons if p.material_index in (0, 1)]
if ob.data.shape_keys:
    for kb in ob.data.shape_keys.key_blocks:
        kb.value = 0.0


def mirror(n, side):
    return n.replace("_L", "_" + side) if n.endswith("_L") else n


def flip(v, side):
    return Vector((-v[0], v[1], v[2])) if side == "r" else Vector(v)


def evaluated():
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    m = e.to_mesh()
    P = np.zeros(len(m.vertices) * 3)
    m.vertices.foreach_get("co", P)
    e.to_mesh_clear()
    return P.reshape(-1, 3)


CHILD = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "spine_04",
         "spine_04": "spine_05", "spine_05": "neck_01", "neck_01": "neck_02", "neck_02": "head",
         "clavicle": "upperarm", "upperarm": "lowerarm", "lowerarm": "hand", "hand": "middle_metacarpal",
         "thigh": "calf", "calf": "foot", "foot": "ball"}
for _f in FINGERS:
    CHILD.update({f"{_f}_metacarpal": f"{_f}_01", f"{_f}_01": f"{_f}_02", f"{_f}_02": f"{_f}_03"})
CHILD.update({"thumb_01": "thumb_02", "thumb_02": "thumb_03"})
ALONG = {"upperarm_twist": "upperarm", "lowerarm_twist": "lowerarm", "thigh_twist": "thigh", "calf_twist": "calf"}
LEAF = {"head": "neck_02", "ball": "foot", "thumb_03": "thumb_02"}
LEAF.update({f"{_f}_03": f"{_f}_02" for _f in FINGERS})


def direction(name):
    """the bone's direction in the pose: towards its child joint (the imported bones' tails do not follow the
    limbs); twist bones along their limb; end bones on from their parent"""
    B = arm.pose.bones
    side = name[-2:] if name[-2:] in ("_l", "_r") else ""
    base = name[:-2] if side else name
    for k, v in ALONG.items():
        if base.startswith(k):
            return direction(v + side)
    if base in CHILD:
        return (B[CHILD[base] + side].head - B[name].head).normalized()
    if base in LEAF:
        return (B[name].head - B[LEAF[base] + side].head).normalized()
    return (B[name].tail - B[name].head).normalized()


def palm_normal(side):
    """the side the fingers curl to: (index base - pinky base) x finger direction, signed to the palm"""
    B = arm.pose.bones
    i0, p0 = B[f"index_01_{side}"].head, B[f"pinky_01_{side}"].head
    d = direction(f"middle_01_{side}")
    n = (i0 - p0).cross(d).normalized()
    return n if side == "l" else -n


def turn(name, toward, deg, side):
    pb = arm.pose.bones[name]
    h = pb.head.copy()
    d = direction(name)
    if toward == "twist":
        axis = d
        if not any(name.startswith(s) for s in TWIST_SIGNED) and side == "r":
            deg = -deg
        elif any(name.startswith(s) for s in TWIST_SIGNED) and side == "r":
            return                                   # (spine, neck: applied once)
    else:
        if toward == "palm":
            v = palm_normal(side)
        elif toward == "flex":                       # elbow: the forearm towards the front of the upper arm
            v = flip(FRONT, side)
        elif toward == "knee":
            v = Vector(BACK)
        else:
            v = flip(toward, side)
        axis = d.cross(v)
        if axis.length < 1e-6:
            return
        axis.normalize()
    R = Matrix.Translation(h) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-h)
    pb.matrix = R @ pb.matrix
    bpy.context.view_layer.update()


def pose(name):
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()
    done = set()
    for side in ("l", "r"):
        for bone, toward, deg in POSES[name]:
            n = mirror(bone, side)
            if n in done:                            # (unsided bones once)
                continue
            if not bone.endswith("_L"):
                done.add(n)
            turn(n, toward, deg, side)


def pairs(Q):
    t = BVHTree.FromPolygons([tuple(q) for q in Q], skin_faces)
    return {(i, j) for i, j in t.overlap(t) if i < j and not set(skin_faces[i]) & set(skin_faces[j])}


def areas(Q):
    out = np.zeros(len(skin_faces))
    for k, f in enumerate(skin_faces):
        p = Q[f]
        s = np.zeros(3)
        for i in range(1, len(f) - 1):
            s += np.cross(p[i] - p[0], p[i + 1] - p[0])
        out[k] = 0.5 * np.linalg.norm(s)
    return out


def render(out, focus=None):
    """front and side (workbench, studio light, cavity): the whole posed body, or (focus: bone, size m, azimuths)
    close around that bone's posed head"""
    import imgutil as iu
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.8, 0.66, 0.56)
    sc.display.shading.show_cavity = True
    sc.render.resolution_x, sc.render.resolution_y = 500, 700
    for o in bpy.data.objects:
        o.hide_render = o is not ob
    cam = bpy.data.objects.get("_pc") or bpy.data.objects.new("_pc", bpy.data.cameras.new("_pc"))
    if cam.name not in sc.collection.objects:
        sc.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = focus[1] if focus else 2.3
    sc.camera = cam
    imgs = []
    for az in (focus[2] if focus else (0, 90)):
        r = math.radians(az)
        t = arm.pose.bones[focus[0]].head.copy() if focus else Vector((0, 0, 0.95))
        cam.location = t + Vector((math.sin(r) * 4, -math.cos(r) * 4, 0))
        cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
        p = os.path.join(C.WORK, "renders", "_pc.png")
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        imgs.append(iu.load_rgba(p)[:, :, :3])
        os.remove(p)
    iu.save_rgb(os.path.join(C.WORK, "renders", out + ".png"), np.concatenate(imgs, 1))


if os.environ.get("POSE_DQS"):                       # (experiment: dual quaternion skinning)
    next(m for m in ob.modifiers if m.type == "ARMATURE").use_deform_preserve_volume = True
groups = {g.index: g.name for g in ob.vertex_groups}
W = {}
for v in me.vertices:
    if v.groups:
        g = max(v.groups, key=lambda g: g.weight)
        W[v.index] = groups[g.group]
P0 = evaluated()
rest = pairs(P0)
A0 = areas(P0)
joint_rest = {n: arm.pose.bones[n].head.copy() for n in arm.pose.bones.keys()}

for name in want:
    pose(name)
    Q = evaluated()
    X = pairs(Q) - rest
    where = {}
    for i, j in X:
        for f in (i, j):
            b = W.get(max(skin_faces[f], key=lambda v: np.linalg.norm(Q[v] - P0[v])), "?")
            where[b] = where.get(b, 0) + 1
    A = areas(Q)
    pinched = np.nonzero(A < AREA_MIN * A0)[0]
    pw = {}
    for f in pinched:
        b = W.get(skin_faces[f][0], "?")
        pw[b] = pw.get(b, 0) + 1
    coll = []
    for j in JOINTS:
        for side in ("l", "r") if j not in ("spine_03", "neck_01") else ("",):
            n = f"{j}_{side}" if side else j
            if n not in arm.pose.bones:
                continue
            c0, c1 = joint_rest[n], arm.pose.bones[n].head
            r0 = np.linalg.norm(P0 - np.array(c0), axis=1)
            near = np.nonzero(r0 < JOINT_R)[0]
            if len(near) < 5:
                continue
            r1 = np.linalg.norm(Q[near] - np.array(c1), axis=1)
            ratio = r1 / np.maximum(r0[near], 1e-4)
            coll.append((float(ratio.min()), n))
    coll.sort()
    print("POSE %-12s crossing pairs %4d %s | pinched faces %d %s | joint distance ratio min %s" % (
        name, len(X), dict(sorted(where.items(), key=lambda kv: -kv[1])[:6]), len(pinched),
        dict(sorted(pw.items(), key=lambda kv: -kv[1])[:4]),
        ", ".join("%s %.2f" % (n, r) for r, n in coll[:3])), flush=True)
    if render_name:
        render(f"{render_name}_{name}")
        if name in FOCUS:
            render(f"{render_name}_{name}_close", FOCUS[name])
