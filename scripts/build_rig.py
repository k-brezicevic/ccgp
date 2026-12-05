"""Rig on the UE5 Mannequin skeleton (SK_Mannequin) for the three outputs (run after build_uvs.py).

  blender -b --factory-startup -P scripts/build_rig.py
  env: RIG_DRY=1 (report only), RIG_PREVIEW=<dir> (save previews there, outputs untouched)

Needs ue5/SKM_Manny_Simple.FBX (exported from UE5: Content/Characters/Mannequins/Meshes, right-click > Asset Actions >
Export, FBX; Epic content, kept out of the repo). The skeleton is the Mannequin's: same 88 bones, names, hierarchy.
  positions    our joints (rig_joints.py): body/legs transferred from the Mannequin by landmarks, arms and hands
               from our own construction (arm tube, procedural hand)
  orientation  the Mannequin's bone orientation turned by the rotation that takes its bone direction to ours (hand,
               foot, fingers: a full frame, so palm / toe / nail directions follow too). Animations made for the
               Mannequin then pose our mesh like the Mannequin (UE applies them as bone rotations).
  weights      Blender's automatic (heat) weights from a helper armature whose bones run joint to joint (twist bones
               split their limb segment), made left/right symmetric, smoothed around the shoulders (see
               smooth_region), at most 8 bones per vertex
The male and the female use the same weights (shared topology), each with their own joint positions. base_shared
(male mesh + Body_Sex morph target) gets the male skeleton, whose joints follow Body_Sex (see body_sex_skeleton;
in UE the CCGPTools plugin's anim node, see unreal/README.md).
FBX: the armature object is named "root" (UE reads it as the root bone), no leaf bones, bone axes as imported.
"""
import collections
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402
import rig_joints as RJ  # noqa: E402

UE_FBX = os.path.join(C.ROOT, "ue5", "SKM_Manny_Simple.FBX")
MAX_INF = 8                  # bones per vertex
MIN_W = 0.005                # smaller weights dropped
SHOULDER_SMOOTH = (0.10, 0.16, 40)   # weights smoothed within these radii (m) of the shoulder joints (full inside the
                                     # first, fading out to the second), this many passes
ARM_BONES = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")
NON_DEFORM = ("ik_foot_root", "ik_foot_l", "ik_foot_r", "ik_hand_root", "ik_hand_gun", "ik_hand_l", "ik_hand_r",
              "interaction", "center_of_mass")
FINGERS = RJ.FINGERS
DRY = bool(os.environ.get("RIG_DRY"))
PREVIEW = os.environ.get("RIG_PREVIEW")


def mirror_name(n):
    return n[:-2] + "_r" if n.endswith("_l") else n[:-2] + "_l" if n.endswith("_r") else n


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(u, s):
    u = unit(u)
    s = np.asarray(s, float) - np.dot(s, u) * u
    s = unit(s)
    return np.column_stack([u, s, np.cross(u, s)])


def rot_between(a, b):
    """minimal rotation taking direction a to direction b"""
    q = Vector(unit(a)).rotation_difference(Vector(unit(b)))
    return np.array(q.to_matrix())


# ------------------------------------------------------------------ the Mannequin
if not os.path.isfile(UE_FBX):
    print("ERROR: %s not found (export SKM_Manny_Simple from UE5 as FBX, see the docstring)" % UE_FBX, flush=True)
    sys.exit(1)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=UE_FBX)
m_arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
m_me = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("LOD0")][0]
mw = m_me.matrix_world
Pm = np.array([mw @ v.co for v in m_me.data.vertices])
_gn = {g.index: g.name for g in m_me.vertex_groups}
_am = np.array([bool(v.groups) and _gn[max(v.groups, key=lambda g: g.weight).group].startswith(ARM_BONES)
                for v in m_me.data.vertices])
MB = RJ.Body(Pm, _am)
BONES = [b.name for b in m_arm.data.bones]
PARENT = {b.name: (b.parent.name if b.parent else None) for b in m_arm.data.bones}
Jm = {b.name: np.array(m_arm.matrix_world @ b.head_local) for b in m_arm.data.bones}
Rm = {}
for b in m_arm.data.bones:
    M3 = (m_arm.matrix_world @ b.matrix_local).to_3x3()
    Rm[b.name] = np.array(M3.normalized())
LENm = {b.name: b.length * m_arm.matrix_world.to_scale()[0] for b in m_arm.data.bones}
_, _, toe_m = RJ.foot_ends(MB)
LEG_PA = RJ.leg_params(MB, Jm["thigh_l"], Jm["calf_l"], Jm["foot_l"], Jm["ball_l"])
_S, _E, _W = Jm["upperarm_l"], Jm["lowerarm_l"], Jm["hand_l"]
ELBOW_F = np.linalg.norm(_E - _S) / (np.linalg.norm(_E - _S) + np.linalg.norm(_W - _E))


def seg_t(b, a, c, J):
    """fraction of b's head along a -> c (Mannequin)"""
    d = J[c] - J[a]
    return float(np.dot(J[b] - J[a], d) / np.dot(d, d))


TWIST = {}   # twist bone -> (segment start bone, segment end bone, fraction)
for side in "lr":
    for tw, a, c in (("upperarm_twist_01", "upperarm", "lowerarm"), ("upperarm_twist_02", "upperarm", "lowerarm"),
                     ("lowerarm_twist_01", "lowerarm", "hand"), ("lowerarm_twist_02", "lowerarm", "hand"),
                     ("thigh_twist_01", "thigh", "calf"), ("thigh_twist_02", "thigh", "calf"),
                     ("calf_twist_01", "calf", "foot"), ("calf_twist_02", "calf", "foot")):
        TWIST[f"{tw}_{side}"] = (f"{a}_{side}", f"{c}_{side}", seg_t(f"{tw}_{side}", f"{a}_{side}", f"{c}_{side}", Jm))


def hand_frame(J, side="l"):
    o = J[f"hand_{side}"]
    F = frame(J[f"middle_01_{side}"] - o, J[f"index_01_{side}"] - J[f"pinky_01_{side}"])
    return o, F, np.linalg.norm(J[f"middle_01_{side}"] - o)


# hand-local positions (Mannequin): metacarpal heads and the thumb base, in units of wrist -> middle knuckle
_ho, _hF, _hs = hand_frame(Jm)
HAND_LOCAL = {n: _hF.T @ (Jm[n] - _ho) / _hs for n in
              [f"{f}_metacarpal_l" for f in FINGERS] + ["thumb_01_l"]}
m_tips = {}
for f in FINGERS + ("thumb",):        # Mannequin fingertips: farthest vert of the finger's last bone from its head
    g = m_me.vertex_groups.get(f"{f}_03_l")
    ids = [v.index for v in m_me.data.vertices if any(x.group == g.index and x.weight > 0.5 for x in v.groups)]
    q = Pm[ids]
    m_tips[f] = q[np.argmax(np.linalg.norm(q - Jm[f"{f}_03_l"], axis=1))]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


# ------------------------------------------------------------------ our joints
def our_joints(P, att, sex):
    body = RJ.Body(P, att["arm"] > 0)
    J = {}
    for j in RJ.TORSO_JOINTS:
        J[j] = RJ.map_torso_joint(MB, body, Jm[j], use_arm=(j == "upperarm_l"))
    J["calf_l"], J["foot_l"], J["ball_l"], toe = RJ.place_leg(body, LEG_PA, J["thigh_l"])
    # knee pre-bend as on the Mannequin (5 deg, knee ~2 cm forward of the hip -> ankle line): UE's leg IK (Full Body
    # IK in the template's CR_Mannequin_FootIK) takes the bend direction from the rest pose, so a straight or
    # backward-bent knee folds the legs the wrong way in game
    h, w = J["thigh_l"], J["foot_l"] - J["thigh_l"]
    hm, wm = Jm["thigh_l"], Jm["foot_l"] - Jm["thigh_l"]
    t = np.dot(J["calf_l"] - h, w) / np.dot(w, w)
    tm = np.dot(Jm["calf_l"] - hm, wm) / np.dot(wm, wm)
    off_m = Jm["calf_l"] - (hm + tm * wm)
    J["calf_l"] = h + t * w + rot_between(wm, w) @ off_m * (np.linalg.norm(w) / np.linalg.norm(wm))
    A = RJ.our_hand(P, att, sex)
    J["hand_l"] = A["hand"]
    poly = RJ.arm_polyline(P, att, A["hand"], J["upperarm_l"])[::-1]
    J["lowerarm_l"] = RJ.polyline_at(poly, ELBOW_F)
    tips = {}
    for f in FINGERS:
        J[f"{f}_01_l"], J[f"{f}_02_l"], J[f"{f}_03_l"] = A[f]["mcp"], A[f]["pip"], A[f]["dip"]
        tips[f] = A[f]["tip"]
    J["thumb_02_l"], J["thumb_03_l"] = A["thumb"]["mcp"], A["thumb"]["ip"]
    tips["thumb"] = A["thumb"]["tip"]
    o, F, s = hand_frame(J)
    for n, q in HAND_LOCAL.items():
        J[n] = o + F @ (q * s)
    for tw, (a, c, t) in TWIST.items():
        if tw.endswith("_l"):
            J[tw] = J[a] + t * (J[c] - J[a])
    # right side: mirror
    for n in list(J):
        if n.endswith("_l"):
            J[mirror_name(n)] = J[n] * np.array([-1, 1, 1])
    for n in ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head"):
        J[n][0] = 0.0
    for s_ in "lr":
        k = -1 if s_ == "r" else 1
        J[f"ik_foot_{s_}"] = J[f"foot_{s_}"]
        J[f"ik_hand_{s_}"] = J[f"hand_{s_}"]
    J["ik_hand_gun"] = J["hand_r"]
    for n in ("ik_foot_root", "ik_hand_root", "interaction", "center_of_mass"):
        J[n] = Jm[n]
    tips_all = {}
    for f, p in tips.items():
        tips_all[f + "_l"] = p
        tips_all[f + "_r"] = p * np.array([-1, 1, 1])
    toe_all = {"l": toe, "r": toe * np.array([-1, 1, 1])}
    return J, tips_all, toe_all, body


def orientations(J, tips, toe):
    """rest rotation (world, 3x3) of every bone: the Mannequin's turned onto our joints"""
    Q = {}
    for n in BONES:
        Q[n] = np.eye(3)
    chain = {"spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "spine_04", "spine_04": "spine_05",
             "spine_05": "neck_01", "neck_01": "neck_02", "neck_02": "head"}
    for s in "lr":
        chain.update({f"clavicle_{s}": f"upperarm_{s}", f"upperarm_{s}": f"lowerarm_{s}",
                      f"lowerarm_{s}": f"hand_{s}", f"thigh_{s}": f"calf_{s}", f"calf_{s}": f"foot_{s}"})
    for a, c in chain.items():
        Q[a] = rot_between(Jm[c] - Jm[a], J[c] - J[a])
    for s in "lr":
        X = np.array([1.0 if s == "l" else -1.0, 0, 0])
        tm = toe_m * (np.array([-1, 1, 1]) if s == "r" else 1)
        Q[f"foot_{s}"] = frame(J[f"ball_{s}"] - J[f"foot_{s}"], X) @ frame(Jm[f"ball_{s}"] - Jm[f"foot_{s}"], X).T
        Q[f"ball_{s}"] = frame(toe[s] - J[f"ball_{s}"], X) @ frame(tm - Jm[f"ball_{s}"], X).T
        across_o = J[f"index_01_{s}"] - J[f"pinky_01_{s}"]
        across_m = Jm[f"index_01_{s}"] - Jm[f"pinky_01_{s}"]
        Q[f"hand_{s}"] = frame(J[f"middle_01_{s}"] - J[f"hand_{s}"], across_o) @ \
            frame(Jm[f"middle_01_{s}"] - Jm[f"hand_{s}"], across_m).T
        for f in FINGERS + ("thumb",):
            seq = ([f"{f}_metacarpal_{s}"] if f != "thumb" else []) + [f"{f}_01_{s}", f"{f}_02_{s}", f"{f}_03_{s}"]
            if f == "thumb":
                seq = [f"thumb_01_{s}", f"thumb_02_{s}", f"thumb_03_{s}"]
            tip_m = m_tips[f] * (np.array([-1, 1, 1]) if s == "r" else 1)
            for k, n in enumerate(seq):
                if k + 1 < len(seq):
                    do, dm = J[seq[k + 1]] - J[n], Jm[seq[k + 1]] - Jm[n]
                else:
                    do, dm = tips[f"{f}_{s}"] - J[n], tip_m - Jm[n]
                Q[n] = frame(do, across_o) @ frame(dm, across_m).T
        for tw, (a, c, t) in TWIST.items():
            if tw.endswith("_" + s):
                Q[tw] = Q[a]
        Q[f"ik_foot_{s}"] = Q[f"foot_{s}"]
        Q[f"ik_hand_{s}"] = Q[f"hand_{s}"]
    Q["ik_hand_gun"] = Q["hand_r"]
    return {n: Q[n] @ Rm[n] for n in BONES}, Q


def build_armature(J, R, name="root"):
    ad = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.ops.object.mode_set(mode="EDIT")
    for n in BONES:
        eb = ad.edit_bones.new(n)
        eb.head = (0, 0, 0)
        eb.tail = (0, max(LENm[n], 0.01), 0)
        M4 = Matrix(R[n].tolist()).to_4x4()
        M4.translation = Vector(J[n])
        eb.matrix = M4
        eb.use_deform = n not in NON_DEFORM
    for n in BONES:
        if PARENT[n]:
            ad.edit_bones[n].parent = ad.edit_bones[PARENT[n]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def weight_segments(J, tips, toe, body):
    """helper bones (head, tail) for the heat weights"""
    S = {}
    S["pelvis"] = (np.array([0, J["pelvis"][1], body.crotch + 0.02]), J["spine_01"])
    for a, c in (("spine_01", "spine_02"), ("spine_02", "spine_03"), ("spine_03", "spine_04"),
                 ("spine_04", "spine_05"), ("spine_05", "neck_01"), ("neck_01", "neck_02"), ("neck_02", "head")):
        S[a] = (J[a], J[c])
    S["head"] = (J["head"], np.array([0, J["head"][1], body.H]))
    for s in "lr":
        g = lambda n: J[f"{n}_{s}"]
        S[f"clavicle_{s}"] = (g("clavicle"), g("upperarm"))
        for seq in (("upperarm", "upperarm_twist_01", "upperarm_twist_02", "lowerarm"),
                    ("lowerarm", "lowerarm_twist_02", "lowerarm_twist_01", "hand"),
                    ("thigh", "thigh_twist_01", "thigh_twist_02", "calf"),
                    ("calf", "calf_twist_02", "calf_twist_01", "foot")):
            for a, c in zip(seq[:-1], seq[1:]):
                S[f"{a}_{s}"] = (g(a), g(c))
        S[f"foot_{s}"] = (g("foot"), g("ball"))
        S[f"ball_{s}"] = (g("ball"), toe[s])
        S[f"hand_{s}"] = (g("hand"), np.mean([g(f"{f}_metacarpal") for f in FINGERS], axis=0))
        for f in FINGERS + ("thumb",):
            seq = ([f"{f}_metacarpal"] if f != "thumb" else []) + [f"{f}_01", f"{f}_02", f"{f}_03"]
            for k, n in enumerate(seq):
                S[f"{n}_{s}"] = (g(n), g(seq[k + 1]) if k + 1 < len(seq) else tips[f"{f}_{s}"])
    return S


def heat_weights(P, faces, S):
    """Blender automatic weights from helper bones -> {bone: (vertex ids, weights)}"""
    me = bpy.data.meshes.new("_wmesh")
    me.from_pydata(P.tolist(), [], faces)
    mo = bpy.data.objects.new("_wmesh", me)
    bpy.context.scene.collection.objects.link(mo)
    ad = bpy.data.armatures.new("_warm")
    ao = bpy.data.objects.new("_warm", ad)
    bpy.context.scene.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    for o in bpy.context.scene.objects:
        o.select_set(o is ao)
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (h, t) in S.items():
        eb = ad.edit_bones.new(n)
        eb.head, eb.tail = Vector(h), Vector(t)
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in bpy.context.scene.objects:
        o.select_set(o in (ao, mo))
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    W = collections.defaultdict(dict)
    names = {g.index: g.name for g in mo.vertex_groups}
    for v in me.vertices:
        for g in v.groups:
            if g.weight > 0:
                W[v.index][names[g.group]] = g.weight
    unweighted = sum(1 for i in range(len(P)) if not W[i])
    bpy.data.objects.remove(mo); bpy.data.meshes.remove(me)
    bpy.data.objects.remove(ao); bpy.data.armatures.remove(ad)
    return W, unweighted


def clean_weights(W, P):
    """symmetric (left from right by the vertex mirror), <= MAX_INF bones, >= MIN_W, normalised"""
    n = len(P)
    kd = KDTree(n)
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    VM = [kd.find((-p[0], p[1], p[2]))[1] for p in P]
    out = []
    for i in range(n):
        if P[i, 0] > 1e-5:
            w = dict(W[i])
        elif P[i, 0] < -1e-5:
            w = {mirror_name(b): x for b, x in W[VM[i]].items()}
        else:
            w = collections.defaultdict(float)
            for b, x in W[i].items():
                w[b] += 0.5 * x
                w[mirror_name(b)] += 0.5 * x
        top = sorted(w.items(), key=lambda kv: -kv[1])[:MAX_INF]
        top = [(b, x) for b, x in top if x >= MIN_W]
        s = sum(x for _, x in top)
        out.append({b: x / s for b, x in top})
    return out


def smooth_region(WT, P, faces, centres, r_in, r_out, repeat, factor=0.5):
    """the weights of vertices near the centres averaged with their mesh neighbours' (repeat passes; full within r_in,
    fading out to r_out, the others fixed), then <= MAX_INF bones, >= MIN_W, normalised. Heat weights leave the shoulder with a hard border
    between arm and torso (the twist bone reaches the torso side under the armpit), which pinches and folds in
    raised / forward arm poses (scripts/pose_check.py)."""
    n = len(P)
    bones = sorted({b for w in WT for b in w})
    col = {b: k for k, b in enumerate(bones)}
    Wm = np.zeros((n, len(bones)))
    for i, w in enumerate(WT):
        for b, x in w.items():
            Wm[i, col[b]] = x
    E = {tuple(sorted((f[k], f[(k + 1) % len(f)]))) for f in faces for k in range(len(f))}
    E = np.array(sorted(E))
    deg = np.bincount(E.ravel(), minlength=n)[:, None].astype(float)
    d = np.min([np.linalg.norm(P - c, axis=1) for c in centres], axis=0)
    t = np.clip((r_out - d) / (r_out - r_in), 0, 1)
    f = (factor * t * t * (3 - 2 * t))[:, None] * (deg > 0)
    mask = f > 0
    for _ in range(repeat):
        S = np.zeros_like(Wm)
        np.add.at(S, E[:, 0], Wm[E[:, 1]])
        np.add.at(S, E[:, 1], Wm[E[:, 0]])
        Wm = (1 - f) * Wm + f * S / np.maximum(deg, 1)
    out = []
    for i in range(n):
        if not mask[i, 0]:
            out.append(WT[i])
            continue
        top = sorted(((bones[k], Wm[i, k]) for k in np.nonzero(Wm[i])[0]), key=lambda kv: -kv[1])[:MAX_INF]
        top = [(b, x) for b, x in top if x >= MIN_W]
        s = sum(x for _, x in top)
        out.append({b: float(x / s) for b, x in top})
    return out, int(mask.sum())


# ------------------------------------------------------------------ build
def load_mesh(blend, obj):
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, blend + ".blend")) as (src, dst):
        dst.objects = [obj]
    ob = dst.objects[0]
    me = ob.data
    P = np.array([v.co for v in me.vertices])
    att = {a: np.array([d.value for d in me.attributes[a].data]) for a in ("hand_id", "arm", "arm_ring", "arm_cap")}
    faces = [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(ob)
    return P, att, faces


rigs = {}
for sex in ("male", "female"):
    P, att, faces = load_mesh(f"{sex}_base", f"{sex}_base")
    J, tips, toe, body = our_joints(P, att, sex)
    R, Q = orientations(J, tips, toe)
    rigs[sex] = dict(P=P, att=att, faces=faces, J=J, R=R, Q=Q, tips=tips, toe=toe, body=body)
    ang = {n: math.degrees(math.acos(min(1.0, (np.trace(Q[n]) - 1) / 2))) for n in Q}
    big = sorted(ang.items(), key=lambda kv: -kv[1])[:6]
    print("%s: H %.3f, crotch %.3f, armpit %.3f | largest bone turns vs Mannequin: %s" %
          (sex, body.H, body.crotch, body.apex[0], ", ".join("%s %.0f" % kv for kv in big)), flush=True)
    for n in ("pelvis", "spine_05", "head", "upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l",
              "ball_l", "middle_01_l", "thumb_02_l"):
        print("   %-12s %s cm" % (n, np.round(J[n] * 100, 1)), flush=True)

m = rigs["male"]
S = weight_segments(m["J"], m["tips"], m["toe"], m["body"])
W, unweighted = heat_weights(m["P"], m["faces"], S)
print("heat weights: %d bones, %d verts without weights" % (len({b for w in W.values() for b in w}), unweighted),
      flush=True)
WT = clean_weights(W, m["P"])
WT, nsm = smooth_region(WT, m["P"], m["faces"], [m["J"]["upperarm_l"], m["J"]["upperarm_r"]], *SHOULDER_SMOOTH)
print("weights: smoothed at the shoulders (%d verts)" % nsm, flush=True)
ninf = collections.Counter(len(w) for w in WT)
print("weights: influences per vertex %s" % dict(sorted(ninf.items())), flush=True)
json.dump({"joints": {s: {n: v.tolist() for n, v in rigs[s]["J"].items()} for s in rigs}},
          open(os.path.join(C.WORK, "rig_joints.json"), "w"), indent=1)
if DRY:
    sys.exit(0)


def attach(blend, obj_name, sex, out_dir):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    for o in list(bpy.data.objects):
        if o.type == "ARMATURE":
            bpy.data.objects.remove(o)
    ob = bpy.data.objects[obj_name]
    for md in list(ob.modifiers):
        if md.type == "ARMATURE":
            ob.modifiers.remove(md)
    ob.vertex_groups.clear()
    r = rigs[sex]
    arm = build_armature(r["J"], r["R"])
    groups = {n: ob.vertex_groups.new(name=n) for n in BONES if n not in NON_DEFORM}
    by_bone = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, w in enumerate(WT):
        for b, x in w.items():
            by_bone[b][round(x, 6)].append(i)
    for b, d in by_bone.items():
        for x, ids in d.items():
            groups[b].add(ids, x, "REPLACE")
    ob.parent = arm
    md = ob.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    arm.show_in_front = True
    if ob.data.shape_keys:
        body_sex_skeleton(ob, arm)
    path = os.path.join(out_dir, blend + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    export_ue_fbx(ob, arm, os.path.join(out_dir, blend + ".fbx"))
    print("saved %s.blend/.fbx" % os.path.join(out_dir, blend), flush=True)


def body_sex_skeleton(ob, arm):
    """The skeleton follows the Body_Sex slider (base_shared). Each joint moves from the male to the female position
    (rotations stay the male's), in Blender as a pose-bone translation driven by the shape key. Skinning a rest-pose
    translation is linear in the
    slider, so the morph target is made joint-compensated: female shape minus what the moved joints already give
    (sum of weight x joint offset); moved joints + morph = the female mesh exactly, at every slider value.
    In UE the CCGP Body Sex anim node (unreal/CCGPTools) moves the joints, with offsets computed there from the
    SKM_CCGP_Base and SKM_CCGP_Female reference skeletons."""
    Pm_, Pf = rigs["male"]["P"], rigs["female"]["P"]
    kb = ob.data.shape_keys.key_blocks["Body_Sex"]
    kb.value = 0.0
    basis = np.array([v.co for v in ob.data.vertices])
    assert len(basis) == len(Pm_) and np.abs(basis - Pm_).max() < 1e-6, "base_shared is not the male mesh"
    Jm_, Jf = rigs["male"]["J"], rigs["female"]["J"]
    off = {n: Jf[n] - Jm_[n] for n in BONES}
    skin = np.zeros_like(Pm_)
    for i, w in enumerate(WT):
        for b, x in w.items():
            skin[i] += x * off[b]
    kb.data.foreach_set("co", (Pf - skin).ravel())
    loc = {}
    for b in arm.data.bones:
        d = off[b.name] - (off[b.parent.name] if b.parent else 0.0)
        loc[b.name] = np.array(b.matrix_local.to_3x3().transposed()) @ d
    body_sex_drivers(ob, arm, loc)
    big = sorted(((np.linalg.norm(off[n]) * 100, n) for n in BONES), reverse=True)[:4]
    print("Body_Sex skeleton: joints move up to %s cm; morph |delta| max %.1f cm (was %.1f)" %
          (", ".join("%s %.1f" % (n, d) for d, n in big), np.linalg.norm(Pf - skin - Pm_, axis=1).max() * 100,
           np.linalg.norm(Pf - Pm_, axis=1).max() * 100), flush=True)


def body_sex_drivers(ob, arm, loc):
    key = ob.data.shape_keys
    for pb in arm.pose.bones:
        pb.driver_remove("location")
        v = loc[pb.name]
        if np.abs(v).max() < 1e-7:
            continue
        for k in range(3):
            fc = pb.driver_add("location", k)
            dr = fc.driver
            dr.type = "SCRIPTED"
            var = dr.variables.new()
            var.name = "s"
            var.targets[0].id_type = "KEY"
            var.targets[0].id = key
            var.targets[0].data_path = 'key_blocks["Body_Sex"].value'
            dr.expression = "s * %.7f" % v[k]


out_dir = PREVIEW or C.OUTPUT
attach("male_base", "male_base", "male", out_dir)
attach("female_base", "female_base", "female", out_dir)
attach("base_shared", "base", "male", out_dir)
