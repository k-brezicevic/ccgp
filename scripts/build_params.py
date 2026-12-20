"""Body parameters for base_shared (after the expressions, before the textures): morph targets made procedurally on
the male mesh, added like Body_Sex.

  blender -b --factory-startup -P scripts/build_params.py
  env: PARAMS_PREVIEW=<name> (no save: renders work/renders/<name>_params.png, each key at its ends, male and female;
       PARAMS_FOCUS=<z m>,<size m>: framing, default 0.98,2.0)

  Body_Height  -1..1  shorter / taller (about -8% / +8% stature). The limb, spine and neck bones lengthen (hands and
                      feet a little, the head not at all), the feet stay on the ground. The joints move with the
                      slider like Body_Sex's (Blender: pose-bone drivers; UE: the CCGP Body Joints anim node, offsets
                      from output/ccgp_joint_offsets.json); the morph target is joint-compensated the same way.
  Body_Heavy   0..1   more body fat: belly and waist most, then hips, buttocks, thighs, chest, upper arms, neck and
                      under the chin; hands, feet and the face unchanged (from 2.5 cm below the mouth up)
  Body_Thin    0..1   less body fat, the same places, about 40% of Body_Heavy and never more than 2 cm
  Body_Muscle  0..1   larger muscles: shoulders, chest, back, arms, buttocks, thighs, calves; the waist a little
                      narrower

The fat and muscle keys push the skin along its normal, by an amount per bone (from the skin weights) and facing
(e.g. the belly's front). Each push is limited to 40% of the free space in front of the skin (in the male and in
the female shape), so it does not run into the body across a gap (inner thighs, armpits, arm against the torso);
then the field is smoothed. They are computed on the male; with Body_Sex they act on the female the same way.
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

PREVIEW = os.environ.get("PARAMS_PREVIEW")
KEYS = ("Body_Height", "Body_Heavy", "Body_Thin", "Body_Muscle")
OFFSETS_JSON = os.path.join(C.OUTPUT, "ccgp_joint_offsets.json")

# Body_Height at +1: per bone (scale along the bone, across it); twist bones take their limb's
HEIGHT = {"pelvis": (1.05, 1), "spine": (1.07, 1), "neck": (1.06, 1), "head": (1, 1), "clavicle": (1, 1),
          "upperarm": (1.09, 1), "lowerarm": (1.09, 1), "hand": (1.04, 1.04), "fingers": (1.04, 1.04),
          "thigh": (1.12, 1), "calf": (1.12, 1), "foot": (1.03, 1), "ball": (1.03, 1)}
# non-deforming bones: follow this bone (IK targets with the hands and feet)
FOLLOW = {"ik_foot_l": "foot_l", "ik_foot_r": "foot_r", "ik_hand_gun": "hand_r", "ik_hand_l": "hand_l",
          "ik_hand_r": "hand_r"}
CLEAR = 0.4          # a push at most this fraction of the free space along the normal
SMOOTH = (12, 4)     # smoothing passes: amount field, final deltas
THIN = (0.4, 2.0)    # Body_Thin: fraction of Body_Heavy, cap (cm)
MUSCLE_GAIN = 1.6    # Body_Muscle: all its amounts scaled

FRONT, BACK, UP, DOWN = np.array((0, -1, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), np.array((0, 0, -1))
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def group(b):
    """the bone's family name: spine_03 -> spine, upperarm_twist_01_l -> upperarm, index_02_r -> fingers"""
    n = b[:-2] if b[-2:] in ("_l", "_r") else b
    for f in FINGERS:
        if n.startswith(f):
            return "fingers"
    return n.split("_")[0]


# ------------------------------------------------------------------ mesh
def sync_body_sex(ob):
    """Body_Sex set so that base_shared at Body_Sex 1 is female_base exactly, every vertex: her position minus what
    the moved joints already give (sum of weight x joint offset, work/rig_joints.json), as the rig makes it. The head
    steps each move their own vertices in Body_Sex; this catches what they leave off (the mouth's new vertices took
    one mean offset: up to 1.7 mm; the armpits' key still came from the weights before the shoulder smoothing: up to
    8 mm)"""
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, "female_base.blend")) as (src, dst):
        dst.objects = ["female_base"]
    fo = dst.objects[0]
    fme = fo.data
    Pf = np.zeros(len(fme.vertices) * 3)
    fme.vertices.foreach_get("co", Pf)
    Pf = Pf.reshape(-1, 3)
    bpy.data.objects.remove(fo)
    bpy.data.meshes.remove(fme)
    me = ob.data
    assert len(Pf) == len(me.vertices), "female_base and base_shared differ in vertex count"
    J = json.load(open(os.path.join(C.WORK, "rig_joints.json")))["joints"]
    off = {b: np.array(J["female"][b]) - np.array(J["male"][b]) for b in J["male"]}
    names = {g.index: g.name for g in ob.vertex_groups}
    skin = np.zeros_like(Pf)
    for v in me.vertices:
        for g in v.groups:
            skin[v.index] += g.weight * off[names[g.group]]
    kb = me.shape_keys.key_blocks["Body_Sex"]
    K = np.zeros(len(Pf) * 3)
    kb.data.foreach_get("co", K)
    new = Pf - skin
    d = np.linalg.norm(new - K.reshape(-1, 3), axis=1) * 1000
    kb.data.foreach_set("co", new.ravel())
    print("Body_Sex synced to female_base: %d vertices moved (> 0.01 mm), up to %.2f mm" % ((d > 0.01).sum(), d.max()),
          flush=True)


def load():
    ob = bpy.data.objects["base"]
    arm = ob.parent
    me = ob.data
    kb = me.shape_keys.key_blocks
    P = np.zeros(len(me.vertices) * 3)
    kb["Basis"].data.foreach_get("co", P)
    P = P.reshape(-1, 3)
    F = np.zeros(len(me.vertices) * 3)
    kb["Body_Sex"].data.foreach_get("co", F)
    F = F.reshape(-1, 3)
    names = {g.index: g.name for g in ob.vertex_groups}
    W = [{names[g.group]: g.weight for g in v.groups if g.weight > 0} for v in me.vertices]
    mats = [m.name for m in me.materials]
    skin_faces = [list(p.vertices) for p in me.polygons if mats[p.material_index] in ("Head", "Body")]
    skin = np.zeros(len(P), bool)
    for f in skin_faces:
        skin[f] = True
    mouth = {v for p in me.polygons if mats[p.material_index] == "Mouth" for v in p.vertices}
    head = {v for p in me.polygons if mats[p.material_index] == "Head" for v in p.vertices}
    cut = np.array(sorted(head & mouth))
    return ob, arm, P, F, W, skin_faces, skin, P[cut].mean(0), np.abs(P[cut, 0]).max()


def normals(P, faces):
    N = np.zeros_like(P)
    for f in faces:
        p = P[f]
        n = np.zeros(3)
        for i in range(1, len(f) - 1):
            n += np.cross(p[i] - p[0], p[i + 1] - p[0])
        N[f] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def edges(faces, n):
    E = {tuple(sorted((f[k], f[(k + 1) % len(f)]))) for f in faces for k in range(len(f))}
    E = np.array(sorted(E))
    return E, np.bincount(E.ravel(), minlength=n)[:, None].astype(float)


def smooth(X, E, deg, passes, mask, factor=0.5):
    """Laplacian smoothing of a per-vertex field (only mask vertices change)"""
    X = X.reshape(len(X), -1).astype(float)
    m = (mask[:, None] & (deg > 0))
    for _ in range(passes):
        S = np.zeros_like(X)
        np.add.at(S, E[:, 0], X[E[:, 1]])
        np.add.at(S, E[:, 1], X[E[:, 0]])
        X = np.where(m, (1 - factor) * X + factor * S / np.maximum(deg, 1), X)
    return X


def clearance(P, N, faces, skin, sign):
    """free distance from each skin vertex along sign x normal to the skin (m; 1 if none within 30 cm)"""
    t = BVHTree.FromPolygons([tuple(p) for p in P], faces)
    out = np.ones(len(P))
    for i in np.nonzero(skin)[0]:
        d = Vector(N[i] * sign)
        hit = t.ray_cast(Vector(P[i]) + d * 1e-4, d, 0.3)
        if hit[0] is not None:
            out[i] = hit[3]
    return out


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ Body_Height
def bone_axis(arm, name, H):
    """the bone's direction: to its child joint (the imported tails do not follow the limbs), twist bones along
    their limb, end bones on from their parent"""
    side = name[-2:] if name[-2:] in ("_l", "_r") else ""
    base = name[:-2] if side else name
    child = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "spine_04",
             "spine_04": "spine_05", "spine_05": "neck_01", "neck_01": "neck_02", "neck_02": "head",
             "clavicle": "upperarm", "upperarm": "lowerarm", "lowerarm": "hand", "hand": "middle_metacarpal",
             "thigh": "calf", "calf": "foot", "foot": "ball", "thumb_01": "thumb_02", "thumb_02": "thumb_03"}
    for f in FINGERS[1:]:
        child.update({f"{f}_metacarpal": f"{f}_01", f"{f}_01": f"{f}_02", f"{f}_02": f"{f}_03"})
    leaf = {"head": "neck_02", "ball": "foot", "thumb_03": "thumb_02"}
    leaf.update({f"{f}_03": f"{f}_02" for f in FINGERS[1:]})
    for k in ("upperarm", "lowerarm", "thigh", "calf"):
        if base.startswith(k + "_twist"):
            return bone_axis(arm, k + side, H)
    if base in child:
        d = H[child[base] + side] - H[name]
    elif base in leaf:
        d = H[name] - H[leaf[base] + side]
    else:
        b = arm.data.bones[name]
        d = np.array(b.tail_local) - np.array(b.head_local)
    return d / np.linalg.norm(d)


def height(arm, P, W):
    """(morph delta, joint offsets): the bones' segments scaled (HEIGHT), the feet kept on the ground"""
    bones = arm.data.bones
    H = {b.name: np.array(b.head_local) for b in bones}
    A = {}                                   # bone -> (new head, 3x3)

    def affine(b, lift):
        p = b.parent
        if p is None:
            h = H[b.name] + (lift if b.name == "pelvis" else 0)
        else:
            ph, pR = A[p.name]
            h = ph + pR @ (H[b.name] - H[p.name])
        g = group(b.name)
        if g in HEIGHT and b.name not in FOLLOW:
            sl, sw = HEIGHT[g]
            a = bone_axis(arm, b.name, H)
            R = sw * np.eye(3) + (sl - sw) * np.outer(a, a)
        else:
            R = np.eye(3)
        A[b.name] = (h, R)
        for c in b.children:
            affine(c, lift)

    for lift in (np.zeros(3), None):
        if lift is None:                     # second pass: lift the pelvis by what the foot dropped
            lift = np.array((0, 0, H["foot_l"][2] - A["foot_l"][0][2]))
        A.clear()
        for b in bones:
            if b.parent is None:
                affine(b, lift)
    for n, src in FOLLOW.items():
        A[n] = (H[n] + A[src][0] - H[src], np.eye(3))
    off = {n: A[n][0] - H[n] for n in H}
    T = np.zeros_like(P)
    skin_off = np.zeros_like(P)
    for i, w in enumerate(W):
        for b, x in w.items():
            h, R = A[b]
            T[i] += x * (h + R @ (P[i] - H[b]))
            skin_off[i] += x * off[b]
    print("Body_Height: stature %+.1f cm, pelvis %+.1f cm, hand %+.1f cm" % (
        (T[:, 2].max() - P[:, 2].max()) * 100, off["pelvis"][2] * 100, off["hand_l"][2] * 100), flush=True)
    return T - P - skin_off, off


# ------------------------------------------------------------------ fat, muscle
def facing(N, d):
    return np.maximum(0, N @ d)


def push_amount(kind, P, N, W, H, mouth, mouth_w):
    """the push per vertex (cm, before clearance and smoothing)"""
    n = len(P)
    side = np.where(P[:, 0] >= 0, 1.0, -1.0)
    out_ = np.stack([side, np.zeros(n), np.zeros(n)], 1)       # away from the midline
    lateral = np.abs(N[:, 0])
    m = np.zeros(n)
    for i, w in enumerate(W):
        nf, nb, nu, nd, nl = facing(N[i], FRONT), facing(N[i], BACK), facing(N[i], UP), facing(N[i], DOWN), lateral[i]
        a = 0.0
        for b, x in w.items():
            g = group(b)
            if kind == "fat":
                if b in ("spine_01", "spine_02"):
                    v = 5.0 * (0.35 + 0.65 * nf + 0.25 * nl)
                elif b == "spine_03":
                    v = 3.5 * (0.4 + 0.6 * nf + 0.2 * nl)
                elif b == "spine_04":
                    v = 2.4 * (0.5 + 0.5 * nf)
                elif b == "spine_05":
                    v = 1.4
                elif g == "pelvis":
                    v = 3.8 * (0.6 + 0.4 * nb + 0.2 * nl)
                elif g == "thigh":
                    v = 2.0 if "twist_02" in b else 3.2
                elif g == "calf":
                    v = 1.1
                elif g == "upperarm":
                    v = 1.9 * (0.6 + 0.4 * nb + 0.3 * nd)
                elif g == "lowerarm":
                    v = 0.7
                elif g == "clavicle":
                    v = 1.2
                elif g == "neck":
                    v = 1.8 * (0.25 + 0.6 * nf + 0.5 * nd)
                elif g == "head":
                    v = 1.6 * (0.3 + 0.7 * nd)       # under the chin (the cut-off below keeps it there)
                else:
                    v = 0.0
            else:
                if b in ("spine_04", "spine_05"):
                    v = 1.8 * nf + 1.3 * nb + 0.6 * nl
                elif b == "spine_03":
                    v = 0.8 * nf + 1.1 * nb + 0.5 * nl
                elif b in ("spine_01", "spine_02"):
                    v = 0.4 * nf - 0.7 * nl
                elif g == "neck":
                    v = 1.1 * (nb + 0.5 * nl) * (1 - nf)
                elif g == "clavicle":
                    v = 1.5 * (0.5 + 0.5 * nu)
                elif g == "upperarm":
                    v = 1.6 if "twist_02" not in b else 1.3
                elif g == "lowerarm":
                    v = 0.9
                elif g == "pelvis":
                    v = 1.2 * nb
                elif g == "thigh":
                    v = 1.8 if "twist_02" not in b else 1.4
                elif g == "calf":
                    v = 1.3 * (0.5 + 0.5 * nb)
                elif g in ("hand", "fingers"):
                    v = 0.15
                else:
                    v = 0.0
            if kind == "muscle":
                v *= MUSCLE_GAIN
            a += x * v
        m[i] = a
    # less over the joints' creases (knees, elbows, wrists, ankles)
    for j in ("lowerarm", "calf", "hand", "foot"):
        for s in "lr":
            d = np.linalg.norm(P - H[f"{j}_{s}"], axis=1)
            m *= 0.35 + 0.65 * smoothstep(0.03, 0.09, d)
    # nothing at the lips
    m *= smoothstep(0.02, 0.035, np.linalg.norm((P - mouth) * (1, 1, 1.6), axis=1))
    return m


def surface_key(kind, P, F, N, NF, W, H, faces, skin, E, deg, mouth, mouth_w, clear):
    """skin pushed along the normal: cm field -> m deltas"""
    m = push_amount(kind, P, N, W, H, mouth, mouth_w) / 100
    m[~skin] = 0
    m = smooth(m, E, deg, SMOOTH[0], skin)[:, 0]
    lim = np.where(m >= 0, clear[1], clear[-1]) * CLEAR
    m = np.sign(m) * np.minimum(np.abs(m), lim)
    m = smooth(m, E, deg, 3, skin)[:, 0]
    m *= smoothstep(mouth[2] - 0.025, mouth[2] - 0.045, P[:, 2])    # nothing above the chin's underside
    D = m[:, None] * N
    D = smooth(D, E, deg, SMOOTH[1], skin)
    D[~skin] = 0
    return D


def untangle(D, cases, shapes, faces, E, deg, skin, passes=30):
    """cases: (keys used together, extra delta); wherever a case's skin (in any of the shapes) crosses itself and
    wasn't crossing before, the pushes of its keys are damped around those faces (two rings, smoothly) until no case
    has new crossings. Keys used alone come first in cases, so each stays as strong as it can on its own."""
    base = [crossings(Q, faces) for Q in shapes]
    for it in range(passes):
        bad = 0
        for keys, extra in cases:
            hit = set()
            for Q, b in zip(shapes, base):
                for pr in crossings(Q + sum(D[k] for k in keys) + extra, faces) - b:
                    for i in pr:
                        hit.update(faces[i])
            if not hit:
                continue
            bad += 1
            f = np.zeros(len(skin))
            f[list(hit)] = 1
            f = smooth(f, E, deg, 3, skin)[:, 0]
            for k in keys:
                D[k] = D[k] * (1 - 0.5 * np.minimum(1, 3 * f))[:, None]
        if not bad:
            break
    print("untangle: %d passes%s" % (it + 1, ", %d cases still crossing" % bad if bad else ""), flush=True)


# ------------------------------------------------------------------ write
def drivers(ob, arm, offsets):
    """pose-bone location drivers: sum over the keys of value x local offset; arm["ccgp_joint_offsets"] keeps the
    offsets per key (Body_Sex's read from its drivers on the first run)"""
    store = json.loads(arm.get("ccgp_joint_offsets", "{}"))
    if "Body_Sex" not in store:
        sex = {}
        for fc in (arm.animation_data.drivers if arm.animation_data else []):
            if fc.data_path.endswith(".location") and fc.driver.expression.startswith("s * "):
                b = fc.data_path.split('"')[1]
                sex.setdefault(b, [0.0, 0.0, 0.0])[fc.array_index] = float(fc.driver.expression[4:])
        store["Body_Sex"] = sex
    store.update(offsets)
    arm["ccgp_joint_offsets"] = json.dumps(store)
    key = ob.data.shape_keys
    for pb in arm.pose.bones:
        pb.driver_remove("location")
        terms = [(k, store[k][pb.name]) for k in store if pb.name in store[k]]
        if not terms:
            continue
        for ax in range(3):
            if all(abs(c[ax]) < 1e-7 for _, c in terms):
                continue
            dr = pb.driver_add("location", ax).driver
            dr.type = "SCRIPTED"
            expr = []
            for k, (kname, c) in enumerate(terms):
                if abs(c[ax]) < 1e-7:
                    continue
                var = dr.variables.new()
                var.name = "v%d" % k
                var.targets[0].id_type = "KEY"
                var.targets[0].id = key
                var.targets[0].data_path = 'key_blocks["%s"].value' % kname
                expr.append("v%d * %.7f" % (k, c[ax]))
            dr.expression = " + ".join(expr)


def local_offsets(arm, off):
    """world joint offsets -> pose-bone location (bone space, relative to the parent's offset)"""
    out = {}
    for b in arm.data.bones:
        d = off[b.name] - (off[b.parent.name] if b.parent else 0.0)
        v = np.array(b.matrix_local.to_3x3().transposed()) @ d
        if np.abs(v).max() >= 1e-7:
            out[b.name] = [float(x) for x in v]
    return out


def write_keys(ob, P, D, ranges):
    keys = ob.data.shape_keys.key_blocks
    for k in KEYS:
        if k in keys:
            ob.shape_key_remove(keys[k])
    for k in KEYS:
        kb = ob.shape_key_add(name=k, from_mix=False)
        kb.data.foreach_set("co", (P + D[k]).ravel())
        kb.slider_min, kb.slider_max = ranges[k]
        kb.value = 0.0


def crossings(P, faces):
    t = BVHTree.FromPolygons([tuple(q) for q in P], faces)
    return {(i, j) for i, j in t.overlap(t) if i < j and not set(faces[i]) & set(faces[j])}


def render_grid(ob, name, cols):
    """front and side of each (label, {key: value}), rows male / female"""
    import imgutil as iu
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.8, 0.66, 0.56)
    sc.display.shading.show_cavity = True
    sc.render.resolution_x, sc.render.resolution_y = 260, 520
    for o in bpy.data.objects:
        o.hide_render = o is not ob
    cam = bpy.data.objects.new("_pp", bpy.data.cameras.new("_pp"))
    sc.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    fz, fs = (float(x) for x in os.environ.get("PARAMS_FOCUS", "0.98,2.0").split(","))
    cam.data.ortho_scale = fs
    sc.camera = cam
    keys = ob.data.shape_keys.key_blocks
    rows = []
    for sex in (0.0, 1.0):
        row = []
        for label, vals in cols:
            for k in KEYS + ("Body_Sex",):
                keys[k].value = 0.0
            keys["Body_Sex"].value = sex
            for k, v in vals.items():
                keys[k].value = v
            for az in (0, 90):
                r = np.radians(az)
                t = Vector((0, 0, fz))
                cam.location = t + Vector((np.sin(r) * 4, -np.cos(r) * 4, 0))
                cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
                p = os.path.join(C.WORK, "renders", "_pp.png")
                sc.render.filepath = p
                bpy.ops.render.render(write_still=True)
                row.append(iu.load_rgba(p)[:, :, :3])
                os.remove(p)
        rows.append(np.concatenate(row, 1))
    for k in KEYS + ("Body_Sex",):
        keys[k].value = 0.0
    bpy.data.objects.remove(cam)
    out = os.path.join(C.WORK, "renders", name + "_params.png")
    iu.save_rgb(out, np.concatenate(rows, 0))
    print("rendered", out, "columns:", ", ".join(c[0] for c in cols), flush=True)


# ------------------------------------------------------------------ main
bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, "base_shared.blend"))
sync_body_sex(bpy.data.objects["base"])
ob, arm, P, F, W, faces, skin, mouth, mouth_w = load()
E, deg = edges(faces, len(P))
H = {b.name: np.array(b.head_local) for b in arm.data.bones}
N = normals(P, faces)
NF = normals(F, faces)
clear = {1: np.minimum(clearance(P, N, faces, skin, 1), clearance(F, NF, faces, skin, 1)),
         -1: np.minimum(clearance(P, N, faces, skin, -1), clearance(F, NF, faces, skin, -1))}
D = {}
D["Body_Height"], hoff = height(arm, P, W)
D["Body_Heavy"] = surface_key("fat", P, F, N, NF, W, H, faces, skin, E, deg, mouth, mouth_w, clear)
heavy = np.linalg.norm(D["Body_Heavy"], axis=1)
thin = np.minimum(THIN[0] * heavy, THIN[1] / 100)
D["Body_Thin"] = -D["Body_Heavy"] / np.maximum(heavy, 1e-9)[:, None] * thin[:, None]
D["Body_Muscle"] = surface_key("muscle", P, F, N, NF, W, H, faces, skin, E, deg, mouth, mouth_w, clear)
hskin = np.zeros_like(P)                    # (Body_Height: the joints move too; the skinned offset)
for i, w in enumerate(W):
    for b, x in w.items():
        hskin[i] += x * hoff[b]
HT = {h: h * (D["Body_Height"] + hskin) for h in (-1, 0, 1)}
untangle(D, [((k,), 0) for k in ("Body_Heavy", "Body_Thin", "Body_Muscle")] +
         [(keys, HT[h]) for keys in (("Body_Heavy",), ("Body_Thin",), ("Body_Muscle",), ("Body_Heavy", "Body_Muscle"),
                                     ("Body_Thin", "Body_Muscle")) for h in (-1, 1)] +
         [(("Body_Heavy", "Body_Muscle"), 0), (("Body_Thin", "Body_Muscle"), 0)], (P, F), faces, E, deg, skin)
ranges = {"Body_Height": (-1.0, 1.0), "Body_Heavy": (0.0, 1.0), "Body_Thin": (0.0, 1.0), "Body_Muscle": (0.0, 1.0)}

base_x = {sex: crossings(Q, faces) for sex, Q in (("male", P), ("female", F))}
for k in KEYS:
    mx = np.linalg.norm(D[k], axis=1).max() * 100
    rep = []
    for sex, Q in (("male", P), ("female", F)):
        for v in sorted({ranges[k][0], ranges[k][1]} - {0.0}):
            Qk = Q + v * (D[k] + (hskin if k == "Body_Height" else 0))
            X = crossings(Qk, faces) - base_x[sex]
            rep.append("%s %+g: %d" % (sex, v, len(X)))
            if os.environ.get("PARAMS_WHERE") and X:
                import collections
                where = collections.Counter(max(W[faces[i][0]].items(), key=lambda kv: kv[1])[0] for p_ in X for i in p_)
                rep.append(str(dict(where.most_common(6))))
                hv = np.array([Q[faces[i][0]] for p_ in X for i in p_ if max(W[faces[i][0]].items(), key=lambda kv: kv[1])[0] == "head"])
                if len(hv):
                    rep.append("head at %s .. %s cm" % (np.round(hv.min(0) * 100, 1), np.round(hv.max(0) * 100, 1)))
    print("%-12s |delta| max %.1f cm; new crossing face pairs %s" % (k, mx, ", ".join(rep)), flush=True)

for combo in (("Body_Heavy", "Body_Muscle"), ("Body_Thin", "Body_Muscle")):
    rep = []
    for sex, Q in (("male", P), ("female", F)):
        for h in (-1, 0, 1):
            Qk = Q + sum(D[k] for k in combo) + h * (D["Body_Height"] + hskin)
            rep.append("%s height %+d: %d" % (sex, h, len(crossings(Qk, faces) - base_x[sex])))
    print("%s: new crossing face pairs %s" % (" + ".join(combo), ", ".join(rep)), flush=True)

loc = local_offsets(arm, hoff)
write_keys(ob, P, D, ranges)
drivers(ob, arm, {"Body_Height": loc})
if PREVIEW:
    render_grid(ob, PREVIEW, [("rest", {}), ("heavy", {"Body_Heavy": 1}), ("thin", {"Body_Thin": 1}),
                              ("muscle", {"Body_Muscle": 1}), ("tall", {"Body_Height": 1}),
                              ("short", {"Body_Height": -1})])
    sys.exit(0)
json.dump({"comment": "joint offsets per morph target at value 1: Blender world space (m, +x the character's left, "
                      "front -y, z up); rest = the joints' rest positions (for the axis check)",
           "rest": {n: [float(x) for x in H[n]] for n in H},
           "offsets": {"Body_Height": {n: [float(x) for x in hoff[n]] for n in hoff if np.abs(hoff[n]).max() > 1e-6}}},
          open(OFFSETS_JSON, "w"), indent=1)
bpy.ops.wm.save_mainfile()
export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, "base_shared.fbx"))
print("saved base_shared.blend/.fbx, %s" % os.path.relpath(OFFSETS_JSON, C.ROOT), flush=True)
