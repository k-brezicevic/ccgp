"""Eyebrows for the three outputs: hair cards (run after build_eyes.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_brows.py

Each brow is a card: a strip of NU x NV quads lying OFFSET above the skin, in its own material slot "Brow"
(index 3) with an alpha-tested strand texture (build_textures.brow_texture). The card follows the brow outline found
in the bald front close-up (brow.py: both brows averaged, mirrored); every card vertex is projected from the front
onto that sex's own head surface and lifted OFFSET along its (smoothed) normal, then further wherever the low-poly
skin bulges between the card's vertices, so the card stays at least CLEAR above it everywhere. UVs: the card's (u, v) (brow.py), the 0-1
square, u from the head of the brow to its tail on both sides.

The cards follow the skin they sit on (each vertex takes the weights of the nearest skin vertex: head bone). In
base_shared the Body_Sex morph target moves them to the female brows, joint-compensated like the rest of the mesh.
The painted brows in the Head texture stay underneath (shading and density under the strands).

The same vertices are added in all three files (one topology). Brow geometry is marked by the point attribute
"brow" (1); a rerun removes it first. build_eyes.py removes the brows as well: run this after it (and
build_lashes.py, build_hair.py after this).
The FBX files are re-exported.
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
import brow as BR  # noqa: E402
import common as C  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

NU, NV = 16, 4          # quads along / across a brow
OFFSET = 0.0004         # m above the skin (at the vertices)
CLEAR = 0.0002          # m: least gap between the card and the skin anywhere (the skin bulges between vertices)
BROW_SLOT = "Brow"
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
US = np.linspace(0, 1, NU + 1)
VS = np.linspace(0, 1, NV + 1)


def card_uv():
    """per card vertex (u major, then v): (u, v); the same on both sides"""
    return [(u, v) for u in US for v in VS]


def card_faces():
    """quads of one card as indices into its (u, v) grid"""
    idx = lambda i, j: i * (NV + 1) + j
    return [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(NU) for j in range(NV)]


def skin_bm(me):
    """bmesh of the skin only (no eye, brow, lash or hair geometry)"""
    bm = bmesh.new()
    bm.from_mesh(me)
    drop = []
    for name in ("eye", "brow", "lash", "hair"):
        lay = bm.verts.layers.int.get(name)
        if lay is not None:
            drop += [v for v in bm.verts if v[lay] > 0]
    bmesh.ops.delete(bm, geom=list(set(drop)), context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def card_points(sex):
    """brow card vertices (m) on that sex's head: right brow (+x) then left, each NU+1 x NV+1 (u major)"""
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    bm = skin_bm(ob.data)
    bvh = BVHTree.FromBMesh(bm)
    b = BR.detect(sex)
    cd = BR.card(b)
    U, V = np.meshgrid(US, VS, indexing="ij")
    xz = BR.card_point(cd, U.ravel(), V.ravel()) / 100
    out, normals, lifted = [], [], []
    for side in (1, -1):
        P, N = [], []
        for x, z in xz:
            hit = bvh.ray_cast(Vector((side * x, -1.0, z)), Vector((0, 1, 0)))
            assert hit[0] is not None, "%s brow: no skin in front of (%.3f, %.3f)" % (sex, side * x, z)
            n = np.array(hit[1])
            P.append(np.array(hit[0]))
            N.append(-n if n[1] > 0 else n)
        P = np.array(P).reshape(NU + 1, NV + 1, 3)
        N = smooth_normals(np.array(N).reshape(NU + 1, NV + 1, 3))
        P = P + OFFSET * N
        P, lift = clear_skin(P, N, bvh)
        out.append(P.reshape(-1, 3))
        normals.append(N.reshape(-1, 3))
        lifted.append(lift)
    bm.free()
    bpy.data.objects.remove(ob)
    print("%s brows: card %.2f cm long, up to %.2f cm wide; x %.2f..%.2f cm, z %.2f..%.2f cm; lifted up to %.2f mm "
          "to clear the skin" % (sex, cd["length"], 2 * cd["half"].max(), xz[:, 0].min() * 100, xz[:, 0].max() * 100,
                                 xz[:, 1].min() * 100, xz[:, 1].max() * 100, max(lifted) * 1000), flush=True)
    return np.concatenate(out), np.concatenate(normals)


def smooth_normals(N):
    """card normals (grid) averaged with their neighbours (the hits give the flat normals of the skin's faces)"""
    S = N.copy()
    S[1:] += N[:-1]
    S[:-1] += N[1:]
    S[:, 1:] += N[:, :-1]
    S[:, :-1] += N[:, 1:]
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def clear_skin(P, N, bvh, samples=7, rounds=3):
    """lift card vertices (grid P, normals N) along N until every quad (bilinear, sampled) is at least CLEAR above
    the skin: the skin is faceted and bulges between the card's vertices. -> P, largest lift (m)"""
    total = np.zeros(P.shape[:2])
    t = np.linspace(0, 1, samples)
    for _ in range(rounds):
        lift = np.zeros(P.shape[:2])
        for i in range(NU):
            for j in range(NV):
                q = P[i:i + 2, j:j + 2]
                nq = N[i:i + 2, j:j + 2]
                need = 0.0
                for s in t:
                    for r in t:
                        w = np.array([[(1 - s) * (1 - r), (1 - s) * r], [s * (1 - r), s * r]])[..., None]
                        p, n = (q * w).sum((0, 1)), (nq * w).sum((0, 1))
                        n /= np.linalg.norm(n)
                        hit = bvh.ray_cast(Vector(p + 0.01 * n), Vector(-n), 0.02)
                        if hit[0] is not None:
                            need = max(need, (np.array(hit[0]) - p) @ n + CLEAR)
                lift[i:i + 2, j:j + 2] = np.maximum(lift[i:i + 2, j:j + 2], need)
        if lift.max() <= 1e-6:
            break
        P = P + lift[..., None] * N
        total += lift
    return P, total.max()


GEO = {sex: card_points(sex) for sex in ("male", "female")}
J = json.load(open(os.path.join(C.WORK, "rig_joints.json")))["joints"]
OFF = {b: np.array(J["female"][b]) - np.array(J["male"][b]) for b in J["male"]}


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(BROW_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(BROW_SLOT) or bpy.data.materials.new(BROW_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == 3, "Brow slot is %d" % slot
    if "brow" not in me.attributes:
        me.attributes.new("brow", "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.verts.layers.int["brow"]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] > 0], context="VERTS")
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    n_skin = len(bm.verts)
    other = [bm.verts.layers.int.get(n) for n in ("eye", "lash", "hair")]
    kd = KDTree(n_skin)
    for v in bm.verts:
        if all(l is None or v[l] == 0 for l in other):
            kd.insert(v.co, v.index)
    kd.balance()
    skin = list(bm.verts)
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    P, N = GEO[sexes[0]]
    new = [bm.verts.new(Vector(p)) for p in P]
    for v in new:
        v[lay] = 1
        _, i, _ = kd.find(v.co)
        for g, w in skin[i][deform].items():
            v[deform][g] = w
    per = (NU + 1) * (NV + 1)
    uvs = card_uv()
    flipped = 0
    for k in range(2):
        vs = new[k * per:(k + 1) * per]
        for q in card_faces():
            f = bm.faces.new([vs[i] for i in q])
            f.material_index = slot
            f.smooth = True
            for l, i in zip(f.loops, q):
                l[uvl].uv = uvs[i]
            f.normal_update()
            if f.normal.dot(Vector(N[k * per + q[0]])) < 0:
                f.normal_flip()
                flipped += 1
    if len(sexes) == 2:                                       # base_shared: Body_Sex, joint-compensated
        shape = bm.verts.layers.shape
        basis, sk = shape["Basis"], shape["Body_Sex"]
        Pf = GEO["female"][0]
        for v, pm, pf in zip(new, P, Pf):
            off = sum((w * OFF[ob.vertex_groups[g].name] for g, w in v[deform].items()), np.zeros(3))
            v[basis] = Vector(pm)
            v[sk] = Vector(pf - off)
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("%s: %d verts, %d faces (%d brow verts; %d faces flipped to face out)" %
          (blend, len(me.vertices), len(me.polygons), len(new), flipped), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
