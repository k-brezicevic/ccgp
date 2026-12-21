"""Eyelashes for the three outputs: hair cards (run after build_brows.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_lashes.py

Each eye gets an upper and a lower lash card rooted along its lid margin (the skin vertices next to the inner lid
rim, build_eyes.py), from near the inner corner to near the outer one: NU quads along, NV rows out, the direction
turning from mostly forward at the root to mostly up (upper lid) / down (lower lid) at the tip: the curl. The root runs along the front edge of the
margin (ROOT_FWD in front, ROOT_OUT away from the opening); the lashes are longest towards the outer corner
(LEN_PROFILE). LENGTH, LEN_PROFILE and DIRS are the defaults: scripts/lash_shape.json (written by
scripts/lash_draw.py from the user's drawings) replaces them per sex and lid, and can move the roots away from the
opening (root: offset along the lid, set back onto the skin from the front). Their own material slot "Lash" (index 4), two-sided, alpha-tested strand texture
(build_textures.lash_texture). UVs: u from the inner to the outer corner; v from the root to the tip, the upper card
in the upper half of the 0-1 square, the lower card in the lower half (common.LASH_V_UP / LASH_V_LO).

Male and female each get their own lashes (from their own lids); in base_shared the Body_Sex morph target moves them,
joint-compensated like the rest of the mesh. The cards take the weights of the nearest lid-margin vertex.

The same vertices are added in all three files (one topology). Lash geometry is marked by the point attribute
"lash" (1); a rerun removes it first. build_eyes.py removes the lashes as well: run this after it (and
build_hair.py after this).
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

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

NU, NV = 24, 3                  # quads along / out from the lid (narrow: the card fans out, its trapezoids bend
                                # the lashes at their diagonals)
U_RANGE = (0.04, 0.97)          # of the margin from the inner to the outer corner (the corners stay bare)
ROOT_FWD, ROOT_OUT = 0.0004, 0.0003     # m: lash line in front of / outside the margin vertices
CLEAR = 0.0002                  # m: lash points stay at least this far in front of the skin (seen from the front)
ROOT_SNAP = 0.0003              # m: roots moved this far (lash_shape.json root) or more sit ROOT_FWD in front of the skin
LENGTH = {"male": (0.0068, 0.0036), "female": (0.0085, 0.0044)}    # m, upper / lower card length (longest lashes)
LEN_PROFILE = (((0.0, 0.3, 0.7, 1.0), (0.45, 0.85, 1.0, 0.75)),    # upper: length factor along u
               ((0.0, 0.4, 0.8, 1.0), (0.30, 0.70, 1.0, 0.60)))    # lower
# lash direction at the root and at the tip: (forward, away from the opening) weights, blended along the card (the
# curl); upper lashes curl up more
DIRS = (((0.90, 0.40), (0.25, 1.00)),       # upper
        ((0.90, 0.40), (0.55, 0.85)))       # lower
SHAPE_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lash_shape.json")
LIDS = ("upper", "lower")
LASH_SLOT = "Lash"
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
FWD = np.array([0.0, -1.0, 0.0])


def margins(bm):
    """per eye (right +x first): ball centre (m), margin vertex indices (skin vertices next to the lid rim)"""
    eye = bm.verts.layers.int["eye"]
    out = []
    for side in (1, -1):
        ball = [v.co for v in bm.verts if v[eye] == 1 and np.sign(v.co.x) == side]
        M = [v.index for v in bm.verts if v[eye] == 0 and np.sign(v.co.x) == side
             and any(e.other_vert(v)[eye] == 2 for e in v.link_edges)]
        out.append((np.mean(np.array(ball), 0), M))
    return out


def lid_arcs(P, c, side):
    """margin points P (n x 3) around ball centre c -> (upper, lower) index orders from the inner to the outer corner"""
    ang = np.arctan2(P[:, 2] - c[2], side * (P[:, 0] - c[0]))    # 0 = outward (temporal), +-pi = nasal
    xo = side * P[:, 0]
    i_in, i_out = int(np.argmin(xo)), int(np.argmax(xo))            # the corners
    a = np.mod(ang - ang[i_out], 2 * np.pi)                         # counter-clockwise (up first) from the outer corner
    a[i_out] = 0.0
    order = list(np.argsort(a))
    k = order.index(i_in)
    upper = order[:k + 1]                                           # outer -> over the top -> inner
    lower = order[k:] + [i_out]                                     # inner -> under -> outer
    return upper[::-1], lower


def resample(Q, us):
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    return np.stack([np.interp(us, s, Q[:, k]) for k in range(3)], 1), s


def shapes(sex):
    """that sex's lash shape per lid (0 upper, 1 lower): dict(length (m, the longest lash), profile ((u...),
    (factor...)) along the card, dirs ((fwd, out) at the root, at the tip), root ((u...), (m...)): the roots moved
    away from the opening by that much, or None), tilt ((u...), (degrees...)): each lash turned that much towards the
    opening, or None): the defaults above, with what
    lash_shape.json has for that sex and lid in their place"""
    stored = json.load(open(SHAPE_JSON)).get(sex, {}) if os.path.exists(SHAPE_JSON) else {}
    out = []
    for lid, name in enumerate(LIDS):
        sh = dict(length=LENGTH[sex][lid], profile=LEN_PROFILE[lid], dirs=DIRS[lid], root=None, tilt=None)
        sh.update({k: v for k, v in stored.get(name, {}).items() if k in sh})
        out.append(sh)
    return out


def card_dirs(dirs, out, n=NV, tilt=None):
    """the n segment directions (n x m x 3) of a card: (fwd, out) blended from the root's to the tip's, out the
    per-lash direction away from the opening (m x 3); tilt: per lash, radians by which the whole lash turns towards
    the opening (about its root, in its forward / out plane)"""
    (f0, o0), (f1, o1) = dirs
    ct, st = (np.cos(tilt), np.sin(tilt)) if tilt is not None else (1.0, 0.0)
    D = []
    for k in range(n):
        t = (k + 0.5) / n
        f, o = (1 - t) * f0 + t * f1, (1 - t) * o0 + t * o1
        f, o = f * ct + o * st, o * ct - f * st
        d = np.asarray(f)[..., None] * FWD + np.asarray(o)[..., None] * out
        D.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    return D


def card(Q, c, lid, sh, skin=None):
    """lash card on the margin polyline Q (inner -> outer) with shape sh (shapes): (NU+1) x (NV+1) x 3 points (m),
    the index of the margin vertex nearest each root (into Q); skin: BVHTree of the skin, onto which moved roots are
    set back (ROOT_FWD in front of it, cast from the front; blended in over ROOT_SNAP of the move)"""
    us = np.linspace(*U_RANGE, NU + 1)
    R, s = resample(Q, us)
    near = [int(np.argmin(np.abs(s - u))) for u in us]
    out = R - c
    out[:, 1] = 0                                                   # away from the opening, in the face plane
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    root = R + ROOT_FWD * FWD + ROOT_OUT * out
    if sh.get("root"):
        off = np.maximum(np.interp(us, *sh["root"]), 0.0)
        root = root + off[:, None] * out
        if skin is not None:
            for i in range(len(root)):
                hit = skin.ray_cast(Vector((root[i, 0], root[i, 1] - 0.02, root[i, 2])), Vector((0, 1, 0)), 0.05)[0]
                if hit is not None:
                    w = min(off[i] / ROOT_SNAP, 1.0)
                    root[i, 1] += w * (hit.y - ROOT_FWD - root[i, 1])
    L = sh["length"] * np.interp(us, *sh["profile"])
    G = [root]
    tilt = np.radians(np.interp(us, *sh["tilt"])) if sh.get("tilt") else None
    for d in card_dirs(sh["dirs"], out, tilt=tilt):
        G.append(G[-1] + d * (L / NV)[:, None])
    G = np.stack(G, 1)
    if skin is not None:                     # lashes running into the skin (lower lid): brought out in front of it,
        for i in range(G.shape[0]):          # straight forward, so the front view keeps them where they are
            for j in range(1, G.shape[1]):
                hit = skin.ray_cast(Vector((G[i, j, 0], G[i, j, 1] - 0.03, G[i, j, 2])), Vector((0, 1, 0)), 0.06)[0]
                if hit is not None and G[i, j, 1] > hit.y - CLEAR:
                    G[i, j, 1] = hit.y - CLEAR
    return G, near


def lash_geometry(sex, shape=None):
    """that sex's cards: list over (eye, lid) of dict(P=(NU+1)x(NV+1)x3, roots=margin vertex index per u, side, lid,
    out=the direction away from the opening per u, c=the ball centre); shape: shapes(sex) or a replacement"""
    shape = shape or shapes(sex)
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    lays = [bm.verts.layers.int.get(n) for n in ("eye", "brow", "lash", "hair")]
    bm.faces.ensure_lookup_table()
    faces = [[v.index for v in f.verts] for f in bm.faces
             if all(l is None or v[l] == 0 for v in f.verts for l in lays)]
    skin = BVHTree.FromPolygons([v.co.copy() for v in bm.verts], faces)       # the skin (roots, clearance)
    cards = []
    for side, (c, M) in zip((1, -1), margins(bm)):
        P = np.array([bm.verts[i].co for i in M])
        for lid, order in enumerate(lid_arcs(P, c, side)):
            G, near = card(P[order], c, lid, shape[lid], skin)
            o = G[:, 0] - c
            o[:, 1] = 0
            cards.append(dict(P=G, roots=[M[order[k]] for k in near], side=side, lid=lid, c=c,
                              out=o / np.linalg.norm(o, axis=1, keepdims=True)))
        print("%s eye %s: margin %d verts (upper %d, lower %d)" % (sex, "rl"[side < 0], len(M),
              len(lid_arcs(P, c, side)[0]), len(lid_arcs(P, c, side)[1])), flush=True)
    bm.free()
    bpy.data.objects.remove(ob)
    return cards




def card_uv(lid, i, j):
    v0, v1 = C.LASH_V_UP if lid == 0 else C.LASH_V_LO
    return i / NU, v0 + (v1 - v0) * j / NV


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(LASH_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(LASH_SLOT) or bpy.data.materials.new(LASH_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == 4, "Lash slot is %d" % slot
    if "lash" not in me.attributes:
        me.attributes.new("lash", "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.verts.layers.int["lash"]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] > 0], context="VERTS")
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    shape = bm.verts.layers.shape
    cards = GEO[sexes[0]]
    for cd in cards:
        assert all(bm.verts[r][bm.verts.layers.int["eye"]] == 0 for r in cd["roots"])
    root_verts = [[bm.verts[r] for r in cd["roots"]] for cd in cards]     # before adding vertices (stale indices)
    idx = lambda i, j: i * (NV + 1) + j
    n_new = flipped = 0
    for k, cd in enumerate(cards):
        roots = root_verts[k]
        G = cd["P"].reshape(-1, 3)
        vs = [bm.verts.new(Vector(p)) for p in G]
        n_new += len(vs)
        for i in range(NU + 1):
            for j in range(NV + 1):
                v = vs[idx(i, j)]
                v[lay] = 1
                for g, w in roots[i][deform].items():
                    v[deform][g] = w
        if len(sexes) == 2:                                   # base_shared: Body_Sex, joint-compensated
            Gf = GEO["female"][k]["P"].reshape(-1, 3)
            for v, pm, pf in zip(vs, G, Gf):
                off = sum((w * OFF[ob.vertex_groups[g].name] for g, w in v[deform].items()), np.zeros(3))
                v[shape["Basis"]] = Vector(pm)
                v[shape["Body_Sex"]] = Vector(pf - off)
        faces = []
        for i in range(NU):
            for j in range(NV):
                q = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
                f = bm.faces.new([vs[t] for t in q])
                f.material_index = slot
                f.smooth = True
                for l, t in zip(f.loops, q):
                    l[uvl].uv = card_uv(cd["lid"], t // (NV + 1), t % (NV + 1))
                f.normal_update()
                faces.append(f)
        if sum(f.normal.y for f in faces) > 0:                # the whole card facing forward (-y; two-sided anyway)
            for f in faces:
                f.normal_flip()
            flipped += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("%s: %d verts, %d faces (%d lash verts; %d cards flipped to face forward)" %
          (blend, len(me.vertices), len(me.polygons), n_new, flipped), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


if __name__ == "__main__":
    GEO = {sex: lash_geometry(sex) for sex in ("male", "female")}
    J = json.load(open(os.path.join(C.WORK, "rig_joints.json")))["joints"]
    OFF = {b: np.array(J["female"][b]) - np.array(J["male"][b]) for b in J["male"]}
    for blend, obj, sexes in BLENDS:
        build(blend, obj, sexes)
