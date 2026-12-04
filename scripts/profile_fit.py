"""Shared by build_nose.py and build_lips.py: refine a part of the face once and fit its centre line to the profile of
the side close-up with hair (the photo the face was modelled on, head.py), in the three outputs.

  run(attr, region, fit_sex)
    1. region(bm, P, skin, prof) (male_base, only the first time): skin faces to subdivide once, as vertex index
       tuples (or (faces, flat edges): see subdivide()). They are subdivided on the male positions in all three files (bmesh subdivide, smooth=1; the split
       pattern of the border faces depends on the shape), so the three keep one topology; the new vertices take
       each file's own offset from the male (interpolated from the nearest old vertices) and are marked by the point
       attribute attr (1). A rerun finds them and only refits.
    2. fit_sex(bm, sex, prof) (male_base, female_base): move the vertices (fit(): the centre line onto the outline,
       the rest with a falloff); -> (largest move mm, centre-line vertices fitted).
    base_shared: Basis = the male result, Body_Sex = the female one minus the joint compensation of each vertex
    (female_base - Body_Sex before the step, interpolated for the new vertices).
UVs, weights and other attributes are interpolated by the subdivision. The FBX files are re-exported.
"""
import json
import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector

import common as C
import head as HEAD
from fbx_export import export_ue_fbx

CARDS = ("eye", "brow", "lash", "hair")
ARCH_SPREAD = 3         # silhouette(): rounds of spreading the push-back to the neighbours
MARKS = ("nose", "lips")    # the point attributes of the steps using this module
BLENDS = (("male_base", "male_base"), ("female_base", "female_base"), ("base_shared", "base"))


def landmarks(sex):
    """head.py's landmarks (z_nas, z_nose, z_sub, z_pog, ...: cm) and face landmarks (lips, mouth corners)"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    hm = HEAD.head_model(sex, lm)
    return lm, hm["dbg"], hm["face"]


def outline(sex, z_hi, z_lo, label):
    """the side close-up with hair: outline points of the face between z_lo and z_hi (n x 2: y, z cm), its front
    point, the landmarks (dbg, face)"""
    lm, d, face = landmarks(sex)
    H, sm, s = lm["H"], d["side_map"], d["s_side"]
    m = C.load_mask(sex, "head_side")
    h, w = m.shape
    if sm["flipped"]:
        y_of = lambda col: sm["yc"] + ((w - 1) - sm["off"] - col) * s
    else:
        y_of = lambda col: sm["yc"] + (col - sm["off"]) * s
    row_of = lambda z: sm["top"] + (H - z) / s
    r0, r1 = int(row_of(z_hi(d) + 0.5)), int(row_of(z_lo(d) - 0.5))
    inner = np.zeros_like(m)
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    rr, cc = np.nonzero((m & ~inner)[r0:r1])
    rr = rr + r0
    Y, Z = y_of(cc + 0.5), H - (rr + 0.5 - sm["top"]) * s
    pts = np.c_[Y, Z]
    front = pts[np.argmin(pts[:, 0])]
    pts = pts[pts[:, 0] < front[0] + 3.0]                     # the face (not the back of the head)
    print("%s %s profile: %d outline points, front y %.2f z %.2f cm (landmarks: tip z %.2f, subnasale z %.2f, "
          "pogonion z %.2f)" % (sex, label, len(pts), front[0], front[1], d["z_nose"], d["z_sub"], d["z_pog"]),
          flush=True)
    return dict(pts=pts, front=front, d=d, face=face)


def skin_mask(bm):
    lays = [bm.verts.layers.int.get(n) for n in CARDS]
    return np.array([all(l is None or v[l] == 0 for l in lays) for v in bm.verts])


def subdivide(bm, faces, ref=None, flat=(), smooth=1.0):
    """subdivide the faces (vertex index tuples) once; -> new vertices. The vertex positions must be the same in all
    files (the male ones): bmesh numbers the new elements in its internal edge order, which differs between the
    files, so the new vertices are renumbered: by position in the first file; in the others after their place in the
    mesh (topology keys, the first file's in order: ref). The new / split faces are sorted by their vertices.
    flat: edges (sorted vertex index pairs) whose new vertex stays on the edge's midpoint (no smoothing); smooth:
    bmesh's smoothing of the new vertices (0: they stay on the faces).
    -> new vertices, their topology keys (in order)"""
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.faces.index_update()
    before = {tuple(sorted(v.index for v in f.verts)) for f in bm.faces}
    n_f0 = len(bm.faces)
    want = set(faces)
    sel = [f for f in bm.faces if tuple(sorted(v.index for v in f.verts)) in want]
    assert len(sel) == len(faces), "region: %d of %d faces found" % (len(sel), len(faces))
    edges = sorted({e for f in sel for e in f.edges}, key=lambda e: tuple(sorted(v.index for v in e.verts)))
    n0 = len(bm.verts)
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, smooth=smooth, use_grid_fill=True, use_single_edge=True,
                              quad_corner_type="INNER_VERT")
    bm.verts.index_update()
    new = [v for v in bm.verts if v.index >= n0]
    bm.verts.ensure_lookup_table()
    flat = set(flat)
    for v in new:
        ends = tuple(sorted(e.other_vert(v).index for e in v.link_edges if e.other_vert(v).index < n0))
        if len(ends) == 2 and ends in flat:
            v.co = (bm.verts[ends[0]].co + bm.verts[ends[1]].co) / 2
    return renumber(bm, n0, n_f0, before, ref)


def renumber(bm, n0, n_f0, before, ref=None):
    """the vertices from n0 on (new) in one order in all files: by position in the first, in the others after their
    place in the mesh (topology keys, the first file's in order: ref); the faces made since (not among `before`, the
    vertex index tuples of the faces before, or from n_f0 on) after them, sorted by their vertices.
    -> new vertices, their topology keys (in order)"""
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    new = [v for v in bm.verts if v.index >= n0]
    keys = topo_keys(new, n0)
    assert len(set(keys.values())) == len(new), "new vertices without unique topology keys"
    if ref is None:
        Q = np.array([v.co for v in new])
        order = sorted(range(len(new)), key=lambda k: tuple(np.round(Q[k], 5)))
        rank = {new[k]: n0 + r for r, k in enumerate(order)}
    else:
        assert set(ref) == set(keys.values()), "the subdivision differs from the first file's"
        where = {k: n0 + r for r, k in enumerate(ref)}
        rank = {v: where[keys[v]] for v in new}
    bm.verts.sort(key=lambda v: rank.get(v, v.index))
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    fkey = {}
    for f in bm.faces:
        t = tuple(sorted(v.index for v in f.verts))
        fkey[f] = (0, f.index) if t in before and f.index < n_f0 else (1, t)
    frank = {f: k for k, f in enumerate(sorted(bm.faces, key=lambda f: fkey[f]))}
    bm.faces.sort(key=lambda f: frank[f])               # (the key must be a number)
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    new = [v for v in bm.verts if v.index >= n0]
    keys = topo_keys(new, n0)
    return new, [keys[v] for v in new]


def topo_keys(new, n0, rounds=4):
    """position-independent identity of new vertices: the old vertices around them (index), refined by their new
    neighbours' keys"""
    key = {v: () for v in new}
    for _ in range(rounds):
        key = {v: tuple(sorted(("o", e.other_vert(v).index) if e.other_vert(v).index < n0 else ("n", key[e.other_vert(v)])
                               for e in v.link_edges)) for v in new}
    return {v: hash(k) for v, k in key.items()}


def _fade(x, x_fade):
    """1 inside |x| < x0, 0 beyond x1, a smooth step between (x_fade = (x0, x1) or None: 1)"""
    if x_fade is None:
        return 1.0
    t = np.clip((abs(x) - x_fade[0]) / (x_fade[1] - x_fade[0]), 0, 1)
    return 1 - t * t * (3 - 2 * t)


def _taper(z, z_top, z_bot, taper_top, taper_bot):
    a = np.clip((z_top - z) / taper_top, 0, 1) if taper_top > 0 else 1.0
    b = np.clip((z - z_bot) / taper_bot, 0, 1) if taper_bot > 0 else 1.0
    return a * b


def fit(bm, pts, z_top, z_bot, sigma, sigma_x, taper_top=0.0, taper_bot=0.0, zonly=False, x_near=3.0,
        front_only=False, skip=(), level=(), x_fade=None):
    """move the centre-line skin vertices between z_bot and z_top (cm) onto the outline pts (cm): along their normal
    in the profile plane where it meets the outline, else to the nearest point; the move fades out over taper_top /
    taper_bot at the ends. front_only: skip centre-line vertices with another one at nearly the same height
    (0.1 cm) more than 0.08 cm in front (the closed mouth's interior behind the lip line); skip: vertex indices
    left out of the centre line (they follow with the falloff); level: centre-line vertex indices moved only
    forward / back, onto the front-most outline point at their height.
    The other skin vertices near it (|x| < x_near) follow with a falloff: Gaussian (sigma) in the distance to the
    centre-line vertices, in the profile plane (y, z) or, zonly, in height only (the lips curve back towards the
    corners), times a Gaussian (sigma_x) in x, times (x_fade: (x0, x1) cm) a smooth step from 1 at |x| = x0 to 0
    at x1. -> (largest move mm, centre-line vertices fitted)"""
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    skin = skin_mask(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    N = np.array([v.normal for v in bm.verts])
    mid = np.nonzero(skin & (np.abs(P[:, 0]) < 1e-3) & (P[:, 2] < z_top) & (P[:, 2] > z_bot) & (P[:, 1] < -4.0))[0]
    mid = np.array([i for i in mid if i not in set(skip)], dtype=int)
    if front_only:
        keep = [i for i in mid if not np.any((np.abs(P[mid, 2] - P[i, 2]) < 0.1) & (P[mid, 1] < P[i, 1] - 0.08))]
        mid = np.array(keep, dtype=int)
    D = np.zeros((len(mid), 2))
    level = set(level)
    for k, i in enumerate(mid):
        p = P[i, 1:]
        if i in level:
            row = pts[np.abs(pts[:, 1] - p[1]) < 0.015]
            if len(row):
                D[k] = np.array((row[:, 0].min() - p[0], 0.0)) * _taper(P[i, 2], z_top, z_bot, taper_top, taper_bot)
            continue
        n = N[i, 1:] / max(np.linalg.norm(N[i, 1:]), 1e-9)
        q = pts - p
        t = q @ n
        perp = np.abs(q[:, 0] * n[1] - q[:, 1] * n[0])
        cand = perp < 0.04
        if cand.any() and np.abs(t[cand]).min() < 0.8:
            j = np.nonzero(cand)[0][np.argmin(np.abs(t[cand]))]
        else:
            j = np.argmin(np.linalg.norm(q, axis=1))
        D[k] = (pts[j] - p) * _taper(P[i, 2], z_top, z_bot, taper_top, taper_bot)
    near = np.nonzero(skin & (P[:, 1] < -4.0) & (P[:, 2] < z_top + 1) & (P[:, 2] > z_bot - 1) &
                      (np.abs(P[:, 0]) < x_near))[0]
    M = P[mid][:, 2:] if zonly else P[mid][:, 1:]
    on_mid = {i: k for k, i in enumerate(mid)}
    moved = 0.0
    for i in near:
        q = P[i, 2:] if zonly else P[i, 1:]
        k = np.exp(-((np.linalg.norm(M - q, axis=1) / sigma) ** 2))
        if k.sum() < 1e-6:
            continue
        a = min(1.0, k.max() / 0.5) * np.exp(-((P[i, 0] / sigma_x) ** 2)) * _fade(P[i, 0], x_fade)
        dyz = a * (k @ D) / k.sum()
        if i in on_mid:
            dyz = D[on_mid[i]]
        bm.verts[i].co.y += dyz[0] / 100
        bm.verts[i].co.z += dyz[1] / 100
        moved = max(moved, np.linalg.norm(dyz) * 10)
    return moved, len(mid)


def silhouette(bm, pts, z_top, z_bot, arch, x_near, dz=0.25, x_fade=None):
    """push back (y) the skin vertices off the centre line between z_bot and z_top (cm, |x| < x_near) that stand in
    front of the photo's silhouette (the front-most outline point of pts within dz cm of their height: a notch,
    like where the lips meet, is only seen on the centre line; taken row by row it carved a groove out past the
    mouth corners) + arch x^2 (1/cm): the
    low-poly lips are flatter across than the real ones, their sides stood proud of the profile. The push is spread
    to the neighbours (ARCH_SPREAD rounds, never less than needed) so no single vertex dents, and faded out
    sideways (x_fade, as in fit()). -> largest push mm"""
    bm.verts.ensure_lookup_table()
    skin = skin_mask(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    area = set(np.nonzero(skin & (P[:, 1] < -4.0) & (P[:, 2] < z_top) & (P[:, 2] > z_bot) &
                          (np.abs(P[:, 0]) >= 1e-3) & (np.abs(P[:, 0]) < x_near))[0])
    push = {}
    for i in area:
        row = pts[np.abs(pts[:, 1] - P[i, 2]) < dz]
        if len(row):
            lim = row[:, 0].min() + arch * P[i, 0] ** 2
            if P[i, 1] < lim:
                push[i] = lim - P[i, 1]
    need = dict(push)
    for _ in range(ARCH_SPREAD):
        nxt = {}
        for i in area:
            nb = [e.other_vert(bm.verts[i]).index for e in bm.verts[i].link_edges]
            val = max(need.get(i, 0.0), 0.5 * (push.get(i, 0.0) + np.mean([push.get(j, 0.0) for j in nb])))
            if val > 1e-6:
                nxt[i] = val
        push = nxt
    push = {i: dy * _fade(P[i, 0], x_fade) for i, dy in push.items()}
    for i, dy in push.items():
        bm.verts[i].co.y += dy / 100
    return max(push.values(), default=0.0) * 10


def run(attr, region, fit_sex, prof):
    """the step for the three outputs (see the module doc); prof: {sex: outline(...)}"""
    final = {}
    for blend, obj_name in BLENDS:
        bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
        ob = bpy.data.objects[obj_name]
        arm = ob.parent
        me = ob.data
        shared = blend == "base_shared"
        if attr not in me.attributes:
            me.attributes.new(attr, "INT", "POINT")
        if shared:                               # joint compensation per vertex (female - Body_Sex), interpolated
            kb = me.shape_keys.key_blocks["Body_Sex"]
            comp = final["female_pre"] - np.array([p.co for p in kb.data]) * 100
            a = me.attributes.new("fit_comp", "FLOAT_VECTOR", "POINT")
            for k, c in enumerate(comp):
                a.data[k].vector = c
        bm = bmesh.new()
        bm.from_mesh(me)
        lay = bm.verts.layers.int[attr]
        done = any(v[lay] > 0 for v in bm.verts)
        skin = skin_mask(bm)
        P = np.array([v.co for v in bm.verts]) * 100
        if not shared:
            final[blend.split("_")[0] + "_pre"] = P.copy()
        if blend == "male_base":
            reg = [] if done else region(bm, P, skin, prof["male"])
            final["region"], final["flat"] = reg if isinstance(reg, tuple) else (reg, ())
            print("%s: %s" % (attr, "already refined" if done else "%d faces to subdivide" % len(final["region"])),
                  flush=True)
        new = []
        if not done:                             # on the male positions: one topology
            own = P.copy()
            for v, p in zip(bm.verts, final["male_pre"]):
                v.co = Vector(p / 100)
            n0 = len(bm.verts)
            new, keys = subdivide(bm, final["region"], final.get("new_keys"), final["flat"])
            final.setdefault("new_keys", keys)
            Q = np.array([v.co for v in bm.verts]) * 100
            delta = own - final["male_pre"]      # this sex's offset from the male, carried to the new vertices
            for v in bm.verts:
                if v.index < n0:
                    v.co = Vector(own[v.index] / 100)
                else:
                    dist = np.linalg.norm(final["male_pre"] - Q[v.index], axis=1)
                    k = np.argsort(dist)[:6]
                    w = 1 / np.maximum(dist[k], 1e-4) ** 2
                    v.co = Vector((Q[v.index] + (w @ delta[k]) / w.sum()) / 100)
        marks = [bm.verts.layers.int.get(n) for n in MARKS]
        for v in new:                            # (the subdivision interpolates the other steps' marks too)
            for l in marks:
                if l is not None:
                    v[l] = 0
            v[lay] = 1
        topo = [tuple(sorted(v.index for v in f.verts)) for f in bm.faces]     # one topology in all three files
        if blend == "male_base":
            final["topo"] = topo
        else:
            assert topo == final["topo"], "%s: the subdivision differs from male_base's" % blend
        if not shared:
            sex = blend.split("_")[0]
            moved, n_mid = fit_sex(bm, sex, prof[sex])
            final[sex] = np.array([v.co for v in bm.verts]) * 100
            info = "%d new verts, %d centre-line verts fitted, moved up to %.2f mm" % (len(new), n_mid, moved)
        else:
            Pm, Pf = final["male"], final["female"]
            assert len(bm.verts) == len(Pm) == len(Pf), "vertex counts differ: %d / %d / %d" % (
                len(bm.verts), len(Pm), len(Pf))
            shape = bm.verts.layers.shape
            cl = bm.verts.layers.float_vector["fit_comp"]
            for v in bm.verts:
                pm, pf = Pm[v.index], Pf[v.index]
                v.co = Vector(pm / 100)
                v[shape["Basis"]] = Vector(pm / 100)
                v[shape["Body_Sex"]] = Vector((pf - np.array(v[cl])) / 100)
            info = "%d new verts; Basis = male, Body_Sex = female - joint compensation (max %.2f cm)" % (
                len(new), np.abs(np.array([v[cl] for v in bm.verts])).max())
        bm.to_mesh(me)
        bm.free()
        if shared:
            me.attributes.remove(me.attributes["fit_comp"])
        me.update()
        me.calc_loop_triangles()
        print("%s: %d verts, %d tris; %s" % (blend, len(me.vertices), len(me.loop_triangles), info), flush=True)
        bpy.ops.wm.save_mainfile()
        export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))
