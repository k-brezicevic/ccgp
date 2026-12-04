"""Nose tip for the three outputs: more polygons around the tip, the profile fitted to the side close-up (run after
build_rig.py, before build_eyes.py).

  blender -b --factory-startup -P scripts/build_nose.py

The low-poly face (face_build.py) leaves only a few vertices on the tip of the nose, and the male tip cut straight
back to the columella (up to 5 mm short of the photo). This step
  1. subdivides the skin faces of the tip lobule and columella once (within REGION_R of the tip and REGION_X of the
     centre line, clear of the nostrils) and of the ridge (the same strip up to RIDGE_TOP below the nasion: the
     low-poly ridge has too few centre-line vertices to follow the photo's gentle curves), the new vertices placed on a smooth surface (bmesh subdivide, smooth=1);
     its neighbours are split into triangles where they meet the new vertices. Done once: the new vertices are marked
     by the point attribute "nose" (1); a rerun only refits.
  2. moves the centre-line vertices from the nasion (the whole ridge; the move tapers to nothing over the top
     TOP_TAPER) to below the subnasale onto the profile of the side close-up
     with hair (the photo the face was modelled on, head.py), along their normal in the profile plane; the rest of
     the nose follows with a falloff (FIT_SIGMA in the profile plane, FIT_SIGMA_X sideways), so the tip moves as a
     whole and the nostrils a little.
Each sex is fitted to its own photo. In base_shared the Basis takes the male result and Body_Sex the female one,
keeping the joint compensation of the vertex (interpolated for the new vertices). UVs, weights and other attributes are
interpolated by the subdivision. The FBX files are re-exported.
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import head as HEAD  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

REGION_R = 2.0          # cm from the tip: faces subdivided (their centre within)
REGION_X = 0.45         # cm from the centre line (face centre; the nostril rings start further out)
RIDGE_TOP = 0.2         # cm below the nasion: the ridge strip (REGION_X wide) is subdivided up to here
TIP_ABOVE = 1.2         # cm: look for the mesh's tip up to this far above the photo's tip
TOP_TAPER = 0.3         # cm: the fit of the centre line fades out over this much below the nasion
FIT_ABOVE = 0.0         # cm: fit the centre line from this far above the nasion ...
FIT_BELOW = 0.5         # ... to this far below the subnasale
FIT_SIGMA = 0.25        # cm, falloff of the fit in the profile plane (y, z)
FIT_SIGMA_X = {"male": 0.7, "female": 0.6}    # cm, falloff sideways
CARDS = ("eye", "brow", "lash", "hair")
BLENDS = (("male_base", "male_base"), ("female_base", "female_base"), ("base_shared", "base"))


def profile(sex):
    """the side close-up with hair: outline points of the nose and upper lip (n x 2: y, z cm), the landmarks"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    d = HEAD.head_model(sex, lm)["dbg"]
    H, sm, s = lm["H"], d["side_map"], d["s_side"]
    m = C.load_mask(sex, "head_side")
    h, w = m.shape
    if sm["flipped"]:
        y_of = lambda col: sm["yc"] + ((w - 1) - sm["off"] - col) * s
    else:
        y_of = lambda col: sm["yc"] + (col - sm["off"]) * s
    row_of = lambda z: sm["top"] + (H - z) / s
    r0, r1 = int(row_of(d["z_nas"] + FIT_ABOVE + 0.5)), int(row_of(d["z_sub"] - FIT_BELOW - 0.5))
    inner = np.zeros_like(m)
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    rr, cc = np.nonzero((m & ~inner)[r0:r1])
    rr = rr + r0
    Y, Z = y_of(cc + 0.5), H - (rr + 0.5 - sm["top"]) * s
    pts = np.c_[Y, Z]
    tip = pts[np.argmin(pts[:, 0])]
    pts = pts[pts[:, 0] < tip[0] + 3.0]                       # the face (not the back of the head)
    print("%s profile: %d outline points, tip y %.2f z %.2f cm (landmarks: tip z %.2f, subnasale z %.2f)" % (
        sex, len(pts), tip[0], tip[1], d["z_nose"], d["z_sub"]), flush=True)
    return pts, tip, d


def skin_mask(bm):
    lays = [bm.verts.layers.int.get(n) for n in CARDS]
    return np.array([all(l is None or v[l] == 0 for l in lays) for v in bm.verts])


def mesh_tip(P, skin, z_lo, z_hi):
    """index of the most forward centre-line skin vertex between z_lo and z_hi (cm)"""
    c = np.nonzero(skin & (np.abs(P[:, 0]) < 1e-3) & (P[:, 2] > z_lo) & (P[:, 2] < z_hi))[0]
    return c[np.argmin(P[c, 1])]


def region_faces(bm, P, skin, tip, z_ridge):
    """skin faces of the tip lobule / columella, and of the ridge (the centre strip up to z_ridge, cm): as vertex
    index tuples"""
    out = []
    for f in bm.faces:
        if f.material_index != 0:
            continue
        idx = [v.index for v in f.verts]
        if not all(skin[i] for i in idx):
            continue
        Q = P[idx]
        c = Q.mean(0)
        if abs(c[0]) <= REGION_X and (np.linalg.norm(c - P[tip]) <= REGION_R or
                                       (P[tip, 2] <= c[2] <= z_ridge and c[1] < -3.0)):   # the face, not the back
            out.append(tuple(sorted(idx)))
    return out


def subdivide(bm, faces, ref=None):
    """subdivide the faces (vertex index tuples) once; -> new vertices. The vertex positions must be the same in all
    files (the male ones): bmesh numbers the new elements in its internal edge order, which differs between the
    files, so the new vertices are renumbered: by position in the first file; in the others after their place in the
    mesh (topology keys, the first file's in order: ref). The new / split faces are sorted by their vertices.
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
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, smooth=1.0, use_grid_fill=True, use_single_edge=True,
                              quad_corner_type="INNER_VERT")
    bm.verts.index_update()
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


def fit(bm, sex, pts, d):
    """move the centre line onto the photo profile pts (cm), the rest of the nose with a falloff; -> (max move mm,
    number of centre-line vertices)"""
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    skin = skin_mask(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    N = np.array([v.normal for v in bm.verts])
    z_top, z_bot = d["z_nas"] + FIT_ABOVE, d["z_sub"] - FIT_BELOW
    mid = np.nonzero(skin & (np.abs(P[:, 0]) < 1e-3) & (P[:, 2] < z_top) & (P[:, 2] > z_bot) & (P[:, 1] < -4.0))[0]
    D = np.zeros((len(mid), 2))
    for k, i in enumerate(mid):
        p = P[i, 1:]
        n = N[i, 1:] / max(np.linalg.norm(N[i, 1:]), 1e-9)
        q = pts - p
        t = q @ n
        perp = np.abs(q[:, 0] * n[1] - q[:, 1] * n[0])
        cand = perp < 0.04
        if cand.any() and np.abs(t[cand]).min() < 0.8:
            j = np.nonzero(cand)[0][np.argmin(np.abs(t[cand]))]
        else:
            j = np.argmin(np.linalg.norm(q, axis=1))
        D[k] = (pts[j] - p) * np.clip((z_top - P[i, 2]) / TOP_TAPER, 0, 1)
    # falloff to every skin vertex near the nose
    near = np.nonzero(skin & (P[:, 1] < -4.0) & (P[:, 2] < z_top + 1) & (P[:, 2] > z_bot - 1) & (np.abs(P[:, 0]) < 3))[0]
    Mz = P[mid][:, 1:]
    on_mid = {i: k for k, i in enumerate(mid)}
    moved = 0.0
    for i in near:
        k = np.exp(-((np.linalg.norm(Mz - P[i, 1:], axis=1) / FIT_SIGMA) ** 2))
        if k.sum() < 1e-6:
            continue
        a = min(1.0, k.max() / 0.5) * np.exp(-((P[i, 0] / FIT_SIGMA_X[sex]) ** 2))
        dyz = a * (k @ D) / k.sum()
        if i in on_mid:
            dyz = D[on_mid[i]]
        bm.verts[i].co.y += dyz[0] / 100
        bm.verts[i].co.z += dyz[1] / 100
        moved = max(moved, np.linalg.norm(dyz) * 10)
    return moved, len(mid)


PROF = {sex: profile(sex) for sex in ("male", "female")}
FINAL = {}


def build(blend, obj_name):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    shared = blend == "base_shared"
    if "nose" not in me.attributes:
        me.attributes.new("nose", "INT", "POINT")
    if shared:                                   # joint compensation per vertex (female - Body_Sex), interpolated
        Pf = FINAL["female_pre"]
        kb = me.shape_keys.key_blocks["Body_Sex"]
        comp = Pf - np.array([p.co for p in kb.data]) * 100
        a = me.attributes.new("nose_comp", "FLOAT_VECTOR", "POINT")
        for k, c in enumerate(comp):
            a.data[k].vector = c
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.verts.layers.int["nose"]
    done = any(v[lay] > 0 for v in bm.verts)
    skin = skin_mask(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    if not shared:
        FINAL[blend.split("_")[0] + "_pre"] = P.copy()
    if blend == "male_base":
        d = PROF["male"][2]
        tip = mesh_tip(P, skin, d["z_sub"], d["z_nose"] + TIP_ABOVE)
        FINAL["region"] = [] if done else region_faces(bm, P, skin, tip, d["z_nas"] - RIDGE_TOP)
        print("tip vertex %d at %s cm; %s" % (tip, np.round(P[tip], 2), "already refined" if done else
                                              "%d faces to subdivide" % len(FINAL["region"])), flush=True)
    if done:
        new = []
    else:                                        # on the male positions: one topology (the split pattern of the
        own = P.copy()                           # border faces depends on the shape)
        for v, p in zip(bm.verts, FINAL["male_pre"]):
            v.co = Vector(p / 100)
        n0 = len(bm.verts)
        new, keys = subdivide(bm, FINAL["region"], FINAL.get("new_keys"))
        FINAL.setdefault("new_keys", keys)
        Q = np.array([v.co for v in bm.verts]) * 100
        delta = own - FINAL["male_pre"]          # this sex's offset from the male, carried to the new vertices
        for v in bm.verts:
            if v.index < n0:
                v.co = Vector(own[v.index] / 100)
            else:
                dist = np.linalg.norm(FINAL["male_pre"] - Q[v.index], axis=1)
                k = np.argsort(dist)[:6]
                w = 1 / np.maximum(dist[k], 1e-4) ** 2
                v.co = Vector((Q[v.index] + (w @ delta[k]) / w.sum()) / 100)
    for v in new:
        v[lay] = 1
    topo = [tuple(sorted(v.index for v in f.verts)) for f in bm.faces]     # one topology in all three files
    if blend == "male_base":
        FINAL["topo"] = topo
    else:
        assert topo == FINAL["topo"], "%s: the subdivision differs from male_base's" % blend
    if not shared:
        sex = blend.split("_")[0]
        moved, n_mid = fit(bm, sex, PROF[sex][0], PROF[sex][2])
        FINAL[sex] = np.array([v.co for v in bm.verts]) * 100
        info = "%d new verts, %d centre-line verts fitted, moved up to %.2f mm" % (len(new), n_mid, moved)
    else:
        Pm, Pf = FINAL["male"], FINAL["female"]
        assert len(bm.verts) == len(Pm) == len(Pf), "vertex counts differ: %d / %d / %d" % (len(bm.verts), len(Pm), len(Pf))
        shape = bm.verts.layers.shape
        cl = bm.verts.layers.float_vector["nose_comp"]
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
        me.attributes.remove(me.attributes["nose_comp"])
    me.update()
    me.calc_loop_triangles()
    print("%s: %d verts, %d tris; %s" % (blend, len(me.vertices), len(me.loop_triangles), info), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj in BLENDS:
    build(blend, obj)
