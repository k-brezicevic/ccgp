"""Scalp hair (a buzz cut) for the three outputs: a shell over the scalp (run after build_lashes.py, before
build_textures.py).

  blender -b --factory-startup -P scripts/build_hair.py

The shell is a copy of the skin faces where the head close-ups show hair (hair.py: coverage; not the ears), grown by RING rings so
the hairline itself (drawn by the texture's alpha) lies inside it, lifted off the skin along the smoothed vertex
normals by the hair's thickness (hair.py: from the close-ups with and without hair), which tapers to MIN_LIFT where
the hair thins out at the hairline, and over the RIM_TAPER outermost rings of the shell. Male and female differ in where the hair grows: the shell covers both (one
topology); where one of them has no hair it lies MIN_LIFT above the skin and that sex's texture is transparent there.

Its own material slot "Hair" (index 5), alpha-tested (build_textures.hair_texture: colour and hairline from the
close-ups with hair). UVs: one island (an angle-based unwrap of the male shell, shell_uv), the same in all three files.


Each shell vertex takes the weights of the skin vertex under it. In base_shared the Body_Sex morph target moves it
with that skin vertex (joint-compensated) to the female shell.

The same vertices are added in all three files (one topology). Hair geometry is marked by the point attribute "hair"
(1); a rerun removes it first, and the hair cards (build_hair_cards.py: "hair" = 2) with it: rerun that afterwards.
build_eyes.py removes the hair as well: run this after it (and after build_brows.py, build_lashes.py). The FBX files
are re-exported.
"""
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import hair as HR  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

COVER = 0.5             # a skin face is hair when the mean coverage of its vertices exceeds this (either sex)
RING = 1                # grown by this many rings of faces (the hairline's soft edge inside the shell)
TAPER = (0.2, 0.8)      # vertex coverage (1-ring average): lift from MIN_LIFT to the full thickness
MIN_LIFT = 0.0003       # m
RIM_TAPER = 2           # rings of the shell's border over which the lift rises from MIN_LIFT
HAIR_SLOT = "Hair"
CARDS = ("eye", "brow", "lash", "hair")
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))


def strip(bm):
    """remove the old shell (the skin vertices come first, so their indices stay the same in all three files)"""
    lay = bm.verts.layers.int.get("hair")
    if lay is not None:
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] > 0], context="VERTS")
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()


def is_skin(bm):
    lays = [bm.verts.layers.int.get(n) for n in CARDS]
    return np.array([all(l is None or v[l] == 0 for l in lays) for v in bm.verts])


def scalp(sex):
    """that sex's skin: vertex positions (cm), smoothed normals, 1-ring averaged hair coverage; skin faces (vertex
    index tuples) and their mean coverage; the hair thickness (cm)"""
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    strip(bm)
    skin = is_skin(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    N = np.array([v.normal for v in bm.verts])
    nbr = [[e.other_vert(v).index for e in v.link_edges if skin[e.other_vert(v).index]] for v in bm.verts]
    Ns = np.array([N[[i] + nb].sum(0) for i, nb in enumerate(nbr)])
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    cls, dbg = HR.closeups(sex)
    cov = np.zeros(len(P))
    cov[skin] = HR.coverage(cls, P[skin], Ns[skin])
    cov1 = np.array([cov[[i] + nb].mean() if skin[i] else 0.0 for i, nb in enumerate(nbr)])
    ear = bm.verts.layers.int["ear"]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces if f.material_index in (0, 1)
             and all(skin[v.index] for v in f.verts) and not all(v[ear] > 0 for v in f.verts)]
    fcov = np.array([cov[list(f)].mean() for f in faces])
    T, Tall = HR.thickness(cls, dbg["z_nose"])
    n_verts = len(bm.verts)
    bm.free()
    bpy.data.objects.remove(ob)
    print("%s: hair thickness %.2f mm (side close-up; front %.2f mm), %d skin faces with hair" % (
        sex, 10 * T, 10 * Tall["front"], (fcov > COVER).sum()), flush=True)
    return dict(P=P, N=Ns, cov=cov1, faces=faces, fcov=fcov, T=T, n_verts=n_verts)


def shell_faces(S):
    """the skin faces of the shell (union of the sexes, grown by RING, the largest connected piece)"""
    faces = S["male"]["faces"]
    assert faces == S["female"]["faces"], "male and female skins differ in topology"
    sel = (S["male"]["fcov"] > COVER) | (S["female"]["fcov"] > COVER)
    by_vert = {}
    for k, f in enumerate(faces):
        for v in f:
            by_vert.setdefault(v, []).append(k)
    for _ in range(RING):
        grow = sel.copy()
        for k in np.nonzero(sel)[0]:
            for v in faces[k]:
                grow[by_vert[v]] = True
        sel = grow
    # connected pieces (sharing an edge): keep the largest (the scalp; brows, stubble are separate specks)
    edge_faces = {}
    for k in np.nonzero(sel)[0]:
        f = faces[k]
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(k)
    label = {}
    best = []
    for k0 in np.nonzero(sel)[0]:
        if k0 in label:
            continue
        stack, comp = [k0], []
        label[k0] = k0
        while stack:
            k = stack.pop()
            comp.append(k)
            f = faces[k]
            for a, b in zip(f, f[1:] + f[:1]):
                for j in edge_faces[(min(a, b), max(a, b))]:
                    if j not in label:
                        label[j] = k0
                        stack.append(j)
        if len(comp) > len(best):
            best = comp
    print("shell: %d faces (%d with hair, %d after growing, largest piece %d)" % (
        len(best), ((S["male"]["fcov"] > COVER) | (S["female"]["fcov"] > COVER)).sum(), sel.sum(), len(best)),
        flush=True)
    return [faces[k] for k in sorted(best)]


def lift(s, verts, rings):
    """shell vertex offsets (m) for the skin vertices `verts`: normal x thickness, tapered by the coverage and over
    the RIM_TAPER outermost rings of the shell (rings: edge steps from its border)"""
    t = s["T"] / 100 * np.clip((s["cov"][verts] - TAPER[0]) / (TAPER[1] - TAPER[0]), 0, 1)
    t = np.minimum(t, s["T"] / 100 * np.clip(rings / RIM_TAPER, 0, 1))
    return s["N"][verts] * np.maximum(t, MIN_LIFT)[:, None]


S = {sex: scalp(sex) for sex in ("male", "female")}
FACES = shell_faces(S)
VERTS = sorted({v for f in FACES for v in f})
VIDX = {v: k for k, v in enumerate(VERTS)}
# rim: skin vertices on the shell's border (an edge used by one shell face)
_ec = {}
for f in FACES:
    for a, b in zip(f, f[1:] + f[:1]):
        _ec[(min(a, b), max(a, b))] = _ec.get((min(a, b), max(a, b)), 0) + 1
RINGS = np.full(len(VERTS), np.inf)
for (a, b), n in _ec.items():
    if n == 1:
        RINGS[VIDX[a]] = RINGS[VIDX[b]] = 0
_nb = {}
for a, b in _ec:
    _nb.setdefault(VIDX[a], []).append(VIDX[b])
    _nb.setdefault(VIDX[b], []).append(VIDX[a])
for k in range(1, RIM_TAPER + 1):
    for i in np.nonzero(RINGS == k - 1)[0]:
        for j in _nb[i]:
            RINGS[j] = min(RINGS[j], k)


def shell_uv(P, faces):
    """UVs of the shell's vertices P (n x 3, m; faces: skin vertex index tuples): one island, Blender's angle-based
    unwrap (conformal: no folds where the scalp curves in behind the ears), turned so the face side is up (+v) and seen
    from outside (not mirrored), fitted into the UV square (UV_MARGIN in)"""
    me = bpy.data.meshes.new("shell_uv")
    me.from_pydata(P.tolist(), [], [[VIDX[i] for i in f] for f in faces])
    me.uv_layers.new(name="UVMap")
    ob = bpy.data.objects.new("shell_uv", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.zeros((len(P), 2))
    for l in me.loops:
        uv[l.vertex_index] = me.uv_layers[0].data[l.index].uv
    fl = [[VIDX[i] for i in f] for f in faces]
    area = lambda q: sum(q[k - 1, 0] * q[k, 1] - q[k, 0] * q[k - 1, 1] for k in range(len(q)))
    if sum(area(uv[f]) for f in fl) < 0:
        uv[:, 0] *= -1
    top, front = int(np.argmax(P[:, 2])), int(np.argmin(P[:, 1]))
    d = uv[front] - uv[top]
    a = np.pi / 2 - np.arctan2(d[1], d[0])                       # turn the crown -> forehead direction to +v
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    uv = uv @ R.T
    lo, hi = uv.min(0), uv.max(0)
    uv = (uv - (lo + hi) / 2) * ((1 - 2 * UV_MARGIN) / (hi - lo).max()) + 0.5
    flipped = sum(area(uv[f]) <= 0 for f in fl)
    # conformal stretch: UV area per 3D area, spread over the faces
    a3 = np.array([np.linalg.norm(sum(np.cross(P[f[k - 1]], P[f[k]]) for k in range(len(f)))) / 2 for f in fl])
    a2 = np.array([abs(area(uv[f])) / 2 for f in fl])
    rho = a2 / a3
    print("shell UVs: angle-based unwrap, %d faces mirrored; texel area scale min/median/max %.2f / 1 / %.2f, "
          "%.0f%% of the square used" % (flipped, rho.min() / np.median(rho), rho.max() / np.median(rho),
                                         100 * a2.sum()), flush=True)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return uv


UV_MARGIN = 0.01
OFFS = {sex: lift(S[sex], VERTS, RINGS) for sex in S}
UV = shell_uv(S["male"]["P"][VERTS] / 100, FACES)


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(HAIR_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(HAIR_SLOT) or bpy.data.materials.new(HAIR_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == 5, "Hair slot is %d" % slot
    if "hair" not in me.attributes:
        me.attributes.new("hair", "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    strip(bm)
    assert len(bm.verts) == S["male"]["n_verts"], "%s: %d vertices, the male base has %d" % (
        blend, len(bm.verts), S["male"]["n_verts"])
    lay = bm.verts.layers.int["hair"]
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    shape = bm.verts.layers.shape
    skin = [bm.verts[i] for i in VERTS]                     # before adding vertices
    off = OFFS[sexes[0]]
    new = []
    for k, sv in enumerate(skin):
        v = bm.verts.new(sv.co + Vector(off[k]))
        v[lay] = 1
        for g, w in sv[deform].items():
            v[deform][g] = w
        new.append(v)
    if len(sexes) == 2:                                     # base_shared: follow the skin vertex's Body_Sex
        offf = OFFS["female"]
        for k, (sv, v) in enumerate(zip(skin, new)):
            v[shape["Basis"]] = sv[shape["Basis"]] + Vector(off[k])
            v[shape["Body_Sex"]] = sv[shape["Body_Sex"]] + Vector(offf[k])
    for f in FACES:
        nf = bm.faces.new([new[VIDX[i]] for i in f])
        nf.material_index = slot
        nf.smooth = True
        for l, i in zip(nf.loops, f):
            l[uvl].uv = UV[VIDX[i]]
    bm.to_mesh(me)
    bm.free()
    me.update()
    t = np.linalg.norm(off, axis=1) * 1000
    print("%s: %d verts, %d faces (%d hair verts, lift %.2f..%.2f mm)" % (
        blend, len(me.vertices), len(me.polygons), len(new), t.min(), t.max()), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
