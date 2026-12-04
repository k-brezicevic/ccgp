"""Eyeballs for the three outputs (run after build_rig.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_eyes.py

The low-poly face closes each eye with a slightly recessed surface inside the lid margin (face_build.build_eye). Here
that surface is removed, the lid margin gets an inner rim (a strip running back from the margin onto the eyeball, so
no gap shows between lid and ball), and each eye gets an eyeball: a sphere of radius EYE_R with a corneal bulge,
pole forward, in its own material slot "Eye" (index 2) with its own 0-1 UV square (azimuthal map around the front
pole: the centre of the square is the pupil, see build_textures.eye_texture).

Placement from the head close-ups (face_landmarks.json): the ball centre at the iris centre of the front photo
(front.iris), its corneal apex at the front of the cornea in the side photo (side.cornea_front). The face was built
from a visual hull, which fills the eye sockets up to the nose-bridge profile (the inner eye corner ended up ~1 cm in
front of the cornea), so the lids are fitted to the ball: the lid margin goes onto the landmark ellipse of
face_build.build_eye (x, z; the female gets her own landmarks' ellipse, the vertices keep their places along it) and
in depth onto the ball, GAP outside it, blending to the canthus depth of the side photo (side.eye_outer) beyond the
ball's outline. The change is carried outward over the next rings (LID_FALLOFF: lid thickness, crease, orbital rim,
orbit edge). Male and female each get their own placement; in base_shared the Body_Sex morph target moves
the ball from the male to the female position, joint-compensated like the rest of the mesh (build_rig.py): the
eyeballs follow the head bone (weight 1), the rim copies the lid margin's weights.

The same vertices and faces are removed and added in all three files, so they keep one topology. Eye geometry is
marked by the point attribute "eye" (1 eyeball, 2 lid rim); a rerun removes it first, and the lid fit has absolute
targets (a rerun moves nothing), so the step can be repeated. It removes the brow and lash cards and the hair shell too
(build_brows.py, build_lashes.py, build_hair.py: run after this).
The FBX files are re-exported.
"""
import json
import math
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

EYE_R = 0.0120          # m, eyeball radius (adult ~12 mm)
CORNEA = (C.EYE_IRIS_DEG, 0.0010)  # corneal bulge: angular radius (deg, = the iris edge in the texture), apex height (m)
GAP = 0.0003            # lid margin outside the ball
RIM_IN = 0.0004         # the rim's inner edge: this far inside the ball surface (tucked in, no gap)
SEG, RINGS = 24, 16     # eyeball resolution
RING_POW = 1.35         # ring spacing: denser at the front (iris, cornea)
UV_POW = C.EYE_UV_POW   # UV radius = 0.5 (theta / pi)^UV_POW: more texels for the iris
CORNEA_AHEAD = 0.0005   # corneal apex in front of the visible iris edge in the side photo
LID_FALLOFF = (1.0, 0.65, 0.3, 0.08)   # lid fit carried outward: lid thickness, crease, orbital rim, orbit edge
EYE_SLOT = "Eye"
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))


def ball_radius(theta):
    """radius of the eyeball surface at angle theta from the front axis (corneal bulge, smooth to 0 at its edge)"""
    tc, h = math.radians(CORNEA[0]), CORNEA[1]
    t = np.clip((np.cos(theta) - math.cos(tc)) / (1 - math.cos(tc)), 0, 1)
    return EYE_R + h * t * t * (3 - 2 * t)


def eye_ellipse_r(sex, P):
    """normalized radius in the lid-margin ellipse of face_build.build_eye (1 = on the margin), both eyes; P in m"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    f = HEAD.head_model(sex, lm)["face"]
    eo, ei = f["eye_outer"], f["eye_inner"]
    cx, cz = (eo[0] + ei[0]) / 2, (eo[1] + ei[1]) / 2
    a = abs(eo[0] - ei[0]) / 2
    t = math.atan2(eo[1] - ei[1], eo[0] - ei[0])
    up, dn = f["lid_top"] - cz, cz - f["lid_bottom"]
    dx, dz = np.abs(P[:, 0]) * 100 - cx, P[:, 2] * 100 - cz
    x0 = dx * math.cos(t) + dz * math.sin(t)
    z0 = -dx * math.sin(t) + dz * math.cos(t)
    r = np.hypot(x0 / a, z0 / np.where(z0 > 0, up, dn))
    return np.where(P[:, 1] * 100 < f["eye_outer_y"] + 1.0, r, 9.0)


def strip(bm, r_male):
    """remove old eye geometry and the eye surface: faces whose vertices all lie on or inside the lid margin
    (r_male: ellipse radius per vertex of the male mesh, same order). -> remaining vertex count"""
    bm.verts.ensure_lookup_table()
    old = [v for v in bm.verts if any(l is not None and v[l] > 0 for l in
                                      [bm.verts.layers.int.get(n) for n in ("eye", "brow", "lash", "hair")])]
    inside = set(i for i in np.nonzero(r_male < 1.001)[0])
    faces = [f for f in bm.faces if all(v.index in inside for v in f.verts) and not any(v in old for v in f.verts)]
    bmesh.ops.delete(bm, geom=old, context="VERTS")
    bmesh.ops.delete(bm, geom=faces, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return len(bm.verts)


def margin_loops(bm):
    """the two lid-margin boundary loops (ordered vertex indices), right eye (+x) first"""
    bnd = [e for e in bm.edges if e.is_boundary]
    nb = {}
    for e in bnd:
        a, b = e.verts
        nb.setdefault(a.index, []).append(b.index)
        nb.setdefault(b.index, []).append(a.index)
    loops, seen = [], set()
    for s in nb:
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [n for n in nb[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        k = loop.index(min(loop))                        # canonical: start at the lowest index, towards the lower
        loop = loop[k:] + loop[:k]                       # neighbour (the walk direction depends on edge order)
        if loop[-1] < loop[1]:
            loop = loop[:1] + loop[1:][::-1]
        loops.append(loop)
    assert len(loops) == 2 and all(len(l) == len(loops[0]) for l in loops), \
        "expected 2 lid-margin loops, got %s" % [len(l) for l in loops]
    xs = [np.mean([bm.verts[i].co.x for i in l]) for l in loops]
    return loops if xs[0] > xs[1] else loops[::-1]


def face_marks(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    return HEAD.head_model(sex, lm)["face"]


def place(sex, side):
    """eyeball centre (m) from the photos: x, z at the iris centre of the front close-up (face_landmarks.json
    front.iris, both eyes averaged), depth from the front of the cornea in the side close-up (side.cornea_front:
    the visible iris edge; the corneal apex is CORNEA_AHEAD in front of it)"""
    f = face_marks(sex)
    apex = f["cornea_front_y"] - CORNEA_AHEAD * 100
    return np.array([side * f["iris"][0], apex + (EYE_R + CORNEA[1]) * 100, f["iris"][1]]) / 100


def lid_depth(M, c, corner):
    """lid margin depth (y, m) for margin points M (x, z kept): on the ball (GAP outside) where the ball is behind
    them, blending towards `corner` (m in front of the ball centre: the canthi, from the side close-up's outer eye
    corner) beyond the ball's outline"""
    rho = np.hypot(M[:, 0] - c[0], M[:, 2] - c[2])
    rg = EYE_R + GAP
    on_ball = np.sqrt(np.maximum(rg * rg - rho * rho, 0))
    t = np.clip((rho - 0.75 * EYE_R) / (1.25 * EYE_R - 0.75 * EYE_R), 0, 1)
    return c[1] - on_ball - corner * t * t * (3 - 2 * t)


def rings(bm, loops, eye_free):
    """vertex layers around the lid margins (breadth-first over the mesh edges): [margin, 1 ring out, ...]"""
    layers = [sorted(set(i for l in loops for i in l))]
    seen = set(layers[0])
    for _ in range(len(LID_FALLOFF)):
        nxt = set()
        for i in layers[-1]:
            for e in bm.verts[i].link_edges:
                j = e.other_vert(bm.verts[i]).index
                if j not in seen and eye_free[j]:
                    nxt.add(j)
        seen |= nxt
        layers.append(sorted(nxt))
    return layers


def lid_ellipse(sex):
    """the lid-margin ellipse of face_build.build_eye for that sex's landmarks: (cx, cz, a, up, dn, tilt), cm"""
    f = face_marks(sex)
    eo, ei = f["eye_outer"], f["eye_inner"]
    return ((eo[0] + ei[0]) / 2, (eo[1] + ei[1]) / 2, abs(eo[0] - ei[0]) / 2, f["lid_top"] - (eo[1] + ei[1]) / 2,
            (eo[1] + ei[1]) / 2 - f["lid_bottom"], math.atan2(eo[1] - ei[1], eo[0] - ei[0]))


def ellipse_param(E, M):
    """margin points (m) -> angle parameter on ellipse E (|x|: both eyes)"""
    cx, cz, a, up, dn, t = E
    dx, dz = np.abs(M[:, 0]) * 100 - cx, M[:, 2] * 100 - cz
    x0 = dx * math.cos(t) + dz * math.sin(t)
    z0 = -dx * math.sin(t) + dz * math.cos(t)
    return np.arctan2(z0 / np.where(z0 > 0, up, dn), x0 / a)


def ellipse_xz(E, u, side):
    cx, cz, a, up, dn, t = E
    x0, s = a * np.cos(u), np.sin(u)
    z0 = np.where(s > 0, up, dn) * s
    return np.stack([side * (cx + x0 * math.cos(t) - z0 * math.sin(t)), cz + x0 * math.sin(t) + z0 * math.cos(t)], 1) / 100


def fit_lids(P, layers, eyes, corner, nb, E, u):
    """change (n x 3, m) that puts the lid margins on the landmark ellipse E (x, z; u: each margin vertex's
    parameter on the male template's ellipse) and onto the balls (depth), carried outward ring by ring
    (LID_FALLOFF: fraction of the neighbouring inner ring's mean change)"""
    D = np.zeros_like(P)
    for e, side, ue in zip(eyes, (1, -1), u):
        M = P[e["loop"]].copy()
        M[:, [0, 2]] = ellipse_xz(E, ue, side)
        M[:, 1] = lid_depth(M, e["centre"], corner)
        D[e["loop"]] = M - P[e["loop"]]
    done = set(layers[0])
    for k, layer in enumerate(layers[1:]):
        for i in layer:
            inner = [j for j in nb[i] if j in done]
            D[i] = LID_FALLOFF[k] * D[inner].mean(0)
        done |= set(layer)
    return D


def ball_geometry():
    """unit-free eyeball: vertex directions + radii (pole at -Y), faces, per-corner UVs"""
    th = [math.pi * (i / RINGS) ** RING_POW for i in range(1, RINGS)]
    th = np.array(th)
    phi = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    dirs, theta, ph = [(0.0, -1.0, 0.0)], [0.0], [0.0]
    for t in th:
        for p in phi:
            dirs.append((math.sin(t) * math.cos(p), -math.cos(t), math.sin(t) * math.sin(p)))
            theta.append(t)
            ph.append(p)
    dirs.append((0.0, 1.0, 0.0)); theta.append(math.pi); ph.append(0.0)
    dirs, theta, ph = np.array(dirs), np.array(theta), np.array(ph)
    pts = dirs * ball_radius(theta)[:, None]
    back = len(dirs) - 1
    ring = lambda i, j: 1 + i * SEG + (j % SEG)
    faces, uvs = [], []

    def uv(t, p):
        rr = 0.5 * (t / math.pi) ** UV_POW
        return (0.5 + rr * math.cos(p), 0.5 + rr * math.sin(p))
    for j in range(SEG):                                  # front fan
        p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
        faces.append((0, ring(0, j), ring(0, j + 1)))
        uvs.append((uv(0, 0), uv(th[0], p0), uv(th[0], p1)))
    for i in range(RINGS - 2):
        for j in range(SEG):
            p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
            faces.append((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)))
            uvs.append((uv(th[i], p0), uv(th[i + 1], p0), uv(th[i + 1], p1), uv(th[i], p1)))
    for j in range(SEG):                                  # back fan
        p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
        faces.append((back, ring(RINGS - 2, j + 1), ring(RINGS - 2, j)))
        uvs.append((uv(math.pi, (p0 + p1) / 2), uv(th[-1], p1), uv(th[-1], p0)))
    return pts, faces, uvs


def rim_points(M, c):
    """inner rim: each margin vertex pulled toward the ball centre to RIM_IN inside the ball surface"""
    d = M - c
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    u = d / dist
    th = np.arccos(np.clip(-u[:, 1], -1, 1))
    return c + u * (ball_radius(th) - RIM_IN)[:, None]


# ------------------------------------------------------------------ geometry from the male and female meshes
def mesh_copy(blend, obj):
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, blend + ".blend")) as (src, dst):
        dst.objects = [obj]
    return dst.objects[0]


male = mesh_copy("male_base", "male_base")
P_male = np.array([v.co for v in male.data.vertices])
old_eye = np.zeros(len(P_male), bool)                 # eye, brow, lash and hair geometry of an earlier run
for name in ("eye", "brow", "lash", "hair"):
    lay = male.data.attributes.get(name)
    if lay:
        old_eye |= np.array([d.value for d in lay.data]) > 0
R_MALE = np.where(old_eye, 9.0, eye_ellipse_r("male", P_male))
print("eye surface: %d vertices on or inside the lid margins (male template)" % (R_MALE < 1.001).sum(), flush=True)

geo = {}
LAYERS = NB = U = None
for sex, ob in (("male", male), ("female", mesh_copy("female_base", "female_base"))):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    n = strip(bm, R_MALE)
    loops = margin_loops(bm)
    P = np.array([v.co for v in bm.verts])
    if LAYERS is None:                        # same topology for both: from the male
        lay = bm.verts.layers.int.get("eye")
        free = [lay is None or v[lay] == 0 for v in bm.verts]
        LAYERS = rings(bm, loops, free)
        NB = {v.index: [e.other_vert(v).index for e in v.link_edges] for v in bm.verts}
    bm.free()
    f = face_marks(sex)
    eyes = [dict(loop=loop, centre=place(sex, side)) for loop, side in zip(loops, (1, -1))]
    corner = (eyes[0]["centre"][1] * 100 - f["eye_outer_y"]) / 100
    if sex == "male":                         # margin vertex positions along the lid ellipse: the male template's
        U = [ellipse_param(lid_ellipse("male"), P[l]) for l in loops]
    D = fit_lids(P, LAYERS, eyes, corner, NB, lid_ellipse(sex), U)
    P = P + D
    for e in eyes:
        e["rim"] = rim_points(P[e["loop"]], e["centre"])
    geo[sex] = dict(n=n, eyes=eyes, D=D)
    for e, side in zip(eyes, "rl"):
        d = np.linalg.norm(P[e["loop"]] - e["centre"], axis=1)
        dl = D[e["loop"], 1] * 100
        print("%s eye %s: centre %s cm, canthi %.2f cm in front of it; lid margin moved %.2f..%.2f cm in depth (up to %.2f cm sideways / up-down), now "
              "%.2f-%.2f cm from the centre" % (sex, side, np.round(e["centre"] * 100, 2), corner * 100, dl.min(), dl.max(),
                                              np.abs(D[e["loop"]][:, [0, 2]]).max() * 100,
                                              d.min() * 100, d.max() * 100), flush=True)
    print("   lid fit rings: %s verts, max change per ring %s cm" % (
        [len(l) for l in LAYERS], [round(float(np.linalg.norm(D[l], axis=1).max() * 100), 2) for l in LAYERS]), flush=True)
assert geo["male"]["n"] == geo["female"]["n"]
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)

BALL_P, BALL_F, BALL_UV = ball_geometry()
J = json.load(open(os.path.join(C.WORK, "rig_joints.json")))["joints"]
OFF = {b: np.array(J["female"][b]) - np.array(J["male"][b]) for b in J["male"]}


def eye_points(sex):
    """new vertices (rims, then balls) in that sex's rest pose"""
    out = []
    for e in geo[sex]["eyes"]:
        out.append(e["rim"])
    for e in geo[sex]["eyes"]:
        out.append(e["centre"] + BALL_P)
    return np.concatenate(out)


# ------------------------------------------------------------------ write the three files
def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(EYE_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(EYE_SLOT) or bpy.data.materials.new(EYE_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == 2, "Eye slot is %d" % slot
    if "eye" not in me.attributes:
        me.attributes.new("eye", "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    n = strip(bm, R_MALE)
    assert n == geo["male"]["n"]
    loops = [e["loop"] for e in geo[sexes[0]]["eyes"]]
    assert [l for l in margin_loops(bm)] == loops, "lid margins differ from the template"
    bm.verts.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    mverts = [[bm.verts[i] for i in loop] for loop in loops]     # references: new vertices may reuse freed slots
    shape = bm.verts.layers.shape
    moved = np.nonzero(np.abs(geo["male"]["D"]).max(1) + np.abs(geo["female"]["D"]).max(1) > 0)[0]
    for i in moved:                                           # lids onto the balls
        v = bm.verts[i]
        v.co += Vector(geo[sexes[0]]["D"][i])
        if len(sexes) == 2:                                   # base_shared: Basis = male, Body_Sex += female change
            v[shape["Basis"]] = v.co.copy()
            v[shape["Body_Sex"]] += Vector(geo["female"]["D"][i])
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    eye_lay = bm.verts.layers.int["eye"]
    Pn = eye_points(sexes[0])
    new = [bm.verts.new(Vector(p)) for p in Pn]
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    head = ob.vertex_groups["head"].index
    k = 0
    rim_of = []
    for loop in mverts:                                       # rims: weights / UVs from the margin
        rim_of.append(new[k:k + len(loop)])
        for mv, v in zip(loop, new[k:k + len(loop)]):
            for g, w in mv[deform].items():
                v[deform][g] = w
            v[eye_lay] = 2
        k += len(loop)
    balls = []
    for _ in loops:
        balls.append(new[k:k + len(BALL_P)])
        for v in balls[-1]:
            v[deform][head] = 1.0
            v[eye_lay] = 1
        k += len(BALL_P)
    for loop, rim in zip(mverts, rim_of):                     # rim quads, winding against the neighbouring face
        for j in range(len(loop)):
            a, b = loop[j], loop[(j + 1) % len(loop)]
            ra, rb = rim[j], rim[(j + 1) % len(loop)]
            e = bm.edges.get((a, b))
            nf = e.link_faces[0]
            lp = [l for l in nf.loops if l.vert == a][0]
            quad = (b, a, ra, rb) if lp.link_loop_next.vert == b else (a, b, rb, ra)
            f = bm.faces.new(quad)
            f.material_index = nf.material_index
            f.smooth = nf.smooth
            uv = {l.vert: l[uvl].uv.copy() for l in nf.loops}
            for l in f.loops:
                src = l.vert if l.vert in (a, b) else (a if l.vert == ra else b)
                l[uvl].uv = uv[src]
    for ball in balls:                                        # eyeball faces, outward
        for fv, fuv in zip(BALL_F, BALL_UV):
            f = bm.faces.new([ball[i] for i in fv])
            f.material_index = slot
            f.smooth = True
            for l, t in zip(f.loops, fuv):
                l[uvl].uv = t
    if len(sexes) == 2:                                       # base_shared: Body_Sex, joint-compensated
        Pf = eye_points("female")
        basis, sk = shape["Basis"], shape["Body_Sex"]
        for v, pm, pf in zip(new, Pn, Pf):
            skin = sum((w * OFF[ob.vertex_groups[g].name] for g, w in v[deform].items()), np.zeros(3))
            v[basis] = Vector(pm)
            v[sk] = Vector(pf - skin)
    bm.normal_update()
    flipped = 0
    for ball, eye in zip(balls, geo[sexes[0]]["eyes"]):
        for f in {f for v in ball for f in v.link_faces}:
            if f.normal.dot(f.calc_center_median() - Vector(eye["centre"])) < 0:
                f.normal_flip()
                flipped += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("%s: %d verts, %d faces (%d eye verts; %d ball faces flipped)" %
          (blend, len(me.vertices), len(me.polygons), len(Pn), flipped), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
