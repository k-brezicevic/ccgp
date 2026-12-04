"""Mouth interior for the three outputs: the closed mouth opened along the lip line, a mouth bag, teeth and a tongue
(run after build_ears.py, before build_expressions.py and build_textures.py).

  blender -b --factory-startup -P scripts/build_mouth.py
  env: MOUTH_REMOVE=1 (only undo an earlier run: e.g. before re-running build_lips.py)

The low-poly mouth is closed by a strip of quads between the upper and the lower lip edge (face_build.build_mouth,
build_lips.py: its interior vertices are the point attribute "mouth_in"). Here
  1. the strip is cut along its middle row (equally many edge rings from the upper and the lower lip edge; the mouth
     corners stay joined): the upper half stays on the upper lip, the lower half on the lower one, GAP apart (the
     mouth looks closed; the jawOpen morph target of build_expressions.py opens it). Point attribute "mouth": 5 on
     the upper side of the cut, 6 on the lower side.
  2. a mouth bag continues from the cut: rings around the mouth's axis (an ellipse per ring: BAG_D behind the lip
     line, BAG_H up / down, wide enough to hold the teeth with BAG_CLEAR to spare), closed at the back; each ring
     vertex is kept SKIN_CLEAR inside the skin (pulled in along the ray from the ring's centre). "mouth" 1.
  3. teeth: an upper and a lower dental arch, each a band along a U-shaped curve (a quarter ellipse ARCH_A x ARCH_B
     at the front, then straight back, ARCH_DIV deg apart), the teeth's sizes (UPPER / LOWER: width along the arch,
     crown height, thickness, incisal / occlusal edge) after average adult dentitions, notched between the teeth;
     gums GUM high above the crowns. The upper incisors INCISOR_BACK behind the front of the lips; the lower arch
     behind the upper one (the front teeth overlap OVERBITE in height, the back teeth BITE_GAP apart). TEETH_SCALE
     per sex. "mouth" 2 (upper), 3 (lower).
  4. a tongue: a flattened ellipsoid on the floor of the mouth, its tip behind the lower incisors, narrowed until it
     clears the lower teeth. "mouth" 4.
All new faces are in the material slot "Mouth" (index 6) with their own 0-1 UV square (bag [0, .5] x [0, .5], tongue
[.5, 1] x [0, .5], lower teeth [0, 1] x [.5, .75], upper [0, 1] x [.75, 1]; u along the arch in units of teeth: the
tooth boundaries at k / 14, see build_textures.mouth_texture); weighted to the head bone. Each sex gets its own
geometry (their own lips and landmarks); in base_shared the Body_Sex morph target moves the new vertices from the
male to the female place, joint-compensated (as build_eyes.py). A rerun first undoes the last one (the cut welded,
the bag, teeth and tongue removed). Expression morph targets (build_expressions.py) are removed: run it after this.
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
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import head as HEAD  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

GAP = 0.02              # cm between the upper and the lower side of the cut ...
GAP_TAPER = 0.4         # cm: ... faded out over this distance from the corners (the strip's rows lie closer there)
BAG_D = (0.12, 0.45, 1.1, 2.1, 3.2, 4.2, 5.0)    # cm behind the lip line: the bag's rings ...
BAG_H = ((0.10, 0.9, 1.55, 1.85, 1.85, 1.65, 1.2),     # ... their half-height up ...
         (0.10, 0.9, 1.65, 1.95, 1.95, 1.75, 1.3))     # ... and down
BAG_W = (1.0, 1.05, 1.1, 1.15, 1.15, 1.1, 1.0)   # x the mouth's half-width at least ...
BAG_CLEAR = 0.3         # cm: ... and this much outside the teeth (and below the tongue)
BAG_P = 3.5             # the rings' shape: superellipse |x / w|^p + |z / h|^p = 1 (boxier than an ellipse: the back
                        # teeth's gums reach out sideways)
BAG_CAP = 0.5           # cm: the cap's centre behind the last ring
SKIN_CLEAR = 0.15       # cm: the bag this far inside the skin at least
TEETH_SCALE = {"male": 1.0, "female": 0.92}
INCISOR_BACK = 0.85     # cm: the upper incisors' front surface behind the front of the lips (at the lip line) ...
TEETH_SKIN = 0.2        # cm: ... further back if needed to keep this far from the skin
ARCH_A, ARCH_B = 2.35, 1.55   # cm: the upper arch's front (quarter ellipse through the band's centre) ...
ARCH_DIV = 8.0          # deg: ... then straight back, the two sides diverging this much
LOWER_IN = (0.25, 0.1)  # cm: the lower arch's ellipse narrower / shallower than the upper one
OVERJET = 0.05          # cm between the upper incisors' back and the lower incisors' front
OVERBITE = (0.12, 0.08)  # cm: the upper incisal edge below the lip line, the lower one above it (front teeth) ...
BITE_GAP = 0.02         # cm: ... the back teeth's edges this far above / below it
FRONT = (1.6, 2.2)      # cm along the arch: the front teeth's overlap fades out between these
GUM = 0.55              # cm: gums above the crowns (below, on the lower arch)
GUM_OUT = 0.06          # cm: the gums thicker than the crowns' base
NOTCH = (0.82, 0.07)    # between two teeth: the crown's thickness x this, its edge this much (cm) towards the gum
SEG_PER_TOOTH = 4
# per tooth from the centre: width along the arch, crown height, thickness, edge half-width (x thickness)
UPPER = ((0.85, 1.05, 0.70, 0.12), (0.66, 0.90, 0.62, 0.14), (0.77, 1.00, 0.80, 0.16), (0.70, 0.82, 0.90, 0.34),
         (0.66, 0.78, 0.90, 0.36), (1.02, 0.72, 1.10, 0.40), (0.92, 0.68, 1.05, 0.40))
LOWER = ((0.52, 0.90, 0.58, 0.12), (0.58, 0.92, 0.60, 0.13), (0.68, 1.05, 0.75, 0.16), (0.70, 0.85, 0.78, 0.32),
         (0.72, 0.80, 0.82, 0.36), (1.10, 0.75, 1.05, 0.40), (1.05, 0.70, 1.00, 0.40))
TONGUE = dict(back=0.12, length=4.4, width=1.75, top=0.3, rise=0.12, bottom=1.25, tip=0.55)  # cm: tip behind the
# lower incisors, length, half-width, top below the lip line (front; rising towards the back), bottom below it,
# the tip's half-width as a fraction
TONGUE_RES = (16, 10)   # around, along
MOUTH_SLOT = "Mouth"
SLOT_INDEX = 6
KEEP_KEYS = ("Basis", "Body_Sex")
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
REMOVE = bool(os.environ.get("MOUTH_REMOVE"))


def smooth(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def face_marks(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    return HEAD.head_model(sex, lm)["face"]


# ------------------------------------------------------------------ undo / cut
def strip_old(bm):
    """undo an earlier run: the bag, teeth and tongue removed, the cut welded (the lower side onto the upper)"""
    lay = bm.verts.layers.int.get("mouth")
    if lay is None:
        return 0
    parts = [v for v in bm.verts if v[lay] in (1, 2, 3, 4)]
    bmesh.ops.delete(bm, geom=parts, context="VERTS")
    up = [v for v in bm.verts if v[lay] == 5]
    lo = [v for v in bm.verts if v[lay] == 6]
    dz = bm.verts.layers.float.get("mouth_dz")
    if up:
        kd = KDTree(len(up))
        for i, v in enumerate(up):
            kd.insert(v.co, i)
        kd.balance()
        shapes = list(bm.verts.layers.shape.values())
        for v in up:                                  # back to the closed position (the cut moved them up)
            h = v[dz] if dz is not None else GAP / 200
            v.co.z -= h
            for s in shapes:
                v[s].z -= h
        for v in lo:
            u = up[kd.find(v.co)[1]]
            v.co = u.co.copy()
            for s in shapes:
                v[s] = u[s].copy()
        bmesh.ops.remove_doubles(bm, verts=up + lo, dist=1e-7)
    for v in bm.verts:
        v[lay] = 0
        if dz is not None:
            v[dz] = 0.0
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.index_update()
        seq.ensure_lookup_table()
    return len(parts)


def strip_rows(bm):
    """the closed mouth's strip: its rim (the lips' edges) split at the corners into the upper and the lower path,
    the ring distance of each interior vertex from both -> (corners, upper path, lower path, d_up, d_lo, inside)"""
    mi = bm.verts.layers.int["mouth_in"]
    inside = {v for v in bm.verts if v[mi]}
    strip = {f for f in bm.faces if any(v in inside for v in f.verts)}
    rim = {w for v in inside for e in v.link_edges for w in [e.other_vert(v)] if w not in inside}
    nb = {v: [] for v in rim}
    for f in strip:
        for e in f.edges:
            a, b = e.verts
            if a in rim and b in rim and b not in nb[a]:
                nb[a].append(b)
                nb[b].append(a)
    assert all(len(n) == 2 for n in nb.values()), "the lips' edge is not one loop"
    c_pos = max(rim, key=lambda v: v.co.x)
    c_neg = min(rim, key=lambda v: v.co.x)
    paths = []
    for first in nb[c_pos]:
        path, prev, cur = [], c_pos, first
        while cur is not c_neg:
            path.append(cur)
            prev, cur = cur, [n for n in nb[cur] if n is not prev][0]
        paths.append(path)
    zs = []
    for path in paths:                                  # the upper lip's edge: the skin beside it lies higher
        out = [w for v in path for e in v.link_edges for w in [e.other_vert(v)] if w not in inside and w not in rim]
        zs.append(np.mean([w.co.z for w in out]))
    up, lo = (paths[0], paths[1]) if zs[0] > zs[1] else (paths[1], paths[0])

    def dist(src):
        d = {v: 0 for v in src}
        front = list(src)
        while front:
            nxt = []
            for v in front:
                for e in v.link_edges:
                    w = e.other_vert(v)
                    if w in inside and w not in d:
                        d[w] = d[v] + 1
                        nxt.append(w)
            front = nxt
        return d
    return (c_pos, c_neg), up, lo, dist(up), dist(lo), inside, strip


def cut(bm, gap_cm):
    """cut the strip along its middle row (corner to corner); the two sides GAP apart -> the opening as a loop of
    vertices (corner +x, upper side to -x, corner -x, lower side to +x) and each one's angle (0 .. 2 pi)"""
    sl = bm.faces.layers.int.get("_mside") or bm.faces.layers.int.new("_mside")   # (new layers invalidate element
    lay = bm.verts.layers.int.get("mouth") or bm.verts.layers.int.new("mouth")     # references: made first)
    lz = bm.verts.layers.float.get("mouth_dz") or bm.verts.layers.float.new("mouth_dz")
    (cp, cn), up, lo, du, dl, inside, strip = strip_rows(bm)
    mid = [v for v in inside if du.get(v) == dl.get(v)]
    assert mid, "no middle row in the mouth's strip"
    ms, path = set(mid), [cp]                         # walk the row from the +x corner (topology, not x: the
    while len(path) <= len(mid):                      # female's row is not monotonic in x)
        nxt = [e.other_vert(path[-1]) for e in path[-1].link_edges if e.other_vert(path[-1]) in ms
               and e.other_vert(path[-1]) not in path]
        assert len(nxt) == 1, "the strip's middle row is not a path"
        path.append(nxt[0])
    assert cn in [e.other_vert(path[-1]) for e in path[-1].link_edges], "the middle row does not end at the corner"
    mid = path[1:]
    path.append(cn)
    edges = []
    for a, b in zip(path[:-1], path[1:]):
        e = bm.edges.get((a, b))
        assert e is not None, "the strip's middle row is not a path (%.2f, %.2f cm)" % (a.co.x * 100, b.co.x * 100)
        edges.append(e)
    side = {}
    for f in strip:                                     # +1 upper half, -1 lower half
        s = sum((du.get(v, 99) < dl.get(v, 99)) - (dl.get(v, 99) < du.get(v, 99)) + (v in up) - (v in lo)
                for v in f.verts)
        side[f] = 1 if s > 0 else -1
    for f, s in side.items():
        f[sl] = s
    at = {v: v.co.copy() for v in mid}
    run = np.concatenate([[0], np.cumsum([(b.co - a.co).length * 100 for a, b in zip(path[:-1], path[1:])])])
    half = {v: GAP / 200 * float(smooth(0, GAP_TAPER, min(run[k + 1], run[-1] - run[k + 1])))
            for k, v in enumerate(mid)}                 # the cut's half-gap (m) per vertex
    bmesh.ops.split_edges(bm, edges=edges)
    shapes = list(bm.verts.layers.shape.values())
    sverts = list({v for f in strip for v in f.verts})
    ups, los = [], []
    for v0 in mid:                  # each middle vertex now has a twin at its place: the one on the upper half's faces
        pair = [v for v in sverts if (v.co - at[v0]).length < 1e-9]       # is the upper side
        assert len(pair) == 2, "the cut left %d vertices at %.2f cm" % (len(pair), at[v0].x * 100)
        s0 = sum(f[sl] for f in pair[0].link_faces if f in side)
        u, l = (pair[0], pair[1]) if s0 > 0 else (pair[1], pair[0])
        ups.append(u)
        los.append(l)
        u[lay], l[lay] = 5, 6
        u[lz] = l[lz] = h = half[v0] * gap_cm / GAP
        u.co.z += h
        l.co.z -= h
        for s in shapes:
            u[s].z += h
            l[s].z -= h
    bm.verts.index_update()                           # one vertex order in the three files: split_edges keeps the
    key = {v: v.index for v in bm.verts}              # old vertex on either side; the upper side takes the old index
    for k, (u, l) in enumerate(zip(ups, los)):     # the new (lower) ones in the row's order: split_edges makes
        key[u], key[l] = min(u.index, l.index), len(bm.verts) + k          # them in a different order per mesh
    loop = [cp] + ups + [cn] + los[::-1]

    def arc(vs):
        d = np.concatenate([[0], np.cumsum([(b.co - a.co).length for a, b in zip(vs[:-1], vs[1:])])])
        return d / d[-1]
    th = np.concatenate([math.pi * arc([cp] + ups + [cn])[:-1], math.pi + math.pi * arc([cn] + los[::-1] + [cp])[:-1]])
    rank = {v: i for i, v in enumerate(sorted(bm.verts, key=lambda v: key[v]))}
    li, ui, oi = [rank[v] for v in loop], [rank[v] for v in ups], [rank[v] for v in los]
    bm.verts.sort(key=lambda v: key[v])               # (moves the vertices' data: references made before point
    for seq in (bm.verts, bm.edges, bm.faces):        # elsewhere after it; fetched again by index)
        seq.index_update()
        seq.ensure_lookup_table()
    V = bm.verts
    return [V[i] for i in li], th, [V[i] for i in ui], [V[i] for i in oi]


# ------------------------------------------------------------------ teeth
class Arch:
    """a dental arch's band centre: quarter ellipse (a x b) at the front, then straight back; arc length a from the
    midline (+ towards +x)"""

    def __init__(self, a, b, y0, length):
        n = 400
        ph = np.linspace(0, math.pi / 2, n)
        xs, ys = a * np.sin(ph), b * (1 - np.cos(ph))
        d = math.radians(ARCH_DIV / 2)
        t = np.linspace(0, length, n)[1:]
        xs = np.concatenate([xs, a + t * math.sin(d)])
        ys = np.concatenate([ys, b + t * math.cos(d)])
        seg = np.hypot(np.diff(xs), np.diff(ys))
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.xs, self.ys, self.y0 = xs, ys + y0, y0

    def at(self, a):
        """centre point (x, y) and the outward normal at arc length a (signed)"""
        sg = 1.0 if a >= 0 else -1.0
        s = abs(a)
        x = np.interp(s, self.s, self.xs)
        y = np.interp(s, self.s, self.ys)
        x1 = np.interp(s + 1e-3, self.s, self.xs)
        y1 = np.interp(s + 1e-3, self.s, self.ys)
        tx, ty = x1 - x, (y1 - y) * sg                       # d/da (a < 0: mirrored, traversed towards the front)
        nn = math.hypot(tx, ty)
        tx, ty = tx / nn, ty / nn
        return np.array([sg * x, y]), np.array([ty, -tx])


def arch_samples(teeth, scale):
    """arc positions along one side of an arch (centre -> back): per sample (arc, tooth, fraction in it)"""
    out, a = [], 0.0
    for j, (w, h, t, e) in enumerate(teeth):
        for k in range(SEG_PER_TOOTH):
            out.append((a + w * scale * k / SEG_PER_TOOTH, j, k / SEG_PER_TOOTH))
        a += w * scale
    out.append((a, len(teeth) - 1, 1.0))
    return out


def teeth_mesh(arch, teeth, scale, z_edge, upper):
    """one arch as a closed band -> vertices (cm), faces, per-face-corner UVs"""
    sgn = 1.0 if upper else -1.0
    side = arch_samples(teeth, scale)
    samples = [(-a, j, f) for a, j, f in side[::-1] if a > 0] + [(a, j, f) for a, j, f in side]
    V, F, UV = [], [], []
    vs_sec = (1.0, 0.72, 0.52, 0.48, 0.28, 0.0)
    v0 = 0.75 if upper else 0.5
    sections = []
    for a, j, f in samples:
        w, h, t, e = [x * scale for x in teeth[j][:3]] + [teeth[j][3]]
        b = f in (0.0, 1.0)
        notch = 1.0 - (1.0 - NOTCH[0]) * b
        dz_notch = NOTCH[1] * scale * b
        c, n = arch.at(a)
        ze = z_edge(abs(a))
        g = GUM * scale
        sec = [(t / 2 + GUM_OUT, h + g), (t / 2 * notch, h), (e * t * notch, dz_notch), (-e * t * notch, dz_notch),
               (-t / 2 * notch, h), (-t / 2 - GUM_OUT, h + g)]
        k0 = len(V)
        for off, dz in sec:
            V.append((c[0] + n[0] * off, c[1] + n[1] * off, ze + sgn * dz))
        u = 0.5 + math.copysign((j + f) / 14.0, a)
        sections.append((k0, u))
    m = len(vs_sec)
    for (k0, u0), (k1, u1) in zip(sections[:-1], sections[1:]):
        for i in range(m):
            i2 = (i + 1) % m
            F.append((k0 + i, k1 + i, k1 + i2, k0 + i2))
            if i == m - 1:                                    # the gum's top: gum colour
                UV.append(((u0, v0 + 0.25 * 0.98), (u1, v0 + 0.25 * 0.98), (u1, v0 + 0.25 * 0.98),
                           (u0, v0 + 0.25 * 0.98)))
            else:
                UV.append(((u0, v0 + 0.25 * vs_sec[i]), (u1, v0 + 0.25 * vs_sec[i]), (u1, v0 + 0.25 * vs_sec[i2]),
                           (u0, v0 + 0.25 * vs_sec[i2])))
    for k0, u in (sections[0], sections[-1]):                 # end caps
        F.append((k0 + 0, k0 + 1, k0 + 4, k0 + 5))
        UV.append(((u, v0 + 0.245),) * 4)
        F.append((k0 + 1, k0 + 2, k0 + 3, k0 + 4))
        UV.append(((u, v0 + 0.125),) * 4)
    return np.array(V), F, UV


def tongue_mesh(c_tip, width, length, z_top, z_bot, rise, tip):
    """a flattened ellipsoid, tip at c_tip (x, y) -> vertices (cm), faces, UVs"""
    na, nl = TONGUE_RES
    V, F, UV = [], [], []
    ys = c_tip[1] + length * (1 - np.cos(np.linspace(0, math.pi, nl + 1))) / 2
    rings = []
    for i, y in enumerate(ys[1:-1], 1):
        u = (y - c_tip[1]) / length                           # 0 tip .. 1 back
        prof = math.sqrt(max(1 - (2 * u - 1) ** 2, 0))
        w = width * prof * (tip + (1 - tip) * float(smooth(0, 0.45, u)))
        zt = z_top + rise * u
        hc = (zt - z_bot) / 2
        zc = z_bot + hc
        ring = []
        for k in range(na):
            ph = 2 * math.pi * k / na
            cz = math.sin(ph)
            zz = zc + hc * prof ** 0.5 * (cz if cz < 0 else cz ** 0.6)
            ring.append(len(V))
            V.append((w * math.cos(ph), y, zz))
            UV.append((0.5 + 0.25 * (1 + math.cos(ph)) * (1 if cz >= 0 else 0.98), 0.5 * u))
        rings.append(ring)
    tipv, backv = len(V), len(V) + 1
    zt0 = (z_top + z_bot) / 2
    V.append((0.0, ys[0], zt0)); UV.append((0.75, 0.0))
    V.append((0.0, ys[-1], (z_top + rise + z_bot) / 2)); UV.append((0.75, 0.5))
    faces, fuv = [], []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(na):
            k2 = (k + 1) % na
            faces.append((r0[k], r1[k], r1[k2], r0[k2]))
    for k in range(na):
        k2 = (k + 1) % na
        faces.append((tipv, rings[0][k], rings[0][k2]))
        faces.append((backv, rings[-1][k2], rings[-1][k]))
    fuv = [[UV[i] for i in f] for f in faces]
    return np.array(V), faces, fuv


# ------------------------------------------------------------------ geometry per sex
def mesh_copy(blend, obj):
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, blend + ".blend")) as (src, dst):
        dst.objects = [obj]
    return dst.objects[0]


def tree(P, F):
    return BVHTree.FromPolygons([tuple(p) for p in P], F)


def overlaps(A, FA, B, FB=None):
    """crossing faces between two meshes (B: a tree or vertices + faces)"""
    tb = B if FB is None else tree(B, FB)
    return len(tree(A, FA).overlap(tb))


def signed_volume(P, F):
    v = 0.0
    for f in F:
        a = P[f[0]]
        for b, c in zip(f[1:-1], f[2:]):
            v += float(np.dot(a, np.cross(P[b], P[c])))
    return v / 6


def geometry(sex, ob):
    """the cut, bag, teeth and tongue for one sex (cm) from its own mesh"""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    strip_old(bm)
    inside = sorted(v.index for v in bm.verts if v[bm.verts.layers.int["mouth_in"]])
    loop, th, ups, los = cut(bm, GAP)
    loop_idx = [v.index for v in loop]
    P0 = np.array([v.co for v in loop]) * 100
    skin_f = [f for f in bm.faces if f.material_index in (0, 1)]
    SP = np.array([v.co for v in bm.verts]) * 100
    SF = [[v.index for v in f.verts] for f in skin_f]
    skin = BVHTree.FromPolygons([tuple(p) for p in SP], SF)
    n_verts = len(bm.verts)
    bm.free()
    f = face_marks(sex)
    s = TEETH_SCALE[sex]
    zl = float(np.mean(P0[:, 2]))
    am = float(np.abs(P0[:, 0]).max())
    centre = np.abs(P0[:, 0]) < 0.35
    y_lip = float(P0[centre, 1].min())

    # teeth: the upper arch first, moved back until it clears the skin
    t_u0, t_l0 = UPPER[0][2] * s, LOWER[0][2] * s

    def z_up(a):
        return zl + (-OVERBITE[0] + (OVERBITE[0] + BITE_GAP) * float(smooth(FRONT[0] * s, FRONT[1] * s, a)))

    def z_lo(a):
        return zl + (OVERBITE[1] - (OVERBITE[1] + BITE_GAP) * float(smooth(FRONT[0] * s, FRONT[1] * s, a)))
    back = INCISOR_BACK * s
    for _ in range(40):
        y_u = y_lip + back + t_u0 / 2
        au = Arch(ARCH_A * s, ARCH_B * s, y_u, 6.0)
        y_l = y_u + t_u0 / 2 + OVERJET * s + t_l0 / 2
        al = Arch((ARCH_A - LOWER_IN[0]) * s, (ARCH_B - LOWER_IN[1]) * s, y_l, 6.0)
        TU, FU, UVU = teeth_mesh(au, UPPER, s, z_up, True)
        TL, FL, UVL = teeth_mesh(al, LOWER, s, z_lo, False)
        near = min(min((Vector(p) - skin.find_nearest(Vector(p))[0]).length for p in T) for T in (TU, TL))
        if near >= TEETH_SKIN and not overlaps(TU, FU, skin) and not overlaps(TL, FL, skin):
            break
        back += 0.05
    assert not overlaps(TU, FU, TL, FL), "%s: the upper and the lower teeth cross" % sex
    # tongue: behind the lower incisors, narrowed until it clears the lower teeth
    c_tip = np.array([0.0, y_l + t_l0 / 2 + TONGUE["back"] * s])
    width = TONGUE["width"] * s
    for _ in range(30):
        TG, FG, UVG = tongue_mesh(c_tip, width, TONGUE["length"] * s, zl - TONGUE["top"] * s,
                                  zl - TONGUE["bottom"] * s, TONGUE["rise"] * s, TONGUE["tip"])
        if not overlaps(TG, FG, TL, FL) and not overlaps(TG, FG, TU, FU):
            break
        width *= 0.96

    # bag: rings around the mouth's axis (superellipses), around the teeth and the tongue, inside the skin
    allp = np.vstack([TU, TL, TG])
    rings = []
    need = float(allp[:, 1].max()) - y_lip + BAG_CLEAR    # the last ring behind the back teeth / the tongue
    bd = np.array(BAG_D)
    if need > bd[-1]:
        bd[3:] = bd[2] + (bd[3:] - bd[2]) * (need - bd[2]) / (bd[-1] - bd[2])
    D = [0.0] + list(bd) + [bd[-1] + BAG_CAP]
    cs, sn = np.cos(th), np.sin(th)
    for k, d in enumerate(bd):
        yk = P0[:, 1] + d
        w0, hu0, hd0 = BAG_W[k] * am, BAG_H[0][k] * s, BAG_H[1][k] * s
        lam = 1.0
        sel = (allp[:, 1] > y_lip + D[k]) & (allp[:, 1] < y_lip + D[k + 2])
        if k > 0 and sel.any():                         # every tooth / tongue point inside, BAG_CLEAR to spare
            q = allp[sel]
            dz = q[:, 2] - zl
            r = ((np.abs(q[:, 0]) + BAG_CLEAR) / w0) ** BAG_P + \
                ((np.abs(dz) + BAG_CLEAR) / np.where(dz >= 0, hu0, hd0)) ** BAG_P
            lam = max(1.0, float(r.max()) ** (1 / BAG_P))
        w, hu, hd = w0 * lam, hu0 * lam, hd0 * lam
        e = 2 / BAG_P
        bl = float(smooth(bd[0], bd[2], d))             # the first rings straight back from the cut (in x), then
        xs = (1 - bl) * P0[:, 0] * w / am + bl * w * np.sign(cs) * np.abs(cs) ** e   # the superellipse
        R = np.stack([xs, yk,
                      zl + np.where(sn >= 0, hu, hd) * np.sign(sn) * np.abs(sn) ** e], 1)
        for i, p in enumerate(R):                       # inside the skin
            o = Vector((0.0, p[1], zl))
            dv = Vector(p) - o
            if dv.length < 1e-6:
                continue
            hit = skin.ray_cast(o, dv.normalized(), dv.length + SKIN_CLEAR)
            if hit[0] is not None:
                R[i] = np.array(o + dv.normalized() * max(hit[3] - SKIN_CLEAR, 0.05))
        rings.append(R)
    cap = np.array([0.0, float(np.mean(rings[-1][:, 1])) + BAG_CAP * s, zl])
    bag = np.vstack(rings + [cap[None]])
    print("%s mouth: cut %d + %d vertices; lips at y %.2f, lip line z %.2f, half-width %.2f cm; upper incisors %.2f cm "
          "behind the lips; tongue half-width %.2f cm; bag %d rings, %.2f cm deep" % (
              sex, len(ups), len(los), y_lip, zl, am, back, width, len(rings), bd[-1]), flush=True)
    return dict(inside=inside, loop_idx=loop_idx, loop_p=P0, th=th, bag=bag, n_ring=len(loop), teeth=((TU, FU, UVU), (TL, FL, UVL)),
                tongue=(TG, FG, UVG), n=n_verts, skin=(SP, SF))


def bag_faces(n_ring, n_rings):
    """faces of the bag: ring 0 is the opening (existing vertices: -1 - loop position), rings 1.. and the cap new
    (their index in the bag's vertex list) -> faces as (kind, index) tuples, UVs"""
    F, UV = [], []
    ref = lambda r, i: ("loop", i % n_ring) if r == 0 else ("new", (r - 1) * n_ring + i % n_ring)
    for r in range(n_rings):
        for i in range(n_ring):
            j = i + 1
            u0, u1 = 0.5 * i / n_ring, 0.5 * j / n_ring
            v0, v1 = 0.5 * r / n_rings, 0.5 * (r + 1) / n_rings
            F.append((ref(r, i), ref(r, j), ref(r + 1, j), ref(r + 1, i)))
            UV.append(((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    cap = ("new", n_rings * n_ring)
    for i in range(n_ring):
        j = i + 1
        F.append((ref(n_rings, i), ref(n_rings, j), cap))
        UV.append(((0.5 * i / n_ring, 0.5), (0.5 * j / n_ring, 0.5), (0.5 * (i + 0.5) / n_ring, 0.5)))
    return F, UV


# ------------------------------------------------------------------ write the three files
def clear_expressions(ob):
    """remove the expression morph targets (build_expressions.py makes them again): all but Basis and Body_Sex"""
    keys = ob.data.shape_keys
    if not keys:
        return 0
    names = [kb.name for kb in keys.key_blocks]
    if "Body_Sex" not in names:
        ob.shape_key_clear()
        return len(names) - 1
    extra = [kb for kb in keys.key_blocks if kb.name not in KEEP_KEYS]
    for kb in extra:
        ob.shape_key_remove(kb)
    return len(extra)


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    n_keys = clear_expressions(ob)
    slot = me.materials.find(MOUTH_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(MOUTH_SLOT) or bpy.data.materials.new(MOUTH_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == SLOT_INDEX, "Mouth slot is %d" % slot
    if "mouth" not in me.attributes:
        me.attributes.new("mouth", "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    n_old = strip_old(bm)
    bm.to_mesh(me)                                    # compacted (new vertices would fill the deleted ones' slots
    bm.free()                                         # last-freed first: the parts in reverse order on a rerun)
    if REMOVE:
        me.update()
        print("%s: mouth removed (%d vertices; %d expression keys)" % (blend, n_old, n_keys), flush=True)
        bpy.ops.wm.save_mainfile()
        export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    g0 = GEO[sexes[0]]
    if bm.verts.layers.int.get("mouth_in") is None:    # base_shared: its lips are the male's (one topology)
        mi = bm.verts.layers.int.new("mouth_in")
        bm.verts.ensure_lookup_table()
        for i in g0["inside"]:
            bm.verts[i][mi] = 1
    loop, th, ups, los = cut(bm, GAP)
    assert [v.index for v in loop] == g0["loop_idx"], "%s: the cut differs from the template" % blend
    shape = bm.verts.layers.shape
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    lay = bm.verts.layers.int["mouth"]
    head = ob.vertex_groups["head"].index
    parts = [(g0["bag"], 1)] + [(T, 2 + k) for k, (T, _, _) in enumerate(g0["teeth"])] + [(g0["tongue"][0], 4)]
    new = []
    for P, kind in parts:
        vs = []
        for p in P:
            v = bm.verts.new(Vector(p / 100))
            v[deform][head] = 1.0
            v[lay] = kind
            vs.append(v)
        new.append(vs)
    bm.verts.index_update()
    if len(sexes) == 2:                                   # base_shared: Basis = male, Body_Sex = female, moved as
        gf = GEO["female"]                                # the lips' joint compensation moved the cut (its mean)
        off = np.mean([gf["loop_p"][i] / 100 - np.array(loop[i][shape["Body_Sex"]]) for i in range(len(loop))], 0)
        fparts = [gf["bag"]] + [T for T, _, _ in gf["teeth"]] + [gf["tongue"][0]]
        for vs, Pm, Pf in zip(new, [p for p, _ in parts], fparts):
            for v, pm, pf in zip(vs, Pm, Pf):
                v[shape["Basis"]] = Vector(pm / 100)
                v[shape["Body_Sex"]] = Vector(pf / 100 - off)
    n_ring = g0["n_ring"]
    BF, BUV = bag_faces(n_ring, len(BAG_D))
    bag_v = new[0]
    pick = lambda r: loop[r[1]] if r[0] == "loop" else bag_v[r[1]]
    faces = []
    for fr, fuv in zip(BF, BUV):
        faces.append(([pick(r) for r in fr], fuv))
    for vs, (T, F, UV) in zip(new[1:3], g0["teeth"]):
        faces += [([vs[i] for i in f], uv) for f, uv in zip(F, UV)]
    TG, FG, UVG = g0["tongue"]
    faces += [([new[3][i] for i in f], uv) for f, uv in zip(FG, UVG)]
    made = []
    for vs, uv in faces:
        fc = bm.faces.new(vs)
        fc.material_index = slot
        fc.smooth = True
        for l, t in zip(fc.loops, uv):
            l[uvl].uv = t
        made.append(fc)
    # orientation: the bag's faces as the lips' strip next to them (seen from inside the mouth); teeth, tongue out
    bm.normal_update()
    bag_made = made[:len(BF)]
    e = bm.edges.get((loop[1], loop[2]))
    skin_f = [f for f in e.link_faces if f.material_index != slot][0]
    bag_f = [f for f in e.link_faces if f.material_index == slot][0]
    lp = [l for l in skin_f.loops if l.vert == loop[1]][0]
    lb = [l for l in bag_f.loops if l.vert == loop[1]][0]
    if (lp.link_loop_next.vert == loop[2]) == (lb.link_loop_next.vert == loop[2]):
        bmesh.ops.reverse_faces(bm, faces=bag_made)
    flipped = 0
    for vs in new[1:]:
        fs = list({f for v in vs for f in v.link_faces})
        P = np.array([v.co for v in vs])
        ix = {v: i for i, v in enumerate(vs)}
        if signed_volume(P, [[ix[v] for v in f.verts] for f in fs]) < 0:
            bmesh.ops.reverse_faces(bm, faces=fs)
            flipped += 1
    bm.to_mesh(me)
    bm.free()
    if "_mside" in me.attributes:
        me.attributes.remove(me.attributes["_mside"])
    me.update()
    print("%s: %d verts, %d faces (mouth: %d bag, %d + %d teeth, %d tongue verts)%s" % (
        blend, len(me.vertices), len(me.polygons), len(new[0]), len(new[1]), len(new[2]), len(new[3]),
        "; %d expression keys removed (run build_expressions.py)" % n_keys if n_keys else ""), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


GEO = {}
if not REMOVE:
    for sex in ("male", "female"):
        GEO[sex] = geometry(sex, mesh_copy(f"{sex}_base", f"{sex}_base"))
    assert GEO["male"]["loop_idx"] == GEO["female"]["loop_idx"] and GEO["male"]["n"] == GEO["female"]["n"],         "the male and female cuts differ"
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
