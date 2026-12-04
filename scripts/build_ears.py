"""Ear relief in the head mesh (welded) for the three outputs, from the anatomy traced on the bald side close-up (run
after build_hair.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_ears.py

The low-poly ear (face_build.build_ear) is a flap of the head: its outline and rim follow the side close-up, but its
front is a shallow bowl with vertices ~9 mm apart, and the photo texture painted the folds on. This step, the first
time, subdivides the flap's front twice, flat (on each file's own positions; the new vertices stay on its faces):
the faces facing out, inside FRONT x the outline but the whole front sector (FRONT_SECTOR: the concha meets the head
there) above the lobe (LOBE_GAP below the concha). The ear stays part of the head (same surface, material, UVs and
weights; the head faces along its front root take the split edges). The flap's faces are marked by the face attribute
"auricle_face" (1), its vertices by the point attribute "auricle" (1; 2 on the vertices the subdivision adds, which
also get "ear" 1). The new elements are numbered alike in the three files (profile_fit.subdivide), so they keep one
topology. Then the flap's front wall (WALL_SECTOR from the front, beyond WALL_R x the outline; not its root on the
head) is relaxed WALL_RELAX rounds: the rim's rounding (face_build.build_ear) stacked thin faces there, folded at the
notch in front of the lobe (each sex on its own positions; base_shared: the male change in the Basis, the female one
in Body_Sex).
Then (every run) it sets the protrusion off the head (x) of the refined part from the anatomy traced on the bald
side close-up (face_landmarks.json side: ear_antihelix, ear_crus_sup / _inf, ear_scapha, ear_concha, ear_fossa,
ear_tragus, ear_canal; head.py: world y, z): a fraction of the rim's protrusion at that place (the flap's own rim
height: the front close-up's silhouette, lower towards the attached front) - F_ANTIHELIX by default (the body of
the antihelix and the crura), F_CREST along the traced lines, F_SCAPHA along the groove inside the helix, F_FOSSA
in the triangular fossa, F_CONCHA in the concha (soft edge CONCHA_SOFT, deepening to FLOOR at the canal); the
tragus raised TRAGUS_H at the front; never below the head's skin in front of the ear (+ FLOOR). The head's surface
under the ear: from the flap's root (its vertices shared with the head). Only x moves, from the positions before the
first fit (point attribute "ear_x0"; base_shared: "ear_x0" for the Basis, "ear_x0f" for Body_Sex), so a rerun gives
the same result. The change is smoothed over the mesh (SMOOTH), faded in over the first rings from the border of the
refined part (FADE_RINGS), above the lobe, and out towards the helix rim (EDGE_FADE; not in the front sector).
Each sex uses its own photo; base_shared takes the male result as its Basis and the female one in Body_Sex.
The FBX files are re-exported.
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import profile_fit as PF  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

FRONT = 0.8             # x the outline (polar, about its centre): faces refined inside (the helix rim stays) ...
FRONT_SECTOR = 70.0     # ... but all the way out within this many degrees of the front (the concha meets the head)
LOBE_GAP = 0.3          # cm below the concha / antihelix: refinement and relief end (the lobe keeps its shape)
F_ANTIHELIX = 0.8       # protrusion as a fraction of the rim's: default (the body of the antihelix and its crura)
F_CREST = 0.9           # along the traced antihelix and crura ...
AH_SIGMA = 0.2          # cm: ... half-width (Gaussian)
F_SCAPHA = 0.45         # the groove inside the helix (traced centre line) ...
SC_SIGMA = 0.17         # cm: ... half-width (Gaussian)
F_FOSSA = 0.42          # the triangular fossa between the crura
F_CONCHA = 0.14         # the concha, at its edge; down to FLOOR at the canal
CONCHA_SOFT = 0.12      # cm: soft edge of the concha and the fossa
CANAL_R = 0.8           # cm: the concha deepens towards the canal over this
FLOOR = 0.06            # cm: the ear's front at least this far off the head
TRAGUS_H = 0.28         # cm: the tragus raised ...
TRAGUS_SIGMA = (0.22, 0.32)   # cm (y, z): ... with this falloff
FADE_RINGS = (0.35, 0.75)     # the change at 1 / 2 edge rings from the border of the refined part
EDGE_FADE = 0.8         # x the outline: the change (but the tragus) fades out from here to the outline (not in
                        # the front sector: the old edge stood up there as a ragged lip around the deeper concha)
SMOOTH = 6              # rounds of smoothing the change
WALL_SECTOR = 80.0      # deg from the front, WALL_R x the outline and out: the flap's front wall (between the rim and
WALL_R = 0.75           # the head: the rim's bevel stacked thin faces there, folded at the notch) ...
WALL_RELAX = 12         # ... relaxed this many rounds (its root on the head fixed), once
UNTANGLE = 40           # passes at most: where the relief folds the steep front wall over itself (sheets stacked in
UNTANGLE_PULL = 0.3     # y / z take different changes: the ring fade, the smoothing along the mesh), the change of
                        # each crossing pair's vertices is pulled this much towards their mean (the positions before
                        # the fit do not cross; spreading it wider stood out as a bump at the notch)
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))


def smooth_step(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def seg_dist(q, L):
    """distance from q to the polyline L"""
    q = np.asarray(q)
    best = 1e9
    for a, b in zip(L[:-1], L[1:]):
        ab = b - a
        t = np.clip((q - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(q - (a + t * ab))))
    return best


def signed_inside(q, poly):
    """distance to the closed polygon's edge, positive inside"""
    d = seg_dist(q, np.vstack([poly, poly[:1]]))
    y, z = q
    ins = False
    for (y0, z0), (y1, z1) in zip(poly, np.roll(poly, -1, 0)):
        if (z0 > z) != (z1 > z) and y < y0 + (z - z0) * (y1 - y0) / (z1 - z0):
            ins = not ins
    return d if ins else -d


class Ear:
    """the traced ear of one sex: outline (polar about its centre), anatomy, rim height"""

    def __init__(self, sex):
        _, d, face = PF.landmarks(sex)
        P = np.array(face["ear_contour"])
        self.cy, self.cz = P[:, 0].mean(), P[:, 1].mean()
        a = np.arctan2(P[:, 1] - self.cz, P[:, 0] - self.cy)
        o = np.argsort(a)
        self.ap = np.concatenate([a[o] - 2 * np.pi, a[o], a[o] + 2 * np.pi])
        self.rp = np.tile(np.hypot(P[o, 0] - self.cy, P[o, 1] - self.cz), 3)
        self.y_front, self.y_back = P[:, 0].min(), P[:, 0].max()
        self.A = {k: np.array(v) for k, v in face["ear_anat"].items()}
        self.ridge = [self.A["antihelix"], self.A["crus_sup"], self.A["crus_inf"]]
        self.z_lobe = min(self.A["concha"][:, 1].min(), self.A["antihelix"][:, 1].min()) - LOBE_GAP
        self.ez, self.ex = face["ear_out_z"]

    def rel_r(self, y, z):
        """distance from the centre / the outline's in that direction; the angle from the front (deg)"""
        th = math.atan2(z - self.cz, y - self.cy)
        r = float(np.interp(th, self.ap, self.rp))
        front = abs(math.degrees(math.atan2(z - self.cz, -(y - self.cy))))
        return math.hypot(y - self.cy, z - self.cz) / r, front

    def rim_p(self, y, z, xs):
        """the rim's protrusion off the head here (cm; face_build.build_ear's rim_x)"""
        t = min(max((y - self.y_front) / max(self.y_back - self.y_front, 1e-6), 0.0), 1.0)
        p = max(float(np.interp(z, self.ez, self.ex)) - xs, 0.2)
        return p * (t ** 0.8 * 0.88 + 0.12)

    def frac(self, q):
        """protrusion fraction at q (y, z) from the anatomy"""
        f = F_ANTIHELIX
        f += (F_CREST - f) * math.exp(-(min(seg_dist(q, L) for L in self.ridge) / AH_SIGMA) ** 2)
        f += (F_SCAPHA - f) * math.exp(-(seg_dist(q, self.A["scapha"]) / SC_SIGMA) ** 2)
        m = smooth_step(-CONCHA_SOFT, CONCHA_SOFT, signed_inside(q, self.A["fossa"]))
        f += (F_FOSSA - f) * m
        m = smooth_step(-CONCHA_SOFT, CONCHA_SOFT, signed_inside(q, self.A["concha"]))
        fc = F_CONCHA * smooth_step(0.0, CANAL_R, math.dist(q, self.A["canal"][0]))
        return f + (fc - f) * m

    def tragus(self, y, z):
        tr = self.A["tragus"][0]
        return TRAGUS_H * math.exp(-((y - tr[0]) / TRAGUS_SIGMA[0]) ** 2 - ((z - tr[1]) / TRAGUS_SIGMA[1]) ** 2)


EARS = {sex: Ear(sex) for sex in ("male", "female")}
FINAL = {}


# ------------------------------------------------------------------ first run: refine the ear's front
def mark(bm):
    """the flap's faces (skin faces with all vertices "ear") and vertices: auricle_face / auricle 1"""
    ear = bm.verts.layers.int["ear"]
    aur = bm.verts.layers.int["auricle"]
    auf = bm.faces.layers.int["auricle_face"]
    n = 0
    for f in bm.faces:
        if f.material_index == 0 and all(v[ear] for v in f.verts):
            f[auf] = 1
            n += 1
            for v in f.verts:
                v[aur] = 1
    return n


def region(bm, E):
    """the flap faces to refine (vertex index tuples, male positions)"""
    auf = bm.faces.layers.int["auricle_face"]
    bm.normal_update()
    out = []
    for f in bm.faces:
        if not f[auf]:
            continue
        m = f.calc_center_median() * 100
        if m.z < E.z_lobe:
            continue
        rr, front = E.rel_r(m.y, m.z)
        if math.copysign(1, m.x) * f.normal.x > 0.25 and (rr < FRONT or (front < FRONT_SECTOR and rr < 1.05)):
            out.append(tuple(sorted(v.index for v in f.verts)))
    return out


def refine(bm, blend):
    """two flat subdivisions of the ear's front; the new vertices: auricle 2, ear 1 (the split faces keep their
    auricle_face: the flap's 1, the head's 0)"""
    aur = bm.verts.layers.int["auricle"]
    ear = bm.verts.layers.int["ear"]
    bm.verts.ensure_lookup_table()
    n0 = len(bm.verts)
    for r in range(2):
        if blend == "male_base" and r == 0:
            FINAL["region0"] = region(bm, EARS["male"])
        faces = FINAL["region%d" % r]
        n_r = len(bm.verts)
        _, keys = PF.subdivide(bm, faces, FINAL.get("sub_keys%d" % r), (), smooth=0.0)
        FINAL.setdefault("sub_keys%d" % r, keys)
        if blend == "male_base" and r == 0:
            keep = {i for f in faces for i in f} | set(range(n_r, len(bm.verts)))
            FINAL["region1"] = [t for t in (tuple(sorted(v.index for v in f.verts)) for f in bm.faces)
                                if all(i in keep for i in t)]
    for v in bm.verts:
        if v.index >= n0:
            v[aur] = 2
            v[ear] = 1
    return len(bm.verts) - n0


def relax_wall(bm, E, co=None):
    """the flap's front wall relaxed (3D, the root fixed) -> {vertex index: change (m)}; co: per-vertex positions to
    relax (default: the vertices')"""
    aur = bm.verts.layers.int["auricle"]
    auf = bm.faces.layers.int["auricle_face"]
    W = []
    for v in bm.verts:
        if not v[aur] or not v.link_faces or not all(f[auf] for f in v.link_faces):
            continue                                    # (the root: shared with the head)
        rr, front = E.rel_r(v.co.y * 100, v.co.z * 100)
        if front < WALL_SECTOR and rr > WALL_R:
            W.append(v)
    P = {v: v.co.copy() for v in bm.verts} if co is None else co
    start = {v: P[v].copy() for v in W}
    for _ in range(WALL_RELAX):
        new = {v: 0.5 * P[v] + 0.5 * sum((P[e.other_vert(v)] for e in v.link_edges), Vector()) / len(v.link_edges)
               for v in W}
        P.update(new)
    return {v.index: P[v] - start[v] for v in W}


# ------------------------------------------------------------------ every run: the relief
def relief(bm, sex, x0):
    """the change in x (cm, signed) of the ear's vertices for one sex, from their positions x0 (m) before the
    first fit -> {vertex index: dx}"""
    E = EARS[sex]
    aur = bm.verts.layers.int["auricle"]
    auf = bm.faces.layers.int["auricle_face"]
    M = [v for v in bm.verts if all(f[auf] for f in v.link_faces) and
         (v[aur] == 2 or (v[aur] == 1 and v.link_edges and all(e.other_vert(v)[aur] == 2 for e in v.link_edges)))]
    ms = set(M)
    # the head's surface under the ear: inverse distance from the ear's root (the flap's vertices shared with the head)
    root = {v for v in bm.verts if v[aur] and any(f[auf] for f in v.link_faces)
            and any(not f[auf] for f in v.link_faces)}
    R = np.array([(abs(x0[v.index]) * 100, v.co.y * 100, v.co.z * 100) for v in root])

    def xs_of(y, z):
        dd = np.hypot(R[:, 1] - y, R[:, 2] - z)
        k = np.argsort(dd)[:6]
        w = 1 / np.maximum(dd[k], 0.05) ** 2
        return float(w @ R[k, 0] / w.sum())
    # the ear's outer surface before the fit at each vertex's (y, z): every vertex moves by its change (the short
    # walls at the front move with the surface above them)
    faces = [f for f in bm.faces if f[auf]]
    verts = [Vector((x0[v.index], v.co.y, v.co.z)) for v in bm.verts]
    bvh = BVHTree.FromPolygons(verts, [[v.index for v in f.verts] for f in faces])
    ring = {v: 0 for v in M if any(e.other_vert(v) not in ms for e in v.link_edges)}
    for k in (1, 2):
        for v in [v for v in M if v not in ring and any(ring.get(e.other_vert(v)) == k - 1 for e in v.link_edges)]:
            ring[v] = k
    delta = {}
    for v in M:
        s = 1.0 if v.co.x > 0 else -1.0
        y, z = v.co.y * 100, v.co.z * 100
        hit = bvh.ray_cast(Vector((s * 0.3, y / 100, z / 100)), Vector((-s, 0, 0)))
        if hit[0] is None:
            delta[v] = 0.0
            continue
        xo = abs(hit[0].x) * 100
        xs = xs_of(y, z)
        x = xs + max(E.frac((y, z)) * E.rim_p(y, z, xs), FLOOR)
        rr, front = E.rel_r(y, z)
        keep = float(smooth_step(1.0, EDGE_FADE, rr))           # the helix rim stays; not at the front, where the
        keep += (1 - keep) * float(smooth_step(FRONT_SECTOR + 15, FRONT_SECTOR - 15, front))  # concha meets the head
        x = xo + (x - xo) * keep + E.tragus(y, z)
        delta[v] = (x - xo) * s
    for _ in range(SMOOTH):
        delta = {v: 0.5 * d + 0.5 * np.mean([delta.get(e.other_vert(v), 0.0) for e in v.link_edges])
                 for v, d in delta.items()}
    # never below the head's skin in front of the ear (+ FLOOR) where it was above it: at the shallow front the
    # deepened concha would sink under it (only hits on this side, near: under the ear itself is no head surface)
    head = [f for f in bm.faces if f.material_index in (0, 1) and not f[auf]]
    hb = BVHTree.FromPolygons([v.co for v in bm.verts], [[v.index for v in f.verts] for f in head])
    out, lims, n_clamped = {}, {}, 0
    for v in M:
        w = (FADE_RINGS + (1.0,))[min(ring[v], 2)] if v in ring else 1.0
        w *= float(smooth_step(E.z_lobe, E.z_lobe + LOBE_GAP, v.co.z * 100))
        s = 1.0 if v.co.x > 0 else -1.0
        a0 = abs(x0[v.index]) * 100
        a1 = a0 + s * w * delta[v]
        hit = hb.ray_cast(Vector((s * 0.3, v.co.y, v.co.z)), Vector((-s, 0, 0)))
        if hit[0] is not None and hit[0].x * s > 0 and abs(abs(hit[0].x) * 100 - a0) < 1.5:
            lim = min(a0, abs(hit[0].x) * 100 + FLOOR)
            lims[v] = lim
            if a1 < lim:
                a1, n_clamped = lim, n_clamped + 1
        out[v.index] = s * (a1 - a0)
    n_x, n_fix = untangle(bm, out, x0, lims)
    return out, len(M), len(root), n_clamped, n_x, n_fix


def crossings(bm, out, x0):
    """the ear's skin faces that cross another (no shared vertex) with the change out applied -> the vertices of
    each crossing pair"""
    auf = bm.faces.layers.int["auricle_face"]
    co = [Vector((x0[v.index] + out[v.index] / 100, v.co.y, v.co.z)) if v.index in out else v.co.copy()
          for v in bm.verts]
    faces = [f for f in bm.faces if f.material_index in (0, 1) and (f[auf] or any(v.index in out for v in f.verts))]
    bvh = BVHTree.FromPolygons(co, [[v.index for v in f.verts] for f in faces])
    return [set(faces[a].verts) | set(faces[b].verts) for a, b in bvh.overlap(bvh)
            if a < b and not set(faces[a].verts) & set(faces[b].verts)]


def untangle(bm, out, x0, lims):
    """where the relief folds the ear over itself, pull the change of each crossing pair's vertices towards their
    mean (in place; kept above the head: lims) -> (vertices on crossing faces before, passes)"""
    n0 = len(set().union(*crossings(bm, out, x0)))
    for k in range(UNTANGLE):
        pairs = crossings(bm, out, x0)
        if not pairs:
            return n0, k
        corr = {}
        for P in pairs:
            P = [v for v in P if v.index in out]
            m = float(np.mean([out[v.index] for v in P]))
            for v in P:
                corr.setdefault(v, []).append(UNTANGLE_PULL * (m - out[v.index]))
        for v, c in corr.items():
            s = 1.0 if v.co.x > 0 else -1.0
            o = out[v.index] + float(np.mean(c))
            if v in lims:
                a0 = abs(x0[v.index]) * 100
                o = s * max(a0 + s * o, lims[v]) - s * a0
            out[v.index] = o
    print("  untangle: %d ear vertices still on crossing faces" % len(set().union(*crossings(bm, out, x0))),
          flush=True)
    return n0, UNTANGLE


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    first = "auricle" not in me.attributes
    if first:
        me.attributes.new("auricle", "INT", "POINT")
        me.attributes.new("auricle_face", "INT", "FACE")
    bm = bmesh.new()
    bm.from_mesh(me)
    shared = len(sexes) == 2
    info = ""
    if first:
        nf = mark(bm)
        n_new = refine(bm, blend)
        bm.verts.ensure_lookup_table()
        if not shared:
            dw = relax_wall(bm, EARS[sexes[0]])
            FINAL["wall_" + sexes[0]] = dw
            for i, d in dw.items():
                bm.verts[i].co += d
        else:
            sh = bm.verts.layers.shape
            for key, sex in (("Basis", "male"), ("Body_Sex", "female")):
                for i, d in FINAL["wall_" + sex].items():
                    bm.verts[i][sh[key]] += d
            for v in bm.verts:
                v.co = v[sh["Basis"]]
        info = "%d flap faces, %d new verts, front wall %d verts relaxed; " % (
            nf, n_new, len(FINAL["wall_" + ("male" if shared else sexes[0])]))
        for name in ("ear_x0", "ear_x0f") if shared else ("ear_x0",):
            bm.verts.layers.float.new(name)
        sh = bm.verts.layers.shape
        for v in bm.verts:
            if shared:
                v[bm.verts.layers.float["ear_x0"]] = v[sh["Basis"]].x
                v[bm.verts.layers.float["ear_x0f"]] = v[sh["Body_Sex"]].x
            else:
                v[bm.verts.layers.float["ear_x0"]] = v.co.x
    topo = [tuple(sorted(v.index for v in f.verts)) for f in bm.faces]
    if blend == "male_base":
        FINAL["topo"] = topo
    else:
        assert topo == FINAL["topo"], "%s: the ear differs from male_base's" % blend
    bm.verts.ensure_lookup_table()
    lx0 = bm.verts.layers.float["ear_x0"]
    x0 = np.array([v[lx0] for v in bm.verts])
    if not shared:
        d, n_m, n_root, n_cl, n_x, n_fix = relief(bm, sexes[0], x0)
        FINAL[sexes[0]] = d
        for i, dx in d.items():
            bm.verts[i].co.x = x0[i] + dx / 100
        info += ("relief on %d verts (head surface from %d root verts; %d kept above the head; %d verts on folded "
                 "faces, %d untangle passes), moved up to %.2f mm") % (
            n_m, n_root, n_cl, n_x, n_fix, 10 * max(abs(x) for x in d.values()))
    else:
        sh = bm.verts.layers.shape
        lx0f = bm.verts.layers.float["ear_x0f"]
        dm, df = FINAL["male"], FINAL["female"]
        for i, dx in dm.items():
            v = bm.verts[i]
            v[sh["Basis"]].x = v[lx0] + dx / 100
            v.co.x = v[sh["Basis"]].x
        for i, dx in df.items():
            v = bm.verts[i]
            v[sh["Body_Sex"]].x = v[lx0f] + dx / 100
        info += "Basis = male, Body_Sex = female"
    bm.to_mesh(me)
    bm.free()
    me.update()
    me.calc_loop_triangles()
    aur = np.zeros(len(me.vertices), int)
    me.attributes["auricle"].data.foreach_get("value", aur)
    print("%s: %d verts, %d tris (%d ear verts); %s" % (blend, len(me.vertices), len(me.loop_triangles),
                                                       (aur > 0).sum(), info), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
