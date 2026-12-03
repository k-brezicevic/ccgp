"""UVs and material slots for the shared topology (run after build_shared.py).

  blender -b --factory-startup -P scripts/build_uvs.py
  env: UV_DRY=1 (report only, nothing saved), UV_PREVIEW=<file.blend> (save only a copy of base_shared),
       UV_DIAG=1 (per-island report after the unwrap), UV_METHOD (unwrap method, default MINIMUM_STRETCH)

Reads output/base_shared.blend (male mesh + Body_Sex shape key), writes one UV map "UVMap" and two material slots
(Head, Body: two texture sets, each filling its own 0-1 square) into output/base_shared.blend, male_base.blend and
female_base.blend (same vertex and face order) and re-exports the three FBX files.

Seams (found from the vertex attributes build_lowpoly.py writes, plus shortest paths on the mesh):
  head    flat neck ring (mid neck) + back centre line from the nape to the crown; ears are their own islands
  torso   front and back pieces: side lines (armpit -> hip), shoulder lines (neck -> shoulder), crotch line
  arms    shoulder and wrist loops + a line along the underside of the arm
  legs    hip and ankle loops + a line along the inside of the leg
  feet    sole outline + a line down the back of the heel
  hands   back / palm split along the sides of the hand and fingers
The unwrap is done on the halfway shape (Body_Sex 0.5) so stretch is shared between male and female. Islands are
turned upright (head/torso/legs: up = up, arms: shoulder up, hands: fingers down), left/right made exact mirror
images (symmetric pieces are symmetrised in place), scaled to one texel density per texture set and packed.
"""
import collections
import heapq
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

SHAPE_KEY = "Body_Sex"
NECK_Z = (1.40, 1.62)        # m, where the neck ring is searched (male template)
PATH_K = 6.0                 # shortest-path cost: length x (1 + PATH_K x off-direction)
MARGIN = 0.006               # packing margin, fraction of the texture (~12 px at 2048)
MATS = ("Head", "Body")

# ------------------------------------------------------------------ load
bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, "base_shared.blend"))
ob = bpy.data.objects["base"]
me = ob.data
kb = me.shape_keys.key_blocks
P0 = np.array([v.co for v in kb["Basis"].data])
P1 = np.array([v.co for v in kb[SHAPE_KEY].data])
PM = 0.5 * (P0 + P1)                                     # unwrap shape
ATT = {a: np.array([d.value for d in me.attributes[a].data])
       for a in ("hand_id", "arm", "ear", "arm_ring", "leg_ring")}

bm = bmesh.new()
bm.from_mesh(me)
for v, p in zip(bm.verts, PM):
    v.co = p
bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
bm.normal_update()
NV, NF = len(bm.verts), len(bm.faces)
co = np.array([v.co for v in bm.verts])
vn = np.array([v.normal for v in bm.verts])

# mirror maps (the mesh is symmetric in x)
kd = KDTree(NV)
for i, p in enumerate(P0):
    kd.insert(p, i)
kd.balance()
VM = np.zeros(NV, int)
for i, p in enumerate(P0):
    _, j, d = kd.find((-p[0], p[1], p[2]))
    assert d < 1e-4, ("no mirror vert", i, d)
    VM[i] = j
fkey = {frozenset(v.index for v in f.verts): f.index for f in bm.faces}
FM = np.array([fkey[frozenset(VM[v.index] for v in f.verts)] for f in bm.faces])
CEN = np.abs(P0[:, 0]) < 1e-5

# ------------------------------------------------------------------ regions
def att_label(f):
    vs = [v.index for v in f.verts]
    if all(ATT["hand_id"][vs] > 0): return "hand"
    if all(ATT["arm"][vs] > 0): return "arm"
    if all(ATT["leg_ring"][vs] > 0): return "leg"
    if all(ATT["ear"][vs] > 0): return "ear"
    return "rest"


LAB = [att_label(f) for f in bm.faces]


def edge_loop(e0, v0, n=400):
    """quad edge loop through e0 (from v0); None if it is not closed"""
    loop, e, v = [e0], e0, v0
    for _ in range(n):
        w = e.other_vert(v)
        if w is v0:
            return loop
        if len(w.link_edges) != 4:
            return None
        fs = set(e.link_faces)
        nxt = [x for x in w.link_edges if x is not e and not (set(x.link_faces) & fs)]
        if len(nxt) != 1:
            return None
        e, v = nxt[0], w
        loop.append(e)
    return None


# neck ring: the flattest closed loop around the neck through a front centre vert (not around the mouth/chin)
best = None
for v in bm.verts:
    if not (CEN[v.index] and NECK_Z[0] < P0[v.index, 2] < NECK_Z[1] and P0[v.index, 1] < 0):
        continue
    for e in v.link_edges:
        w = e.other_vert(v)
        if CEN[w.index]:
            continue
        lp = edge_loop(e, v)
        if lp is None:
            continue
        vs = {x.index for ed in lp for x in ed.verts}
        z = P0[list(vs), 2]
        ys = P0[list(vs), 1]
        if ys.max() - ys.min() < 0.06:          # must go all round the neck (front to back)
            continue
        if any(LAB[f.index] != "rest" for x in vs for f in bm.verts[x].link_faces):
            continue
        score = z.max() - z.min()
        if best is None or score < best[0]:
            best = (score, lp, z.mean())
assert best is not None, "neck ring not found"
NECK = {e.index for e in best[1]}
print("neck ring: %d edges at z=%.3f (flatness %.1f mm)" % (len(NECK), best[2], best[0] * 1000), flush=True)


def flood(seed, ok_face, blocked):
    out, st = {seed}, [seed]
    while st:
        f = bm.faces[st.pop()]
        for e in f.edges:
            if e.index in blocked:
                continue
            for g in e.link_faces:
                if g.index not in out and ok_face(g.index):
                    out.add(g.index); st.append(g.index)
    return out


rest = lambda i: LAB[i] == "rest"
top = max((f.index for f in bm.faces if rest(f.index)), key=lambda i: bm.faces[i].calc_center_median().z)
for i in flood(top, rest, NECK):
    LAB[i] = "head"
for f in bm.faces:
    if LAB[f.index] == "rest":
        LAB[f.index] = "foot" if f.calc_center_median().z < 0.3 else "torso"
print("regions:", dict(collections.Counter(LAB)), flush=True)

# ------------------------------------------------------------------ seams
SEAM = set()


def region_edges(lab_a, lab_b):
    return {e.index for e in bm.edges if len(e.link_faces) == 2
            and {LAB[e.link_faces[0].index], LAB[e.link_faces[1].index]} == {lab_a, lab_b}}


for a, b in (("hand", "arm"), ("arm", "torso"), ("leg", "torso"), ("leg", "foot"), ("ear", "head"),
             ("head", "torso")):
    s = region_edges(a, b)
    assert s, (a, b)
    SEAM |= s


def loop_verts(edges):
    return sorted({v.index for i in edges for v in bm.edges[i].verts})


def comps(edges):
    """connected components of an edge set (as vertex lists)"""
    adj = collections.defaultdict(set)
    for i in edges:
        a, b = (v.index for v in bm.edges[i].verts)
        adj[a].add(b); adj[b].add(a)
    seen, out = set(), []
    for s in adj:
        if s in seen:
            continue
        c, st = [], [s]; seen.add(s)
        while st:
            x = st.pop(); c.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); st.append(y)
        out.append(c)
    return out


def path(src, dst, region, cost_dir):
    """shortest edge path src -> any of dst over edges inside `region` faces (or on its border);
    cost = length x (1 + PATH_K x cost_dir(edge midpoint normal))"""
    dst = set(dst)
    dist, prev = {s: 0.0 for s in src}, {}
    pq = [(0.0, s) for s in src]
    heapq.heapify(pq)
    while pq:
        d, x = heapq.heappop(pq)
        if d > dist.get(x, 1e9):
            continue
        if x in dst:
            out = []
            while x in prev:
                x, e = prev[x]
                out.append(e)
            return out
        for e in bm.verts[x].link_edges:
            if not any(LAB[f.index] in region for f in e.link_faces):
                continue
            y = e.other_vert(bm.verts[x]).index
            n = vn[x] + vn[y]
            n /= np.linalg.norm(n) + 1e-12
            c = e.calc_length() * (1.0 + PATH_K * cost_dir(n, 0.5 * (co[x] + co[y])))
            if d + c < dist.get(y, 1e9):
                dist[y] = d + c; prev[y] = (x, e.index); heapq.heappush(pq, (d + c, y))
    raise RuntimeError("no path")


def mirror_edges(es):
    out = set()
    for i in es:
        a, b = (VM[v.index] for v in bm.edges[i].verts)
        e = bm.edges.get((bm.verts[a], bm.verts[b]))
        out.add(e.index)
    return out


def add_sym(es):
    SEAM.update(es); SEAM.update(mirror_edges(es))


side = lambda n, p: abs(n[1])                       # lateral surface: normal has no front/back part

# right-hand (+x) loops
sh_loops = [c for c in comps(region_edges("arm", "torso")) if co[c, 0].mean() > 0]
hip_loops = [c for c in comps(region_edges("leg", "torso")) if co[c, 0].mean() > 0]
ank_loops = [c for c in comps(region_edges("leg", "foot")) if co[c, 0].mean() > 0]
wr_loops = [c for c in comps(region_edges("hand", "arm")) if co[c, 0].mean() > 0]
neck_v = loop_verts(NECK)
sh, hip, ank, wr = sh_loops[0], hip_loops[0], ank_loops[0], wr_loops[0]

# torso: side line armpit -> hip, shoulder line neck -> shoulder top, crotch line hip -> centre
armpit = min(sh, key=lambda i: co[i, 2])
add_sym(path([armpit], [max(hip, key=lambda i: co[i, 0])], {"torso"}, side))
add_sym(path([max([i for i in neck_v if co[i, 0] > 0], key=lambda i: co[i, 0])], [max(sh, key=lambda i: co[i, 2])],
             {"torso"}, side))
crotch_c = [i for i in range(NV) if CEN[i] and any(LAB[f.index] == "torso" for f in bm.verts[i].link_faces)
            and co[i, 2] < co[hip, 2].max()]
add_sym(path([min(hip, key=lambda i: co[i, 0])], crotch_c, {"torso"}, side))

# head: back centre line, nape -> crown
head_c = [i for i in range(NV) if CEN[i] and any(LAB[f.index] == "head" for f in bm.verts[i].link_faces)]
crown = max(head_c, key=lambda i: co[i, 2])
nape = max([i for i in neck_v if CEN[i]], key=lambda i: co[i, 1])
SEAM.update(path([nape], [crown], {"head"}, lambda n, p: 0.0 if abs(p[0]) < 1e-5 else 10.0))

# arm: underside line, shoulder -> wrist
a_ax = co[sh].mean(0) - co[wr].mean(0)
a_ax /= np.linalg.norm(a_ax)
d_in = np.array([0, 0, -1.0]) - np.dot([0, 0, -1.0], a_ax) * a_ax
d_in /= np.linalg.norm(d_in)
under = lambda n, p: 1.0 - float(np.dot(n, d_in))
s0 = max(sh, key=lambda i: np.dot(co[i] - co[sh].mean(0), d_in))
add_sym(path([s0], wr, {"arm"}, under))

# leg: inside line, hip -> ankle
inner = lambda n, p: 1.0 + float(n[0])                # normal toward -x on the right leg
add_sym(path([min(hip, key=lambda i: co[i, 0])], ank, {"leg"}, inner))

# foot: sole outline + heel line
foot_f = [f.index for f in bm.faces if LAB[f.index] == "foot" and f.calc_center_median().x > 0]
sole = {i for i in foot_f if bm.faces[i].normal.z < -0.6}
# keep the largest connected sole patch, fill its holes
sole = max((flood(i, lambda j: j in sole, set()) for i in sole), key=len)
nonsole = set(foot_f) - sole
outer = max((flood(i, lambda j: j in nonsole, set()) for i in nonsole), key=len)
sole = set(foot_f) - outer
s_edges = {e.index for i in sole for e in bm.faces[i].edges
           if len(e.link_faces) == 2 and (e.link_faces[0].index in sole) != (e.link_faces[1].index in sole)}
add_sym(s_edges)
s_verts = loop_verts(s_edges)
add_sym(path([max(ank, key=lambda i: co[i, 1])], s_verts, {"foot"}, lambda n, p: 1.0 - float(n[1])))
SOLE = sole | {FM[i] for i in sole}

# hands: back / palm by the face normal against the hand's thickness axis (PCA), smoothed
hand_f = [f.index for f in bm.faces if LAB[f.index] == "hand" and f.calc_center_median().x > 0]
hv = np.array(sorted({v.index for i in hand_f for v in bm.faces[i].verts}))
hc = co[hv].mean(0)
_, _, vt = np.linalg.svd(co[hv] - hc, full_matrices=False)
h_len, _, h_thk = vt
if np.dot(h_len, co[wr].mean(0) - hc) < 0:
    h_len = -h_len                                    # h_len points to the wrist
if h_thk[0] > 0:
    h_thk = -h_thk                                    # palm side faces the body (-x) in the A-pose
cls = {i: float(np.dot(bm.faces[i].normal, h_thk)) > 0 for i in hand_f}
for _ in range(6):                                    # majority smoothing over edge neighbours
    new = {}
    for i in hand_f:
        nb = [g.index for e in bm.faces[i].edges for g in e.link_faces if g.index != i and g.index in cls]
        k = sum(cls[j] for j in nb)
        new[i] = cls[i] if 2 * k == len(nb) else 2 * k > len(nb)
    cls = new
for c in (True, False):                                # one connected piece per side
    fs = {i for i in hand_f if cls[i] == c}
    keep = max((flood(i, lambda j: j in fs, set()) for i in fs), key=len)
    for i in fs - keep:
        cls[i] = not c
h_edges = {e.index for i in hand_f for e in bm.faces[i].edges
           if len(e.link_faces) == 2 and all(g.index in cls for g in e.link_faces)
           and cls[e.link_faces[0].index] != cls[e.link_faces[1].index]}
add_sym(h_edges)

for e in bm.edges:
    e.seam = e.index in SEAM
print("seams: %d edges" % len(SEAM), flush=True)

# ------------------------------------------------------------------ islands
def islands():
    seen, out = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        isl = flood(f.index, lambda j: True, SEAM)
        seen |= isl
        out.append(sorted(isl))
    return out


ISL = islands()
print("islands: %d  " % len(ISL) + ", ".join(sorted("%s:%d" % (LAB[s[0]], len(s)) for s in ISL)), flush=True)

# ------------------------------------------------------------------ unwrap (on a temp mesh with the halfway shape)
tmp_me = bpy.data.meshes.new("uv_tmp")
bm.to_mesh(tmp_me)
tmp = bpy.data.objects.new("uv_tmp", tmp_me)
bpy.context.scene.collection.objects.link(tmp)
for o in bpy.context.scene.objects:
    o.select_set(o is tmp)
bpy.context.view_layer.objects.active = tmp
tmp_me.uv_layers.new(name="UVMap")
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
method = os.environ.get("UV_METHOD", "MINIMUM_STRETCH")
bpy.ops.uv.unwrap(method=method, margin=0.0)
bpy.ops.object.mode_set(mode="OBJECT")
print("unwrap:", method, flush=True)
if os.environ.get("UV_DIAG"):
    _uv = np.array([d.uv for d in tmp_me.uv_layers["UVMap"].data], float)
    _ls = [p.loop_start for p in tmp_me.polygons]
    _lt = [p.loop_total for p in tmp_me.polygons]
    for s in ISL:
        q = [(_uv[_ls[f]:_ls[f] + _lt[f]]) for f in s]
        nan = sum(1 for x in q if np.isnan(x).any())
        sa = [0.5 * float(np.sum(x[:, 0] * np.roll(x[:, 1], -1) - np.roll(x[:, 0], -1) * x[:, 1])) for x in q]
        sa = np.array(sa)
        neg = min((sa < 0).sum(), (sa > 0).sum())
        a3 = np.array([bm.faces[f].calc_area() for f in s])
        r = np.sqrt(a3 / np.maximum(np.abs(sa), 1e-15)); r /= np.sqrt(a3.sum() / max(np.abs(sa).sum(), 1e-15))
        print("ISL %-6s %5d faces nan %d flipped %d density p5 %.2f p95 %.2f" %
              (LAB[s[0]], len(s), nan, neg, *np.nanpercentile(r, [5, 95])), flush=True)
        if LAB[s[0]] == "head":
            bad = np.argsort(r)[:15]
            for b in bad:
                c = bm.faces[s[b]].calc_center_median()
                print("   low-density face %d at (%.3f %.3f %.3f) r=%.3f nverts %d" % (s[b], c.x, c.y, c.z, r[b],
                      len(bm.faces[s[b]].verts)), flush=True)
            hb = {e.index for f in s for e in bm.faces[f].edges if e.index in SEAM}
            print("   head seam edges", len(hb), "loops", [len(c) for c in comps(hb)], flush=True)


LS = np.array([p.loop_start for p in tmp_me.polygons])
LT = np.array([p.loop_total for p in tmp_me.polygons])
LV = np.array([l.vertex_index for l in tmp_me.loops])
UV = np.array([d.uv for d in tmp_me.uv_layers["UVMap"].data], float)
FL = [list(range(LS[i], LS[i] + LT[i])) for i in range(NF)]
LOOP_AT = {(f, LV[l]): l for f in range(NF) for l in FL[f]}


def area3(f):
    return bm.faces[f].calc_area()


def area2(f, uv=None):
    uv = UV if uv is None else uv
    q = uv[FL[f]]
    return 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))


# ------------------------------------------------------------------ orient, mirror, symmetrise
def up_field(lab, f, vi):
    p = co[vi]
    if lab == "arm":
        return float(np.dot(p, a_ax * np.array([np.sign(p[0]), 1, 1])))
    if lab == "hand":
        return float(np.dot(p - hc * np.array([np.sign(p[0]), 1, 1]), h_len * np.array([np.sign(p[0]), 1, 1])))
    if lab == "foot" and f in SOLE:
        return -p[1]
    return p[2]


isl_of = np.zeros(NF, int)
for k, s in enumerate(ISL):
    isl_of[s] = k
done = set()
for k, s in enumerate(ISL):
    lab = LAB[s[0]]
    loops = [l for f in s for l in FL[f]]
    # scale: one texel density per texture set (uv area = 3D area)
    a3 = sum(area3(f) for f in s)
    a2 = sum(abs(area2(f)) for f in s)
    UV[loops] *= math.sqrt(a3 / max(a2, 1e-12))
    # mirror the uv if it came out flipped
    if sum(area2(f) for f in s) < 0:
        UV[loops, 0] *= -1
    # rotate so the up field points +v (least squares gradient in uv)
    f_ = np.array([up_field(lab, f, LV[l]) for f in s for l in FL[f]])
    A = np.c_[UV[loops], np.ones(len(loops))]
    g = np.linalg.lstsq(A, f_, rcond=None)[0][:2]
    ang = math.atan2(g[1], g[0])
    rot = math.pi / 2 - ang
    c_, s_ = math.cos(rot), math.sin(rot)
    UV[loops] = UV[loops] @ np.array([[c_, s_], [-s_, c_]])

for k, s in enumerate(ISL):
    if k in done:
        continue
    mk = isl_of[FM[s[0]]]
    loops = [l for f in s for l in FL[f]]
    if mk == k:                                       # symmetric island: average with its mirror image
        cl = [l for l in loops if CEN[LV[l]]]
        u0 = UV[cl, 0].mean() if cl else UV[loops, 0].mean()
        new = UV.copy()
        for f in s:
            for l in FL[f]:
                m = LOOP_AT[(FM[f], VM[LV[l]])]
                new[l] = 0.5 * (UV[l] + np.array([2 * u0 - UV[m, 0], UV[m, 1]]))
        UV[loops] = new[loops]
        done.add(k)
    else:                                             # left/right pair: the -x island copies the +x one mirrored
        src, dst = (k, mk) if co[[v.index for v in bm.faces[s[0]].verts]].mean(0)[0] > 0 else (mk, k)
        for f in ISL[dst]:
            for l in FL[f]:
                m = LOOP_AT[(FM[f], VM[LV[l]])]
                UV[l] = (-UV[m, 0], UV[m, 1])
        done |= {k, mk}

# ------------------------------------------------------------------ materials, pack per texture set
HEAD_SET = {"head", "ear"}
MAT_OF = np.array([0 if LAB[f] in HEAD_SET else 1 for f in range(NF)])
tmp_me.uv_layers["UVMap"].data.foreach_set("uv", UV.ravel().tolist())
tmp_me.polygons.foreach_set("material_index", MAT_OF.tolist())
bpy.context.scene.tool_settings.use_uv_select_sync = True
bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True)
for mi in (0, 1):
    bpy.ops.object.mode_set(mode="EDIT")
    ebm = bmesh.from_edit_mesh(tmp_me)
    for f in ebm.faces:
        f.select_set(False)
    for f in ebm.faces:
        if MAT_OF[f.index] == mi:
            f.select_set(True)
    ebm.select_flush_mode()
    bmesh.update_edit_mesh(tmp_me)
    bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=False, scale=True, margin_method="FRACTION",
                            margin=MARGIN, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
UV = np.array([d.uv for d in tmp_me.uv_layers["UVMap"].data], float)

# ------------------------------------------------------------------ checks
for mi, name in enumerate(MATS):
    fs = [f for f in range(NF) if MAT_OF[f] == mi]
    q = UV[[l for f in fs for l in FL[f]]]
    a2 = sum(abs(area2(f)) for f in fs)
    print("%s: %d faces, uv bounds %.3f..%.3f x %.3f..%.3f, coverage %.1f%%" %
          (name, len(fs), q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max(), 100 * a2), flush=True)


def stretch(P):
    """per face: sqrt(3D area / uv area) normalised per texture set (1 = average density)"""
    a3 = np.array([0.0] * NF)
    for f in range(NF):
        vs = [LV[l] for l in FL[f]]
        q = P[vs]
        a3[f] = 0.5 * np.linalg.norm(sum(np.cross(q[i], q[(i + 1) % len(q)]) for i in range(len(q))))
    a2 = np.array([abs(area2(f)) for f in range(NF)])
    r = np.sqrt(a3 / np.maximum(a2, 1e-12))
    for mi in (0, 1):
        m = MAT_OF == mi
        r[m] /= np.sum(a3[m]) ** 0.5 / np.sum(a2[m]) ** 0.5
    return r


flips = sum(1 for f in range(NF) if area2(f) <= 0)
print("uv flipped / degenerate faces: %d" % flips, flush=True)
for nm, P in (("male", P0), ("female", P1)):
    r = stretch(P)
    print("density %s (1 = set average): p5 %.2f  p50 %.2f  p95 %.2f  min %.2f  max %.2f" %
          (nm, *np.percentile(r, [5, 50, 95]), r.min(), r.max()), flush=True)
    for lab in sorted(set(LAB)):
        m = np.array([LAB[f] == lab for f in range(NF)])
        print("   %-6s p5 %.2f p95 %.2f" % (lab, *np.percentile(r[m], [5, 95])), flush=True)

# ------------------------------------------------------------------ write to the three outputs
mats = []
for name in MATS:
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mats.append(m)
SEAM_A = np.array([e.index in SEAM for e in bm.edges])
bm.free()
bpy.data.objects.remove(tmp)
bpy.data.meshes.remove(tmp_me)


def apply(mesh):
    lv = np.array([l.vertex_index for l in mesh.loops])
    assert len(mesh.polygons) == NF and np.array_equal(lv, LV), "face order differs from the template"
    for u in list(mesh.uv_layers):
        mesh.uv_layers.remove(u)
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", UV.ravel().tolist())
    mesh.materials.clear()
    for m in mats:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", MAT_OF.tolist())
    # seams are stored too (handy for editing the layout later)
    mesh.edges.foreach_set("use_seam", SEAM_A.tolist())
    mesh.update()


def save(blend, obj_name):
    if blend != "base_shared":
        bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
        for name in MATS:
            if bpy.data.materials.get(name) is None:
                bpy.data.materials.new(name)
        mats[:] = [bpy.data.materials[n] for n in MATS]
    o = bpy.data.objects[obj_name]
    apply(o.data)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    for x in bpy.context.scene.objects:
        x.select_set(x is o)
    bpy.ops.export_scene.fbx(filepath=os.path.join(C.OUTPUT, blend + ".fbx"), use_selection=True,
                             apply_scale_options="FBX_SCALE_ALL", mesh_smooth_type="FACE")
    print("saved output/%s.blend/.fbx" % blend, flush=True)


if os.environ.get("UV_DRY"):
    sys.exit(0)
if os.environ.get("UV_PREVIEW"):              # write only a preview copy of base_shared (no FBX, outputs untouched)
    apply(bpy.data.objects["base"].data)
    bpy.ops.wm.save_as_mainfile(filepath=os.environ["UV_PREVIEW"])
    sys.exit(0)
save("base_shared", "base")
save("male_base", "male_base")
save("female_base", "female_base")
