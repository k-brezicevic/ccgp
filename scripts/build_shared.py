"""Shared topology: refit the template sex's low-poly mesh onto the other sex's own build, so both models have
identical vertices and faces (the second becomes a morph target / shape key of the first).

Run: blender -b work/<target>_own.blend --factory-startup -P scripts/build_shared.py -- <template> <target>
In:  output/<template>_base.blend (template topology); <target>_base in the opened file (the target's own build,
     used as the surface to fit). Both need the vertex attributes build_lowpoly.py writes: hand_id, arm, ear.
Out: output/<target>_base.blend / .fbx  (template topology on the target's surface)
     output/base_shared.blend / .fbx    (object "base": the template with a shape key named <target>)

Parts: body, arm (procedural tube + shoulder cap + hand) and ear flap. Arm and torso lie a few mm apart in the
armpit slit, the ear flap a few mm off the head: each part is warped and fitted on its own, blended only across the
edges where it joins the body (so never across those gaps).
 1. matched point pairs (template -> target): cross-sections (legs and feet, torso, neck and head) sliced at
    corresponding heights and sampled at the same normalised angles; face landmarks. Exact correspondences where
    both builds share a procedure: the hand verts (hand_id: same cage), the arm tube + cap ring verts (arm_ring /
    arm_col: each goes to the same fraction of its column on the target)
 2. warps: body = RBF (kernel r + linear part) through the body pairs; arm = RBF through the exact arm pairs; ear =
    direct map between the two flaps (angle and fraction of radius around the outline centre, height above the
    head). Body verts within a few edge rings of a join take a share of the part's warp.
 3. fit: alternate projection onto the same part of the target surface (nearest point whose normal agrees with the
    vertex normal) with a Laplacian step that keeps the warped template's local shape (edge layout and density);
    hand and arm verts pinned to their exact target positions; left/right kept symmetric
 4. untangle crossing or collapsed faces (relax along the surface); 5. open folds; 6. round the arm under the armpit;
 7. nostrils: the template's ring layout, mapped onto her skin around them; stats
"""
import sys, os, json, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import common as C
import head

args = sys.argv[sys.argv.index("--") + 1:]
TPL, TGT = args[0], args[1]

N_LEG, N_TORSO = 44, 64                # cross-section slices per part
ARM_SUB = 2                             # every n-th mapped arm vert is an RBF control point (all are pinned)
A_LEG, A_TORSO = 16, 28                # sample angles per slice
EAR_BIN = 7.5                           # deg, angular bins of the flap outlines the ear is mapped between
LEG_SUB = 2                             # every n-th mapped leg vert is an RBF control point (all are pinned)
HAND_SUB = 6                            # every n-th hand vert is an RBF control point (all are pinned in the fit)
RBF_LAMBDA = 2e-5                       # RBF regularisation (smooths noisy section pairs)
FIT_ITERS = 40
SHAPE_KEY = "Body_Sex"                   # the target as a shape key on base_shared (params/ccgp_params.json)
BETA = (0.6, 0.12)                      # Laplacian weight, first -> last fit iteration
TUBE_PIN_T = 0.8                        # arm tube verts pinned up to this fraction of the tube (the rest relax)
RELAX_ITERS, RELAX_STEP = 40, 0.5      # 3b. tangential relaxation toward the template's proportions
RELAX_Z, RELAX_FADE = (0.60, 0.91), 0.04
FOLD_DEG, FOLD_PASSES = 100, 30          # 5. folds: neighbour faces turned more than this; smoothing passes
PIT_R, PIT_PASSES = 0.06, 12             # 6. arm round-off under the armpit: radius (m), smoothing passes
CAP_ARMPIT = 0.02                       # m above the template cap's lowest vert: cap verts below stay on her arm
SMOOTH_ABOVE = 0.08                     # m above the template cap's lowest vert: smoothed surface only above
RELAX_SUBDIV = 2                        # her surface is smoothed by this many subdivision levels for 3b  # its band (fraction of her height) and fade width
NORMAL_OK = 0.3                         # projection target accepted if its normal . vertex normal exceeds this
RAY_MAX = 0.03                          # m, fallback projection along +-normal reaches this far
MAX_PAIR = 0.25                         # m, pairs further apart than this are discarded (bad slice)
UNTANGLE_PASSES, UNTANGLE_PROJ = 60, 40  # untangle passes in all / with projection onto the surface
NOS_R, NOS_CTL = (1.6, 2.6), 0.8         # x the nostril radius: template layout inside, blended out to; control ring
MIN_AREA = 0.05                         # faces below this x their template area (scaled) count as collapsed
PART_BLEND = 3                          # edge rings over which a part's warp blends into the body's at the join
BODY, ARM, EAR = 0, 1, 2
PART_NAMES = ("body", "arm", "ear")


# ------------------------------------------------------------------ input
with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{TPL}_base.blend"), link=False) as (src, dst):
    dst.objects = [f"{TPL}_base"]
tpl_ob = dst.objects[0]
bpy.context.scene.collection.objects.link(tpl_ob)
tgt_ob = bpy.data.objects[f"{TGT}_base"]
for ob in (tpl_ob, tgt_ob):
    assert all(abs(ob.matrix_world[i][j] - (i == j)) < 1e-9 for i in range(4) for j in range(4)), ob.name


ATTRS = ("hand_id", "arm", "ear", "arm_ring", "arm_col", "leg_ring", "leg_col", "arm_cap")
OPT_ATTRS = ("mouth_slit", "nostril")            # copied from the template when it has them (not needed on the target)


def arrays(ob):
    me = ob.data
    for a in ATTRS:
        assert a in me.attributes, f"{ob.name}: attribute {a} missing - rebuild with the current build_lowpoly.py"
    V = np.array([v.co[:] for v in me.vertices])
    me.calc_loop_triangles()
    T = np.array([t.vertices[:] for t in me.loop_triangles])
    att = {a: np.array([d.value for d in me.attributes[a].data]) for a in ATTRS}
    L = np.where(att["ear"] == 1, EAR, np.where(att["arm"] == 1, ARM, BODY))
    Fp = [tuple(p.vertices) for p in me.polygons]
    return V, T, att["hand_id"], L, Fp, att["arm_ring"], att["arm_col"], att["leg_ring"], att["leg_col"], att["arm_cap"]


Vm, Tm, Hm, Lm, Fm, ARm, ACm, LRm, LCm, CAPm = arrays(tpl_ob)
Vf, Tf, Hf, Lf, Ff, ARf, ACf, LRf, LCf, CAPf = arrays(tgt_ob)
lms = {s: json.load(open(os.path.join(C.WORK, f"{s}_landmarks.json"))) for s in (TPL, TGT)}
hms = {s: head.head_model(s, lms[s]) for s in (TPL, TGT)}
print("template %s: %d verts %d faces | target %s: %d verts | template parts %s" %
      (TPL, len(Vm), len(Fm), TGT, len(Vf), dict(zip(PART_NAMES, np.bincount(Lm, minlength=3).tolist()))), flush=True)
bvh_m = BVHTree.FromPolygons([tuple(v) for v in Vm], Fm)
bvh_f = BVHTree.FromPolygons([tuple(v) for v in Vf], Ff)


# ------------------------------------------------------------------ 1. matched pairs
def contours(V, T, z, L):
    """closed cross-section polylines (x, y) of the mesh at height z, with a part label per point (-1: on an
    edge between two parts)"""
    d = V[:, 2] - z
    s = d > 0
    cnt = s[T].sum(1)
    pts, lab, nbr = {}, {}, collections.defaultdict(list)
    for t in T[(cnt == 1) | (cnt == 2)]:
        es = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if s[a] != s[b]:
                k = (a, b) if a < b else (b, a)
                es.append(k)
                if k not in pts:
                    w = d[a] / (d[a] - d[b])
                    pts[k] = V[a, :2] + w * (V[b, :2] - V[a, :2])
                    lab[k] = L[a] if L[a] == L[b] else -1
        if len(es) == 2:
            nbr[es[0]].append(es[1]); nbr[es[1]].append(es[0])
    loops, seen = [], set()
    for k0 in nbr:
        if k0 in seen:
            continue
        loop, prev, cur = [k0], None, k0
        seen.add(k0)
        while True:
            nx = [k for k in nbr[cur] if k != prev and k not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            seen.add(cur); loop.append(cur)
        if len(loop) >= 6:
            loops.append((np.array([pts[k] for k in loop]), np.array([lab[k] for k in loop])))
    return loops


def area_centroid(P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    if abs(a) < 1e-9:
        return 0.0, P.mean(0)
    return abs(a), np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * a)


def pick(loops, kind):
    """torso: the largest loop crossing x = 0; side: the largest loop entirely on the +x side"""
    best, ba = None, 0.0
    for P, lb in loops:
        cross = P[:, 0].min() < 0 < P[:, 0].max()
        if (kind == "torso") != cross or (kind == "side" and P[:, 0].min() < 0.002):
            continue
        a, _ = area_centroid(P)
        if a > ba:
            best, ba = (P, lb), a
    return best


def polar(P, lb, n):
    """n (point, label) on rays from the loop's centroid at equal angles in bbox-normalised coordinates (first
    hit); angle 0 = -y (front), increasing toward +x"""
    _, c = area_centroid(P)
    half = np.maximum((P.max(0) - P.min(0)) / 2, 1e-4)
    Q0 = (P - c) / half
    E_ = np.roll(Q0, -1, axis=0) - Q0
    out = []
    for k in range(n):
        th = 2 * math.pi * k / n
        u = np.array([math.sin(th), -math.cos(th)])
        den = u[0] * E_[:, 1] - u[1] * E_[:, 0]
        ok = np.abs(den) > 1e-12
        sd = np.where(ok, den, 1)
        t = np.where(ok, (Q0[:, 0] * E_[:, 1] - Q0[:, 1] * E_[:, 0]) / sd, -1)
        sp = np.where(ok, (Q0[:, 0] * u[1] - Q0[:, 1] * u[0]) / sd, -1)
        hit = ok & (t > 0) & (sp >= 0) & (sp <= 1)
        if not hit.any():
            out.append(None); continue
        j = np.flatnonzero(hit)[np.argmin(t[hit])]
        l0, l1 = lb[j], lb[(j + 1) % len(lb)]
        out.append((c + half * u * t[j], l0 if l0 == l1 else -1))
    return out


def mono(ka, kb):
    """drop keys that break monotonicity in either list"""
    a, b = [ka[0]], [kb[0]]
    for x, y in zip(ka[1:], kb[1:]):
        if x > a[-1] + 1e-4 and y > b[-1] + 1e-4:
            a.append(x); b.append(y)
    return a, b


def keys(s):
    l, h = lms[s], hms[s]
    return [l["crotch"], l["armpit"], l["shoulder"][1], l["neck"], h["z_men"], h["dbg"]["z_nose"],
            h["face"]["brow"], h["z_top"]]


cm = 0.01
lmA, lmB = lms[TPL], lms[TGT]
pairs_a, pairs_b, pparts = [], [], []
MIR = np.array([-1.0, 1, 1])


def parts_of(la, lb):
    """parts whose warp a pair steers: its own part, or on a border every part it touches plus the body"""
    if la == lb and la >= 0:
        return frozenset([la])
    return frozenset({la, lb, BODY} - {-1})


def add(pa, pb, parts, mirror=False):
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    if np.linalg.norm(pa - pb) > MAX_PAIR:
        return
    pairs_a.append(pa); pairs_b.append(pb); pparts.append(parts)
    if mirror and abs(pa[0]) > 1e-4:
        pairs_a.append(pa * MIR); pairs_b.append(pb * MIR); pparts.append(parts)


def sections(zs_a, zs_b, kind, n_ang, mirror):
    miss = 0
    for za, zb in zip(zs_a, zs_b):
        La, Lb = pick(contours(Vm, Tm, za, Lm), kind), pick(contours(Vf, Tf, zb, Lf), kind)
        if La is None or Lb is None:
            miss += 1; continue
        for ra, rb in zip(polar(*La, n_ang), polar(*Lb, n_ang)):
            if ra is not None and rb is not None:
                (qa, la), (qb, lb_) = ra, rb
                add((qa[0], qa[1], za), (qb[0], qb[1], zb), parts_of(la, lb_), mirror)
    return miss


# feet: heights scaled by the crotch height, up to the leg tube (the tube and the pelvis band above it are mapped
# ring by ring, below)
ca, cb = lmA["crotch"] * cm, lmB["crotch"] * cm
z_tube = float(Vm[LRm == 1, 2].min()) - 0.005
zs = np.linspace(0.006, z_tube, max(4, int(round(N_LEG * z_tube / (ca - 0.015)))))
m1 = sections(zs, zs * cb / ca, "side", A_LEG, True)
# torso, neck and head: piecewise-linear between the body / face landmark heights
ka, kb = mono([k * cm for k in keys(TPL)], [k * cm for k in keys(TGT)])
zs = np.linspace(ka[0] + 0.01, ka[-1] - 0.012, N_TORSO)
m2 = sections(zs, [float(np.interp(z, ka, kb)) for z in zs], "torso", A_TORSO, False)
n_sec = len(pairs_a)


def crown(V):
    return V[int(np.argmax(V[:, 2] - 10 * np.abs(V[:, 0])))]


add(crown(Vm), crown(Vf), frozenset([BODY]))


def hit_label(bvh, V, L, Fp, origin, direction):
    h = bvh.ray_cast(Vector(origin), Vector(direction))
    if h[0] is None:
        return None, None
    ls = {int(L[i]) for i in Fp[h[2]]}
    return np.array(h[0][:]), (ls.pop() if len(ls) == 1 else -1)


def face_points(s):
    """(view, u, z) in cm: front view (x, z) points get a ray from the front, side view (y, z) a ray from +x"""
    f, d = hms[s]["face"], hms[s]["dbg"]
    out = {}
    for k in ("eye_outer", "eye_inner", "mouth_corner", "ala"):
        out[k] = ("f", f[k][0], f[k][1])
    ex = (f["eye_outer"][0] + f["eye_inner"][0]) / 2
    out["brow_mid"] = ("f", ex, f["brow"])
    out["lid_top"] = ("f", ex, f["lid_top"])
    out["lid_bottom"] = ("f", ex, f["lid_bottom"])
    for k, z in (("glabella", f["brow"]), ("nasion", d["z_nas"]), ("nose_tip", d["z_nose"]), ("subnasale", d["z_sub"]),
                 ("lip_top", f["lip_top"]), ("lip_line", f["lip_line"]), ("lip_bottom", f["lip_bottom"]),
                 ("pogonion", d["z_pog"])):
        out[k] = ("f", 0.0, z)
    return out


def cast(s, view, u, z):
    V, L, Fp, bvh = (Vm, Lm, Fm, bvh_m) if s == TPL else (Vf, Lf, Ff, bvh_f)
    if view == "f":
        return hit_label(bvh, V, L, Fp, (u * cm, -1.0, z * cm), (0, 1, 0))
    return hit_label(bvh, V, L, Fp, (1.0, u * cm, z * cm), (-1, 0, 0))


fa, fb = face_points(TPL), face_points(TGT)
n_face = 0
for k in fa:
    (qa, la), (qb, lb_) = cast(TPL, *fa[k]), cast(TGT, *fb[k])
    if qa is None or qb is None:
        print("  face landmark %s: no hit" % k, flush=True); continue
    for _ in range(4):                          # face points weigh more: repeated at tiny offsets
        add(qa, qb, parts_of(la, lb_), mirror=True); n_face += 1
        qa = qa + np.array([0, 0, 1e-4]); qb = qb + np.array([0, 0, 1e-4])


# hands: exact correspondence by hand_id (and side)
def hand_index(V, H):
    return {(int(h), bool(V[i, 0] > 0)): i for i, h in enumerate(H) if h > 0}


him, hif = hand_index(Vm, Hm), hand_index(Vf, Hf)
common_h = sorted(set(him) & set(hif))
assert len(common_h) == len(him) == len(hif), "hand ids differ between the builds"
for key in common_h:
    if key[0] % HAND_SUB == 0:
        add(Vm[him[key]], Vf[hif[key]], frozenset([ARM]))
# arm: both arms are the same procedural tube + cap (ARM_SEGS columns, a different number of rings per sex): each
# template ring vert goes to the same fraction of its column's length on the target's column. With a cap flag the
# column is split at the tube top: parameter 0..1 along the tube, 1..2 along the shoulder cap (the cap ring counts
# differ a lot - male 7, female 2 - so a single fraction slid the male's tube top into her cap and squeezed the cap)
def columns(V, AR, AC, CAP=None):
    cols = collections.defaultdict(list)
    for i in np.flatnonzero(AR > 0):
        cols[(int(AC[i]), bool(V[i, 0] > 0))].append((int(AR[i]), i))
    out = {}
    for key, lst in cols.items():
        idx = [i for _, i in sorted(lst)]
        seg = np.linalg.norm(np.diff(V[idx], axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if CAP is None or not CAP[idx].any():
            out[key] = (idx, cum / max(cum[-1], 1e-9))
            continue
        b = int(np.flatnonzero(CAP[idx] == 0).max())      # tube top ring
        t = np.empty(len(idx))
        t[:b + 1] = cum[:b + 1] / max(cum[b], 1e-9)
        t[b + 1:] = 1 + (cum[b + 1:] - cum[b]) / max(cum[-1] - cum[b], 1e-9)
        out[key] = (idx, t)
    return out


# Only the tube verts are pinned (tube fraction -> tube fraction). The shoulder caps differ in extent (the male's
# covers far more of the deltoid: 7 rings vs 2), so pinning cap to cap squeezed the male cap into hers: cap verts
# get RBF guides from the whole-column fraction, then are fitted onto her arm or torso surface and relaxed (step 3b)
colm, colf = columns(Vm, ARm, ACm, CAPm), columns(Vf, ARf, ACf, CAPf)
colm_all, colf_all = columns(Vm, ARm, ACm), columns(Vf, ARf, ACf)
assert set(colm) == set(colf), "arm columns differ between the builds"
arm_map, cap_guide = {}, {}
for key, (idx, t) in colm.items():
    idf, tf = colf[key]
    for i, ti in zip(idx, t):
        if not CAPm[i]:
            q = np.array([np.interp(ti, tf, Vf[idf, c]) for c in range(3)])
            if ti <= TUBE_PIN_T:
                arm_map[i] = q
            else:                     # top of the tube: free, so the move into the cap spreads over a few rings
                cap_guide[i] = q
    (idx_a, t_a), (idf_a, tf_a) = colm_all[key], colf_all[key]
    for i, ti in zip(idx_a, t_a):
        if CAPm[i]:
            cap_guide[i] = np.array([np.interp(ti, tf_a, Vf[idf_a, c]) for c in range(3)])
for j, (i, q) in enumerate(sorted(list(arm_map.items()) + list(cap_guide.items()))):
    if j % ARM_SUB == 0:
        add(Vm[i], q, frozenset([ARM]))
print("arm: %d columns, rings template %d / target %d (cap %d / %d), %d tube verts pinned, %d cap verts guided" %
      (len(colm) // 2, ARm.max(), ARf.max(), ARm[CAPm > 0].max() - ARm[(ARm > 0) & (CAPm == 0)].max(),
       ARf[CAPf > 0].max() - ARf[(ARf > 0) & (CAPf == 0)].max(), len(arm_map), len(cap_guide)), flush=True)
# legs: the same procedural tube + pelvis band in both builds (LEG_SEGS columns from the ankle to just under the
# pelvis cut, a different number of rings per sex): mapped like the arm columns
lcm, lcf = columns(Vm, LRm, LCm), columns(Vf, LRf, LCf)
assert set(lcm) == set(lcf), "leg columns differ between the builds"
leg_map = {}
for key, (idx, t) in lcm.items():
    idf, tf = lcf[key]
    for i, ti in zip(idx, t):
        leg_map[i] = np.array([np.interp(ti, tf, Vf[idf, c]) for c in range(3)])
for j, (i, q) in enumerate(sorted(leg_map.items())):
    if j % LEG_SUB == 0:
        add(Vm[i], q, frozenset([BODY]))
print("leg: %d columns, rings template %d / target %d, %d verts mapped" %
      (len(lcm) // 2, LRm.max(), LRf.max(), len(leg_map)), flush=True)
cnt = collections.Counter(tuple(sorted(PART_NAMES[i] for i in p)) for p in pparts)
print("pairs: %d (sections %d, slices missed leg %d torso %d; face %d; %d hand verts pinned) %s" %
      (len(pairs_a), n_sec, m1, m2, n_face, len(common_h), dict(cnt)), flush=True)

# ------------------------------------------------------------------ 2. RBF warp per part, blended at the joins
PA, PB = np.array(pairs_a), np.array(pairs_b)


def rbf(sel, name):
    X, Y = PA[sel], PB[sel]
    _, uniq = np.unique(np.round(X, 6), axis=0, return_index=True)
    X, Y = X[np.sort(uniq)], Y[np.sort(uniq)]
    k = len(X)
    A = np.zeros((k + 4, k + 4))
    A[:k, :k] = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2) + RBF_LAMBDA * np.eye(k)
    Px = np.hstack([np.ones((k, 1)), X])
    A[:k, k:] = Px; A[k:, :k] = Px.T
    sol = np.linalg.solve(A, np.vstack([Y - X, np.zeros((4, 3))]))
    Wr, Cp = sol[:k], sol[k:]

    def warp(P):
        out = np.empty_like(P)
        for i in range(0, len(P), 2000):
            Q = P[i:i + 2000]
            out[i:i + 2000] = Q + np.linalg.norm(Q[:, None, :] - X[None, :, :], axis=2) @ Wr + \
                np.hstack([np.ones((len(Q), 1)), Q]) @ Cp
        return out
    res = np.linalg.norm(warp(X) - Y, axis=1)
    print("RBF %s: %d control points, residual mean %.2f max %.2f mm" % (name, k, res.mean() * 1000, res.max() * 1000),
          flush=True)
    return warp


n = len(Vm)
E = np.array([e.vertices[:] for e in tpl_ob.data.edges])
deg = np.bincount(E.ravel(), minlength=n).astype(float)


def nb_avg(P):
    S = np.zeros_like(P)
    np.add.at(S, E[:, 0], P[E[:, 1]]); np.add.at(S, E[:, 1], P[E[:, 0]])
    return S / deg[:, None]


# body: every pair touching the body; arm: only the exact arm pairs (mapped ring verts, hand verts)
warps = {BODY: rbf(np.array([BODY in p for p in pparts]), "body"),
         ARM: rbf(np.array([p == frozenset([ARM]) for p in pparts]), "arm")}


# ear: both flaps are built by the same procedure (face_build.build_ear), so they are mapped directly: same angle
# around the traced outline's centre and fraction of the flap's radius at that angle (side view), height above the
# head scaled by the ratio of the two flaps' heights
def head_plane(V, L, Fp):
    """the head surface under the flap (the flap was extruded from it, so there is a hole there): a plane
    x = a + b y + c z through the attachment ring (body verts sharing a face with a flap vert, +x side)"""
    ring = {i for f in Fp if any(L[j] == EAR for j in f) for i in f if L[i] != EAR and V[i, 0] > 0}
    R = V[sorted(ring)]
    coef = np.linalg.lstsq(np.c_[np.ones(len(R)), R[:, 1], R[:, 2]], R[:, 0], rcond=None)[0]
    return lambda y, z: coef[0] + coef[1] * y + coef[2] * z


hp_m, hp_f = head_plane(Vm, Lm, Fm), head_plane(Vf, Lf, Ff)


def flap_height(V, L, hp):
    i = np.flatnonzero((L == EAR) & (V[:, 0] > 0))
    return float((V[i, 0] - hp(V[i, 1], V[i, 2])).max())


def mesh_outline(V, L, c):
    """radius vs angle of the built flap (its vertices, +x side) around c: max radius per EAR_BIN-degree bin"""
    i = np.flatnonzero((L == EAR) & (V[:, 0] > 0))
    d = V[i, 1:] - c
    th, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    A_ = np.radians(np.arange(0, 360, EAR_BIN))
    R_ = np.array([r[m].max() if (m := np.abs((th - a + np.pi) % (2 * np.pi) - np.pi) < np.radians(0.8 * EAR_BIN)).any()
                   else np.nan for a in A_])
    ok_ = ~np.isnan(R_)                                   # empty bins: interpolated from their neighbours
    R_ = np.interp(A_, np.concatenate([A_[ok_] - 2 * np.pi, A_[ok_], A_[ok_] + 2 * np.pi]), np.tile(R_[ok_], 3))
    A3, R3 = np.concatenate([A_ - 2 * np.pi, A_, A_ + 2 * np.pi]), np.tile(R_, 3)
    return lambda t: np.interp((t + np.pi) % (2 * np.pi) - np.pi, A3, R3)


ecm, ecf = [np.array(hms[s_]["face"]["ear_contour"], float).mean(0) * cm for s_ in (TPL, TGT)]   # outline centres
Rm_, Rf_ = mesh_outline(Vm, Lm, ecm), mesh_outline(Vf, Lf, ecf)
k_ear = flap_height(Vf, Lf, hp_f) / flap_height(Vm, Lm, hp_m)


def ear_warp(P):
    out = P.copy()
    for i, p in enumerate(P):
        sg = 1.0 if p[0] >= 0 else -1.0
        d = p[1:] - ecm
        th = math.atan2(d[1], d[0])
        fr = math.hypot(*d) / max(float(Rm_(th)), 1e-6)
        y, z = ecf + fr * float(Rf_(th)) * np.array([math.cos(th), math.sin(th)])
        out[i] = (sg * (hp_f(y, z) + (abs(p[0]) - hp_m(p[1], p[2])) * k_ear), y, z)
    return out


warps[EAR] = ear_warp
print("ear: mapped by the flap outlines, flap height x %.2f" % k_ear, flush=True)
# part weights: arm and ear verts follow their own warp entirely; body verts within a few edge rings of a join take
# a share of the part's warp (the labels diffused along edges only: never across a gap)
D = np.eye(3)[Lm]
for _ in range(PART_BLEND):
    D = 0.5 * D + 0.5 * nb_avg(D)
D[Lm != BODY] = np.eye(3)[Lm[Lm != BODY]]
Wp = sum(D[:, k:k + 1] * warps[k](Vm) for k in warps)

# ------------------------------------------------------------------ 3. fit onto the same part of the target
bvh_part = {k: BVHTree.FromPolygons([tuple(v) for v in Vf], [f for f in Ff if any(Lf[i] == k for i in f)])
            for k in (BODY, ARM, EAR)}
# template cap verts (and the torso verts around the cap) land on her arm or torso: she has torso where he has cap
CAPK = 3
bvh_part[CAPK] = BVHTree.FromPolygons([tuple(v) for v in Vf], [f for f in Ff if any(Lf[i] != EAR for i in f)])
# the same parts on her surface smoothed by subdivision (limit surface): the relaxation (3b) snaps onto this, so
# the denser template verts do not pick up the corners of her coarser faces (bumpy shoulder line from the front)
def smooth_parts(ob, L, levels):
    me = ob.data
    for k in (BODY, ARM):
        me.attributes.new(f"_p{k}", "FLOAT", "POINT").data.foreach_set("value", (L == k).astype(float).tolist())
    md = ob.modifiers.new("_ss", "SUBSURF"); md.levels = md.render_levels = levels
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); m = ev.to_mesh()
    Vs = [v.co[:] for v in m.vertices]
    ind = {k: np.array([d.value for d in m.attributes[f"_p{k}"].data]) > 0.01 for k in (BODY, ARM)}
    Fs = [tuple(p_.vertices) for p_ in m.polygons]
    out = {k: BVHTree.FromPolygons(Vs, [f for f in Fs if ind[k][list(f)].any()]) for k in (BODY, ARM)}
    out[CAPK] = BVHTree.FromPolygons(Vs, [f for f in Fs if (ind[BODY] | ind[ARM])[list(f)].any()])
    ev.to_mesh_clear(); ob.modifiers.remove(md)
    for k in (BODY, ARM):
        me.attributes.remove(me.attributes[f"_p{k}"])
    return out


bvh_smooth = smooth_parts(tgt_ob, Lf, RELAX_SUBDIV)
cap_v = CAPm > 0
for i in cap_guide:
    cap_v[i] = True
# ... but not down in the armpit, where arm and torso are a few mm apart (a cap vert there snapped onto her torso
# side: spike): those stay on her arm
cap_v &= Vm[:, 2] > Vm[CAPm > 0, 2].min() + CAP_ARMPIT
part_of = np.where(cap_v, CAPK, Lm)


def vnormals(P):
    Nn = np.zeros_like(P)
    a, b, c = P[Tm[:, 0]], P[Tm[:, 1]], P[Tm[:, 2]]
    fn = np.cross(b - a, c - a)
    for j in range(3):
        np.add.at(Nn, Tm[:, j], fn)
    return Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)


# mirror partner of every template vert (the template is symmetric)
kd = KDTree(n)
for i, v in enumerate(Vm):
    kd.insert(v, i)
kd.balance()
mi = np.array([kd.find((-v[0], v[1], v[2]))[1] for v in Vm])
centre = mi == np.arange(n)

pinned = np.zeros(n, bool)
Ppin = np.zeros((n, 3))
for key in common_h:
    pinned[him[key]] = True
    Ppin[him[key]] = Vf[hif[key]]
for i, q in list(arm_map.items()) + list(leg_map.items()):
    pinned[i] = True
    Ppin[i] = q


def project(P, Nv):
    Q, ok = P.copy(), np.zeros(n, bool)
    for i in range(n):
        if pinned[i]:
            continue
        p, nv = Vector(P[i]), Vector(Nv[i])
        bv = bvh_part[part_of[i]]
        loc, fn, _, _ = bv.find_nearest(p)
        if loc is not None and fn.dot(nv) > NORMAL_OK:
            Q[i] = loc; ok[i] = True; continue
        best = None
        for sg in (1.0, -1.0):
            h = bv.ray_cast(p, nv * sg, RAY_MAX)
            if h[0] is not None and h[1].dot(nv) > NORMAL_OK and (best is None or h[3] < best[3]):
                best = h
        if best is not None:
            Q[i] = best[0]; ok[i] = True
    return Q, ok


def symmetrize(P):
    P = 0.5 * (P + P[mi] * MIR)
    P[centre, 0] = 0.0
    return P


dW = nb_avg(Wp) - Wp
P = Wp.copy()
P[pinned] = Ppin[pinned]
for it in range(FIT_ITERS):
    beta = BETA[0] + (BETA[1] - BETA[0]) * it / (FIT_ITERS - 1)
    Q, ok = project(P, vnormals(P))
    L = nb_avg(P) - dW
    P = np.where(ok[:, None], (1 - beta) * Q + beta * L, L)
    P[pinned] = Ppin[pinned]
    P = symmetrize(P)
Q, ok = project(P, vnormals(P))
P = np.where(ok[:, None], Q, P)
P[pinned] = Ppin[pinned]
P = symmetrize(P)
print("fit: %d iterations, %d verts without a compatible surface point" % (FIT_ITERS, (~ok & ~pinned).sum()), flush=True)

# ------------------------------------------------------------------ 3b. shape-preserving relaxation (shoulders, chest)
# The fit keeps the warp's local shape (dW), and the warp squeezes faces where the two builds split arm and torso
# differently (armpit, shoulder top, chest). Here verts slide along her surface toward the template's own local
# proportions (template Laplacian scaled to her size; only the tangential part of each move), snapping back onto
# the surface each pass. Hands, arm tube and legs stay pinned; the band fades out above the waist and below the neck.
Hf_ = Vf[:, 2].max()
_z = P[:, 2] / Hf_
_sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
w_rel = _sm((_z - RELAX_Z[0]) / RELAX_FADE) * _sm((RELAX_Z[1] - _z) / RELAX_FADE)
w_rel[pinned | (Lm == EAR)] = 0.0
_s_lin = math.sqrt(float(np.median(np.linalg.norm(np.cross(P[Tm[:, 1]] - P[Tm[:, 0]], P[Tm[:, 2]] - P[Tm[:, 0]]), axis=1) /
                                   np.maximum(np.linalg.norm(np.cross(Vm[Tm[:, 1]] - Vm[Tm[:, 0]], Vm[Tm[:, 2]] - Vm[Tm[:, 0]]), axis=1), 1e-12))))
dT = (nb_avg(Vm) - Vm) * _s_lin
rel_i = np.flatnonzero(w_rel > 0)
# the smoothed surface only above the armpit: in the armpit slit the smoothed arm and torso close in on each other
use_sm = (w_rel > 0) & (Vm[:, 2] > Vm[CAPm > 0, 2].min() + SMOOTH_ABOVE)
for it in range(RELAX_ITERS):
    Nv = vnormals(P)
    dv = nb_avg(P) - dT - P
    dv -= (dv * Nv).sum(1, keepdims=True) * Nv
    P = P + RELAX_STEP * w_rel[:, None] * dv
    for i in rel_i:
        loc, fn, _, _ = (bvh_smooth if use_sm[i] else bvh_part)[part_of[i]].find_nearest(Vector(P[i]))
        if loc is not None and fn.dot(Vector(Nv[i])) > NORMAL_OK:
            P[i] = loc
    P = symmetrize(P)
print("relax: %d iterations on %d verts (z %.2f-%.2f H)" % (RELAX_ITERS, len(rel_i), *RELAX_Z), flush=True)


# ------------------------------------------------------------------ 4. untangle crossing faces
def face_areas(P):
    a, b, c = P[Tm[:, 0]], P[Tm[:, 1]], P[Tm[:, 2]]
    ta = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    fa_ = np.zeros(len(Fm))
    np.add.at(fa_, tri_face, ta)
    return fa_


tri_face = np.array([t.polygon_index for t in tpl_ob.data.loop_triangles])
A_TPL = face_areas(Vm)
A_SCALE = float(np.median(face_areas(P) / np.maximum(A_TPL, 1e-12)))     # overall area ratio target / template
A_MIN = MIN_AREA * A_SCALE * A_TPL                                      # per face


# quads split along both diagonals: the final check (BVHTree.FromBMesh) splits each quad along the diagonal that suits
# her shape, not always the template's, and a twisted quad in her armpit crossed only along the other one
_q = np.array([f for f in Fm if len(f) == 4], dtype=np.int64).reshape(-1, 4)
_qi = np.array([fi for fi, f in enumerate(Fm) if len(f) == 4], dtype=np.int64)
Tx = np.vstack([Tm, _q[:, [0, 1, 2]], _q[:, [0, 2, 3]], _q[:, [0, 1, 3]], _q[:, [1, 2, 3]]])
tri_fx = np.concatenate([tri_face, _qi, _qi, _qi, _qi])


def crossing(P):
    """verts of faces that cross another face, or that have (nearly) collapsed"""
    # triangles, as the final self-intersection check sees them (whole quads missed folds inside the armpit)
    b = BVHTree.FromPolygons([tuple(v) for v in P], [tuple(t) for t in Tx])
    bad = set()
    for ti, tj in b.overlap(b):
        i, j = tri_fx[ti], tri_fx[tj]
        if i < j and not (set(Fm[i]) & set(Fm[j])):
            bad |= set(Fm[i]) | set(Fm[j])
    for i in np.flatnonzero(face_areas(P) < A_MIN):
        bad |= set(Fm[i])
    return bad


def where(bad, Pp):
    c = collections.Counter(tuple(int(round(x / 0.04)) * 4 for x in (abs(Pp[i, 0]), Pp[i, 1], Pp[i, 2])) for i in bad)
    return " ".join("%s:%d" % (k, v) for k, v in c.most_common(6))


_bw, _bf = crossing(Wp), crossing(P)
print("crossing verts (cm cells): after warp %d [%s], after fit %d [%s]" %
      (len(_bw), where(_bw, Wp), len(_bf), where(_bf, P)), flush=True)
nbrs = [[] for _ in range(n)]
for a, b in E:
    nbrs[a].append(b); nbrs[b].append(a)
# first UNTANGLE_PROJ passes: relax toward the template shape and snap back onto the surface (pinned verts stay);
# after that, crossings left (where fitted body verts meet the pinned arm cap) are relaxed freely, arm verts too
# (only the hands stay pinned)
hand_v = Hm > 0
n_bad0, n_pass = None, 0
for n_pass in range(UNTANGLE_PASSES):
    bad = crossing(P)
    if n_bad0 is None:
        n_bad0 = len(bad)
    if not bad:
        break
    free = n_pass >= UNTANGLE_PROJ
    mv = bad | {j for i in bad for j in nbrs[i]}
    Nv = vnormals(P)
    for i in mv:
        if hand_v[i] or (pinned[i] and not free):
            continue
        # even out the spacing (plain neighbour average, not the template shape, which keeps a fold folded)
        q = 0.5 * P[i] + 0.5 * P[nbrs[i]].mean(0)
        if free:
            P[i] = q
            continue
        loc, fn, _, _ = (bvh_smooth if use_sm[i] else bvh_part)[part_of[i]].find_nearest(Vector(q))
        if loc is not None and fn.dot(Vector(Nv[i])) > NORMAL_OK:
            q = np.array(loc[:])
        P[i] = q
    P = symmetrize(P)
left = crossing(P)
print("untangle: %d verts in crossing faces, %d passes, %d left [%s]" % (n_bad0, n_pass, len(left), where(left, P)),
      flush=True)


# ------------------------------------------------------------------ 5. open folds (faces turned back on a neighbour)
# At the top of her armpit (arm and torso meet in a tight crease) faces could end up folded back on each other with
# no crossing: a dark notch at the front of the crease. Faces whose normal turns > FOLD_DEG against a neighbour
# (where the template's do not) get their verts and the ring around smoothed, until the folds open.
_ef = collections.defaultdict(list)
for fi, f in enumerate(Fm):
    for k in range(len(f)):
        _ef[tuple(sorted((f[k], f[(k + 1) % len(f)])))].append(fi)
fpairs = np.array([v for v in _ef.values() if len(v) == 2])


def fnormals(P):
    Nf = np.zeros((len(Fm), 3))
    a, b, c = P[Tm[:, 0]], P[Tm[:, 1]], P[Tm[:, 2]]
    np.add.at(Nf, tri_face, np.cross(b - a, c - a))
    return Nf / np.maximum(np.linalg.norm(Nf, axis=1, keepdims=True), 1e-15)


def folds(P):
    N = fnormals(P)
    c = (N[fpairs[:, 0]] * N[fpairs[:, 1]]).sum(1)
    return fpairs[(c < math.cos(math.radians(FOLD_DEG))) & ~tpl_fold]


_Nt = fnormals(Vm)
tpl_fold = (_Nt[fpairs[:, 0]] * _Nt[fpairs[:, 1]]).sum(1) < math.cos(math.radians(FOLD_DEG))
fd0 = folds(P)
n_fold_pass = 0
stuck = set()                       # clusters (frozen vert sets) that cannot move without a crossing
rings = 2                           # neighbour rings smoothed around the fold verts (widened when stuck)
for n_fold_pass in range(FOLD_PASSES):
    fd = folds(P)
    if not len(fd):
        break
    seeds_ = {v for fi in fd.ravel() for v in Fm[fi]}
    # connected clusters of fold verts (+2 rings), smoothed one at a time
    grow = set(seeds_)
    for _ in range(rings):
        grow |= {j for i in grow for j in nbrs[i]}
    grow -= {i for i in grow if hand_v[i]}
    clusters, seen_ = [], set()
    for v0 in grow:
        if v0 in seen_:
            continue
        comp, st_ = [], [v0]; seen_.add(v0)
        while st_:
            u = st_.pop(); comp.append(u)
            for w in nbrs[u]:
                if w in grow and w not in seen_:
                    seen_.add(w); st_.append(w)
        clusters.append(np.array(comp))
    moved_any = False
    for mv in clusters:
        key = frozenset(mv.tolist())
        if key in stuck:
            continue
        P_old = P.copy()
        for step in (0.5, 0.25, 0.1):   # never trade a fold for a crossing
            P = P_old.copy()
            P[mv] = P_old[mv] + step * (nb_avg(P_old)[mv] - P_old[mv])
            P = symmetrize(P)
            if not crossing(P):
                moved_any = True
                break
        else:
            P = P_old
            stuck.add(key)
    if not moved_any:
        if rings >= 5:
            break
        rings += 1                      # every cluster stuck: smooth a wider area around them
        stuck.clear()
# what is left is usually a sliver triangle flipped over its neighbour: move single verts of the folded faces
# toward their neighbour average (smoothing a whole ring around them moves the wrong verts too)
for _ in range(4):
    fd = folds(P)
    if not len(fd):
        break
    for vi in sorted({v for fi in fd.ravel() for v in Fm[fi]}):
        n0 = len(folds(P))
        for step in (0.25, 0.5, 1.0):
            P_try = P.copy()
            P_try[vi] = P[vi] + step * (nb_avg(P)[vi] - P[vi])
            P_try = symmetrize(P_try)
            if len(folds(P_try)) < n0 and not crossing(P_try):
                P = P_try
                break
print("folds: %d face pairs > %d deg [%s], %d after %d passes"% (len(fd0), FOLD_DEG, where({v for fi in fd0.ravel() for v in Fm[fi]}, P),
                                                              len(folds(P)), n_fold_pass + 1), flush=True)
if len(folds(P)):
    print("   folds left at [%s]" % where({v for fi in folds(P).ravel() for v in Fm[fi]}, P), flush=True)

# ------------------------------------------------------------------ 6. round the arm under the armpit
# Her own build turns sharply where her arm tube meets her small shoulder cap on the armpit side (the inner arm
# outline runs straight down from the armpit, then bends: a knob in the front view), and the fit copies it. Her arm
# verts near the armpit apex are smoothed (weight fading out over PIT_R); a pass that makes faces cross is undone.
_capx = np.flatnonzero((CAPm > 0) & (Vm[:, 0] > 0))
_apex = _capx[np.argmin(Vm[_capx, 2])]
_dist = np.minimum(np.linalg.norm(P - P[_apex], axis=1), np.linalg.norm(P - P[mi[_apex]], axis=1))
w_pit = _sm(1 - _dist / PIT_R) * ((Lm == ARM) & ~hand_v)
n_pit = 0
for n_pit in range(PIT_PASSES):
    P_old = P.copy()
    P = P + 0.5 * w_pit[:, None] * (nb_avg(P) - P)
    P = symmetrize(P)
    if crossing(P):
        P = P_old
        break
print("armpit round-off: %d arm verts, %d passes" % ((w_pit > 0).sum(), n_pit + 1), flush=True)

# ------------------------------------------------------------------ 7. nostrils from the template's layout
# Her nose is smaller: the fit squeezes the template's nostril rings into crumpled stars (ragged dark openings).
# Around each nostril (template nostril verts: radius r0 about their centre) her verts take the template's layout,
# mapped by the affine fit of template -> her positions on a ring of verts just outside (NOS_R[1]..+NOS_CTL x r0),
# blended in from NOS_R[1] to NOS_R[0] x r0; undone if faces would cross.
if "nostril" in tpl_ob.data.attributes:
    _nos = np.array([d.value for d in tpl_ob.data.attributes["nostril"].data]) > 0
    P_old, n_nos = P.copy(), 0
    for _s in (1, -1):
        _sel = _nos & (np.sign(Vm[:, 0]) == _s)
        _c = Vm[_sel].mean(0)
        _r0 = np.linalg.norm(Vm[_sel] - _c, axis=1).max()
        _d = np.linalg.norm(Vm - _c, axis=1) / _r0
        _ctl = (_d > NOS_R[1]) & (_d < NOS_R[1] + NOS_CTL)
        _A = np.linalg.lstsq(np.c_[Vm[_ctl], np.ones(_ctl.sum())], P[_ctl], rcond=None)[0]
        _t = np.clip((NOS_R[1] - _d) / (NOS_R[1] - NOS_R[0]), 0, 1)
        _w = (_t * _t * (3 - 2 * _t))[:, None]
        P = P * (1 - _w) + (np.c_[Vm, np.ones(n)] @ _A) * _w
        n_nos += int((_w > 0).sum())
    P = symmetrize(P)
    if crossing(P):
        P = P_old
        print("nostrils: template layout makes faces cross - kept the fit", flush=True)
    else:
        print("nostrils: %d verts from the template's layout" % n_nos, flush=True)

# ------------------------------------------------------------------ stats
bvh_r = BVHTree.FromPolygons([tuple(v) for v in P], Fm)
fwd = np.array([(Vector(P[i]) - bvh_f.find_nearest(Vector(P[i]))[0]).length for i in range(n)])
rev = np.array([(Vector(v) - bvh_r.find_nearest(Vector(v))[0]).length for v in Vf])
w = int(np.argmax(rev))
print("distance result->target: mean %.2f p99 %.2f max %.2f mm | target->result: mean %.2f p99 %.2f max %.2f mm at "
      "(%.1f, %.1f, %.1f) cm" % (fwd.mean() * 1000, np.percentile(fwd, 99) * 1000, fwd.max() * 1000, rev.mean() * 1000,
                                np.percentile(rev, 99) * 1000, rev.max() * 1000, *(Vf[w] * 100)), flush=True)

# ------------------------------------------------------------------ output: target with the template topology
me_new = bpy.data.meshes.new(f"{TGT}_base")
me_new.from_pydata(P.tolist(), [], Fm)
me_new.update()
for p in me_new.polygons:
    p.use_smooth = True
for a in ATTRS + tuple(a for a in OPT_ATTRS if a in tpl_ob.data.attributes):
    me_new.attributes.new(a, "INT", "POINT").data.foreach_set(
        "value", [d.value for d in tpl_ob.data.attributes[a].data])
old = tgt_ob.data
tgt_ob.data = me_new
bpy.data.meshes.remove(old)

bmc = bmesh.new(); bmc.from_mesh(me_new)
nonman = sum(1 for e in bmc.edges if not e.is_manifold)
bmc.faces.ensure_lookup_table()
_st = BVHTree.FromBMesh(bmc)
selfx = sum(1 for i, j in _st.overlap(_st) if i < j and not (set(bmc.faces[i].verts) & set(bmc.faces[j].verts)))
bmc.free()
tris = sum(len(p.vertices) - 2 for p in me_new.polygons)
_ar = np.array([p.area for p in me_new.polygons])
_rr = _ar / (A_SCALE * np.array([A_TPL[p.index] for p in me_new.polygons]))
print("face area vs template (scaled): min %.3f, %d faces below %.2f; smallest face %.2f mm2" %
      (_rr.min(), (_rr < MIN_AREA).sum(), MIN_AREA, _ar.min() * 1e6), flush=True)
sizes = collections.Counter(len(p.vertices) for p in me_new.polygons)
print(f"STATS {TGT}: verts={len(me_new.vertices)} faces={len(me_new.polygons)} tris={tris} sizes={dict(sizes)} "
      f"non-manifold-edges={nonman} self-intersections={selfx} (template topology: {TPL})", flush=True)

# the template is left out of the target's file (render scripts draw every mesh object in a file)
bpy.context.scene.collection.objects.unlink(tpl_ob)
tpl_ob.use_fake_user = False
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.OUTPUT, f"{TGT}_base.blend"))
for o in bpy.context.scene.objects:
    o.select_set(o is tgt_ob)
bpy.ops.export_scene.fbx(filepath=os.path.join(C.OUTPUT, f"{TGT}_base.fbx"), use_selection=True,
                         apply_scale_options="FBX_SCALE_ALL", mesh_smooth_type="FACE")

# ------------------------------------------------------------------ output: one mesh, the target as a shape key
for o in list(bpy.context.scene.objects):
    if o is not tpl_ob:
        bpy.data.objects.remove(o)
bpy.context.scene.collection.objects.link(tpl_ob)
tpl_ob.name = "base"; tpl_ob.data.name = "base"
tpl_ob.shape_key_add(name="Basis", from_mix=False)
sk = tpl_ob.shape_key_add(name=SHAPE_KEY, from_mix=False)
sk.data.foreach_set("co", P.ravel().tolist())
sk.slider_min, sk.slider_max = 0.0, 1.0
sk.value = 0.0                          # opens as the template (new shape keys start at 1.0)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.OUTPUT, "base_shared.blend"))
for o in bpy.context.scene.objects:
    o.select_set(o is tpl_ob)
bpy.ops.export_scene.fbx(filepath=os.path.join(C.OUTPUT, "base_shared.fbx"), use_selection=True,
                         apply_scale_options="FBX_SCALE_ALL", mesh_smooth_type="FACE")
print("saved output/%s_base.blend/.fbx and output/base_shared.blend/.fbx (shape key '%s')" % (TGT, SHAPE_KEY), flush=True)
