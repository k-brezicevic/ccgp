"""Long scalp hair as hair cards (textured, alpha-tested ribbons) draped over the head, ears, neck and shoulders (run
after build_params.py / build_wrinkles.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_hair_cards.py

The style: long layered hair to the shoulder blades, a parting PART_X cm left of the middle, combed away from it
(behind the crown, away from the crown), falling beside the face, over the ears and onto the shoulders and the back.

Cards. LAYERS of cards stacked over the scalp, each layer rooted all over the hair region (blue noise; the inner
layer most cards, the widest, the outer ones shorter, as layered hair). A card is a ribbon ACROSS quads wide and
SEGS long, WIDTH cm wide (narrower at the root, tapering to the tip), its cross-section bowed (the sides SAG x width
nearer the head: a rounded clump), its segments placed by length and by curvature (dense where it bends, ANG_COST),
so the hair is smooth where it turns over the skull and the shoulders.

Draping. Each card's centre line is a strand of CHAIN points simulated with position-based dynamics: the root and
the next point pinned (the root direction: the comb direction lifted off the scalp), inextensible segments, a
bending stiffness (no folds), gravity, and collision with the skin (head with the ears, neck, body, arms) plus the
hair cap below it: every point is kept its layer's height (GAP, reached over RISE cm from the root, random +-GAP_JIT
so cards do not cross) above that surface; points touching it keep only (1 - FRICTION) of their sliding, so hair
rests on the shoulders and the back instead of sliding off. In front of the ears the face is kept clear (the hair
goes beside it, FACE_CLEAR). The card's sides follow the surface (they are pushed out of it too).

Cap. A copy of the scalp hair shell (build_hair.py), CAP_GAP above it, textured with the atlas's dense roots: no skin
shows between the cards or at the parting. Shown only with the cards.

Length. Per root: in front of the ears LEN_FRONT, at the sides LEN_SIDE, at the back LEN_BACK (cm, female; x the
height ratio for the male), x the layer's LAYER_LEN, x a random 0.93..1.06. HairLength (object property; Custom
Primitive Data 3 in UE) cuts every card at s < HairLength x its own 0.85..1.0 (ragged per strand group); 0 = no cards and no
cap (the shell's buzz cut); the default shows the full style.

Texture: the hair card atlas (build_textures.hair_card_texture): 4 strips (dense, dense, medium, wispy), v = s / the
card's length (the pointed clump tip at the card's end). Per-card data in extra UV maps:
  UVMap      the atlas (each card one strip, the cap a patch of strip 0's roots)
  CardData   (s: cm from the root, random 0..1)
  CardCover  (male, female hair coverage at the root; the cap: per vertex): hidden for a sex without hair there
The material slot "HairCard" (index 7). Card and cap vertices have the point attribute "hair" = 2 (the shell: 1); the
steps that strip or skip the hair do the same with them, and a rerun replaces them.

Male and female cards are draped on their own bodies from the same roots (one topology). Skin weights: near the root
the root's (the head), blending to the nearest skin vertex's beyond ATTACH cm (neck, shoulders, back), so hair lying
on the body moves with it. Shape keys move each vertex the same way (root and nearest skin vertex); Body_Sex
(base_shared) moves the cards to the female's draped cards. The FBX files are re-exported.
"""
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import hair as HR  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

# per layer (inner -> outer): cards, width (cm), height above the cap (cm), length factor, atlas strips used
# rooted above this height over the ears' top (cm, male; None: everywhere): the outer layers on the top of the head,
# sweeping down over the inner layers' roots as hair does
LAYERS = (dict(n=60, width=4.6, gap=0.25, len=1.0, strips=(0, 1), above=None),
          dict(n=46, width=4.2, gap=0.75, len=0.93, strips=(0, 1, 2), above=1.0),
          dict(n=36, width=3.8, gap=1.25, len=0.85, strips=(0, 1, 2, 2, 3), above=5.0))
ACROSS = 3               # quads across a card
SEGS = 16                # quads along a card
SAG = 0.07               # x width: the card's sides this much nearer the head than its middle
W_ROOT, W_TIP = 0.75, 0.6  # width factor at the root (over the first 25%) and at the tip (over the last 30%)
ANG_COST = np.radians(7.0)  # segment placement: this much turning counts as one mean segment length
CHAIN = 48               # simulated points per strand
ITERS = 400
CONSTRAINT_PASSES = 4
GRAVITY = 0.05           # cm per iteration
DAMP = 0.9
BEND = (0.97, 0.9)       # points 2 / 4 apart: at least this fraction of the straight distance
FRICTION = 0.4
STRAIGHTEN = (3, 0.35)   # passes, strength of the straightening per iteration
FTL_DAMP = 0.9           # follow-the-leader velocity correction
GAP_JIT = 0.12           # cm
RISE = 3.0               # cm from the root to the full layer height
ROOT_LIFT = (0.25, 0.3, 0.35)  # per layer: the root direction lifted off the scalp (tan)
ROOT_GAP = 0.05          # cm above the cap
CAP_GAP = 0.08           # cm above the shell
PART_X = 2.0             # cm, the parting (character's left of the middle)
BACK_SWEEP = 1.0         # front hair combed back this much (x the sideways part)
DIR_JITTER = 5.0        # deg
LEN_FRONT, LEN_SIDE, LEN_BACK = 34.0, 42.0, 48.0   # cm (female; male x his height ratio)
LEN_RAND = (0.93, 1.06)
FACE_CLEAR = 0.8         # cm: hair stays this far (+ half the card) outside the eyes' outer corners, from FACE_TOP cm
FACE_TOP = 2.5           # above the eyes down to the chin, in front of FACE_BACK cm before the ears
FACE_BACK = 2.0
V_BACK = 0.12            # the back hair longer in the middle (a soft V): x (1 + V_BACK) at x = 0, x 1 at V_HALF cm
V_HALF = 9.0
ATTACH = (12.0, 28.0)    # cm from the root: skin weights / shape keys blend from the root's to the nearest skin's
EDGE_GAP = 0.1           # cm: the cards' sides at least this far above the surface
CAP_RECT = (0.03, 0.22, 0.03, 0.12)   # the cap's UVs: this patch of the atlas (u0, u1, v0, v1; build_textures.CARD_CAP)
STRIPS = 4
SLOT_NAME, SLOT_INDEX = "HairCard", 7
HAIR_ID = 2
UV_DATA, UV_COVER = "CardData", "CardCover"
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
RNG = np.random.default_rng(41)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def load(sex):
    """that sex's mesh without cards (cm): positions, normals, the shell (triangles, faces, vertices), the cap, the
    collision surface (skin BVH and the cap's height over each skin face), the ears' and head's vertices"""
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    me = ob.data
    n = len(me.vertices)
    P = np.zeros(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3) * 100
    N = np.zeros(n * 3)
    me.vertices.foreach_get("normal", N)
    N = N.reshape(-1, 3)
    hair = np.zeros(n, np.int32)
    me.attributes["hair"].data.foreach_get("value", hair)
    ear = np.zeros(n, np.int32)
    me.attributes["ear"].data.foreach_get("value", ear)
    eye = np.zeros(n, np.int32)
    me.attributes["eye"].data.foreach_get("value", eye)
    shell_faces, skin_faces, head = [], [], set()
    for p in me.polygons:
        vs = list(p.vertices)
        if p.material_index == 5 and all(hair[v] == 1 for v in vs):
            shell_faces.append(vs)
        elif p.material_index in (0, 1):
            if not all(ear[v] for v in vs):          # the ears: their convex hulls instead (below)
                skin_faces.append(vs)
            if p.material_index == 0:
                head.update(vs)
    n_keep = int((hair != HAIR_ID).sum())
    assert (hair[n_keep:] == HAIR_ID).all(), "the cards are not the last vertices"
    P, N = P[:n_keep], N[:n_keep]
    shell = np.array(sorted({v for f in shell_faces for v in f}))
    cap = P.copy()
    cap[shell] += N[shell] * CAP_GAP
    shell_tris = np.array([(f[0], f[k], f[k + 1]) for f in shell_faces for k in range(1, len(f) - 1)])
    # the cap's height above each skin vertex (along its normal), smoothed; per skin face its mean
    cap_bvh = BVHTree.FromPolygons([Vector(p) for p in cap], shell_faces)
    skin_v = np.array(sorted({v for f in skin_faces for v in f}))
    lift = np.zeros(n_keep)
    for v in skin_v:
        hit = cap_bvh.ray_cast(Vector(P[v] - N[v] * 0.05), Vector(N[v]), 4.0)
        if hit[0] is not None:
            lift[v] = hit[3] - 0.05
    nb = [[] for _ in range(n_keep)]
    for f in skin_faces:
        for i, v in enumerate(f):
            nb[v] += [f[i - 1], f[(i + 1) % len(f)]]
    for _ in range(3):
        lift[skin_v] = 0.5 * lift[skin_v] + 0.5 * np.array([lift[nb[v]].mean() for v in skin_v])
    face_lift = np.array([lift[f].mean() for f in skin_faces])
    # each ear's convex hull (well-defined normals: hair drapes over the ear instead of folding into its folds)
    coll_P, coll_F = [Vector(p) for p in P], list(skin_faces)
    E = np.nonzero(ear[:n_keep])[0]
    for sgn in (-1, 1):
        bm = bmesh.new()
        for v in E[np.sign(P[E, 0]) == sgn]:
            bm.verts.new(Vector(P[v]))
        res = bmesh.ops.convex_hull(bm, input=bm.verts)
        bm.verts.ensure_lookup_table()
        geom = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
        bmesh.ops.recalc_face_normals(bm, faces=geom)
        base = len(coll_P)
        idx = {v: base + i for i, v in enumerate(bm.verts)}
        coll_P += [v.co.copy() for v in bm.verts]
        coll_F += [[idx[v] for v in f.verts] for f in geom]
        bm.free()
    face_lift = np.concatenate([face_lift, np.zeros(len(coll_F) - len(skin_faces))])
    bvh = BVHTree.FromPolygons(coll_P, coll_F)
    bpy.data.objects.remove(ob)
    return dict(P=P, N=N, n=n_keep, shell=shell, shell_faces=shell_faces, tris=shell_tris, cap=cap, bvh=bvh,
                face_lift=face_lift, skin_v=skin_v, ear=np.nonzero(ear[:n_keep])[0], head=np.array(sorted(head)),
                eye=np.nonzero(eye[:n_keep])[0])


def surface(m, q):
    """signed height of point q (cm) above the collision surface (the skin, raised to the cap over the scalp), and
    the surface normal there"""
    loc, nrm, idx, _ = m["bvh"].find_nearest(Vector(q))
    d = (q[0] - loc[0]) * nrm[0] + (q[1] - loc[1]) * nrm[1] + (q[2] - loc[2]) * nrm[2]
    return d - m["face_lift"][idx], nrm


def frame(m):
    """head landmarks (cm): front and back of the shell, crown (whorl), the ears (top, front), the face zone (the eyes'
    outer corners' x, its top and bottom)"""
    S = m["P"][m["shell"]]
    yf, yb, zt = S[:, 1].min(), S[:, 1].max(), S[:, 2].max()
    crown = S[np.argmin(np.linalg.norm(S - (0, yf + 0.62 * (yb - yf), zt + 5), axis=1))]
    E = m["P"][m["ear"]]
    F = dict(yf=yf, yb=yb, crown=crown, ear_z=E[:, 2].max(), ear_y=E[:, 1].min())
    Y = m["P"][m["eye"]]
    H = m["P"][m["head"]]
    F["eye_x"] = np.abs(Y[:, 0]).max()
    F["face_z0"] = Y[:, 2].max() + FACE_TOP
    F["face_z1"] = H[H[:, 1] < F["ear_y"] - FACE_BACK][:, 2].min()
    return F


def keep_off_face(X, F, clear):
    """points (S, n, 3) in the face zone (in front of the ears, from above the eyes to the chin) moved out sideways to
    clear (S,) cm outside the eyes' outer corners"""
    w = F["eye_x"] + clear[:, None]
    sel = (X[..., 2] < F["face_z0"]) & (X[..., 2] > F["face_z1"]) & (X[..., 1] < F["ear_y"] - FACE_BACK) &         (np.abs(X[..., 0]) < w)
    X[..., 0] = np.where(sel, np.where(X[..., 0] >= 0, w, -w), X[..., 0])
    return X


def comb_dir(P, n, F):
    """comb direction at the roots (tangent): away from the parting (x = PART_X fading to 0 at the crown) and back
    in front of the crown; away from the crown behind it"""
    c = F["crown"]
    ff = np.clip((c[1] - P[:, 1]) / (c[1] - F["yf"]), 0, 1)
    side = np.where(P[:, 0] >= PART_X * ff, 1.0, -1.0)
    v_front = np.stack([side, BACK_SWEEP * ff, np.zeros(len(P))], 1)
    w = smoothstep(c[1] - 1.5, c[1] + 1.5, P[:, 1])[:, None]
    v = v_front * (1 - w) + unit(P - c) * w
    v = v - (v * n).sum(1, keepdims=True) * n
    return unit(v)


def sample_roots(m, covs):
    """per layer its roots on the shell (triangle, barycentric), blue noise among points with hair (either sex)
    above the layer's height"""
    ear_z = m["P"][m["ear"]][:, 2].max()
    T = m["P"][m["tris"]]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    M = 6000
    t = RNG.choice(len(T), M, p=area / area.sum())
    r1, r2 = np.sqrt(RNG.uniform(0, 1, M)), RNG.uniform(0, 1, M)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    ok = np.maximum(*[c(t, bary) for c in covs]) > 0.5
    t, bary = t[ok], bary[ok]
    X = (T[t] * bary[:, :, None]).sum(1)
    out = []
    for L in LAYERS:
        zone = np.ones(len(X), bool) if L["above"] is None else X[:, 2] > ear_z + L["above"]
        hair_area = area.sum() * ok.mean() * zone.mean()
        order = RNG.permutation(np.nonzero(zone)[0])
        r = 1.1 * np.sqrt(hair_area / L["n"])
        while True:
            keep = []
            for i in order:
                if all(np.linalg.norm(X[j] - X[i]) >= r for j in keep):
                    keep.append(i)
                    if len(keep) == L["n"]:
                        break
            if len(keep) == L["n"]:
                break
            r *= 0.95
        out.append((t[keep], bary[keep]))
        print("roots: layer of %d, %.2f cm apart (%.0f cm2 of hair)" % (L["n"], r, hair_area), flush=True)
    return out


def simulate(m, F, R0, d0, length, gap, clear):
    """the strands (S, CHAIN, 3) draped from roots R0 in directions d0; length (S,) cm; gap (S,) layer heights.
    Returns the points and the surface normals at them"""
    S = len(R0)
    seg = length / (CHAIN - 1)
    s = seg[:, None] * np.arange(CHAIN)[None, :]
    margin = gap[:, None] * np.clip(s / RISE, 0, 1) + ROOT_GAP
    # start: grown along the surface, bent down
    X = np.zeros((S, CHAIN, 3))
    for k in range(S):
        p, d = R0[k].copy(), d0[k].copy()
        X[k, 0] = p
        for i in range(1, CHAIN):
            d = unit(d + 0.08 * seg[k] * np.array((0.0, 0.0, -1.0)))
            q = p + d * seg[k]
            h, nrm = surface(m, q)
            if h < margin[k, i]:
                q = q + np.array(nrm) * (margin[k, i] - h)
            d = unit(q - p)
            p = q
            X[k, i] = p
    X = keep_off_face(X, F, clear)
    X1 = R0 + d0 * seg[:, None]
    Xp = X.copy()
    inv = np.ones((S, CHAIN))
    inv[:, :2] = 0
    for it in range(ITERS):
        V = (X - Xp) * DAMP
        Xp = X.copy()
        X = X + V
        X[:, 2:, 2] -= GRAVITY
        for _ in range(CONSTRAINT_PASSES):
            for par in (0, 1):
                i = np.arange(par, CHAIN - 1, 2)
                dv = X[:, i + 1] - X[:, i]
                L = np.linalg.norm(dv, axis=2, keepdims=True) + 1e-9
                wa, wb = inv[:, i, None], inv[:, i + 1, None]
                corr = (L - seg[:, None, None]) / L * dv / np.maximum(wa + wb, 1e-9)
                X[:, i] += wa * corr
                X[:, i + 1] -= wb * corr
            for step, frac in ((2, BEND[0]), (4, BEND[1])):
                i = np.arange(0, CHAIN - step)
                dv = X[:, i + step] - X[:, i]
                L = np.linalg.norm(dv, axis=2, keepdims=True) + 1e-9
                rest = frac * step * seg[:, None, None]
                wa, wb = inv[:, i, None], inv[:, i + step, None]
                short = np.minimum(L - rest, 0.0)
                corr = 0.5 * short / L * dv / np.maximum(wa + wb, 1e-9)
                X[:, i] += wa * corr
                X[:, i + step] -= wb * corr
            X[:, 0], X[:, 1] = R0, X1
        # collision, friction
        for k in range(S):
            for i in range(2, CHAIN):
                h, nrm = surface(m, X[k, i])
                if h < margin[k, i]:
                    X[k, i] += np.array(nrm) * (margin[k, i] - h)
                    Xp[k, i] = X[k, i] - (1 - FRICTION) * (X[k, i] - Xp[k, i])
        X = keep_off_face(X, F, clear)
        X[:, 0], X[:, 1] = R0, X1
        # bending stiffness: each point pulled towards its neighbours' middle (straightens, no coiling)
        for _ in range(STRAIGHTEN[0]):
            X[:, 2:-1] += STRAIGHTEN[1] * (0.5 * (X[:, 1:-2] + X[:, 3:]) - X[:, 2:-1])
            X[:, -1] += STRAIGHTEN[1] * (2 * X[:, -2] - X[:, -3] - X[:, -1])
        # inextensible: follow the leader from the root (the moved points' velocity corrected, DFTL)
        Xb = X.copy()
        for i in range(2, CHAIN):
            X[:, i] = X[:, i - 1] + unit(X[:, i] - X[:, i - 1]) * seg[:, None]
        Xp += FTL_DAMP * (X - Xb)
        if it in (ITERS // 2, ITERS - 1):
            stretch = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1) / length
            print("  iteration %d: still moving %.3f cm (max), length x%.3f (max)" % (
                it, np.abs(V).max(), stretch.max()), flush=True)
    # light smoothing (not the pinned root), then once more out of the surface
    for _ in range(2):
        X[:, 2:-1] = 0.5 * X[:, 2:-1] + 0.25 * (X[:, 1:-2] + X[:, 3:])
    Nrm = np.zeros_like(X)
    for k in range(S):
        for i in range(CHAIN):
            h, nrm = surface(m, X[k, i])
            if i >= 2 and h < margin[k, i]:
                X[k, i] += np.array(nrm) * (margin[k, i] - h)
            Nrm[k, i] = nrm
    return X, Nrm


def resample(X, Nrm):
    """a strand's SEGS + 1 card points, placed by length and turning (ANG_COST), their arc length and normals"""
    d = np.diff(X, axis=0)
    ds = np.linalg.norm(d, axis=1)
    t = unit(d)
    ang = np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))
    cost = ds / ds.mean() + np.concatenate([[0], ang / ANG_COST]) * 0.5 + np.concatenate([ang / ANG_COST, [0]]) * 0.5
    c = np.concatenate([[0], np.cumsum(cost)])
    s = np.concatenate([[0], np.cumsum(ds)])
    ci = np.linspace(0, c[-1], SEGS + 1)
    si = np.interp(ci, c, s)
    pts = np.stack([np.interp(si, s, X[:, k]) for k in range(3)], 1)
    nr = unit(np.stack([np.interp(si, s, Nrm[:, k]) for k in range(3)], 1))
    return pts, si, nr


def cards(sex, m, roots, rnd):
    """this sex's cards: vertex positions (cm; per card (SEGS + 1) x (ACROSS + 1), row by row from the root), arc
    length per vertex, the card's length, coverage per card; the cap's coverage per shell vertex"""
    F = frame(m)
    cls, _ = HR.closeups(sex)
    scale = C.HEIGHT[sex] / C.HEIGHT["female"]
    out = dict(V=[], S=[], L=[], cov=[], root=[])
    for li, (t, bary) in enumerate(roots):
        Ly = LAYERS[li]
        tri = m["tris"][t]
        root = (m["P"][tri] * bary[:, :, None]).sum(1)
        n = unit((m["N"][tri] * bary[:, :, None]).sum(1))
        cov = HR.coverage(cls, root, n)
        d0 = comb_dir(root, n, F)
        jit = np.radians(DIR_JITTER) * rnd[li]["dir"]
        d0 = unit(d0 * np.cos(jit)[:, None] + np.cross(n, d0) * np.sin(jit)[:, None])
        d0 = unit(d0 + ROOT_LIFT[li] * n)
        back = np.clip((root[:, 1] - F["ear_y"]) / max(F["yb"] - F["ear_y"], 1e-3), 0, 1)
        front = smoothstep(F["ear_y"] + 1.0, F["ear_y"] - 2.0, root[:, 1])
        L = (LEN_SIDE + (LEN_BACK - LEN_SIDE) * back) * (1 - front) + LEN_FRONT * front
        L = L * (1 + V_BACK * back * np.clip(1 - np.abs(root[:, 0]) / V_HALF, 0, 1))
        L = L * scale * Ly["len"] * rnd[li]["len"]
        gap = Ly["gap"] + GAP_JIT * (2 * rnd[li]["gap"] - 1)
        R0 = root + n * (CAP_GAP + ROOT_GAP)
        print("%s: layer %d: %d strands, %.0f-%.0f cm" % (sex, li, len(R0), L.min(), L.max()), flush=True)
        X, Nrm = simulate(m, F, R0, d0, L, gap, np.full(len(R0), FACE_CLEAR + 0.5 * Ly["width"] * scale ** 0.5))
        for k in range(len(R0)):
            pts, s, nr = resample(X[k], Nrm[k])
            tng = unit(np.gradient(pts, axis=0))
            side = unit(np.cross(tng, nr))
            nr = unit(np.cross(side, tng))
            w = Ly["width"] * scale ** 0.5 * (W_ROOT + (1 - W_ROOT) * smoothstep(0, 0.25 * L[k], s)) * \
                (1 - (1 - W_TIP) * smoothstep(0.7 * L[k], L[k], s))
            rows = []
            for j in range(ACROSS + 1):
                u = -1 + 2 * j / ACROSS
                rows.append(pts + side * (u * w / 2)[:, None] - nr * (SAG * w * u * u)[:, None])
            V = np.stack(rows, 1)                                  # (SEGS + 1, ACROSS + 1, 3)
            # the sides out of the surface, along the card's normal (the card bends, it does not tear)
            for a in range(1, SEGS + 1):
                for j in (0, ACROSS):
                    h, nrm = surface(m, V[a, j])
                    if h < EDGE_GAP:
                        V[a, j] += nr[a] * (EDGE_GAP - h) / max(float(np.dot(nr[a], nrm)), 0.3)
            out["V"].append(V.reshape(-1, 3))
            out["S"].append(np.repeat(s, ACROSS + 1))
            out["L"].append(s[-1])
        out["cov"].append(cov)
        out["root"].append(root)
    out = {k: (np.concatenate(v) if k in ("cov", "root") else np.array(v)) for k, v in out.items()}
    out["cap_cov"] = HR.coverage(cls, m["P"][m["shell"]], m["N"][m["shell"]])
    print("%s: %d cards, %.0f%% of them on hair; crown (%.1f, %.1f, %.1f) cm, ears top %.1f cm" % (
        sex, len(out["V"]), 100 * (out["cov"] > 0.5).mean(), *F["crown"], F["ear_z"]), flush=True)
    return out


M = {sex: load(sex) for sex in ("male", "female")}
assert M["male"]["n"] == M["female"]["n"] and (M["male"]["tris"] == M["female"]["tris"]).all()
CLS = {sex: HR.closeups(sex)[0] for sex in M}


def cov_fn(sex):
    def f(t, bary):
        tri = M[sex]["tris"][t]
        return HR.coverage(CLS[sex], (M[sex]["P"][tri] * bary[:, :, None]).sum(1),
                           unit((M[sex]["N"][tri] * bary[:, :, None]).sum(1)))
    return f


ROOTS = sample_roots(M["male"], [cov_fn("male"), cov_fn("female")])
RND = [dict(dir=RNG.normal(0, 1, L["n"]), len=RNG.uniform(*LEN_RAND, L["n"]), gap=RNG.uniform(0, 1, L["n"]),
            dens=RNG.uniform(0, 1, L["n"]), strip=RNG.choice(L["strips"], L["n"])) for L in LAYERS]
CARDS = {sex: cards(sex, M[sex], ROOTS, RND) for sex in M}
T_ROOT = np.concatenate([t for t, _ in ROOTS])
B_ROOT = np.concatenate([b for _, b in ROOTS])
DENS = np.concatenate([r["dens"] for r in RND])
STRIP = np.concatenate([r["strip"] for r in RND])
N_CARDS = len(T_ROOT)
NV = (SEGS + 1) * (ACROSS + 1)


def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(SLOT_NAME)
    if slot < 0:
        mat = bpy.data.materials.get(SLOT_NAME) or bpy.data.materials.new(SLOT_NAME)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == SLOT_INDEX, "HairCard slot is %d" % slot
    for name in (UV_DATA, UV_COVER):
        if name not in me.uv_layers:
            me.uv_layers.new(name=name, do_init=False)
    me.uv_layers.active = me.uv_layers["UVMap"]
    for u in me.uv_layers:
        u.active_render = u.name == "UVMap"
    keys = [k.name for k in me.shape_keys.key_blocks]
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.verts.layers.int["hair"]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] == HAIR_ID], context="VERTS")
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    n0 = M["male"]["n"]
    assert len(bm.verts) == n0, "%s: %d vertices, expected %d" % (blend, len(bm.verts), n0)
    deform = bm.verts.layers.deform.verify()
    shape = {k: bm.verts.layers.shape[k] for k in keys}
    uv0 = bm.loops.layers.uv["UVMap"]
    uvd, uvc = bm.loops.layers.uv[UV_DATA], bm.loops.layers.uv[UV_COVER]
    own_sex = sexes[0]
    own, cm, cf = CARDS[own_sex], CARDS["male"], CARDS["female"]
    Pown = M[own_sex]["P"]
    # every key's positions (cm) of the existing vertices
    K = {k: np.array([tuple(v[shape[k]]) for v in bm.verts]) * 100 for k in keys}
    Pf = M["female"]["P"]
    shared = len(sexes) == 2

    def key_pos(k, Pv, anchor, w):
        """vertex positions Pv (cm) under key k: moved with the anchor vertices (weights w over them)"""
        if k == "Body_Sex" and shared:
            return None
        return Pv + (w[:, :, None] * (K[k][anchor] - K["Basis"][anchor])).sum(1)

    weights = [dict(v[deform].items()) for v in bm.verts]
    skin_v = M[own_sex]["skin_v"]
    kd = KDTree(len(skin_v))
    for i in skin_v:
        kd.insert(Vector(Pown[i]), int(i))
    kd.balance()
    tri = M["male"]["tris"][T_ROOT]
    root_v = tri[np.arange(N_CARDS), np.argmax(B_ROOT, 1)]
    new_verts = []
    # cards
    for c in range(N_CARDS):
        P = own["V"][c]
        s = own["S"][c]
        a = smoothstep(*ATTACH, s)
        near = np.array([kd.find(Vector(p))[1] for p in P])
        anchor = np.stack([np.full(NV, root_v[c]), near], 1)
        w = np.stack([1 - a, a], 1)
        cos = {}
        for k in keys:
            if k == "Basis":
                cos[k] = P
            elif k == "Body_Sex" and shared:
                # her draped card, moved with her root / skin like the male's (the key's joint compensation)
                Pc = cf["V"][c]
                nf = np.array([kd.find(Vector(p))[1] for p in P])
                A = np.stack([np.full(NV, root_v[c]), nf], 1)
                off = (w[:, :, None] * (K[k][A] - Pf[A])).sum(1)
                cos[k] = Pc + off
            else:
                cos[k] = key_pos(k, P, anchor, w)
        vs = []
        for j in range(NV):
            v = bm.verts.new(Vector(P[j] / 100))
            v[lay] = HAIR_ID
            wt = {}
            for g, x in weights[root_v[c]].items():
                wt[g] = wt.get(g, 0) + (1 - a[j]) * x
            for g, x in weights[near[j]].items():
                wt[g] = wt.get(g, 0) + a[j] * x
            for g, x in wt.items():
                if x > 1e-4:
                    v[deform][g] = x
            for k in keys:
                v[shape[k]] = Vector(cos[k][j] / 100)
            vs.append(v)
        new_verts += vs
        u0 = STRIP[c] / STRIPS
        L = own["L"][c]
        for i in range(SEGS):
            for j in range(ACROSS):
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                f = bm.faces.new([vs[a_ * (ACROSS + 1) + b_] for a_, b_ in q])
                f.material_index = slot
                f.smooth = True
                for l, (a_, b_) in zip(f.loops, q):
                    sv = own["S"][c][a_ * (ACROSS + 1)]
                    l[uv0].uv = (u0 + (0.015 + 0.97 * b_ / ACROSS) / STRIPS, sv / L)
                    l[uvd].uv = (sv, DENS[c])
                    l[uvc].uv = (cm["cov"][c], cf["cov"][c])
    # cap: the shell, CAP_GAP out, its UVs squeezed into CAP_RECT
    shell = M["male"]["shell"]
    cap_of = {}
    cov_m = dict(zip(shell.tolist(), cm["cap_cov"]))
    cov_f = dict(zip(shell.tolist(), cf["cap_cov"]))
    Nown = M[own_sex]["N"]
    for i in shell:
        off = Nown[i] * CAP_GAP
        v = bm.verts.new(Vector((Pown[i] + off) / 100))
        v[lay] = HAIR_ID
        for g, x in weights[i].items():
            v[deform][g] = x
        for k in keys:
            v[shape[k]] = Vector((K[k][i] + off) / 100)
        cap_of[int(i)] = v
    shell_uv = {}
    for f in list(bm.faces):
        if f.material_index == 5 and all(l.vert.index in cap_of for l in f.loops):
            for l in f.loops:
                shell_uv[l.vert.index] = tuple(l[uv0].uv)
    u_all = np.array(list(shell_uv.values()))
    lo, hi = u_all.min(0), u_all.max(0)
    for fv in M["male"]["shell_faces"]:
        f = bm.faces.new([cap_of[v] for v in fv])
        f.material_index = slot
        f.smooth = True
        for l, v in zip(f.loops, fv):
            uv = (np.array(shell_uv[v]) - lo) / (hi - lo)
            l[uv0].uv = (CAP_RECT[0] + uv[0] * (CAP_RECT[1] - CAP_RECT[0]), CAP_RECT[2] + uv[1] * (CAP_RECT[3] - CAP_RECT[2]))
            l[uvd].uv = (0.0, 0.5)
            l[uvc].uv = (cov_m[v], cov_f[v])
    bm.to_mesh(me)
    bm.free()
    me.update()
    n_card_f = N_CARDS * SEGS * ACROSS
    print("%s: %d verts, %d faces (%d cards: %d faces; cap: %d faces)" % (
        blend, len(me.vertices), len(me.polygons), N_CARDS, n_card_f, len(M["male"]["shell_faces"])), flush=True)
    if "HairLength" not in ob.keys():
        ob["HairLength"] = 60.0
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
