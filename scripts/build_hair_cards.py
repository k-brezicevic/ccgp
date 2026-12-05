"""Parametric scalp hair: hair cards grown from the scalp shell (run after build_params.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_hair_cards.py

N_CARDS cards (strips of SEGS quads, alpha-tested strand textures) rooted on the hair shell (build_hair.py),
blue-noise spaced. Each card is built at its full length (LEN cm, +-LEN_JITTER), its segments shorter near the root
(SEG_POW), and grown as a strand: from the root along the comb direction (a side parting at PART_X, combed away from
it and back; behind the crown, away from the crown), bent down by GRAVITY, held at its layer's height above the skin
(LAYER, reached over RISE cm, so the cards stack instead of crossing) and pulled onto the skull above the ears
(ATTRACT); everywhere pushed out of the body (the ears left out of the collision mesh: hair passes EAR_CLEAR outside
them, draping over them), and kept FACE_CLEAR beside the face, not in front of it. These two only move the point, not
the strand's direction (no flaring). The card lies flat, facing away from the skin.

The sliders do not move the geometry (except the curl): the material hides what is not wanted.
  HairLength   cm; a card shows up to s < HairLength x its own factor (0.8..1.2), ragged per strand. 0 = the shell only
               (the buzz cut of the photos). Cards are built for up to LEN x (1 + LEN_JITTER) cm.
  HairDensity  0..1: a card shows if its random value is below it (thins evenly)
  Baldness     0..1: a card shows if its balding order is above it, and so does the shell (it fades). Male order:
               the temples recede, a spot opens at the crown, they meet; a horseshoe at the sides and back stays.
               Female order: diffuse thinning over the top, the front hairline kept.
  HairCurl     0..1: the Hair_Curl shape key (waves and volume) and the curly strand texture
Where a sex has no hair (its coverage at the root, hair.py), its cards are hidden as well.

Per-card data for the materials, in extra UV maps (each vertex of a card the same, except s):
  UVMap      the strand texture: u across the card (a CARD_U wide strip of the straight half, 0..0.5; the curly
             half is at u + 0.5), v = s / TEX_LEN
  CardData   (s: cm from the root along the card, random 0..1)
  CardCover  (male coverage, female coverage)
  CardBald   (male balding order, female balding order); the shell's vertices carry their order here too
The material slot "HairCard" (index 7); the cards' vertices have the point attribute "hair" = 2 (the shell: 1), so
the steps that strip or skip the hair do the same with the cards, and a rerun replaces them.

Male and female cards are grown on their own heads from the same roots (one topology). Every card vertex takes the
skin weights of its root's nearest shell vertex. Shape keys: Body_Sex (base_shared) moves the cards to the female's
cards; Hair_Curl (all three) is that file's own curly shape; every other key moves a card with its root (the head).
The FBX files are re-exported.
"""
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import hair as HR  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

N_CARDS = 520
SEGS = 10
SEG_POW = 1.5            # segment ends at s = L (i / SEGS)^SEG_POW: short near the root, where hair bends most
LEN = 24.0               # cm, a card's full length (mean)
LEN_JITTER = 0.15
TEX_LEN = LEN * (1 + LEN_JITTER)   # cm covered by the strand texture's height (v = s / TEX_LEN)
WIDTH = (2.0, 1.3)       # cm, at the root and the tip
CARD_U = 0.125           # texture width per card
ROOT_GAP = 0.03          # cm above the shell
LAYER = (0.05, 0.8)      # cm, a card's own height above the shell (random), reached over RISE cm
RISE = 3.0
GRAVITY = 0.22           # direction change per cm towards -z
ATTRACT = 0.5            # fraction of the gap to its layer closed per step, above ATTRACT_Z
PART_X = 2.5             # cm, the parting (character's left of the middle)
BACK_SWEEP = 1.4         # front hair combed back this much (x the sideways part)
FACE_CLEAR = 1.0         # cm: in front of the ears, below FACE_TOP cm above their top, hair keeps this far out beside the face
FACE_TOP = 3.0
DIR_JITTER = 12.0        # deg
CURL_AMP = 0.6           # cm, sideways wave at HairCurl 1
CURL_WAVE = 5.0          # cm, wave length
CURL_VOLUME = 1.2        # cm, lifted off the head at HairCurl 1, reached over CURL_RISE cm
CURL_RISE = 4.0
EAR_CLEAR = 0.4          # cm: hair passes the ears this far outside them (they are not in the collision mesh)
COVER_R = 0.7            # cm, coverage averaged over the root and 6 points this far around
SLOT_NAME, SLOT_INDEX = "HairCard", 7
HAIR_ID = 2
CURL_KEY = "Hair_Curl"
UV_DATA, UV_COVER, UV_BALD = "CardData", "CardCover", "CardBald"
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
RNG = np.random.default_rng(41)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def load(sex):
    """that sex's mesh without cards: vertex positions (cm), normals, the shell's triangles and vertices, the skin's
    BVH (Head, Body), the ears' vertices"""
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
    shell_tris, skin_faces, head = [], [], set()
    for p in me.polygons:
        vs = list(p.vertices)
        if p.material_index == 5 and all(hair[v] == 1 for v in vs):
            shell_tris += [(vs[0], vs[k], vs[k + 1]) for k in range(1, len(vs) - 1)]
        elif p.material_index in (0, 1) and not all(ear[v] for v in vs):
            skin_faces.append(vs)
            if p.material_index == 0:
                head.update(vs)
    n_keep = int((hair != HAIR_ID).sum())
    assert (hair[n_keep:] == HAIR_ID).all(), "the cards are not the last vertices"
    bvh = BVHTree.FromPolygons([Vector(p) for p in P[:n_keep]], skin_faces)
    bpy.data.objects.remove(ob)
    return dict(P=P[:n_keep], N=N[:n_keep], tris=np.array(shell_tris), bvh=bvh, ear=np.nonzero(ear[:n_keep])[0],
                shell=np.nonzero(hair[:n_keep] == 1)[0], n=n_keep,
                head=np.array(sorted(head)))


def sample_roots(m):
    """N_CARDS points on the shell (triangle, barycentric), blue noise (dart throwing, the radius shrunk until
    there are enough)"""
    T = m["P"][m["tris"]]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    M = 30 * N_CARDS
    t = RNG.choice(len(T), M, p=area / area.sum())
    r1, r2 = np.sqrt(RNG.uniform(0, 1, M)), RNG.uniform(0, 1, M)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    X = (T[t] * bary[:, :, None]).sum(1)
    r = 1.2 * np.sqrt(area.sum() / N_CARDS)
    while True:
        grid, keep = {}, []
        for i, x in enumerate(X):
            c = tuple((x // r).astype(int))
            if any(np.linalg.norm(X[j] - x) < r for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   for j in grid.get((c[0] + dx, c[1] + dy, c[2] + dz), ())):
                continue
            grid.setdefault(c, []).append(i)
            keep.append(i)
            if len(keep) == N_CARDS:
                break
        if len(keep) == N_CARDS:
            break
        r *= 0.95
    keep = np.array(keep)
    print("roots: %d on %.0f cm2 of shell, spacing %.2f cm" % (N_CARDS, area.sum(), r), flush=True)
    return t[keep], bary[keep]


def frame(m):
    """head landmarks on this sex's shell (cm): front and back of the shell, crown (whorl), top of the ears"""
    S = m["P"][m["shell"]]
    yf, yb, zt = S[:, 1].min(), S[:, 1].max(), S[:, 2].max()
    crown = S[np.argmin(np.linalg.norm(S - (0, yf + 0.62 * (yb - yf), zt + 5), axis=1))]
    E = m["P"][m["ear"]]
    F = dict(yf=yf, yb=yb, crown=crown, ear_z=E[:, 2].max(), ear_y=E[:, 1].min())
    # the ears' outer side per height (0.5 cm bins from their top down) and their front-back extent
    F["ear_y1"], F["ear_zb"] = E[:, 1].max(), E[:, 2].min()
    F["ear_w"] = np.array([np.abs(E[(E[:, 2] <= F["ear_z"] - 0.5 * i) & (E[:, 2] > F["ear_z"] - 0.5 * (i + 1)), 0]).max(initial=0.0)
                           for i in range(int((F["ear_z"] - F["ear_zb"]) / 0.5) + 1)])
    # the face's half width per height (head skin in front of the ears), 0.5 cm bins from FACE_TOP above the ears down
    H = m["P"][m["head"]]
    F["face_z0"] = F["ear_z"] + FACE_TOP
    H = H[(H[:, 1] < F["ear_y"]) & (H[:, 2] < F["face_z0"])]
    F["face_w"] = np.array([np.abs(H[(H[:, 2] <= F["face_z0"] - 0.5 * i) & (H[:, 2] > F["face_z0"] - 0.5 * (i + 1)), 0]).max(initial=0.0)
                            for i in range(70)])
    return F


def over_ears(q, F):
    """a point beside an ear is moved out sideways to EAR_CLEAR outside it (hair drapes over the ears)"""
    if not (F["ear_y"] - 0.5 < q[1] < F["ear_y1"] + 0.5 and F["ear_zb"] - 0.5 < q[2] < F["ear_z"] + 0.5):
        return q
    i = int(np.clip((F["ear_z"] - q[2]) / 0.5, 0, len(F["ear_w"]) - 1))
    w = F["ear_w"][max(i - 1, 0):i + 2].max() + EAR_CLEAR
    if abs(q[0]) < w:
        q = q.copy()
        q[0] = w if q[0] >= 0 else -w
    return q


def keep_off_face(q, F):
    """a point in front of the ears, below FACE_TOP above their top, is moved out sideways to beside the face"""
    if q[2] >= F["face_z0"] or q[1] >= F["ear_y"]:
        return q
    i = min(int((F["face_z0"] - q[2]) / 0.5), len(F["face_w"]) - 1)
    w = F["face_w"][i] + FACE_CLEAR
    if w > FACE_CLEAR and abs(q[0]) < w:
        q = q.copy()
        q[0] = w if q[0] >= 0 else -w
    return q


def bald_order(P, F, cover_line, sex, rnd):
    """balding order (0..~1.2: gone when Baldness passes it) at points P (cm) of this sex's head (frame F).
    male: min(front, crown); front = distance back from the hairline (cover_line(x): its y), the temples counted
    nearer; crown = distance from the whorl; below the horseshoe line (round the ears, lower at the back) never.
    female: diffuse (rnd) thinning out from the parting's top, the front hairline last"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    yf_x = cover_line(x)
    span = F["crown"][1] - F["yf"]
    df = y - yf_x
    if sex == "male":
        temple = 3.0 * np.clip((np.abs(x) - 1.5) / 3.5, 0, 1)
        front = (df - temple + 1.0) / span
        crown = 0.3 + 0.7 * np.linalg.norm(P - F["crown"], axis=1) / 10.0
        lev = np.minimum(front, crown)
        back = np.clip((y - F["ear_y"]) / max(F["yb"] - F["ear_y"], 1e-3), 0, 1)
        zl = F["ear_z"] + 2.0 - 4.0 * back
        lev = np.maximum(lev, 1.2 * (1 - smoothstep(zl - 1, zl + 1, z)))
        return lev + 0.04 * (rnd - 0.5)
    top = np.hypot(x - PART_X * 0.5, (y - (F["yf"] + 0.4 * span)) * 0.7)
    lev = 0.25 + 0.75 * np.clip(top / 9.0, 0, 1)
    lev = lev + 0.4 * (1 - smoothstep(0.5, 2.0, df))
    return lev + 0.35 * (rnd - 0.5)


def comb_dir(P, n, F):
    """comb direction at the roots (tangent): away from the parting (x = PART_X fading to 0 at the crown) and back
    in front of the crown; away from the crown behind it"""
    c = F["crown"]
    ff = np.clip((c[1] - P[:, 1]) / (c[1] - F["yf"]), 0, 1)
    xp = PART_X * ff
    side = np.where(P[:, 0] >= xp, 1.0, -1.0)
    v_front = np.stack([side, BACK_SWEEP * ff, np.zeros(len(P))], 1)
    v_back = unit(P - c)
    w = (P[:, 1] >= c[1]).astype(float)[:, None]
    v = v_front * (1 - w) + v_back * w
    v = v - (v * n).sum(1, keepdims=True) * n
    return unit(v)


def grow(m, root, n, d0, length, layer, F):
    """one strand: SEGS + 1 points (cm), their surface normals and arc length"""
    s = length * (np.arange(SEGS + 1) / SEGS) ** SEG_POW
    loc, nrm, _, _ = m["bvh"].find_nearest(Vector(root))
    h0 = float(np.dot(root - np.array(loc), np.array(nrm))) + ROOT_GAP
    p = root + n * ROOT_GAP
    d = unit(d0 + 0.25 * n)
    pts, nrms = [p.copy()], [n.copy()]
    for i in range(1, SEGS + 1):
        ds = s[i] - s[i - 1]
        d = unit(d + GRAVITY * ds * np.array((0.0, 0.0, -1.0)))
        q = p + d * ds
        loc, nrm, _, _ = m["bvh"].find_nearest(Vector(q))
        loc, nrm = np.array(loc), np.array(nrm)
        dist = float(np.dot(q - loc, nrm))
        target = h0 + layer * min(1.0, s[i] / RISE)
        if dist < target:
            q = q + nrm * (target - dist)
        elif loc[2] > F["attract_z"]:
            q = q - nrm * ATTRACT * (dist - target)
        d = unit(q - p)                       # the ears and the face move the point, not its direction (no flaring)
        q = keep_off_face(over_ears(q, F), F)
        p = q
        pts.append(p.copy())
        nrms.append(nrm)
    return np.array(pts), np.array(nrms), s


def cards(sex, m, t, bary, rnd):
    """this sex's cards: straight and curly vertex positions (cm, per card 2 (SEGS + 1): left, right per point),
    arc length per vertex, coverage and balding order per card, the shell vertices' balding order"""
    F = frame(m)
    F["attract_z"] = F["ear_z"] - 1.0
    tri = m["tris"][t]
    root = (m["P"][tri] * bary[:, :, None]).sum(1)
    n = unit((m["N"][tri] * bary[:, :, None]).sum(1))
    cls, _ = HR.closeups(sex)
    # coverage: the root and 6 points around it
    a = unit(np.cross(n, np.array((0.0, 0.0, 1.0))) + 1e-6)
    b = np.cross(n, a)
    cov = HR.coverage(cls, root, n)
    for k in range(6):
        ang = k * np.pi / 3
        cov = cov + HR.coverage(cls, root + COVER_R * (np.cos(ang) * a + np.sin(ang) * b), n)
    cov /= 7
    # hairline y per x (the front-most covered roots near x)
    hx, hy = root[cov > 0.5, 0], root[cov > 0.5, 1]
    def cover_line(x):
        out = np.empty(len(x))
        for i, xi in enumerate(x):
            sel = np.abs(hx - xi) < 1.5
            out[i] = hy[sel].min() if sel.any() else F["yf"]
        return out
    d0 = comb_dir(root, n, F)
    jit = np.radians(DIR_JITTER) * rnd["dir"]
    d0 = unit(d0 * np.cos(jit)[:, None] + np.cross(n, d0) * np.sin(jit)[:, None])
    V, Vc, S = [], [], []
    for k in range(len(root)):
        pts, nrm, s = grow(m, root[k], n[k], d0[k], LEN * rnd["len"][k], LAYER[0] + (LAYER[1] - LAYER[0]) * rnd["layer"][k], F)
        tng = np.gradient(pts, axis=0)
        side = unit(np.cross(nrm, tng))
        w = (WIDTH[0] + (WIDTH[1] - WIDTH[0]) * s / s[-1])[:, None] / 2
        wave = CURL_AMP * np.sin(2 * np.pi * s / CURL_WAVE + rnd["phase"][k]) * np.clip(s / 2, 0, 1)
        lift = CURL_VOLUME * np.clip(s / CURL_RISE, 0, 1) * (0.6 + 0.8 * rnd["layer"][k])
        curl = pts + side * wave[:, None] + nrm * lift[:, None]
        V.append(np.stack([pts - side * w, pts + side * w], 1).reshape(-1, 3))
        Vc.append(np.stack([curl - side * w, curl + side * w], 1).reshape(-1, 3))
        S.append(np.repeat(s, 2))
    shell = m["P"][m["shell"]]
    order = np.maximum(bald_order(root, F, cover_line, sex, rnd["bald"]), 0.01)       # > 0: shown at Baldness 0
    shell_order = np.maximum(bald_order(shell, F, cover_line, sex, np.full(len(shell), 0.5)), 0.01)
    print("%s: %d cards, %.0f%% of them on hair; crown (%.1f, %.1f, %.1f) cm, ears top %.1f cm" % (
        sex, len(root), 100 * (cov > 0.5).mean(), *F["crown"], F["ear_z"]), flush=True)
    return dict(V=np.array(V), Vc=np.array(Vc), S=np.array(S), cov=cov, order=order, root=root,
                shell_order=dict(zip(m["shell"].tolist(), shell_order)))


M = {sex: load(sex) for sex in ("male", "female")}
assert M["male"]["n"] == M["female"]["n"] and (M["male"]["tris"] == M["female"]["tris"]).all()
T_ROOT, B_ROOT = sample_roots(M["male"])
RND = dict(dir=RNG.normal(0, 1, N_CARDS), len=1 + LEN_JITTER * RNG.uniform(-1, 1, N_CARDS),
           layer=RNG.uniform(0, 1, N_CARDS), phase=RNG.uniform(0, 2 * np.pi, N_CARDS),
           bald=RNG.uniform(0, 1, N_CARDS), dens=RNG.uniform(0, 1, N_CARDS),
           strip=RNG.integers(0, int(round(0.5 / CARD_U)), N_CARDS))
CARDS = {sex: cards(sex, M[sex], T_ROOT, B_ROOT, RND) for sex in M}
NV = 2 * (SEGS + 1)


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
    for name in (UV_DATA, UV_COVER, UV_BALD):
        if name not in me.uv_layers:
            me.uv_layers.new(name=name, do_init=False)
    me.uv_layers.active = me.uv_layers["UVMap"]
    for u in me.uv_layers:
        u.active_render = u.name == "UVMap"
    sk = me.shape_keys
    keys = [k.name for k in sk.key_blocks] if sk else []
    if CURL_KEY not in keys:
        ob.shape_key_add(name=CURL_KEY, from_mix=False)
        keys.append(CURL_KEY)
    kb = me.shape_keys.key_blocks
    kb[CURL_KEY].slider_min, kb[CURL_KEY].slider_max = 0.0, 1.0
    kb[CURL_KEY].value = 0.0                                   # a new key starts at 1 (straight hair by default)
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.verts.layers.int["hair"]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] == HAIR_ID], context="VERTS")
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    assert len(bm.verts) == M["male"]["n"], "%s: %d vertices, expected %d" % (blend, len(bm.verts), M["male"]["n"])
    deform = bm.verts.layers.deform.verify()
    shape = {k: bm.verts.layers.shape[k] for k in keys}
    uv0 = bm.loops.layers.uv["UVMap"]
    uvd, uvc, uvb = (bm.loops.layers.uv[n] for n in (UV_DATA, UV_COVER, UV_BALD))
    cm, cf = CARDS["male"], CARDS["female"]
    own = CARDS[sexes[0]]
    # the shell's balding order (both sexes)
    for f in bm.faces:
        if f.material_index == 5:
            for l in f.loops:
                i = l.vert.index
                l[uvb].uv = (cm["shell_order"].get(i, 0.0), cf["shell_order"].get(i, 0.0))
    tri = M["male"]["tris"][T_ROOT]
    basis = {k: np.array([[tuple(bm.verts[i][shape[k]]) for i in t] for t in tri]) for k in keys}   # m
    root_key = {k: (basis[k] * B_ROOT[:, :, None]).sum(1) for k in keys}
    nearest = tri[np.arange(N_CARDS), np.argmax(B_ROOT, 1)]
    weights = [dict(bm.verts[int(i)][deform].items()) for i in nearest]      # before adding vertices
    new_faces = 0
    for c in range(N_CARDS):
        w = weights[c]
        P = own["V"][c] / 100
        D_curl = (own["Vc"][c] - own["V"][c]) / 100
        Pf = cf["V"][c] / 100
        rf = cf["root"][c] / 100
        rm = own["root"][c] / 100
        vs = []
        for j in range(NV):
            v = bm.verts.new(Vector(P[j]))
            v[lay] = HAIR_ID
            for g, wt in w.items():
                v[deform][g] = wt
            for k in keys:
                if k == "Basis":
                    co = P[j]
                elif k == CURL_KEY:
                    co = P[j] + D_curl[j]
                elif k == "Body_Sex" and len(sexes) == 2:
                    co = root_key[k][c] + (Pf[j] - rf)
                else:
                    co = P[j] + (root_key[k][c] - root_key["Basis"][c])
                v[shape[k]] = Vector(co)
            vs.append(v)
        u0 = RND["strip"][c] * CARD_U
        for i in range(SEGS):
            a, b, cc, d = vs[2 * i], vs[2 * i + 2], vs[2 * i + 3], vs[2 * i + 1]
            f = bm.faces.new((a, b, cc, d))
            f.material_index = slot
            f.smooth = True
            for l, (j, side) in zip(f.loops, ((2 * i, 0), (2 * i + 2, 0), (2 * i + 3, 1), (2 * i + 1, 1))):
                s = own["S"][c][j]
                l[uv0].uv = (u0 + CARD_U * side, s / TEX_LEN)
                l[uvd].uv = (s, RND["dens"][c])
                l[uvc].uv = (cm["cov"][c], cf["cov"][c])
                l[uvb].uv = (cm["order"][c], cf["order"][c])
            new_faces += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("%s: %d verts, %d faces (%d cards, %d card faces)" % (blend, len(me.vertices), len(me.polygons), N_CARDS,
                                                               new_faces), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
