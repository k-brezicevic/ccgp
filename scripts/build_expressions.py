"""Facial expression morph targets for the three outputs, named after ARKit's blend shapes (run after build_mouth.py,
before build_textures.py).

  blender -b --factory-startup -P scripts/build_expressions.py

  eyeBlinkLeft / eyeBlinkRight  the upper lid down and the lower lid up until they meet (CLOSE_AT of the way up from
      the lower margin, CLOSE_GAP apart): both turned about the eyeball's centre (around the x axis), so the lids
      slide over the ball and keep their distance from it. Per vertex the angle comes from the lid margin's elevation
      at that x; weight 1 on the margin, the rim behind it (build_eyes.py) and the lashes (their nearest margin
      vertex's lid), fading out over UP_FADE / LO_FADE (angle beyond the margin) and outside LID_R (distance from the
      centre), and past the eye corners.
  jawOpen  the lower jaw turned JAW_DEG down about the jaw joint (JOINT: in front of the tragus, below the ear canal;
      head.py's ear anatomy) and slid JAW_SLIDE forward. Weights: a harmonic field over the head's mesh (edges
      weighted 1 / length, Jacobi iterations) between fixed 1 (lower teeth, tongue, the bag's floor, the chin: below
      the lip line from the joint by more than CHIN_DEG, JAW_FREE away from the joint and the neck) and fixed 0 (upper
      teeth, the bag's roof, the face above the lip line by more than CHEEK_DEG, everything behind the joint or below
      NECK_Z under the lip line); the bag's sides follow their nearest skin vertex (one way). The lips are soft
      tissue, pinned by lip_frame's lens profile h (1 in the middle, 0 at the corners; along the cut by arc length):
      the upper lip at CORNER_DROP (1 - h)^2, the lower lip on top of that JAW_LAG h, rising to 1 over LIP_RAMP below
      it. Then the upper lip lifts (JAW_UPPER x mouthUpperUp), the corners are drawn in (JAW_NARROW), and the bag is
      kept as far behind the skin as at rest (bag_clear).
  mouthClose  the lips' share of jawOpen undone (on top of jawOpen, as ARKit's; alone it is meaningless).
  mouthUpperUpLeft / Right, mouthLowerDownLeft / Right  the upper lip up and forward / the lower lip down and
      forward on that side (UPPER_UP / LOWER_DOWN x the half-width x h, fading over REACH_UP / REACH_LO from the cut
      and across the middle over SIDE_W): lip-only openings with no jaw movement.
  mouthSmileLeft / mouthSmileRight  the mouth corner up, back and out (SMILE x the mouth's half-width), falling off
      as a Gaussian (SMILE_SIGMA x the half-width) around the corner, to 0 at the middle of the lips; teeth and
      tongue stay.
Left / Right: the character's own (+x is left), as ARKit's.

Each sex is computed on its own mesh; base_shared gets the male deltas (added to its Basis; with Body_Sex they act on
the female shape as well). A rerun replaces the keys.
The FBX files are re-exported.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import head as HEAD  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

CLOSE_AT = 0.3          # the closed lids meet this far from the lower margin's elevation to the upper one's
CLOSE_GAP = 0.03        # cm between the closed margins
UP_FADE, LO_FADE = 40.0, 25.0   # deg beyond the margin (elevation about the ball's centre): the lid's turn fades out
LID_R = (1.45, 2.3)     # cm from the ball's centre: the turn fades out between these
CANTHUS_FADE = 0.4      # cm past the eye corners (x) ...
CANTHUS_IN = 0.12        # cm: ... and the turn tapered over this much inside them (the lids' fold at the corners)
JOINT = (0.6, 0.6)      # cm: the jaw joint in front of the tragus, below the ear canal
JAW_DEG = 18.0          # jawOpen at 1
JAW_SLIDE = 0.25        # cm forward (the condyle glides forward as the mouth opens wide)
CHIN_DEG, CHEEK_DEG = 22.0, 12.0   # deg about the joint below / above the lip line: fixed 1 / fixed 0 from there
NECK_Z = 6.5            # cm below the lip line: the neck, fixed 0
JAW_FREE = (4.0, 2.5)   # cm: the chin's fixed 1 stops this far in front of the joint / above the neck (free between:
                        # the field blends over the jaw's angle and under the chin)
LIPS = 0.8              # x the mouth's half-width (along the mesh from the cut): the lips' weights set (upper 0, lower
                        # JAW_LAG x the lens profile over the lip, rising to 1 over LIP_RAMP), not left to the field
LIP_RAMP = (0.35, 0.8)  # x the half-width from the cut: below the lower lip (to the chin crease) the stretch is taken
JAW_LAG = 0.8           # the lower lip moves this much of the jaw's way at the cut (it lags behind and stretches)
CORNER_DROP = 0.3       # the mouth corners go this much of the jaw's way (the upper lip's middle none)
JAW_UPPER = 0.35        # x mouthUpperUp (both sides): the upper lip lifts as the jaw opens
JAW_NARROW = 0.12       # the mouth corners drawn in by this fraction of the half-width as the jaw opens ...
NARROW_REACH = (0.1, 0.45)   # ... fading out between these (x the half-width) from the cut
LENS = 0.6              # across the mouth: the lips' moves x (1 - s^2)^LENS, s -1 .. 1 corner to corner along the cut
                        # (an oval opening, not a box); elsewhere that of the nearest place on the cut
UPPER_UP = 0.14         # x the half-width: mouthUpperUp lifts the upper lip this much at the middle (and forward x
LOWER_DOWN = 0.18       # LIP_FWD), mouthLowerDown pulls the lower lip down this much
LIP_FWD = (0.15, 0.2)   # forward per unit up (upper lip) / down (lower lip): the lips roll out over the teeth
REACH_UP = (0.25, 0.7)  # x the half-width from the cut: the upper lip moves fully, then fades out (by the nose)
REACH_LO = (0.3, 0.8)   # ... the lower lip (by the chin crease)
BAG_REACH = (0.15, 0.8)  # cm behind the cut: the mouth bag's front moves with the lips, fading out to here
SIDE_W = 0.3            # x the half-width: Left / Right blend across the middle (they add up to the symmetric move)
BAG_COUPLE = (1, 0.4)   # the bag's sides tied to the nearest skin vertex with this many edges' weight, this far (cm)
                        # behind the cut and further
BAG_FIX = 0.6           # the bag's roof 0 / floor 1 out to this x the half-width (its sides follow the corners)
BAG_CLEAR_MAX = 0.1     # cm: jawOpen keeps the bag as far behind the skin as at rest, up to this
JACOBI = 6000
EDGE_MIN = 0.005         # cm
SMILE = (0.14, 0.12, 0.22)   # x the mouth's half-width: out, back, up
SMILE_SIGMA = 0.55      # x the half-width
UNTANGLE = 30           # passes at most: the move of the vertices of faces that cross (skin, eyes, mouth) halved
                        # (jawOpen: only the lips' vertices; mouthClose: with the jaw open)
KEYS = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthClose", "mouthSmileLeft", "mouthSmileRight",
        "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight")
KEEP = ("Basis", "Body_Sex")
BLENDS = (("male_base", "male_base", "male"), ("female_base", "female_base", "female"), ("base_shared", "base", None))


def smooth(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def attr(me, name):
    a = me.attributes.get(name)
    return np.array([d.value for d in a.data]) if a else np.zeros(len(me.vertices), int)


def rot_x(P, c, ang):
    """turn points P about the x axis through c by ang (per point, rad): positive turns the front (-y) down"""
    d = P - c
    ca, sa = np.cos(ang), np.sin(ang)
    out = P.copy()
    out[:, 1] = c[1] + ca * d[:, 1] - sa * d[:, 2]
    out[:, 2] = c[2] + sa * d[:, 1] + ca * d[:, 2]
    return out


def elevation(P, c):
    """angle up from straight ahead (-y) about the x axis through c (rad)"""
    return np.arctan2(P[:, 2] - c[2], c[1] - P[:, 1])


def edges_of(me):
    E = np.zeros(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", E)
    return E.reshape(-1, 2)


# ------------------------------------------------------------------ blink
def blink(P, me, E, side):
    eye, lash = attr(me, "eye"), attr(me, "lash")
    sd = np.sign(P[:, 0]) == side
    ball = (eye == 1) & sd
    c = P[ball].mean(0)
    rim = (eye == 2) & sd
    nb = {}
    for a, b in E:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    margin = np.array(sorted({j for i in np.nonzero(rim)[0] for j in nb[i] if eye[j] == 0}))
    M = P[margin]
    i0, i1 = np.argmin(M[:, 0]), np.argmax(M[:, 0])
    x0, x1 = M[i0, 0], M[i1, 0]
    zl = M[i0, 2] + (M[:, 0] - x0) / (x1 - x0) * (M[i1, 2] - M[i0, 2])
    up = M[:, 2] >= zl
    up[[i0, i1]] = True
    lo = M[:, 2] <= zl
    lo[[i0, i1]] = True
    phi_m = elevation(M, c)

    def curve(sel):
        o = np.argsort(M[sel, 0])
        return M[sel, 0][o], phi_m[sel][o]
    xu, pu = curve(up)
    xl, pl = curve(lo)
    X = np.clip(P[:, 0], min(x0, x1), max(x0, x1))
    phu, phl = np.interp(X, xu, pu), np.interp(X, xl, pl)
    r = np.linalg.norm(P - c, axis=1)
    phi = elevation(P, c)
    out_x = np.maximum(np.maximum(x0 - P[:, 0], P[:, 0] - x1), 0)
    in_x = np.maximum(np.minimum(P[:, 0] - x0, x1 - P[:, 0]), 0)
    fade = (1 - smooth(0, CANTHUS_FADE, out_x)) * smooth(0, CANTHUS_IN, in_x) * (1 - smooth(LID_R[0], LID_R[1], r))
    upper = phi >= (phu + phl) / 2
    skin = (eye == 0) & (lash == 0) & sd
    w = np.zeros(len(P))
    w[skin & upper] = (1 - smooth(0, math.radians(UP_FADE), phi - phu))[skin & upper]
    w[skin & ~upper] = (1 - smooth(0, math.radians(LO_FADE), phl - phi))[skin & ~upper]
    w *= fade
    w[rim] = 1
    # lashes: rigid with the nearest margin vertex's lid
    lv = np.nonzero((lash > 0) & sd)[0]
    if len(lv):
        k = np.argmin(np.linalg.norm(P[lv][:, None] - M[None], axis=2), 1)
        upper[lv] = M[k, 2] >= zl[k]
        w[lv] = 1
        X[lv] = M[k, 0]
        phu[lv], phl[lv] = np.interp(X[lv], xu, pu), np.interp(X[lv], xl, pl)
    phc = phl + CLOSE_AT * (phu - phl)
    eps = CLOSE_GAP / 2 / np.maximum(r, 0.5)
    a_up = np.maximum(phu - phc - eps, 0)                   # (down)
    a_lo = -np.maximum(phc - phl - eps, 0)                  # (up)
    ang = np.where(upper, a_up, a_lo) * w * np.where((eye == 2) | (lash > 0), smooth(0, CANTHUS_IN, in_x), 1)
    Q = rot_x(P, c, ang)
    return Q - P, c


# ------------------------------------------------------------------ lips
def lip_frame(P, me, E):
    """the mouth's lips: per vertex the distance along the mesh (cm) from the cut's upper / lower side (skin, cut,
    mouth bag within reach of the mouth; inf elsewhere), the lens profile across the mouth, the half-width"""
    mouth, eye, hair = attr(me, "mouth"), attr(me, "eye"), attr(me, "hair")
    cutv = np.nonzero((mouth == 5) | (mouth == 6))[0]
    am = float(np.abs(P[cutv, 0]).max())
    zl = float(P[cutv, 2].mean())
    soft = np.isin(mouth, (0, 1, 5, 6)) & (eye == 0) & (hair == 0)
    soft &= np.linalg.norm(P - np.array([0.0, P[cutv, 1].mean(), zl]), axis=1) < 3.5 * am
    e = E[soft[E[:, 0]] & soft[E[:, 1]]]
    L = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)

    def dist(src):
        d = np.full(len(P), np.inf)
        d[src] = 0.0
        for _ in range(2000):                           # (Bellman-Ford over the edges)
            old = d.copy()
            np.minimum.at(d, e[:, 1], d[e[:, 0]] + L)
            np.minimum.at(d, e[:, 0], d[e[:, 1]] + L)
            if np.array_equal(old, d):
                break
        return d
    nb = {}
    for a, b in E:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)

    def chain(kind, other):
        """the cut's side as a path corner to corner (by the mesh: the female's is not monotonic in x) -> vertices,
        the lens profile along it (arc length)"""
        vs = set(np.nonzero(mouth == kind)[0])
        ends = [v for v in vs if sum(u in vs for u in nb[v]) == 1]
        v = max(ends, key=lambda i: P[i, 0])
        path = [v]
        while True:
            nxt = [u for u in nb[path[-1]] if u in vs and u not in path]
            if not nxt:
                break
            path.append(nxt[0])
        oth = set(np.nonzero(mouth == other)[0])
        for end, put in ((path[0], 0), (path[-1], len(path))):    # the corners: joined to both sides
            c = [u for u in nb[end] if mouth[u] == 0 and any(w in oth for w in nb[u])]
            if c:
                path.insert(put, c[0]) if put == 0 else path.append(c[0])
        a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[path], axis=0), axis=1))])
        sx = 2 * a / a[-1] - 1
        return path, (1 - sx ** 2) ** LENS

    def profile(d, kind, other):
        """the lens profile carried from the cut along the shortest paths of d"""
        path, hc = chain(kind, other)
        h = np.zeros(len(P))
        h[path] = hc
        done = set(path)
        for v in np.argsort(d):
            if not np.isfinite(d[v]) or v in done:
                continue
            pr = [u for u in nb[v] if u in done and abs(d[u] + np.linalg.norm(P[u] - P[v]) - d[v]) < 1e-6]
            if pr:
                h[v] = h[pr[0]]
                done.add(v)
        return h
    du, dl = dist(np.nonzero(mouth == 5)[0]), dist(np.nonzero(mouth == 6)[0])
    h = np.where(du < dl, profile(du, 5, 6), profile(dl, 6, 5))
    return dict(mouth=mouth, eye=eye, hair=hair, am=am, zl=zl, du=du, dl=dl, h=h, soft=soft,
                bag=mouth == 1, cutv=cutv)


def lip_weights(F):
    """upper / lower lip weights (1 at the cut .. 0 by the nose / chin crease; the bag's front by depth)"""
    am, du, dl, bag = F["am"], F["du"], F["dl"], F["bag"]
    up, lo = du < dl, dl <= du
    wu = np.where(bag, smooth(BAG_REACH[1], BAG_REACH[0], du), smooth(REACH_UP[1] * am, REACH_UP[0] * am, du)) * up
    wl = np.where(bag, smooth(BAG_REACH[1], BAG_REACH[0], dl), smooth(REACH_LO[1] * am, REACH_LO[0] * am, dl)) * lo
    wu[~F["soft"] & ~bag] = 0
    wl[~F["soft"] & ~bag] = 0
    return wu, wl


def side_mask(P, F, side):
    return smooth(-SIDE_W * F["am"], SIDE_W * F["am"], side * P[:, 0])


def upper_up(P, F, side=None):
    wu, _ = lip_weights(F)
    g = UPPER_UP * F["am"] * F["h"] * wu * (1 if side is None else side_mask(P, F, side))
    return np.stack([0 * g, -LIP_FWD[0] * g, g], 1)


def lower_down(P, F, side=None):
    _, wl = lip_weights(F)
    g = LOWER_DOWN * F["am"] * F["h"] * wl * (1 if side is None else side_mask(P, F, side))
    return np.stack([0 * g, -LIP_FWD[1] * g, -g], 1)


# ------------------------------------------------------------------ jaw
def jaw(P, me, E, sex, F):
    f = face_marks(sex)
    A = f["ear_anat"]
    canal, tragus = np.array(A["canal"][0]), np.array(A["tragus"][0])
    piv = np.array([0.0, tragus[0] - JOINT[0], canal[1] - JOINT[1]])
    mouth, eye, hair, am, zl = F["mouth"], F["eye"], F["hair"], F["am"], F["zl"]
    du, dl, h, bag = F["du"], F["dl"], F["h"], F["bag"]
    cut = P[F["cutv"]]
    y_front = float(cut[:, 1].min())
    psi_lip = math.atan2(zl - piv[2], piv[1] - y_front)
    psi = np.arctan2(P[:, 2] - piv[2], piv[1] - P[:, 1])
    fix = np.full(len(P), np.nan)
    fix[(psi < psi_lip - math.radians(CHIN_DEG)) & (P[:, 1] < piv[1] - JAW_FREE[0])
        & (P[:, 2] > zl - NECK_Z + JAW_FREE[1])] = 1
    fix[psi > psi_lip + math.radians(CHEEK_DEG)] = 0
    fix[P[:, 1] > piv[1]] = 0
    fix[P[:, 2] < zl - NECK_Z] = 0
    fix[(eye > 0) | (hair > 0)] = 0
    skin = (mouth == 0) & (eye == 0) & (hair == 0)
    # the lips (between the corners, within LIPS along the mesh from the cut): upper CORNER_DROP x (1 - the lens
    # profile)^2 (0 in the middle; the corners go some way down with the jaw: an oval, not a D); lower on top of
    # that JAW_LAG x the profile, rising to 1 (the chin) over LIP_RAMP
    inner = (h > 0.05) & (np.minimum(du, dl) < LIPS * am) & (skin | np.isin(mouth, (5, 6)))
    upper = CORNER_DROP * (1 - h) ** 2
    lag = JAW_LAG * h
    lower = upper + (1 - upper) * (lag + (1 - lag) * smooth(LIP_RAMP[0] * am, LIP_RAMP[1] * am, dl))
    fix[inner] = np.where(du[inner] < dl[inner], upper[inner], lower[inner])
    fix[bag] = np.nan                                  # the bag: its roof 0 / floor 1 in the middle, behind its front
    mid = bag & (np.abs(P[:, 0]) < BAG_FIX * am) & (np.minimum(du, dl) > BAG_REACH[1])
    fix[mid & (P[:, 2] > zl + 0.15)] = 0
    fix[mid & (P[:, 2] < zl - 0.15)] = 1
    fix[mouth == 2] = 0
    fix[np.isin(mouth, (3, 4))] = 1
    # harmonic field over the free vertices
    n = len(P)
    dc = np.minimum(du, dl)
    side = np.nonzero(bag & ~mid & (dc > BAG_COUPLE[1]) & (np.abs(P[:, 0]) > BAG_FIX * am))[0]
    sk = np.nonzero(skin)[0]                           # the bag's sides coupled to the nearest skin (the cheek in
    near_sk = sk[np.linalg.norm(P[side][:, None] - P[sk][None], axis=2).argmin(1)]   # front would move apart); one
    kc = BAG_COUPLE[0] / np.maximum(np.linalg.norm(P[side] - P[near_sk], axis=1), EDGE_MIN)   # way: several bag
    k = 1 / np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), EDGE_MIN)   # vertices on one skin vertex
    deg = np.zeros(n)                                  # would drag it (a fold); edges weighted 1 / length: the slit's
    np.add.at(deg, E[:, 0], k)                         # rows (fractions of a mm apart at the corners) move as one
    np.add.at(deg, E[:, 1], k)
    np.add.at(deg, side, kc)
    free = np.isnan(fix)
    w = np.where(free, 0.5, fix)
    for _ in range(JACOBI):                            # (damped Jacobi)
        s = np.zeros(n)
        np.add.at(s, E[:, 0], k * w[E[:, 1]])
        np.add.at(s, E[:, 1], k * w[E[:, 0]])
        np.add.at(s, side, kc * w[near_sk])
        w = np.where(free, 0.5 * w + 0.5 * s / np.maximum(deg, 1e-9), w)
    ang = math.radians(JAW_DEG) * w
    Q = rot_x(P, piv, ang)
    Q[:, 1] -= JAW_SLIDE * w
    D = Q - P
    # soft tissue: the upper lip lifts, the corners are drawn in (the bag's front with them)
    D += JAW_UPPER * upper_up(P, F)
    nf = np.where(bag, smooth(BAG_REACH[1], BAG_REACH[0], dc),
                  smooth(NARROW_REACH[1] * am, NARROW_REACH[0] * am, dc)) * (F["soft"] | bag)
    D[:, 0] -= JAW_NARROW * P[:, 0] * nf
    return D, piv, w


def mouth_close(P, F, Dj):
    """lips together with the jaw open (on top of jawOpen, as ARKit's): the lips' share of the jaw's move undone"""
    wu, wl = lip_weights(F)
    lw = np.maximum(wu, wl)
    lw[np.isin(F["mouth"], (2, 3, 4))] = 0
    return -Dj * lw[:, None]


# ------------------------------------------------------------------ smile
def smile(P, me, side):
    mouth = attr(me, "mouth")
    cut = np.nonzero((mouth == 5) | (mouth == 6))[0]
    am = float(np.abs(P[cut, 0]).max())
    # the corner: the cut's vertex furthest to that side (joined, not split) -> its neighbour of the outer row
    corner = P[cut[np.argmax(side * P[cut, 0])]]
    d = np.linalg.norm(P - corner, axis=1)
    g = np.exp(-0.5 * (d / (SMILE_SIGMA * am)) ** 2) * smooth(0, 0.6 * am, side * P[:, 0])
    g[np.isin(mouth, (2, 3, 4))] = 0
    D = np.zeros_like(P)
    D[:, 0] = side * SMILE[0] * am * g
    D[:, 1] = SMILE[1] * am * g
    D[:, 2] = SMILE[2] * am * g
    return D


def face_marks(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    return HEAD.head_model(sex, lm)["face"]


def untangle(me, P, D, mask=None, E=None):
    """halve the move of vertices on crossing faces (skin, eyeballs, mouth; not the cards; pairs crossing at P, the
    lid rims tucked into the balls, left out) until none cross; mask: only these vertices damped; E (edges): their
    move averaged with their neighbours' instead (large moves: halving them would leave them behind) -> the number of
    vertices damped"""
    F = [list(p.vertices) for p in me.polygons if p.material_index in (0, 1, 2, 6)]

    def pairs(Q):
        t = BVHTree.FromPolygons([tuple(q) for q in Q], F)
        return {(a, b) for a, b in t.overlap(t) if a < b and not set(F[a]) & set(F[b])}
    rest = pairs(P)
    damped = set()
    for _ in range(UNTANGLE):
        hit = set()
        for a, b in pairs(P + D) - rest:
            hit |= set(F[a]) | set(F[b])
        hit = [i for i in hit if np.abs(D[i]).max() > 0 and (mask is None or mask[i])]
        if not hit:
            break
        if E is None:
            D[hit] *= 0.5
        else:
            S, N = D.copy(), np.ones(len(D))
            np.add.at(S, E[:, 0], D[E[:, 1]])
            np.add.at(S, E[:, 1], D[E[:, 0]])
            np.add.at(N, E[:, 0], 1)
            np.add.at(N, E[:, 1], 1)
            D[hit] = S[hit] / N[hit, None]
        damped |= set(hit)
    return len(damped)


def bag_clear(me, P, D, bag):
    """the bag kept as far behind the skin as at rest (up to BAG_CLEAR_MAX): where the cheek's drawn in over it, its
    vertices pushed in along the skin's normal (else the two z-fight, or cross between vertices) -> vertices pushed"""
    F = [tuple(p.vertices) for p in me.polygons if p.material_index in (0, 1)]
    idx = np.nonzero(bag)[0]

    def nearest(Q):
        t = BVHTree.FromPolygons([tuple(q) for q in Q], F)
        return [t.find_nearest(Vector(Q[i])) for i in idx]
    goal = np.minimum([r[3] for r in nearest(P)], BAG_CLEAR_MAX)
    pushed = set()
    for _ in range(3):
        Q = P + D
        for i, g, (loc, nor, _f, d) in zip(idx, goal, nearest(Q)):
            if d < g - 1e-4:
                D[i] = np.array(loc - nor * g) - P[i]
                pushed.add(i)
    return len(pushed)


def deltas(me, P, sex):
    """cm deltas per key for this mesh (P: rest positions, cm)"""
    E = edges_of(me)
    out = {}
    for name, side in (("eyeBlinkLeft", 1), ("eyeBlinkRight", -1)):
        out[name], c = blink(P, me, E, side)
    F = lip_frame(P, me, E)
    out["jawOpen"], piv, w = jaw(P, me, E, sex, F)
    out["mouthClose"] = mouth_close(P, F, out["jawOpen"])
    out["mouthSmileLeft"] = smile(P, me, 1)
    out["mouthSmileRight"] = smile(P, me, -1)
    for name, side in (("Left", 1), ("Right", -1)):
        out["mouthUpperUp" + name] = upper_up(P, F, side)
        out["mouthLowerDown" + name] = lower_down(P, F, side)
    damped = {k: untangle(me, P, D) for k, D in out.items() if k not in ("jawOpen", "mouthClose")}   # (local moves)
    lips = np.minimum(F["du"], F["dl"]) < 0.5 * F["am"]
    damped["bag pushed"] = bag_clear(me, P, out["jawOpen"], F["bag"] & (np.abs(P[:, 0]) > F["am"]))
    damped["jawOpen"] = untangle(me, P, out["jawOpen"], lips, E)     # (the lips only; averaged, not halved)
    damped["mouthClose"] = untangle(me, P + out["jawOpen"], out["mouthClose"], None, E)   # (with the jaw open)
    print("%s: jaw joint y %.2f z %.2f cm, %d vertices moved by jawOpen (%d fully); max moves %s cm; vertices damped "
          "where faces crossed %s" % (
              sex, piv[1], piv[2], (w > 1e-3).sum(), (w > 0.999).sum(),
              {k: round(float(np.linalg.norm(v, axis=1).max()), 2) for k, v in out.items()}, damped), flush=True)
    return out


def write(ob, P, D):
    """the keys (P + D, cm -> m) after Basis / Body_Sex, older expression keys replaced"""
    if not ob.data.shape_keys:
        ob.shape_key_add(name="Basis", from_mix=False)
    for kb in [kb for kb in ob.data.shape_keys.key_blocks if kb.name not in KEEP]:
        ob.shape_key_remove(kb)
    for name in KEYS:
        kb = ob.shape_key_add(name=name, from_mix=False)
        kb.data.foreach_set("co", ((P + D[name]) / 100).ravel())
        kb.value = 0.0


def rest(ob):
    me = ob.data
    P = np.zeros(len(me.vertices) * 3)
    if me.shape_keys:
        me.shape_keys.key_blocks["Basis"].data.foreach_get("co", P)
    else:
        me.vertices.foreach_get("co", P)
    return P.reshape(-1, 3) * 100


DM = None
for blend, obj, sex in BLENDS:
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj]
    P = rest(ob)
    if sex:
        D = deltas(ob.data, P, sex)
        if sex == "male":
            DM, PM = D, P
    else:
        assert len(P) == len(PM) and np.abs(P - PM).max() < 1e-3, "base_shared's Basis is not the male mesh"
        D = DM
    write(ob, P, D)
    print("%s: %d morph targets %s" % (blend, len(KEYS), ", ".join(KEYS)), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, ob.parent, os.path.join(C.OUTPUT, blend + ".fbx"))
