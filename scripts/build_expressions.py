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
      tongue stay. mouthFrown / Dimple / Stretch the same with FROWN / DIMPLE / STRETCH (corner_move).
  eyeLook*  the eyeball turned (LOOK degrees; up / down about the x axis, the lids following by LOOK_LIDS; in / out
      about the z axis). eyeWide / eyeSquint: the lids' angles (WIDE, SQUINT), the squint with the cheek below
      (cheekSquint: the cheek up towards the lower lid, CHEEK_SQ).
  browInnerUp / browOuterUp* / browDown*  the brow cards and the forehead skin (BROW_REACH above, BROW_SIDE across
      the middle, the lids BROW_LID_KEEP): BROW_INNER / BROW_OUTER / BROW_DOWN.
  cheekPuff  both cheeks out (PUFF; the skin's normal and sideways), fading towards the cut. noseSneer*: the nose
      wing and the skin beside it up (SNEER).
  mouthFunnel / mouthPucker (FUNNEL, PUCKER), mouthLeft / Right (MOUTH_SHIFT), mouthRoll* (ROLL), mouthShrug*
      (SHRUG_UP / SHRUG_LO), mouthPress* (PRESS): fields over lip_frame's distances from the cut. For BAG_KEYS the
      bag's sides move as their nearest skin (bag_follow) and are kept behind it (bag_clear).
  jawForward / jawLeft / jawRight  jawOpen's weights moved by JAW_FWD / JAW_SIDE, opened a little.
  tongueOut  the tongue forward (TONGUE), laid out in the jaw's frame and lifted as a block over the lower incisors
      and the lower lip where jawOpen puts them, then turned with the jaw: meant on top of jawOpen (clean with both at
      1; linear blending crosses the teeth at lower weights). CCGP_tongueLift: the lift alone, for the UE face guard
      node, which plays tongueOut as lift, then out, with the jaw opened for it (unreal/CCGPTools).
Every key is untangled on its own (untangle), then the TOGETHER sums (keys often used together) and those keys alone
again until none cross; the jaw keys, mouthClose and tongueOut with the jaw open.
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
BAG_FOLLOW = (0.4, 1.2)  # cm from the skin: the bag's sides follow the cheek fully within, not beyond
BAG_CLEAR_MAX = 0.1     # cm: jawOpen keeps the bag as far behind the skin as at rest, up to this
JACOBI = 6000
EDGE_MIN = 0.005         # cm
SMILE = (0.14, 0.12, 0.22)   # x the mouth's half-width: out, back, up
SMILE_SIGMA = 0.55      # x the half-width
FROWN = (0.04, 0.02, -0.20)    # mouth corner moves (out, back, up x the half-width) and their falloff (sigma)
FROWN_SIGMA = 0.6
DIMPLE = (0.05, 0.14, 0.02)
DIMPLE_SIGMA = 0.4
STRETCH = (0.16, 0.05, -0.07)
STRETCH_SIGMA = 0.65
LOOK = {"Up": 22.0, "Down": 28.0, "In": 28.0, "Out": 28.0}   # deg: eyeLook* turns the eyeball
LOOK_LIDS = {"Up": (0.7, 0.35), "Down": (0.75, 0.4)}       # the upper / lower lid follow this much of the turn
WIDE = (9.0, 4.0)       # deg: eyeWide turns the upper lid up, the lower lid down
SQUINT = (0.1, 0.4, 0.4)   # eyeSquint: of the blink's turn, upper / lower lid; x cheekSquint
CHEEK_SQ = (1.2, 1.3, 0.6, 0.28)   # cheekSquint: sigma, centre below the lower lid, fade above (cm), lift (cm)
BROW_REACH = 3.0        # cm up the forehead: the brow moves fade out
BROW_LID_KEEP = 0.15    # cm above the upper lid's margin: no move
BROW_SIDE = 0.35        # x the brow's length past its outer end: fade out
BROW_INNER = (0.04, 0.03, 0.5)   # cm: browInnerUp in (to the middle), forward, up
BROW_OUTER = (0.0, 0.0, 0.42)    # browOuterUp
BROW_DOWN = (0.15, 0.08, 0.35)   # browDown: in (the inner part), forward, down
PUFF = (1.5, 1.5, 0.3, 0.8, 0.06)   # cheekPuff: sigma, centre beside the corner (x) / above the lip line (cm),
                                     # out along the normal (cm), the lips forward (x the half-width)
SNEER = (0.85, 1.8, 0.22)   # noseSneer: sigma, stretched up by, lift (cm)
PUCKER = (0.32, 0.38, 0.12)  # in (fraction of x), forward (x the half-width), lips' red together (fraction)
FUNNEL = (0.22, 0.28, 0.0, 0.8)   # ... and x (mouthUpperUp + mouthLowerDown): parted
MOUTH_SHIFT = (0.3, 0.02)  # mouthLeft / Right: sideways, back (x the half-width)
ROLL = (0.12, 0.05, 0.06, 0.55)  # mouthRoll*: the edge back, towards its own side; the skin beyond towards the edge
                                 # (x the half-width); the edge's reach
SHRUG_UP = (0.08, 0.07)   # mouthShrugUpper: forward, up (x the half-width)
SHRUG_LO = (0.06, 0.10)   # mouthShrugLower
PRESS = (0.35, 0.03)      # mouthPress: the red squeezed towards the cut (fraction), back (x the half-width)
JAW_FWD = (0.35, 2.0)     # jawForward: cm forward, deg open
JAW_SIDE = (0.5, 1.5)     # jawLeft / Right: cm sideways, deg open
TONGUE = (3.4, 0.1, 0.15)   # tongueOut: cm forward, cm its underside clears the lower incisors by, narrower (fraction)
TONGUE_TEETH = (1.2, 0, 0.8)  # the lower incisors: |x| within (cm); the lift ramps in over this before their back (cm)
UNTANGLE = int(os.environ.get("EXPR_UNTANGLE", "30"))   # passes at most: the move of the vertices of faces that cross (skin, eyes, mouth) halved
                        # (jawOpen: only the lips' vertices; mouthClose: with the jaw open)
KEYS = ("eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft",
        "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
        "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel",
        "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
        "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
        "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft",
        "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
        "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut")   # ARKit's 52, in its order
EXTRA = ("CCGP_tongueLift",)   # not ARKit's: driven by the UE face guard node (tongueOut split into lift, then out)
JAW_KEYS = ("jawOpen", "jawForward", "jawLeft", "jawRight")
WITH_JAW = ("mouthClose", "tongueOut", "CCGP_tongueLift")    # meant on top of jawOpen: untangled with the jaw open
TOGETHER = (("mouthPressLeft", "mouthPressRight"), ("mouthShrugLower", "mouthPressLeft", "mouthPressRight"),
            ("mouthRollLower", "mouthPressLeft", "mouthPressRight"), ("mouthShrugLower", "mouthShrugUpper"),
            ("mouthRollLower", "mouthRollUpper"), ("mouthShrugLower", "mouthRollUpper"),
            ("cheekPuff", "mouthPucker"), ("cheekPuff", "mouthFunnel"))   # untangled as a sum too
BAG_KEYS = ("mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "cheekPuff")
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
def lid_frame(P, me, E, side):
    """one eye's lids: the ball's centre, per vertex the lid weight (skin fading out from the margin, the rim and the
    lashes 1, tapered at the corners), upper / lower lid, the angles (about the ball's centre) that close the lids,
    the upper / lower margin as curves (x -> z), the ball's vertices"""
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
    w = w * np.where((eye == 2) | (lash > 0), smooth(0, CANTHUS_IN, in_x), 1)
    ou, ol = np.argsort(M[up, 0]), np.argsort(M[lo, 0])
    return dict(c=c, w=w, upper=upper, a_up=a_up, a_lo=a_lo, ball=ball, x0=min(x0, x1), x1=max(x0, x1),
                mu=(M[up, 0][ou], M[up, 2][ou]), ml=(M[lo, 0][ol], M[lo, 2][ol]))


def lids(P, L, up, lo):
    """the lids turned about the ball's centre: the upper lid by up, the lower by lo (rad, per vertex or scalar;
    positive: down) x the lid weight -> deltas"""
    ang = np.where(L["upper"], up, lo) * L["w"]
    return rot_x(P, L["c"], ang) - P


def blink(P, me, E, side):
    L = lid_frame(P, me, E, side)
    return lids(P, L, L["a_up"], L["a_lo"]), L["c"]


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
        """the lens profile and the cut's height carried from the cut along the shortest paths of d"""
        path, hc = chain(kind, other)
        h, zc = np.zeros(len(P)), np.full(len(P), zl)
        h[path] = hc
        zc[path] = P[path, 2]
        done = set(path)
        for v in np.argsort(d):
            if not np.isfinite(d[v]) or v in done:
                continue
            pr = [u for u in nb[v] if u in done and abs(d[u] + np.linalg.norm(P[u] - P[v]) - d[v]) < 1e-6]
            if pr:
                h[v], zc[v] = h[pr[0]], zc[pr[0]]
                done.add(v)
        return h, zc
    du, dl = dist(np.nonzero(mouth == 5)[0]), dist(np.nonzero(mouth == 6)[0])
    (hu, zu), (hl, zlo) = profile(du, 5, 6), profile(dl, 6, 5)
    h, zc = np.where(du < dl, hu, hl), np.where(du < dl, zu, zlo)
    return dict(mouth=mouth, eye=eye, hair=hair, am=am, zl=zl, du=du, dl=dl, h=h, zc=zc, soft=soft,
                bag=mouth == 1, cutv=cutv, yc=float(P[cutv, 1].mean()))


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
def corner_move(P, me, side, move, sigma):
    """the mouth corner moved by move (out, back, up; x the mouth's half-width), falling off as a Gaussian (sigma x
    the half-width) around it, to 0 at the middle of the lips; teeth and tongue stay"""
    mouth = attr(me, "mouth")
    cut = np.nonzero((mouth == 5) | (mouth == 6))[0]
    am = float(np.abs(P[cut, 0]).max())
    corner = P[cut[np.argmax(side * P[cut, 0])]]          # the cut's vertex furthest to that side (joined)
    d = np.linalg.norm(P - corner, axis=1)
    g = np.exp(-0.5 * (d / (sigma * am)) ** 2) * smooth(0, 0.6 * am, side * P[:, 0])
    g[np.isin(mouth, (2, 3, 4))] = 0
    g[attr(me, "eye") > 0] = 0
    return np.stack([side * move[0] * am * g, move[1] * am * g, move[2] * am * g], 1)


def smile(P, me, side):
    return corner_move(P, me, side, SMILE, SMILE_SIGMA)


# ------------------------------------------------------------------ eyes: look, wide, squint
def rot_z(P, c, ang):
    """turn points P about the z axis through c by ang (rad): positive turns the front (-y) towards +x"""
    d = P - c
    ca, sa = np.cos(ang), np.sin(ang)
    out = P.copy()
    out[:, 0] = c[0] + ca * d[:, 0] - sa * d[:, 1]
    out[:, 1] = c[1] + sa * d[:, 0] + ca * d[:, 1]
    return out


def eye_look(P, L, side, where):
    """the eyeball turned (about its centre) up / down / in (to the nose) / out; looking up or down the lids follow
    part of the way (LOOK_LIDS)"""
    ball, c = L["ball"], L["c"]
    D = np.zeros_like(P)
    if where in ("Up", "Down"):
        a = -math.radians(LOOK["Up"]) if where == "Up" else math.radians(LOOK["Down"])
        fu, fl = LOOK_LIDS[where]
        D = lids(P, L, a * fu, a * fl)
        D[ball] = rot_x(P[ball], c, a) - P[ball]
    else:
        a = math.radians(LOOK[where]) * (side if where == "Out" else -side)
        D[ball] = rot_z(P[ball], c, a) - P[ball]
    return D


def eye_wide(P, L):
    return lids(P, L, -math.radians(WIDE[0]), math.radians(WIDE[1]))


def surface_point(P, ok, x, z, side_y=-1):
    """the vertex among ok nearest to (x, z) seen from the front (the front-most of those close in x / z)"""
    idx = np.nonzero(ok)[0]
    d = np.hypot(P[idx, 0] - x, P[idx, 2] - z)
    near = idx[d < d.min() + 0.3]
    return P[near[np.argmin(side_y * -P[near, 1])]]


def cheek_squint(P, me, L, side, face, skin):
    """the cheek below the eye up (and a little forward), fading out to nothing at the lower lid's margin"""
    x0 = side * (face["iris"][0] + face["eye_outer"][0]) / 2
    z0 = float(L["ml"][1].min()) - CHEEK_SQ[1]
    c = surface_point(P, skin & (side * P[:, 0] > 0), x0, z0)
    g = np.exp(-0.5 * (np.linalg.norm(P - c, axis=1) / CHEEK_SQ[0]) ** 2)
    mx, mz = L["ml"]
    zlo = np.interp(P[:, 0], mx, mz)
    g *= smooth(zlo, zlo - CHEEK_SQ[2], P[:, 2]) * skin
    return np.stack([side * 0.08 * g, -0.2 * g, g], 1) * CHEEK_SQ[3]


def eye_squint(P, me, L, side, face, skin):
    return lids(P, L, SQUINT[0] * L["a_up"], SQUINT[1] * L["a_lo"]) + SQUINT[2] * cheek_squint(P, me, L, side, face, skin)


# ------------------------------------------------------------------ brows
def brow_frame(P, me, L, side):
    """one brow: the brow card's centre line (x -> z, from the inner to the outer end, |x|) and the upper lid's
    margin below it"""
    B = P[(attr(me, "brow") == 1) & (side * P[:, 0] > 0)]
    ax = side * B[:, 0]
    edges = np.linspace(ax.min(), ax.max(), 10)
    k = np.clip(np.digitize(ax, edges) - 1, 0, 8)
    xb = np.array([ax[k == i].mean() for i in range(9)])
    zb = np.array([B[k == i, 2].mean() for i in range(9)])
    mx, mz = side * L["mu"][0], L["mu"][1]
    o = np.argsort(mx)
    return dict(xi=float(ax.min()), xo=float(ax.max()), xb=xb, zb=zb, mx=mx[o], mz=mz[o], yc=float(L["c"][1]))


def brow_weight(P, Bf, side, ok):
    """-> t (0 at the brow's inner end, 1 at the outer end, along |x|), the weight across: 1 on the brow, fading out
    over BROW_REACH up the forehead and to 0 just above the upper lid's margin; only in front of the eyeballs"""
    ax = side * P[:, 0]
    t = (ax - Bf["xi"]) / (Bf["xo"] - Bf["xi"])
    zb = np.interp(ax, Bf["xb"], Bf["zb"])
    zm = np.interp(ax, Bf["mx"], Bf["mz"])
    dz = P[:, 2] - zb
    wz = np.where(dz >= 0, 1 - smooth(0, BROW_REACH, dz), smooth(zm + BROW_LID_KEEP, zb, P[:, 2]))
    front = smooth(Bf["yc"] + 0.5, Bf["yc"] - 0.5, P[:, 1])
    return t, wz * front * ok * (1 - smooth(1.0, 1.0 + BROW_SIDE, t))


def brows(P, me, Ls, ok):
    """browInnerUp (both inner ends and the glabella up), browOuterUp / browDown per side"""
    out = {"browInnerUp": np.zeros_like(P)}
    for name, side in (("Left", 1), ("Right", -1)):
        Bf = brow_frame(P, me, Ls[side], side)
        t, w = brow_weight(P, Bf, side, ok)
        split = smooth(-0.3, 0.3, side * P[:, 0])           # the two sides add up across the middle
        tm = -Bf["xi"] / (Bf["xo"] - Bf["xi"])               # t at the centre line
        glab = 0.5 + 0.5 * smooth(tm, 0, t)
        inner = (1 - smooth(0.15, 0.8, t)) * glab
        g = inner * w * split
        out["browInnerUp"] += np.stack([-side * BROW_INNER[0] * g, -BROW_INNER[1] * g, BROW_INNER[2] * g], 1)
        g = smooth(0.35, 1.0, t) * w * split
        out["browOuterUp" + name] = np.stack([0 * g, -BROW_OUTER[1] * g, BROW_OUTER[2] * g], 1)
        g = (1 - 0.45 * smooth(0.3, 1.0, t)) * (0.4 + 0.6 * smooth(tm, 0, t)) * w * split
        gi = (1 - smooth(0.2, 0.8, t)) * g
        out["browDown" + name] = np.stack([-side * BROW_DOWN[0] * gi, -BROW_DOWN[1] * g, -BROW_DOWN[2] * g], 1)
    return out


# ------------------------------------------------------------------ cheeks, nose
def cheek_puff(P, F, normals, skin):
    """both cheeks out (the skin's normal and sideways; Gaussian around a point beside each mouth corner); the lips a
    little forward"""
    am, zl = F["am"], F["zl"]
    g = np.zeros(len(P))
    for side in (1, -1):
        c = surface_point(P, skin & (side * P[:, 0] > 0), side * (am + PUFF[1]), zl + PUFF[2])
        g += np.exp(-0.5 * (np.linalg.norm(P - c, axis=1) / PUFF[0]) ** 2)
    g *= skin * smooth(0.5 * am, 1.1 * am, np.abs(P[:, 0])) * smooth(0.4 * am, 1.0 * am, np.minimum(F["du"], F["dl"]))
    out = np.stack([np.sign(P[:, 0]), -0.5 * np.ones(len(P)), np.zeros(len(P))], 1)   # (out and forward: the skin's
    n = normals + out                                       # normal alone points into the bag in the corners' pockets)
    n /= np.linalg.norm(n, axis=1)[:, None]
    D = n * (PUFF[3] * g)[:, None]
    D[:, 1] -= PUFF[4] * am * lipw(F, 0.1, 0.6)
    return D


def nose_sneer(P, face, side, skin):
    """the nose wing and the skin beside the nose up (and a little back): Gaussian around the wing, stretched up"""
    c = surface_point(P, skin & (side * P[:, 0] > 0), side * face["ala"][0], face["ala"][1])
    d = P - c
    d[:, 2] = np.where(d[:, 2] > 0, d[:, 2] / SNEER[1], d[:, 2])
    g = np.exp(-0.5 * (np.linalg.norm(d, axis=1) / SNEER[0]) ** 2) * smooth(-0.2, 0.5, side * P[:, 0]) * skin
    return np.stack([side * 0.12 * g, 0.25 * g, g], 1) * SNEER[2]


# ------------------------------------------------------------------ mouth
def lipw(F, r0, r1):
    """1 within r0, 0 beyond r1 (x the half-width) from the cut along the mesh; the bag's front by depth"""
    d = np.minimum(F["du"], F["dl"])
    w = np.where(F["bag"], smooth(BAG_REACH[1], BAG_REACH[0], d), smooth(r1 * F["am"], r0 * F["am"], d))
    return w * F["soft"]


def mouth_area(P, F, sx, sz):
    """Gaussian around the mouth (sx, sz x the half-width), on the soft tissue round the mouth (the bag's front
    by depth)"""
    am = F["am"]
    g = np.exp(-0.5 * ((P[:, 0] / (sx * am)) ** 2 + ((P[:, 2] - F["zl"]) / (sz * am)) ** 2))
    bagw = smooth(BAG_REACH[1], BAG_REACH[0], np.minimum(F["du"], F["dl"]))
    front = smooth(F["yc"] + 3.0, F["yc"] + 1.5, P[:, 1])
    return np.where(F["bag"], g * bagw, g * front) * F["soft"]


def pucker(P, F, funnel):
    """the lips pushed forward and the corners drawn in (pucker: closed; funnel: less drawn in, the lips parted
    and turned out)"""
    k = FUNNEL if funnel else PUCKER
    g, lw = mouth_area(P, F, 1.3, 0.9), lipw(F, 0.1, 0.6)
    D = np.stack([-k[0] * P[:, 0] * g, -k[1] * F["am"] * g * (0.35 + 0.65 * lw),
                  -k[2] * (P[:, 2] - F["zc"]) * lw * g], 1)
    if funnel:
        D += FUNNEL[3] * (upper_up(P, F) + lower_down(P, F))
    return D


def mouth_shift(P, F, side):
    g = mouth_area(P, F, 1.6, 1.1)
    return np.stack([side * MOUTH_SHIFT[0] * F["am"] * g, MOUTH_SHIFT[1] * F["am"] * g, 0 * g], 1)


def roll(P, F, upper):
    """the lip rolled in over the teeth: its edge back (and in, towards the other lip's side away), the skin
    beyond the red of the lip towards the edge"""
    am, h = F["am"], 0.3 + 0.7 * F["h"]
    d, other = (F["du"], F["dl"]) if upper else (F["dl"], F["du"])
    mine = (d < other) | ((d == other) & upper)
    s = 1 if upper else -1                                  # the edge goes up (upper lip) / down (lower lip)
    edge = np.where(F["bag"], smooth(BAG_REACH[1], BAG_REACH[0], d), smooth(ROLL[3] * am, 0.15 * am, d))
    beyond = smooth(0.25 * am, 0.5 * am, d) * smooth(0.95 * am, 0.55 * am, d) * ~F["bag"]
    w = mine * F["soft"] * h
    return np.stack([0 * w, ROLL[0] * am * edge * w, (s * ROLL[1] * edge - s * ROLL[2] * beyond) * am * w], 1)


def shrug(P, F, upper):
    """shrugUpper: the upper lip up and out; shrugLower: the lower lip and the chin pushed up (and out), the upper
    lip carried along at the cut"""
    am, h = F["am"], 0.4 + 0.6 * F["h"]
    du, dl, soft = F["du"], F["dl"], F["soft"] & ~F["bag"]
    if upper:
        w = smooth(0.8 * am, 0.1 * am, du) * (du < dl) * soft * (0.3 + 0.7 * F["h"])
        return np.stack([0 * w, -SHRUG_UP[0] * am * w, SHRUG_UP[1] * am * w], 1)
    w = np.where(dl <= du, smooth(1.5 * am, 0.2 * am, dl), smooth(0.35 * am, 0.0, du)) * soft * h
    return np.stack([0 * w, -SHRUG_LO[0] * am * w, SHRUG_LO[1] * am * w], 1)


def press(P, F, side):
    """the lips pressed together and thinned: their red squeezed towards the cut (which stays), a little back"""
    g = smooth(0.6 * F["am"], 0.25 * F["am"], np.minimum(F["du"], F["dl"])) * F["soft"] * ~F["bag"]
    g *= side_mask(P, F, side)
    return np.stack([0 * g, PRESS[1] * F["am"] * g, -PRESS[0] * (P[:, 2] - F["zc"]) * g], 1)


# ------------------------------------------------------------------ jaw: forward, left, right; tongue
def jaw_shift(P, piv, w, move, open_deg):
    """the lower jaw (jawOpen's weights) moved by move (cm) and opened a little (the lower teeth clear the upper)"""
    return rot_x(P, piv, math.radians(open_deg) * w) - P + w[:, None] * np.array(move)


def tongue_out(P, me, F, Dj, piv):
    """the tongue stretched forward out of the mouth (meant with jawOpen; on its own it goes through the closed teeth
    and lips): laid out in the jaw's frame, the front lifted as a block till its underside clears the lower incisors
    and the lower lip (where jawOpen puts them) where it passes over them, then turned with the open jaw"""
    mouth = attr(me, "mouth")
    T = mouth == 4
    y0, y1 = P[T, 1].max(), P[T, 1].min()
    s = np.clip((y0 - P[:, 1]) / (y0 - y1), 0, 1) * T
    D = np.stack([-TONGUE[2] * P[:, 0] * s, -TONGUE[0] * s ** 1.5, 0 * s], 1)
    inc = (mouth == 3) & (np.abs(P[:, 0]) < TONGUE_TEETH[0])          # the lower incisors
    y_back = P[inc, 1].max()
    Q = P + Dj                                                        # the lower lip with the jaw open, in the
    Q[:, 1] += JAW_SLIDE                                              # jaw's frame
    Q = rot_x(Q, piv, -math.radians(JAW_DEG))
    lip = (F["dl"] <= F["du"]) & (np.minimum(F["du"], F["dl"]) < 0.6 * F["am"]) & (np.abs(P[:, 0]) < TONGUE_TEETH[0])
    lip &= np.isin(mouth, (0, 1, 6))
    z_edge = max(P[inc, 2].max(), Q[lip, 2].max())
    yf = P[:, 1] + D[:, 1]
    over = smooth(y_back + TONGUE_TEETH[2], y_back, yf) * T           # ends in front of the incisors' back
    lift = z_edge + TONGUE[1] - P[T & (yf < y_back + TONGUE_TEETH[2]), 2].min()
    D[:, 2] = lift * over
    L = np.zeros_like(D)                                              # CCGP_tongueLift: the lift alone (the guard
    L[:, 2] = D[:, 2]                                                 # node's first stage: up behind the teeth)
    turn = math.radians(JAW_DEG)
    return rot_x(D, np.zeros(3), turn), rot_x(L, np.zeros(3), turn)


def face_marks(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    return HEAD.head_model(sex, lm)["face"]


def untangle(me, P, D, mask=None, E=None, mats=(0, 1, 2, 6)):
    """halve the move of vertices on crossing faces (skin, eyeballs, mouth; not the cards; pairs crossing at P, the
    lid rims tucked into the balls, left out) until none cross; mask: only these vertices damped; E (edges): their
    move averaged with their neighbours' instead (large moves: halving them would leave them behind) -> the number of
    vertices damped; D a list: keys used together, their sum untangled, each key's move damped alike"""
    Ds = D if isinstance(D, list) else [D]
    F = [list(p.vertices) for p in me.polygons if p.material_index in mats]

    def pairs(Q):
        t = BVHTree.FromPolygons([tuple(q) for q in Q], F)
        return {(a, b) for a, b in t.overlap(t) if a < b and not set(F[a]) & set(F[b])}
    rest = pairs(P)
    damped = set()
    for _ in range(UNTANGLE):
        hit = set()
        for a, b in pairs(P + sum(Ds)) - rest:
            hit |= set(F[a]) | set(F[b])
        hit = [i for i in hit if max(np.abs(d[i]).max() for d in Ds) > 0 and (mask is None or mask[i])]
        if not hit:
            break
        if E is None:
            for d in Ds:
                d[hit] *= 0.5
        else:
            S, N = D.copy(), np.ones(len(D))
            np.add.at(S, E[:, 0], D[E[:, 1]])
            np.add.at(S, E[:, 1], D[E[:, 0]])
            np.add.at(N, E[:, 0], 1)
            np.add.at(N, E[:, 1], 1)
            D[hit] = S[hit] / N[hit, None]
        damped |= set(hit)
    return len(damped)


def bag_follow(P, D, F, skin):
    """the bag's sides (behind its front) moved as the nearest skin, fading out with the distance from it (BAG_FOLLOW:
    1 within, 0 beyond, cm): the cheek drawn in or out carries the inside of the cheek along"""
    side = np.nonzero(F["bag"])[0]
    sk = np.nonzero(skin & F["soft"])[0]
    dist = np.linalg.norm(P[side][:, None] - P[sk][None], axis=2)
    near = sk[dist.argmin(1)]
    f = smooth(BAG_FOLLOW[1], BAG_FOLLOW[0], dist.min(1))
    D[side] = D[side] * (1 - f[:, None]) + D[near] * f[:, None]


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
    face = face_marks(sex)
    eye, lash, brow, hair, mouth = (attr(me, a) for a in ("eye", "lash", "brow", "hair", "mouth"))
    skin = (eye == 0) & (lash == 0) & (brow == 0) & (hair == 0) & (mouth == 0)
    normals = np.zeros(len(P) * 3)
    me.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3)
    Ls = {}
    for name, side in (("Left", 1), ("Right", -1)):
        L = Ls[side] = lid_frame(P, me, E, side)
        out["eyeBlink" + name] = lids(P, L, L["a_up"], L["a_lo"])
        for where in ("Down", "In", "Out", "Up"):
            out["eyeLook%s%s" % (where, name)] = eye_look(P, L, side, where)
        out["eyeSquint" + name] = eye_squint(P, me, L, side, face, skin)
        out["eyeWide" + name] = eye_wide(P, L)
        out["cheekSquint" + name] = cheek_squint(P, me, L, side, face, skin)
        out["noseSneer" + name] = nose_sneer(P, face, side, skin)
    out.update(brows(P, me, Ls, (eye == 0) & (lash == 0) & (mouth == 0)))
    F = lip_frame(P, me, E)
    out["jawOpen"], piv, w = jaw(P, me, E, sex, F)
    out["jawForward"] = jaw_shift(P, piv, w, (0, -JAW_FWD[0], 0), JAW_FWD[1])
    out["jawLeft"] = jaw_shift(P, piv, w, (JAW_SIDE[0], 0, 0), JAW_SIDE[1])
    out["jawRight"] = jaw_shift(P, piv, w, (-JAW_SIDE[0], 0, 0), JAW_SIDE[1])
    out["mouthClose"] = mouth_close(P, F, out["jawOpen"])
    out["mouthFunnel"] = pucker(P, F, True)
    out["mouthPucker"] = pucker(P, F, False)
    for name, side in (("Left", 1), ("Right", -1)):
        out["mouth" + name] = mouth_shift(P, F, side)
        out["mouthSmile" + name] = smile(P, me, side)
        out["mouthFrown" + name] = corner_move(P, me, side, FROWN, FROWN_SIGMA)
        out["mouthDimple" + name] = corner_move(P, me, side, DIMPLE, DIMPLE_SIGMA)
        out["mouthStretch" + name] = corner_move(P, me, side, STRETCH, STRETCH_SIGMA)
        out["mouthPress" + name] = press(P, F, side)
        out["mouthUpperUp" + name] = upper_up(P, F, side)
        out["mouthLowerDown" + name] = lower_down(P, F, side)
    out["mouthRollLower"], out["mouthRollUpper"] = roll(P, F, False), roll(P, F, True)
    out["mouthShrugLower"], out["mouthShrugUpper"] = shrug(P, F, False), shrug(P, F, True)
    out["cheekPuff"] = cheek_puff(P, F, normals, skin)
    out["tongueOut"], out["CCGP_tongueLift"] = tongue_out(P, me, F, out["jawOpen"], piv)
    assert set(out) == set(KEYS + EXTRA), set(KEYS + EXTRA) ^ set(out)
    damped = {}
    for k in BAG_KEYS:                                       # (the bag kept behind the cheeks drawn over it)
        bag_follow(P, out[k], F, skin)
        damped[k + " bag"] = bag_clear(me, P, out[k], F["bag"] & (np.minimum(F["du"], F["dl"]) > BAG_REACH[0]))
    for k, D in out.items():
        if k in JAW_KEYS or k in WITH_JAW:
            continue
        # (local moves: halved where faces cross; the eyeballs turn under the lid rims tucked into them: skin only)
        damped[k] = untangle(me, P, D, mats=(0, 1, 6) if k.startswith("eyeLook") else (0, 1, 2, 6))
    size0 = {k: float(np.linalg.norm(out[k], axis=1).sum()) for ks in TOGETHER for k in ks}
    for _ in range(8):                                       # (then the lips' keys often used together; again, as
        n = 0                                                #  damping one sum can undo another)
        for ks in TOGETHER + tuple((k,) for k in size0):    # (and each on its own again)
            d = untangle(me, P, [out[k] for k in ks])
            damped["+".join(ks)] = damped.get("+".join(ks), 0) + d
            n += d
        if not n:
            break
    damped["kept %"] = {k: round(100 * float(np.linalg.norm(out[k], axis=1).sum()) / v) for k, v in size0.items()}
    lips = np.minimum(F["du"], F["dl"]) < 0.5 * F["am"]
    damped["bag pushed"] = bag_clear(me, P, out["jawOpen"], F["bag"] & (np.abs(P[:, 0]) > F["am"]))
    for k in JAW_KEYS:
        damped[k] = untangle(me, P, out[k], lips, E)          # (the lips only; averaged, not halved)
    damped["mouthClose"] = untangle(me, P + out["jawOpen"], out["mouthClose"], None, E)   # (with the jaw open)
    damped["tongueOut"] = untangle(me, P + out["jawOpen"], out["tongueOut"], mouth == 4, E)
    damped["CCGP_tongueLift"] = untangle(me, P + out["jawOpen"], out["CCGP_tongueLift"], mouth == 4, E)
    print("%s: jaw joint y %.2f z %.2f cm, %d vertices moved by jawOpen (%d fully); max moves %s cm; vertices damped "
          "where faces crossed %s" % (
              sex, piv[1], piv[2], (w > 1e-3).sum(), (w > 0.999).sum(),
              {k: round(float(np.linalg.norm(v, axis=1).max()), 2) for k, v in out.items()}, damped), flush=True)
    return out


def write(ob, P, D):
    """the keys (P + D, cm -> m) after Basis / Body_Sex, older expression keys replaced (the body parameters,
    Body_*, kept)"""
    if not ob.data.shape_keys:
        ob.shape_key_add(name="Basis", from_mix=False)
    for kb in [kb for kb in ob.data.shape_keys.key_blocks if kb.name not in KEEP and not kb.name.startswith("Body_")]:
        ob.shape_key_remove(kb)
    for name in KEYS + EXTRA:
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
    print("%s: %d morph targets %s" % (blend, len(KEYS + EXTRA), ", ".join(KEYS + EXTRA)), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, ob.parent, os.path.join(C.OUTPUT, blend + ".fbx"))
