"""Jaw: the lower edge of the jaw carved to the lines drawn over the head close-ups (jaw_draw.py: front.jaw, side.jaw in
face_landmarks.json), in the three outputs (run after build_lips.py, before build_eyes.py).

  blender -b --factory-startup -P scripts/build_jaw.py

The hull's head sections (build_hull.py) are superellipses as wide as the front photo's silhouette, which runs down
the neck under the jaw: the jaw came out a flat shelf across the chin fading into a slope at the sides, with no edge
over the neck, where the photos show a U rising from the chin to below the ear lobes. This step subdivides the skin
under the chin and over the neck's front once (region, REFINE; one topology in the three files, as profile_fit.py)
and moves vertices:
  1. the target edge: the drawn lines in world space (head.py's photo mapping), the front one's heights matched to
     the side one's (both run from below the ear lobe to under the chin; the close-ups' vertical scales differ),
     paired by height: (x_front(z), y_side(z), z). Seen from a vertical axis AXIS_BACK behind the ear lobe it gives
     a height per angle (0: the chin, ~65 deg: the jaw's angle): the lowest height at which it reaches the angle.
  2. per station (STATION_STEP deg) the skin below that height is carved in, towards the axis, to a cone falling
     inward at UNDER_SLOPE (cm in per cm down) from the skin's radius at the edge height, but not inside the neck
     (an ellipse from the head photos' silhouettes at the vertex's height, at most NECK_BELOW under the menton: the
     neck widens downwards as the model's, so the carve runs out by itself); from 2 cm under the edge it fades
     out over FOOT_FADE all the same. The edge itself (the jaw bone's lower border) is pushed out by RIDGE, off the chin's
     middle; nothing else moves out and nothing above the edge moves.
     Per sex: the female's front line is pulled towards a V (V_SHAPE) and her lower face narrowed towards the
     chin (V_NARROW), a pointier jaw, the chin's tip rounded as drawn (V_ROUND) and cut off flat (V_CUT); the male's
     chin is lowered (CHIN_DROP). Last (RELAX) the skin round the chin's edge is relaxed: a smooth
     silhouette from the front; and (EDGE_RELAX, the male) along the jaw's edge back to its angle (Taubin).
  3. the moves are smoothed over the skin (a Gaussian of SMOOTH_SIGMA in space, the edge rounds a little)
     and fade out from FADE_DEG towards the ear (the ramus above the jaw's angle keeps the photos' silhouettes).
  4. per sex (SIDE_FIT, the female): the profile under the chin and down the neck's front moved onto the side photo's
     silhouette: the centre line's skin projected onto the outline (along rays from SIDE_PIVOT near the under-chin,
     to the nearest outline point down the neck), spread sideways, whatever still stands out of the silhouette
     clipped onto it, the moves smoothed (SIDE_SMOOTH); SIDE_ROUNDS times.
Each sex is fitted to its own lines; base_shared takes the male result as its Basis and the female one in Body_Sex.
Without stored lines for a sex nothing moves.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import profile_fit as PF  # noqa: E402
import jaw_draw as JD  # noqa: E402

AXIS_BACK = 2.0         # cm behind the ear lobe: the vertical axis the stations turn about
STATION_STEP = 2.0      # deg
WEDGE = 4.0             # deg: half-width of a station's vertex wedge
BIN = 0.2               # cm: height bins of a station's profile
OUTER = 0.6             # cm: a bin's outer skin (within this of its outermost vertex)
UNDER_SLOPE = {"male": 6.0, "female": 6.0}  # cm in per cm down under the edge (4: about 14 deg below the
                        # horizontal; the male's steeper in: a more pronounced jaw line from the side)
NECK_BELOW = 1.0        # cm under the menton: the neck's section (photo silhouettes) the carve stops at (the
                        # neck's narrowest, right under the jaw; further down it widens towards the shoulders)
NECK_LOW = 5.0          # cm under the menton: the lowest neck section used (the head close-ups end below)
FOOT_FADE = 3.5         # cm: below the cone's foot the carve fades out over this
NECK_IN = {"male": 0.5, "female": 0.5}  # cm: the carve may go this far inside the neck's section (the male: a
                        # clear step from the jaw's underside to the neck, also near the jaw's angle, where the
                        # jaw stands out of the neck by less than a centimetre)
SMOOTH_SIGMA = {"male": 0.4, "female": 0.4}  # cm: the moves smoothed over the skin by a Gaussian of this width
                        # (the male's less: a crisper turn from the jaw's side to its underside)
SMOOTH_DEG = 4.0        # deg: Gaussian over the stations' edge heights / radii
FADE_DEG = (70.0, 86.0)  # deg: the carve fades out between these angles
RIDGE = 0.25            # cm: the edge (the jaw bone's lower border) pushed out by this, a Gaussian in height ...
RIDGE_SIGMA = 0.5       # cm  ... of this width, centred RIDGE_UP above the edge height
RIDGE_UP = 0.3          # cm
RIDGE_DEG = (12.0, 22.0)  # deg: the ridge fades in between these angles (none on the chin's middle)
STATION_MAX = FADE_DEG[1]
V_SHAPE = {"male": 0.0, "female": 0.7}   # the drawn front line pulled this far towards straight lines from the
                        # jaw's angle (V_ANGLE x its widest) to the chin's bottom: a pointier V, the chin's sides carved
V_ANGLE = 0.9
V_ROUND = 2.0           # cm sideways: the V fades in over this from the chin's middle (a rounded tip, as drawn)
V_CUT = {"male": 0.0, "female": 3.5}  # cm: the chin's tip cut off, a rounded flat bottom about this half-width
                        # (the front line x -> sqrt(x^2 + V_CUT^2), after the V)
V_U = {"male": 2.0, "female": 0.0}  # cm: the chin's bottom rounded into a U this high (the front line kept inside a
                        # quarter ellipse from the bottom up to its width this far up)
V_NARROW = {"male": 0.0, "female": 0.10}  # the lower face narrowed sideways by this fraction at the menton, none
                        # at the lip line (a smooth step between) and fading out over 1.5 cm under the menton
CHIN_DROP = {"male": 1.0, "female": 0.0}  # cm: the chin's bottom moved down by this (fading out round the jaw
CHIN_DEG = 45.0         # deg (Gaussian), up to CHIN_TOP under the lower lip, and back under the chin towards the neck)
CHIN_TOP = (0.8, 0.9)   # cm: full up to this above the menton, none from this below the lower lip's bottom
CHIN_BELOW = 2.5        # cm: ... and full down to 0.5 cm under the menton, none from this far under it
SIDE_FIT = {"male": 0.0, "female": 1.0}  # the profile under the chin and down the neck's front moved this far onto
                        # the side photo's silhouette (after the carve): the centre line's skin projected onto the
                        # photo's outline, the moves spread sideways (SIDE_SIGMA_X) and faded in from SIDE_TOP above
                        # the menton, out over SIDE_LOW under it
SIDE_TOP = 1.0          # cm above the menton: none from here, full at the menton
SIDE_LOW = (7.5, 9.5)   # cm under the menton: full down to the first, none from the second (the collarbones)
SIDE_SIGMA_X = 3.0      # cm: sideways Gaussian of the moves
REFINE = True           # the faces under the chin and over the neck's front subdivided once (all three files)
REFINE_X = 6.0          # cm sideways
REFINE_Z = (2.5, 10.5)  # cm above / under the menton
SIDE_PIVOT = 1.0        # cm above the menton, below the ear lobe: where side_fit's rays start
SIDE_RAY_LOW = 1.5      # cm under the menton: the rays down to here (further down they cross the neck's hollow)
CLIP_TOP = 0.5          # cm above the menton: the clip (side_clip) up to here
SIDE_ROUNDS = 8         # projections (each on the last one's result)
SIDE_SMOOTH = 0.7       # cm: a Gaussian of this width over each round's moves
RELAX = {"male": 8, "female": 8}  # rounds of neighbour averaging round the chin's edge
RELAX_Z = (2.5, 1.5)    # cm above / under the menton (faded over 0.5 cm), out to REFINE_X - 2 sideways
EDGE_RELAX = {"male": 12, "female": 12}  # Taubin rounds (smooth, then inflate: no shrinking) along the jaw's edge
EDGE_RELAX_Z = 1.5      # cm: within this of the edge height (faded over the last half)
EDGE_RELAX_DEG = (15.0, 25.0, 80.0, 90.0)  # deg: faded in between the first two, out between the last two
SIDE_DEEP = 1.5        # cm: centre-line vertices further than this inside the photo's outline are not skin
CHIN_FWD = {"male": 0.0, "female": 0.3}  # cm: last, the chin's front (the skin facing forward) pushed forward by
                        # this, a Gaussian in height (CHIN_FWD_Z) and round the chin (CHIN_FWD_DEG): it bulges as
                        # in the side close-up
CHIN_FWD_Z = (0.5, 0.7)  # cm: centred this far above the menton, of this width
CHIN_FWD_DEG = 30.0     # deg (Gaussian)
CHIN_DIP = {"male": 0.0, "female": 0.2}  # cm: last, the dip between the lower lip and the chin (the side photo's
                        # outline furthest back between the menton and the lower lip) pushed back by this, a Gaussian
                        # in height (CHIN_DIP_SIGMA) and round the chin (CHIN_FWD_DEG): more pronounced, as in the photo
CHIN_DIP_SIGMA = 0.35   # cm
NECK_CORNER = {"male": 0.0, "female": 0.3}  # cm: last, the corner between the under-chin and the neck's front (the
                        # centre line's skin furthest back and up) pulled in (back and up at 45 deg) by this, fading out
                        # over NECK_CORNER_R (and SIDE_SIGMA_X sideways): a tighter curve, the neck steeper below it
NECK_CORNER_R = 1.2     # cm
JAW_STRAIGHT = {"male": 0.0, "female": 0.8}  # last, the jaw's lower edge seen from the front (per column: where the
                        # visible skin faces down most, under the chin's dip) lifted this fraction of the way onto the
                        # straight line from the jaw's angle (the outermost column facing down) to the chin's flat bottom
                        # (JAW_STRAIGHT_CHIN sideways): no bump between them where the steep part turns flat
JAW_STRAIGHT_CHIN = 1.6  # cm sideways
JAW_STRAIGHT_R = 2.0    # cm: the lift fades out over this from the edge (in y, z: over the cheek and back under the jaw)
JAW_STRAIGHT_ROUNDS = 3  # measured and lifted again (each round: what is left)
JAW_RAISE = {"male": 0.0, "female": 0.25}  # cm: the line's angle end raised by this as well (none at the chin's end),
                        # fading out over JAW_RAISE_OUT beyond the angle (the cheek's lower side over it)
JAW_RAISE_OUT = 0.6     # cm sideways
CHEEK_IN = {"male": 0.0, "female": 0.14}  # cm: before the straightening, the cheek's bulge over the jaw's angle (seen
                        # from the front) moved in by this: the outer skin (CHEEK_OUTER of the half-width there), a
                        # Gaussian in height (CHEEK_Z), in front of the ear (none from CHEEK_BACK behind its bottom)
CHEEK_Z = (2.9, 0.6)    # cm: centred this far above the menton, of this width
CHEEK_OUTER = (0.75, 0.95)  # of the half-width at the height: none inside the first, full from the second
CHEEK_BACK = (-0.5, 1.0)  # cm (y) from the ear lobe: full in front of the first, none behind the second
UNDER_EAR = {"male": 0.0, "female": 1.0}  # last, the silhouette (from the front) under the ear lobe onto the front
                        # photo's face edge (this fraction of the way; moved in or out): from UNDER_EAR_LEN under the
                        # lobe's bottom up to it, faded in over UNDER_EAR_FOOT at the bottom; the edge is where the
                        # photo's brightness crosses halfway from the skin to the backdrop (on its right, the model's +x
                        # side: the photo's left is some 0.5 mm wider), smoothed over UNDER_EAR_SMOOTH. The lobe's root (the ear's vertices on the skin's edges, sloping
                        # out to the lobe) is brought onto the edge too (continued up at UNDER_EAR_SLOPE, cm per cm)
UNDER_EAR_LEN = 2.0     # cm
UNDER_EAR_FOOT = 0.3    # cm
UNDER_EAR_SMOOTH = 0.08  # cm
UNDER_EAR_SLOPE = 0.1
UNDER_EAR_FADE = 0.2    # cm
UNDER_EAR_ROOT = 0.45   # cm: the lobe's root (its vertices on the skin's edges) brought onto the vertical up to this
                        # over the lobe's bottom, fading out over UNDER_EAR_FADE above it
UNDER_EAR_ROUNDS = 3
NECK_THICK = {"male": (0.0, 0.0, 0.0), "female": (0.6, 0.0, 0.3)}  # cm: after the fits, the neck moved out
                        # radially from its axis (midway between the centre line's front and back at each height) by
                        # this (side, front, back; blended by the angle round the axis; the front stays on the side
                        # photo): the photos' neck is slender (narrowest circumference ~28 cm, the ANSUR II female mean
                        # 33). Growing from none at NECK_THICK_Z[0] under the menton to full at NECK_THICK_Z[1] (as the
                        # ramp's power: the added width grows faster downwards, the sides stay concave, no bulge in the
                        # middle), faded out over NECK_THICK_FADE below it, within NECK_THICK_R of the axis (the
                        # under-chin and the shoulders further out stay)
NECK_THICK_Z = (0.8, 5.0)   # cm under the menton
NECK_THICK_POW = 1.6
NECK_THICK_FADE = 2.5       # cm
NECK_THICK_R = (6.5, 8.5)   # cm
NECK_SMOOTH = {"male": 0, "female": 3}  # last, rounds of smoothing the neck's front: the side fit above pulls the
                        # centre line in (up to ~1 cm) more than the sides, leaving a bump on each front side under the
                        # jaw. The skin's radius from the vertical axis (AXIS_BACK behind the ear lobe) as a function of
                        # the angle from the front and the height, Gaussian-smoothed (NECK_SMOOTH_SIG: deg, cm), the skin
                        # moved radially onto it: faded in from the centre line (NECK_SMOOTH_DEG, first two: it stays on
                        # the side photo) and out towards the sides (last two), in height from NECK_SMOOTH_Z[0] under
                        # the menton (faded in over NECK_SMOOTH_FADE[0] below it) down to NECK_SMOOTH_Z[1] (faded out
                        # over NECK_SMOOTH_FADE[1])
NECK_SMOOTH_SIG = (3.0, 0.6)
NECK_CONVEX = 0.075     # 1/cm: first, the neck's front made round (the side fit leaves the centre line behind the skin
                        # beside it): the skin beside it at least NECK_CONVEX x^2 behind the centre line's y at its height
                        # (moved back; about the neck's curvature before the fit), over the same heights, faded out
                        # between NECK_CONVEX_DEG (deg from the front; towards the sides the skin is behind it anyway)
NECK_CONVEX_DEG = (60.0, 85.0)
NECK_SMOOTH_DEG = (6.0, 16.0, 45.0, 80.0)
NECK_SMOOTH_Z = (0.8, 4.8)  # cm under the menton (none from the neck's base, where it widens into the chest)
NECK_SMOOTH_FADE = (0.8, 1.2)  # cm
NECK_SMOOTH_R = (6.5, 8.5)  # cm from the axis: full inside the first, none outside the second (the shoulders and the
                        # chest at the neck's base stay)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def target(M, f_px, s_px, v_shape=0.0, v_cut=0.0, v_u=0.0):
    """the drawn lines -> the target edge as a function of height: (z grid, x, y cm, front height scale); v_shape:
    the front line pulled that far towards straight lines from the chin's bottom to the jaw's angle (V_SHAPE)"""
    F = np.array([M["f_w"](c, r) for c, r in f_px])          # (x, z)
    S = np.array([M["s_w"](c, r) for c, r in s_px])          # (y, z)
    zs0, zs1 = S[:, 1].min(), S[:, 1].max()
    zf0, zf1 = F[:, 1].min(), F[:, 1].max()
    F[:, 1] = zs0 + (F[:, 1] - zf0) * (zs1 - zs0) / (zf1 - zf0)
    zg = np.arange(zs0, zs1 + 1e-6, 0.05)

    def env(v, z):          # the outer branch: the largest value at or below each height (monotonic)
        o = np.argsort(z)
        return np.interp(zg, z[o], np.maximum.accumulate(v[o]))
    L, R = F[:, 0] < 0, F[:, 0] > 0
    x = 0.5 * (env(-F[L, 0], F[L, 1]) + env(F[R, 0], F[R, 1])) if L.any() and R.any() else env(np.abs(F[:, 0]), F[:, 1])
    if v_shape > 0:
        i_a = int(np.nonzero(x >= V_ANGLE * x.max())[0][0])  # the jaw's angle
        line = x[i_a] * (zg - zg[0]) / max(zg[i_a] - zg[0], 1e-6)
        low = np.arange(len(zg)) <= i_a
        k = v_shape * smoothstep(x / V_ROUND) if V_ROUND > 0 else v_shape   # the chin's tip keeps the drawn U
        x = np.where(low, x + k * (np.minimum(line, x) - x), x)
    if v_u > 0:             # a rounder chin: inside a quarter ellipse from the bottom to the width v_u up
        t = np.clip((zg - zg[0]) / v_u, 0, 1)
        x = np.minimum(x, np.interp(zg[0] + v_u, zg, x) * np.sqrt(1 - (1 - t) ** 2))
    if v_cut > 0:           # the tip cut off and rounded: a flat bottom this wide, blending into the line above
        x = np.sqrt(x * x + v_cut * v_cut)
    i0 = np.argmin(S[:, 1])
    back = S[:, 0] >= S[i0, 0]                                # behind the chin's bottom: the jaw's branch
    y = env(S[back, 0], S[back, 1])
    return zg, x, y, (zs1 - zs0) / (zf1 - zf0)


def neck(M, y_c, th, z):
    """the neck's radius from the axis at angles th (deg) and heights z (cm): where the ray meets the ellipse of the
    photo silhouettes at that height (at most NECK_BELOW under the menton: higher up the jaw hides the neck; lower
    down it widens towards the shoulders, as the model's)"""
    hm, d = M["hm"], M["d"]
    zz = np.clip(z, d["z_men"] - NECK_LOW, d["z_men"] - NECK_BELOW)   # (the close-ups end lower down)
    hx = np.interp(zz, hm["zs"], hm["hx"])
    yf, yb = np.interp(zz, hm["zs"], hm["yf_raw"]), np.interp(zz, hm["zs"], hm["yb"])
    yc, hy = (yf + yb) / 2, (yb - yf) / 2
    t = np.radians(th)
    s, c, dd = np.sin(t), np.cos(t), y_c - yc
    A = s * s / hx ** 2 + c * c / hy ** 2                    # (r s / hx)^2 + ((dd - r c) / hy)^2 = 1
    B = -2 * dd * c / hy ** 2
    Cq = dd * dd / hy ** 2 - 1
    disc = np.maximum(B * B - 4 * A * Cq, 0)
    return (-B + np.sqrt(disc)) / (2 * A), (float(hx.flat[0]) if np.ndim(hx) else float(hx), float(np.min(yf)))


def side_outline(M, sex, y_max, z0, z1):
    """the side photo's silhouette outline (world y, z cm) between heights z0 .. z1, in front of y_max"""
    import common as C
    m = C.load_mask(sex, "head_side")
    e = m.copy()
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    r, c = np.nonzero(m & ~e)
    y, z = M["s_w"](c.astype(float), r.astype(float))
    k = (z > z0) & (z < z1) & (y < y_max)
    return np.stack([y[k], z[k]], 1), m


def side_fit(bm, sex, M, amount):
    """the under-chin and the neck's front onto the side photo's silhouette (SIDE_FIT); returns the moves (cm)"""
    d, face = M["d"], M["face"]
    zm = d["z_men"]
    P = np.array([v.co for v in bm.verts]) * 100
    y_max = face["ear_bottom"][0]
    O, m = side_outline(M, sex, y_max + 2, zm - SIDE_LOW[1] - 1, zm + SIDE_TOP + 1)
    reg = np.nonzero((P[:, 1] < y_max) & (P[:, 2] < zm + SIDE_TOP) & (P[:, 2] > zm - SIDE_LOW[1]))[0]
    cl = reg[np.abs(P[reg, 0]) < 1e-3]
    # centre-line skin: its nearest outline point, unless deep inside the photo's silhouette
    dd = np.hypot(P[cl, 1][:, None] - O[None, :, 0], P[cl, 2][:, None] - O[None, :, 1])
    j = dd.argmin(1)
    col, row = M["s_px"](P[cl, 1], P[cl, 2])
    ri = np.clip(np.round(row).astype(int), 0, m.shape[0] - 1)
    ci = np.clip(np.round(col).astype(int), 0, m.shape[1] - 1)
    inside = m[ri, ci]
    ok = ~inside | (dd[np.arange(len(cl)), j] < SIDE_DEEP)
    cl, j = cl[ok], j[ok]
    # near the under-chin (above SIDE_RAY_LOW under the menton): projected onto the outline along the ray from a point inside the neck behind the chin (SIDE_PIVOT): the
    # nearest outline point would cut the hollow between the under-chin and the neck's front
    Q = np.array([y_max, zm + SIDE_PIVOT])
    u = P[cl][:, 1:3] - Q
    L = np.linalg.norm(u, axis=1)
    u /= L[:, None]
    t = np.arange(0.0, L.max() + 3.0, 0.02)
    Y, Z = Q[0] + u[:, :1] * t, Q[1] + u[:, 1:] * t
    col, row = M["s_px"](Y, Z)
    ri = np.clip(np.round(row).astype(int), 0, m.shape[0] - 1)
    ci = np.clip(np.round(col).astype(int), 0, m.shape[1] - 1)
    hit = (~m[ri, ci]).argmax(1)                          # the first step out of the silhouette
    tt = t[np.maximum(hit - 1, 0)] + 0.01
    Dc = np.where((P[cl, 2] > zm - SIDE_RAY_LOW)[:, None], Q + u * tt[:, None], O[j]) - P[cl][:, 1:3]
    # spread to the region: the nearest centre-line vertices (in y, z), a sideways Gaussian, the height fades
    D = np.zeros((len(P), 3))
    q = P[reg][:, 1:3]
    dq = np.hypot(q[:, None, 0] - P[cl, 1][None], q[:, None, 1] - P[cl, 2][None])
    g = np.exp(-0.5 * ((dq - dq.min(1, keepdims=True)) / 0.3) ** 2)
    g /= g.sum(1, keepdims=True)
    z = P[reg, 2]
    w = np.exp(-0.5 * (P[reg, 0] / SIDE_SIGMA_X) ** 2) * smoothstep((zm + SIDE_TOP - z) / SIDE_TOP) * \
        smoothstep((z - (zm - SIDE_LOW[1])) / (SIDE_LOW[1] - SIDE_LOW[0])) * (dq.min(1) < 2.5)
    D[reg, 1:3] = amount * (g @ Dc) * w[:, None]
    k = np.argsort(P[cl, 2])[::-1]
    print("%s: side profile onto the photo, %d centre-line vertices, moves up to %.1f mm" % (
        sex, len(cl), np.linalg.norm(Dc, axis=1).max() * 10), flush=True)
    for i in k[::max(len(k) // 12, 1)]:
        print("  z %+.2f y %+.2f: dy %+.2f dz %+.2f" % (P[cl[i], 2] - zm, P[cl[i], 1], Dc[i, 0], Dc[i, 1]), flush=True)
    return D


def side_clip(bm, sex, M):
    """after side_fit: whatever still stands out of the side photo's silhouette there (off the centre line) moved
    onto its outline; returns the moves (cm)"""
    d, face = M["d"], M["face"]
    zm = d["z_men"]
    P = np.array([v.co for v in bm.verts]) * 100
    y_max = face["ear_bottom"][0]
    O, m = side_outline(M, sex, y_max + 2, zm - SIDE_LOW[1] - 1, zm + SIDE_TOP + 1)
    reg = np.nonzero((P[:, 1] < y_max) & (P[:, 2] < zm + CLIP_TOP) & (P[:, 2] > zm - SIDE_LOW[0]) &
                     (np.abs(P[:, 0]) < SIDE_SIGMA_X))[0]
    col, row = M["s_px"](P[reg, 1], P[reg, 2])
    ri = np.clip(np.round(row).astype(int), 0, m.shape[0] - 1)
    ci = np.clip(np.round(col).astype(int), 0, m.shape[1] - 1)
    out = reg[~m[ri, ci]]
    D = np.zeros((len(P), 3))
    if len(out):
        dd = np.hypot(P[out, 1][:, None] - O[None, :, 0], P[out, 2][:, None] - O[None, :, 1])
        D[out, 1:3] = O[dd.argmin(1)] - P[out][:, 1:3]
        print("%s: %d vertices outside the side photo's silhouette clipped onto it, up to %.1f mm" % (
            sex, len(out), np.linalg.norm(D, axis=1).max() * 10), flush=True)
    return D


def gsmooth(D, P, kd, sigma):
    """the moves D smoothed by a Gaussian of sigma (cm) over the vertices in kd (at the positions P), near the moved"""
    moved = np.nonzero(np.abs(D).sum(1) > 1e-6)[0]
    act = sorted({j for i in moved for _, j, _ in kd.find_range(P[i], 3 * sigma)})
    Dn = D.copy()
    for i in act:
        hits = kd.find_range(P[i], 3 * sigma)
        j = np.array([h[1] for h in hits])
        g = np.exp(-0.5 * (np.array([h[2] for h in hits]) / sigma) ** 2)
        Dn[i] = g @ D[j] / g.sum()
    return Dn


def move(bm, D):
    for i in np.nonzero(np.abs(D).sum(1) > 0)[0]:
        v = bm.verts[i]
        v.co.x += D[i, 0] / 100
        v.co.y += D[i, 1] / 100
        v.co.z += D[i, 2] / 100


def fit_sex(bm, sex, prof):
    if prof is None:
        print("%s: no drawn jaw lines, nothing moved" % sex, flush=True)
        return 0.0, 0
    M = prof["M"]
    d, face = M["d"], M["face"]
    bm.verts.ensure_lookup_table()
    P = np.array([v.co for v in bm.verts]) * 100
    y_c = face["ear_bottom"][0] + AXIS_BACK
    zg, xg, yg, kz = target(M, prof["front"], prof["side"], V_SHAPE.get(sex, 0.0), V_CUT.get(sex, 0.0),
                         V_U.get(sex, 0.0))
    th_g = np.maximum.accumulate(np.degrees(np.arctan2(xg, y_c - yg)))
    ths = np.arange(0.0, STATION_MAX + 1e-6, STATION_STEP)
    z_t = np.interp(ths, th_g, zg)
    r_n, nk = neck(M, y_c, ths, np.full(len(ths), d["z_men"] - NECK_BELOW))
    x, y = np.abs(P[:, 0]), P[:, 1]
    ang = np.degrees(np.arctan2(x, y_c - y))
    r = np.hypot(x, y_c - y)
    front = y < y_c
    # the skin's radius at the edge height per station (outer skin of the wedge, within BIN of the height)
    r_t = np.full(len(ths), np.nan)
    for k, th in enumerate(ths):
        w = np.nonzero(front & (np.abs(ang - th) < WEDGE) & (np.abs(P[:, 2] - z_t[k]) < BIN))[0]
        if len(w):
            w = w[r[w] > r[w].max() - OUTER]
            g = np.exp(-((ang[w] - th) / WEDGE) ** 2) + 1e-6
            r_t[k] = (g @ r[w]) / g.sum()
    ok = ~np.isnan(r_t)
    r_t = np.interp(ths, ths[ok], r_t[ok])
    G = np.exp(-0.5 * ((ths[:, None] - ths[None, :]) / SMOOTH_DEG) ** 2)
    G /= G.sum(1, keepdims=True)
    z_t, r_t = G @ z_t, G @ r_t
    fade = 1 - smoothstep((ths - FADE_DEG[0]) / (FADE_DEG[1] - FADE_DEG[0]))
    print("%s: target edge %.2f .. %.2f cm (front heights x %.2f); neck %.2f cm under the menton: half-width %.2f, "
          "front y %.2f" % (sex, zg[0], zg[-1], kz, NECK_BELOW, nk[0], nk[1]), flush=True)
    for k in range(0, len(ths), 5):
        print("  %4.0f deg: edge z %.2f, skin r %.2f, neck r %.2f" % (ths[k], z_t[k], r_t[k], r_n[k]), flush=True)
    # the carve per vertex (radial, inward only)
    sel = front & (ang <= STATION_MAX)
    idx = np.nonzero(sel)[0]
    a = ang[idx]
    zt, rt, fd = (np.interp(a, ths, v) for v in (z_t, r_t, fade))
    z = P[idx, 2]
    rn = neck(M, y_c, a, z)[0]                                # the neck at the vertex's own height
    depth = zt - z                                            # cm below the edge
    cone = np.maximum(rt - UNDER_SLOPE[sex] * np.maximum(depth, 0), rn - NECK_IN[sex])
    w = 1 - smoothstep((depth - 2.0) / FOOT_FADE)              # a safety fade far down the neck
    dr = np.where(depth > 0, np.minimum(cone - r[idx], 0) * w * fd, 0.0)
    dr = dr + RIDGE * np.exp(-0.5 * ((depth + RIDGE_UP) / RIDGE_SIGMA) ** 2) * fd * \
        smoothstep((a - RIDGE_DEG[0]) / (RIDGE_DEG[1] - RIDGE_DEG[0]))
    D = np.zeros((len(P), 3))
    ux = np.sign(P[idx, 0]) * np.sin(np.radians(a))
    uy = -np.cos(np.radians(a))
    D[idx, 0] = dr * ux
    D[idx, 1] = dr * uy
    # the chin's bottom lowered: round the chin (CHIN_DEG), up to CHIN_TOP, fading back under the chin to the neck
    drop = CHIN_DROP.get(sex, 0.0)
    Dd = np.zeros((len(P), 3))
    if drop > 0:
        r_chin, r_thr = float(r_t[0]), float(neck(M, y_c, 0.0, d["z_men"] - NECK_BELOW)[0])
        up = 1 - smoothstep((z - (d["z_men"] + CHIN_TOP[0])) /
                            max(face["lip_bottom"] - CHIN_TOP[1] - d["z_men"] - CHIN_TOP[0], 0.1))
        up = up * smoothstep((z - (d["z_men"] - CHIN_BELOW)) / (CHIN_BELOW - 0.5))   # nothing far below the chin
        back_ = smoothstep((r[idx] - r_thr) / max(r_chin - r_thr, 0.1))
        D[idx, 2] -= drop * np.exp(-0.5 * (a / CHIN_DEG) ** 2) * up * back_
        Dd[idx, 2] = drop * np.exp(-0.5 * (a / CHIN_DEG) ** 2) * up * back_
    # a pointier V: the lower face narrowed towards the chin (after the carve, on the carved positions)
    nar = V_NARROW.get(sex, 0.0)
    if nar > 0:
        z_l = face["lip_line"]
        t = smoothstep((z_l - z) / (z_l - d["z_men"])) * smoothstep((z - (d["z_men"] - 1.5)) / 1.5) * fd
        xc = P[idx, 0] + D[idx, 0]
        D[idx, 0] -= nar * t * xc
    # smooth the moves over the skin near the carved vertices: a Gaussian of SMOOTH_SIGMA in space (the same reach
    # where the mesh is subdivided (region) and where it is not)
    from mathutils import kdtree
    skin = PF.skin_mask(bm)
    kd = kdtree.KDTree(len(P))
    for i in np.nonzero(skin)[0]:
        kd.insert(P[i], int(i))
    kd.balance()
    D = gsmooth(D, P, kd, SMOOTH_SIGMA[sex])
    if drop > 0:      # the drop kept per vertex (point attribute "chin_drop", cm): the textures sample the side close-up
        Dd = gsmooth(Dd, P, kd, SMOOTH_SIGMA[sex])           # (photographed before it) at the undropped height
        lay = bm.verts.layers.float.get("chin_drop") or bm.verts.layers.float.new("chin_drop")
        for v in bm.verts:
            v[lay] = float(Dd[v.index, 2])
    D[np.abs(P[:, 0]) < 1e-3, 0] = 0.0                        # the centre line stays on it
    move(bm, D)
    # the side profile onto the photo (on the carved, smoothed positions): projected and clipped, the moves smoothed
    # (SIDE_SMOOTH), SIDE_ROUNDS times (each on the last one's result)
    amt = SIDE_FIT.get(sex, 0.0)
    for _ in range(SIDE_ROUNDS if amt > 0 else 0):
        D2 = side_fit(bm, sex, M, amt)
        move(bm, D2)
        D3 = side_clip(bm, sex, M)
        move(bm, -D2)
        D2 = gsmooth(D2 + D3, P, kd, SIDE_SMOOTH)
        D2[:, 0] = 0.0
        move(bm, D2)
        D = D + D2
    # the chin's edge relaxed (RELAX): neighbour averaging over the skin round the edge, a smoother silhouette from
    # the front (no notches where the fold crosses the faces) and the flat subdivision's facets rounded off
    n_rel = RELAX.get(sex, 0)
    if n_rel:
        zm = d["z_men"]
        wr = skin & (P[:, 1] < face["ear_bottom"][0])
        wr = wr * (1 - smoothstep((np.abs(P[:, 0]) - (REFINE_X - 2.0)) / 1.5)) * \
            smoothstep((P[:, 2] - (zm - RELAX_Z[1])) / 0.5) * smoothstep((zm + RELAX_Z[0] - P[:, 2]) / 0.5)
        E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
        E = E[skin[E[:, 0]] & skin[E[:, 1]]]
        deg = np.bincount(E.ravel(), minlength=len(P)).astype(float)
        cl = np.abs(P[:, 0]) < 1e-3
        Q0 = np.array([v.co for v in bm.verts]) * 100
        Q = Q0.copy()
        for _ in range(n_rel):
            S = np.zeros_like(Q)
            np.add.at(S, E[:, 0], Q[E[:, 1]])
            np.add.at(S, E[:, 1], Q[E[:, 0]])
            L = np.where(deg[:, None] > 0, S / np.maximum(deg, 1)[:, None] - Q, 0.0)
            L[cl, 0] = 0.0
            Q = Q + 0.5 * wr[:, None] * L
        D4 = Q - Q0
        move(bm, D4)
    # the jaw's edge relaxed back to its angle (EDGE_RELAX): the coarser faces there left it uneven; Taubin smoothing
    # (lambda / mu) evens it out without rounding the edge off
    n_er = EDGE_RELAX.get(sex, 0)
    if n_er:
        a_ = EDGE_RELAX_DEG
        we = skin & front & (np.abs(P[:, 2] - np.interp(ang, ths, z_t)) < EDGE_RELAX_Z)
        we = we * (1 - smoothstep((np.abs(P[:, 2] - np.interp(ang, ths, z_t)) - EDGE_RELAX_Z / 2) / (EDGE_RELAX_Z / 2)))
        we = we * smoothstep((ang - a_[0]) / (a_[1] - a_[0])) * (1 - smoothstep((ang - a_[2]) / (a_[3] - a_[2])))
        E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
        E = E[skin[E[:, 0]] & skin[E[:, 1]]]
        deg = np.bincount(E.ravel(), minlength=len(P)).astype(float)
        Q0 = np.array([v.co for v in bm.verts]) * 100
        Q = Q0.copy()
        for _ in range(n_er):
            for f in (0.5, -0.53):
                S = np.zeros_like(Q)
                np.add.at(S, E[:, 0], Q[E[:, 1]])
                np.add.at(S, E[:, 1], Q[E[:, 0]])
                L = np.where(deg[:, None] > 0, S / np.maximum(deg, 1)[:, None] - Q, 0.0)
                Q = Q + f * we[:, None] * L
        D5 = Q - Q0
        move(bm, D5)
        print("%s: jaw edge relaxed (%d Taubin rounds, %d verts), up to %.1f mm" % (
            sex, n_er, int((we > 0).sum()), np.linalg.norm(D5, axis=1).max() * 10), flush=True)
        D = D + D4
        print("%s: chin edge relaxed (%d rounds), up to %.1f mm" % (
            sex, n_rel, np.linalg.norm(D4, axis=1).max() * 10), flush=True)
    # the chin's front pushed forward (CHIN_FWD), the under-chin's corner with the neck tightened (NECK_CORNER)
    fwd, cor, dip = CHIN_FWD.get(sex, 0.0), NECK_CORNER.get(sex, 0.0), CHIN_DIP.get(sex, 0.0)
    if fwd > 0 or cor > 0 or dip > 0:
        zm = d["z_men"]
        bm.normal_update()
        Q0 = np.array([v.co for v in bm.verts]) * 100
        Nv = np.array([v.normal for v in bm.verts])
        D6 = np.zeros((len(P), 3))
        if fwd > 0:
            w6 = (skin & front & (Q0[:, 2] < face["lip_bottom"])) * np.clip((-Nv[:, 1] - 0.3) / 0.5, 0, 1) * \
                np.exp(-0.5 * ((Q0[:, 2] - zm - CHIN_FWD_Z[0]) / CHIN_FWD_Z[1]) ** 2) * \
                np.exp(-0.5 * (ang / CHIN_FWD_DEG) ** 2)
            D6[:, 1] -= fwd * w6
        if dip > 0:
            O_, _ = side_outline(M, sex, face["ear_bottom"][0] - 4.0, zm + 0.5, face["lip_bottom"])
            zb = np.arange(zm + 0.5, face["lip_bottom"], 0.1)
            yb = np.array([O_[np.abs(O_[:, 1] - z_) < 0.05, 0].min(initial=np.inf) for z_ in zb])
            i_f = int(np.argmin(np.where(zb < zm + 1.8, yb, np.inf)))  # the chin's most forward point
            yu = np.where(np.isfinite(yb), yb, -np.inf)[i_f:]
            z_s = float(zb[i_f + np.argmax(yu)])               # the photo's dip above it: its outline furthest back
            w8 = (skin & front) * np.clip((-Nv[:, 1] - 0.3) / 0.5, 0, 1) * \
                np.exp(-0.5 * ((Q0[:, 2] - z_s) / CHIN_DIP_SIGMA) ** 2) * np.exp(-0.5 * (ang / CHIN_FWD_DEG) ** 2)
            D6[:, 1] += dip * w8
            print("%s: the dip under the lower lip at z %+.2f from the menton (lower lip %+.2f) pushed in %.1f mm" % (
                sex, z_s - zm, face["lip_bottom"] - zm, dip * 10), flush=True)
        if cor > 0:
            pv = np.array([face["ear_bottom"][0], zm + SIDE_PIVOT])
            c_ = np.nonzero(skin & (np.abs(Q0[:, 0]) < 1e-3) & (Q0[:, 1] < pv[0]) & (Q0[:, 2] < zm + 0.5) &
                            (Q0[:, 2] > zm - SIDE_LOW[0]))[0]
            c_ = c_[np.argmax(Q0[c_, 1] + Q0[c_, 2])]           # the profile's furthest back and up: the corner
            C_ = Q0[c_, 1:3]
            u_ = np.array([1.0, 1.0]) / np.sqrt(2.0)             # (in, along the corner's bisector)
            dc = np.hypot(Q0[:, 1] - C_[0], Q0[:, 2] - C_[1])
            w7 = skin * (1 - smoothstep(dc / NECK_CORNER_R)) * np.exp(-0.5 * (Q0[:, 0] / SIDE_SIGMA_X) ** 2)
            D6[:, 1:3] += cor * w7[:, None] * u_
            print("%s: neck corner at z %+.2f y %+.2f (from the menton / cm) pulled in %.1f mm" % (
                sex, C_[1] - zm, C_[0], cor * 10), flush=True)
        kd6 = kdtree.KDTree(len(P))                           # (on the moved positions)
        for i in np.nonzero(skin)[0]:
            kd6.insert(Q0[i], int(i))
        kd6.balance()
        D6 = gsmooth(D6, Q0, kd6, SMOOTH_SIGMA[sex])
        D6[np.abs(P[:, 0]) < 1e-3, 0] = 0.0
        move(bm, D6)
        D = D + D6
        print("%s: chin forward %.1f mm, dip %.1f mm, neck corner %.1f mm (%d verts)" % (
            sex, fwd * 10, dip * 10, cor * 10, int((np.abs(D6).sum(1) > 1e-4).sum())), flush=True)
    # the jaw's lower edge from the front straightened (JAW_STRAIGHT): lifted towards the line from its angle to the chin
    ci = CHEEK_IN.get(sex, 0.0)
    if ci > 0:
        from mathutils import kdtree
        zm = d["z_men"]
        Q0 = np.array([v.co for v in bm.verts]) * 100
        ye_ = face["ear_bottom"][0]
        fr = skin & (Q0[:, 1] < ye_ + CHEEK_BACK[1]) & (Q0[:, 2] > zm) & (Q0[:, 2] < zm + 6)
        zb9 = np.arange(zm, zm + 6.01, 0.2)
        wz = np.array([np.abs(Q0[fr & (np.abs(Q0[:, 2] - z_) < 0.15), 0]).max(initial=0.1) for z_ in zb9])
        rel = np.abs(Q0[:, 0]) / np.maximum(np.interp(Q0[:, 2], zb9, wz), 0.1)
        wc = fr * smoothstep((rel - CHEEK_OUTER[0]) / (CHEEK_OUTER[1] - CHEEK_OUTER[0])) * \
            np.exp(-0.5 * ((Q0[:, 2] - zm - CHEEK_Z[0]) / CHEEK_Z[1]) ** 2) * \
            (1 - smoothstep((Q0[:, 1] - ye_ - CHEEK_BACK[0]) / (CHEEK_BACK[1] - CHEEK_BACK[0])))
        Dc = np.zeros((len(P), 3))
        Dc[:, 0] = -np.sign(Q0[:, 0]) * ci * wc
        kdc = kdtree.KDTree(len(P))
        for i in np.nonzero(skin)[0]:
            kdc.insert(Q0[i], int(i))
        kdc.balance()
        Dc = gsmooth(Dc, Q0, kdc, SMOOTH_SIGMA[sex])
        move(bm, Dc)
        D = D + Dc
        zz9 = np.arange(zm + 1.5, zm + 4.6, 0.5)
        Q1 = Q0 + Dc
        print("%s: cheek in %.1f mm at z %+.1f from the menton; half-width before / after / front photo %s" % (
            sex, ci * 10, CHEEK_Z[0], " ".join("%+.1f:%.2f/%.2f/%.2f" % (
                z_ - zm, np.abs(Q0[fr & (np.abs(Q0[:, 2] - z_) < 0.15), 0]).max(initial=0),
                np.abs(Q1[fr & (np.abs(Q1[:, 2] - z_) < 0.15), 0]).max(initial=0),
                float(np.interp(z_, M["hm"]["zs"], M["hm"]["hx"]))) for z_ in zz9)), flush=True)
    js = JAW_STRAIGHT.get(sex, 0.0)
    if js > 0:
        from mathutils.bvhtree import BVHTree
        from mathutils import Vector
        zm = d["z_men"]
        xs = np.arange(0.2, 6.0, 0.1)
        zs = np.arange(zm + 1.8, zm - 2.0, -0.02)

        def edge():
            bm.normal_update()
            bvh = BVHTree.FromBMesh(bm)
            e, ye, nz = (np.full(len(xs), np.nan) for _ in range(3))
            for k, x_ in enumerate(xs):
                best = (0.0, np.nan, np.nan)
                for z_ in zs:                                   # (the right side: the mesh is symmetric)
                    loc, n_, _, _ = bvh.ray_cast(Vector((-x_ / 100, -1.0, z_ / 100)), Vector((0, 1, 0)))
                    if loc is not None and n_.z < best[0] - 1e-9:
                        best = (n_.z, z_, loc.y * 100)
                nz[k], e[k], ye[k] = best
            return e, ye, nz
        e0, ye0, nz0 = edge()
        ok_ = nz0 < -0.5
        k_a = int(np.nonzero(ok_ & (np.cumsum(~ok_) == 0))[0].max())   # the angle: the outermost column facing down
        xa, za = xs[k_a], e0[k_a]
        zb_ = float(np.interp(JAW_STRAIGHT_CHIN, xs, e0))
        line = zb_ + (za - zb_) * (xs - JAW_STRAIGHT_CHIN) / (xa - JAW_STRAIGHT_CHIN)
        raise_ = JAW_RAISE.get(sex, 0.0)
        fr_ = np.clip((xs - JAW_STRAIGHT_CHIN) / (xa - JAW_STRAIGHT_CHIN), 0, 1) * \
            (1 - smoothstep((xs - xa) / JAW_RAISE_OUT))
        e0f, ye0f = e0.copy(), ye0.copy()                    # (beyond the angle: its edge height, for the raise)
        e0f[k_a + 1:], ye0f[k_a + 1:] = e0[k_a], ye0[k_a]
        inside = (xs > JAW_STRAIGHT_CHIN) & (xs < xa + (JAW_RAISE_OUT if raise_ > 0 else 0))
        tgt = np.where(inside, e0f + np.where(xs < xa, js * np.maximum(line - e0, 0), 0) + raise_ * fr_, e0f)
        line = line + raise_ * fr_
        kd9 = None
        D9t = np.zeros((len(P), 3))
        for rnd in range(JAW_STRAIGHT_ROUNDS):
            e_, ye_, _ = edge() if rnd else (e0f, ye0f, nz0)
            lift = np.where(inside, np.maximum(np.nan_to_num(tgt - e_), 0), 0.0)
            Q0 = np.array([v.co for v in bm.verts]) * 100
            ax = np.abs(Q0[:, 0])
            L_ = np.interp(ax, xs, lift, left=0, right=0)
            dz = Q0[:, 2] - np.interp(ax, xs, np.nan_to_num(e_, nan=zm))
            dy = Q0[:, 1] - np.interp(ax, xs, np.nan_to_num(ye_, nan=0.0))
            w9 = skin * (1 - smoothstep(np.hypot(np.maximum(dy, 0), dz) / JAW_STRAIGHT_R)) * (dy > -JAW_STRAIGHT_R)
            D9 = np.zeros((len(P), 3))
            D9[:, 2] = L_ * w9
            kd9 = kdtree.KDTree(len(P))
            for i in np.nonzero(skin)[0]:
                kd9.insert(Q0[i], int(i))
            kd9.balance()
            D9 = gsmooth(D9, Q0, kd9, SMOOTH_SIGMA[sex])
            move(bm, D9)
            D9t = D9t + D9
            print("%s: jaw edge round %d: lift up to %.1f mm" % (sex, rnd + 1, lift.max() * 10), flush=True)
        e1 = edge()[0]
        print("%s: jaw edge from the front straightened (%.0f%%), angle |x| %.1f z %+.2f, chin |x| %.1f z %+.2f; edge z "
              "(from the menton) before / line / after: %s" % (sex, js * 100, xa, za - zm, JAW_STRAIGHT_CHIN, zb_ - zm,
              " ".join("%.1f:%+.2f/%+.2f/%+.2f" % (xs[k], e0[k] - zm, line[k] - zm, e1[k] - zm)
                       for k in range(0, len(xs), 4) if xs[k] <= xa + 0.2)), flush=True)
        D = D + D9t
    ue = UNDER_EAR.get(sex, 0.0)
    if ue > 0:
        from mathutils import kdtree
        ear_l = bm.verts.layers.int.get("ear")
        ear = np.array([v[ear_l] > 0 for v in bm.verts]) if ear_l is not None else np.zeros(len(P), bool)
        Q0 = np.array([v.co for v in bm.verts]) * 100
        sk = skin & ~ear
        ye_ = face["ear_bottom"][0]
        lobe = ear & (Q0[:, 1] < ye_ + 2.0)
        z_t = float(Q0[ear, 2].min())                           # the lobe's bottom
        z_b = z_t - UNDER_EAR_LEN
        zg = np.arange(z_b - 0.5, z_t + UNDER_EAR_FADE + 0.01, 0.025)

        bm.edges.ensure_lookup_table()
        E_ = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
        E_ = E_[skin[E_[:, 0]] & skin[E_[:, 1]] & (sk[E_[:, 0]] | sk[E_[:, 1]])]  # (with the lobe's root)
        root = np.zeros(len(P), bool)
        root[E_[ear[E_]]] = True
        root &= lobe & (Q0[:, 2] < z_t + UNDER_EAR_ROOT + UNDER_EAR_FADE)

        def width(Q):                                           # the skin's edges crossing each height: outermost |x|
                                                                # (under the lobe: with its root's edges)
            za_, zb2 = Q[E_[:, 0], 2], Q[E_[:, 1], 2]
            xa_, xb_ = np.abs(Q[E_[:, 0], 0]), np.abs(Q[E_[:, 1], 0])
            w = np.full(len(zg), -1.0)
            for k, z_ in enumerate(zg):
                c = (np.minimum(za_, zb2) <= z_) & (np.maximum(za_, zb2) > z_)
                if c.any():
                    t9 = (z_ - za_[c]) / (zb2[c] - za_[c])
                    w[k] = (xa_[c] + t9 * (xb_[c] - xa_[c])).max()
            ok = w > 0
            return np.interp(zg, zg[ok], w[ok])
        w0 = width(Q0)
        import common as C
        import imgutil as iu
        br9 = iu.load_rgb(os.path.join(C.REF, sex, "head_front.png")).mean(2)
        cx9 = M["f_px"](0.0, z_t)[0]
        pe = np.full(len(zg), np.nan)
        for k, z_ in enumerate(zg):                             # the photo's face edge
            ri = int(round(M["f_px"](0.0, z_)[1]))
            row = br9[ri - 1:ri + 2].mean(0)
            hw2 = []
            for sg in (1,):                                     # (the model's +x side: the photo's right)
                xs9 = np.arange(w0[k] - 0.5, w0[k] + 0.5, 0.2 * M["sf"])
                v9 = np.interp(cx9 + sg * xs9 / M["sf"], np.arange(len(row)), row)
                mid = 0.5 * (v9[:5].mean() + v9[-5:].mean())
                c9 = np.nonzero((v9[:-1] >= mid) & (v9[1:] < mid))[0]
                if len(c9):
                    j = c9[np.argmin(np.abs(xs9[c9] - w0[k]))]
                    hw2.append(xs9[j] + (v9[j] - mid) / (v9[j] - v9[j + 1]) * (xs9[j + 1] - xs9[j]))
            if hw2:
                pe[k] = np.mean(hw2)
        okp = ~np.isnan(pe)
        pe = np.interp(zg, zg[okp], pe[okp])
        G9 = np.exp(-0.5 * ((zg[:, None] - zg[None, :]) / UNDER_EAR_SMOOTH) ** 2)
        pe = G9 @ pe / G9.sum(1)
        wt = float(np.interp(z_t, zg, pe))
        band = (zg >= z_b) & (zg <= z_t + 0.05)
        fb = smoothstep((zg - z_b) / UNDER_EAR_FOOT)
        tgt = np.where(band, w0 + ue * fb * (pe - w0), w0)
        Due = np.zeros((len(P), 3))
        for rnd in range(UNDER_EAR_ROUNDS):
            Q = Q0 + Due
            w_ = width(Q)
            cut = np.where(band, w_ - tgt, 0.0)
            zq = Q[:, 2]
            amt = np.interp(zq, zg, cut, left=0, right=0)
            rel = np.abs(Q[:, 0]) / np.maximum(np.interp(zq, zg, w_), 0.1)
            wv = sk * smoothstep((rel - 0.85) / 0.12)
            ra = np.maximum(np.abs(Q[:, 0]) - wt - UNDER_EAR_SLOPE * np.maximum(zq - z_t, 0), 0) * \
                (1 - smoothstep((zq - z_t - UNDER_EAR_ROOT) / UNDER_EAR_FADE))
            amt = np.where(root, ra, amt)
            wv = np.where(root, 1.0, wv)
            Dr = np.zeros((len(P), 3))
            Dr[:, 0] = -np.sign(Q[:, 0]) * amt * wv
            kdu = kdtree.KDTree(len(P))
            for i in np.nonzero(skin)[0]:
                kdu.insert(Q[i], int(i))
            kdu.balance()
            Dr = gsmooth(Dr, Q, kdu, 0.12)
            move(bm, Dr)
            Due = Due + Dr
            print("%s: under the ear round %d: in up to %.2f mm, out up to %.2f mm" % (sex, rnd + 1, cut.max() * 10,
                                                                                    -cut.min() * 10), flush=True)
        w1 = width(Q0 + Due)
        print("%s: under the ear lobe (bottom z %.2f, from %.2f): half-width before / photo edge target / after %s" % (
            sex, z_t, z_b, " ".join("%+.2f:%.3f/%.3f/%.3f" % (z_ - z_t, np.interp(z_, zg, w0), np.interp(z_, zg, tgt),
                                                                np.interp(z_, zg, w1))
                                        for z_ in np.arange(z_b - 0.2, z_t + 0.31, 0.2))), flush=True)
        D = D + Due
    nt = NECK_THICK.get(sex, (0.0, 0.0, 0.0))
    if max(nt) > 0:
        zm = d["z_men"]
        Q0 = np.array([v.co for v in bm.verts]) * 100
        ears_ = bm.verts.layers.int.get("ear")
        ok9 = skin & (np.array([v[ears_] == 0 for v in bm.verts]) if ears_ is not None else skin)
        cl = ok9 & (np.abs(Q0[:, 0]) < 0.6) & (Q0[:, 1] > -8) & (Q0[:, 1] < 16)
        zg9 = np.arange(zm - NECK_THICK_Z[1] - NECK_THICK_FADE - 1, zm - NECK_THICK_Z[0] + 1.01,
                        0.25)
        yf9 = np.array([Q0[cl & (np.abs(Q0[:, 2] - z_) < 0.3), 1].min(initial=np.inf) for z_ in zg9])
        yb9 = np.array([Q0[cl & (np.abs(Q0[:, 2] - z_) < 0.3), 1].max(initial=-np.inf) for z_ in zg9])
        okz = np.isfinite(yf9) & np.isfinite(yb9)
        yax = np.interp(Q0[:, 2], zg9[okz], 0.5 * (yf9[okz] + yb9[okz]))
        dx9, dy9 = Q0[:, 0], Q0[:, 1] - yax
        r9 = np.maximum(np.hypot(dx9, dy9), 1e-6)
        c29 = (dy9 / r9) ** 2
        amt9 = nt[0] * (1 - c29) + np.where(dy9 < 0, nt[1], nt[2]) * c29
        zr9 = zm - Q0[:, 2]
        w9 = ok9 * np.clip((zr9 - NECK_THICK_Z[0]) / (NECK_THICK_Z[1] - NECK_THICK_Z[0]), 0, 1) ** NECK_THICK_POW * \
            (1 - smoothstep((zr9 - NECK_THICK_Z[1]) / NECK_THICK_FADE)) * \
            (1 - smoothstep((r9 - NECK_THICK_R[0]) / (NECK_THICK_R[1] - NECK_THICK_R[0])))
        Dt = np.zeros((len(P), 3))
        Dt[:, 0] = amt9 * w9 * dx9 / r9
        Dt[:, 1] = amt9 * w9 * dy9 / r9
        from mathutils import kdtree
        kdt = kdtree.KDTree(len(P))
        for i in np.nonzero(skin)[0]:
            kdt.insert(Q0[i], int(i))
        kdt.balance()
        Dt = gsmooth(Dt, Q0, kdt, SMOOTH_SIGMA[sex])             # (no shear between the neck and the under-chin)
        move(bm, Dt)
        D = D + Dt
        print("%s: neck thickened (side %.1f, front %.1f, back %.1f mm), %d verts" % (
            sex, nt[0] * 10, nt[1] * 10, nt[2] * 10, int((w9 > 0).sum())), flush=True)
    n_ns = NECK_SMOOTH.get(sex, 0)
    if n_ns:
        from mathutils import kdtree
        zm = d["z_men"]
        ears_ = bm.verts.layers.int.get("ear")
        nonear = np.array([v[ears_] == 0 for v in bm.verts]) if ears_ is not None else np.ones(len(P), bool)
        Q0 = np.array([v.co for v in bm.verts]) * 100
        a_ = NECK_SMOOTH_DEG
        sth, szz = NECK_SMOOTH_SIG
        reg = np.nonzero(skin & nonear & (Q0[:, 1] < y_c) & (Q0[:, 2] < zm - NECK_SMOOTH_Z[0] + 0.5) &
                         (Q0[:, 2] > zm - NECK_SMOOTH_Z[1] - NECK_SMOOTH_FADE[1] - 1.0))[0]
        Dn = np.zeros((len(P), 3))
        if NECK_CONVEX > 0:
            Q = Q0[reg]
            cl = np.abs(Q[:, 0]) < 1e-3
            oz = np.argsort(Q[cl, 2])
            y0 = np.interp(Q[:, 2], Q[cl, 2][oz], Q[cl, 1][oz])
            th = np.degrees(np.arctan2(np.abs(Q[:, 0]), y_c - Q[:, 1]))
            zr = zm - Q[:, 2]
            wc = (1 - smoothstep((th - NECK_CONVEX_DEG[0]) / (NECK_CONVEX_DEG[1] - NECK_CONVEX_DEG[0]))) * \
                smoothstep((zr - NECK_SMOOTH_Z[0]) / NECK_SMOOTH_FADE[0]) * \
                (1 - smoothstep((zr - NECK_SMOOTH_Z[1]) / NECK_SMOOTH_FADE[1])) * \
                (1 - smoothstep((np.hypot(Q[:, 0], y_c - Q[:, 1]) - NECK_SMOOTH_R[0]) /
                                (NECK_SMOOTH_R[1] - NECK_SMOOTH_R[0])))
            dyc = np.maximum(y0 + NECK_CONVEX * Q[:, 0] ** 2 - Q[:, 1], 0) * wc
            Dn[reg, 1] += dyc
            k9 = int(np.argmax(dyc))
            print("%s: neck front rounded: back up to %.2f mm (at x %+.1f y %+.1f z %+.1f from the menton)" % (
                sex, dyc.max() * 10, Q[k9, 0], Q[k9, 1], Q[k9, 2] - zm), flush=True)
        for rnd in range(n_ns):
            Q = Q0[reg] + Dn[reg]
            th = np.degrees(np.arctan2(np.abs(Q[:, 0]), y_c - Q[:, 1]))
            rr = np.hypot(Q[:, 0], y_c - Q[:, 1])
            zr = zm - Q[:, 2]
            wn = smoothstep((th - a_[0]) / (a_[1] - a_[0])) * (1 - smoothstep((th - a_[2]) / (a_[3] - a_[2]))) * \
                (1 - smoothstep((rr - NECK_SMOOTH_R[0]) / (NECK_SMOOTH_R[1] - NECK_SMOOTH_R[0]))) * \
                smoothstep((zr - NECK_SMOOTH_Z[0]) / NECK_SMOOTH_FADE[0]) * \
                (1 - smoothstep((zr - NECK_SMOOTH_Z[1]) / NECK_SMOOTH_FADE[1]))
            X = np.stack([th / sth, Q[:, 2] / szz, np.zeros(len(reg))], 1)
            kdn = kdtree.KDTree(len(reg))
            for k in range(len(reg)):
                kdn.insert(X[k], k)
            kdn.balance()
            rs = rr.copy()
            for k in np.nonzero(wn > 0)[0]:
                h = kdn.find_range(X[k], 3.0)
                j = np.array([x[1] for x in h])
                g = np.exp(-0.5 * np.array([x[2] for x in h]) ** 2)
                rs[k] = g @ rr[j] / g.sum()
            dr = (rs - rr) * wn
            t_ = np.radians(th)
            Dn[reg, 0] += dr * np.sin(t_) * np.sign(Q[:, 0])
            Dn[reg, 1] -= dr * np.cos(t_)
            print("%s: neck front round %d: radius in up to %.2f mm, out up to %.2f mm" % (
                sex, rnd + 1, -dr.min() * 10, dr.max() * 10), flush=True)
        move(bm, Dn)
        D = D + Dn
    mv = np.linalg.norm(D, axis=1)
    print("%s: %d vertices moved, up to %.1f mm (carve up to %.1f mm before smoothing)" % (
        sex, int((mv > 1e-4).sum()), mv.max() * 10, -dr.min() * 10), flush=True)
    return float(mv.max() * 10), 0


def region(bm, P, skin, prof):
    """the skin faces under the chin and over the neck's front (on the male positions, one topology): subdivided
    once, the neck's hollow under the chin (SIDE_FIT) is cut with ~1.2 cm rows otherwise"""
    if prof is None or not REFINE:
        return []
    d, face = prof["M"]["d"], prof["M"]["face"]
    zm, y_max = d["z_men"], face["ear_bottom"][0]
    ok = skin & (P[:, 1] < y_max) & (np.abs(P[:, 0]) < REFINE_X) & (P[:, 2] < zm + REFINE_Z[0]) & \
        (P[:, 2] > zm - REFINE_Z[1])
    out = []
    for fc in bm.faces:
        idx = [v.index for v in fc.verts]
        if all(ok[i] for i in idx):
            out.append(tuple(sorted(idx)))
    # split flat (the new vertices on the edges' midpoints): bmesh's smoothing bulges them off the skin
    bm.verts.ensure_lookup_table()
    flat = {tuple(sorted(v.index for v in e.verts)) for f in out for i in f for e in bm.verts[i].link_edges
            if all(ok[v.index] for v in e.verts)}
    print("jaw: %d faces under the chin and over the neck's front to subdivide" % len(out), flush=True)
    return out, flat


def profiles():
    lm = json.load(open(JD.LMK))
    out = {}
    for sex in ("male", "female"):
        f, s = lm[sex]["front"].get(JD.KEY), lm[sex]["side"].get(JD.KEY)
        out[sex] = dict(M=JD.maps(sex), front=f, side=s) if f and s else None
    return out


if __name__ == "__main__":
    PF.run("jaw", region, fit_sex, profiles())
