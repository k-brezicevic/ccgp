"""Jaw: the lower edge of the jaw carved to the lines drawn over the head close-ups (jaw_draw.py: front.jaw, side.jaw in
face_landmarks.json), in the three outputs (run after build_lips.py, before build_eyes.py).

  blender -b --factory-startup -P scripts/build_jaw.py

The hull's head sections (build_hull.py) are superellipses as wide as the front photo's silhouette, which runs down
the neck under the jaw: the jaw came out a flat shelf across the chin fading into a slope at the sides, with no edge
over the neck, where the photos show a U rising from the chin to below the ear lobes. This step moves vertices only
(no new ones; one topology in the three files, as profile_fit.py):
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
     chin (V_NARROW), a pointier jaw; the male's chin is lowered (CHIN_DROP).
  3. the moves are smoothed over the mesh (SMOOTH_ITERS rounds of neighbour averaging, the edge rounds a little)
     and fade out from FADE_DEG towards the ear (the ramus above the jaw's angle keeps the photos' silhouettes).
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
UNDER_SLOPE = 4.0       # cm in per cm down under the edge (about 14 deg below the horizontal)
NECK_BELOW = 1.0        # cm under the menton: the neck's section (photo silhouettes) the carve stops at (the
                        # neck's narrowest, right under the jaw; further down it widens towards the shoulders)
NECK_LOW = 5.0          # cm under the menton: the lowest neck section used (the head close-ups end below)
FOOT_FADE = 3.5         # cm: below the cone's foot the carve fades out over this
SMOOTH_ITERS = 5        # rounds of neighbour averaging of the moves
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
V_NARROW = {"male": 0.0, "female": 0.18}  # the lower face narrowed sideways by this fraction at the menton, none
                        # at the lip line (a smooth step between) and fading out over 1.5 cm under the menton
CHIN_DROP = {"male": 0.4, "female": 0.0}  # cm: the chin's bottom moved down by this (fading out round the jaw
CHIN_DEG = 16.0         # deg (Gaussian), up to CHIN_TOP under the lower lip, and back under the chin towards the neck)
CHIN_TOP = (0.8, 0.9)   # cm: full up to this above the menton, none from this below the lower lip's bottom
CHIN_BELOW = 2.5        # cm: ... and full down to 0.5 cm under the menton, none from this far under it


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def target(M, f_px, s_px, v_shape=0.0):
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
        x = np.where(low, x + v_shape * (np.minimum(line, x) - x), x)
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


def fit_sex(bm, sex, prof):
    if prof is None:
        print("%s: no drawn jaw lines, nothing moved" % sex, flush=True)
        return 0.0, 0
    M = prof["M"]
    d, face = M["d"], M["face"]
    bm.verts.ensure_lookup_table()
    P = np.array([v.co for v in bm.verts]) * 100
    y_c = face["ear_bottom"][0] + AXIS_BACK
    zg, xg, yg, kz = target(M, prof["front"], prof["side"], V_SHAPE.get(sex, 0.0))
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
    cone = np.maximum(rt - UNDER_SLOPE * np.maximum(depth, 0), rn)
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
    if drop > 0:
        r_chin, r_thr = float(r_t[0]), float(neck(M, y_c, 0.0, d["z_men"] - NECK_BELOW)[0])
        up = 1 - smoothstep((z - (d["z_men"] + CHIN_TOP[0])) /
                            max(face["lip_bottom"] - CHIN_TOP[1] - d["z_men"] - CHIN_TOP[0], 0.1))
        up = up * smoothstep((z - (d["z_men"] - CHIN_BELOW)) / (CHIN_BELOW - 0.5))   # nothing far below the chin
        back_ = smoothstep((r[idx] - r_thr) / max(r_chin - r_thr, 0.1))
        D[idx, 2] -= drop * np.exp(-0.5 * (a / CHIN_DEG) ** 2) * up * back_
    # a pointier V: the lower face narrowed towards the chin (after the carve, on the carved positions)
    nar = V_NARROW.get(sex, 0.0)
    if nar > 0:
        z_l = face["lip_line"]
        t = smoothstep((z_l - z) / (z_l - d["z_men"])) * smoothstep((z - (d["z_men"] - 1.5)) / 1.5) * fd
        xc = P[idx, 0] + D[idx, 0]
        D[idx, 0] -= nar * t * xc
    # smooth the moves over the mesh (the vertices near the carved ones)
    nb = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    act = set(np.nonzero(np.abs(D).sum(1) > 1e-6)[0])
    for _ in range(2):
        act |= {j for i in list(act) for j in nb[i]}
    act = sorted(act)
    for _ in range(SMOOTH_ITERS):
        Dn = D.copy()
        for i in act:
            Dn[i] = 0.5 * D[i] + 0.5 * D[nb[i]].mean(0)
        D = Dn
    D[np.abs(P[:, 0]) < 1e-3, 0] = 0.0                        # the centre line stays on it
    for i in act:
        v = bm.verts[i]
        v.co.x += D[i, 0] / 100
        v.co.y += D[i, 1] / 100
        v.co.z += D[i, 2] / 100
    mv = np.linalg.norm(D, axis=1)
    print("%s: %d vertices moved, up to %.1f mm (carve up to %.1f mm before smoothing)" % (
        sex, int((mv > 1e-4).sum()), mv.max() * 10, -dr.min() * 10), flush=True)
    return float(mv.max() * 10), 0


def region(bm, P, skin, prof):
    return []


def profiles():
    lm = json.load(open(JD.LMK))
    out = {}
    for sex in ("male", "female"):
        f, s = lm[sex]["front"].get(JD.KEY), lm[sex]["side"].get(JD.KEY)
        out[sex] = dict(M=JD.maps(sex), front=f, side=s) if f and s else None
    return out


if __name__ == "__main__":
    PF.run("jaw", region, fit_sex, profiles())
