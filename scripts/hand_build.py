"""Procedural hand: box-modelled cage (palm + 4 fingers + thumb) -> Catmull-Clark level 1.

Local frame (cm): x across palm (+ = thumb side), y along hand (0 = wrist, + to fingertips), z dorsal (+ = back of hand).
Built as a LEFT hand. Returns bmesh in local coords and the indices of the wrist boundary loop.
"""
import math
import bmesh
import numpy as np
from mathutils import Vector

FOREARM = 0.30       # forearm stub below the wrist crease, in hand lengths (built from the photo)
PALM_T = (1.12, 1.00, 1.10, 1.08)   # thickness at 0.1 / 0.2 L (x wrist), at 0.3 L (x mid palm), knuckles (x knuckle)
ULNAR_Y = -0.07          # ulnar head (wrist bump, little-finger side) ring, in hand lengths above the wrist crease
ULNAR_OUT = 0.024        # its outward (ulnar) bulge, hand lengths
ULNAR_UP = 0.38          # its dorsal bulge (added to the ring's back-corner thickness factor)
ARM_SEC = [0.8, 0.97, 1.0, 0.97, 0.8]           # forearm / wrist rings (5 columns), back and palm side
# palm rings, 9 columns: ulnar (pinky side) 0 .. radial (thumb side) 8; odd columns are the finger centres
DORSAL_ARCH = [0.48, 0.78, 0.93, 1.01, 1.07, 1.01, 0.93, 0.80, 0.52]   # back of the hand: arch over the middle
RIDGE = [0.0, 0.06, 0.12]                       # metacarpal ridges (odd columns) on the rings at 0.10 / 0.20 / 0.30 L
KNUCKLE_ARCH = [0.62, 0.86, 0.96, 1.0, 1.04, 1.0, 0.96, 0.88, 0.64]
KNUCKLE_BUMP = [0.18, 0.26, 0.32, 0.28]         # knuckles (pinky, ring, middle, index): raised finger centres
PALM_PADS = [0.80, 1.08, 1.12, 0.90, 0.74, 0.86, 1.10, 1.16, 0.84]     # near the wrist: hypothenar, hollow, thenar
PALM_PADS_HI = [0.76, 0.98, 1.02, 0.88, 0.84, 0.88, 0.98, 0.92, 0.74]  # toward the knuckles (radial edge eased: thumb runs alongside)
KNUCKLE_PALM = [0.80, 1.02, 0.94, 1.02, 0.94, 1.02, 0.94, 0.96, 0.78]  # finger-base pads on the palm side
FINGER_PROFILE = [(0.12, 1.0), (0.30, 0.93), (0.47, 1.0), (0.62, 0.94), (0.76, 0.99), (0.86, 0.97), (0.94, 0.95)]
THUMB_PROFILE = [(0.03, 1.0), (0.20, 1.0), (0.36, 1.0), (0.52, 1.07), (0.66, 1.0), (0.82, 1.0), (0.93, 1.0)]   # IP joint bump only
THUMB_IP = 0.52          # thumb IP joint (fraction web -> tip): bump; the tip curves outward beyond it
THUMB_TIP_OUT = 0.022    # outward (radial) offset of the thumb tip, in hand lengths
THUMB_T = {"male": 1.05, "female": 1.12}   # thumb thickness / width (male 0.92 from the side photo left his thumb
                                           # thinner than his index finger: that photo shows the thumb's nail face)
THUMB_LEN = {"male": 1.07, "female": 1.0}  # thumb track stretched from its web by this (male: a little longer, user)
THUMB_BASE_W = {"male": 1.10, "female": 1.15}  # thumb width x this at the web, easing to 1 at the IP joint (male base
                                               # was ~9% narrower than the hand_back photo; the female's narrowed
                                               # toward the web, to 0.07 L vs 0.106 in the photo)
THUMB_BASE_T = {"male": 1.0, "female": 1.25}  # thumb thickness x this at the web, easing to 1 at the IP joint (the
                                              # female side photo thickens ~25% from the nail toward the thenar)
THUMB_W = 1.0        # thumb section size vs the photo width (1.12 made it wider than the hand_back photo)
THUMB_PALM = 0.0     # thumb track/width blended this far toward the hand_palm photo (its thumb is posed wider;
                     # the thumb follows the hand_back photo, user choice)
FINGER_FRAC = 0.425  # middle finger, web -> tip, as a fraction of hand length: puts the middle knuckle at half the
                     # hand (finger = palm, wrist crease -> knuckle; adult norm). The hand photos (AI-generated) gave
                     # 0.46 / 0.45 (male / female): finger / palm 1.14 / 1.11, the fingers looked long. The layout is
                     # remapped along the hand (proportioned), wrist and middle fingertip fixed, so the hand length
                     # stays at the stature ratio


def hand_frame(lm):
    """Hand placement frame (unit vectors): d up the arm (front plane), Lw toward the fingertips, W thumb side
    (forward), T dorsal. The forearm leans forward toward the wrist in the side photo (lm arm_side centre line):
    the hand follows that lean (it hung straight down off a leaning forearm, a kink at the wrist)."""
    d = Vector((lm["arm_dir"][0], 0, lm["arm_dir"][1]))
    lean = 0.0
    if "arm_side" in lm:
        A = np.array(lm["arm_side"])
        zc = (A[:, 1] + A[:, 2]) / 2
        z0 = lm["wrist"][1]
        z1 = z0 + d.z * 8.0                      # 8 cm up the arm
        lean = float(np.interp(z1, A[:, 0], zc) - np.interp(z0, A[:, 0], zc)) / 8.0
    Lw = (-d + Vector((0.0, -lean, 0.0))).normalized()
    W = Vector((0, -1, 0))
    W = (W - Lw * W.dot(Lw)).normalized()
    return d, Lw, W, W.cross(Lw), lean


def _resample_track(poly, n):
    """(x, y, w) polyline tip -> web resampled to n points at equal arc length (in x, y)."""
    P = np.array(poly, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def _blend_track(a, b, w, n=13):
    """thumb track a moved a fraction w toward track b (both tip -> web)"""
    A, B = _resample_track(a, n), _resample_track(b, n)
    return [tuple(map(float, r)) for r in A + (B - A) * w]


def _interp_poly(poly, y):
    """poly: list of (x, y, w) tip->web, y descending. Returns (x, w) at y (extrapolate linearly)."""
    P = np.array(poly)[::-1]      # ascending y
    x = np.interp(y, P[:, 1], P[:, 0], left=None, right=None)
    w = np.interp(y, P[:, 1], P[:, 2])
    if y < P[0, 1]:               # below web: extrapolate x along the first few points
        k = min(len(P) - 1, 4)
        sx = (P[k, 0] - P[0, 0]) / max(P[k, 1] - P[0, 1], 1e-6)
        x = P[0, 0] + sx * (y - P[0, 1])
        w = P[0, 2]
    return float(x), float(w)


def remap_y(y, meas, inverse=False):
    """the photo's hand-length coordinate (0 = wrist crease, 1 = middle fingertip) -> the built hand's: piecewise
    linear, the middle finger's web moved so the finger is FINGER_FRAC of the hand; below the wrist unchanged.
    inverse: built -> photo (texture projection)"""
    a = meas["fingers"][2][-1][1]
    b = 1.0 - FINGER_FRAC
    if inverse:
        a, b = b, a
    y = np.asarray(y, dtype=float)
    return np.where(y <= 0, y, np.where(y <= a, y * b / a, b + (y - a) * (1 - b) / (1 - a)))


def proportioned(meas):
    """meas with the finger tracks and the outline remapped along the hand (remap_y); the thumb track moved with
    its web point (its length is tuned separately: THUMB_LEN)"""
    m = dict(meas)
    m["fingers"] = [[(x, float(remap_y(y, meas)), w) for x, y, w in f] for f in meas["fingers"]]
    E = np.array(meas["edges"], dtype=float)
    E[:, 0] = remap_y(E[:, 0], meas)
    m["edges"] = E.tolist()
    th = meas["thumb"]
    dy = float(remap_y(th[-1][1], meas)) - th[-1][1]
    m["thumb"] = [(x, y + dy, w) for x, y, w in th]
    return m


def build_hand(meas, hand_len, sex, joints=None):
    L = hand_len
    meas = proportioned(meas)
    bm = bmesh.new()
    fingers = meas["fingers"]          # pinky, ring, middle, index
    webs = [f[-1][1] for f in fingers]
    tips = [f[0] for f in fingers]
    knuckle = [w - 0.075 for w in webs]
    # finger base centres/widths at their knuckle
    base = [_interp_poly(f, k) for f, k in zip(fingers, knuckle)]
    # boundaries between fingers at the knuckle ring
    bx = [base[0][0] - base[0][1] * 0.62]
    for k in range(3):
        bx.append((base[k][0] + base[k + 1][0]) / 2)
    bx.append(base[3][0] + base[3][1] * 0.62)
    by = [knuckle[0]] + [(knuckle[k] + knuckle[k + 1]) / 2 for k in range(3)] + [knuckle[3]]

    t_palm_k = 0.125 if sex == "male" else 0.115     # thickness at knuckles (fraction of L)
    t_palm_m = 0.15 if sex == "male" else 0.14
    t_w = min(max(meas.get("wrist_t", 0.20 if sex == "male" else 0.185), 0.16), 0.24)

    # ---- palm / wrist / forearm rings from the photo outline (hand_back), so the silhouette matches:
    # forearm stub (y<0), wrist crease (y=0), thenar region, and the palm up to the knuckles.
    E = np.array(meas["edges"])                       # rows (y, left_x, right_x), y ascending
    def edge(y):
        return float(np.interp(y, E[:, 0], E[:, 1])), float(np.interp(y, E[:, 0], E[:, 2]))
    th = meas["thumb"]                                # thumb track (x, y, w), tip -> web (hand_back)
    y_web_th = th[-1][1]                              # palm rings keep the hand_back web height
    pp = meas.get("palm_photo")
    if pp and THUMB_PALM > 0:                         # the palm photo's thumb sits further out, lower and wider:
        th = _blend_track(th, pp["thumb"], THUMB_PALM)   # nudge the thumb part of the way toward it
        EP = np.array(pp["edges"])
    y_web_bl = th[-1][1]
    if THUMB_LEN[sex] != 1.0:                         # longer thumb: the track scaled away from its web point
        wx_, wy_ = th[-1][0], th[-1][1]
        th = [(wx_ + (x_ - wx_) * THUMB_LEN[sex], wy_ + (y_ - wy_) * THUMB_LEN[sex], w_) for x_, y_, w_ in th]
    def edge_th(y):                                   # radial edge for the thumb metacarpal (blended likewise)
        hi = edge(y)[1]
        if pp and THUMB_PALM > 0:
            hi += (float(np.interp(y, EP[:, 0], EP[:, 2])) - hi) * THUMB_PALM
        return hi
    rel = [(b - bx[0]) / (bx[4] - bx[0]) for b in bx]
    GROW = 1.05                                       # Catmull-Clark pulls the cage outline in ~5%
    ring_ys = [-FOREARM, -FOREARM / 2, ULNAR_Y, 0.0, 0.10, 0.20, min(0.30, y_web_th - 0.03)]
    # thickness: the side photo (hand_side) shows the hand thickening from the wrist to the thenar / hypothenar pads
    # (~1.1 x wrist at 0.1 L), then thinning toward the knuckles
    ring_t = [t_w * 1.08, t_w * 1.03, t_w * 1.01, t_w, t_w * PALM_T[0], t_w * PALM_T[1], t_palm_m * PALM_T[2]]
    # the forearm stub and wrist rings have 5 columns (10 verts: the wrist loop the arm is bridged to); the palm
    # rings from y = 0.10 to the knuckles have 9 (the 5 boundaries between the fingers + the 4 finger centres), so
    # the arch of the back, the metacarpal ridges, the knuckles and the palm pads can be shaped
    cen = [base[k][0] for k in range(4)]
    rel9 = []
    for k in range(4):
        rel9 += [rel[k], (cen[k] - bx[0]) / (bx[4] - bx[0])]
    rel9.append(rel[4])
    rings, ncols = [], []
    for ri, (y, t) in enumerate(zip(ring_ys, ring_t)):
        lo, hi = edge(y)
        if y >= 0.25:     # above the thenar the photo edge includes the thumb: use the palm's own edge
            hi = min(hi, bx[4] + 0.06)
        c = (lo + hi) / 2
        lo, hi = c + (lo - c) * GROW, c + (hi - c) * GROW
        if y <= 0.0:
            n = 5
            xs = list(np.linspace(lo, hi, 5))
            ts = bs = ARM_SEC
            if y == ULNAR_Y:
                # ulnar head: the bump on the little-finger side of the wrist, toward the back of the hand
                xs[0] -= ULNAR_OUT
                ts = list(ARM_SEC); ts[0] += ULNAR_UP; ts[1] += ULNAR_UP * 0.35
        else:
            n = 9
            xs = [lo + r * (hi - lo) for r in rel9]
            ts = [DORSAL_ARCH[i] + (RIDGE[ri - 4] if i % 2 else 0.0) for i in range(9)]
            bs = PALM_PADS if y < 0.25 else PALM_PADS_HI
        top = [bm.verts.new((xs[i] * L, y * L, t / 2 * L * ts[i])) for i in range(n)]
        bot = [bm.verts.new((xs[i] * L, y * L, -t / 2 * L * bs[i])) for i in range(n)]
        rings.append(top + bot[::-1])
        ncols.append(n)
    # knuckle ring, 9 columns: boundaries at bx / by, finger centres at the finger bases (raised: the knuckles)
    tk = t_palm_k * PALM_T[3]
    kx, ky, kt, kb = [], [], [], []
    for i in range(9):
        if i % 2 == 0:
            kx.append(bx[i // 2]); ky.append(by[i // 2])
        else:
            kx.append(cen[i // 2]); ky.append(knuckle[i // 2])
        kt.append(KNUCKLE_ARCH[i] + (KNUCKLE_BUMP[i // 2] if i % 2 else 0.0))
        kb.append(KNUCKLE_PALM[i])
    top = [bm.verts.new((kx[i] * L, ky[i] * L, tk / 2 * L * kt[i])) for i in range(9)]
    bot = [bm.verts.new((kx[i] * L, ky[i] * L, -tk / 2 * L * kb[i])) for i in range(9)]
    rings.append(top + bot[::-1])
    ncols.append(9)

    def ring_path(n):
        """loop edges of a 2n-vert ring as (i, j) index pairs"""
        return [(i, (i + 1) % (2 * n)) for i in range(2 * n)]

    def m9(i):
        """index in an 18-vert ring of a 10-vert ring's vertex i"""
        return 2 * i if i < 5 else 9 + 2 * (i - 5)
    for ra, rb, na, nb in zip(rings[:-1], rings[1:], ncols[:-1], ncols[1:]):
        if na == nb:
            for i, j in ring_path(na):
                bm.faces.new((ra[i], ra[j], rb[j], rb[i]))
        else:              # 5 -> 9 columns: each top / bottom segment becomes a pentagon, the two sides quads
            for i, j in ring_path(5):
                ii, jj = m9(i), m9(j)
                if (i, j) in ((4, 5), (9, 0)):
                    bm.faces.new((ra[i], ra[j], rb[jj], rb[ii]))
                else:
                    bm.faces.new((ra[i], ra[j], rb[jj], rb[(ii + 1) % 18], rb[ii]))
    wrist_loop = rings[0]
    K = rings[-1]          # top: K[0..8] ; bottom: K[17..9] (x ascending)
    top_k = K[:9]
    bot_k = [K[17 - j] for j in range(9)]
    I_TH0, I_TH1 = 5, 6    # thumb sits on the radial side face between rings y=0.20 and y=~0.30

    def ring_square(c, ax, az, hx, hz):
        return [bm.verts.new(c + ax * -hx + az * hz), bm.verts.new(c + ax * hx + az * hz),
                bm.verts.new(c + ax * hx + az * -hz), bm.verts.new(c + ax * -hx + az * -hz)]

    def tube(base_ring, centres, half_w, half_t, ax_list, az_list, cap_push):
        prev = base_ring    # order: top-left, top-right, bottom-right, bottom-left
        for c, hw, ht, ax, az in zip(centres, half_w, half_t, ax_list, az_list):
            cur = ring_square(c, ax, az, hw, ht)
            for i in range(4):
                bm.faces.new((prev[i], prev[(i + 1) % 4], cur[(i + 1) % 4], cur[i]))
            prev = cur
        # cap: push centre forward slightly by making the cap a quad
        bm.faces.new(prev[::-1] if cap_push < 0 else prev)
        return prev

    # ---- fingers
    Z = Vector((0, 0, 1))
    for k, f in enumerate(fingers):
        tip_x, tip_y = tips[k][0], tips[k][1]
        y0 = knuckle[k]
        # rings along the finger (fraction knuckle -> tip); the phalanges are slightly narrower between the joints
        # (PIP ~0.47, DIP ~0.76) than at them
        s_list = [f_[0] for f_ in FINGER_PROFILE]
        cs, hw, ht, axs, azs = [], [], [], [], []
        flen = tip_y - y0
        for s, wf in FINGER_PROFILE:
            y = y0 + s * flen
            x, w = _interp_poly(f, min(y, tip_y - 0.02))
            curl = -0.05 * s * s           # slight natural flexion toward the palm
            c = Vector((x * L, y * L, curl * L))
            w = (max(w, 0.055) if s < 0.95 else w) * wf
            wt = w * (0.92 if s < 0.9 else 0.8)
            cs.append(c)
            hw.append(w / 2 * L * 1.12)
            ht.append(wt / 2 * L * 1.12)
            axs.append(Vector((1, 0, 0)))
            azs.append(Z)
        # small end ring right at the tip so the subdivided cap reaches the fingertip
        if joints is not None:    # joint centres for the rig (local cm): knuckle (s=0), PIP, DIP, tip
            xk, _ = _interp_poly(f, y0)
            joints[("pinky", "ring", "middle", "index")[k]] = [Vector((xk * L, y0 * L, 0.0)),
                                                               cs[s_list.index(0.47)].copy(),
                                                               cs[s_list.index(0.76)].copy(),
                                                               Vector((tip_x * L, tip_y * L, -0.05 * L))]
        cs.append(Vector((tip_x * L, (tip_y + 0.004) * L, -0.05 * L)))
        hw.append(hw[-1] * 0.55); ht.append(ht[-1] * 0.5)
        axs.append(Vector((1, 0, 0))); azs.append(Z)
        # first finger ring joined to the 6 knuckle verts of this finger (top 2k..2k+2, bottom 2k..2k+2)
        A, B = top_k[2 * k:2 * k + 3], bot_k[2 * k:2 * k + 3]
        c0 = ring_square(cs[0], axs[0], azs[0], hw[0], ht[0])     # TL, TR, BR, BL
        bm.faces.new((A[0], A[1], A[2], c0[1], c0[0]))
        bm.faces.new((A[2], B[2], c0[2], c0[1]))
        bm.faces.new((B[2], B[1], B[0], c0[3], c0[2]))
        bm.faces.new((B[0], A[0], c0[0], c0[3]))
        tube(c0, cs[1:], hw[1:], ht[1:], axs[1:], azs[1:], 1)

    # ---- thumb: on the radial side face between rings I_TH0/I_TH1; its centre line follows the measured
    # thumb track above the web and the photo's radial edge (minus half the thumb width) below it
    r1, r2 = rings[I_TH0], rings[I_TH1]
    side_face = [f for f in bm.faces if set(f.verts) == {r1[8], r2[8], r1[9], r2[9]}][0]
    bm.faces.remove(side_face)
    base_ring = [r2[8], r1[8], r1[9], r2[9]]   # (-ax,+az) (+ax,+az) (+ax,-az) (-ax,-az)
    tip_x, tip_y = th[0][0], th[0][1]
    def th_centre(y):
        if y >= y_web_bl:
            x, w = _interp_poly(th, y)
        else:   # below the web: the thumb metacarpal hugs the photo's radial edge
            w = th[-1][2]
            x = edge_th(y) - w / 2
        return x, w
    start = (r1[8].co + r2[8].co + r1[9].co + r2[9].co) / 4
    # rings web -> tip; narrower mid proximal phalanx, fuller at the IP joint and over the distal pad
    ys_th = [y_web_bl + f * (tip_y - y_web_bl) for f, _ in THUMB_PROFILE]
    pts = []
    for k_, y in enumerate(ys_th):
        x, w = th_centre(y)
        w *= THUMB_PROFILE[k_][1]
        u_b = min(max(1.0 - THUMB_PROFILE[k_][0] / THUMB_IP, 0.0), 1.0)
        w *= 1.0 + (THUMB_BASE_W[sex] - 1.0) * u_b * u_b * (3 - 2 * u_b)
        # past the IP joint the distal phalanx angles outward, away from the index finger (hand_back photo)
        u_ = min(max((THUMB_PROFILE[k_][0] - THUMB_IP) / (1.0 - THUMB_IP), 0.0), 1.0)
        x += THUMB_TIP_OUT * u_ * u_
        z = -0.03 - 0.04 * (k_ / (len(ys_th) - 1))       # thumb turns slightly toward the palm side
        pts.append((Vector((x * L, y * L, z * L)), w))
    pts.append((Vector(((tip_x + THUMB_TIP_OUT) * L, (tip_y + 0.004) * L, -0.07 * L)), pts[-1][1] * 0.5))
    if joints is not None:        # thumb: base opening (web), IP joint, tip
        joints["thumb"] = [start.copy(), pts[[f_ for f_, _ in THUMB_PROFILE].index(THUMB_IP)][0].copy(),
                           pts[-1][0].copy()]
    # thickness follows the width up to the IP joint; beyond it (the distal phalanx, where the photo width narrows
    # toward the nail) it stays at the joint's (without the bump), and only the cap point rounds the tip
    k_ip = min(range(len(THUMB_PROFILE)), key=lambda i: abs(THUMB_PROFILE[i][0] - THUMB_IP))
    w_ip = pts[k_ip][1] / THUMB_PROFILE[k_ip][1]
    tw = [max(w, w_ip) if k_ > k_ip and k_ < len(THUMB_PROFILE) else w for k_, (_, w) in enumerate(pts)]
    tw[-1] = tw[-2] * 0.5
    for k_ in range(len(THUMB_PROFILE)):              # fuller base seen from the side (toward the thenar)
        u_b = min(max(1.0 - THUMB_PROFILE[k_][0] / THUMB_IP, 0.0), 1.0)
        tw[k_] *= 1.0 + (THUMB_BASE_T[sex] - 1.0) * u_b * u_b * (3 - 2 * u_b)
    cs, hw, ht, axs, azs = [], [], [], [], []
    # ring frames by parallel transport from the base opening (no roll about the thumb axis: a per-ring roll
    # spirals the 4 edges of the tube, which reads as a twisted thumb)
    ax = ((r1[8].co + r1[9].co) - (r2[8].co + r2[9].co)).normalized()
    az = ((r2[8].co + r1[8].co) - (r1[9].co + r2[9].co)).normalized()
    az = (az - ax * az.dot(ax)).normalized()
    d_prev = az.cross(ax)                                   # outward normal of the opening
    prev_c = start
    for k_, (c, w) in enumerate(pts):
        nxt = pts[k_ + 1][0] if k_ + 1 < len(pts) else c + (c - prev_c)
        d = (nxt - prev_c).normalized()
        q = d_prev.rotation_difference(d)
        ax, az = q @ ax, q @ az
        ax = (ax - d * ax.dot(d)).normalized(); az = ax.cross(d).normalized()
        d_prev = d
        cs.append(c); hw.append(w / 2 * L * THUMB_W); ht.append(tw[k_] * THUMB_T[sex] / 2 * L * THUMB_W)
        axs.append(ax); azs.append(az)
        prev_c = c
    tube(base_ring, cs, hw, ht, axs, azs, 1)

    # centre the forearm stub on the arm axis (the photo forearm sits slightly toward the thumb)
    fc = float(np.mean([(edge(y)[0] + edge(y)[1]) / 2 for y in (-FOREARM, -FOREARM / 2)])) * L
    for v in bm.verts:
        v.co.x -= fc
    if joints is not None:
        for pts_ in joints.values():
            for q in pts_:
                q.x -= fc

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Catmull-Clark level 1 via bmesh: subdivide + smooth approximation -> use modifier later instead
    return bm, wrist_loop
