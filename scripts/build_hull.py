"""Build a smooth high-res 'visual hull' target mesh per character from front+side silhouettes.

Run: blender -b --factory-startup -P scripts/build_hull.py -- [male|female ...]
Out: work/<sex>_hull.blend, work/<sex>_landmarks.json
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
import common as C
import imgutil as iu
import head

R = 0.5  # voxel size, cm
FRONT_TO_SHOULDER = {"male": True, "female": False}   # front extension held up through the front deltoid
BICEPS_FRONT = 0.12      # upper-arm front pushed out by this fraction of the arm depth (peak, mid biceps)
FOOT_TOP = 0.07          # foot sections blend in below this x stature (ankle) ...
FOOT_FULL = 4.0          # ... fully foot-shaped below this height (cm)
FOOT_T = [0.0, 0.02, 0.06, 0.12, 0.25, 0.5, 0.72, 0.88, 0.95, 0.985, 1.0]   # heel -> toe
FOOT_W = [0.0, 0.42, 0.56, 0.62, 0.68, 0.78, 1.0, 0.92, 0.74, 0.45, 0.0]   # width fraction of the front width
FOOT_CLOSEUP = {"female": True, "male": False}   # build the foot from foot_side / foot_top close-ups
FOOT_SIDE_FULL = 8.0     # cm, the side close-up's profile is used fully below this height (blends out by FOOT_TOP)
HEEL_LAT = 0.2           # cm, heel centre this far outward of the ankle centre
HEEL_SHIFT_T = 0.55      # the heel shift fades out by this fraction of the foot length (heel -> toe)
FOOT_BLUR_TOP = 8.0      # cm, the light foot blur fades out by this height (full 4 cm lower)
FOOT_BLUR_R = 1          # feet get only this light a volume blur (voxels)
SHOULDER_PAD = 0.5       # cm, outer shoulder / upper-arm edge padded before the blur (front photo outline)
SHOULDER_BLUR = 2        # extra volume blur passes over the shoulder (smooth deltoid / torso union)
PIT_BELOW = 6.0          # cm below the armpit row where the arm/torso line starts (in the open photo gap)
PIT_CREASE_DEPTH = 0.06  # contact crease followed while it is this much darker than the skin either side
PIT_SLIT = 2.0           # cm, width of the arm/torso slit cut through the merged rows (closed to contact in low-poly)
GAP_FILLET = 5.0   # cm, radius rounding the inner-thigh corners of the leg gap cut through the joined pelvis rows
BULGE_W, BULGE_D, BULGE_PAD, BULGE_H = 4.5, 2.5, 0.2, 8.0   # male bulge: half-width, recess toward its sides, front pad, max height above the crotch (cm)


def superellipse_inside(X, Y, xc, yc, hx, hy, p):
    hx = max(hx, 1e-3)
    hy = max(hy, 1e-3)
    return (np.abs(X - xc) / hx) ** p + (np.abs(Y - yc) / hy) ** p <= 1.0


def blur3(a, r):
    """Separable 3D box blur with edge clamping."""
    k = 2 * r + 1
    for ax in range(3):
        pad = [(0, 0)] * 3
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax, dtype=np.float32)
        hi = [slice(None)] * 3; lo = [slice(None)] * 3
        hi[ax] = slice(k, None); lo[ax] = slice(0, -k)
        a = (c[tuple(hi)] - c[tuple(lo)]) / k
    return a


def largest_run(row):
    rr = C.runs_1d(row)
    if not rr:
        return None
    return max(rr, key=lambda ab: ab[1] - ab[0])


def arm_side_profile(sex, lm):
    """Arm front/back edges in the side photo, [[z, y_front, y_back], ...] bottom-up, wrist to shoulder (cm).
    The arm overlaps the torso in the side view, so its edges are luminance edges inside the silhouette: started
    just below the armpit (front edge near the body's mid-depth, back edge the strongest dark-to-light edge
    behind it), then followed up and down with a limited jump per step, and smoothed."""
    rv = C.RefView(sex, "side")
    ref = iu.load_rgb(os.path.join(C.REF, sex, "side.png"))
    L = iu.box_blur(ref.mean(2).astype(np.float32), 2)
    gx = np.zeros_like(L); gx[:, 1:-1] = (L[:, 2:] - L[:, :-2]) / 2

    def edges(z, sign, lo, hi):
        r = int(round(rv.row_of_z(z)))
        c_lo, c_hi = int(rv.col_of_u(lo)), int(rv.col_of_u(hi))
        seg = gx[r, c_lo:c_hi] * sign
        return [(rv.u_of_col(c_lo + i), float(seg[i])) for i in range(2, len(seg) - 2)
                if seg[i] > 0.008 and seg[i] == seg[i - 2:i + 3].max()]

    def sil(z):
        cols = np.nonzero(rv.mask[int(round(rv.row_of_z(z)))])[0]
        return rv.u_of_col(cols[0]), rv.u_of_col(cols[-1])
    z0 = lm["armpit"] - 3
    s0, s1 = sil(z0)
    fr = min(edges(z0, 1, s0 + 2, s1 - 4), key=lambda e: abs(e[0] - lm["arm_y"]) - 5 * e[1])[0]
    bk = max(edges(z0, -1, fr + 5, s1 - 0.5), key=lambda e: e[1])[0]
    res = {z0: (fr, bk)}
    for direction in (1, -1):
        f, b, z = fr, bk, z0
        while True:
            z += direction * R
            if z > lm["shoulder"][1] + 2 or z < lm["wrist"][1]:
                break
            s0, s1 = sil(z)
            ef = edges(z, 1, max(s0 + 1, f - 1.5), f + 1.5)
            eb = edges(z, -1, b - 1.5, min(s1 - 0.3, b + 1.5))
            if ef:
                f = max(ef, key=lambda e: e[1] - 0.02 * abs(e[0] - f))[0]
            if eb:
                b = max(eb, key=lambda e: e[1] - 0.02 * abs(e[0] - b))[0]
            res[z] = (max(f, s0), min(b, s1))
    zq = sorted(res)
    k = np.ones(7) / 7
    Fs = np.convolve(np.pad([res[z][0] for z in zq], 3, mode="edge"), k, "valid")
    Bs = np.convolve(np.pad([res[z][1] for z in zq], 3, mode="edge"), k, "valid")
    out = [[float(z), float(a), float(b)] for z, a, b in zip(zq, Fs, Bs)]
    print("arm side profile: centre %.1f -> %.1f, depth %.1f -> %.1f cm (wrist -> shoulder)" %
          ((out[0][1] + out[0][2]) / 2, (out[-1][1] + out[-1][2]) / 2, out[0][2] - out[0][1],
           max(b - a for _, a, b in out)), flush=True)
    return out


def arm_yc_hy(lm, z):
    """arm centre y and half depth (cm) at height z from the side-photo profile (ends held)"""
    A = np.array(lm["arm_side"])
    f, b = np.interp(z, A[:, 0], A[:, 1]), np.interp(z, A[:, 0], A[:, 2])
    return float((f + b) / 2), float((b - f) / 2)


def foot_plan_arrays(meas):
    """plan shape (t, inner, outer fractions) from the top close-up, extended over the heel hidden behind the leg
    with a rounded cap (width tapering to 0 at t = 0, centred on the last visible width)"""
    P = np.array(meas["plan"])
    t_v, a_v, b_v = P[0]
    c_v, w_v = (a_v + b_v) / 2, b_v - a_v
    th = np.array([0.0, 0.12, 0.3, 0.6, 0.85]) * t_v
    hf = np.array([0.0, 0.6, 0.85, 0.97, 1.0])
    T = np.concatenate([th, P[:, 0]])
    A = np.concatenate([c_v - w_v * hf / 2, P[:, 1]])
    B = np.concatenate([c_v + w_v * hf / 2, P[:, 2]])
    return T, A, B


def foot_section(X, Y, x0, x1, y0, y1, b, plan=None, x_ank=None):
    """Foot row section (plan view): front-photo width x0..x1, side-photo length y0 (toes, -y) .. y1 (heel).
    b = 1: foot outline - from the top close-up (plan = (T, A, B): inner / outer edge fractions along t), else the
    generic one: rounded narrow heel, waist at the arch, widest at the ball, rounded toe end, straight inner (medial,
    small x) edge; b = 0: the plain rounded leg section. Blended between."""
    W, L = x1 - x0, max(y1 - y0, 1e-6)
    t = np.clip((y1 - Y) / L, 0.0, 1.0)                     # 0 heel -> 1 toe tip
    if plan is not None:
        T, A, B = plan
        xi_f = x0 + W * np.interp(t, T, A)
        xo_f = x0 + W * np.interp(t, T, B)
    else:
        f = np.interp(t, FOOT_T, FOOT_W)                    # width fraction along the foot
        xi_f = x0 + W * np.interp(t, [0.0, 0.3, 1.0], [0.10, 0.03, 0.0])
        xo_f = xi_f + W * f
    if x_ank is not None:
        # the heel sits under the ankle: the plan's heel (centred on the full front-photo width, which includes the
        # forefoot spread) pointed ~1.2 cm outward. Shift the back of the foot so the heel centre is at the ankle
        # centre (+ HEEL_LAT), fading out toward the ball
        tq = np.array([0.06])
        if plan is not None:
            ch = x0 + W * 0.5 * (np.interp(tq, plan[0], plan[1]) + np.interp(tq, plan[0], plan[2]))[0]
        else:
            ch = x0 + W * (np.interp(0.06, [0.0, 0.3, 1.0], [0.10, 0.03, 0.0]) + 0.5 * np.interp(0.06, FOOT_T, FOOT_W))
        u = np.clip(t / HEEL_SHIFT_T, 0.0, 1.0)
        sh = (x_ank + HEEL_LAT - ch) * (1 - u * u * (3 - 2 * u))
        xi_f = xi_f + sh
        xo_f = xo_f + sh
    fe = np.power(np.clip(1 - np.abs(2 * t - 1) ** 2.2, 0, 1), 1 / 2.2)   # plain superellipse section
    cx = (x0 + x1) / 2
    xi = (1 - b) * (cx - W / 2 * fe) + b * xi_f
    xo = (1 - b) * (cx + W / 2 * fe) + b * xo_f
    return (Y >= y0) & (Y <= y1) & (X >= xi) & (X <= xo)


def armpit_crease(sex, F, z_armpit):
    """Arm/torso separation line in the front photo, [[z, u], ...] bottom-up (u = |x| cm, both sides averaged).
    From a few cm below the armpit the open photo gap is followed up to its top; above it the arm lies against
    the chest and the boundary is the dark contact crease (and the shadowed strip just above the gap), followed
    as a local luminance minimum until it fades (PIT_CREASE_DEPTH). The top is where arm and torso really meet.
    Also returns the height where the contact starts (top of the open gap)."""
    ref = iu.load_rgb(os.path.join(C.REF, sex, "front.png"))
    bg = ref[5:40, 5:40].reshape(-1, 3).mean(0)
    dist = np.abs(ref - bg).sum(2)
    lum = ref.mean(2)
    c0 = int(round(F.col_of_u(0.0)))
    hw, nb = max(3, int(round(0.6 / F.s))), max(4, int(round(1.5 / F.s)))
    lines, contact = [], []
    for side in (1, -1):
        r = int(round(F.row_of_z(z_armpit - PIT_BELOW)))
        c = c0
        while F.mask[r, c]:                         # out of the torso to the gap
            c += side
        g0 = c
        while not F.mask[r, c]:
            c += side
        c = (g0 + c) // 2
        pts = []
        while True:                                 # the open gap (mask background: really see-through)
            r -= 1
            free = [k for k in range(c - 2 * hw, c + 2 * hw + 1) if not F.mask[r, k]]
            if not free:
                break
            k0 = min(free, key=lambda k: abs(k - c))   # centre of the background run nearest to the line
            a_, b_ = k0, k0
            while not F.mask[r, a_ - 1]:
                a_ -= 1
            while not F.mask[r, b_ + 1]:
                b_ += 1
            if b_ - a_ > 40 / F.s:                      # ran out past the arm into the open background
                break
            c = (a_ + b_) // 2
            pts.append((F.z_of_row(r), abs(F.u_of_col(c))))
        n_gap = len(pts)
        while True:                                 # the contact crease: local luminance minimum
            best = min(range(c - hw, c + hw + 1), key=lambda k: lum[r, k])
            side_l = min(lum[r, best - nb:best - nb + 3].mean(), lum[r, best + nb - 2:best + nb + 1].mean())
            if side_l - lum[r, best] < PIT_CREASE_DEPTH:
                break
            c = best
            pts.append((F.z_of_row(r), abs(F.u_of_col(c))))
            r -= 1
        lines.append(np.array(pts))
        contact.append(pts[n_gap - 1][0] if n_gap else z_armpit)
    top = min(l_[-1, 0] for l_ in lines)            # symmetric body: the lower of the two tops
    zq = np.arange(z_armpit - PIT_BELOW, top + 1e-6, R)
    u = np.mean([np.interp(zq, l_[:, 0], l_[:, 1]) for l_ in lines], axis=0)
    z_contact = float(min(np.mean(contact), top))
    print("armpit crease: gap/contact line z %.1f -> %.1f (armpit row %.1f, contact from %.1f), u %.1f -> %.1f" %
          (zq[0], top, z_armpit, z_contact, u[0], u[-1]), flush=True)
    return [[float(a), float(b)] for a, b in zip(zq, u)], z_contact


def analyse(sex):
    H = C.HEIGHT[sex]
    F = C.RefView(sex, "front")
    S = C.RefView(sex, "side")
    zs = np.arange(0, H + 2, R) + R / 2
    xs = np.arange(0, 70, R) + R / 2                      # positive half
    xs_full = np.concatenate([-xs[::-1], xs])
    ys = np.arange(-40, 40, R) + R / 2

    Ff = F.resample(zs, xs_full).astype(np.float32)
    a = iu.box_blur(Ff, 1)
    Fs = (a + a[:, ::-1]) / 2 > 0.5                       # symmetrised front
    Fp = Fs[:, len(xs):]                                  # x >= 0 half
    Sw = S.resample(zs, ys)

    # crotch: highest z below 60% stature where the midline is empty
    mid_empty = ~Fp[:, 0]
    cand = np.nonzero(mid_empty & (zs < 0.6 * H) & (zs > 0.3 * H))[0]
    crotch_i = cand.max()
    z_crotch = zs[crotch_i]
    # the dark shadow under the briefs segments as background: a triangular notch that made the leg gap widen just
    # below the crotch before the thighs meet. If the upper-thigh gap widens again above its narrowest point (within
    # 15 cm below the crotch), the notch is replaced by a narrow V: the gap tapers from the narrowest point straight
    # up to the crotch (the legs join under the bulge), one smooth line with no widening.
    z_join = None
    lo = [i for i in np.nonzero((zs < z_crotch) & (zs > z_crotch - 15))[0] if Fp[i].any() and not Fp[i, 0]]
    if lo:
        first = {i: int(np.argmax(Fp[i])) for i in lo}
        k = min(lo, key=lambda i: (first[i], -zs[i]))
        above = [i for i in lo if zs[i] > zs[k]]
        if any(first[i] > first[k] + 1 for i in above):
            for i in range(k + 1, crotch_i + 1):
                t = (zs[i] - zs[k]) / max(z_crotch - zs[k], 1e-6)
                tgt = max(1, int(round(first[k] * (1 - t))))
                f_i = int(np.argmax(Fp[i])) if Fp[i].any() else Fp.shape[1]
                if f_i > tgt:
                    Fp[i, tgt:f_i] = True
            z_join = float(zs[k])
            print("crotch gap: shadow notch -> V from z=%.1f up to the crotch at %.1f" % (zs[k], z_crotch), flush=True)

    # arm runs: outer run on +x side that is not the central/leg run
    arm = {}
    for i, z in enumerate(zs):
        rr = C.runs_1d(Fp[i])
        if not rr:
            continue
        if z > z_crotch:
            others = rr[1:] if rr[0][0] == 0 else rr
        else:
            others = rr[1:]
        if others and z > 0.35 * H:
            a0, a1 = others[-1]
            arm[i] = (xs[a0] - R / 2, xs[a1 - 1] + R / 2)
    arm_rows = sorted(arm)
    z_armpit = zs[max(arm_rows)]
    z_tip = zs[min(arm_rows)]
    tip_x = np.mean(arm[min(arm_rows)])
    hand_len = C.HAND_LEN_RATIO * H

    # arm axis from rows between armpit and (tip + hand)
    pts = [(np.mean(arm[i]), zs[i]) for i in arm_rows
           if z_tip + hand_len * 1.1 < zs[i] < z_armpit - 3]
    pts = np.array(pts)
    a_, b_ = np.polyfit(pts[:, 1], pts[:, 0], 1)          # x = a z + b
    d = np.array([a_, 1.0]) / math.hypot(a_, 1.0)          # (dx, dz) pointing up the arm
    cos_al = d[1]
    # wrist = point on the arm axis, hand_len up from fingertip
    tip = np.array([a_ * z_tip + b_, z_tip])
    wrist = tip + d * hand_len
    # shoulder joint: on the axis at armpit height + ~ 0.04H
    z_sh = z_armpit + 0.045 * H
    shoulder = np.array([a_ * z_sh + b_, z_sh])

    # arm depth centre: centre of side silhouette at armpit height
    i_ap = int(np.argmin(np.abs(zs - z_armpit)))
    lr = largest_run(Sw[i_ap])
    y_arm = (ys[lr[0]] + ys[lr[1] - 1]) / 2

    # neck: narrowest central width between armpit and head top
    cw = np.array([xs[C.runs_1d(Fp[i])[0][1] - 1] if Fp[i, 0] else 0 for i in range(len(zs))])
    sel = np.nonzero((zs > z_armpit) & (zs < H * 0.93))[0]
    i_neck = sel[np.argmin(cw[sel])]
    z_neck = zs[i_neck]

    pit_line, z_contact = armpit_crease(sex, F, z_armpit)
    lm = dict(sex=sex, H=H, crotch=float(z_crotch), thigh_join=z_join, armpit=float(z_armpit),
              pit_top=float(pit_line[-1][0]), pit_contact=z_contact, pit_line=pit_line,
              neck=float(z_neck), fingertip=[float(tip[0]), float(z_tip)],
              wrist=[float(wrist[0]), float(wrist[1])], shoulder=[float(shoulder[0]), float(shoulder[1])],
              arm_dir=[float(d[0]), float(d[1])], arm_y=float(y_arm), hand_len=float(hand_len),
              front_scale=F.s, side_scale=S.s, front_cx=F.cx, side_cx=S.cx)
    lm["arm_side"] = arm_side_profile(sex, lm)
    if FOOT_CLOSEUP.get(sex):
        import foot_measure
        lm["foot"] = foot_measure.measure(sex, verbose=True)
    # the hand / wrist sit on the arm's own centre line at the wrist (side photo), not on the side silhouette's
    # mid-depth at armpit height (that put the female hand ~1.5 cm in front of the forearm)
    lm["arm_y"] = arm_yc_hy(lm, wrist[1])[0]
    lm["shoulder_y"] = arm_yc_hy(lm, z_sh)[0]
    # wrist width (front) for the hand builder
    i_w = int(np.argmin(np.abs(zs - wrist[1])))
    if i_w in arm:
        lm["wrist_w_front"] = float((arm[i_w][1] - arm[i_w][0]) * cos_al)
    return lm, zs, xs, ys, Fp, Sw, arm


def voxelise(lm, zs, xs, ys, Fp, Sw, arm):
    H = lm["H"]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    fm = lm.get("foot")                             # foot close-up measurements (foot_measure), if used
    foot_side = np.array(fm["side"]) if fm else None
    foot_plan = foot_plan_arrays(fm) if fm else None
    # ankle centre (front photo, leg run just above the foot sections): the heel is placed under it
    i_ak = int(np.argmin(np.abs(zs - (FOOT_TOP * H + 1.0))))
    a0_, a1_ = C.runs_1d(Fp[i_ak])[0]
    x_ank = (xs[a0_] + xs[a1_ - 1]) / 2
    vox = np.zeros((len(xs), len(ys), len(zs)), dtype=bool)
    feat = np.zeros_like(vox)
    d = np.array(lm["arm_dir"])
    cos_al = d[1]
    z_sh, z_w = lm["shoulder"][1], lm["wrist"][1]
    # torso half-width just below the armpit and arm size there, for the merged shoulder rows
    i_ap = int(np.argmin(np.abs(zs - lm["armpit"])))
    hx_torso_ap = xs[C.runs_1d(Fp[i_ap - 2])[0][1] - 1] + R / 2
    hy_delt = arm_yc_hy(lm, lm["armpit"])[1] * 1.05   # arm half depth at the armpit (side photo)
    # forearm half-width (cm, hand-width direction) from the hand photo, a little above the wrist crease
    hw_fore = 0.0
    hp = os.path.join(C.WORK, "hands.json")
    if os.path.exists(hp):
        E = np.array(json.load(open(hp))[lm["sex"]]["edges"])
        y_f = -0.28
        hw_fore = float(np.interp(y_f, E[:, 0], E[:, 2]) - np.interp(y_f, E[:, 0], E[:, 1])) / 2 * lm["hand_len"]
    hm = head.head_model(lm["sex"], lm)
    z_head = hm["z_men"] - 3.0
    et, eb, eout, ey = hm["ear"]
    ez, ehz, ehy = (et + eb) / 2, (et - eb) / 2, (et - eb) / 2 * 0.55
    z_el = lm["wrist"][1] + 0.45 * (z_sh - lm["wrist"][1])

    def shoulder_pad(z):
        """outward padding (cm) of the shoulder / upper arm's outer edge: the volume blur rounds the convex outer
        shoulder ~0.5 cm inside the front photo's outline (male z 127-143, female 118-136)"""
        a = np.clip((z - (lm["armpit"] - 6.0)) / 4.0, 0, 1)
        b = np.clip((lm["neck"] - 1.0 - z) / 4.0, 0, 1)
        return SHOULDER_PAD * float(a * b)

    def front_ext(z, hy_a):
        """forward extension (cm) of the upper arm's front: rises from the elbow to mid upper arm; the female's
        fades again by the armpit (biceps), the male's is held through the front deltoid to the shoulder"""
        mid = (z_el + lm["armpit"]) / 2
        if z <= z_el:
            return 0.0
        g = math.sin(math.pi / 2 * min((z - z_el) / max(mid - z_el, 1.0), 1.0))
        if z > mid:
            if FRONT_TO_SHOULDER[lm["sex"]]:
                g = 1.0 if z <= z_sh else max(0.0, 1 - (z - z_sh) / 3.0)
            else:
                g = max(0.0, math.cos(math.pi / 2 * (z - mid) / max(lm["armpit"] + 2.0 - mid, 1.0)))
        return BICEPS_FRONT * 2 * hy_a * g

    for i, z in enumerate(zs):
        if z >= z_head:
            if z > hm["z_top"]:
                continue
            g = lambda key: float(np.interp(z, hm["zs"], hm[key]))
            hx, yf, yb, ft, fw, yfr = g("hx"), g("yf"), g("yb"), g("feat"), g("feat_w"), g("yf_raw")
            if hx <= 0.2 or yb - yf <= 0.2:
                continue
            ycH = (yf + yb) / 2
            front = Y < ycH
            pf = 2.6 if z < hm["face"]["brow"] else 2.25        # rounder cranium above the brow (no boxy ridge)
            inside = np.where(front,
                              superellipse_inside(X, Y, 0, ycH, hx, (yb - yf) / 2, pf),
                              superellipse_inside(X, Y, 0, ycH, hx, (yb - yf) / 2, 2.2))
            ff = np.zeros_like(inside)
            if ft > 0.05 and fw > 0:
                if hm["dbg"]["z_sub"] < z < hm["dbg"]["z_nas"]:      # nose: wedge
                    u = (Y - yfr) / ft
                    ff |= (u >= 0) & (u <= 1.6) & (np.abs(X) <= fw * np.clip(u, 0, 1) ** 0.8)
                else:                                               # lips / chin: half-ellipse bump
                    ff |= (((X / fw) ** 2 + ((Y - yf) / ft) ** 2) <= 1) & (Y <= yf + 1.0)
            vox[:, :, i] = inside
            feat[:, :, i] = ff
            continue
        if not Fp[i].any():
            continue
        lr = largest_run(Sw[i])
        if lr is None:
            continue
        y0, y1 = ys[lr[0]] - R / 2, ys[lr[1] - 1] + R / 2
        if foot_side is not None and z < FOOT_TOP * H:
            # foot: the side close-up's single-foot profile (the body photo's front edge over the instep is the union
            # of both feet), blending back to the body photo toward the ankle
            bs = float(np.clip((FOOT_TOP * H - z) / (FOOT_TOP * H - FOOT_SIDE_FULL), 0, 1))
            y0 = (1 - bs) * y0 + bs * float(np.interp(z, foot_side[:, 0], foot_side[:, 1]))
            y1 = (1 - bs) * y1 + bs * float(np.interp(z, foot_side[:, 0], foot_side[:, 2]))
        yc, hy = (y0 + y1) / 2, (y1 - y0) / 2
        inside = np.zeros_like(X, dtype=bool)
        rr = C.runs_1d(Fp[i])
        if z > lm["crotch"]:
            if rr[0][0] == 0:   # central torso/neck/head
                hx = xs[rr[0][1] - 1] + R / 2
                p = 2.2 if z > lm["neck"] else 2.5
                if lm["armpit"] < z < lm["neck"] and hx > hx_torso_ap:
                    # merged torso+shoulder row: torso keeps armpit width, rest is deltoid
                    x_in = hx_torso_ap - 3.0
                    yc_a, hy_a = arm_yc_hy(lm, z)      # deltoid: centre and depth from the side photo
                    ext = front_ext(z, hy_a)           # front deltoid (male: held up to the shoulder)
                    yc_a -= ext / 2; hy_a += ext / 2
                    hxo = hx + shoulder_pad(z)            # outer edge padded against the blur
                    inside |= superellipse_inside(X, Y, (x_in + hxo) / 2, yc_a,
                                                  (hxo - x_in) / 2, min(hy_a * 1.05, hy), 2.0)
                    hx = hx_torso_ap
                inside |= superellipse_inside(X, Y, 0.0, yc, hx, hy, p)
        else:
            a0, a1 = rr[0]      # leg / foot
            x0, x1 = xs[a0] - R / 2, xs[a1 - 1] + R / 2
            b_ft = float(np.clip((FOOT_TOP * H - z) / (FOOT_TOP * H - FOOT_FULL), 0, 1))
            if b_ft > 0:
                inside |= foot_section(X, Y, x0, x1, y0, y1, b_ft, foot_plan, x_ank)
            else:
                inside |= superellipse_inside(X, Y, (x0 + x1) / 2, yc, (x1 - x0) / 2, hy, 2.2)
            if z > lm["crotch"] - 7:
                # blend zone under the crotch: pelvis-like section, clipped to the leg columns
                pel = superellipse_inside(X, Y, 0.0, yc, x1, hy, 2.5) & (X >= x0)
                inside |= pel
        if i in arm:
            x0, x1 = arm[i]
            t = np.clip((z_sh - z) / max(z_sh - z_w, 1), 0, 1)
            k = np.interp(t, [0, 0.45, 0.75, 1.0], [1.0, 1.0, 1.15, 1.45])
            hxa = (x1 - x0) / 2
            yc_a, hya = arm_yc_hy(lm, z)            # centre and depth from the side photo (wider to the shoulder)
            # biceps: the side-photo front edge is the shadow line where the arm overlaps the chest, a bit behind
            # the front of the biceps / front deltoid. Push the front out (front_ext)
            ext = front_ext(z, hya)
            yc_a -= ext / 2; hya += ext / 2
            # never thinner than the width-based estimate: the side-photo edges run inside the forearm (hip and
            # hand edges nearby), which left the forearm and wrist too thin
            hya = max(hya, hxa * cos_al * k)
            if hw_fore > 0:   # lower forearm: ease the hand-width depth toward the hand photo's forearm width
                ramp = float(np.clip((t - 0.55) / 0.3, 0, 1))
                hya = max(hya, hw_fore * ramp + hya * (1 - ramp))
            pad = shoulder_pad(z)                     # upper arm near the shoulder: outer edge padded
            inside |= superellipse_inside(X, Y, (x0 + x1 + pad) / 2, yc_a, hxa + pad / 2, hya, 2.0)
        vox[:, :, i] = inside
    # mirror to full width, smooth the body volume (rounds section transitions), add crisp features
    orig = np.concatenate([vox[::-1], vox], axis=0)
    full = orig.astype(np.float32)
    for _ in range(2):
        full = blur3(full, 3)
    # feet: only a light blur (the full one rounded off ~1.5 cm of the toe tip and heel and lifted the sole edges)
    if FOOT_BLUR_R:
        light = blur3(orig.astype(np.float32), FOOT_BLUR_R)
        # only on the foot itself (full below FOOT_BLUR_TOP - 4 cm): a handover at the ankle left a ridge there, the
        # lightly blurred part staying ~0.3-0.5 cm fuller than the leg above
        wf = np.clip((FOOT_BLUR_TOP - zs) / 4.0, 0, 1)[None, None, :]
        full = full * (1 - wf) + light * wf
    # shoulder: the deltoid block is unioned onto the torso section, and the seam between them stays a ridge
    # (bumpy top of the shoulder join). Blend in a stronger blur there (SHOULDER_BLUR passes).
    if SHOULDER_BLUR:
        sm = full.copy()
        for _ in range(SHOULDER_BLUR):
            sm = blur3(sm, 3)
        xf = np.abs(np.concatenate([-xs[::-1], xs]))
        wx = np.clip((xf - (hx_torso_ap - 8.0)) / 4.0, 0, 1)
        wz = np.clip((zs - (lm["armpit"] - 6.0)) / 4.0, 0, 1) * np.clip((lm["neck"] - 2.0 - zs) / 4.0, 0, 1)
        wgt = wx[:, None, None] * wz[None, None, :]
        full = full * (1 - wgt) + sm * wgt
    full = full > 0.5
    # keep the legs apart: the blur closes thigh gaps narrower than ~2 cm (fused inner thighs + an enclosed
    # window under the crotch). Re-open the gap between the legs at every height where the front photo shows one.
    nxh = full.shape[0] // 2                      # index of the first x >= 0 column
    hgs = {}
    # gaps narrower than ~1 cm vanish in the 5 mm grid (the female thighs nearly touch for ~5 cm under the crotch,
    # so those rows read as joined): measure the photo gap at full resolution too
    F_ = C.RefView(lm["sex"], "front")
    c_mid = int(round(F_.col_of_u(0.0)))
    def photo_half_gap(z):
        row = F_.mask[int(round(F_.row_of_z(z)))]
        if row[c_mid]:
            return None
        l_, r_ = c_mid, c_mid
        while l_ > 0 and not row[l_]:
            l_ -= 1
        while r_ < len(row) - 1 and not row[r_]:
            r_ += 1
        return (r_ - l_ - 1) * F_.s / 2
    # narrowest photo gap within 8 cm under the crotch (the near-touching thighs) and its height
    _pg = [(photo_half_gap(z), z) for z in np.arange(lm["crotch"], lm["crotch"] - 8, -R)]
    g_pinch = min((g for g, z in _pg if g is not None), default=0.0)
    z_pinch = max((z for g, z in _pg if g is not None and g <= g_pinch + 0.05), default=lm["crotch"])
    for i in range(len(zs)):
        if zs[i] > lm["crotch"] + 1.0 or not Fp[i].any():    # up to the photo's apex (above the grid crotch)
            continue
        if zs[i] >= lm["crotch"] and lm.get("thigh_join"):
            continue
        g_ph = photo_half_gap(zs[i]) if zs[i] > lm["crotch"] - 15 else None
        if Fp[i, 0] and g_ph is None:
            continue
        if not lm.get("thigh_join") and g_ph is not None:
            # no V: follow the photo's teardrop (wider right under the crotch, then the near-touching thighs),
            # with a 6 mm half-gap floor so the low-poly keeps the legs apart
            ease = min(max((lm["crotch"] - zs[i]) / 2.5, 0.0), 1.0)
            # + the photo's widening over the pinch right under the crotch (the voxel floor hides it otherwise)
            hgs[i] = min(max(g_ph, 0.6 * min(1.0, 3 * ease)) + (1.5 * max(g_ph - g_pinch, 0.0) if zs[i] > z_pinch else 0.0), 1.5)
            if not Fp[i, 0]:
                hgs[i] = max(hgs[i], xs[int(np.argmax(Fp[i]))] - R / 2)
            continue
        if Fp[i, 0]:
            continue
        first = int(np.argmax(Fp[i]))             # first solid column on the +x side = inner edge of the leg
        # half gap (cm) from the photo, at least ~9 mm (eased in over 2.5 cm below the crotch) so the crotch
        # underside arches smoothly into the inner thighs instead of a pinched slot
        # (over the whole V when the crotch notch was replaced, so the floor does not turn the V into a slot)
        l_ease = lm["crotch"] - lm["thigh_join"] if lm.get("thigh_join") else 2.5
        ease = min(max((lm["crotch"] - zs[i]) / l_ease, 0.0), 1.0)
        # V (crotch notch replaced): straight-sided taper to the apex; otherwise a rounded arch
        hgs[i] = max(xs[first] - R / 2, 0.45 * min(1.0, 3 * ease), 1.1 * ease if lm.get("thigh_join") else 0.9 * ease ** 0.5)
    for i, hg in hgs.items():
        ncol = int(np.ceil(hg / R))
        full[nxh - ncol:nxh + ncol, :, i] = False
        # rows built with the pelvis-like section (7 cm under the crotch, clipped flat at the leg): square inner-thigh
        # corners at the front and back. Round them with a GAP_FILLET radius, like the leg sections just below.
        if not lm.get("thigh_join") and zs[i] > lm["crotch"] - 7:
            col = full[nxh + ncol, :, i]
            if col.any():
                j0, j1 = np.nonzero(col)[0][[0, -1]]
                for jy in range(j0, j1 + 1):
                    dy = min(jy - j0, j1 - jy) * R + R / 2
                    if dy < GAP_FILLET:
                        extra = GAP_FILLET - math.sqrt(GAP_FILLET ** 2 - (GAP_FILLET - dy) ** 2)
                        nc = int(np.ceil((hg + extra) / R))
                        full[nxh - nc:nxh + nc, jy, i] = False
    # armpit: the per-row sections fuse arm and torso above the last row where the photo shows them apart (the
    # deltoid block overlaps the torso, and the blur closes the narrow top of the gap). In the photo the arm lies
    # against the chest up to the top of the contact crease. Cut them apart along the arm/torso line (pit_line):
    # below the armpit row the photo gap at full depth, above it a PIT_SLIT slit through the arm's depth only,
    # tapering to nothing at the crease top (the armpit vault). The low-poly closes the slit to contact.
    zl = np.array([p_[0] for p_ in lm["pit_line"]]); ul = np.array([p_[1] for p_ in lm["pit_line"]])
    z_top = lm["pit_top"]
    n_slit = 0
    for i, z in enumerate(zs):
        if not (zl[0] <= z <= z_top):
            continue
        xs_ = float(np.interp(z, zl, ul))
        if z <= lm["armpit"]:
            # open gap: the photo's gap (torso edge to arm) at all depths; where it is narrower than the slit,
            # widen it to PIT_SLIT only through the arm's depth (widening at all depths cut a groove up the
            # front/back of the torso side)
            rr = C.runs_1d(Fp[i])
            if rr and rr[0][0] == 0 and len(rr) > 1:
                g0, g1 = xs[rr[0][1] - 1] + R / 2, xs[rr[1][0]] - R / 2
                for c in np.nonzero((xs > g0) & (xs < g1))[0]:
                    full[nxh + c, :, i] = False
                    full[nxh - 1 - c, :, i] = False
            gx0, gx1 = xs_ - PIT_SLIT / 2, xs_ + PIT_SLIT / 2
            yca, hya_ = arm_yc_hy(lm, z)
            ysel = np.abs(ys - yca) <= hy_delt
        else:
            t = (z - lm["armpit"]) / max(z_top - lm["armpit"], 1e-6)
            hy_s = hy_delt * math.sqrt(max(0.0, 1 - t * t))
            if hy_s < R:
                continue
            gx0, gx1 = xs_ - PIT_SLIT / 2, xs_ + PIT_SLIT / 2
            ysel = np.abs(ys - arm_yc_hy(lm, z)[0]) <= hy_s
        cs = np.nonzero((xs > gx0) & (xs < gx1))[0]
        for c in cs:
            for xi in (nxh + c, nxh - 1 - c):
                full[xi, ysel, i] = False
        n_slit += 1
    lm["pit_hy"] = float(hy_delt)                  # slit half depth at the armpit row (tapers to 0 at pit_top)
    print("armpit slit: %d rows, z %.1f -> %.1f, half depth %.1f cm" % (n_slit, zl[0], z_top, hy_delt), flush=True)
    # head: a gentler volume blur (r=2) instead of none - removes the slice-to-slice ripples / dips of the
    # per-height sections. Profile (fit_profile) and width (fit_width) are restored on the hull afterwards,
    # and nose/lip/chin feature voxels are added after this step, so they stay sharp.
    k_head = int(np.searchsorted(zs, z_head + 2.0))
    hv = orig[:, :, k_head - 8:].astype(np.float32)
    for _ in range(2):
        hv = blur3(hv, 2)
    full[:, :, k_head:] = (hv > 0.5)[:, :, 8:]
    full |= np.concatenate([feat[::-1], feat], axis=0)
    # male bulge: the per-height sections give a flat-fronted pelvis (front level from x=0 to ~3 cm), which the
    # low-poly smooths into a dip. Where the side photo's front stands clearly ahead of the thigh line below the
    # crotch (the bulge, ~86-91 cm on the male), add a rounded midline volume: front on the side photo's
    # silhouette, receding toward the sides, its height profile following the photo's front edge.
    if lm["sex"] == "male":
        xs_c = np.concatenate([-xs[::-1], xs])
        Xc, Yc = np.meshgrid(xs_c, ys, indexing="ij")
        def side_front(i):
            lr = largest_run(Sw[i])
            return None if lr is None else ys[lr[0]] - R / 2
        i_ap = int(np.argmin(np.abs(zs - (lm.get("thigh_join") or lm["crotch"]))))
        y_thigh = side_front(i_ap)                     # thigh front where the thighs meet
        rows = [i for i, z in enumerate(zs) if lm["crotch"] < z < lm["crotch"] + BULGE_H and side_front(i) is not None
                and side_front(i) < y_thigh - 0.4]
        # keep only the lowest connected run (the bulge, not the belly above it)
        run = []
        for i in sorted(rows):
            if run and i != run[-1] + 1:
                break
            run.append(i)
        for i in run:
            depth = y_thigh - side_front(i)              # how far it stands out (cm)
            y_front = side_front(i) - BULGE_PAD          # padded: hull smoothing + low-poly chords take it back
            wz = BULGE_W * min(1.0, depth / 1.0) ** 0.5
            u = Xc / wz
            yf_x = y_front + BULGE_D * (1 - np.sqrt(np.clip(1 - u * u, 0, 1)))   # recedes toward the sides
            full[:, :, i] |= (np.abs(u) < 1) & (Yc >= yf_x) & (Yc <= y_front + BULGE_D + 1.0)
        if run:
            print("male bulge: z %.1f-%.1f, max %.1f cm ahead of the thigh line" %
                  (zs[run[0]], zs[run[-1]], max(y_thigh - side_front(i) for i in run)), flush=True)
    # cut hands off along the plane perpendicular to the arm axis through the wrist
    xs_f = np.concatenate([-xs[::-1], xs])
    Xg, Zg = np.meshgrid(np.abs(xs_f), zs, indexing="ij")
    w = np.array(lm["wrist"])
    below = ((Xg - w[0]) * d[0] + (Zg - w[1]) * d[1]) < 0
    below &= Xg > w[0] - 15     # only near the arm, never legs/torso
    full[below[:, None, :].repeat(len(ys), 1)] = False
    x_origin = -xs[-1] - R / 2
    return full, np.array([x_origin, ys[0] - R / 2, zs[0] - R / 2])


def voxels_to_mesh(name, vox, origin, res):
    nx, ny, nz = vox.shape
    P = np.pad(vox, 1)
    L = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    quads = []
    # x faces at lattice i (0..nx), cell j,k
    A = P[1:, 1:-1, 1:-1]; B = P[:-1, 1:-1, 1:-1]
    for sign, m in ((1, B & ~A), (-1, A & ~B)):
        i, j, k = np.nonzero(m)
        q = np.stack([L(i, j, k), L(i, j + 1, k), L(i, j + 1, k + 1), L(i, j, k + 1)], 1)
        quads.append(q if sign > 0 else q[:, ::-1])
    A = P[1:-1, 1:, 1:-1]; B = P[1:-1, :-1, 1:-1]
    for sign, m in ((1, B & ~A), (-1, A & ~B)):
        i, j, k = np.nonzero(m)
        q = np.stack([L(i, j, k), L(i, j, k + 1), L(i + 1, j, k + 1), L(i + 1, j, k)], 1)
        quads.append(q if sign > 0 else q[:, ::-1])
    A = P[1:-1, 1:-1, 1:]; B = P[1:-1, 1:-1, :-1]
    for sign, m in ((1, B & ~A), (-1, A & ~B)):
        i, j, k = np.nonzero(m)
        q = np.stack([L(i, j, k), L(i + 1, j, k), L(i + 1, j + 1, k), L(i, j + 1, k)], 1)
        quads.append(q if sign > 0 else q[:, ::-1])
    quads = np.concatenate(quads)
    used, inv = np.unique(quads, return_inverse=True)
    faces = inv.reshape(-1, 4)
    k = used % (nz + 1); t = used // (nz + 1); j = t % (ny + 1); i = t // (ny + 1)
    co = (np.stack([i, j, k], 1) * res + origin) * 0.01      # -> metres
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces.tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def apply_all(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)


def fit_profile(ob, lm, passes=2):
    """Voxelising + smoothing rounds the nose tip and fills the corner under the nose. Measure the hull's
    centre-line profile and push the front of the face onto the reference profile (head_side), fading out
    sideways over the nose width (wider elsewhere)."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    hm = head.head_model(lm["sex"], lm)
    d = hm["dbg"]
    z0, z1 = hm["z_men"] - 1.5, d["z_nas"] + 3.0
    zg = np.arange(z0, z1, 0.1)
    ref = np.interp(zg, hm["zs"], hm["yf_raw"])
    nose = (zg > d["z_sub"] - 0.6) & (zg < d["z_nas"] + 0.3)
    w = np.where(nose, np.maximum(np.interp(zg, hm["zs"], hm["feat_w"]) * 1.35, 0.9), 2.6)
    w = np.convolve(np.pad(w, 5, mode="edge"), np.ones(11) / 11, mode="valid")     # smooth width changes
    for it in range(passes):
        bm = bmesh.new(); bm.from_mesh(ob.data)
        tree = BVHTree.FromBMesh(bm)
        cur = np.array([(tree.ray_cast(Vector((0.0, 0.0, z * 0.01)), Vector((0, -1, 0)))[0] or Vector((0, np.nan, 0))).y * 100
                        for z in zg])
        delta = np.nan_to_num(ref - cur)                       # + = push back, - = pull forward
        delta = np.convolve(np.pad(delta, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        moved = 0
        for v in bm.verts:
            zc = v.co.z * 100
            if not (z0 < zc < z1):
                continue
            yc = v.co.y * 100
            r = float(np.interp(zc, zg, ref))
            if yc > r + 3.0:                                   # only the front surface of the face
                continue
            ww = float(np.interp(zc, zg, w))
            f = max(0.0, 1.0 - (abs(v.co.x * 100) / ww) ** 2) ** 1.5
            if f <= 0:
                continue
            tz = min(1.0, (zc - z0) / 1.0, (z1 - zc) / 1.0)    # fade at the ends of the z band
            v.co.y += float(np.interp(zc, zg, delta)) * f * max(tz, 0) * 0.01
            moved += 1
        bm.to_mesh(ob.data); bm.free()
        i_tip = int(np.argmin(np.abs(zg - d["z_nose"])))
        print(f"profile fit pass {it}: moved {moved} verts, tip error before {delta[i_tip] * 10:+.1f} mm", flush=True)


def fit_width(ob, lm, passes=3):
    """Side silhouette of the skull above the ears: measure the hull's half-width per height and scale the
    sides (x) onto the smooth target curve head_model()['hx']. Removes the S-shaped dip/bulge that smoothing
    leaves where the side-photo depth changes quickly (hair volume at the back)."""
    import bmesh
    hm = head.head_model(lm["sex"], lm)
    d = hm["dbg"]
    z0 = d["ear_top"] - 1.0                     # start just below the ear top (ears are not in the hull)
    z1 = hm["z_top"] - 1.0                      # stop just before the top (bald skull)
    zg = np.arange(z0, z1, 0.25)
    tgt = np.interp(zg, hm["zs"], hm["hx"])
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    yfz = np.interp(zg, hm["zs"], hm["yf"]); ybz = np.interp(zg, hm["zs"], hm["yb"])
    for it in range(passes):
        bm = bmesh.new(); bm.from_mesh(ob.data)
        tree = BVHTree.FromBMesh(bm)
        cur = np.zeros_like(zg)
        for i, z in enumerate(zg):      # widest point of the section: rays outward from the mid-plane
            best = 0.0
            for y in np.linspace(yfz[i], ybz[i], 24):
                hit = tree.ray_cast(Vector((0.0, y * 0.01, z * 0.01)), Vector((1, 0, 0)))[0]
                if hit is not None:
                    best = max(best, hit.x * 100)
            cur[i] = best if best > 0 else tgt[i]
        k = np.ones(3) / 3
        cur_s = np.convolve(np.pad(cur, 1, mode="edge"), k, mode="valid")
        scale = np.clip(tgt / np.maximum(cur_s, 1e-3), 0.9, 1.1)
        err = float(np.max(np.abs(cur_s - tgt))) * 10
        for v in bm.verts:
            zc = v.co.z * 100
            if not (z0 - 1.5 < zc < z1 + 0.8):
                continue
            # fade in/out over 1.5 cm below z0 and 0.8 cm above z1 so the change never makes a new step
            w = min(1.0, (zc - (z0 - 1.5)) / 1.5, (z1 + 0.8 - zc) / 0.8)
            sc = float(np.interp(zc, zg, scale))
            v.co.x *= 1.0 + (sc - 1.0) * max(w, 0.0)
        bm.to_mesh(ob.data); bm.free()
        print(f"width fit pass {it}: max error before {err:.1f} mm", flush=True)


def keep_largest_island(ob):
    """Delete every loose part except the largest (QuadriFlow hangs on tiny islands)."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data)
    seen, islands = set(), []
    for v0 in bm.verts:
        if v0 in seen:
            continue
        stack, isl = [v0], []
        seen.add(v0)
        while stack:
            v = stack.pop(); isl.append(v)
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in seen:
                    seen.add(o); stack.append(o)
        islands.append(isl)
    islands.sort(key=len, reverse=True)
    drop = [v for isl in islands[1:] for v in isl]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
    print("islands:", len(islands), "dropped verts:", len(drop), flush=True)
    bm.to_mesh(ob.data); bm.free()


def build(sex):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lm, zs, xs, ys, Fp, Sw, arm = analyse(sex)
    vox, origin = voxelise(lm, zs, xs, ys, Fp, Sw, arm)
    ob = voxels_to_mesh(f"{sex}_hull", vox, origin, R)
    m = ob.modifiers.new("remesh", "REMESH"); m.mode = "VOXEL"; m.voxel_size = 0.006
    m = ob.modifiers.new("smooth", "SMOOTH"); m.factor = 0.8; m.iterations = 6
    apply_all(ob)
    keep_largest_island(ob)
    fit_profile(ob, lm)
    fit_width(ob, lm)
    for p in ob.data.polygons:
        p.use_smooth = True
    print(sex, "hull faces:", len(ob.data.polygons), "landmarks:", json.dumps(lm), flush=True)
    json.dump(lm, open(os.path.join(C.WORK, f"{sex}_landmarks.json"), "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.WORK, f"{sex}_hull.blend"))


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["male", "female"]
    for s in args:
        build(s)
