"""Procedural hand: box-modelled cage (palm + 4 fingers + thumb) -> Catmull-Clark level 1.

Local frame (cm): x across palm (+ = thumb side), y along hand (0 = wrist, + to fingertips), z dorsal (+ = back of hand).
Built as a LEFT hand. Returns bmesh in local coords and the indices of the wrist boundary loop.
"""
import math
import bmesh
import numpy as np
from mathutils import Vector

THUMB_ROLL = -50.0   # degrees around the thumb axis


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


def build_hand(meas, hand_len, sex):
    L = hand_len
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
    t_wrist = 0.20 if sex == "male" else 0.185
    ww = meas["wrist_w"]
    pw_lo, pw_hi = meas["palm"][0], meas["palm"][1]
    # palm rings: y, half-thickness, x-range scale
    rings_def = [
        (0.00, t_wrist / 2, (-ww / 2 * 0.98, ww / 2 * 0.98)),
        (0.12, t_palm_m / 2 * 1.08, (pw_lo * 0.95, pw_lo * 0.95 + (bx[4] - bx[0]) * 1.08)),
        (0.30, t_palm_m / 2, (pw_lo * 1.0, bx[4] + 0.03)),
        (None, t_palm_k / 2, None),     # knuckle ring (per-vertex y)
    ]
    rings = []
    for j, (y, ht, xr) in enumerate(rings_def):
        if y is None:
            xs, ys = bx, by
        else:
            x0, x1 = xr
            # keep the same relative column spacing as the knuckle ring
            rel = [(b - bx[0]) / (bx[4] - bx[0]) for b in bx]
            xs = [x0 + r * (x1 - x0) for r in rel]
            ys = [y] * 5
        top = [bm.verts.new((xs[i] * L, ys[i] * L, ht * L * (0.85 if i in (0, 4) else 1.0))) for i in range(5)]
        bot = [bm.verts.new((xs[i] * L, ys[i] * L, -ht * L * (0.85 if i in (0, 4) else 1.0))) for i in range(5)]
        rings.append(top + bot[::-1])
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(10):
            bm.faces.new((a[i], a[(i + 1) % 10], b[(i + 1) % 10], b[i]))
    wrist_loop = rings[0]
    K = rings[-1]          # top: K[0..4] ; bottom: K[9..5] (x ascending)
    top_k = K[:5]
    bot_k = [K[9], K[8], K[7], K[6], K[5]]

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
        s_list = [0.16, 0.36, 0.48, 0.66, 0.78, 0.93]
        cs, hw, ht, axs, azs = [], [], [], [], []
        flen = tip_y - y0
        for s in s_list:
            y = y0 + s * flen
            x, w = _interp_poly(f, min(y, tip_y - 0.02))
            curl = -0.05 * s * s           # slight natural flexion toward the palm
            c = Vector((x * L, y * L, curl * L))
            w = max(w, 0.055) if s < 0.95 else w
            wt = w * (0.92 if s < 0.9 else 0.8)
            cs.append(c)
            hw.append(w / 2 * L * 1.12)
            ht.append(wt / 2 * L * 1.12)
            axs.append(Vector((1, 0, 0)))
            azs.append(Z)
        # small end ring right at the tip so the subdivided cap reaches the fingertip
        cs.append(Vector((tip_x * L, (tip_y + 0.004) * L, -0.05 * L)))
        hw.append(hw[-1] * 0.55); ht.append(ht[-1] * 0.5)
        axs.append(Vector((1, 0, 0))); azs.append(Z)
        base_ring = [top_k[k], top_k[k + 1], bot_k[k + 1], bot_k[k]]
        tube(base_ring, cs, hw, ht, axs, azs, 1)

    # ---- thumb: attaches to the +x side face between palm rings 1 and 2
    r1, r2 = rings[1], rings[2]
    # +x side verts: top index 4, bottom index 5 (bot reversed => index 5 is x-max bottom)
    side_face = [f for f in bm.faces if set(f.verts) == {r1[4], r2[4], r1[5], r2[5]}][0]
    bm.faces.remove(side_face)
    base_ring = [r2[4], r1[4], r1[5], r2[5]]   # (-ax,+az) (+ax,+az) (+ax,-az) (-ax,-az)
    th = meas["thumb"]
    tip = Vector((th[0][0] * L, th[0][1] * L, -0.07 * L))
    web = Vector((th[-1][0] * L, th[-1][1] * L, -0.05 * L))
    start = (r1[4].co + r2[4].co + r1[5].co + r2[5].co) / 4
    d = (tip - start).normalized()
    from mathutils import Quaternion
    Y = Vector((0, 1, 0))
    ax = (-Y - d * d.dot(-Y)).normalized()
    az = ax.cross(d).normalized()
    q = Quaternion(d, math.radians(THUMB_ROLL))   # pronate the thumb so the nail faces outward
    ax, az = q @ ax, q @ az
    cs, hw, ht = [], [], []
    for s, wfac in ((0.28, 1.25), (0.5, 1.0), (0.66, 1.0), (0.8, 0.95), (0.93, 0.82), (1.0, 0.45)):
        c = start.lerp(tip, s)
        if s < 0.5:
            c = c.lerp(web, 0.25)
        w = th[-1][2] * 0.85 * wfac
        cs.append(c); hw.append(w / 2 * L * 1.12); ht.append(w * 0.85 / 2 * L * 1.12)
    tube(base_ring, cs, hw, ht, [ax] * 6, [az] * 6, 1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Catmull-Clark level 1 via bmesh: subdivide + smooth approximation -> use modifier later instead
    return bm, wrist_loop
