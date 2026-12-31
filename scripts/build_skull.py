"""Skull: the head's sides moved in from the ear's middle to its top (seen from the front: a slightly narrower skull
silhouette there), in the three outputs (run after build_rig.py, before build_nose.py).

  blender -b --factory-startup -P scripts/build_skull.py

Per sex, on the skin (no new vertices; profile_fit.run with an empty region keeps the three files' topology and makes
base_shared's Basis / Body_Sex): the sides move in towards the centre plane by NARROW, fully from NARROW_FULL over the
ear's middle to its top (the ear mesh's, point attribute "ear"), faded out over NARROW_FADE below and above, and
capped so the silhouette never narrows going up; only the outer part of each height (|x| from NARROW_OUT[0] of the
skull's half-width there, full from NARROW_OUT[1]) and behind the face (y from NARROW_Y[0] cm, full from NARROW_Y[1]),
so the face does not move. Each ear moves in as one piece, by the mean move of the skin round its root.
Then the whole skull above the ears: its width scaled by 1 - SCALE_X (faded in over SCALE_FADE from the ear's top; the
face only from the brow up) and stretched up from the ear's top so its top rises by LIFT (soft start: LIFT_SOFT).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import profile_fit as PF  # noqa: E402
from mathutils import Vector  # noqa: E402

NARROW = {"male": 0.3, "female": 0.3}    # cm: each side moved in
NARROW_FADE = (3.5, 2.0)    # cm: the fade below / above the full band (long below: the skull widens only slowly
                            # there, a short fade would pinch a waist into the silhouette)
NARROW_FULL = 0.5           # cm: the full band from this over the ear's middle to the ear's top
NARROW_OUT = (0.6, 0.85)    # of the skull's half-width at the height: none inside the first, full from the second
NARROW_Y = (-4.0, -1.0)     # cm (y: back): none in front of the first, full behind the second
ROOT = 1.0                  # cm: the skin within this of an ear's vertices is its root
SCALE_X = {"male": 0.03, "female": 0.03}  # the skull above the ears narrowed by this fraction of its width
SCALE_FADE = 2.0            # cm: ... faded in over this from the ear's top (the face: only from the brow up)
LIFT = {"male": 0.5, "female": -0.5}     # cm: the skull above the ears stretched up, its top raised by this (< 0:
                                         # squashed down, its top lowered)
LIFT_SOFT = 0.3             # the stretch's soft start (fraction of the ear-top-to-top height)
SIDE_LINE = {"male": 0.0, "female": 1.0}  # last, the silhouette from the front between the jaw under the ear and the
                            # skull over it (SIDE_LINE_Z) moved this fraction of the way onto a smooth curve (cubic: the
                            # half-widths and slopes at both ends kept): no bulge under the ear lobe, no waist at the ear
SIDE_LINE_Z = (2.5, 0.5)    # cm under the ear's bottom (on the lower jaw) / over its top
SIDE_LINE_SLOPE = 1.0       # cm: the end slopes measured over this


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def fit_sex(bm, sex, prof):
    nar, sx, lift = NARROW.get(sex, 0.0), SCALE_X.get(sex, 0.0), LIFT.get(sex, 0.0)
    if nar <= 0 and sx <= 0 and lift == 0 and SIDE_LINE.get(sex, 0.0) <= 0:
        print("%s: skull unchanged" % sex, flush=True)
        return 0.0, 0
    bm.verts.ensure_lookup_table()
    skin = PF.skin_mask(bm)
    P = np.array([v.co for v in bm.verts]) * 100
    ear_l = bm.verts.layers.int.get("ear")
    ear = np.array([v[ear_l] > 0 for v in bm.verts]) if ear_l is not None else np.zeros(len(P), bool)
    e_z = P[ear, 2]
    z_mid, z_top = 0.5 * (e_z.min() + e_z.max()), e_z.max()
    skull = skin & ~ear & (P[:, 2] > z_mid + NARROW_FULL - NARROW_FADE[0] - 1) & (P[:, 2] < z_top + NARROW_FADE[1] + 1)
    # the skull's half-width per height (where its edges cross it), for the outer-part weight
    zb = np.arange(z_mid + NARROW_FULL - NARROW_FADE[0] - 1, z_top + NARROW_FADE[1] + 1, 0.2)
    E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
    E = E[skull[E[:, 0]] & skull[E[:, 1]]]
    za, zc, xa, xc = P[E[:, 0], 2], P[E[:, 1], 2], np.abs(P[E[:, 0], 0]), np.abs(P[E[:, 1], 0])

    def width(Q):
        out = np.zeros(len(zb))
        for i, z in enumerate(zb):
            m = (np.minimum(za, zc) <= z) & (np.maximum(za, zc) > z)
            t = (z - za[m]) / (zc[m] - za[m])
            out[i] = (xa[m] + t * (xc[m] - xa[m])).max(initial=0.0)
        return out
    w = width(P)
    z_full = z_mid + NARROW_FULL
    z_lo = z_full - NARROW_FADE[0]

    def band_of(z):
        return smoothstep((z - z_lo) / NARROW_FADE[0]) * smoothstep(((z_top + NARROW_FADE[1]) - z) / NARROW_FADE[1])
    # the move per height, capped so the silhouette never narrows going up (no waist where the skull widens slowly)
    wn = w - nar * band_of(zb)
    up = zb >= z_lo
    wn[up] = np.maximum.accumulate(wn[up])
    band = np.interp(P[:, 2], zb, np.clip(w - wn, 0, None)) / max(nar, 1e-6)
    rel = np.abs(P[:, 0]) / np.maximum(np.interp(P[:, 2], zb, w), 1e-3)
    outer = smoothstep((rel - NARROW_OUT[0]) / (NARROW_OUT[1] - NARROW_OUT[0]))
    back = smoothstep((P[:, 1] - NARROW_Y[0]) / (NARROW_Y[1] - NARROW_Y[0]))
    D = np.zeros_like(P)
    D[:, 0] = -np.sign(P[:, 0]) * nar * band * outer * back if nar > 0 else 0.0
    D[~skull] = 0
    for side in (-1, 1):            # each ear as one piece: the mean move of the skin round its root
        e = ear & (np.sign(P[:, 0]) == side)
        if not e.any():
            continue
        near = skull & (np.sign(P[:, 0]) == side)
        dist = np.min(np.linalg.norm(P[near][:, None, :] - P[e][None, ::4, :], axis=2), axis=1)
        root = np.flatnonzero(near)[dist < ROOT]
        D[e, 0] = D[root, 0].mean() if len(root) else 0.0
    # the whole skull above the ears: a little narrower (x scaled) and higher (stretched up from the ear's top)
    Q = P + D
    crown = Q[skin, 2].max()
    above = skin & ~ear & (Q[:, 2] > z_top - 1)
    face_ok = np.maximum(back, smoothstep((Q[:, 2] - (prof["brow"] + 0.3)) / 1.5))
    D[above, 0] -= sx * Q[above, 0] * smoothstep((Q[above, 2] - z_top) / SCALE_FADE) * face_ok[above]
    t = np.clip((Q[:, 2] - z_top) / (crown - z_top), 0, 1)
    a = LIFT_SOFT
    ramp = np.where(t < a, t * t / (2 * a), t - a / 2) / (1 - a / 2)
    D[above, 2] += lift * ramp[above]
    # the side silhouette from the jaw under the ear to the skull over it: onto a smooth curve (SIDE_LINE)
    sl = SIDE_LINE.get(sex, 0.0)
    if sl > 0:
        Q = P + D
        z_a, z_b = e_z.min() - SIDE_LINE_Z[0], z_top + SIDE_LINE_Z[1]
        zs = np.arange(z_a - 2.0, z_b + 2.0, 0.1)
        sk = skin & ~ear & (Q[:, 2] > zs[0] - 1) & (Q[:, 2] < zs[-1] + 1) & (Q[:, 1] > NARROW_Y[0])
        E2 = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
        E2 = E2[sk[E2[:, 0]] & sk[E2[:, 1]]]

        def width2(R):
            za_, zc_ = R[E2[:, 0], 2], R[E2[:, 1], 2]
            xa_, xc_ = np.abs(R[E2[:, 0], 0]), np.abs(R[E2[:, 1], 0])
            out = np.zeros(len(zs))
            for i, z in enumerate(zs):
                m = (np.minimum(za_, zc_) <= z) & (np.maximum(za_, zc_) > z)
                t = (z - za_[m]) / (zc_[m] - za_[m])
                out[i] = (xa_[m] + t * (xc_[m] - xa_[m])).max(initial=0.0)
            return out
        ws = width2(Q)
        g = np.exp(-0.5 * ((zs[:, None] - zs[None, :]) / 0.3) ** 2)
        ws_s = (g @ ws) / g.sum(1)                              # (lightly smoothed: the edge crossings are uneven)
        wa, wb = np.interp(z_a, zs, ws_s), np.interp(z_b, zs, ws_s)
        h = SIDE_LINE_SLOPE
        ma = (wa - np.interp(z_a - h, zs, ws_s)) / h            # the slopes going in from outside the span
        mb = (np.interp(z_b + h, zs, ws_s) - wb) / h
        L = z_b - z_a
        t = np.clip((zs - z_a) / L, 0, 1)
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        curve = h00 * wa + h10 * L * ma + h01 * wb + h11 * L * mb
        inside = (zs > z_a) & (zs < z_b)
        dw = np.where(inside, sl * (curve - ws_s), 0.0)
        rel = np.abs(Q[:, 0]) / np.maximum(np.interp(Q[:, 2], zs, ws_s), 1e-3)
        outer2 = smoothstep((rel - NARROW_OUT[0]) / (NARROW_OUT[1] - NARROW_OUT[0]))
        back2 = smoothstep((Q[:, 1] - NARROW_Y[0]) / (NARROW_Y[1] - NARROW_Y[0]))
        Ds = np.zeros_like(P)
        Ds[:, 0] = np.sign(Q[:, 0]) * np.interp(Q[:, 2], zs, dw) * outer2 * back2
        Ds[~sk] = 0
        for side in (-1, 1):            # each ear as one piece: the mean move of the skin round its root
            e = ear & (np.sign(P[:, 0]) == side)
            if not e.any():
                continue
            near = sk & (np.sign(P[:, 0]) == side)
            dist = np.min(np.linalg.norm(Q[near][:, None, :] - Q[e][None, ::4, :], axis=2), axis=1)
            root = np.flatnonzero(near)[dist < ROOT]
            Ds[e, 0] = Ds[root, 0].mean() if len(root) else 0.0
        D = D + Ds
        w3 = width2(P + D)
        zz = np.arange(np.ceil(z_a), z_b + 0.01, 0.5)
        print("%s side line z %.1f-%.1f: half-width before / curve / after %s; ears out by %.2f cm" % (
            sex, z_a, z_b, " ".join("%.1f:%.2f/%.2f/%.2f" % (z, np.interp(z, zs, ws), np.interp(z, zs, curve),
                                                              np.interp(z, zs, w3)) for z in zz),
            Ds[ear & (P[:, 0] > 0), 0].mean()), flush=True)
    for v, dv in zip(bm.verts, D):
        if dv.any():
            v.co = Vector((P[v.index] + dv) / 100)
    za, zc = (P + D)[E[:, 0], 2], (P + D)[E[:, 1], 2]
    xa, xc = np.abs((P + D)[E[:, 0], 0]), np.abs((P + D)[E[:, 1], 0])
    w2 = width(P + D)
    zz = np.arange(np.ceil(zb[0]), zb[-1], 1.0)
    print("%s skull: top %.2f -> %.2f cm; at its widest (%.1f cm) half-width %.2f -> %.2f cm" % (
        sex, crown, (P + D)[skin, 2].max(), P[above, 2][np.argmax(np.abs(P[above, 0]))], np.abs(P[above, 0]).max(),
        np.abs((P + D)[above, 0]).max()), flush=True)
    print("%s skull: ear %.1f-%.1f cm, its middle %.1f; half-width by height %s -> %s; ears in by %.2f cm" % (
        sex, e_z.min(), z_top, z_mid, " ".join("%.0f:%.2f" % (z, np.interp(z, zb, w)) for z in zz),
        " ".join("%.2f" % np.interp(z, zb, w2) for z in zz), -D[ear & (P[:, 0] > 0), 0].mean()), flush=True)
    return float(np.abs(D).max() * 10), 0


if __name__ == "__main__":
    PF.run("skull", lambda bm, P, skin, prof: [], fit_sex,
           {sex: {"brow": PF.landmarks(sex)[2]["brow"]} for sex in ("male", "female")})
