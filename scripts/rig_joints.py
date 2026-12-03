"""Joint placement for the UE5 Mannequin skeleton (SK_Mannequin) on a body mesh.

Body and leg joints are transferred from the Mannequin (SKM_Manny_Simple) by matching landmarks measured the same
way on both meshes (tested by predicting the Quinn mannequin's joints from Manny's: all within 1.7 cm):
  heights  floor, crotch, armpit apex, head top (piecewise linear between them)
  across   half width of the body at the joint's height (torso, or with the arms for the shoulder)
  depth    relative position between the front and back surface at the joint (so the spine follows our back)
Knee / ankle / ball: slices of the leg and foot (fractions and offsets calibrated on the Mannequin).
Arm and hand joints come from our own mesh: the elbow on the arm tube's ring centres (at the Mannequin's
upper arm / forearm ratio), the wrist and fingers from the procedural hand (hand_build.py reports its joint centres:
knuckles, PIP / DIP at 0.47 / 0.76 knuckle -> tip, thumb web / IP / tip), fitted rigidly to the mesh's hand verts.
All positions in metres, character facing -y, left side (_l) at +x.
"""
import collections

import numpy as np

TORSO_JOINTS = ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head",
                "clavicle_l", "upperarm_l", "thigh_l")
FINGERS = ("index", "middle", "ring", "pinky")


# ------------------------------------------------------------------ landmarks (same code for every mesh)
class Body:
    """P: (n, 3) vertex positions; arm: bool (n,) verts of the arms and hands (excluded from torso measures)"""

    def __init__(self, P, arm):
        self.P, self.arm = np.asarray(P, float), np.asarray(arm, bool)
        P = self.P
        self.H = P[:, 2].max()
        H = self.H
        body = ~self.arm
        c = body & (np.abs(P[:, 0]) < 0.01) & (P[:, 2] > 0.3 * H)
        self.crotch = P[c, 2].min()
        # armpit apex: highest height (below the shoulders) where the frontal projection of the +x side has a gap
        # between the torso and the arm
        self.apex = None
        side = P[:, 0] > 0
        for z in np.arange(0.82 * H, 0.55 * H, -0.002):
            xs = np.sort(P[side & (np.abs(P[:, 2] - z) < 0.002), 0])
            if len(xs) < 4:
                continue
            g = np.diff(xs)
            k = np.where((g > 0.006) & (xs[:-1] > 0.06 * H))[0]
            if len(k):
                self.apex = (z, (xs[k[0]] + xs[k[0] + 1]) / 2)
                break
        assert self.apex is not None, "armpit not found"
        self.levels = np.array([0.0, self.crotch, self.apex[0], H])

    def band(self, x, z, use_arm=False, dx=0.015, dz=0.01):
        P = self.P
        s = (np.abs(P[:, 0] - x) < dx) & (np.abs(P[:, 2] - z) < dz)
        if not use_arm:
            s &= ~self.arm
        return P[s]

    def depth(self, x, z, use_arm=False):
        """front (min y) and back (max y) of the surface at (x, z)"""
        for d in (0.015, 0.03, 0.06):
            q = self.band(x, z, use_arm, dx=d)
            if len(q) >= 3:
                return q[:, 1].min(), q[:, 1].max()
        raise RuntimeError("no surface at x=%.3f z=%.3f" % (x, z))

    def halfwidth(self, z, use_arm=False):
        P = self.P
        s = (np.abs(P[:, 2] - z) < 0.01) & (P[:, 0] > 0)
        if not use_arm:
            s &= ~self.arm
        return P[s, 0].max()

    def zmap(self, z, other):
        """height z on this body -> the matching height on `other`"""
        return float(np.interp(z, self.levels, other.levels))


def map_torso_joint(src, dst, J, use_arm=False):
    x, y, z = J
    z2 = src.zmap(z, dst)
    x2 = x * dst.halfwidth(z2, use_arm) / src.halfwidth(z, use_arm) if abs(x) > 1e-3 else 0.0
    f0, b0 = src.depth(x, z, use_arm)
    f1, b1 = dst.depth(x2, z2, use_arm)
    t = (y - f0) / (b0 - f0)
    return np.array([x2, f1 + t * (b1 - f1), z2])


# ------------------------------------------------------------------ legs
def leg_side(body):
    P = body.P
    return (P[:, 0] > 0) & ~body.arm & (P[:, 2] < body.crotch - 0.01)


def leg_slice(body, z, dz=0.005):
    P = body.P
    q = P[leg_side(body) & (np.abs(P[:, 2] - z) < dz)]
    return q[:, :2].mean(0), np.ptp(q[:, :2], axis=0)


def foot_ends(body):
    P = body.P
    q = P[leg_side(body) & (P[:, 2] < 0.05 * body.H)]
    heel, toe = q[:, 1].max(), q[:, 1].min()
    tip = q[np.argmin(q[:, 1])]
    return heel, toe, tip


def leg_params(body, hip, knee, foot, ball):
    """Mannequin calibration: the leg joints as fractions / offsets of the slices (see place_leg)"""
    heel, toe, _ = foot_ends(body)
    pa = {}
    pa["ankle_z"] = foot[2] / body.H
    c, w = leg_slice(body, foot[2])
    pa["ankle_y"] = (foot[1] - heel) / (toe - heel)
    pa["ankle_x"] = (foot[0] - c[0]) / w[0]
    pa["knee_t"] = (knee[2] - foot[2]) / (hip[2] - foot[2])
    c, w = leg_slice(body, knee[2])
    pa["knee_off"] = (knee[:2] - c) / w
    pa["ball_z"] = ball[2] / foot[2]
    pa["ball_y"] = (ball[1] - heel) / (toe - heel)
    q = body.P[leg_side(body) & (np.abs(body.P[:, 1] - ball[1]) < 0.01) & (body.P[:, 2] < 0.04)]
    pa["ball_x"] = (ball[0] - q[:, 0].mean()) / np.ptp(q[:, 0])
    return pa


def place_leg(body, pa, hip):
    heel, toe, tip = foot_ends(body)
    za = pa["ankle_z"] * body.H
    c, w = leg_slice(body, za)
    foot = np.array([c[0] + pa["ankle_x"] * w[0], heel + pa["ankle_y"] * (toe - heel), za])
    zk = za + pa["knee_t"] * (hip[2] - za)
    c, w = leg_slice(body, zk)
    knee = np.array([*(c + pa["knee_off"] * w), zk])
    yb = heel + pa["ball_y"] * (toe - heel)
    q = body.P[leg_side(body) & (np.abs(body.P[:, 1] - yb) < 0.01) & (body.P[:, 2] < 0.04)]
    ball = np.array([q[:, 0].mean() + pa["ball_x"] * np.ptp(q[:, 0]), yb, pa["ball_z"] * za])
    return knee, foot, ball, tip


# ------------------------------------------------------------------ our arm and hand
def polyline_at(pts, frac):
    """point at arc-length fraction `frac` along the polyline pts"""
    pts = np.asarray(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = frac * s[-1]
    k = min(np.searchsorted(s, t, side="right") - 1, len(seg) - 1)
    u = (t - s[k]) / max(seg[k], 1e-12)
    return pts[k] + u * (pts[k + 1] - pts[k])


def our_hand(P, att, sex, side=1):
    """wrist and finger joints of our mesh: the procedural hand cage is rebuilt (hand_build.py, same inputs as
    build_lowpoly.py), subdivided like there, and fitted rigidly to the mesh's hand verts (hand_id = 1 + cage
    index); the joint centres hand_build reports in its local frame are mapped with that fit."""
    import json
    import os
    import bpy
    import common as C
    import hand_build
    hands = json.load(open(os.path.join(C.WORK, "hands.json")))[sex]
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    hands["wrist_t"] = lm.get("wrist_w_front", 0.2 * lm["hand_len"]) / lm["hand_len"]
    jl = {}
    hbm, _ = hand_build.build_hand(hands, lm["hand_len"], sex, jl)
    hme = bpy.data.meshes.new("_hand_fit")
    hbm.to_mesh(hme); hbm.free()
    hob = bpy.data.objects.new("_hand_fit", hme)
    bpy.context.scene.collection.objects.link(hob)
    hob.modifiers.new("sub", "SUBSURF").levels = 1
    dg = bpy.context.evaluated_depsgraph_get()
    Ql = np.array([v.co for v in hob.evaluated_get(dg).data.vertices]) * 0.01        # local, metres
    bpy.data.objects.remove(hob); bpy.data.meshes.remove(hme)
    sel = np.where((att["hand_id"] > 0) & (np.sign(P[:, 0]) == side))[0]
    loc = Ql[att["hand_id"][sel] - 1]
    wor = P[sel]
    keep = loc[:, 1] > 0.005                                   # past the wrist crease (the stub was refitted)
    for _ in range(4):                                         # rigid fit, trimming verts moved after the build
        a, b = loc[keep], wor[keep]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = cb - R @ ca
        res = np.linalg.norm((loc @ R.T + t) - wor, axis=1)
        keep = (loc[:, 1] > 0.005) & (res < max(3 * np.median(res[loc[:, 1] > 0.005]), 1e-4))
    fit = lambda q: R @ (np.array(q) * 0.01) + t
    w = Ql[np.abs(Ql[:, 1]) < 0.003]
    out = {"hand": R @ np.array([(w[:, 0].max() + w[:, 0].min()) / 2, 0.0, (w[:, 2].max() + w[:, 2].min()) / 2]) + t,
           "L": lm["hand_len"] * 0.01, "fit_res_mm": (np.median(res[keep]) * 1000, res[keep].max() * 1000),
           "frame": R}
    for name in FINGERS:
        k, pip, dip, tip = (fit(q) for q in jl[name])
        out[name] = {"mcp": k, "pip": pip, "dip": dip, "tip": tip}
    web, ip, tip = (fit(q) for q in jl["thumb"])
    out["thumb"] = {"mcp": web, "ip": ip, "tip": tip}
    return out


def arm_polyline(P, att, wrist, shoulder, side=1):
    """wrist -> arm tube ring centres -> shoulder (for the elbow)"""
    sx = np.sign(P[:, 0]) == side
    rings = collections.defaultdict(list)
    for i in np.where(sx & (att["arm_ring"] > 0) & (att["arm_cap"] == 0))[0]:
        rings[att["arm_ring"][i]].append(i)
    return [wrist] + [P[rings[r]].mean(0) for r in sorted(rings)] + [shoulder]
