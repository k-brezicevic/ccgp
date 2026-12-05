"""Expression wrinkle maps for the Head set (after the expressions, before the materials).

  blender -b --factory-startup -P scripts/build_wrinkles.py
  env: WRINKLE_DEBUG=1 (also work/renders/wrinkles_maps.png: each map's relief and masks)

Three tangent-space normal maps (OpenGL convention, +Y = +V) with the wrinkles at full strength, and three RGBA masks
that say where each channel's wrinkles are; in the material each channel's weight comes from ARKit curves:

  map A   R browInnerUp            forehead lines, centre        G / B browOuterUpLeft / Right   forehead, sides
          A mouthPucker, mouthFunnel x 0.6                       lip lines (radial, around the mouth)
  map B   R / G browDownLeft / Right    frown lines (vertical, between the brows) and the line at the nose root
          B / A noseSneerLeft / Right   bunny lines (oblique, sides of the nose bridge)
  map C   R / G eyeSquintLeft / Right + cheekSquint x 0.7   crow's feet (radial from the outer eye corner)
          B / A mouthSmileLeft / Right  the nasolabial fold deepened, crow's feet at 60%

The wrinkles are placed from landmarks on the male head (eye corners from the lid openings, brows, nose wings, mouth
corners from the lips' cut, the hairline), sized in cm, with low-frequency noise for irregular, broken lines. The UVs
are the same in the three outputs, so the maps serve male, female and base_shared. Written to output/textures:
Wrinkle_<A|B|C>_Normal.png (2048 px), Wrinkle_<A|B|C>_Mask.png (1024 px), wrinkles.json (channels -> curves).
"""
import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import imgutil as iu  # noqa: E402

RES = 2048
MASK_RES = 1024
TEX = os.path.join(C.OUTPUT, "textures")
DEBUG = bool(os.environ.get("WRINKLE_DEBUG"))
# the material channels: map -> RGBA, each {curve: factor} (weight = clamp(sum of factor x curve value, 0, 1))
CHANNELS = {
    "A": [{"browInnerUp": 1.0}, {"browOuterUpLeft": 1.0}, {"browOuterUpRight": 1.0},
          {"mouthPucker": 1.0, "mouthFunnel": 0.6}],
    "B": [{"browDownLeft": 1.0}, {"browDownRight": 1.0}, {"noseSneerLeft": 1.0}, {"noseSneerRight": 1.0}],
    "C": [{"eyeSquintLeft": 1.0, "cheekSquintLeft": 0.7}, {"eyeSquintRight": 1.0, "cheekSquintRight": 0.7},
          {"mouthSmileLeft": 1.0}, {"mouthSmileRight": 1.0}],
}
# wrinkle sizes, cm: (spacing or width, depth)
FOREHEAD = (0.75, 0.035)
FROWN = (0.11, 0.05)          # groove half-width, depth
BUNNY = (0.3, 0.025)
CROW = (0.33, 0.03)           # angular spacing (rad), depth
NASOLABIAL = (0.22, 0.11)     # groove half-width, depth
LIP = (0.12, 0.018)           # angular spacing (rad), depth


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ mesh and landmarks
bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, "male_base.blend"))
ob = bpy.data.objects["male_base"]
me = ob.data
mats = [m.name for m in me.materials]
P = np.array([v.co[:] for v in me.vertices]) * 100.0
VN = np.array([v.normal[:] for v in me.vertices])
by_mat = {}
for p in me.polygons:
    by_mat.setdefault(mats[p.material_index], set()).update(p.vertices)
idx = {k: np.array(sorted(v)) for k, v in by_mat.items()}
head_faces = [p for p in me.polygons if mats[p.material_index] == "Head"]
edge_n = {}
for p in me.polygons:
    for e in p.edge_keys:
        edge_n[e] = edge_n.get(e, 0) + 1
border = {v for e, n in edge_n.items() if n == 1 for v in e} & by_mat["Head"]
border = np.array(sorted(border))
lip = np.array(sorted(by_mat["Head"] & by_mat["Mouth"]))
nost = np.zeros(len(P), np.int32)
me.attributes["nostril"].data.foreach_get("value", nost)

L = {}
for s, sg in (("l", 1), ("r", -1)):
    eye = idx["Eye"][P[idx["Eye"], 0] * sg > 0]
    ec = P[eye].mean(0)
    ring = border[np.linalg.norm(P[border] - ec, axis=1) < 3.0]
    L["eye_out_" + s] = P[ring[np.argmax(P[ring, 0] * sg)]]
    L["eye_in_" + s] = P[ring[np.argmin(P[ring, 0] * sg)]]
    nv = np.nonzero((nost > 0) & (P[:, 0] * sg > 0))[0]
    L["ala_" + s] = P[nv[np.argmax(P[nv, 0] * sg)]]
    lv = lip[P[lip, 0] * sg > 0]
    L["mouth_" + s] = P[lv[np.argmax(P[lv, 0] * sg)]]
L["mouth"] = P[lip].mean(0)
brow = idx["Brow"]
L["brow_top"] = P[brow, 2].max()
L["brow_bot"] = P[brow, 2].min()
hair = idx["Hair"]
front = hair[(np.abs(P[hair, 0]) < 3) & (P[hair, 1] < L["mouth"][1] + 4)]
top = P[idx["Head"], 2].max()
# (the hair shell's front edge is faded and runs low: at least 70% of the way from the brows to the crown)
L["hairline"] = max(P[front, 2].min() if len(front) else 0.0, L["brow_top"] + 0.7 * (top - L["brow_top"]))
print("landmarks (cm): eye out %s in %s, ala %s, mouth corner %s, mouth %s, brows %.1f-%.1f, hairline %.1f" % (
    np.round(L["eye_out_l"], 1), np.round(L["eye_in_l"], 1), np.round(L["ala_l"], 1), np.round(L["mouth_l"], 1),
    np.round(L["mouth"], 1), L["brow_bot"], L["brow_top"], L["hairline"]), flush=True)

# ------------------------------------------------------------------ texels -> surface points
me.calc_loop_triangles()
tris = [t for t in me.loop_triangles if mats[t.material_index] == "Head"]
TV = np.array([t.vertices[:] for t in tris])
UVL = np.array([d.uv[:] for d in me.uv_layers["UVMap"].data])
TUV = UVL[np.array([t.loops[:] for t in tris])]
tri_id = np.full((RES, RES), -1, np.int32)
bary = np.zeros((RES, RES, 3), np.float32)
for i in range(len(tris)):
    uv = TUV[i] * RES
    x, y = uv[:, 0], RES - uv[:, 1]
    c0, c1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())), RES - 1)
    r0, r1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())), RES - 1)
    if c1 < c0 or r1 < r0:
        continue
    d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
    if abs(d) < 1e-12:
        continue
    cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
    l0 = ((y[1] - y[2]) * (cc - x[2]) + (x[2] - x[1]) * (rr - y[2])) / d
    l1 = ((y[2] - y[0]) * (cc - x[2]) + (x[0] - x[2]) * (rr - y[2])) / d
    l2 = 1 - l0 - l1
    ins = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
    ri, ci = np.nonzero(ins)
    tri_id[ri + r0, ci + c0] = i
    bary[ri + r0, ci + c0] = np.stack([l0[ins], l1[ins], l2[ins]], 1)
cov = tri_id >= 0
ti = tri_id[cov]
b = bary[cov][:, :, None]
X = (P[TV[ti]] * b).sum(1)                          # texel surface points, cm
NX = (VN[TV[ti]] * b).sum(1)
NX /= np.linalg.norm(NX, axis=1, keepdims=True)
# cm per texel (per triangle: 3D area / UV area)
a3 = 0.5 * np.linalg.norm(np.cross(P[TV[:, 1]] - P[TV[:, 0]], P[TV[:, 2]] - P[TV[:, 0]]), axis=1)
auv = 0.5 * np.abs(np.cross(TUV[:, 1] - TUV[:, 0], TUV[:, 2] - TUV[:, 0])) * RES * RES
cm_px = np.sqrt(a3 / np.maximum(auv, 1e-12))
SCALE = np.full((RES, RES), float(np.median(cm_px)))
SCALE[cov] = np.clip(cm_px[ti], 0.6 * np.median(cm_px), 1.6 * np.median(cm_px))   # (sliver triangles)
for _ in range(4):
    SCALE = (SCALE + np.roll(SCALE, 1, 0) + np.roll(SCALE, -1, 0) + np.roll(SCALE, 1, 1) + np.roll(SCALE, -1, 1)) / 5
print("texels: %d on the head, median %.3f mm per texel" % (cov.sum(), np.median(cm_px) * 10), flush=True)

x, y, z = X[:, 0], X[:, 1], X[:, 2]
ax = np.abs(x)
side = np.where(x >= 0, 1.0, -1.0)
facing = -NX[:, 1]                                  # towards the front
rng = np.random.default_rng(7)


def noise(scale_cm, n=8, seed=0):
    """smooth noise in about -1..1 over the surface points (sum of random plane waves)"""
    r = np.random.default_rng(seed)
    out = np.zeros(len(X))
    for _ in range(n):
        k = r.normal(size=3)
        k *= 2 * math.pi / (np.linalg.norm(k) * scale_cm * r.uniform(0.7, 1.4))
        out += np.sin(X @ k + r.uniform(0, 2 * math.pi))
    return out / math.sqrt(n / 2)


def grooves(phase, sharp):
    """narrow grooves (1 at the groove's bottom, 0 between)"""
    return np.maximum(0.0, np.cos(phase)) ** sharp


def broken(seed, scale=1.2, cut=-0.4):
    """lines broken up: 0 in gaps, 1 elsewhere"""
    return smoothstep(cut, cut + 0.5, noise(scale, seed=seed))


# ------------------------------------------------------------------ the wrinkles (height in cm, masks 0..1)
mouth = L["mouth"]
eye_in_z = 0.5 * (L["eye_in_l"][2] + L["eye_in_r"][2])
eye_out_x = 0.5 * (abs(L["eye_out_l"][0]) + abs(L["eye_out_r"][0]))

# forehead: horizontal lines, arched with the brows
zf0, zf1 = L["brow_top"] + 0.2, L["hairline"] - 0.8
fh = smoothstep(zf0, zf0 + 0.8, z) * smoothstep(zf1, zf1 - 1.2, z) * \
    smoothstep(eye_out_x + 1.2, eye_out_x - 0.3, ax) * smoothstep(0.1, 0.4, facing)
ph = 2 * math.pi * (z - 0.03 * x * x - zf0) / FOREHEAD[0] + 0.6 * noise(3.0, seed=1)
h_fore = -FOREHEAD[1] * grooves(ph, 3) * (0.7 + 0.3 * noise(1.8, seed=2)) * broken(3, 2.5, -1.3)
m_inner = fh * np.exp(-(x / 3.0) ** 2)
m_outer = fh * smoothstep(1.0, 3.5, ax)

# frown lines: two vertical grooves each side between the brows, converging downwards; the nose-root line
zg0, zg1 = eye_in_z + 0.2, L["brow_top"] + 1.2
gl = smoothstep(zg0 - 0.3, zg0 + 0.3, z) * smoothstep(zg1, zg1 - 0.6, z) * smoothstep(2.0, 1.4, ax) * \
    smoothstep(0.3, 0.6, facing)
zc = 0.5 * (zg0 + zg1)
h_frown = np.zeros(len(X))
for xi, dep in ((0.5, 1.0), (0.95, 0.6)):
    xl = xi + 0.18 * (z - zc) + 0.05 * noise(1.0, seed=4)
    h_frown -= FROWN[1] * dep * np.exp(-((ax - xl) / FROWN[0]) ** 2)
root = np.exp(-((z - (eye_in_z + 0.25)) / 0.07) ** 2) * smoothstep(0.9, 0.5, ax)
h_frown -= 0.6 * FROWN[1] * root
gl = np.maximum(gl, root * smoothstep(0.3, 0.6, facing))
m_frown = gl

# bunny lines: oblique, on the sides of the nose bridge
bz0, bz1 = eye_in_z - 1.3, eye_in_z + 0.3
bn = smoothstep(bz0, bz0 + 0.4, z) * smoothstep(bz1, bz1 - 0.3, z) * smoothstep(0.3, 0.6, ax) * \
    smoothstep(1.8, 1.3, ax) * smoothstep(0.1, 0.4, facing)
ph = 2 * math.pi * (0.6 * ax + 0.8 * z) / BUNNY[0] + 0.8 * noise(1.0, seed=5)
h_bunny = -BUNNY[1] * grooves(ph, 5) * broken(6, 0.8, -0.6)
m_bunny = bn


def crow_field(s):
    """crow's feet (height, mask) around one side's outer eye corner: radial lines"""
    c = L["eye_out_" + s]
    sg = 1.0 if s == "l" else -1.0
    d = X - c
    hz = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2) * np.sign(d[:, 0] * sg + 1e-9)
    r = np.sqrt(hz ** 2 + d[:, 2] ** 2)
    th = np.arctan2(d[:, 2], np.maximum(hz, 1e-6))
    zone = smoothstep(0.3, 0.6, r) * smoothstep(2.6, 1.6, r) * smoothstep(0.0, 0.4, hz) * \
        smoothstep(1.1, 0.7, np.abs(th)) * (x * sg > 0)
    ph = 2 * math.pi * th / CROW[0] + 0.6 * noise(2.0, seed=7 if s == "l" else 8)
    h = -CROW[1] * grooves(ph, 4) * smoothstep(2.6, 0.8, r) * broken(9 if s == "l" else 10, 1.2, -0.8)
    return h * zone, zone


def fold_field(s):
    """the nasolabial fold on one side: one groove from the nose wing to beside the mouth corner"""
    sg = 1.0 if s == "l" else -1.0
    a, m_ = L["ala_" + s], L["mouth_" + s]
    A = np.array([a[0] + sg * 0.75, a[2] + 0.1])          # (the nostril's outer edge + the nose wing)
    B = np.array([m_[0] + sg * 1.2, m_[2] - 0.8])
    Cc = 0.5 * (A + B) + np.array([sg * 0.45, 0.0])
    t = np.linspace(0, 1, 400)[:, None]
    curve = (1 - t) ** 2 * A + 2 * (1 - t) * t * Cc + t ** 2 * B
    q = np.stack([x, z], 1)
    dist = np.full(len(X), 1e9)
    tt = np.zeros(len(X))
    for k in range(len(curve)):
        dk = np.linalg.norm(q - curve[k], axis=1)
        tt = np.where(dk < dist, t[k, 0], tt)
        dist = np.minimum(dist, dk)
    taper = smoothstep(0.0, 0.3, tt) * smoothstep(1.0, 0.6, tt)    # (fading in and out gently)
    zone = smoothstep(0.9, 0.4, dist) * (x * sg > 0) * smoothstep(-0.2, 0.3, facing) * \
        smoothstep(B[1] - 0.6, B[1], z) * smoothstep(A[1] + 0.6, A[1], z)
    h = -NASOLABIAL[1] * taper * np.exp(-(dist / NASOLABIAL[0]) ** 2) * (0.85 + 0.15 * noise(1.5, seed=11))
    return h * zone, zone


h_crow_l, m_crow_l = crow_field("l")
h_crow_r, m_crow_r = crow_field("r")
h_fold_l, m_fold_l = fold_field("l")
h_fold_r, m_fold_r = fold_field("r")

# lip lines: radial around the mouth, across the lips and the skin next to them
mw = abs(L["mouth_l"][0] - L["mouth_r"][0]) / 2
e = np.sqrt(((x - mouth[0]) / (mw + 0.6)) ** 2 + ((z - mouth[2]) / 1.5) ** 2)
lp = smoothstep(1.0, 0.75, e) * smoothstep(0.1, 0.4, facing)
th = np.arctan2(z - mouth[2], x - mouth[0])
ph = 2 * math.pi * th / LIP[0] + 1.0 * noise(0.8, seed=12)
rr = np.sqrt((x - mouth[0]) ** 2 + (z - mouth[2]) ** 2)
h_lip = -LIP[1] * grooves(ph, 6) * smoothstep(0.15, 0.45, np.abs(z - mouth[2])) * broken(13, 0.5, -0.5)
m_lip = lp * smoothstep(0.1, 0.3, rr)

LR = lambda m_l: (m_l * smoothstep(-0.3, 0.3, x), m_l * smoothstep(0.3, -0.3, x))  # noqa: E731
H = {"A": h_fore * fh + h_lip * lp,
     "B": h_frown * gl + h_bunny * bn,
     "C": h_crow_l + h_crow_r + h_fold_l + h_fold_r}
fl, fr = LR(m_frown)
M = {"A": [m_inner, m_outer * (x > 0), m_outer * (x < 0), m_lip],
     "B": [fl, fr, m_bunny * (x > 0), m_bunny * (x < 0)],
     "C": [m_crow_l, m_crow_r, np.maximum(m_fold_l, 0.6 * m_crow_l), np.maximum(m_fold_r, 0.6 * m_crow_r)]}


# ------------------------------------------------------------------ images
def to_grid(v):
    g = np.zeros((RES, RES))
    g[cov] = v
    return g


def dilate(g, mask, n=12):
    """values spread into the texels around the islands (so filtering at the borders sees no step)"""
    g, m = g.copy(), mask.copy()
    for _ in range(n):
        s = np.zeros_like(g)
        c = np.zeros_like(g)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s += np.roll(np.roll(g * m, dr, 0), dc, 1)
            c += np.roll(np.roll(m.astype(float), dr, 0), dc, 1)
        new = (~m) & (c > 0)
        g[new] = s[new] / c[new]
        m = m | new
    return g


XG = np.zeros((RES, RES, 3))
XG[cov] = X


def near(dr, dc):
    """texels whose neighbour (dr, dc) is next to them on the surface too (not across a UV seam)"""
    nb = np.roll(np.roll(XG, -dr, 0), -dc, 1)
    nc = np.roll(np.roll(cov, -dr, 0), -dc, 1)
    return cov & nc & (np.linalg.norm(nb - XG, axis=2) < 3 * SCALE)


NEAR = {d: near(*d) for d in ((0, 1), (0, -1), (1, 0), (-1, 0))}


def tex_slope(h, axis):
    """central difference, one-sided next to a seam (cm per texel)"""
    a, b = ((0, 1), (0, -1)) if axis == 1 else ((1, 0), (-1, 0))
    fa = np.roll(h, -1, axis) - h
    fb = h - np.roll(h, 1, axis)
    na, nb = NEAR[a], NEAR[b]
    return np.where(na & nb, 0.5 * (fa + fb), np.where(na, fa, np.where(nb, fb, 0.0)))


def normal_map(hgrid):
    h = dilate(hgrid, cov)
    h = (h + np.roll(h, 1, 0) + np.roll(h, -1, 0) + np.roll(h, 1, 1) + np.roll(h, -1, 1)) / 5   # (anti-alias)
    dx = tex_slope(h, 1) / SCALE                                            # dH/du, cm per cm
    dv = -tex_slope(h, 0) / SCALE                                           # dH/dv (rows run down, V up)
    n = np.stack([-dx, -dv, np.ones_like(h)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


os.makedirs(TEX, exist_ok=True)
out = {"maps": {}, "landmarks_cm": {k: (np.round(v, 2).tolist() if np.ndim(v) else round(float(v), 2))
                                    for k, v in L.items()}}
debug = []
for k in ("A", "B", "C"):
    n = normal_map(to_grid(H[k]))
    iu.save_rgb(os.path.join(TEX, f"Wrinkle_{k}_Normal.png"), n * 0.5 + 0.5)
    masks = np.stack([dilate(to_grid(np.clip(m, 0, 1)), cov, 6) for m in M[k]], 2)
    masks = masks.reshape(MASK_RES, RES // MASK_RES, MASK_RES, RES // MASK_RES, 4).mean((1, 3))
    iu.save_rgb(os.path.join(TEX, f"Wrinkle_{k}_Mask.png"), masks[..., :3], alpha=masks[..., 3])
    slope = np.degrees(np.arccos(np.clip(n[..., 2], -1, 1)))
    out["maps"][k] = {"normal": f"Wrinkle_{k}_Normal.png", "mask": f"Wrinkle_{k}_Mask.png",
                      "channels": dict(zip("RGBA", CHANNELS[k]))}
    print("map %s: max slope %.0f deg, texels with wrinkles %d, mask coverage %s" % (
        k, slope.max(), int((slope > 3).sum()), [int((masks[..., c] > 0.1).sum()) for c in range(4)]), flush=True)
    if DEBUG:
        lit = np.clip(n @ np.array([0.4, 0.5, 0.77]), 0, 1)
        debug.append(np.concatenate([np.repeat(lit[::2, ::2, None], 3, 2)] +
                                    [np.repeat(masks[..., c:c + 1], 3, 2) for c in range(4)], 1))
json.dump(out, open(os.path.join(TEX, "wrinkles.json"), "w"), indent=1)
print("saved output/textures/Wrinkle_A|B|C_Normal.png, _Mask.png, wrinkles.json", flush=True)
if DEBUG:
    iu.save_rgb(os.path.join(C.WORK, "renders", "wrinkles_maps.png"), np.concatenate(debug, 0))
