"""Scalp hair as a native Blender Hair Curves groom (strands, STYLES: the HairStyle menu) on the three outputs (run after build_materials.py).

  blender -b --factory-startup -P scripts/build_hair_groom.py

GROOM_REUSE=1 reuses the simulated guides of the last run (work/groom_guides_<sex>.npy) to rebuild only the groom.
The FBX files are not touched (FBX has no hair curves; the export takes the body mesh and the armature only).

Guides. GUIDES guide curves rooted on the hair shell where either sex has hair (blue noise; the same roots, as
triangle + barycentric, on both sexes: one topology), draped on each sex's body with a strand simulation
(position-based dynamics: gravity, inextensible, straightening, friction, collision with the skin raised to the hair
shell, the ears as ellipsoids, the face kept clear from that sex's hairline down). Combed away from a parting PART_X
cm left of the middle in front of the crown, away from the crown behind it; roots higher on the head lie further out
(GAP), as hair does. Lengths LEN_FRONT / LEN_SIDE / LEN_BACK (female; the male x his height ratio). That is the first
style; the guides are simulated once per style (STYLES: comb with a parting or swept back, long or cut lengths) and
the groom switches between them (style_offset_<i> on the curves), with Part by Mesh Islands only where parted.

Objects (collection "CCGP_Hair"; Hair_Scalp and Hair_Collider hidden, not rendered):
  Hair_Scalp     the hair shell where there is hair: the groom's surface (UVMap, rest position), the parting in front
                 of the crown cut into its own mesh island (per shell face; the guides comb to the same side); per
                 vertex density_m / density_f (the photos' coverage)
  Hair_Collider  skin (no ears) + hair shell, what strands are kept out of
  Hair           the guide curves (surface Hair_Scalp) and the groom modifier
Both meshes carry the body's shape keys (each driven by the body's key) and its skin weights (armature modifier), so
the hair follows the parameters, the expressions and the pose.

Groom (Geometry Nodes; Blender's procedural hair node assets), in rest space, then deformed:
  Body Sex blend          (base_shared) guide points + sex_offset x Body Sex: the male guides blend into the female
                          ones; the scalp's rest position blends the same way (Hair_Scalp's "Rest" modifier), so at
                          Body_Sex 1 the hair is exactly hers (female_base's)
  Interpolate Hair Curves child strands on the scalp (CHILD_DENSITY; mask: the coverage of the sex, blended by Body
                          Sex), each from its INTERP nearest guides of its own mesh island (no mixing across the parting)
  Clump Hair Curves       strands drawn towards their guide, then into small locks (FINE_CLUMP, about 3 mm apart)
  Hair Curves Noise       each strand its own small sway (JITTER): strands cross rather than run parallel
  Frizz / Hair Curves Noise   stray strands, waves
  Face clear              the few strands still entering the box in front of the eyes are left out
  Surface deform          with the scalp (shape keys and armature), from its rest position: each strand turns and
                          moves with the scalp frame at its root (the built-in Deform Curves on Surface moves from
                          the original mesh, the male body in base_shared)
  Shrinkwrap Hair Curves  nothing below the collider
  Trim Hair Curves        cut to Hair Length (each strand x a random LEN_CUT_RAND..1); below 0.5 cm none
  Set Hair Curve Profile  strand radius (0.08 mm across at the root), tapering to a tenth at the tip
Material Hair_Strands: Principled Hair BSDF (Huang model, melanin); Cycles renders the strands.

Parameters (custom properties on the body, shown by the CCGP Character extension under "Hair"; PROPS): HairStyle
(a menu), HairLength
(cm), HairDensity (viewport amount; renders always use every strand), HairClump, HairFrizz, HairWave, HairColor
(a menu), HairMelanin, HairRedness (Custom colour), HairLockColor (a menu), HairLocks, HairTips. They drive the
groom modifier's inputs and the material's Value nodes.
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import hair as HR  # noqa: E402

GUIDES = 240
CHAIN = 48               # simulated points per guide
ITERS = 300
CONSTRAINT_PASSES = 4
GRAVITY = 0.05           # cm per iteration
DAMP = 0.9
BEND = (0.97, 0.9)
FRICTION = 0.4
STRAIGHTEN = (3, 0.35)
FTL_DAMP = 0.9
GAP = (0.2, 1.3)         # cm above the hair shell: roots at the ears' top .. at the crown
GAP_JIT = 0.12
RISE = 3.0               # cm from the root to the full height
ROOT_LIFT = 0.3
GROW_BEND = 0.25         # the start shape: each step turned this much (tan) downwards
ROOT_GAP = 0.05
PART_X = 2.0
BACK_SWEEP = 1.0
DIR_JITTER = 5.0         # deg
LEN_FRONT, LEN_SIDE, LEN_BACK = 34.0, 42.0, 48.0   # cm (female; male x his height ratio)
LEN_RAND = (0.93, 1.06)
# the styles (the HairStyle menu): guides simulated per style; comb "part" (sideways from the parting in front of
# the crown, away from the crown behind it; strands interpolated per side) or "back" (all swept back and down, no
# parting); lengths cm (female; the male x his height ratio): long (front, side, back), or cut (top, side: the
# top length above the ears' tops, down to the side length at and below them)
# hold: styled hair (combed back) kept on its combed path over the scalp for its first hold cm (None: all of it),
# grown with grow_bend rather than GROW_BEND (less: it follows the scalp rather than drooping); hug: that held part
# grown along the scalp (kept at its gap above it, not only out of it)
STYLES = (dict(key="long_part", name="Long, side parting", comb="part", long=(LEN_FRONT, LEN_SIDE, LEN_BACK)),
          dict(key="long_back", name="Long, swept back", comb="back", long=(LEN_FRONT, LEN_SIDE, LEN_BACK),
               hold=14.0, grow_bend=0.04, hug=True),
          dict(key="short", name="Short", comb="back", cut=(7.0, 3.0), hold=None, grow_bend=0.04),
          dict(key="crew", name="Crew cut", comb="back", cut=(3.0, 1.2), hold=None, grow_bend=0.04))
HOLD = 0.5               # per iteration, the held points' pull back to their combed path
SWEEP_DOWN = 0.35        # "back" comb: back, and this much down
FACE_CLEAR = 2.5         # cm outside the eyes' outer corners
FACE_TOP = 2.5
FACE_BACK = 2.0
V_BACK = 0.12
V_HALF = 9.0
EAR_PAD = 1.12
COVER = 0.5              # coverage: hair where above this
CHILD_DENSITY = 150.0    # child strands per cm2 of scalp with hair (a real scalp: 150-250)
INTERP = 4
CLUMP = dict(factor=0.55, shape=0.35, tip_spread=0.0015)   # towards each strand's guide (m)
FINE_CLUMP = dict(factor=0.5, distance=0.003, shape=0.5, tip_spread=0.0005)   # small locks inside them (m)
FRIZZ = dict(factor=0.25, distance=0.004)
NOISE = dict(distance=0.003, scale=25.0)
LEN_REF = 0.40           # m: strands this long or longer get the full clump, frizz, waves and sway; shorter ones
                         # less, in proportion (the offsets add up point by point, and every strand has CHAIN points)
JITTER = dict(distance=0.0006, scale=150.0)   # m: each strand its own small sway, so they cross, not run parallel
COLLIDE_OFFSET = 0.0012  # m
RADIUS = 0.00004         # m, strand radius at the root (0.08 mm across, real hair 0.07-0.1)
TIP = 0.1                # the radius at the tip, x RADIUS
LEN_CUT_RAND = 0.88
MELANIN, REDNESS, ROUGHNESS = 0.62, 0.35, 0.32
# colour presets (the HairColor / HairLockColor menus): black and the browns as (melanin, redness); the blonds, reds
# and dyed ones as sRGB (their direct colour: melanin alone renders the light and red ones ashy or brown)
COLORS = (("Black", (0.95, 0.10)), ("Dark brown", (0.82, 0.25)), ("Brown", (MELANIN, REDNESS)),
          ("Light brown", (0.48, 0.40)), ("Dark blond", ("srgb", (0.66, 0.43, 0.18))),
          ("Blond", ("srgb", (0.84, 0.62, 0.34))), ("Platinum blond", ("srgb", (0.95, 0.84, 0.58))),
          ("Auburn", ("srgb", (0.40, 0.13, 0.06))), ("Red", ("srgb", (0.62, 0.22, 0.07))),
          ("Strawberry blond", ("srgb", (0.86, 0.50, 0.36))), ("White", ("srgb", (0.92, 0.90, 0.86))),
          ("Pink (dyed)", ("srgb", (0.95, 0.22, 0.38))), ("Blue (dyed)", ("srgb", (0.12, 0.30, 0.82))),
          ("Purple (dyed)", ("srgb", (0.55, 0.20, 0.80))))
LOCK_SIZE = 0.006        # m, the colour locks' size at the roots (Voronoi cells)
STRAND_VAR = 0.15        # each strand's colour, darker or lighter (the exponent on the colour, +-)
TIP_LIGHT = 0.65         # Lighter Tips 1: the tips' colour ^ (1 - this) (less pigment)
EUMELANIN, PHEOMELANIN = (0.506, 0.841, 1.653), (0.343, 0.733, 1.924)   # Cycles' absorption per unit pigment
# body custom property, groom input (or material input), default, min, max, description
PROPS = (("HairStyle", "Style", 0, 0, len(STYLES) - 1, "Hair style"),
         ("HairLength", "Hair Length", 60.0, 0.0, 60.0,
          "Hair length in cm, at most the style's own (0 = the buzz cut; 60 = the full style)"),
         ("HairDensity", "Viewport Amount", 0.2, 0.0, 1.0,
          "Share of the strands shown in the viewport (renders always use every strand)"),
         ("HairClump", "Clump", CLUMP["factor"], 0.0, 1.0, "Strands drawn together into clumps"),
         ("HairFrizz", "Frizz", FRIZZ["factor"], 0.0, 1.0, "Stray, frizzy strands"),
         ("HairWave", "Waviness", 1.0, 0.0, 3.0, "Gentle waves along the strands"),
         ("HairColor", "Hair Color", 0, 0, len(COLORS), "Hair colour: a preset, or Custom (Melanin and Redness)"),
         ("HairMelanin", "Melanin", MELANIN, 0.0, 1.0, "Custom hair colour: 0 blond .. 1 black"),
         ("HairRedness", "Melanin Redness", REDNESS, 0.0, 1.0, "Custom hair colour: share of red pigment"),
         ("HairLockColor", "Lock Color", 5, 0, len(COLORS) - 1, "The colour of the locks"),
         ("HairLocks", "Locks", 0.0, 0.0, 1.0,
          "Share of the hair in locks of the lock colour (highlights, streaks, grey)"),
         ("HairTips", "Lighter Tips", 0.0, 0.0, 1.0, "Tips lighter towards the ends (sun-bleached, ombre)"))
MENUS = {"HairStyle": [st["name"] for st in STYLES],
         "HairColor": ["Custom (Melanin, Redness)"] + [c[0] for c in COLORS],
         "HairLockColor": [c[0] for c in COLORS]}
GROOM_INPUTS = ("Style", "Hair Length", "Viewport Amount", "Clump", "Frizz", "Waviness", "Body Sex")
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))
COLL, HAIR, SCALP, COLLIDER, TREE, MAT = "CCGP_Hair", "Hair", "Hair_Scalp", "Hair_Collider", "CCGP_Groom", "Hair_Strands"
ASSETS = ("Interpolate Hair Curves", "Clump Hair Curves", "Frizz Hair Curves", "Hair Curves Noise",
          "Shrinkwrap Hair Curves", "Trim Hair Curves", "Set Hair Curve Profile")
RNG = np.random.default_rng(7)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- the bodies, the guides

def load(sex):
    """that sex's body (cm): positions, normals, the hair shell (faces, fan triangles with their loops, UVs), skin
    collision surface (raised to the shell over the scalp), the ears as ellipsoids, eyes, head, hair coverage"""
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, f"{sex}_base.blend"))
    me = bpy.data.objects[f"{sex}_base"].data
    n = len(me.vertices)
    P = np.zeros(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3) * 100
    N = np.zeros(n * 3)
    me.vertices.foreach_get("normal", N)
    N = N.reshape(-1, 3)
    att = {}
    for a in ("hair", "ear", "eye"):
        v = np.zeros(n, np.int32)
        me.attributes[a].data.foreach_get("value", v)
        att[a] = v
    uv = np.zeros(len(me.loops) * 2)
    me.uv_layers["UVMap"].data.foreach_get("uv", uv)
    shell_faces, shell_loops, skin_faces, head = [], [], [], set()
    for p in me.polygons:
        vs = list(p.vertices)
        if p.material_index == 5 and all(att["hair"][v] == 1 for v in vs):
            shell_faces.append(vs)
            shell_loops.append(list(p.loop_indices))
        elif p.material_index in (0, 1):
            if not all(att["ear"][v] for v in vs):
                skin_faces.append(vs)
            if p.material_index == 0:
                head.update(vs)
    shell = np.array(sorted({v for f in shell_faces for v in f}))
    tris = np.array([(f[0], f[k], f[k + 1]) for f in shell_faces for k in range(1, len(f) - 1)])
    tri_loops = np.array([(f[0], f[k], f[k + 1]) for f in shell_loops for k in range(1, len(f) - 1)])
    tri_face = np.array([i for i, f in enumerate(shell_faces) for _ in range(1, len(f) - 1)])
    shell_bvh = BVHTree.FromPolygons([Vector(p) for p in P], shell_faces)
    skin_v = np.array(sorted({v for f in skin_faces for v in f}))
    lift = np.zeros(n)
    for v in skin_v:
        hit = shell_bvh.ray_cast(Vector(P[v] - N[v] * 0.05), Vector(N[v]), 4.0)
        if hit[0] is not None:
            lift[v] = hit[3] - 0.05
    nb = [[] for _ in range(n)]
    for f in skin_faces:
        for i, v in enumerate(f):
            nb[v] += [f[i - 1], f[(i + 1) % len(f)]]
    for _ in range(3):
        lift[skin_v] = 0.5 * lift[skin_v] + 0.5 * np.array([lift[nb[v]].mean() for v in skin_v])
    ears = []
    E = np.nonzero(att["ear"])[0]
    for sgn in (-1, 1):
        Q = P[E[np.sign(P[E, 0]) == sgn]]
        _, _, Rot = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
        proj = (Q - Q.mean(0)) @ Rot.T
        c = Q.mean(0) + (0.5 * (proj.min(0) + proj.max(0))) @ Rot
        r = EAR_PAD * 0.5 * (proj.max(0) - proj.min(0))
        ears.append((c, Rot, r, float(r.max()) + 3.0))
    cls, _ = HR.closeups(sex)
    cov = np.zeros(n)
    cov[shell] = HR.coverage(cls, P[shell], N[shell])
    return dict(sex=sex, P=P, N=N, shell=shell, shell_faces=shell_faces, shell_loops=shell_loops, tris=tris,
                tri_loops=tri_loops, tri_face=tri_face, uv=uv.reshape(-1, 2), skin_faces=skin_faces,
                face_lift=np.array([lift[f].mean() for f in skin_faces]),
                bvh=BVHTree.FromPolygons([Vector(p) for p in P], skin_faces), ears=ears, ear=E,
                eye=np.nonzero(att["eye"])[0], head=np.array(sorted(head)), cov=cov)


def surface(m, q):
    """signed height (cm) of point q above the collision surface, and the surface normal there"""
    loc, nrm, idx, _ = m["bvh"].find_nearest(Vector(q))
    h = (q[0] - loc[0]) * nrm[0] + (q[1] - loc[1]) * nrm[1] + (q[2] - loc[2]) * nrm[2] - m["face_lift"][idx]
    for c, Rot, r, reach in m["ears"]:
        dq = np.asarray(q) - c
        if float(dq @ dq) > reach * reach:
            continue
        x = Rot @ dq / r
        f = float(np.linalg.norm(x)) + 1e-9
        g = Rot.T @ (x / r) / f
        gn = float(np.linalg.norm(g)) + 1e-9
        he = (f - 1) / gn
        if he < h:
            h, nrm = he, Vector(g / gn)
    return h, nrm


def frame(m, cov=None):
    """head landmarks (cm); the face zone from the hairline of coverage cov (per vertex; default this sex's)"""
    S = m["P"][m["shell"]]
    yf, yb, zt = S[:, 1].min(), S[:, 1].max(), S[:, 2].max()
    crown = S[np.argmin(np.linalg.norm(S - (0, yf + 0.62 * (yb - yf), zt + 5), axis=1))]
    E = m["P"][m["ear"]]
    F = dict(yf=yf, yb=yb, crown=crown, ear_z=E[:, 2].max(), ear_y=E[:, 1].min(), top=zt)
    Y = m["P"][m["eye"]]
    H = m["P"][m["head"]]
    F["eye_x"] = np.abs(Y[:, 0]).max()
    cov = (m["cov"] if cov is None else cov)[m["shell"]]
    front = S[(S[:, 1] < F["ear_y"] - FACE_BACK) & (cov > COVER) & (np.abs(S[:, 0]) < F["eye_x"] + 2.0)]
    F["face_z0"] = max(Y[:, 2].max() + FACE_TOP, front[:, 2].min() - 0.5) if len(front) else Y[:, 2].max() + FACE_TOP
    F["face_z1"] = H[H[:, 1] < F["ear_y"] - FACE_BACK][:, 2].min()
    return F


def keep_off_face(X, F, side):
    """points (S, n, 3) in the face zone moved out to FACE_CLEAR cm outside the eyes' outer corners, on the strand's
    side (S,) (+-1: its root's side of the parting; per point it would flip at the middle)"""
    w = F["eye_x"] + FACE_CLEAR
    sel = (X[..., 2] < F["face_z0"]) & (X[..., 2] > F["face_z1"]) & (X[..., 1] < F["ear_y"] - FACE_BACK) & \
        (np.abs(X[..., 0]) < w)
    X[..., 0] = np.where(sel, side[:, None] * w, X[..., 0])
    return X


def left_of_part(P, F):
    """in front of the crown, on the character's left of the parting"""
    ff = np.clip((F["crown"][1] - P[:, 1]) / (F["crown"][1] - F["yf"]), 0, 1)
    return (P[:, 0] >= PART_X * ff) & (ff > 0)


def comb_dir(P, n, F, left, comb="part"):
    """comb direction at the roots (tangent): "part": in front of the crown sideways away from the parting (left: the
    root's shell face is left of it, as the scalp's islands are cut) and back; behind the crown away from it.
    "back": back and down everywhere (no parting, no crown)"""
    if comb == "back":
        v = np.tile((0.0, 1.0, -SWEEP_DOWN), (len(P), 1))
        return unit(v - (v * n).sum(1, keepdims=True) * n)
    c = F["crown"]
    ff = np.clip((c[1] - P[:, 1]) / (c[1] - F["yf"]), 0, 1)
    side = np.where(ff > 0, np.where(left, 1.0, -1.0), np.where(P[:, 0] >= 0, 1.0, -1.0))
    v_front = np.stack([side, BACK_SWEEP * ff, np.zeros(len(P))], 1)
    w = smoothstep(c[1] - 1.5, c[1] + 1.5, P[:, 1])[:, None]
    v = v_front * (1 - w) + unit(P - c) * w
    v = v - (v * n).sum(1, keepdims=True) * n
    return unit(v)


def sample_roots(M):
    """GUIDES roots on the hair shell where either sex has hair (blue noise on the male): triangle, barycentric"""
    m = M["male"]
    P, T = m["P"], m["tris"]
    cv = np.maximum(M["male"]["cov"], M["female"]["cov"])
    A = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    K = 8000
    t = RNG.choice(len(T), K, p=A / A.sum())
    r1, r2 = np.sqrt(RNG.uniform(0, 1, K)), RNG.uniform(0, 1, K)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    ok = (cv[T[t]] * b).sum(1) > COVER
    t, b = t[ok], b[ok]
    X = (P[T[t]] * b[:, :, None]).sum(1)
    r = 1.1 * np.sqrt(A.sum() * ok.mean() / GUIDES)
    order = RNG.permutation(len(X))
    while True:
        keep = []
        for i in order:
            if not keep or np.min(np.linalg.norm(X[keep] - X[i], axis=1)) >= r:
                keep.append(i)
                if len(keep) == GUIDES:
                    break
        if len(keep) == GUIDES:
            break
        r *= 0.95
    print("guides: %d roots, %.2f cm apart" % (GUIDES, r), flush=True)
    return t[keep], b[keep]


def simulate(m, F, R0, d0, length, gap, side, style=None):
    """the guides (S, CHAIN, 3) cm draped from roots R0 in directions d0; side (S,) +-1: where they leave the face;
    style: its hold and grow_bend (see STYLES)"""
    style = style or {}
    grow_bend = style.get("grow_bend", GROW_BEND)
    hug = style.get("hug", False)
    S = len(R0)
    seg = length / (CHAIN - 1)
    s = seg[:, None] * np.arange(CHAIN)[None, :]
    margin = gap[:, None] * np.clip(s / RISE, 0, 1) + ROOT_GAP
    X = np.zeros((S, CHAIN, 3))
    for k in range(S):
        p, d = R0[k].copy(), d0[k].copy()
        X[k, 0] = p
        for i in range(1, CHAIN):
            d = unit(d + grow_bend * np.array((0.0, 0.0, -1.0)))   # (never balanced upright)
            q = p + d * seg[k]
            h, nrm = surface(m, q)
            if h < margin[k, i] or (hug and s[k, i] < style["hold"]):
                q = q + np.array(nrm) * (margin[k, i] - h)
            d = unit(q - p)
            p = q
            X[k, i] = p
    X = keep_off_face(X, F, side)
    # styled hair: the points within hold cm of the root pulled back to this combed path (fading out over 3 cm)
    X0 = X.copy()
    hold = np.zeros((S, CHAIN))
    if "hold" in style:
        hold = HOLD * (np.ones_like(s) if style["hold"] is None else smoothstep(style["hold"] + 3.0, style["hold"], s))
    X1 = R0 + d0 * seg[:, None]
    Xp = X.copy()
    inv = np.ones((S, CHAIN))
    inv[:, :2] = 0
    for it in range(ITERS):
        V = (X - Xp) * DAMP
        Xp = X.copy()
        X = X + V
        X[:, 2:, 2] -= GRAVITY
        for _ in range(CONSTRAINT_PASSES):
            for par in (0, 1):
                i = np.arange(par, CHAIN - 1, 2)
                dv = X[:, i + 1] - X[:, i]
                L = np.linalg.norm(dv, axis=2, keepdims=True) + 1e-9
                wa, wb = inv[:, i, None], inv[:, i + 1, None]
                corr = (L - seg[:, None, None]) / L * dv / np.maximum(wa + wb, 1e-9)
                X[:, i] += wa * corr
                X[:, i + 1] -= wb * corr
            for step, frac in ((2, BEND[0]), (4, BEND[1])):
                i = np.arange(0, CHAIN - step)
                dv = X[:, i + step] - X[:, i]
                L = np.linalg.norm(dv, axis=2, keepdims=True) + 1e-9
                wa, wb = inv[:, i, None], inv[:, i + step, None]
                corr = 0.5 * np.minimum(L - frac * step * seg[:, None, None], 0.0) / L * dv / \
                    np.maximum(wa + wb, 1e-9)
                X[:, i] += wa * corr
                X[:, i + step] -= wb * corr
            X[:, 0], X[:, 1] = R0, X1
        for k in range(S):
            for i in range(2, CHAIN):
                h, nrm = surface(m, X[k, i])
                if h < margin[k, i]:
                    X[k, i] += np.array(nrm) * (margin[k, i] - h)
                    Xp[k, i] = X[k, i] - (1 - FRICTION) * (X[k, i] - Xp[k, i])
        X = keep_off_face(X, F, side)
        X += hold[..., None] * (X0 - X)
        X[:, 0], X[:, 1] = R0, X1
        for _ in range(STRAIGHTEN[0]):
            X[:, 2:-1] += STRAIGHTEN[1] * (0.5 * (X[:, 1:-2] + X[:, 3:]) - X[:, 2:-1])
            X[:, -1] += STRAIGHTEN[1] * (2 * X[:, -2] - X[:, -3] - X[:, -1])
        Xb = X.copy()
        for i in range(2, CHAIN):
            X[:, i] = X[:, i - 1] + unit(X[:, i] - X[:, i - 1]) * seg[:, None]
        Xp += FTL_DAMP * (X - Xb)
        if it % 100 == 99:
            print("  iteration %d: still moving %.3f cm" % (it, np.abs(V).max()), flush=True)
    for _ in range(2):
        X[:, 2:-1] = 0.5 * X[:, 2:-1] + 0.25 * (X[:, 1:-2] + X[:, 3:])
    for k in range(S):
        for i in range(2, CHAIN):
            h, nrm = surface(m, X[k, i])
            if h < margin[k, i]:
                X[k, i] += np.array(nrm) * (margin[k, i] - h)
    return X


def guides(m, t, b, cov, face_left, style):
    """this sex's draped guides (cm) of the style from the shared roots; the face zone from the hairline of cov (both sexes'
    hair: roots where only the other sex has hair comb aside too, they do not hang over the face)"""
    rng = np.random.default_rng(11)                       # the same jitter / lengths for both sexes
    F = frame(m, cov)
    tri = m["tris"][t]
    R = (m["P"][tri] * b[:, :, None]).sum(1)
    Nr = unit((m["N"][tri] * b[:, :, None]).sum(1))
    left = face_left[m["tri_face"][t]]
    parted = style["comb"] == "part"
    side = np.where(left & parted, 1.0, np.where((R[:, 1] < F["crown"][1]) & parted, -1.0, np.sign(R[:, 0] + 1e-9)))
    d0 = comb_dir(R, Nr, F, left, style["comb"])
    jit = np.radians(DIR_JITTER) * rng.normal(0, 1, len(R))
    d0 = unit(d0 * np.cos(jit)[:, None] + np.cross(Nr, d0) * np.sin(jit)[:, None])
    d0 = unit(d0 + ROOT_LIFT * Nr)
    if "long" in style:
        l_front, l_side, l_back = style["long"]
        back = np.clip((R[:, 1] - F["ear_y"]) / max(F["yb"] - F["ear_y"], 1e-3), 0, 1)
        front = smoothstep(F["ear_y"] + 1.0, F["ear_y"] - 2.0, R[:, 1])
        L = (l_side + (l_back - l_side) * back) * (1 - front) + l_front * front
        L = L * (1 + V_BACK * back * np.clip(1 - np.abs(R[:, 0]) / V_HALF, 0, 1))
    else:
        l_top, l_side = style["cut"]
        L = l_side + (l_top - l_side) * smoothstep(F["ear_z"], F["ear_z"] + 0.6 * (F["top"] - F["ear_z"]), R[:, 2])
    L = L * C.HEIGHT[m["sex"]] / C.HEIGHT["female"] * rng.uniform(*LEN_RAND, len(R))
    gap = GAP[0] + (GAP[1] - GAP[0]) * smoothstep(F["ear_z"], F["top"], R[:, 2]) + GAP_JIT * rng.uniform(-1, 1, len(R))
    tag = "" if style is STYLES[0] else "_" + style["key"]
    cache = os.path.join(C.WORK, f"groom_guides_{m['sex']}{tag}.npy")
    if os.environ.get("GROOM_REUSE") and os.path.exists(cache):
        X = np.load(cache)
        if X.shape == (len(R), CHAIN, 3) and np.allclose(X[:, 0], R + Nr * ROOT_GAP, atol=1e-3):
            print("%s, %s: the guides of the last run" % (m["sex"], style["name"]), flush=True)
            return X
    print("%s, %s: %d guides, %.1f-%.1f cm long" % (m["sex"], style["name"], len(R), L.min(), L.max()), flush=True)
    X = simulate(m, F, R + Nr * ROOT_GAP, d0, L, gap, side, style)
    os.makedirs(C.WORK, exist_ok=True)
    np.save(cache, X)
    return X


# ---------------------------------------------------------------- the groom in a .blend

def remove_groom():
    for name in (HAIR, SCALP, COLLIDER, HAIR + "_Probe"):
        ob = bpy.data.objects.get(name)
        if ob is not None:
            data = ob.data
            bpy.data.objects.remove(ob)
            if data is not None and data.users == 0:
                (bpy.data.hair_curves if ob_type_is_curves(data) else bpy.data.meshes).remove(data)
    for coll, name in ((bpy.data.node_groups, TREE), (bpy.data.node_groups, TREE + "_Probe"),
                       (bpy.data.node_groups, TREE + "_Rest"),
                       (bpy.data.materials, MAT), (bpy.data.collections, COLL)):
        if name in coll:
            coll.remove(coll[name])


def ob_type_is_curves(data):
    return isinstance(data, bpy.types.Curves)


def add_driver(owner, path, target, data_path, id_type="OBJECT"):
    fc = owner.driver_add(path)
    drv = fc.driver
    drv.type = "AVERAGE"
    while drv.variables:
        drv.variables.remove(drv.variables[0])
    var = drv.variables.new()
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = id_type
    var.targets[0].id = target
    var.targets[0].data_path = data_path
    return fc


def follower(name, body, src, faces, coll, uv=None, attrs=None):
    """a mesh of the body's vertices src (faces index into src), with the body's shape keys (driven by the body's)
    and skin weights (armature modifier): it deforms as the body does"""
    me_b = body.data
    n = len(me_b.vertices)
    P = np.zeros(n * 3)
    me_b.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in P[src]], [], faces)
    if uv is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    for k, v in (attrs or {}).items():
        v = np.asarray(v, np.float32)
        if v.ndim == 2:
            me.attributes.new(k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v.ravel())
        else:
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", v)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.parent = body.parent
    ob.matrix_parent_inverse = body.matrix_parent_inverse.copy()
    ob.matrix_basis = body.matrix_basis.copy()
    # skin weights
    groups = {g.index: ob.vertex_groups.new(name=g.name) for g in body.vertex_groups}
    for i, v in enumerate(src):
        for ge in me_b.vertices[int(v)].groups:
            if ge.weight > 1e-5:
                groups[ge.group].add([i], ge.weight, "REPLACE")
    for mod in body.modifiers:
        if mod.type == "ARMATURE":
            am = ob.modifiers.new("Armature", "ARMATURE")
            am.object = mod.object
    # shape keys, driven by the body's
    keys = body.data.shape_keys
    ob.shape_key_add(name=keys.reference_key.name, from_mix=False)
    co = np.zeros(n * 3)
    for kb in keys.key_blocks:
        if kb == keys.reference_key:
            continue
        kb.data.foreach_get("co", co)
        nk = ob.shape_key_add(name=kb.name, from_mix=False)
        nk.data.foreach_set("co", co.reshape(-1, 3)[src].ravel())
        nk.slider_min, nk.slider_max = kb.slider_min, kb.slider_max
        nk.value = 0.0
    return ob


def drive_keys(ob, body):
    keys = body.data.shape_keys
    for nk in ob.data.shape_keys.key_blocks[1:]:
        add_driver(nk, "value", keys, 'key_blocks["%s"].value' % nk.name, id_type="KEY")


def scalp_object(body, M, sexes, coll, face_left):
    """the hair shell where either sex of this file has hair: the groom's surface; the front left of the parting its
    own mesh island; per vertex density_m / density_f, and rest_m / rest_f: its rest position (rest_position, what
    the strands are deformed from) is rest_m blended into rest_f by Body Sex (base_shared: the male body into the
    female one, so at Body_Sex 1 her hair is exactly her own, not the male's turned with every scalp triangle)"""
    m0 = M[sexes[0]]
    cov_m = M["male"]["cov"] if "male" in sexes else M["female"]["cov"]
    cov_f = M["female"]["cov"] if "female" in sexes else M["male"]["cov"]
    cv = np.maximum(cov_m, cov_f)
    src, faces, uvs, index = [], [], [], {}
    for fi, (vs, ls) in enumerate(zip(m0["shell_faces"], m0["shell_loops"])):
        if cv[vs].max() < 0.3:
            continue
        isl = bool(face_left[fi])
        f = []
        for v in vs:
            if (v, isl) not in index:
                index[(v, isl)] = len(src)
                src.append(v)
            f.append(index[(v, isl)])
        faces.append(f)
        uvs += [m0["uv"][li] for li in ls]
    src = np.array(src)
    basis = np.array([v.co for v in body.data.vertices])[src]
    rest_f = M["female"]["P"][src] / 100 if len(sexes) == 2 else basis
    ob = follower(SCALP, body, src, faces, coll, uv=uvs,
                  attrs={"density_m": smoothstep(0.3, 0.7, cov_m[src]), "density_f": smoothstep(0.3, 0.7, cov_f[src]),
                         "rest_m": basis, "rest_f": rest_f})
    ob.add_rest_position_attribute = False
    # nb: each vertex's neighbour furthest along +U, the tangent reference of the groom's deform (it turns with the
    # surface, the same on the rest and the posed scalp, and smooth across it: the UVs run the same way everywhere)
    vuv = np.zeros((len(src), 2))
    cnt = np.zeros(len(src))
    k = 0
    for f in faces:
        for v in f:
            vuv[v] += uvs[k]
            cnt[v] += 1
            k += 1
    vuv /= np.maximum(cnt, 1)[:, None]
    best = np.full(len(src), -np.inf)
    nb = np.arange(len(src))
    for f in faces:
        for i, v in enumerate(f):
            for w in (f[i - 1], f[(i + 1) % len(f)]):
                d = vuv[w] - vuv[v]
                s = d[0] / (np.linalg.norm(d) + 1e-12)
                if s > best[v]:
                    best[v], nb[v] = s, w
    ob.data.attributes.new("nb", "INT", "POINT").data.foreach_set("value", nb.astype(np.int32))
    nt = bpy.data.node_groups.new(TREE + "_Rest", "GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    sk = nt.interface.new_socket("Body Sex", in_out="INPUT", socket_type="NodeSocketFloat")
    sk.min_value, sk.max_value = 0.0, 1.0
    gi, go = nt.nodes.new("NodeGroupInput"), nt.nodes.new("NodeGroupOutput")
    store = nt.nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type, store.domain = "FLOAT_VECTOR", "POINT"
    store.inputs["Name"].default_value = "rest_position"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    for sock, name in ((mix.inputs[4], "rest_m"), (mix.inputs[5], "rest_f")):
        n = nt.nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = "FLOAT_VECTOR"
        n.inputs["Name"].default_value = name
        nt.links.new(n.outputs["Attribute"], sock)
    nt.links.new(gi.outputs["Body Sex"], mix.inputs["Factor"])
    nt.links.new(gi.outputs[0], store.inputs[0])
    nt.links.new(mix.outputs[1], store.inputs["Value"])
    nt.links.new(store.outputs[0], go.inputs[0])
    mod = ob.modifiers.new("Rest", "NODES")                    # (after the armature)
    mod.node_group = nt
    keys = body.data.shape_keys
    if "Body_Sex" in keys.key_blocks:
        add_driver(ob, 'modifiers["Rest"]["%s"]' % sk.identifier, keys, 'key_blocks["Body_Sex"].value', id_type="KEY")
    ob.hide_render = True
    print("scalp: %d faces, %d verts" % (len(faces), len(src)), flush=True)
    return ob


def collider_object(body, m0, coll):
    faces = m0["skin_faces"] + m0["shell_faces"]
    src = np.array(sorted({v for f in faces for v in f}))
    idx = {int(v): i for i, v in enumerate(src)}
    ob = follower(COLLIDER, body, src, [[idx[v] for v in f] for f in faces], coll)
    ob.hide_render = True
    return ob


def curves_object(name, X, uvc, surf, body, coll, attrs=None):
    """hair curves (all the same point count) X (S, n, 3) m, their surface UVs uvc (S, 2)"""
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([X.shape[1]] * len(X))
    cu.position_data.foreach_set("vector", X.astype(np.float32).ravel())
    a = cu.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    a.data.foreach_set("vector", np.asarray(uvc, np.float32).ravel())
    for k, v in (attrs or {}).items():
        cu.attributes.new(k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(v, np.float32).ravel())
    cu.surface = surf
    cu.surface_uv_map = "UVMap"
    ob = bpy.data.objects.new(name, cu)
    coll.objects.link(ob)
    ob.parent = body.parent
    ob.matrix_parent_inverse = body.matrix_parent_inverse.copy()
    ob.matrix_basis = body.matrix_basis.copy()
    return ob


def melanin_rgb(melanin, redness):
    """the direct colour (linear RGB) Cycles' melanin parametrization comes to (its absorption, through its
    colour-to-absorption mapping at ROUGHNESS, inverted)"""
    q = -np.log(max(1.0 - melanin, 1e-4))
    sigma = q * (1 - redness) * np.array(EUMELANIN) + q * redness * np.array(PHEOMELANIN)
    return np.exp(-roughness_fac() * np.sqrt(sigma))


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def roughness_fac(x=ROUGHNESS):
    return (((((0.245 * x) + 5.574) * x - 10.73) * x + 2.532) * x - 0.215) * x + 5.969


def hair_material():
    """Principled Hair BSDF (Chiang), coloured directly (EEVEE, the viewport's Material Preview, ignores melanin):
    the colour of the HairColor preset or, Custom, of Melanin / Redness (as Cycles computes it); in locks (the
    groom's lock attribute: a random value per LOCK_SIZE cell at the root) under Locks the Lock Color; each strand
    a little darker or lighter, the tips lighter with Lighter Tips. Value nodes named as PROPS' inputs (driven)."""
    mat = bpy.data.materials.new(MAT)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    new, link = nt.nodes.new, nt.links.new
    out = new("ShaderNodeOutputMaterial")
    h = new("ShaderNodeBsdfHairPrincipled")
    h.name = "Hair BSDF"
    h.model = "CHIANG"                          # (the direct colour mapping is Chiang's: Huang turns blond olive)
    h.parametrization = "COLOR"
    h.inputs["Roughness"].default_value = ROUGHNESS
    h.inputs["Radial Roughness"].default_value = ROUGHNESS
    h.inputs["Random Roughness"].default_value = 0.15
    link(h.outputs[0], out.inputs["Surface"])
    val = {}
    for _, name, default, *_ in PROPS:
        if name not in GROOM_INPUTS:
            n = new("ShaderNodeValue")
            n.name = n.label = name
            n.outputs[0].default_value = default
            val[name] = n.outputs[0]

    def math(op, a, b=None, kind="ShaderNodeMath"):
        n = new(kind)
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]

    def vmath(op, a, b=None, c=None):
        n = new("ShaderNodeVectorMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                link(v, n.inputs[i])
            elif op == "SCALE" and i == 3:
                n.inputs["Scale"].default_value = v
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]

    def ramp(index):
        """the preset colour at index (constant ramp: element i at i / len(COLORS))"""
        r = new("ShaderNodeValToRGB")
        cr = r.color_ramp
        cr.interpolation = "CONSTANT"
        while len(cr.elements) < len(COLORS):
            cr.elements.new(0.5)
        for i, (_, c) in enumerate(COLORS):
            rgb = srgb_to_linear(c[1]) if c[0] == "srgb" else melanin_rgb(*c)
            cr.elements[i].position = i / len(COLORS)
            cr.elements[i].color = (*[float(x) for x in rgb], 1.0)
        link(math("DIVIDE", math("ADD", index, 0.5), len(COLORS)), r.inputs["Fac"])
        return r.outputs["Color"]

    # Custom: Cycles' melanin to absorption, to the direct colour exp(-f sqrt(sigma)) = (e^-f)^sqrt(sigma)
    q = math("MULTIPLY", math("LOGARITHM", math("MAXIMUM", math("SUBTRACT", 1.0, val["Melanin"]), 1e-4),
                              2.718281828), -1.0)
    eu = math("MULTIPLY", q, math("SUBTRACT", 1.0, val["Melanin Redness"]))
    ph = math("MULTIPLY", q, val["Melanin Redness"])
    sig_e = new("ShaderNodeVectorMath")
    sig_e.operation = "SCALE"
    sig_e.inputs[0].default_value = EUMELANIN
    link(eu, sig_e.inputs["Scale"])
    sig = new("ShaderNodeVectorMath")
    sig.operation = "MULTIPLY_ADD"
    link(ph, sig.inputs[0])                     # (float to vector: (ph, ph, ph))
    sig.inputs[1].default_value = PHEOMELANIN
    link(sig_e.outputs[0], sig.inputs[2])
    e = float(np.exp(-roughness_fac()))
    custom = vmath("POWER", (e, e, e), vmath("POWER", sig.outputs[0], (0.5, 0.5, 0.5)))
    base = new("ShaderNodeMix")
    base.data_type = "RGBA"
    link(math("LESS_THAN", val["Hair Color"], 0.5), base.inputs["Factor"])
    link(ramp(math("SUBTRACT", val["Hair Color"], 1.0)), base.inputs[6])
    link(custom, base.inputs[7])
    # the locks
    lock = new("ShaderNodeAttribute")
    lock.attribute_type, lock.attribute_name = "GEOMETRY", "lock"
    col = new("ShaderNodeMix")
    col.data_type = "RGBA"
    link(math("LESS_THAN", lock.outputs["Fac"], val["Locks"]), col.inputs["Factor"])
    link(base.outputs[2], col.inputs[6])
    link(ramp(val["Lock Color"]), col.inputs[7])
    # each strand darker or lighter; the tips lighter: colour ^ p (less or more pigment)
    info = new("ShaderNodeHairInfo")
    var = math("ADD", 1.0, math("MULTIPLY", math("SUBTRACT", info.outputs["Random"], 0.5), 2 * STRAND_VAR))
    tip = new("ShaderNodeMapRange")
    tip.interpolation_type = "SMOOTHSTEP"
    link(info.outputs["Intercept"], tip.inputs["Value"])
    tip.inputs["From Min"].default_value, tip.inputs["From Max"].default_value = 0.3, 1.0
    p = math("MULTIPLY", var, math("SUBTRACT", 1.0, math("MULTIPLY", math("MULTIPLY", tip.outputs["Result"],
                                                                           val["Lighter Tips"]), TIP_LIGHT)))
    pv = new("ShaderNodeCombineXYZ")
    for i in range(3):
        link(p, pv.inputs[i])
    link(vmath("POWER", col.outputs[2], pv.outputs[0]), h.inputs["Color"])
    for i, n in enumerate(nt.nodes):
        n.location = (220 * (i % 8), -200 * (i // 8))
    return mat


def surface_deform(nt, scalp, named):
    """Deform Curves on Surface, from the scalp's rest_position rather than its original mesh: each strand turns
    and moves rigidly with the scalp frame (normal; tangent towards the +U neighbour nb) at its root's UV, from the
    rest scalp to the evaluated one. (The built-in node moves the strands from the original mesh, the male body in
    base_shared, whatever the Body_Sex blend of the rest position.) Returns the Set Position node doing it."""
    new, link = nt.nodes.new, nt.links.new
    info = new("GeometryNodeObjectInfo")
    info.transform_space = "ORIGINAL"
    info.inputs["Object"].default_value = scalp

    def store(geo, name, value):
        n = new("GeometryNodeStoreNamedAttribute")
        n.data_type, n.domain = "FLOAT_VECTOR", "POINT"
        n.inputs["Name"].default_value = name
        link(geo, n.inputs["Geometry"])
        link(value, n.inputs["Value"])
        return n.outputs[0]

    def to_nb(geo):
        """the vector from each vertex to its +U neighbour on geo"""
        s = new("GeometryNodeSampleIndex")
        s.data_type, s.domain = "FLOAT_VECTOR", "POINT"
        link(geo, s.inputs["Geometry"])
        link(new("GeometryNodeInputPosition").outputs[0], s.inputs["Value"])
        link(named("nb", "INT"), s.inputs["Index"])
        d = new("ShaderNodeVectorMath")
        d.operation = "SUBTRACT"
        link(s.outputs[0], d.inputs[0])
        link(new("GeometryNodeInputPosition").outputs[0], d.inputs[1])
        return d.outputs[0]

    g = info.outputs["Geometry"]
    g = store(g, "p_cur", new("GeometryNodeInputPosition").outputs[0])
    g = store(g, "n_cur", new("GeometryNodeInputNormal").outputs[0])
    g = store(g, "t_cur", to_nb(g))
    rest = new("GeometryNodeSetPosition")
    link(g, rest.inputs["Geometry"])
    link(named("rest_position", "FLOAT_VECTOR"), rest.inputs["Position"])
    g = store(rest.outputs[0], "t_rest", to_nb(rest.outputs[0]))     # (now the positions are the rest ones)
    g = store(g, "n_rest", new("GeometryNodeInputNormal").outputs[0])  # (per vertex, as n_cur: not per face corner)
    uv = named("surface_uv_coordinate", "FLOAT_VECTOR")
    valid = []

    def sample(value):
        s = new("GeometryNodeSampleUVSurface")
        s.data_type = "FLOAT_VECTOR"
        link(g, s.inputs["Mesh"])
        link(value, s.inputs["Value"])
        link(named("UVMap", "FLOAT_VECTOR"), s.inputs["UV Map"])
        link(uv, s.inputs["Sample UV"])
        valid.append(s.outputs["Is Valid"])
        return s.outputs["Value"]

    def frame(n, t):
        r = new("FunctionNodeAxesToRotation")
        r.primary_axis, r.secondary_axis = "Z", "X"
        link(n, r.inputs["Primary Axis"])
        link(t, r.inputs["Secondary Axis"])
        return r.outputs[0]

    p_rest = sample(new("GeometryNodeInputPosition").outputs[0])
    r_rest = frame(sample(named("n_rest", "FLOAT_VECTOR")), sample(named("t_rest", "FLOAT_VECTOR")))
    r_cur = frame(sample(named("n_cur", "FLOAT_VECTOR")), sample(named("t_cur", "FLOAT_VECTOR")))
    rel = new("ShaderNodeVectorMath")
    rel.operation = "SUBTRACT"
    link(new("GeometryNodeInputPosition").outputs[0], rel.inputs[0])
    link(p_rest, rel.inputs[1])
    inv = new("FunctionNodeInvertRotation")
    link(r_rest, inv.inputs[0])
    back = new("FunctionNodeRotateVector")
    link(rel.outputs[0], back.inputs["Vector"])
    link(inv.outputs[0], back.inputs["Rotation"])
    fwd = new("FunctionNodeRotateVector")
    link(back.outputs[0], fwd.inputs["Vector"])
    link(r_cur, fwd.inputs["Rotation"])
    add = new("ShaderNodeVectorMath")
    add.operation = "ADD"
    link(fwd.outputs[0], add.inputs[0])
    link(sample(named("p_cur", "FLOAT_VECTOR")), add.inputs[1])
    out = new("GeometryNodeSetPosition")
    link(add.outputs[0], out.inputs["Position"])
    link(valid[0], out.inputs["Selection"])     # roots off the scalp's UVs stay put (as with the built-in node)
    return out


def face_zone(m):
    """the box (m) in front of the eyes that no strand may enter: half width, front y limit, z range"""
    Y = m["P"][m["eye"]] / 100
    return np.array([np.abs(Y[:, 0]).max(), Y[:, 1].max() + 0.01, Y[:, 2].mean() - 0.12, Y[:, 2].mean() + 0.03])


def groom_tree(scalp, collider, mat, density, zones):
    f = os.path.join(bpy.utils.system_resource("DATAFILES"), "assets", "nodes", "procedural_hair_node_assets.blend")
    with bpy.data.libraries.load(f) as (src, dst):
        dst.node_groups = [g for g in ASSETS if g not in bpy.data.node_groups]
    nt = bpy.data.node_groups.new(TREE, "GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    for _, name, default, lo, hi, desc in PROPS:
        if name in GROOM_INPUTS:
            sk = nt.interface.new_socket(name, in_out="INPUT",
                                         socket_type="NodeSocketInt" if isinstance(default, int) else "NodeSocketFloat")
            sk.default_value, sk.min_value, sk.max_value, sk.description = default, lo, hi, desc
    sk = nt.interface.new_socket("Body Sex", in_out="INPUT", socket_type="NodeSocketFloat")
    sk.default_value, sk.min_value, sk.max_value = 0.0, 0.0, 1.0
    sk.description = "0 male, 1 female (base_shared: driven by the Body_Sex shape key)"
    gin, gout = nt.nodes.new("NodeGroupInput"), nt.nodes.new("NodeGroupOutput")

    def group(name, **vals):
        n = nt.nodes.new("GeometryNodeGroup")
        n.node_tree = bpy.data.node_groups[name]
        for k, v in vals.items():
            sock = [s for s in n.inputs if s.name == k.replace("_", " ")]
            if isinstance(v, bpy.types.Object):
                sock = [s for s in sock if s.type == "OBJECT"]
            sock[0].default_value = v
        return n

    def named(name, dtype):
        n = nt.nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def math(op, a, b, kind="ShaderNodeMath"):
        n = nt.nodes.new(kind)
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]

    sex = gin.outputs["Body Sex"]

    def per_style(dtype, values):
        """Index Switch by Style: values (sockets or constants), one per style"""
        n = nt.nodes.new("GeometryNodeIndexSwitch")
        n.data_type = dtype
        while len(n.index_switch_items) < len(values):
            n.index_switch_items.new()
        nt.links.new(gin.outputs["Style"], n.inputs["Index"])
        for i, v in enumerate(values):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, n.inputs[i + 1])
            else:
                n.inputs[i + 1].default_value = v
        return n.outputs[0]

    # the style's guides, and (base_shared) the male guides blended into the female ones (attributes that do not
    # exist read 0: style 0's offset, the sex offsets elsewhere)
    blend = nt.nodes.new("GeometryNodeSetPosition")
    off = nt.nodes.new("ShaderNodeVectorMath")
    off.operation = "MULTIPLY_ADD"
    nt.links.new(per_style("VECTOR", [named("sex_offset_%d" % i, "FLOAT_VECTOR") for i in range(len(STYLES))]),
                 off.inputs[0])
    nt.links.new(sex, off.inputs[1])
    nt.links.new(per_style("VECTOR", [named("style_offset_%d" % i, "FLOAT_VECTOR") for i in range(len(STYLES))]),
                 off.inputs[2])
    nt.links.new(off.outputs[0], blend.inputs["Offset"])
    interp = group("Interpolate Hair Curves", Surface=scalp, Surface_Rest_Position=True, Part_by_Mesh_Islands=True,
                   Interpolation_Guides=INTERP, Density=density, Seed=3)
    interp.inputs["Surface Input Type"].default_value = "Object"
    # strands from the guides of their own side of the parting only in the parted styles
    nt.links.new(per_style("BOOLEAN", [st["comb"] == "part" for st in STYLES]), interp.inputs["Part by Mesh Islands"])
    nt.links.new(named("UVMap", "FLOAT_VECTOR"), interp.inputs["Surface UV Map"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    nt.links.new(sex, mix.inputs["Factor"])
    nt.links.new(named("density_m", "FLOAT"), mix.inputs["A"])
    nt.links.new(named("density_f", "FLOAT"), mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], interp.inputs["Density Mask"])
    nt.links.new(gin.outputs["Viewport Amount"], interp.inputs["Viewport Amount"])
    # lock: per strand, a random value per LOCK_SIZE Voronoi cell at its root (the material's colour locks)
    poc = nt.nodes.new("GeometryNodePointsOfCurve")
    root = nt.nodes.new("GeometryNodeFieldAtIndex")
    root.domain, root.data_type = "POINT", "FLOAT_VECTOR"
    nt.links.new(poc.outputs["Point Index"], root.inputs["Index"])
    nt.links.new(nt.nodes.new("GeometryNodeInputPosition").outputs[0], root.inputs["Value"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 1.0 / LOCK_SIZE
    nt.links.new(root.outputs[0], vor.inputs["Vector"])
    lxyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vor.outputs["Color"], lxyz.inputs[0])
    lock = nt.nodes.new("GeometryNodeStoreNamedAttribute")
    lock.data_type, lock.domain = "FLOAT", "CURVE"
    lock.inputs["Name"].default_value = "lock"
    nt.links.new(lxyz.outputs[0], lock.inputs["Value"])
    clump = group("Clump Hair Curves", Shape=CLUMP["shape"], Tip_Spread=CLUMP["tip_spread"], Existing_Guide_Map=True,
                  Seed=5)
    nt.links.new(interp.outputs["Guide Index"], clump.inputs["Guide Index"])   # its own guide: not across the parting
    # per strand: its length / LEN_REF, at most 1 (short styles: weaker clumps, frizz, waves and sway)
    k = math("MINIMUM", math("DIVIDE", nt.nodes.new("GeometryNodeSplineLength").outputs["Length"], LEN_REF), 1.0)
    nt.links.new(math("MULTIPLY", gin.outputs["Clump"], k), clump.inputs["Factor"])
    fine = group("Clump Hair Curves", Factor=FINE_CLUMP["factor"], Shape=FINE_CLUMP["shape"],
                 Tip_Spread=FINE_CLUMP["tip_spread"], Existing_Guide_Map=False, Guide_Distance=FINE_CLUMP["distance"],
                 Seed=13)
    jitter = group("Hair Curves Noise", Scale=JITTER["scale"], Offset_per_Curve=1.0, Seed=17)
    nt.links.new(math("MULTIPLY", k, JITTER["distance"]), jitter.inputs["Distance"])
    frizz = group("Frizz Hair Curves", Seed=9)
    nt.links.new(math("MULTIPLY", k, FRIZZ["distance"]), frizz.inputs["Distance"])
    nt.links.new(gin.outputs["Frizz"], frizz.inputs["Factor"])
    noise = group("Hair Curves Noise", Scale=NOISE["scale"], Seed=11)
    nt.links.new(math("MULTIPLY", math("MULTIPLY", gin.outputs["Waviness"], NOISE["distance"]), k),
                 noise.inputs["Distance"])
    # strands that would still fall over the face (children between guides beside the parting: a few in
    # thousands) are left out; in rest space, the zone blended by Body Sex
    zone = []
    for a, b in zip(*zones):
        z = nt.nodes.new("ShaderNodeMix")
        z.data_type = "FLOAT"
        nt.links.new(sex, z.inputs["Factor"])
        z.inputs["A"].default_value, z.inputs["B"].default_value = float(a), float(b)
        zone.append(z.outputs["Result"])
    xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nt.nodes.new("GeometryNodeInputPosition").outputs[0], xyz.inputs[0])
    inside = math("MULTIPLY", math("MULTIPLY", math("LESS_THAN", math("ABSOLUTE", xyz.outputs[0], 0.0), zone[0]),
                                   math("LESS_THAN", xyz.outputs[1], zone[1])),
                  math("MULTIPLY", math("GREATER_THAN", xyz.outputs[2], zone[2]),
                       math("LESS_THAN", xyz.outputs[2], zone[3])))
    per = nt.nodes.new("GeometryNodeFieldOnDomain")
    per.domain, per.data_type = "CURVE", "FLOAT"
    nt.links.new(inside, per.inputs[0])
    clear = nt.nodes.new("GeometryNodeDeleteGeometry")
    clear.domain = "CURVE"
    nt.links.new(math("GREATER_THAN", per.outputs[0], 0.0), clear.inputs["Selection"])
    deform = surface_deform(nt, scalp, named)
    wrap = group("Shrinkwrap Hair Curves", Surface=collider, Offset_Distance=COLLIDE_OFFSET, Above_Surface=0.0,
                 Smoothing_Steps=0)
    wrap.inputs["Surface Input Type"].default_value = "Object"
    trim = group("Trim Hair Curves", Replace_Length=True)
    rnd = nt.nodes.new("FunctionNodeRandomValue")
    rnd.inputs["Min"].default_value, rnd.inputs["Max"].default_value = LEN_CUT_RAND, 1.0
    cut = math("MULTIPLY", math("DIVIDE", gin.outputs["Hair Length"], 100.0), rnd.outputs["Value"])
    nt.links.new(math("MINIMUM", nt.nodes.new("GeometryNodeSplineLength").outputs["Length"], cut), trim.inputs["Length"])
    gone = nt.nodes.new("GeometryNodeDeleteGeometry")
    gone.domain = "CURVE"
    nt.links.new(math("LESS_THAN", gin.outputs["Hair Length"], 0.5), gone.inputs["Selection"])
    prof = group("Set Hair Curve Profile", Radius=RADIUS, Shape=0.3, Factor_Min=TIP)
    setm = nt.nodes.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = mat
    chain = [gin, blend, interp, lock, clump, fine, jitter, frizz, noise, clear, deform, wrap, trim, gone, prof, setm, gout]
    for a, b in zip(chain, chain[1:]):
        nt.links.new(a.outputs[0], b.inputs[0])
    for i, n in enumerate(chain):
        n.location = (240 * i, 0)
    return nt


def body_props(body, hair, mat):
    """the body's hair properties, driving the groom's inputs and the material"""
    mod = hair.modifiers["Groom"]
    items = mod.node_group.interface.items_tree
    for prop, name, default, lo, hi, desc in PROPS:
        body[prop] = default
        body.id_properties_ui(prop).update(min=lo, max=hi, soft_min=lo, soft_max=hi, default=default,
                                           step=100 if hi > 10 else 1, description=desc)
        if prop in MENUS:                                      # a menu
            body.id_properties_ui(prop).update(items=[(n.upper().replace(" ", "_"), n, "", i)
                                                      for i, n in enumerate(MENUS[prop])])
        if name in GROOM_INPUTS:
            add_driver(hair, 'modifiers["Groom"]["%s"]' % items[name].identifier, body, '["%s"]' % prop)
        else:
            add_driver(mat.node_tree.nodes[name].outputs[0], "default_value", body, '["%s"]' % prop)
    keys = body.data.shape_keys
    if "Body_Sex" in keys.key_blocks:
        add_driver(hair, 'modifiers["Groom"]["%s"]' % items["Body Sex"].identifier, keys,
                   'key_blocks["Body_Sex"].value', id_type="KEY")


def build(blend, obj_name, sexes, M, X, roots, face_left):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    remove_groom()
    body = bpy.data.objects[obj_name]
    coll = bpy.data.collections.new(COLL)
    bpy.context.scene.collection.children.link(coll)
    m0 = M[sexes[0]]
    t, b = roots
    # the guides' surface UVs (the shell triangle's UVs, barycentric)
    uvc = (m0["uv"][m0["tri_loops"][t]] * b[:, :, None]).sum(1)
    scalp = scalp_object(body, M, sexes, coll, face_left)
    collider = collider_object(body, m0, coll)
    G = X[0][sexes[0]] / 100
    # the other styles as offsets from the first (style_offset_<i>); base_shared: the female guides as offsets too
    # (sex_offset_<i>; rest space blends into hers with Body Sex, see scalp_object)
    attrs = {}
    for i, Xs in enumerate(X):
        if i:
            attrs["style_offset_%d" % i] = Xs[sexes[0]] / 100 - G
        if len(sexes) == 2:
            attrs["sex_offset_%d" % i] = (Xs["female"] - Xs[sexes[0]]) / 100
    drive_keys(scalp, body)
    drive_keys(collider, body)
    hair = curves_object(HAIR, G, uvc, scalp, body, coll, attrs)
    area = sum(p.area for p in scalp.data.polygons)          # m2 (the density mask leaves out what has no hair)
    mat = hair_material()
    hair.modifiers.new("Groom", "NODES").node_group = groom_tree(scalp, collider, mat, CHILD_DENSITY * 1e4,
                                                                 [face_zone(M[s if s in sexes else sexes[0]])
                                                                  for s in ("male", "female")])
    body_props(body, hair, mat)
    for ob in (scalp, collider):
        ob.hide_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.wm.save_mainfile()
    print("%s: groom of %d guides (%.0f cm2 scalp, ~%d strands)" % (
        blend, len(G), area * 1e4, CHILD_DENSITY * area * 1e4 * 0.85), flush=True)


def main():
    M = {sex: load(sex) for sex in ("male", "female")}
    assert len(M["male"]["P"]) == len(M["female"]["P"]) and (M["male"]["tris"] == M["female"]["tris"]).all()
    roots = sample_roots(M)
    cov = np.maximum(M["male"]["cov"], M["female"]["cov"])
    # per shell face: left of the parting (face centre, on the male): the scalp's islands and the comb side
    m = M["male"]
    face_left = left_of_part(np.array([m["P"][f].mean(0) for f in m["shell_faces"]]), frame(m, cov))
    X = [{sex: guides(M[sex], *roots, cov, face_left, st) for sex in M} for st in STYLES]
    for blend, obj, sexes in BLENDS:
        build(blend, obj, sexes, M, X, roots, face_left)


if __name__ == "__main__":
    main()
