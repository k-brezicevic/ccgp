"""Eyeballs for the three outputs (run after build_rig.py, before build_textures.py).

  blender -b --factory-startup -P scripts/build_eyes.py

The low-poly face closes each eye with a slightly recessed surface inside the lid margin (face_build.build_eye). Here
that surface is removed, the lid margin gets an inner rim (a strip running back from the margin onto the eyeball, so
no gap shows between lid and ball), and each eye gets an eyeball: a sphere of radius EYE_R with a corneal bulge,
pole forward, in its own material slot "Eye" (index 2) with its own 0-1 UV square (azimuthal map around the front
pole: the centre of the square is the pupil, see build_textures.eye_texture).

Placement from the head close-ups (face_landmarks.json): the ball centre at the iris centre of the front photo
(front.iris), its corneal apex at the front of the cornea in the side photo (side.cornea_front). The face was built
from a visual hull, which fills the eye sockets up to the nose-bridge profile (the inner eye corner ended up ~1 cm in
front of the cornea), so the lids are fitted to the ball: the lid margin goes onto the landmark ellipse of
face_build.build_eye (x, z; the female gets her own landmarks' ellipse, the vertices keep their places along it) and
in depth onto the ball, GAP outside it, blending to the canthus depth of the side photo (side.eye_outer) beyond the
ball's outline. The change is carried outward over the next rings (LID_FALLOFF: lid thickness, crease, orbital rim,
orbit edge). The lower half of the margin then goes up (or down) in z onto the traced lower edge of the eye opening
(front.lower_lid: where the sclera / iris meets the lid's wet margin; the ellipse's lid_bottom_row is the lash line),
so the lower lid covers as much of the ball as in the photo and rises towards the corners as it does; that change is
carried outward by LOWER_FALLOFF (less: the lid gets thicker rather than the lower lid moving up as a whole). That
offset (and LOWER_CUT: the margin lowered further in the middle, the lid in front of it kept) is kept per
vertex (point attribute "lid_low_d", m) and undone first on a rerun. So that the lower margin can
follow the traced edge's bends (the shoulder by the inner corner), the faces along it are subdivided once (on the
male positions in all three files: one topology; each file's own positions carried to the new vertices), doubling
its vertices; then the faces along the upper margin likewise (SUB_PARTS). The new ones are marked by the point
attribute "lid_sub" (lower: 1 on the margin, 2 the rest; upper: 3, 4), and a rerun does not subdivide again. The new row between the margin and the next ring is skipped by the falloff (MID_FALLOFF),
so the rings beyond keep theirs. Male and female each get their own placement; in base_shared the Body_Sex morph target moves
the ball from the male to the female position, joint-compensated like the rest of the mesh (build_rig.py): the
eyeballs follow the head bone (weight 1), the rim copies the lid margin's weights.

The same vertices and faces are removed and added in all three files, so they keep one topology. Eye geometry is
marked by the point attribute "eye" (1 eyeball, 2 lid rim); a rerun removes it first, and the lid fit has absolute
targets (a rerun moves nothing), so the step can be repeated. It removes the brow and lash cards and the hair shell too
(build_brows.py, build_lashes.py, build_hair.py: run after this).
The FBX files are re-exported.
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import head as HEAD  # noqa: E402
import profile_fit as PF  # noqa: E402
from fbx_export import export_ue_fbx  # noqa: E402

EYE_R = C.EYE_R_MM / 1000     # m, eyeball radius (adult ~12 mm)
CORNEA_H = C.CORNEA_MM / 1000  # m, corneal bulge apex height; its angular radius: the iris edge, C.eye_iris_deg(sex)
GAP = 0.0003            # lid margin outside the ball
LID_DEPTH_SOFT = 0.0008  # m: the rounding where the margin's depth goes from on the ball to the corners' (lid_depth)
RIM_IN = 0.0004         # the rim's inner edge: this far inside the ball surface (tucked in, no gap)
RIM_GROOVE = 0.08       # cm: by the corners the rim folds back into a groove (white), blending in over this from
                        # 2x this inside the ball's outline, full from 1x (rim_points)
# the third eyelid (the lacrimal caruncle with the plica semilunaris on its iris side), drawn on the head close-ups
# (scripts/third_eyelid_draw.py -> face_landmarks.json front.third_eyelid: its outline in mm from the inner corner,
# out towards the iris, up; none drawn for either sex: no third eyelid; for one only: both take it): a rounded lobe of
# its own faces in each inner corner (plica_patch), seen from the front the drawn outline, so it covers the lid
# margins by the corner as far as drawn. Its outline tucked PLICA_TUCK behind the surface under it (skin or ball), its inside at least PLICA_CLEAR in
# front of it: the caruncle a dome PLICA_BULGE high on the nose side, falling to a shallow terrace on the iris side (the
# plica, from PLICA_PLICA of the way out) with a low ridge (PLICA_RIDGE of the dome) by its crescent free edge. Eye
# material, its own band of the eye map (C.PLICA_UV): redder on the caruncle, paler on the plica
PLICA_TUCK = 0.0001     # m
PLICA_CLEAR = 0.00015   # m
PLICA_BULGE = 0.0004    # m
PLICA_PLICA = 0.45      # where the plica starts: the outline's half-width from its middle towards the iris (0: middle)
PLICA_RIDGE = 0.18
PLICA_N = 8             # rings
PLICA_SEG = 24          # around
SEG, RINGS = 24, 16     # eyeball resolution
RING_POW = 1.35         # ring spacing: denser at the front (iris, cornea)
UV_POW = C.EYE_UV_POW   # UV radius = 0.5 (theta / pi)^UV_POW: more texels for the iris
CORNEA_AHEAD = 0.0005   # corneal apex in front of the visible iris edge in the side photo
LID_FALLOFF = (1.0, 0.65, 0.3, 0.08)   # lid fit carried outward: lid thickness, crease, orbital rim, orbit edge
LOWER_FALLOFF = (0.5, 0.5, 0.3, 0.0)   # the lower margin's move onto front.lower_lid carried outward (the same rings)
# LOWER_SHAPE's change from the traced curve carried outward: the lid's front (the lash line, two rings out) moves
# with the margin in full, the crease half, so the strip between margin and front stays as wide as along the rest of
# the lid (carried like the trace, the front stayed put: by the inner corner the margin then stood 2.3 mm above the
# lid's front edge against 1.1 mm in the middle, a strip of the lid's top poking up behind it)
SHAPE_FALLOFF = (1.0, 1.0, 0.5, 0.2)
# the lower lid's top (the strip between the margin and the lid's front edge, the lash line: rings 0-3) kept as tall
# as in the middle of the lid: where it is taller, the front edge moves up by the difference (the rows between in
# proportion, the rings beyond by STRIP_WEIGHTS), on the inner half only (past the middle faded out by t 0.3) and
# fading out into the inner corner (-t STRIP_FADE). Per sex (the male's lid top is ~4 mm all along); the female's
# strip otherwise grew from 1.2 mm in the middle to 2.2 mm towards the inner corner, poking up behind the lid's front
# (it grows to 2.4-4.5 mm towards the outer corner too, but there the lid's front curves away towards the corner:
# raised, it folded over the rows behind it)
LOWER_STRIP_EVEN = {"male": False, "female": False}
STRIP_FRONT = 3                         # the ring of the lid's front edge (0: the margin)
STRIP_WEIGHTS = (0.0, 1 / 3, 2 / 3, 1.0, 0.5, 0.15)
STRIP_FADE = (0.7, 0.95)
EYE_SLOT = "Eye"
LOW_ATTR = "lid_low_d"                  # point attribute: the lower lid offset applied (m), undone on a rerun
SUB_ATTR = "lid_sub"                    # point attribute: vertices of the lid subdivisions (lower: 1 margin, 2 other;
                                        # upper: 3 margin, 4 other)
SUB_PARTS = (("lower", 1), ("upper", 3))  # in this order (the upper faces are found on the lower-refined mesh)
SUB_SMOOTH = 1.0                        # bmesh's smoothing of the new vertices (round, not on the old faces)
MID_FALLOFF = (1.0, 0.7)                # the subdivision's row between the margin and the next ring: lid fit, lower lid
# the traced lower edge (front.lower_lid) is smoothed: least squares on (1 - t^2) * a polynomial of this degree in t
# (-1..1 corner to corner along the ellipse's major axis; the corners stay), the photo's pixel noise (~0.8 px rms) out
LOWER_FIT_DEG = 3
# the lower margin lowered further in the middle of the lid (a deeper curve, more of the ball showing): m at the
# centre, (1 - u^2) along the lid (u: -1..1 corner to corner); only the subdivision's row next to the margin follows
# (LOWER_CUT_MID of it), the rings beyond (the lid's front with the lashes' skin) stay: a larger opening
LOWER_CUT = {"male": 0.0, "female": 0.0}
LOWER_CUT_MID = 0.5
# the lower margin raised towards the corners (m, above the smoothed trace), (inner, outer): full over END_RAISE_FULL
# of the way from the middle to the corner, rising over END_RAISE_RAMP before it (inner: short, a shoulder beside the
# caruncle as in the photo, where the edge runs flat into the inner end of the white and then bends down), fading into
# the corner itself over the last 0.1
LOWER_END_RAISE = {"male": (0.0, 0.0), "female": (0.0, 0.0)}
END_RAISE_FULL = (0.6, 0.75)
# the upper margin lowered (m, in the middle; sin(u) along the lid, the corners stay): the landmark lid_top_row is the
# lash line, above where the lid meets the ball in the photo; the lid then covers more of the iris
UPPER_DROP = {"male": 0.0, "female": 0.0}
# the upper margin's highest point moved along the lid (t: -1 inner .. 1 outer corner; negative: towards the inner
# corner): t -> (t - k) / (1 - k t), the corners stay; the inner part then rises more steeply (more curved), the outer
# part runs down more gently (flatter)
UPPER_PEAK = {"male": 0.0, "female": 0.0}
# the upper margin's fullness: height (1 - w^2)^(UPPER_FULL / 2) along it (1: the ellipse; less: a rounder arch, higher
# beside the middle and falling more steeply into both corners; 2: a parabola, more curved in the middle and running
# flatter into the corners, like the lower lid)
UPPER_FULL = {"male": 1.0, "female": 1.0}
# the upper margin's halves (inner, outer): w^2 in the height above replaced by |w|^UPPER_POW (2: the plain curve;
# more: a flatter top, falling more slowly from it and more steeply into the corner; less: lower, the middle and the
# corner staying). Either way it curves the same way all the way into the corner, no inflection (t^2 times a factor
# that lowered it towards the corner made it run flatter again just before it)
UPPER_POW = {"male": (2.0, 2.0), "female": (2.0, 2.0)}
# the whole lower margin raised (m; the curve kept): its lowest point onto the bottom of the iris; fading into the
# corners over the last LOWER_OFFSET_FADE of the way from the middle
LOWER_OFFSET = {"male": 0.0, "female": 0.0}
LOWER_OFFSET_FADE = 0.3
END_RAISE_RAMP = (0.15, 0.35)
# the lower margin drawn instead (per sex; replaces the smoothed trace, LOWER_END_RAISE and LOWER_OFFSET, LOWER_CUT
# still opens the lid in the margin's middle): "line" = ((t, z), (t, z)): a straight edge between those, reached from
# the inner corner (t -1) by a short parabola that meets it along it, then a C2 cubic spline through the "knots"
# (t, z), leaving the line along it and running free into the outer corner (t 1). z: m across the major axis (0 on it,
# negative below). The female: the edge rises from the middle towards the inner corner more steeply than the line,
# then straightens out (2-22.5 % of the way from the inner corner, 0.7-1.65 mm below it) before dipping up into the
# caruncle; the outer half evenly curved (the trace's bend at 40-60 % of the way and its flatter end beside the corner
# smoothed out). Was used for the female before her eye area was traced (TRACED); kept for later tweaks, e.g.
#   "female": dict(line=((-0.96, -0.0007), (-0.55, -0.00165)),
#                  knots=((-0.4, -0.00258), (-0.3, -0.00305), (0.0, -0.00355), (0.3, -0.0033), (0.6, -0.00205), (1.0, 0.0)))
LOWER_SHAPE = {}
# sexes whose eye area is fitted to hand traces of the head close-ups (face_landmarks.json front.eye_trace,
# side.eye_trace) instead of the landmark ellipse and the hand-tuned shapes above (their values for that sex: neutral):
# the lid margins onto the traced upper and lower margins (the corners where the white ends / at the caruncle's tip;
# the upper smoothed like the lower, TRACE_FIT_DEG), then the rings around them by their direction from the opening's
# centre onto the traced closed lines: ring 2 (the lid's front edge) onto the lash lines (upper: LASH_UP above the
# margin, the lid's edge seen from the front), ring 1 (the subdivision's row) half way between, ring 3 onto the upper
# crease and the fold under the lower lid (trace_rings). Depth: the lids' fronts (ring 2) in front of the margin by the
# lid thickness of the side close-up at the middle of each lid (side.eye_trace: upper / lower_lid_front against the
# margin there), (1 - t^2)^THICK_POW along the lid (none at the corners); ring 1 LID_ROUND of the way to it (a rounded
# edge); the crease at the side close-up's crease_front behind the lid front, the fold FOLD_DEPTH of the way from the
# lash line to the next ring out (both faded into the corners as the thickness). Rings 4, 5 get TRACE_FALLOFF of it.
# Each ring is scaled onto its line (by direction, its distances from the centre over their binned mean), so vertices
# of a ring lying one behind the other keep apart.
# The male's margins came from his tuned shape before he was traced (face_landmarks.json: front.eye_trace upper /
# lower are the margin vertices it gave); his values of the shapes above were then (kept for an untraced male):
#   LOWER_CUT 0.0011, LOWER_END_RAISE (0.0006, 0.0008), UPPER_FULL 2.0, UPPER_POW (2.4, 1.4), LOWER_OFFSET 0.0006
TRACED = {"female", "male"}
# of those, the sexes whose rings 1-3 go onto the traced lash lines, crease and fold (trace_rings); the others' rings
# follow their margins as untraced (LID_FALLOFF, LOWER_FALLOFF). The male's traced rings made his upper lid a puffy roll
# that hid most of the upper lashes (his hooded lid: the traced crease is the fold's edge 2.6 mm above the margin, the
# lid 2 mm thick in the side close-up), so his stay as tuned; his crease, lash line and fold traces are kept for later
TRACE_RINGS = {"female"}
TRACE_FIT_DEG = 8       # the traced upper margin (4 cut the drawn turn by the outer corner by up to 0.26 mm; 8: 0.03)
TRACE_LOWER_DEG = 7     # the traced lower margin: a cubic (LOWER_FIT_DEG) flattened the drawn S-bend by the inner
                        # corner by up to 0.16 mm; 7 keeps it (0.01-0.02 mm rms off the trace)
LASH_UP = 0.0002
THICK_POW = 0.5
LID_ROUND = 0.75
FOLD_DEPTH = 0.5
TRACE_FALLOFF = (0.5, 0.2)
# rings 1-3 at least this far (m, on the opening's shape) outside the ring inside them (a smooth maximum,
# TRACE_GAP_SOFT): by the corners the traced lines meet the margin's ends (the lash lines start at the corners, the
# crease and the fold close past them), which folded the rings over the margin there
TRACE_GAP = (0.0003, 0.0003, 0.001)
TRACE_GAP_SOFT = 0.0003
# the rows of the upper lid spaced as the male's: rings 1, 2 this far (m, seen from the front, across the margin)
# outside the upper margin and parallel to it (the male's rows lie 0.7 mm apart; with ring 2 LASH_UP above the margin
# and ring 1 between, the female's lay 0.3 and 0.15 mm apart, down to 0.02 mm, so that their small irregularities
# showed as jagged, crossing rows next to the ball). Towards the corners eased into TRACE_GAP (full from UPPER_ROWS_FULL,
# the sine of the direction above the corner line, on the opening's shape), where the lid has no thickness.
# ROW_EVEN: a vertex's place in its ring (rings 1, 2) within this of the ring's mean distance is dropped, so the rows
# run smooth; only a vertex lying behind another of its ring (further off) keeps its distance
UPPER_ROWS = (0.0007, 0.0014)
UPPER_ROWS_FULL = 0.35
ROW_EVEN = 0.03
BLENDS = (("male_base", "male_base", ("male",)), ("female_base", "female_base", ("female",)),
          ("base_shared", "base", ("male", "female")))


def ball_radius(theta, tc_deg):
    """radius of the eyeball surface at angle theta from the front axis (corneal bulge out to tc_deg, the iris
    edge, smooth to 0 there)"""
    tc, h = math.radians(tc_deg), CORNEA_H
    t = np.clip((np.cos(theta) - math.cos(tc)) / (1 - math.cos(tc)), 0, 1)
    return EYE_R + h * t * t * (3 - 2 * t)


def eye_ellipse_r(sex, P):
    """normalized radius in the lid-margin ellipse of face_build.build_eye (1 = on the margin), both eyes; P in m"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    f = HEAD.head_model(sex, lm)["face"]
    eo, ei = f["eye_outer"], f["eye_inner"]
    cx, cz = (eo[0] + ei[0]) / 2, (eo[1] + ei[1]) / 2
    a = abs(eo[0] - ei[0]) / 2
    t = math.atan2(eo[1] - ei[1], eo[0] - ei[0])
    up, dn = f["lid_top"] - cz, cz - f["lid_bottom"]
    dx, dz = np.abs(P[:, 0]) * 100 - cx, P[:, 2] * 100 - cz
    x0 = dx * math.cos(t) + dz * math.sin(t)
    z0 = -dx * math.sin(t) + dz * math.cos(t)
    r = np.hypot(x0 / a, z0 / np.where(z0 > 0, up, dn))
    return np.where(P[:, 1] * 100 < f["eye_outer_y"] + 1.0, r, 9.0)


def strip(bm, r_male):
    """remove old eye geometry and the eye surface: faces whose vertices all lie on or inside the lid margin
    (r_male: ellipse radius per vertex of the male mesh, same order; only on a mesh without eyes yet: on a rerun the
    opening is already a hole, and the fitted lower lid lies inside the ellipse). -> remaining vertex count"""
    bm.verts.ensure_lookup_table()
    old = [v for v in bm.verts if any(l is not None and v[l] > 0 for l in
                                      [bm.verts.layers.int.get(n) for n in ("eye", "brow", "lash", "hair")])]
    eyes_built = bm.verts.layers.int.get("eye") is not None and any(v[bm.verts.layers.int["eye"]] > 0 for v in bm.verts)
    inside = set() if eyes_built else set(i for i in np.nonzero(r_male < 1.001)[0])   # a rerun: the opening is a
    faces = [f for f in bm.faces if all(v.index in inside for v in f.verts) and not any(v in old for v in f.verts)]  # hole
    bmesh.ops.delete(bm, geom=old, context="VERTS")
    bmesh.ops.delete(bm, geom=faces, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return len(bm.verts)


def margin_loops(bm):
    """the two lid-margin boundary loops (ordered vertex indices), right eye (+x) first"""
    bnd = [e for e in bm.edges if e.is_boundary]
    nb = {}
    for e in bnd:
        a, b = e.verts
        nb.setdefault(a.index, []).append(b.index)
        nb.setdefault(b.index, []).append(a.index)
    loops, seen = [], set()
    for s in nb:
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [n for n in nb[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        k = loop.index(min(loop))                        # canonical: start at the lowest index, towards the lower
        loop = loop[k:] + loop[:k]                       # neighbour (the walk direction depends on edge order)
        if loop[-1] < loop[1]:
            loop = loop[:1] + loop[1:][::-1]
        loops.append(loop)
    assert len(loops) == 2 and all(len(l) == len(loops[0]) for l in loops), \
        "expected 2 lid-margin loops, got %s" % [len(l) for l in loops]
    xs = [np.mean([bm.verts[i].co.x for i in l]) for l in loops]
    return loops if xs[0] > xs[1] else loops[::-1]


def face_marks(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    return HEAD.head_model(sex, lm)["face"]


def place(sex, side):
    """eyeball centre (m) from the photos: x, z at the iris centre of the front close-up (face_landmarks.json
    front.iris, both eyes averaged), depth from the front of the cornea in the side close-up (side.cornea_front:
    the visible iris edge; the corneal apex is CORNEA_AHEAD in front of it)"""
    f = face_marks(sex)
    apex = f["cornea_front_y"] - CORNEA_AHEAD * 100
    return np.array([side * f["iris"][0], apex + (EYE_R + CORNEA_H) * 100, f["iris"][1]]) / 100


def lid_depth(M, c, corner, tc):
    """lid margin depth (y, m) for margin points M (x, z kept): on the ball (GAP outside) where the ball is behind
    them (over the corneal bulge too, where the lid crosses the iris), and towards the ends, where the ball falls
    away behind them, `corner` (m in front of the ball centre: the canthi, from the side close-up's outer eye
    corner): a smooth maximum of the two (LID_DEPTH_SOFT), so the depth runs into the corners without a dip (a
    blend by distance from the ball's centre sank the margin ~1.5 mm back by the ball's outline: a notch by each
    corner)"""
    rho = np.hypot(M[:, 0] - c[0], M[:, 2] - c[2])
    rg = ball_radius(np.arcsin(np.clip(rho / EYE_R, 0, 1)), tc) + GAP
    on_ball = np.sqrt(np.maximum(rg * rg - rho * rho, 0))
    k = LID_DEPTH_SOFT
    return c[1] - 0.5 * (on_ball + corner + np.sqrt((on_ball - corner) ** 2 + k * k))


def rings(bm, loops, eye_free):
    """vertex layers around the lid margins (breadth-first over the mesh edges): [margin, 1 ring out, ...]"""
    layers = [sorted(set(i for l in loops for i in l))]
    seen = set(layers[0])
    for _ in range(len(LID_FALLOFF) + 1):    # (+1: the subdivision's extra row below the eye)
        nxt = set()
        for i in layers[-1]:
            for e in bm.verts[i].link_edges:
                j = e.other_vert(bm.verts[i]).index
                if j not in seen and eye_free[j]:
                    nxt.add(j)
        seen |= nxt
        layers.append(sorted(nxt))
    return layers


def trace_frame(tr):
    """the traced margins' frame (TRACED): (cx, cz, a, up, dn, tilt), cm, as lid_ellipse: corner to corner (the
    traced margins' ends), up / dn the margins' furthest points from the corner line"""
    up, lo = np.array(tr["upper"]), np.array(tr["lower"])
    ei, eo = (up[0] + lo[0]) / 2, (up[-1] + lo[-1]) / 2
    cx, cz = (ei + eo) / 2
    tilt = math.atan2(eo[1] - ei[1], eo[0] - ei[0])
    E0 = (cx, cz, np.hypot(*(eo - ei)) / 2, 1.0, 1.0, tilt)
    zu, zl = ellipse_frame(E0, *up.T)[1], ellipse_frame(E0, *lo.T)[1]
    return E0[:3] + (float(zu.max()), float(-zl.min()), tilt)


def lid_ellipse(sex, traced=True):
    """the lid-margin ellipse of face_build.build_eye for that sex's landmarks: (cx, cz, a, up, dn, tilt), cm (TRACED:
    the traced margins' frame; traced False: the landmarks' always)"""
    f = face_marks(sex)
    if traced and sex in TRACED and f.get("eye_trace"):
        return trace_frame(f["eye_trace"])
    eo, ei = f["eye_outer"], f["eye_inner"]
    return ((eo[0] + ei[0]) / 2, (eo[1] + ei[1]) / 2, abs(eo[0] - ei[0]) / 2,
            f["lid_top"] - (eo[1] + ei[1]) / 2 - UPPER_DROP[sex] * 100,
            (eo[1] + ei[1]) / 2 - f["lid_bottom"], math.atan2(eo[1] - ei[1], eo[0] - ei[0]))


def ellipse_frame(E, X, Z):
    """|x|, z (cm) -> coordinates along / across the ellipse's major axis (the corner line)"""
    cx, cz, a, up, dn, t = E
    dx, dz = X - cx, Z - cz
    return dx * math.cos(t) + dz * math.sin(t), -dx * math.sin(t) + dz * math.cos(t)


def ellipse_param(E, M):
    """margin points (m) -> angle parameter on ellipse E (|x|: both eyes), from the position along the major axis
    and the side of it (the lower margin is moved across the axis only: fit_lids, so a rerun finds the same u)"""
    x0, z0 = ellipse_frame(E, np.abs(M[:, 0]) * 100, M[:, 2] * 100)
    return np.where(z0 > 0, 1, -1) * np.arccos(np.clip(x0 / E[2], -1, 1))


def ellipse_xz(E, u, side, peak=0.0, full=1.0, pw=(2.0, 2.0)):
    cx, cz, a, up, dn, t = E
    x0, s = a * np.cos(u), np.sin(u)
    w = (np.cos(u) - peak) / (1 - peak * np.cos(u))             # UPPER_PEAK
    ww = np.abs(w) ** np.where(w > 0, pw[1], pw[0])             # UPPER_POW
    z0 = np.where(s > 0, up * np.clip(1 - ww, 0, 1) ** (full / 2), dn * s)
    return frame_xz(E, x0, z0, side)


def frame_xz(E, x0, z0, side):
    """coordinates along / across the corner line (cm) -> x, z (m) of the eye on that side"""
    cx, cz, a, up, dn, t = E
    return np.stack([side * (cx + x0 * math.cos(t) - z0 * math.sin(t)), cz + x0 * math.sin(t) + z0 * math.cos(t)], 1) / 100


def carry(D, layers, nb, falloff, mid=frozenset(), mid_f=1.0):
    """margin change D carried outward ring by ring (falloff: fraction of the neighbouring inner ring's mean change);
    mid: the subdivision's row next to the margin (mid_f), which the rings beyond it do not count"""
    done, past = set(layers[0]), set()
    for k, layer in enumerate(layers[1:]):
        for i in layer:
            inner = [j for j in nb[i] if j in done]
            if i in mid:
                f = mid_f
            else:
                kk = k
                if any(j in mid or j in past for j in inner):
                    past.add(i)
                    kk = k - 1
                f = falloff[kk] if kk < len(falloff) else 0.0
            D[i] = f * D[inner].mean(0)
        done |= set(layer)
    return D


def lower_curve(E, low, deg=LOWER_FIT_DEG):
    """the traced lower edge (or upper: TRACED) smoothed (deg): t (-1..1 along the major axis) -> z across it (cm)"""
    lx0, lz0 = ellipse_frame(E, *np.array(low).T)
    basis = lambda t: np.stack([(1 - t * t) * t ** j for j in range(deg + 1)], -1)
    t = np.clip(lx0 / E[2], -1, 1)
    co = np.linalg.lstsq(basis(t), lz0, rcond=None)[0]
    return lambda t: basis(np.asarray(t)) @ co


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lower_shape(sh):
    """LOWER_SHAPE entry -> t (-1..1) -> z (cm): the corner piece, the line, then the spline"""
    (ta, za), (tk, zk) = sh["line"]
    za, zk = za * 100, zk * 100
    ml = (zk - za) / (tk - ta)
    mc = 2 * za / (ta + 1) - ml               # the corner piece: a parabola from the corner, along the line at ta
    x = np.array([tk] + [k[0] for k in sh["knots"]])
    y = np.array([zk] + [k[1] * 100 for k in sh["knots"]])
    n, h = len(x), np.diff(x)
    d = np.diff(y) / h
    A, b = np.zeros((n, n)), np.zeros(n)
    A[0, 0], b[0] = 1, ml                     # leaving the line along it
    for i in range(1, n - 1):                 # C2 between the pieces
        A[i, i - 1], A[i, i], A[i, i + 1] = 1 / h[i - 1], 2 / h[i - 1] + 2 / h[i], 1 / h[i]
        b[i] = 3 * (d[i - 1] / h[i - 1] + d[i] / h[i])
    A[-1, -2], A[-1, -1], b[-1] = 1, 2, 3 * d[-1]   # free (no bending) at the outer corner
    m = np.linalg.solve(A, b)

    def z(t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(x, t) - 1, 0, n - 2)
        s = np.clip((t - x[i]) / h[i], 0, 1)
        sp = ((2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h[i] * m[i]
              + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h[i] * m[i + 1])
        c = np.clip((t + 1) / (ta + 1), 0, 1)
        corner = (-2 * c ** 3 + 3 * c ** 2) * za + (ta + 1) * ((c ** 3 - 2 * c ** 2 + c) * mc + (c ** 3 - c ** 2) * ml)
        return np.where(t < ta, corner, np.where(t < tk, za + ml * (t - ta), sp))
    return z


def end_raise(t, h):
    """LOWER_END_RAISE profile (t: -1 inner corner .. 1 outer corner; h: (inner, outer) m), cm across the major axis"""
    out = 0.0
    for hh, full, ramp, tt in zip(h, END_RAISE_FULL, END_RAISE_RAMP, (-t, t)):
        out = out + hh * 100 * smooth01((tt - full + ramp) / ramp) * smooth01((1 - tt) / 0.1)
    return out


def strip_even(P, layers, eyes, E):
    """change (n x 3, m) that raises the lower lid's front edge (and the rows around it) where the strip between it
    and the margin is taller than in the middle (LOWER_STRIP_EVEN); P: the positions after the lid fit (m)"""
    DF = np.zeros_like(P)
    cx, cz, a, up, dn, tilt = E
    ring = {}
    for k, layer in enumerate(layers[:len(STRIP_WEIGHTS)]):
        for i in layer:
            ring.setdefault(i, k)
    for e, side in zip(eyes, (1, -1)):
        idx = np.array([i for i in ring if np.sign(P[i, 0]) == side])
        lx, lz = ellipse_frame(E, np.abs(P[idx, 0]) * 100, P[idx, 2] * 100)
        t = lx / a
        k = np.array([ring[i] for i in idx])
        sel = (lz < 0) & (np.abs(t) < 1)

        def lowest(r):                        # the ring's lower half: z across the axis per t (the lowest per bin)
            m = sel & (k == r)
            b = np.round(t[m] * 40) / 40
            ub = np.unique(b)
            return ub, np.array([lz[m][b == u].min() for u in ub])
        tm, zm = lowest(0)
        tf, zf = lowest(STRIP_FRONT)
        tt = np.linspace(-0.98, 0.98, 197)
        gap = np.interp(tt, tm, zm) - np.interp(tt, tf, zf)
        gap = np.convolve(np.pad(gap, 5, mode="edge"), np.ones(11) / 11, mode="valid")
        target = gap[np.abs(tt) < 0.3].min()
        fade = smooth01((STRIP_FADE[1] + tt) / (STRIP_FADE[1] - STRIP_FADE[0])) * smooth01((0.3 - tt) / 0.3)
        ex = np.maximum(gap - target, 0) * fade                 # cm
        w = np.array([STRIP_WEIGHTS[r] for r in k])
        dz = np.where(sel | (lz < 0), np.interp(t, tt, ex) * w, 0.0) / 100
        DF[idx, 0] -= side * dz * math.sin(tilt)
        DF[idx, 2] += dz * math.cos(tilt)
        print("   lower lid top evened: %.2f mm in the middle, the front raised up to %.2f mm" % (
            target * 10, ex.max() * 10), flush=True)
    return DF


def fit_lids(P, layers, eyes, corner, nb, E, u, low, mid=frozenset(), cut=0.0, lift=(0.0, 0.0), off=0.0, peak=0.0, full=1.0,
             pw=(2.0, 2.0), shape=None, upper=None, low_deg=LOWER_FIT_DEG):
    """change (n x 3, m) that puts the lid margins on the landmark ellipse E (x, z; u: each margin vertex's
    parameter on the male template's ellipse) and onto the balls (depth), carried outward by LID_FALLOFF; then the
    lower half in z onto `low` (front.lower_lid, cm: (|x|, z) from the inner to the outer corner), carried outward
    by LOWER_FALLOFF; `upper` (TRACED): the upper half onto that traced line (|x|, z cm) instead of the ellipse"""
    D, DL, DC, DS = np.zeros_like(P), np.zeros_like(P), np.zeros_like(P), np.zeros_like(P)
    for e, side, ue in zip(eyes, (1, -1), u):
        M = P[e["loop"]].copy()
        M[:, [0, 2]] = ellipse_xz(E, ue, side, peak, full, pw)
        if upper is not None:
            t = np.cos(ue)
            M[:, [0, 2]] = np.where((np.sin(ue) > 0)[:, None],
                                    frame_xz(E, E[2] * t, lower_curve(E, upper, TRACE_FIT_DEG)(t), side), M[:, [0, 2]])
        M[:, 1] = lid_depth(M, e["centre"], corner, e["tc"])
        D[e["loop"]] = M - P[e["loop"]]
        if low is not None:                   # across the major axis onto the traced lower edge
            lo = np.sin(ue) < 0
            t = np.cos(ue)
            zl = (lower_curve(E, low, low_deg)(t) + end_raise(t, lift)
                  + off * 100 * smooth01((1 - np.abs(t)) / LOWER_OFFSET_FADE))

            def across(z):
                dz0 = np.where(lo, z - E[4] * np.sin(ue), 0.0) / 100
                Q = M.copy()
                Q[:, 0] -= side * dz0 * math.sin(E[5])
                Q[:, 2] += dz0 * math.cos(E[5])
                Q[:, 1] = lid_depth(Q, e["centre"], corner, e["tc"])
                return Q
            Q = across(zl)
            DL[e["loop"]] = Q - M
            if shape is not None:             # LOWER_SHAPE: drawn; the cut below then takes the margin onto it
                Qs = across(lower_shape(shape)(t) + cut * 100 * np.clip(1 - t * t, 0, 1))
                DS[e["loop"]] = Qs - Q
                Q = Qs
            if cut > 0:                       # LOWER_CUT: the margin only (and part of the row next to it)
                dc = np.where(lo, -cut * np.clip(1 - np.cos(ue) ** 2, 0, 1), 0.0)
                Qc = Q.copy()
                Qc[:, 0] -= side * dc * math.sin(E[5])
                Qc[:, 2] += dc * math.cos(E[5])
                Qc[:, 1] = lid_depth(Qc, e["centre"], corner, e["tc"])
                DC[e["loop"]] = Qc - Q
    return (carry(D, layers, nb, LID_FALLOFF, mid, MID_FALLOFF[0]),
            carry(DL, layers, nb, LOWER_FALLOFF, mid, MID_FALLOFF[1])
            + carry(DS, layers, nb, SHAPE_FALLOFF, mid, 1.0)
            + carry(DC, layers, nb, (0.0,), mid, LOWER_CUT_MID))


def trace_rings(P, layers, nb, eyes, E, tr, ty):
    """change (n x 3, m) that puts rings 1-3 around the lid margins onto the traced lines and depths (TRACED; P: the
    positions with the margins fitted, m), carried on to rings 4, 5 (TRACE_FALLOFF)"""
    DT = np.zeros_like(P)
    cx, cz, a, up, dn, tilt = E
    k = a / ((up + dn) / 2)                   # directions on the opening's shape: across the corner line scaled
    tt = np.linspace(-1, 1, 81)
    upper = np.stack([a * tt, lower_curve(E, tr["upper"], TRACE_FIT_DEG)(tt)], 1)
    line = lambda pts: np.stack(ellipse_frame(E, *np.array(pts).T), 1)
    closed = {2: np.concatenate([line(tr["lower_lash"]), (upper + [0, LASH_UP * 100])[::-1]]),
              3: np.concatenate([line(tr["fold"]), line(tr["crease"])[::-1]])}

    def polar(F):                             # frame coordinates (cm) -> direction, distance (scaled)
        return np.arctan2(F[:, 1] * k, F[:, 0]), np.hypot(F[:, 0], F[:, 1] * k)

    def around(ph, v):                        # values by direction -> a periodic interpolation
        return lambda q: np.interp(q, ph, v, period=2 * np.pi)

    def mean_radius(ph, rho, n=36):           # a ring's mean distance by direction (binned, smoothed, periodic)
        b = np.floor((ph + np.pi) / (2 * np.pi) * n).astype(int) % n
        c = (np.arange(n) + 0.5) / n * 2 * np.pi - np.pi
        have = np.array([np.any(b == j) for j in range(n)])
        m = np.array([rho[b == j].mean() if h else 0.0 for j, h in enumerate(have)])
        m = np.interp(c, c[have], m[have], period=2 * np.pi)
        m = (np.roll(m, 1) + 2 * m + np.roll(m, -1)) / 4
        return around(c, m)

    def radius(F):                            # closed line -> distance by direction
        F = np.concatenate([F, F[:1]])
        d = np.concatenate([np.linspace(F[i], F[i + 1], 24, endpoint=False) for i in range(len(F) - 1)])
        return around(*polar(d))
    Rl = {r: radius(F) for r, F in closed.items()}
    yf = {kk: ty[kk] / 100 for kk in ty}      # side close-up depths (m)
    for e, side in zip(eyes, (1, -1)):
        def frame(idx):
            return np.stack(ellipse_frame(E, np.abs(P[idx, 0]) * 100, P[idx, 2] * 100), 1)
        ring = [np.array([i for i in layers[r] if np.sign(P[i, 0]) == side]) for r in range(5)]
        ph0, r0 = polar(frame(ring[0]))
        R0, Y0 = around(ph0, r0), around(ph0, P[ring[0], 1])
        Y4 = around(polar(frame(ring[4]))[0], P[ring[4], 1])
        T = (Y0(math.pi / 2) - yf["upper_lid_front"], Y0(-math.pi / 2) - yf["lower_lid_front"])
        T = (max(T[0], 0.0), max(T[1], 0.0))
        for r in (1, 2, 3):
            idx = ring[r]
            ph, rho = polar(frame(idx))
            scale = rho / mean_radius(ph, rho)(ph)   # each vertex's place in its ring kept (onto the line itself, vertices
            g, sg = np.cumsum(TRACE_GAP) * 100, TRACE_GAP_SOFT * 100
            if r < 3:
                scale = 1 + np.sign(scale - 1) * np.maximum(np.abs(scale - 1) - ROW_EVEN, 0)
            soft = lambda v, lo: 0.5 * (v + lo + np.sqrt((v - lo) ** 2 + sg * sg))
            r2 = soft(Rl[2](ph), R0(ph) + g[1])
            rad = {1: soft(0.5 * (R0(ph) + r2) * scale, R0(ph) + g[0]), 2: soft(r2 * scale, R0(ph) + g[1]),
                   3: soft(Rl[3](ph) * scale, r2 + TRACE_GAP[2] * 100)}[r]  # in one direction collapsed into one)
            if r < 3:                          # the upper lid's rows parallel to its margin
                up_ = np.clip(np.sin(ph) / UPPER_ROWS_FULL, 0, 1)
                up_ = up_ * up_ * (3 - 2 * up_)
                across = np.hypot(np.cos(ph), k * np.sin(ph))      # a distance across the margin -> along the direction
                rows = (R0(ph) + (1 - up_) * g[r - 1] + up_ * UPPER_ROWS[r - 1] * 100 * across) * scale
                rad = np.where(np.sin(ph) > 0, rows, rad)
            x0, z0 = rad * np.cos(ph), rad * np.sin(ph) / k
            w = np.clip(1 - (x0 / a) ** 2, 0, 1) ** THICK_POW
            hi = z0 > 0
            y0 = Y0(ph)
            y2 = y0 - np.where(hi, T[0], T[1]) * w
            if r == 1:
                y = y0 + LID_ROUND * (y2 - y0)
            elif r == 2:
                y = y2
            else:
                y = np.where(hi, y2 + (yf["crease_front"] - yf["upper_lid_front"]), y2 + FOLD_DEPTH * (Y4(ph) - y2))
                y = w * y + (1 - w) * P[idx, 1]
            Q = np.concatenate([frame_xz(E, x0, z0, side), y[:, None]], 1)[:, [0, 2, 1]]
            DT[idx] = Q - P[idx]
        print("   traced rings, eye %+d: lid thickness %.2f mm upper, %.2f mm lower (side close-up); rings 1-3 moved "
              "up to %.2f mm" % (side, T[0] * 1000, T[1] * 1000,
                                 np.linalg.norm(DT[np.concatenate(ring[1:4])], axis=1).max() * 1000), flush=True)
    done = set(i for r in range(4) for i in layers[r])
    for f, layer in zip(TRACE_FALLOFF, layers[4:]):
        for i in layer:
            inner = [j for j in nb[i] if j in done]
            DT[i] = f * DT[inner].mean(0)
        done |= set(layer)
    return DT


def lid_faces(bm, loops, P, part):
    """skin faces along the lower / upper lid margins (on a margin edge of that half): vertex index tuples
    (male_base, before that part's subdivision). Lower: by the side of the corner line; upper (after the lower
    subdivision, which split every lower margin edge): the margin edges without a lower subdivision margin vertex
    (the fitted lower margin rises above the corner line towards the corners)"""
    E = lid_ellipse("male", traced=False)           # the topology: the same, traced or not
    lay = bm.verts.layers.int.get(SUB_ATTR)
    lo1 = {v.index for v in bm.verts if lay is not None and v[lay] == dict(SUB_PARTS)["lower"]}
    assert part == "lower" or lo1, "the upper lid is subdivided after the lower"
    out = []
    for loop in loops:
        _, z0 = ellipse_frame(E, np.abs(P[loop, 0]) * 100, P[loop, 2] * 100)
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            za, zb = z0[k], z0[(k + 1) % len(loop)]
            if part == "lower":
                hit = max(za, zb) < 0.08 and min(za, zb) < -0.02    # (a corner may sit up to ~0.05 cm above the axis)
            else:
                hit = a not in lo1 and b not in lo1
            if hit:
                e = bm.edges.get((bm.verts[a], bm.verts[b]))
                out += [tuple(sorted(v.index for v in f.verts)) for f in e.link_faces]
    return out


def sub_done(bm, part):
    lay = bm.verts.layers.int.get(SUB_ATTR)
    m = dict(SUB_PARTS)[part]
    return lay is not None and any(v[lay] in (m, m + 1) for v in bm.verts)


def refine(bm, part):
    """subdivide that part's lid faces once (SUB[part]["faces"], on the male positions SUB[part]["P"]: one topology;
    this file's positions carried to the new vertices through a layer); -> the bmesh (a compact copy: the strip left
    free slots, which new vertices would take), the new vertices' indices ([] if already done or nothing to do)"""
    if "faces" not in SUB[part] or sub_done(bm, part):
        return bm, []
    P_male = SUB[part]["P"]
    bm2 = bm.copy()
    bm.free()
    bm = bm2
    bm.verts.ensure_lookup_table()
    off = bm.verts.layers.float_vector.new("lid_off")      # this file's offset from the male (interpolated)
    lin = bm.verts.layers.float_vector.new("lid_lin")      # the male position (interpolated: without the smoothing)
    for v, pm in zip(bm.verts, P_male):
        v[off] = v.co - Vector(pm)
        v[lin] = Vector(pm)
        v.co = Vector(pm)
    new, keys = PF.subdivide(bm, SUB[part]["faces"], SUB[part].get("keys"), smooth=SUB_SMOOTH)
    SUB[part].setdefault("keys", keys)
    shapes = list(bm.verts.layers.shape.values())
    for v in bm.verts:
        v.co = v.co + v[off]
    for v in new:                                          # the smoothing moves every shape key alike
        sm = v.co - v[off] - v[lin]
        for sh in shapes:
            v[sh] = v[sh] + sm
    idx = [v.index for v in new]
    bm.verts.layers.float_vector.remove(off)
    bm.verts.layers.float_vector.remove(lin)
    bm.verts.ensure_lookup_table()
    return bm, idx


def sub_marks(bm, loops):
    """lid_sub per vertex (SUB_ATTR); {} if none"""
    lay = bm.verts.layers.int.get(SUB_ATTR)
    if lay is None:
        return {}
    return {v.index: v[lay] for v in bm.verts if v[lay] > 0}


SUB = {part: {} for part, _ in SUB_PARTS}
SUB_CO = {}                     # the male's lid subdivision vertex positions this run (build: base_shared's)


def eye_uv(d):
    """the eyeball's UV (ball_geometry) for the direction d from the ball centre"""
    t = math.acos(max(-1.0, min(1.0, -d[1] / max(np.linalg.norm(d), 1e-12))))
    p = math.atan2(d[2], d[0])
    rr = 0.5 * (t / math.pi) ** UV_POW
    return (0.5 + rr * math.cos(p), 0.5 + rr * math.sin(p))


def ball_geometry(tc):
    """eyeball: vertex directions + radii (pole at -Y; corneal bulge out to tc deg), faces, per-corner UVs"""
    th = [math.pi * (i / RINGS) ** RING_POW for i in range(1, RINGS)]
    th = np.array(th)
    phi = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    dirs, theta, ph = [(0.0, -1.0, 0.0)], [0.0], [0.0]
    for t in th:
        for p in phi:
            dirs.append((math.sin(t) * math.cos(p), -math.cos(t), math.sin(t) * math.sin(p)))
            theta.append(t)
            ph.append(p)
    dirs.append((0.0, 1.0, 0.0)); theta.append(math.pi); ph.append(0.0)
    dirs, theta, ph = np.array(dirs), np.array(theta), np.array(ph)
    pts = dirs * ball_radius(theta, tc)[:, None]
    back = len(dirs) - 1
    ring = lambda i, j: 1 + i * SEG + (j % SEG)
    faces, uvs = [], []

    def uv(t, p):
        rr = 0.5 * (t / math.pi) ** UV_POW
        return (0.5 + rr * math.cos(p), 0.5 + rr * math.sin(p))
    for j in range(SEG):                                  # front fan
        p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
        faces.append((0, ring(0, j), ring(0, j + 1)))
        uvs.append((uv(0, 0), uv(th[0], p0), uv(th[0], p1)))
    for i in range(RINGS - 2):
        for j in range(SEG):
            p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
            faces.append((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)))
            uvs.append((uv(th[i], p0), uv(th[i + 1], p0), uv(th[i + 1], p1), uv(th[i], p1)))
    for j in range(SEG):                                  # back fan
        p0, p1 = phi[j], phi[j] + 2 * math.pi / SEG
        faces.append((back, ring(RINGS - 2, j + 1), ring(RINGS - 2, j)))
        uvs.append((uv(math.pi, (p0 + p1) / 2), uv(th[-1], p1), uv(th[-1], p0)))
    return pts, faces, uvs


def rim_points(M, c, tc):
    """inner rim: each margin vertex straight back onto the ball, RIM_IN inside its surface, so that seen from the
    front the rim lies behind the margin and does not cover the ball (pulled towards the ball's centre instead, it
    hid up to ~1 mm below the lower margin, and by the upper lid's ends, where the margin lies well in front of the
    ball, a wedge: a notch and a steep end on the visible edge); beyond the ball's outline (by the corners) back
    onto the outline, so the visible edge runs on along the margin to it"""
    d = M - c
    rho = np.hypot(d[:, 0], d[:, 2])
    rs = EYE_R - RIM_IN
    k = np.minimum(1, rs / np.maximum(rho, 1e-9))       # beyond the outline: onto it
    rho = rho * k
    r = np.full(len(M), rs)
    for _ in range(3):                         # straight back onto the ball (its radius there: the cornea bulge)
        y = -np.sqrt(np.maximum(r * r - rho * rho, 0))
        r = ball_radius(np.arccos(np.clip(-y / np.maximum(r, 1e-9), -1, 1)), tc) - RIM_IN
    R = np.stack([c[0] + d[:, 0] * k, c[1] + y, c[2] + d[:, 2] * k], 1)
    # by the corners, beyond the ball's outline (the canthi lie in front of the ball's sides), the rim pulled onto
    # the outline turned the lid's inside there into a wall facing forward (a block hanging below the upper lid's
    # ends): instead upper and lower rim go straight back from the margin to the ball centre's depth, meeting on the
    # line through the corners (RIM_GROOVE: blended in over this beyond the outline), a groove running into each corner
    io, ii = np.argmax(d[:, 0] * np.sign(c[0])), np.argmin(d[:, 0] * np.sign(c[0]))
    zl = M[ii, 2] + (M[io, 2] - M[ii, 2]) * (M[:, 0] - M[ii, 0]) / (M[io, 0] - M[ii, 0])
    # below the corner line (the lower lid) and well inside the ball's outline the groove goes straight back (behind
    # the margin, the ball covering it), onto the corner line only around the outline (over RIM_GROOVE centred on it;
    # starting any later, gaps opened beside the ball): slanted
    # up towards the line there, the white rim faces showed in front of the ball as a strip above the lower margin
    # by its inner end, entering the ball so shallowly that its edge rendered jagged (the upper lid's stay on the
    # line: straight back, its rim left gaps beside the ball)
    h = np.clip((np.hypot(d[:, 0], d[:, 2]) - rs) / (RIM_GROOVE / 100) + 0.5, 0, 1)
    h = np.where(zl > M[:, 2], h * h * (3 - 2 * h), 1.0)
    G = np.stack([M[:, 0], np.full(len(M), c[1]), M[:, 2] + h * (zl - M[:, 2])], 1)
    # (full from RIM_GROOVE inside the outline, blended in over the RIM_GROOVE before: a margin vertex just inside
    # it otherwise went (part of the way) straight back behind the ball, leaving a gap beside the ball's side, below
    # the corner line, through which the head's inside showed)
    # (the upper lid's one RIM_GROOVE earlier still: its margin vertices by the outer corner lie ~1.7 mm apart, and
    # the rim edge from one on the ball to the next, already in the groove, cut past the ball's side, a sliver
    # through which the head's inside showed)
    g = np.clip((np.hypot(d[:, 0], d[:, 2]) - rs) / (RIM_GROOVE / 100) + np.where(zl > M[:, 2], 2, 3), 0, 1)
    g = g * g * (3 - 2 * g)
    # the groove's rim faces white (eye material): past the ball's side the white of the eye then runs on along
    # the margin into each corner
    white = g > 0
    return R + g[:, None] * (G - R), white


def plica_grid():
    """the third eyelid's oval: per vertex its place on the unit disc (u towards the iris, v up), faces (centre
    fan, then rings of quads), height (of PLICA_BULGE's dome) and caruncle weight (1: caruncle, 0: plica)"""
    N, S = PLICA_N, PLICA_SEG
    uv = [(0.0, 0.0)]
    for r in range(1, N + 1):
        rr = r / N
        for k in range(S):
            ph = 2 * math.pi * k / S
            uv.append((rr * math.cos(ph), rr * math.sin(ph)))
    uv = np.array(uv)
    ring = lambda r, k: 1 + (r - 1) * S + k % S
    faces = [(0, ring(1, k), ring(1, k + 1)) for k in range(S)]
    for r in range(1, N):
        for k in range(S):
            faces.append((ring(r, k), ring(r + 1, k), ring(r + 1, k + 1), ring(r, k + 1)))
    s = np.hypot(uv[:, 0], uv[:, 1])
    st = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))
    car = 1 - st(PLICA_PLICA - 0.25, PLICA_PLICA + 0.15, uv[:, 0])          # the caruncle: the nose side
    dome = np.sqrt(np.maximum(1 - s ** 2, 0))
    side = st(PLICA_PLICA - 0.1, PLICA_PLICA + 0.3, uv[:, 0] / np.maximum(s, 1e-9) * s)
    ridge = PLICA_RIDGE * np.exp(-((s - 0.84) / 0.07) ** 2) * side          # the plica's crescent free edge
    height = dome * (0.4 + 0.6 * car) + ridge
    return uv, faces, height / height.max(), car


PLICA_UVD, PLICA_FACES, PLICA_H, PLICA_CAR = plica_grid()


def plica_outline(sex):
    """the drawn third eyelid's outline for that sex (the other sex's if only it has one; None: none drawn): n x 2,
    m from the inner corner (out towards the iris, up)"""
    lm = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")))
    for sx in (sex, "female" if sex == "male" else "male"):
        o = lm.get(sx, {}).get("front", {}).get("third_eyelid")
        if o:
            return np.array(o, float) / 1000
    return None


PLICA_ON = plica_outline("male") is not None


def plica_shape(sex):
    """the grid's vertices on the drawn outline: per vertex (out, up), m from the inner corner: from the outline's
    middle, s of the way to it in its direction"""
    O = plica_outline(sex)
    m = O.mean(0)
    ang = np.arctan2(O[:, 1] - m[1], O[:, 0] - m[0])
    rad = np.hypot(O[:, 0] - m[0], O[:, 1] - m[1])
    o = np.argsort(ang)
    s = np.hypot(PLICA_UVD[:, 0], PLICA_UVD[:, 1])
    ph = np.arctan2(PLICA_UVD[:, 1], PLICA_UVD[:, 0])
    r = np.interp(ph, ang[o], rad[o], period=2 * math.pi)
    return m[0] + s * r * np.cos(ph), m[1] + s * r * np.sin(ph)


def plica_patch(M, c, bvh, sex):
    """the third eyelid's vertices (PLICA_*) by the inner corner of the margin M, over the surface in bvh (skin) and
    the ball (centre c); per vertex also the nearest margin vertex (its weights)"""
    sg = np.sign(c[0])
    xi = -sg * (M[:, 0] - c[0])                                # towards the nose
    ii = np.argmax(xi)
    u, v = PLICA_UVD[:, 0], PLICA_UVD[:, 1]
    dx, dz = plica_shape(sex)                                  # out from the corner, up (m)
    x = c[0] - sg * (xi[ii] - dx)
    z = M[ii, 2] + dz
    # its depth: the lid margins' (the opening's; inverse-distance over the nearest margin vertices), so the lids'
    # fronts lie over its top and bottom, the upper lid overhanging it as on the close-ups (kept behind the skin
    # wherever skin lies in front); tucked into the ball where
    # its outline lies over the open ball, and kept in front of the ball inside
    d2 = (M[None, :, 0] - x[:, None]) ** 2 + (M[None, :, 2] - z[:, None]) ** 2
    nn = np.argsort(d2, 1)[:, :6]
    wt = 1 / (np.take_along_axis(d2, nn, 1) + 1e-10)
    T = (M[nn, 1] * wt).sum(1) / wt.sum(1)
    rho = np.hypot(x - c[0], z - c[2])
    Fb = np.where(rho < EYE_R, c[1] - np.sqrt(np.maximum(EYE_R ** 2 - rho ** 2, 0)), np.nan)
    Fs = np.full(len(x), np.nan)                               # the lids' / corner's skin in front (not the socket)
    for k in range(len(x)):
        hit = bvh.ray_cast(Vector((x[k], c[1] - 0.03, z[k])), Vector((0, 1, 0)), 0.06)
        if hit[0] is not None and hit[0].y < T[k] + 0.0015:
            Fs[k] = hit[0].y
            if not np.isnan(Fb[k]) and hit[0].y < Fb[k] - 0.0002 and hit[0].y < T[k] - 0.0002:
                Fb[k] = np.nan                                 # the ball shows there only if no skin is in front
    F = np.where(np.isnan(Fb), T, np.fmin(Fb, T + 0.0003))
    # the base: a plane fitted to the outline (tucked PLICA_TUCK), the outline's own departures from it eased in from
    # the rim (s^3); the lobe on it PLICA_BULGE high, or as high as needed to clear the ball by PLICA_CLEAR inside
    s = np.hypot(u, v)
    rim = np.isclose(s, 1)
    A = np.stack([dx, dz, np.ones_like(dx)], 1)
    coef = np.linalg.lstsq(A[rim], F[rim] + PLICA_TUCK, rcond=None)[0]
    y = A @ coef
    ph = np.arctan2(v, u)
    rph = ph[rim]
    res = (F[rim] + PLICA_TUCK) - A[rim] @ coef
    order = np.argsort(rph)
    rr = np.interp(ph, rph[order], res[order], period=2 * math.pi)
    y = y + rr * s ** 3
    inner = (PLICA_H > 0.35) & ~np.isnan(Fb)
    h = max(PLICA_BULGE, float(np.max((y - Fb + PLICA_CLEAR)[inner] / PLICA_H[inner])) if inner.any() else 0.0)
    y = y - h * PLICA_H
    y = np.where(np.isnan(Fs), y, np.maximum(y, Fs + PLICA_TUCK))   # behind the lids' skin where it lies in front
    P = np.stack([x, y, z], 1)
    near = np.argmin(np.hypot(M[None, :, 0] - x[:, None], M[None, :, 2] - z[:, None]), 1)
    print("   third eyelid: %.2f mm high" % (h * 1000), flush=True)
    return P, near


# ------------------------------------------------------------------ geometry from the male and female meshes
def mesh_copy(blend, obj):
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, blend + ".blend")) as (src, dst):
        dst.objects = [obj]
    return dst.objects[0]


male = mesh_copy("male_base", "male_base")
P_male = np.array([v.co for v in male.data.vertices])
old_eye = np.zeros(len(P_male), bool)                 # eye, brow, lash and hair geometry of an earlier run
for name in ("eye", "brow", "lash", "hair"):
    lay = male.data.attributes.get(name)
    if lay:
        old_eye |= np.array([d.value for d in lay.data]) > 0
R_MALE = np.where(old_eye, 9.0, eye_ellipse_r("male", P_male))
print("eye surface: %d vertices on or inside the lid margins (male template)" % (R_MALE < 1.001).sum(), flush=True)

geo = {}
LAYERS = NB = U = None
for sex, ob in (("male", male), ("female", mesh_copy("female_base", "female_base"))):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    n = strip(bm, R_MALE)
    loops = margin_loops(bm)
    P = np.array([v.co for v in bm.verts])
    new = []
    for part, m in SUB_PARTS:                 # lower, then upper lid subdivision (each once)
        if sex == "male":
            SUB[part]["P"] = P.copy()         # the male positions before it: the subdivision's
            if not sub_done(bm, part):        # not refined yet
                SUB[part]["faces"] = lid_faces(bm, loops, P, part)
        bm, nw = refine(bm, part)
        lay_s = bm.verts.layers.int.get(SUB_ATTR) or bm.verts.layers.int.new(SUB_ATTR)
        if nw:
            loops = margin_loops(bm)
            on = set(i for l in loops for i in l)
            bm.verts.ensure_lookup_table()
            for i in nw:
                bm.verts[i][lay_s] = m if i in on else m + 1
            P = np.array([v.co for v in bm.verts])
            print("   %s: %s lids subdivided, %d new vertices" % (sex, part, len(nw)), flush=True)
        new += nw
    marks = sub_marks(bm, loops)
    MID = {i for i, m in marks.items() if m in (2, 4)}
    lay_low = bm.verts.layers.float_vector.get(LOW_ATTR)
    last = np.array([v[lay_low] for v in bm.verts]) if lay_low else np.zeros_like(P)
    P = P - last                              # the last run's lower lid offset undone
    if LAYERS is None:                        # same topology for both: from the male
        lay = bm.verts.layers.int.get("eye")
        free = [lay is None or v[lay] == 0 for v in bm.verts]
        LAYERS = rings(bm, loops, free)
        NB = {v.index: [e.other_vert(v).index for e in v.link_edges] for v in bm.verts}
        FACES = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    f = face_marks(sex)
    eyes = [dict(loop=loop, centre=place(sex, side), tc=C.eye_iris_deg(sex)) for loop, side in zip(loops, (1, -1))]
    corner = (eyes[0]["centre"][1] * 100 - f["eye_outer_y"]) / 100
    if sex == "male":                         # margin vertex positions along the lid ellipse: the male template's
        U = [ellipse_param(lid_ellipse("male", traced=False), P[l]) for l in loops]   # (the same, traced or not)
    tr = f.get("eye_trace") if sex in TRACED else None
    D, DL = fit_lids(P, LAYERS, eyes, corner, NB, lid_ellipse(sex), U, tr["lower"] if tr else f.get("lower_lid"), MID,
                     LOWER_CUT[sex], LOWER_END_RAISE[sex], LOWER_OFFSET[sex], UPPER_PEAK[sex], UPPER_FULL[sex],
                     UPPER_POW[sex], LOWER_SHAPE.get(sex), tr["upper"] if tr else None,
                     TRACE_LOWER_DEG if tr else LOWER_FIT_DEG)
    if tr:
        E_ = lid_ellipse(sex)
        for part, deg in (("upper", TRACE_FIT_DEG), ("lower", TRACE_LOWER_DEG)):
            lx0, lz0 = ellipse_frame(E_, *np.array(tr[part]).T)
            res = lower_curve(E_, tr[part], deg)(np.clip(lx0 / E_[2], -1, 1)) - lz0
            print("%s %s lids: traced margin smoothed, %.3f mm rms (max %.3f) off the trace" % (
                sex, part, np.sqrt(np.mean(res ** 2)) * 10, np.abs(res).max() * 10), flush=True)
        if sex in TRACE_RINGS:
            DL = DL + trace_rings(P + D + DL, LAYERS, NB, eyes, E_, tr, f["eye_trace_y"])
    elif sex in LOWER_SHAPE:
        print("%s lower lids: margin drawn (LOWER_SHAPE), straight from %.0f to %.0f %% of the way from the inner "
              "corner" % (sex, (LOWER_SHAPE[sex]["line"][0][0] + 1) * 50, (LOWER_SHAPE[sex]["line"][1][0] + 1) * 50),
              flush=True)
    elif f.get("lower_lid") is not None:
        E_ = lid_ellipse(sex)
        lx0, lz0 = ellipse_frame(E_, *np.array(f["lower_lid"]).T)
        res = lower_curve(E_, f["lower_lid"])(np.clip(lx0 / E_[2], -1, 1)) - lz0
        print("%s lower lids: traced edge smoothed, %.3f mm rms (max %.3f) off the trace" % (
            sex, np.sqrt(np.mean(res ** 2)) * 10, np.abs(res).max() * 10), flush=True)
    if max(LOWER_END_RAISE[sex]) > 0 and sex not in LOWER_SHAPE:
        print("%s lower lids: raised by up to %.2f mm by the inner corner, %.2f mm by the outer" % (
            sex, LOWER_END_RAISE[sex][0] * 1000, LOWER_END_RAISE[sex][1] * 1000), flush=True)
    if LOWER_OFFSET[sex] > 0 and sex not in LOWER_SHAPE:
        print("%s lower lids: margin raised by %.2f mm" % (sex, LOWER_OFFSET[sex] * 1000), flush=True)
    if LOWER_CUT[sex] > 0:
        print("%s lower lids: margin lowered by up to %.2f mm in the middle" % (sex, LOWER_CUT[sex] * 1000), flush=True)
    if LOWER_STRIP_EVEN[sex]:
        DL = DL + strip_even(P + D + DL, LAYERS, eyes, lid_ellipse(sex))
    D = D + DL
    P = P + D
    for e, ue in zip(eyes, U):
        e["rim"], e["white"] = rim_points(P[e["loop"]], e["centre"], e["tc"])
    bvh = BVHTree.FromPolygons(P.tolist(), FACES)
    for e in eyes:
        e["plica"], e["plica_near"] = (plica_patch(P[e["loop"]], e["centre"], bvh, sex) if PLICA_ON
                                       else (np.zeros((0, 3)), []))
    D = D - last                              # the change to the file's positions
    geo[sex] = dict(n=n, eyes=eyes, D=D, low=DL, new=len(new), marks=marks, P=P.copy())
    for e, side in zip(eyes, "rl"):
        d = np.linalg.norm(P[e["loop"]] - e["centre"], axis=1)
        dl = D[e["loop"], 1] * 100
        print("%s eye %s: centre %s cm, canthi %.2f cm in front of it; lid margin moved %.2f..%.2f cm in depth (up to %.2f cm sideways / up-down), now "
              "%.2f-%.2f cm from the centre" % (sex, side, np.round(e["centre"] * 100, 2), corner * 100, dl.min(), dl.max(),
                                              np.abs(D[e["loop"]][:, [0, 2]]).max() * 100,
                                              d.min() * 100, d.max() * 100), flush=True)
    print("   lid fit rings: %s verts, max change per ring %s cm" % (
        [len(l) for l in LAYERS], [round(float(np.linalg.norm(D[l], axis=1).max() * 100), 2) for l in LAYERS]), flush=True)
assert geo["male"]["n"] == geo["female"]["n"]
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)

BALL = {sex: ball_geometry(C.eye_iris_deg(sex)) for sex in ("male", "female")}   # per sex: the corneal bulge
_, BALL_F, BALL_UV = BALL["male"]                                               # (faces, UVs: the same)
BALL_N = len(BALL["male"][0])
J = json.load(open(os.path.join(C.WORK, "rig_joints.json")))["joints"]
OFF = {b: np.array(J["female"][b]) - np.array(J["male"][b]) for b in J["male"]}


def eye_points(sex):
    """new vertices (rims, the third eyelids, then balls) in that sex's rest pose"""
    out = []
    for e in geo[sex]["eyes"]:
        out.append(e["rim"])
    for e in geo[sex]["eyes"]:
        out.append(e["plica"])
    for e in geo[sex]["eyes"]:
        out.append(e["centre"] + BALL[sex][0])
    return np.concatenate(out)


# ------------------------------------------------------------------ write the three files
def build(blend, obj_name, sexes):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    ob = bpy.data.objects[obj_name]
    arm = ob.parent
    me = ob.data
    slot = me.materials.find(EYE_SLOT)
    if slot < 0:
        mat = bpy.data.materials.get(EYE_SLOT) or bpy.data.materials.new(EYE_SLOT)
        me.materials.append(mat)
        slot = len(me.materials) - 1
    assert slot == 2, "Eye slot is %d" % slot
    if "eye" not in me.attributes:
        me.attributes.new("eye", "INT", "POINT")
    if LOW_ATTR not in me.attributes:
        me.attributes.new(LOW_ATTR, "FLOAT_VECTOR", "POINT")
    if SUB_ATTR not in me.attributes:
        me.attributes.new(SUB_ATTR, "INT", "POINT")
    bm = bmesh.new()
    bm.from_mesh(me)
    n = strip(bm, R_MALE)
    assert n == geo["male"]["n"]
    sub_new = []
    for part, _ in SUB_PARTS:
        bm, nw = refine(bm, part)
        sub_new += nw
    sub_lay = bm.verts.layers.int[SUB_ATTR]
    for i, m in geo["male"]["marks"].items():
        bm.verts[i][sub_lay] = m
    bm.verts.ensure_lookup_table()
    if sexes == ("male",):
        SUB_CO["male"] = {i: bm.verts[i].co.copy() for i in geo["male"]["marks"]}
    elif len(sexes) == 2 and sub_new and "male" in SUB_CO:
        # bmesh's subdivision with smoothing puts the new vertices up to ~0.5 mm elsewhere when the mesh has shape
        # keys (base_shared), from the same positions: base_shared's Basis takes the male's (it must be the male mesh)
        for i, co in SUB_CO["male"].items():
            bm.verts[i].co = co
    loops = [e["loop"] for e in geo[sexes[0]]["eyes"]]
    assert [l for l in margin_loops(bm)] == loops, "lid margins differ from the template"
    bm.verts.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    mverts = [[bm.verts[i] for i in loop] for loop in loops]     # references: new vertices may reuse freed slots
    shape = bm.verts.layers.shape
    low_lay = bm.verts.layers.float_vector[LOW_ATTR]
    for v, d in zip(bm.verts, geo[sexes[0]]["low"]):          # this run's lower lid offset (base_shared: the male's)
        v[low_lay] = Vector(d)
    moved = np.nonzero(np.abs(geo["male"]["D"]).max(1) + np.abs(geo["female"]["D"]).max(1) > 0)[0]
    deform = bm.verts.layers.deform.verify()
    if len(sexes) == 2:                                       # and every lid subdivision vertex (see below)
        moved = np.union1d(moved, [v.index for v in bm.verts if v[sub_lay] > 0]).astype(int)
    for i in moved:                                           # lids onto the balls
        v = bm.verts[i]
        v.co += Vector(geo[sexes[0]]["D"][i])
        if len(sexes) == 2:                                   # base_shared: Basis = male, Body_Sex = female, joint-
            v[shape["Basis"]] = v.co.copy()                   # compensated like the rims and balls. Set, not added
            skin = sum((w * OFF[ob.vertex_groups[g].name] for g, w in v[deform].items()), np.zeros(3))
            v[shape["Body_Sex"]] = Vector(geo["female"]["P"][i] - skin)   # to: the subdivision vertices' Body_Sex
            # came from interpolating the key when the lids were subdivided, up to 0.9 mm off female_base, and adding
            # each run's change kept that (a wavy lid edge against the ball at Body_Sex 1)
    uvl = bm.loops.layers.uv["UVMap"]
    eye_lay = bm.verts.layers.int["eye"]
    Pn = eye_points(sexes[0])
    new = [bm.verts.new(Vector(p)) for p in Pn]
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    head = ob.vertex_groups["head"].index
    k = 0
    rim_of = []
    for loop in mverts:                                       # rims: weights / UVs from the margin
        rim_of.append(new[k:k + len(loop)])
        for mv, v in zip(loop, new[k:k + len(loop)]):
            for g, w in mv[deform].items():
                v[deform][g] = w
            v[eye_lay] = 2
        k += len(loop)
    n_plica = 0
    for li, loop in enumerate(mverts if PLICA_ON else []):    # the third eyelids: weights of the nearest margin
        pv = new[k:k + len(PLICA_UVD)]                       # vertex (the male's)
        for v, m in zip(pv, geo["male"]["eyes"][li]["plica_near"]):
            for g, w in loop[m][deform].items():
                v[deform][g] = w
            v[eye_lay] = 2
        for t in PLICA_FACES:                                 # facing forward; UVs in their band of the eye map:
            nrm = np.cross(Pn[k + t[1]] - Pn[k + t[0]], Pn[k + t[2]] - Pn[k + t[0]])   # paler on the plica, redder
            f = bm.faces.new([pv[i] for i in (t if nrm[1] < 0 else t[::-1])])          # on the caruncle
            f.material_index = slot
            f.smooth = True
            for l in f.loops:
                i = pv.index(l.vert)
                rr = C.PLICA_UV[0] + (C.PLICA_UV[1] - C.PLICA_UV[0]) * PLICA_CAR[i]
                ph = -math.pi / 2 + 0.4 * PLICA_UVD[i, 1]
                l[uvl].uv = (0.5 + rr * math.cos(ph), 0.5 + rr * math.sin(ph))
            n_plica += 1
        k += len(PLICA_UVD)
    balls = []
    for _ in loops:
        balls.append(new[k:k + BALL_N])
        for v in balls[-1]:
            v[deform][head] = 1.0
            v[eye_lay] = 1
        k += BALL_N
    n_white = 0
    for li, (loop, rim) in enumerate(zip(mverts, rim_of)):    # rim quads, winding against the neighbouring face
        white = geo["male"]["eyes"][li]["white"]              # (the male's: one material layout in all files)
        cen = geo[sexes[0]]["eyes"][li]["centre"]
        for j in range(len(loop)):
            a, b = loop[j], loop[(j + 1) % len(loop)]
            ra, rb = rim[j], rim[(j + 1) % len(loop)]
            e = bm.edges.get((a, b))
            nf = e.link_faces[0]
            lp = [l for l in nf.loops if l.vert == a][0]
            quad = (b, a, ra, rb) if lp.link_loop_next.vert == b else (a, b, rb, ra)
            f = bm.faces.new(quad)
            if white[j] or white[(j + 1) % len(loop)]:            # by the corners, past the ball's side: white
                f.material_index = slot
                f.smooth = True
                for l in f.loops:
                    l[uvl].uv = eye_uv(np.array(l.vert.co) - cen)
                n_white += 1
                continue
            f.material_index = nf.material_index
            f.smooth = nf.smooth
            uv = {l.vert: l[uvl].uv.copy() for l in nf.loops}
            for l in f.loops:
                src = l.vert if l.vert in (a, b) else (a if l.vert == ra else b)
                l[uvl].uv = uv[src]
    for ball in balls:                                        # eyeball faces, outward
        for fv, fuv in zip(BALL_F, BALL_UV):
            f = bm.faces.new([ball[i] for i in fv])
            f.material_index = slot
            f.smooth = True
            for l, t in zip(f.loops, fuv):
                l[uvl].uv = t
    if len(sexes) == 2:                                       # base_shared: Body_Sex, joint-compensated
        Pf = eye_points("female")
        basis, sk = shape["Basis"], shape["Body_Sex"]
        for v, pm, pf in zip(new, Pn, Pf):
            skin = sum((w * OFF[ob.vertex_groups[g].name] for g, w in v[deform].items()), np.zeros(3))
            v[basis] = Vector(pm)
            v[sk] = Vector(pf - skin)
    bm.normal_update()
    flipped = 0
    for ball, eye in zip(balls, geo[sexes[0]]["eyes"]):
        for f in {f for v in ball for f in v.link_faces}:
            if f.normal.dot(f.calc_center_median() - Vector(eye["centre"])) < 0:
                f.normal_flip()
                flipped += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("%s: %d verts, %d faces (%d eye verts; %d ball faces flipped; %d rim faces white, %d third eyelid faces; lids: %s)" %
          (blend, len(me.vertices), len(me.polygons), len(Pn), flipped, n_white, n_plica,
           "%d new verts" % len(sub_new) if sub_new else "already subdivided"), flush=True)
    bpy.ops.wm.save_mainfile()
    export_ue_fbx(ob, arm, os.path.join(C.OUTPUT, blend + ".fbx"))


for blend, obj, sexes in BLENDS:
    build(blend, obj, sexes)
