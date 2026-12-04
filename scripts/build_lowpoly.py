"""Low-poly base mesh: half-hull QuadriFlow + procedural hands, mirrored.

Run: blender -b work/<sex>_hull.blend --factory-startup -P scripts/build_lowpoly.py -- <sex> [half_quads]
Out: output/<sex>_base.blend, output/<sex>_base.fbx
"""
import sys, os, json, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import common as C
import hand_build
import head

args = sys.argv[sys.argv.index("--") + 1:]
sex = args[0]
HALF_QUADS = int(args[1]) if len(args) > 1 else 1150
lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
hands = json.load(open(os.path.join(C.WORK, "hands.json")))[sex]


def op_on(ob, fn, **kw):
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    with bpy.context.temp_override(active_object=ob, object=ob, selected_objects=[ob],
                                   selected_editable_objects=[ob]):
        return fn(**kw)


def apply_mods(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)


hull = bpy.data.objects[f"{sex}_hull"]
hull.hide_render = True
hull.hide_set(True)
hmod = head.head_model(sex, lm)
FACE = hmod["face"]
PD = hmod["dbg"]
Z_HEAD = (hmod["z_men"] - 3.0) * 0.01          # head/neck split height
NECK_GAP = 0.008
HEAD_QUADS = int(args[2]) if len(args) > 2 else 1000
SEED = int(os.environ.get("QF_SEED", "1"))
GAP_FLOOR = 0.5         # cm, half leg gap floor for the female gap warp
GAP_LIFT_R = 0.07       # m, the lift fades out over this distance from the inner thigh wall
GAP_TOP = 0.007         # m, top inner-thigh row this far under the crotch floor (female gap warp)
CROTCH_LONG = 1.5        # crotch cleanup: split edges longer than this x the median edge
TOE_FIT_Z = 0.035          # m, the toe tip is fitted to the hull below this height ...
TOE_FIT_REF = -0.08        # m, ... stretching the foot in front of this y
FOOT_SUBDIV_Z = 0.10      # m, faces entirely below this height (feet) are split once into four
CROTCH_DEV = 0.004       # crotch cleanup: split faces whose centre is this far (m) off the hull
CROTCH_CLEAN_RELAX = 6   # crotch cleanup: surface relax iterations
CROTCH_RELAX = 10       # hull-snapped relax iterations around the crotch apex
# legs: procedural tubes (like the arms) from just above the ankle up to just below the crotch, so the knee, thigh
# and hip have closed edge loops; the foot below and the torso above stay QuadriFlow, joined by zipper strips
LEG_SEGS = 18            # verts around each leg ring
LEG_STEP = 0.025         # m, ring spacing
LEG_Z0 = 0.45            # m, the clean-section search for the tube top starts here
LEG_GAP = 0.02           # m, first ring this far above the ankle cut (the zipper band)
PEL_UP = 0.03            # m, pelvis band: QuadriFlow's mesh is cut this far above the crotch and everything below
                         # (crotch, buttock fold, thigh tops) is rebuilt as rings from the leg tube up to the cut
CUT_SNAP = 0.35          # see the pelvis cut
PEL_HALF = 0.08          # m, above the pelvis cut: half rings (front centre -> back centre) up to QuadriFlow's mesh,
                         # which is cut this far higher (its layout over the lower back and hip sides is irregular)
LEG_MERGE = 0.006        # m, verts closer than this along a cut edge are merged
LEG_RELAX_RINGS, LEG_RELAX_ITERS = 2, 8   # edge rings either side of a zipper relaxed onto the hull
Z_ANK = FOOT_SUBDIV_Z    # m, foot piece below, leg tube above
# neck: a band of half rings around the neck where it is round (from ~1 cm below the head split to just under the
# chin), between the body and head pieces
NECK_SEGS = 12           # edges per neck half ring (front centre -> back centre)
NECK_RINGS = 3
NECK_DOWN = 0.012        # m, body piece ends this far below the head split ...
NECK_UP = 0.018          # m, ... the head piece starts this far above it


def half_piece(name, zmin=None, zmax=None):
    ob = hull.copy(); ob.data = hull.data.copy(); ob.name = name
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_set(False); ob.hide_render = False
    bm = bmesh.new(); bm.from_mesh(ob.data)
    cuts = [((0, 0, 0), (1, 0, 0), True)]
    if zmin is not None:
        cuts.append(((0, 0, zmin), (0, 0, 1), True))
    if zmax is not None:
        cuts.append(((0, 0, zmax), (0, 0, 1), False))
    for co, no, inner in cuts:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6,
                               plane_co=co, plane_no=no, clear_inner=inner, clear_outer=not inner)
    # crossing cuts leave slivers that QuadriFlow rejects as non-manifold
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=2e-4)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=2e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data); bm.free()
    return ob


# ---- 1-2. leg tube top; half body (below the neck band) and half head, each QuadriFlow'd with open boundaries
from mathutils.bvhtree import BVHTree
_lhb = bmesh.new(); _lhb.from_mesh(hull.data)
_lbvh = BVHTree.FromBMesh(_lhb)
_HV = np.array([v.co[:] for v in hull.data.vertices])


def leg_section(z, c=None):
    """LEG_SEGS hull points on a horizontal ring around the leg at height z (k = 0 at the front, toward +x),
    re-centred twice. Returns (pts, centre, ok): ok = one clean leg section (every ray hits this leg, on the +x side,
    and the ring is not much longer one way than the other)."""
    if c is None:
        m = (np.abs(_HV[:, 2] - z) < 0.006) & (_HV[:, 0] > 0.005) & (_HV[:, 0] < 0.25)
        if not m.any():
            return None, None, False
        c = Vector(((_HV[m, 0].min() + _HV[m, 0].max()) / 2, (_HV[m, 1].min() + _HV[m, 1].max()) / 2, z))
    ok = True
    for _ in range(2):
        q = []
        for k in range(32):
            a_ = 2 * math.pi * k / 32
            h = _lbvh.ray_cast(c, Vector((math.sin(a_), -math.cos(a_), 0)), 0.2)[0]
            if h is not None:
                q.append(h)
        if len(q) < 32:
            ok = False
        if len(q) < 16:
            return None, c, False
        c = Vector(((max(h.x for h in q) + min(h.x for h in q)) / 2, (max(h.y for h in q) + min(h.y for h in q)) / 2, z))
    pts, rad = [], []
    for k in range(LEG_SEGS):
        a_ = 2 * math.pi * (k + 0.5) / LEG_SEGS
        dv = Vector((math.sin(a_), -math.cos(a_), 0))
        h = _lbvh.ray_cast(c, dv, 0.2)[0]
        if h is None:
            ok = False; h = c + dv * 0.04
        pts.append(h); rad.append((h - c).length)
    if min(p_.x for p_ in pts) < 0.003 or max(rad) > 2.5 * min(rad):
        ok = False
    # the thighs meet (hull surface on the centre plane within the leg's depth): no longer a separate leg
    y0, y1 = min(p_.y for p_ in pts), max(p_.y for p_ in pts)
    if ((np.abs(_HV[:, 2] - z) < 0.008) & (np.abs(_HV[:, 0]) < 0.006) & (_HV[:, 1] > y0) & (_HV[:, 1] < y1)).any():
        ok = False
    return pts, c, ok


# tube top: walk up from LEG_Z0 while the horizontal section is one clean leg (below the crotch / thigh join)
_zc = lm["crotch"] * 0.01
LEG_TOP = LEG_Z0
while LEG_TOP + 0.01 < _zc - 0.015 and leg_section(LEG_TOP + 0.01)[2]:
    LEG_TOP += 0.01
LEG_TOP -= 0.005
print("leg tube: %.1f -> %.1f cm (crotch %.1f)" % (Z_ANK * 100, LEG_TOP * 100, lm["crotch"]), flush=True)
_lhb.free()


body = half_piece(f"{sex}_base", zmax=Z_HEAD - NECK_DOWN)
headob = half_piece("head_tmp", zmin=Z_HEAD + NECK_UP)
# the head has its own seed (QF_HEAD_SEED, default = the body seed): its layout varies by seed too (some leave
# small self-intersections at the brow), independent of the body's
HEAD_SEED = int(os.environ.get("QF_HEAD_SEED", SEED))
for ob, q, sd in ((body, HALF_QUADS, SEED), (headob, HEAD_QUADS, HEAD_SEED)):
    r = op_on(ob, bpy.ops.object.quadriflow_remesh, target_faces=q, use_mesh_symmetry=False,
              use_preserve_sharp=False, use_preserve_boundary=True, smooth_normals=False, mode="FACES", seed=sd)
    print("quadriflow", ob.name, r, len(ob.data.polygons), flush=True)

# ---- 2b. head: profile, mouth, eyes, ears
from mathutils.bvhtree import BVHTree
import face_build
_hbm = bmesh.new(); _hbm.from_mesh(hull.data)
bvh = BVHTree.FromBMesh(_hbm)


def surf_y(x, z):
    # cast from inside the head forward: first hit is the skin here, never the nose overhang
    loc, n, i, d = bvh.ray_cast(Vector((x, 0.0, z)), Vector((0, -1, 0)))
    if loc is None:
        loc = bvh.find_nearest(Vector((x, 0, z)))[0]
    return loc.y


def proj(p, v):
    loc = bvh.find_nearest(p)[0]
    if loc is None:
        return p
    if v.is_boundary and abs(v.co.x) < 1e-6:
        loc = Vector((0.0, loc.y, loc.z))
    return loc


hb = bmesh.new(); hb.from_mesh(headob.data)
for v in hb.verts:
    if v.is_boundary and abs(v.co.x) < 0.01:
        v.co.x = 0.0
z_lo_prof, z_hi_prof = hmod["z_men"] - 1.0, FACE["brow"] + 1.0   # above: forehead outline is hairline-noisy


def prof_y(z):
    zc = z / 0.01
    if not (z_lo_prof < zc < z_hi_prof):
        return None
    return float(np.interp(zc, hmod["zs"], hmod["yf_raw"])) * 0.01


face_build.snap_profile(hb, prof_y, [x * 0.01 for x in (FACE["brow"] - 0.3, PD["z_nas"], PD["z_nose"],
                                                        PD["z_sub"], PD["z_pog"], PD["z_men"])])
# full head (mirror across the seam) so the mouth gets closed rings; cut back to the +x half afterwards
bmesh.ops.mirror(hb, geom=hb.verts[:] + hb.edges[:] + hb.faces[:], axis="X", merge_dist=0.0005)
bmesh.ops.recalc_face_normals(hb, faces=hb.faces[:])
centre = {v for v in hb.verts if abs(v.co.x) < 1e-6}


def proj_full(p, v):
    if v.is_boundary:            # neck boundary stays put
        return v.co.copy()
    loc = bvh.find_nearest(p)[0]
    loc = loc if loc is not None else p
    if v in centre:              # centre line stays on x = 0
        loc = Vector((0.0, loc.y, loc.z))
    return loc


nose_loops, nose_inner = face_build.build_nose(hb, FACE, PD, prof_y, bvh, proj_full)
nose_feat = set()
if nose_loops:
    print("nose loops", [len(l) for l in nose_loops], "inner", len(nose_inner), flush=True)
    nose_feat = set().union(*map(set, nose_loops), nose_inner)
mouth_loops, mouth_inner = face_build.build_mouth(hb, FACE, surf_y, PD, proj_full,
                                                  avoid=face_build.NOSE_ZONE.get('zone'))
eye_loops, eye_inner = face_build.build_eye(hb, FACE, surf_y, proj_full)
hx_at = lambda zc: float(np.interp(zc, hmod["zs"], hmod["hx"]))
_v_before_ear = set(hb.verts)
face_build.build_ear(hb, FACE, hx_at, proj_full, bvh=bvh)
ear_verts = set(hb.verts) - _v_before_ear          # ear flap (rim bevel etc.): kept out of the head untangle
print("head faces (full)", len(hb.faces), "eye loops", [len(l) for l in eye_loops],
      "mouth loops", [len(l) for l in mouth_loops], flush=True)
for v in hb.verts:                      # intended centre-line verts -> exactly x = 0
    if abs(v.co.x) < 0.0015:
        v.co.x = 0.0
# final profile pass: front centre-line verts sit exactly on the head_side profile (lip line excluded)
lipline = set(mouth_loops[-1]) | set(mouth_loops[-2]) | set(mouth_inner)
for v in hb.verts:
    if v.co.x == 0.0 and v not in lipline:
        y = prof_y(v.co.z)
        if y is not None and abs(y - v.co.y) < 0.01:
            v.co.y = y
bmesh.ops.bisect_plane(hb, geom=hb.verts[:] + hb.edges[:] + hb.faces[:], dist=1e-6,
                       plane_co=(0, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
bmesh.ops.remove_doubles(hb, verts=[v for v in hb.verts if abs(v.co.x) < 1e-5], dist=4e-4)
bmesh.ops.dissolve_degenerate(hb, edges=hb.edges[:], dist=2e-4)
# head untangle: the QuadriFlow head layout changes with any change to the hull (vertex order), and some layouts
# crumple where the centre-line snapping above pulls near-seam verts onto x = 0 and the profile (a visible
# crumpled patch on the forehead). Relax the verts of crossing / degenerate faces (+1 ring) along the hull; seam
# verts stay on x = 0, feature (nose / mouth / eye) verts stay put.
_feat = {v for v in set(nose_feat) | ear_verts | set().union(*map(set, mouth_loops), mouth_inner)
         | set().union(*map(set, eye_loops), eye_inner) if v.is_valid}
n_hfix = 0
for _it in range(40):
    hb.faces.ensure_lookup_table(); hb.normal_update()
    _ht = BVHTree.FromBMesh(hb)
    bad = set()
    for _i, _j in _ht.overlap(_ht):
        fi, fj = hb.faces[_i], hb.faces[_j]
        if _i < _j and not (set(fi.verts) & set(fj.verts)):
            bad |= set(fi.verts) | set(fj.verts)
    for f in hb.faces:
        if f.calc_area() < 3e-6:
            bad |= set(f.verts)
    bad |= {v for v in hb.verts if v.co.x < -1e-6}
    if not bad:
        break
    if _it == 0:
        n_hfix = len(bad)
    mv = bad | {e.other_vert(v) for v in bad for e in v.link_edges}
    for v in mv - _feat:
        nb_ = [e.other_vert(v).co for e in v.link_edges]
        q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.5)
        hit = bvh.find_nearest(q)[0]
        q = hit if hit is not None else q
        if v.is_boundary and abs(v.co.x) < 1e-6:
            q = Vector((0.0, q.y, q.z))
        else:
            q.x = max(q.x, 3e-4)
        v.co = q
POLE_SPLIT = 8          # a tiny-face cluster of this many verts or more collapses into two verts, not one
# some head layouts put a pole of concentric rings on the forehead centre line whose innermost rings shrink to a
# few mm (tiny folded faces: a notch). Collapse each cluster of tiny faces into one pole vert on the hull.
_med_a = float(np.median([f.calc_area() for f in hb.faces]))
_tf = {f for f in hb.faces if f.calc_area() < 0.15 * _med_a and not (set(f.verts) & _feat)}
n_pole = 0
while _tf:
    comp, todo = set(), [_tf.pop()]
    while todo:
        f = todo.pop(); comp.add(f)
        for v in f.verts:
            for g in v.link_faces:
                if g in _tf:
                    _tf.discard(g); todo.append(g)
    if len(comp) < 3:
        continue
    cv = list({v for f in comp for v in f.verts if v.is_valid})
    # into two verts (front and back half along the cluster's long axis): one would be a pole of ~15 edges
    _c0 = sum((v.co for v in cv), Vector()) / len(cv)
    _u = np.linalg.svd(np.array([v.co - _c0 for v in cv]))[2][0]
    _t = np.array([np.dot(v.co - _c0, _u) for v in cv])
    halves = [[v for v, t in zip(cv, _t) if t < np.median(_t)], [v for v, t in zip(cv, _t) if t >= np.median(_t)]]
    if len(cv) < POLE_SPLIT or min(len(h) for h in halves) < 2:
        halves = [cv]
    for hv in halves:
        c = sum((v.co for v in hv), Vector()) / len(hv)
        hit = bvh.find_nearest(c)[0]
        c = hit if hit is not None else c
        if any(v.is_boundary and abs(v.co.x) < 1e-6 for v in hv):
            c = Vector((0.0, c.y, c.z))
        bmesh.ops.pointmerge(hb, verts=hv, merge_co=c)
    n_pole += 1
bmesh.ops.dissolve_degenerate(hb, edges=hb.edges[:], dist=2e-4)
print("head untangle: %d verts in crossing/degenerate faces, %d passes, %d tiny pole clusters collapsed" %
      (n_hfix, _it, n_pole), flush=True)
print("head faces (half)", len(hb.faces), flush=True)

# ---- 2c. merge head into body and bridge the neck
bm = bmesh.new(); bm.from_mesh(body.data)
# leg tube verts carry (ring + 1) * 1000 + column in a layer: subdivide_edges (feet, crotch cleanup) invalidates
# Python references to existing verts, so the rings are looked up again from the layer after those steps
_LEG = bm.verts.layers.int.new("leg_tmp")
_NEW = bm.verts.layers.int.new("new_tmp")     # crotch cleanup: verts its hull-deviation splits added
for v in bm.verts:
    if v.is_boundary and abs(v.co.x) < 0.01:
        v.co.x = 0.0
# QuadriFlow can leave centre-line (seam) verts well off the hull where the surface curves tightly (2 cm out at the
# male bulge): put every body seam vert back on the hull's x=0 section (along its normal, else the nearest point)
_sb = bmesh.new(); _sb.from_mesh(hull.data)
bmesh.ops.bisect_plane(_sb, geom=_sb.verts[:] + _sb.edges[:] + _sb.faces[:], dist=1e-6,
                       plane_co=(0, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
_segs = np.array([[(e.verts[0].co.y, e.verts[0].co.z), (e.verts[1].co.y, e.verts[1].co.z)] for e in _sb.edges
                  if e.is_boundary and all(abs(v.co.x) < 1e-5 for v in e.verts)])
_sb.free()
_A, _AB = _segs[:, 0], _segs[:, 1] - _segs[:, 0]
_L2 = (_AB ** 2).sum(1) + 1e-12
n_seam, d_seam = 0, 0.0
bm.normal_update()
def _seam_target(p_, n_):
    """where the centre-line contour is hit along the vert's normal (y-z) - the nearest contour point can lie on
    the wrong surface at a corner (front of the crotch: the floor instead of the front, a 1 cm notch)"""
    t_ = np.clip(((p_ - _A) * _AB).sum(1) / _L2, 0, 1)
    Q_ = _A + _AB * t_[:, None]
    dd = ((Q_ - p_) ** 2).sum(1); j_ = int(dd.argmin())
    best = (Q_[j_], dd[j_])
    nl = math.hypot(*n_)
    if nl > 0.3:
        n_ = np.array(n_) / nl
        # p + t n = A + u AB  ->  solve per segment
        den = n_[0] * _AB[:, 1] - n_[1] * _AB[:, 0]
        ok = np.abs(den) > 1e-9
        d_ = _A - p_
        tt = np.where(ok, (d_[:, 0] * _AB[:, 1] - d_[:, 1] * _AB[:, 0]) / np.where(ok, den, 1), np.inf)
        uu = np.where(ok, (d_[:, 0] * n_[1] - d_[:, 1] * n_[0]) / np.where(ok, den, 1), -1)
        hit = ok & (uu >= 0) & (uu <= 1) & (np.abs(tt) < 0.04)
        if hit.any():
            k_ = int(np.argmin(np.where(hit, np.abs(tt), np.inf)))
            best = (p_ + n_ * tt[k_], tt[k_] ** 2)
    return best
for v in bm.verts:
    if v.is_boundary and v.co.x == 0.0:
        p_ = np.array([v.co.y, v.co.z])
        q_, d2 = _seam_target(p_, (v.normal.y, v.normal.z))
        if d2 > 1e-6:
            v.co.y, v.co.z = float(q_[0]), float(q_[1])
            n_seam += 1; d_seam = max(d_seam, math.sqrt(d2))
print("seam verts snapped to the hull centre line: %d (max %.1f mm)" % (n_seam, d_seam * 1000), flush=True)
def _seam_snap(co):
    p_ = np.array([co.y, co.z])
    t_ = np.clip(((p_ - _A) * _AB).sum(1) / _L2, 0, 1)
    Q_ = _A + _AB * t_[:, None]
    j_ = int(((Q_ - p_) ** 2).sum(1).argmin())
    return Vector((0.0, float(Q_[j_, 0]), float(Q_[j_, 1])))
# ---- 2d. procedural leg tube + pelvis band. QuadriFlow's mesh is cut by two horizontal planes (just above the foot,
# and PEL_UP above the crotch) and removed between them (legs, crotch and buttock fold). The tube is built up to the
# last clean leg section; above it, rings blend from the tube's top ring to the closed loop formed by the pelvis cut
# (front centre -> hip -> back centre) and the centre line down through the crotch, so the hip has continuous loops
# and the only vert-count change (triangles) sits at the pelvis cut. The ankle is zipped after the foot subdivision.
def _cut_region(zlo, zhi, xmin=1e-3):
    return [f for f in bm.faces if zlo < f.calc_center_median().z < zhi and xmin < f.calc_center_median().x < 0.25]


Z_PEL = lm["crotch"] * 0.01 + PEL_UP
Z_W = Z_PEL + PEL_HALF
# verts within CUT_SNAP x the median edge of the upper cut go onto it first: where a QuadriFlow edge loop runs at a
# shallow angle to the plane, cutting next to it leaves thin slivers that read as a notch
_med_e = float(np.median([e.calc_length() for e in bm.edges]))
_ns = 0
for v in bm.verts:
    if v.co.x < 0.25 and 0 < abs(v.co.z - Z_W) < CUT_SNAP * _med_e:
        v.co.z = Z_W; _ns += 1
for zp, xm in ((Z_W, -1.0), (Z_ANK, 1e-3)):
    _g = _cut_region(zp - 0.08, zp + 0.08, xm)
    _ge = list({e for f in _g for e in f.edges}); _gv = list({v for f in _g for v in f.verts})
    bmesh.ops.bisect_plane(bm, geom=_g + _ge + _gv, dist=1e-5, plane_co=(0, 0, zp), plane_no=(0, 0, 1))
bmesh.ops.delete(bm, geom=_cut_region(Z_ANK, Z_W, -1.0), context="FACES")
# the cut edges: merge verts closer than LEG_MERGE along them (bisect slivers; seam verts stay), drop degenerate
# faces, and turn the n-gons the cut left into quads (triangulate + pair)
for zp in (Z_W, Z_ANK):
    _ev = [v for v in bm.verts if v.is_boundary and abs(v.co.z - zp) < 1e-4 and 1e-6 < v.co.x < 0.25]
    bmesh.ops.remove_doubles(bm, verts=_ev, dist=LEG_MERGE)
    _ev = [v for v in _ev if v.is_valid]
    bmesh.ops.dissolve_degenerate(bm, edges=list({e for v in _ev for e in v.link_edges}), dist=1e-4)
_cng = [f for f in bm.faces if len(f.verts) > 4 and any(v.is_boundary and v.co.x < 0.25 and
                                                         min(abs(v.co.z - Z_W), abs(v.co.z - Z_ANK)) < 1e-4
                                                         for v in f.verts)]
if _cng:
    bmesh.ops.join_triangles(bm, faces=bmesh.ops.triangulate(bm, faces=_cng)["faces"],
                             angle_face_threshold=math.radians(40), angle_shape_threshold=math.radians(55))


def loop_cycles(verts):
    """closed loops of boundary edges among verts"""
    vs = set(verts)
    adj = {v: [e.other_vert(v) for e in v.link_edges if e.is_boundary and e.other_vert(v) in vs] for v in vs}
    seen, out = set(), []
    for v0 in vs:
        if v0 in seen or len(adj[v0]) != 2:
            continue
        cyc, prev, cur = [v0], None, v0
        seen.add(v0)
        while True:
            nxt = [w for w in adj[cur] if w is not prev]
            if not nxt:
                break
            if nxt[0] is v0:
                out.append(cyc); break
            if nxt[0] in seen or len(adj[nxt[0]]) != 2:
                break
            prev, cur = cur, nxt[0]
            cyc.append(cur); seen.add(cur)
    return out


def zip_closed(LA, LB, c):
    """quad strip between two closed loops around the vertical axis through c (ordered by azimuth): a quad where
    both loops advance together, a triangle where one has an extra vert. Returns (quads, tris)."""
    def az(v):
        return math.atan2(v.co.x - c.x, -(v.co.y - c.y))

    def ordered(seq):
        seq = list(seq)
        P_ = [(v.co.x - c.x, v.co.y - c.y) for v in seq]
        ar = sum(P_[i][0] * P_[(i + 1) % len(P_)][1] - P_[(i + 1) % len(P_)][0] * P_[i][1] for i in range(len(P_)))
        if ar < 0:                        # counter-clockwise seen from above = increasing az
            seq = seq[::-1]
        k0 = min(range(len(seq)), key=lambda i: abs(az(seq[i])))
        return seq[k0:] + seq[:k0]

    def unwrap(seq):
        out, prev = [], None
        for v in seq:
            a_ = az(v)
            if prev is not None:
                while a_ < prev - math.pi:
                    a_ += 2 * math.pi
                while a_ > prev + math.pi:
                    a_ -= 2 * math.pi
            out.append(a_); prev = a_
        return out
    LA, LB = ordered(LA), ordered(LB)
    AA, AB = unwrap(LA), unwrap(LB)
    AB = [x + 2 * math.pi * round((AA[0] - AB[0]) / (2 * math.pi)) for x in AB]
    na, nb = len(LA), len(LB)
    A2 = AA + [AA[0] + 2 * math.pi]
    B2 = AB + [AB[0] + 2 * math.pi]
    i = j = 0
    nq = nt = 0
    while i < na or j < nb:
        an, bn = A2[min(i + 1, na)], B2[min(j + 1, nb)]
        da, db = an - A2[i], bn - B2[j]
        if i < na and j < nb and abs(an - bn) < 0.5 * max(da, db):
            f = (LA[i % na], LA[(i + 1) % na], LB[(j + 1) % nb], LB[j % nb]); i += 1; j += 1
        elif j >= nb or (i < na and an <= bn):
            f = (LA[i % na], LA[(i + 1) % na], LB[j % nb]); i += 1
        else:
            f = (LA[i % na], LB[(j + 1) % nb], LB[j % nb]); j += 1
        try:
            bm.faces.new(f)
            nq += len(f) == 4; nt += len(f) == 3
        except ValueError:
            pass
    return nq, nt


def relax_band(verts, iters):
    """Laplacian relax of verts, each step snapped back onto the hull"""
    vs = [v for v in verts if not v.is_boundary]
    for _ in range(iters):
        newp = {}
        for v in vs:
            nb_ = [e.other_vert(v).co for e in v.link_edges]
            q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.5)
            hit = bvh.find_nearest(q)[0]
            newp[v] = hit if hit is not None else q
        for v, q in newp.items():
            v.co = q


def band_around(seed, rings):
    band, front = set(seed), set(seed)
    for _ in range(rings):
        nxt = {e.other_vert(v) for v in front for e in v.link_edges} - band
        band |= nxt; front = nxt
    return band


def _leg_edge(zp, ref):
    cyc = loop_cycles([v for v in bm.verts if v.is_boundary and abs(v.co.z - zp) < 2e-3 and 1e-3 < v.co.x < 0.25])
    return min(cyc, key=lambda c_: (sum((v.co for v in c_), Vector()) / len(c_) - ref).length)


_ref_ank = leg_section(Z_ANK + 0.02)[1] or Vector((0.1, 0, Z_ANK))
_z_hi = LEG_TOP
_z_lo = Z_ANK + LEG_GAP
_lz = np.linspace(_z_lo, _z_hi, max(3, int(round((_z_hi - _z_lo) / LEG_STEP)) + 1))
leg_rings, _lc, _lbad = [], None, 0
for z_ in _lz[::-1]:                      # top down: each section starts from the centre of the one above
    pts, _lc, ok_ = leg_section(z_, _lc)
    _lbad += not ok_
    leg_rings.append([bm.verts.new(p_) for p_ in pts])
leg_rings = leg_rings[::-1]               # ankle -> hip
for r_i, r_ in enumerate(leg_rings):
    for k_i, v in enumerate(r_):
        v[_LEG] = (r_i + 1) * 1000 + k_i


def relink_legs():
    """leg_rings / leg_set from the layer (after ops that invalidate vert references)"""
    global leg_rings, leg_set
    rr = collections.defaultdict(dict)
    for v in bm.verts:
        if v[_LEG] > 0:
            rr[v[_LEG] // 1000 - 1][v[_LEG] % 1000] = v
    leg_rings = [[rr[r_][k_] for k_ in range(LEG_SEGS)] for r_ in sorted(rr)]
    leg_set = {v for r_ in leg_rings for v in r_} | {v for v in bm.verts if v[_LEG] < 0}


for ra, rb in zip(leg_rings[:-1], leg_rings[1:]):
    for k in range(LEG_SEGS):
        bm.faces.new((ra[k], ra[(k + 1) % LEG_SEGS], rb[(k + 1) % LEG_SEGS], rb[k]))
leg_set = {v for r_ in leg_rings for v in r_}


def zip_param(LA, tA, LB, tB):
    """quad strip between two closed loops matched by a parameter in [0, 1) along each (both start near 0, same
    direction): a quad where both advance together, a triangle where one has an extra vert. Returns (quads, tris)."""
    na, nb = len(LA), len(LB)
    A2, B2 = list(tA) + [tA[0] + 1], list(tB) + [tB[0] + 1]
    i = j = nq = nt = 0
    while i < na or j < nb:
        an, bn = A2[min(i + 1, na)], B2[min(j + 1, nb)]
        da, db = an - A2[i], bn - B2[j]
        if i < na and j < nb and abs(an - bn) < 0.5 * max(da, db):
            f = (LA[i % na], LA[(i + 1) % na], LB[(j + 1) % nb], LB[j % nb]); i += 1; j += 1
        elif j >= nb or (i < na and an <= bn):
            f = (LA[i % na], LA[(i + 1) % na], LB[j % nb]); i += 1
        else:
            f = (LA[i % na], LB[(j + 1) % nb], LB[j % nb]); j += 1
        try:
            bm.faces.new(f)
            nq += len(f) == 4; nt += len(f) == 3
        except ValueError:
            pass
    return nq, nt


def _arcparam(pts, closed=True):
    d = [(pts[(i + 1) % len(pts)] - pts[i]).length for i in range(len(pts) if closed else len(pts) - 1)]
    tot = sum(d)
    t, acc = [], 0.0
    for x in d[:len(pts)]:
        t.append(acc / tot); acc += x
    return t[:len(pts)], tot


# QuadriFlow's cut edge at Z_W: an open chain from the front centre line around the hip to the back centre line
def _cut_chain(zp):
    ub = {v for v in bm.verts if v.is_boundary and abs(v.co.z - zp) < 1e-4 and v.co.x < 0.25}
    ch, prev = [min((v for v in ub if v.co.x < 1e-6), key=lambda v: v.co.y)], None
    while True:
        nx = [e.other_vert(ch[-1]) for e in ch[-1].link_edges
              if e.is_boundary and e.other_vert(ch[-1]) in ub and e.other_vert(ch[-1]) is not prev]
        if not nx or ch[-1].co.x < 1e-6 and len(ch) > 1:
            break
        prev = ch[-1]; ch.append(nx[0])
    assert ch[-1].co.x < 1e-6 and ch[-1].co.y > ch[0].co.y, "cut at %.1f cm: no chain front -> back centre" % (zp * 100)
    return ch


def _half_section(z, fr):
    """points on the hull's horizontal half section at height z (front centre -> +x side -> back centre) at the
    arc-length fractions fr (rays from the section's middle on the centre plane)"""
    f_ = bvh.ray_cast(Vector((0, -0.5, z)), Vector((0, 1, 0)), 1.0)[0]
    b_ = bvh.ray_cast(Vector((0, 0.5, z)), Vector((0, -1, 0)), 1.0)[0]
    o = Vector((0, (f_.y + b_.y) / 2, z))
    pts = []
    for th in np.linspace(0, math.pi, 121):
        h = bvh.ray_cast(o, Vector((math.sin(th), -math.cos(th), 0)), 0.5)[0]
        if h is not None:
            pts.append(Vector((max(h.x, 0.0), h.y, z)))
    pts[0].x = pts[-1].x = 0.0
    cum = np.concatenate([[0.0], np.cumsum([(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)])])
    cum /= cum[-1]
    out = []
    for t in fr:
        i_ = min(int(np.searchsorted(cum, t, side="right")) - 1, len(pts) - 2)
        out.append(pts[i_].lerp(pts[i_ + 1], (t - cum[i_]) / max(cum[i_ + 1] - cum[i_], 1e-9)))
    out[0].x = out[-1].x = 0.0
    return out


_wch = _cut_chain(Z_W)
_wfr, _ = _arcparam([v.co for v in _wch], closed=False)
_wfr = list(_wfr) + [1.0]
_nh = max(1, int(round((Z_W - Z_PEL) / LEG_STEP)))
_half = []
for z_ in np.linspace(Z_PEL, Z_W, _nh + 1)[:-1]:
    _half.append([bm.verts.new(p_) for p_ in _half_section(float(z_), _wfr)])
for r_ in _half:
    for v in r_:
        v[_LEG] = -1
for ra, rb in zip(_half, _half[1:] + [_wch]):
    for k in range(len(_wch) - 1):
        bm.faces.new((ra[k], ra[k + 1], rb[k + 1], rb[k]))
_chain = _half[0]
_F, _K = _chain[0], _chain[-1]
# part 2: the centre line from K down through the crotch to F (rays in the x=0 plane against the hull's contour)
_O = np.array([(_F.co.y + _K.co.y) / 2, Z_PEL])
_arc = []
for ph in np.linspace(math.pi, 0, 181)[1:-1]:
    d_ = np.array([-math.cos(ph), -math.sin(ph)])
    den = d_[0] * _AB[:, 1] - d_[1] * _AB[:, 0]
    ok = np.abs(den) > 1e-12
    q_ = _A - _O
    tt = np.where(ok, (q_[:, 0] * _AB[:, 1] - q_[:, 1] * _AB[:, 0]) / np.where(ok, den, 1), np.inf)
    uu = np.where(ok, (q_[:, 0] * d_[1] - q_[:, 1] * d_[0]) / np.where(ok, den, 1), -1)
    hit = ok & (uu >= 0) & (uu <= 1) & (tt > 1e-6)
    if hit.any():
        p2 = _O + d_ * tt[hit].min()
        _arc.append(Vector((0.0, float(p2[0]), float(p2[1]))))
_arc = [_K.co.copy()] + _arc + [_F.co.copy()]
_ta, _alen = _arcparam(_arc, closed=False)
_sp = sum((_chain[i + 1].co - _chain[i].co).length for i in range(len(_chain) - 1)) / (len(_chain) - 1)
_ns = max(2, int(round(_alen / _sp)))
_cum = np.cumsum([0.0] + [(_arc[i + 1] - _arc[i]).length for i in range(len(_arc) - 1)])
_seamv = []
for k in range(1, _ns):
    _x = _alen * k / _ns
    i_ = min(int(np.searchsorted(_cum, _x)) - 1, len(_arc) - 2)
    _w = (_x - _cum[i_]) / max(_cum[i_ + 1] - _cum[i_], 1e-9)
    _seamv.append(bm.verts.new(_arc[i_].lerp(_arc[i_ + 1], _w)))
_T = _chain + _seamv                              # closed: F .. K (pelvis cut), then down the centre line back to F
# start / direction as the tube's rings (k = 0 at the front of the leg, increasing azimuth around +z)
_L = leg_rings[-1]
_cL = sum((v.co for v in _L), Vector()) / LEG_SEGS
def _az(co, c):
    return math.atan2(co.x - c.x, -(co.y - c.y))
_P = [(v.co.x - _cL.x, v.co.y - _cL.y) for v in _T]
if sum(_P[i][0] * _P[(i + 1) % len(_P)][1] - _P[(i + 1) % len(_P)][0] * _P[i][1] for i in range(len(_P))) < 0:
    _T = _T[::-1]
_a0 = _az(_L[0].co, _cL)
_k0 = min(range(len(_T)), key=lambda i: abs(math.remainder(_az(_T[i].co, _cL) - _a0, 2 * math.pi)))
_T = _T[_k0:] + _T[:_k0]
_tT, _ = _arcparam([v.co for v in _T])
_tL, _ = _arcparam([v.co for v in _L])
# the top loop sampled at the tube ring's parameters, then rings blended between the two
_TP = [v.co.copy() for v in _T]
def _on_T(t):
    t = t % 1.0
    for i in range(len(_T)):
        t0, t1 = _tT[i], (_tT[i + 1] if i + 1 < len(_T) else 1.0)
        if t0 <= t <= t1:
            return _TP[i].lerp(_TP[(i + 1) % len(_T)], (t - t0) / max(t1 - t0, 1e-9))
    return _TP[0].copy()
_RT = [_on_T(t) for t in _tL]
_nb = max(2, int(round(sum((_RT[k] - _L[k].co).length for k in range(LEG_SEGS)) / LEG_SEGS / LEG_STEP)))
_band = []
for i in range(1, _nb):
    w = i / _nb
    P_ = [_L[k].co.lerp(_RT[k], w) for k in range(LEG_SEGS)]
    c_ = sum(P_, Vector()) / LEG_SEGS
    ring = []
    for p_ in P_:
        dv = p_ - c_
        h = bvh.ray_cast(c_, dv.normalized(), 0.3)[0] if dv.length > 1e-6 else None
        if h is None:
            h = bvh.find_nearest(p_)[0] or p_
        ring.append(bm.verts.new(Vector((max(h.x, 1e-3), h.y, h.z))))
    _band.append(ring)
_r0 = len(leg_rings)
for r_i, r_ in enumerate(_band):
    for k_i, v in enumerate(r_):
        v[_LEG] = (_r0 + r_i + 1) * 1000 + k_i
for ra, rb in zip([_L] + _band[:-1], _band):
    for k in range(LEG_SEGS):
        bm.faces.new((ra[k], ra[(k + 1) % LEG_SEGS], rb[(k + 1) % LEG_SEGS], rb[k]))
_zt = zip_param(_band[-1], _tL, _T, _tT)
leg_rings = leg_rings + _band
leg_set = {v for r_ in leg_rings for v in r_} | {v for r_ in _half for v in r_}
relax_band(set(v for r_ in leg_rings[-(_nb + 1):] for v in r_) | {v for r_ in _half for v in r_} |
           band_around(set(_wch), 1), LEG_RELAX_ITERS)
for v in leg_set:                                  # off the centre plane (the relax may snap to the mirror side)
    if not (v.is_boundary and v.co.x < 1e-6):
        v.co.x = max(v.co.x, 1e-3)
print("leg tube: %d rings x %d, %.1f -> %.1f cm (%d sections not clean); pelvis band: %d rings up to %.1f cm, top "
      "loop %d verts (%d half ring, %d down the centre line), zipper %d quads, %d tris; %d half rings x %d up to the "
      "cut at %.1f cm" % (len(leg_rings) - len(_band), LEG_SEGS, _z_lo * 100, _z_hi * 100, _lbad, len(_band),
                          Z_PEL * 100, len(_T), len(_chain), len(_seamv), _zt[0], _zt[1], len(_half), len(_wch),
                          Z_W * 100), flush=True)
print("pelvis cut: %d verts snapped onto it (within %.1f mm)" % (_ns, CUT_SNAP * _med_e * 1000), flush=True)

# crotch apex: QuadriFlow leaves a star pole with sliver faces where the leg gap closes under the bulge.
# Relax the verts around it (snapped to the hull; seam verts stay on the centre line)
zc_ = lm["crotch"] * 0.01
apex_v = [v for v in bm.verts if v.co.x < 0.06 and zc_ - 0.07 < v.co.z < zc_ + 0.03 and -0.12 < v.co.y < 0.08
          and v not in leg_set]
for _ in range(CROTCH_RELAX):
    newp = {}
    for v in apex_v:
        nb_ = [e.other_vert(v).co for e in v.link_edges]
        q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.5)
        if v.is_boundary and v.co.x == 0.0:
            newp[v] = _seam_snap(q)
        elif not v.is_boundary:
            hit = bvh.find_nearest(q)[0]
            newp[v] = hit if hit is not None else q
    for v, q in newp.items():
        v.co = q
# leg gap under a crotch with no V (female): the 5 mm voxel grid cannot hold the photo's ~5 mm pinch nor the wider
# teardrop right under the join, so the hull gap is a ~2 cm slot that QuadriFlow closes in a V. Warp the inner-thigh
# verts sideways so the front silhouette follows the photo gap (with a 5 mm half-gap floor).
if not lm.get("thigh_join"):
    _F = C.RefView(sex, "front")
    _cm = int(round(_F.col_of_u(0.0)))
    def _photo_hg(zcm):
        row = _F.mask[int(round(_F.row_of_z(zcm)))]
        if row[_cm]:
            return None
        l_, r_ = _cm, _cm
        while l_ > 0 and not row[l_]:
            l_ -= 1
        while r_ < len(row) - 1 and not row[r_]:
            r_ += 1
        return (r_ - l_ - 1) * _F.s / 2
    bm.normal_update()
    inner = [v for v in bm.verts if not (v.is_boundary and v.co.x == 0.0) and 0 < v.co.x < 0.04 and
             zc_ - 0.10 < v.co.z < zc_ + 0.015 and v.normal.x < -0.3]
    # the crotch floor (seam) sits ~3.5 cm above the first inner-thigh row, one slanted face that reads as a V:
    # stretch the inner wall up to GAP_TOP below the floor so the gap can open out right under the join
    floor_z = min((v.co.z for v in bm.verts if v.is_boundary and v.co.x == 0.0 and abs(v.co.y) < 0.06 and
                   zc_ - 0.02 < v.co.z < zc_ + 0.02), default=None)
    tops = set()
    if floor_z is not None and inner:
        inner_s = set(inner)
        top_row = [v for v in inner if any(e.other_vert(v).is_boundary and e.other_vert(v).co.x == 0.0 and
                                           abs(e.other_vert(v).co.z - floor_z) < 0.01 for e in v.link_edges)]
        if top_row:
            z_bot, z_t = zc_ - 0.10, sum(v.co.z for v in top_row) / len(top_row)
            s_ = (floor_z - GAP_TOP - z_bot) / max(z_t - z_bot, 1e-6)
            if s_ > 1:
                xm0 = min(v.co.x for v in inner)
                tops = set(top_row)
                z_new = floor_z - GAP_TOP
                def remap(z):      # piecewise linear, monotone: [z_bot, z_t] -> [z_bot, z_new], [z_t, floor] -> [z_new, floor]
                    if z <= z_t:
                        return z_bot + (z - z_bot) * (z_new - z_bot) / (z_t - z_bot)
                    return z_new + (z - z_t) * (floor_z - z_new) / max(floor_z - z_t, 1e-6)
                # every non-seam vert near the gap, weighted smoothly by its distance from the inner wall (lifting
                # only the wall sheared it against its neighbours: long facets fanning out from the apex)
                for v in bm.verts:
                    if (v.is_boundary and v.co.x == 0.0) or not (z_bot < v.co.z < floor_z) or v.co.x > xm0 + GAP_LIFT_R:
                        continue
                    if v in tops:
                        v.co.z = z_new
                        continue
                    t_ = min(max((v.co.x - xm0) / GAP_LIFT_R, 0.0), 1.0)
                    w = 1 - t_ * t_ * (3 - 2 * t_)
                    v.co.z = v.co.z + (remap(v.co.z) - v.co.z) * w
                    if v.co.x > 0.012 and w > 0:       # off the gap wall: back onto the body surface (a pure
                        hit = bvh.find_nearest(v.co)[0]    # vertical move dents the sloped front of the thigh)
                        if hit is not None:
                            v.co = hit
                print("leg gap: inner wall top row (%d verts) %.1f -> %.1f cm (floor %.1f)" %
                      (len(top_row), z_t * 100, (floor_z - GAP_TOP) * 100, floor_z * 100), flush=True)
    zcs = np.array([v.co.z for v in inner]); xcs = np.array([v.co.x for v in inner])
    moved = 0
    newx = {}
    for v in inner:
        zcm = v.co.z * 100
        if _photo_hg(zcm) is None:
            continue
        # photo gap (with the floor) averaged over +-3 cm of height: rounds the corner where the touching
        # thighs part, which the ~3 cm vertex rows would otherwise turn into a kink
        gs = [_photo_hg(zz) for zz in np.linspace(zcm - 3.0, zcm + 3.0, 13)]
        gs = [max(g_, GAP_FLOOR) for g_ in gs if g_ is not None]
        near = np.abs(zcs - v.co.z) < 0.008
        xmin = xcs[near].min()
        tgt = float(np.mean(gs)) * 0.01
        if v in tops or (floor_z is not None and v.co.z > floor_z - 0.025):   # top: widest point under the join
            tgt = max([GAP_FLOOR] + [g_ for g_ in (_photo_hg(zz) for zz in np.linspace(zcm - 1.0, zcm + 1.0, 9))
                                    if g_ is not None]) * 0.01
        w = min(max(1 - (v.co.x - xmin) / 0.03, 0.0), 1.0)
        fade = min(max((zcm - (lm["crotch"] - 10)) / 4.0, 0.0), 1.0)    # blend into the untouched thigh gap below
        newx[v] = v.co.x + (tgt - xmin) * w * fade
    for v, x in newx.items():
        moved += abs(x - v.co.x) > 1e-4
        v.co.x = max(x, 1e-4)
    print("leg gap warp: %d inner-thigh verts moved" % moved, flush=True)
# feet: QuadriFlow's faces are too coarse for the toe tip and the sole edge (cut off by 1-2 cm). Split every face
# below FOOT_SUBDIV_Z once into four (an even quad grid at twice the density) and put the new verts on the hull; the
# border faces that gain a vertex on one side are triangulated and paired back into quads where they fit
_ff = [f for f in bm.faces if all(v.co.z < FOOT_SUBDIV_Z for v in f.verts)]
if _ff:
    _res = bmesh.ops.subdivide_edges(bm, edges=list({e for f in _ff for e in f.edges}), cuts=1, use_grid_fill=True)
    _nv = {g for g in _res["geom_inner"] + _res["geom_split"] if isinstance(g, bmesh.types.BMVert)}
    for _ in range(2):                                   # place on the hull, one light relax in between
        for v in _nv:
            hit = bvh.find_nearest(v.co)[0]
            if hit is not None:
                v.co = hit
        if _ == 0:
            _np = {v: v.co.lerp(sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges), 0.3)
                   for v in _nv if not v.is_boundary}
            for v, q in _np.items():
                v.co = q
    relink_legs()
    _bf = [f for f in {f for v in _nv for f in v.link_faces} if len(f.verts) > 4]
    if _bf:
        _bt = bmesh.ops.triangulate(bm, faces=_bf)["faces"]
        bmesh.ops.join_triangles(bm, faces=_bt, angle_face_threshold=math.radians(40),
                                 angle_shape_threshold=math.radians(55))
    print("feet: %d faces split into quads, %d border faces triangulated" % (len(_ff), len(_bf)), flush=True)
    # toe tip: the toes are a thin slab (2-2.5 cm tall) and the mesh has no verts out at its tip, so snapping to the
    # nearest hull point leaves it 1-1.5 cm short. Per height band, stretch the front part of the foot forward so
    # its front reaches the hull's (found by rays along +y across the foot)
    def _hull_front(zz):
        best = None
        for xx in np.arange(0.02, 0.20, 0.0025):
            h = bvh.ray_cast(Vector((xx, -0.5, zz)), Vector((0, 1, 0)), 1.0)[0]
            if h is not None:
                best = h.y if best is None else min(best, h.y)
        return best
    _tv = [v for v in bm.verts if v.co.x > 1e-4 and v.co.z < TOE_FIT_Z and v.co.y < TOE_FIT_REF]
    if _tv:
        zb = np.arange(0.0025, TOE_FIT_Z, 0.005)
        kz = []
        for zz in zb:
            band = [v.co.y for v in _tv if abs(v.co.z - zz) < 0.004]
            hf = _hull_front(zz)
            if band and hf is not None and min(band) < TOE_FIT_REF - 0.01:
                kz.append(min(max((hf - TOE_FIT_REF) / (min(band) - TOE_FIT_REF), 1.0), 1.5))
            else:
                kz.append(1.0)
        kz = np.convolve(np.pad(kz, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        for v in _tv:
            k_ = float(np.interp(v.co.z, zb, kz))
            v.co.y = TOE_FIT_REF + (v.co.y - TOE_FIT_REF) * k_
        print("toe tip fit: %d verts, stretch %.2f-%.2f" % (len(_tv), min(kz), max(kz)), flush=True)
# ankle: zip the foot piece's top boundary to the leg tube's bottom ring
_cb_ = sum((v.co for v in leg_rings[0]), Vector()) / LEG_SEGS
_acyc = [c_ for c_ in loop_cycles([v for v in bm.verts if v.is_boundary and 1e-3 < v.co.x < 0.25
                                      and abs(v.co.z - Z_ANK) < 0.01])]
_acyc = min(_acyc, key=lambda c_: (sum((v.co for v in c_), Vector()) / len(c_) - _cb_).length)
_za = zip_closed(leg_rings[0], _acyc, _cb_)
relax_band(band_around(set(leg_rings[0]) | set(_acyc), LEG_RELAX_RINGS), LEG_RELAX_ITERS)
print("ankle zipper %d -> %d verts: %d quads, %d tris" % (LEG_SEGS, len(_acyc), _za[0], _za[1]), flush=True)
# crotch cleanup: QuadriFlow's pole at the crotch apex (and the gap warp's lift) leave long, pointed faces fanning
# out from it. Split long edges, triangulate + beautify (max-min-angle edge flips), relax along the surface, and
# rejoin the triangles into quads where they pair up well.
def _in_crotch(f):
    co = f.calc_center_median()
    # the belly/buttock faces just above the crotch floor stay as they are (only the underside goes up to zc+1.2)
    z_top = zc_ + (0.0 if abs(f.normal.y) > 0.6 else 0.012)
    return (co.x < 0.08 and zc_ - 0.09 < co.z < z_top and -0.14 < co.y < 0.14
            and not any(v in leg_set for v in f.verts))
_surf = BVHTree.FromBMesh(bm)                      # current surface (incl. the gap warp) to project onto
_med = float(np.median([e.calc_length() for e in bm.edges]))
bm.normal_update()
_nf0 = len(bm.faces)
_ngon0 = {f for f in bm.faces if len(f.verts) > 4}
# faces cutting inside the hull (the front corner of the leg slot under the crotch: the mesh had no verts near it,
# a 1-1.5 cm dent in the side profile): subdivide them and put the new verts on the hull
def _near_crotch(co):
    return co.x < 0.25 and zc_ - 0.15 < co.z < zc_ + 0.10      # pelvis + upper legs (half body)
_ndev = 0
_newv = set()
for _ in range(3):
    _far = [f for f in bm.faces if _near_crotch(f.calc_center_median()) and f.calc_center_median().x > 0.012
            and not any(v in leg_set for v in f.verts)
            and (f.calc_center_median() - bvh.find_nearest(f.calc_center_median())[0]).length > CROTCH_DEV]
    if not _far:
        break
    _ndev += len(_far)
    # (the op's result, not a before/after set difference: it can re-wrap existing verts, which then look new)
    _res = bmesh.ops.subdivide_edges(bm, edges=list({e for f in _far for e in f.edges}), cuts=1, use_grid_fill=True)
    _nvs = {g for g in _res["geom_inner"] + _res["geom_split"] if isinstance(g, bmesh.types.BMVert)}
    for v in _nvs:
        v[_NEW] = 1
    relink_legs()
    for v in _nvs:
        if v.is_boundary and v.co.x == 0.0:
            v.co = _seam_snap(v.co)
        elif v.co.x > 0.012:
            hit = bvh.find_nearest(v.co)[0]
            if hit is not None:
                v.co = hit
for _ in range(2):
    _long = list({e for f in bm.faces if _in_crotch(f) for e in f.edges
                  if e.calc_length() > CROTCH_LONG * _med and not any(v in leg_set for v in e.verts)})
    if not _long:
        break
    bmesh.ops.subdivide_edges(bm, edges=_long, cuts=1, use_grid_fill=True)
    relink_legs()
_newv = {v for v in bm.verts if v[_NEW]}
bm.normal_update()
_reg = [f for f in bm.faces if _in_crotch(f) or any(v in _newv for v in f.verts)]   # + the hull-deviation splits
_tri = bmesh.ops.triangulate(bm, faces=_reg)["faces"]
_ts = set(_tri)
_ie = [e for e in {e for f in _tri for e in f.edges}
       if not e.is_boundary and all(f in _ts for f in e.link_faces)]
_tri = [f for f in bmesh.ops.beautify_fill(bm, faces=_tri, edges=_ie)["geom"] if isinstance(f, bmesh.types.BMFace)] \
    + [f for f in _tri if f.is_valid]
_rs = {f for f in _tri if f.is_valid}
# the gap warp's inner wall (incl. verts the edge splits added on it) keeps its silhouette
_keep = {v for v in bm.verts if 0 < v.co.x < 0.012 and v.co.z < zc_} if not lm.get("thigh_join") else set()
_rv = [v for v in {v for f in _rs for v in f.verts} if all(f in _rs for f in v.link_faces) and v not in _keep]
for _ in range(CROTCH_CLEAN_RELAX):
    _np = {}
    for v in _rv:
        nb_ = [e.other_vert(v).co for e in v.link_edges]
        q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.5)
        if v.is_boundary and v.co.x == 0.0:
            _np[v] = _seam_snap(q)
        elif not v.is_boundary:
            hit = (_surf if q.x < 0.015 else bvh).find_nearest(q)[0]   # hull, except at the warped gap wall
            _np[v] = hit if hit is not None else q
    for v, q in _np.items():
        v.co = q
# neighbours whose border edge was split became 5/6-gons: triangulate them too before rejoining
_ng = [f for f in bm.faces if len(f.verts) > 4 and f not in _rs and any(v in _rv or any(g in _rs for g in v.link_faces)
                                                                       for v in f.verts)
       and not all(v in leg_set for v in f.verts)]
_rs |= set(bmesh.ops.triangulate(bm, faces=_ng)["faces"]) if _ng else set()
bmesh.ops.join_triangles(bm, faces=[f for f in _rs if f.is_valid], angle_face_threshold=math.radians(40),
                         angle_shape_threshold=math.radians(55))
# any n-gon the splits left outside the region: triangulate + rejoin
_ng = [f for f in bm.faces if len(f.verts) > 4 and f not in _ngon0]
if _ng:
    _t2 = bmesh.ops.triangulate(bm, faces=_ng)["faces"]
    bmesh.ops.join_triangles(bm, faces=_t2, angle_face_threshold=math.radians(40), angle_shape_threshold=math.radians(55))
bm.verts.layers.int.remove(_NEW)
relink_legs()
print("crotch cleanup: median edge %.1f cm, %d faces inside the hull split, faces %d -> %d" %
      (_med * 100, _ndev, _nf0, len(bm.faces)), flush=True)
vmap = {}
for v in hb.verts:
    vmap[v] = bm.verts.new(v.co)
for f in hb.faces:
    bm.faces.new([vmap[v] for v in f.verts])
head_set = set(vmap.values())
ear_flap = [vmap[v] for v in ear_verts if v.is_valid and v in vmap]   # tagged "ear" at the end (build_shared.py)
mouth_mid = [vmap[v] for v in mouth_inner if v.is_valid and v in vmap]   # tagged "mouth_slit" (build_lips.py)
nostril_v = [vmap[v] for v in (list(nose_loops[-1]) + list(nose_inner) if nose_loops else [])
             if v.is_valid and v in vmap]                       # tagged "nostril" (build_textures.py)
hb.free(); _hbm.free()
bpy.data.objects.remove(headob)
bm.edges.ensure_lookup_table()
zb = Z_HEAD - NECK_DOWN
def is_seam(e):
    return all(abs(v.co.x) < 1e-6 for v in e.verts)
neck_b = [e for e in bm.edges if e.is_boundary and not is_seam(e) and e.verts[0] not in head_set
          and all(v.co.z > zb - 0.03 for v in e.verts)]
neck_h = [e for e in bm.edges if e.is_boundary and not is_seam(e) and e.verts[0] in head_set
          and all(v.co.z < Z_HEAD + NECK_UP + 0.03 for v in e.verts)]


def neck_yc(z):
    f_ = bvh.ray_cast(Vector((0, -0.5, z)), Vector((0, 1, 0)))[0]
    b_ = bvh.ray_cast(Vector((0, 0.5, z)), Vector((0, -1, 0)))[0]
    return (f_.y + b_.y) / 2


def theta(v, yc):
    return math.atan2(v.co.x, -(v.co.y - yc))


def chain(edges):
    """the verts of a set of boundary edges forming one open polyline, from the front (x = 0, -y) to the back"""
    vs = {v for e in edges for v in e.verts}
    yc = neck_yc(sum(v.co.z for v in vs) / len(vs))
    return sorted(vs, key=lambda v: theta(v, yc))


def zip_open(LA, LB, yc):
    """quad strip between two open polylines front -> back (by angle around the neck): a quad where both advance
    together, a triangle where one has an extra vert. Returns (quads, tris)."""
    ta, tb = [theta(v, yc) for v in LA], [theta(v, yc) for v in LB]
    i = j = 0
    nq = nt = 0
    while i < len(LA) - 1 or j < len(LB) - 1:
        an = ta[i + 1] if i < len(LA) - 1 else math.inf
        bn = tb[j + 1] if j < len(LB) - 1 else math.inf
        da = an - ta[i] if i < len(LA) - 1 else 0.0
        db = bn - tb[j] if j < len(LB) - 1 else 0.0
        if i < len(LA) - 1 and j < len(LB) - 1 and abs(an - bn) < 0.5 * max(da, db):
            f = (LA[i], LA[i + 1], LB[j + 1], LB[j]); i += 1; j += 1
        elif an <= bn:
            f = (LA[i], LA[i + 1], LB[j]); i += 1
        else:
            f = (LA[i], LB[j + 1], LB[j]); j += 1
        bm.faces.new(f)
        nq += len(f) == 4; nt += len(f) == 3
    return nq, nt


neck_rings = []
for z_ in np.linspace(zb, Z_HEAD + NECK_UP, NECK_RINGS + 2)[1:-1]:
    yc = neck_yc(z_)
    ring = []
    for k in range(NECK_SEGS + 1):
        t_ = math.pi * k / NECK_SEGS
        h = bvh.ray_cast(Vector((0, yc, z_)), Vector((math.sin(t_), -math.cos(t_), 0)), 0.2)[0]
        if k in (0, NECK_SEGS):
            h = Vector((0.0, h.y, z_))
        ring.append(bm.verts.new(h))
    neck_rings.append(ring)
for ra, rb in zip(neck_rings[:-1], neck_rings[1:]):
    for k in range(NECK_SEGS):
        bm.faces.new((ra[k], ra[k + 1], rb[k + 1], rb[k]))
_nb, _nh = chain(neck_b), chain(neck_h)
_z1 = zip_open(_nb, neck_rings[0], neck_yc(zb))
_z2 = zip_open(neck_rings[-1], _nh, neck_yc(Z_HEAD + NECK_UP))
print("neck band: %d half rings x %d edges; body %d -> ring: %d quads, %d tris; ring -> head %d: %d quads, %d tris" %
      (NECK_RINGS, NECK_SEGS, len(_nb), _z1[0], _z1[1], len(_nh), _z2[0], _z2[1]), flush=True)

# ---- 3. remove the arm stump beyond (wrist plane - margin)
d2 = lm["arm_dir"]
d = Vector((d2[0], 0, d2[1]))           # up the arm (toward shoulder), +X side
wrist = Vector((lm["wrist"][0], lm["arm_y"], lm["wrist"][1])) * 0.01
# the hand cage includes a forearm stub (FOREARM hand lengths below the wrist crease): cut the arm above it
MARGIN = hand_build.FOREARM * lm["hand_len"] * 0.01 + 0.012
ARM_TOP = 0.70          # rings perpendicular to the arm up to here (fraction of wrist->shoulder)
ARM_TOP_MAX = 0.95      # tube may grow up to here while the arm section stays clean
NOSE_DEBUG_ARM = bool(os.environ.get('ARM_DEBUG'))
J_LIFT = 0.01           # m, shoulder joint lifted this far above the slit top
STAR_MIN = 9            # verts with this many edges or more: the triangles around them paired into quads
SLIVER_MIN = 10.0       # degrees: triangles with a smaller angle have their shortest edge collapsed
ZIP_ARC = 0.5           # the cap -> hole zipper's parameter: this much arc length along the loops, the rest azimuth
JOIN_RINGS = 3           # edge rings either side of the cap/body join that are relaxed
JOIN_ITERS = 12          # relax iterations (each snapped back onto the hull)
PIT_SLIT = 0.02         # m, arm/torso slit width cut in the hull (build_hull PIT_SLIT), closed to PIT_CONTACT here
PIT_EDGE_FADE = 0.018   # m, the contact move fades out over this distance across the slit's front/back edges
PIT_VAULT_SHARP = 0.8     # armpit vault front: verts whose face normals stray this far from their mean are smoothed
PIT_VAULT_SMOOTH = 4      # smoothing passes there
PIT_END_SMOOTH = 4       # smoothing passes for the arm verts along the slit's front/back ends
PIT_CONTACT = 0.002     # m, arm and torso surfaces in the slit end up this far from the separation line
PIT_SINK = 0.002        # free relax in the armpit untangle may sink at most this far below the hull (m)
ARMPIT_KEEP = 0.05      # cap stays this far from the armpit point (m); 3-4 cm still left folds on the male
CAP_PHI_MAX = float(os.environ.get('CAP_PHI_MAX', '145.0'))     # shoulder cap may extend up to this polar angle from the down-arm direction (deg)
hands["wrist_t"] = lm.get("wrist_w_front", 0.2 * lm["hand_len"]) / lm["hand_len"]
# ---- 3b. procedural arm tube. QuadriFlow lays only ~6 verts around the arms and lets them spiral (female twist
# ~18 deg). The arm is rebuilt from the hand up as a tube: ARM_SEGS verts around, rings perpendicular to the arm axis,
# each sampled from the smooth hull. The tube grows up the arm while the perpendicular section is still one clean
# arm section (stops just below the armpit, where the plane starts to catch the torso). A tilted-ring version that
# continued over the deltoid was tried: near the armpit one ring plane holds both arm and torso, so it is not used.
# Ring directions use a fixed frame (W = forward) so the tube never twists.
ARM_SEGS = 14
ARM_STEP = 0.022
Wa = Vector((0, -1, 0))
def vdir(N):                                    # second in-plane axis (dorsal/outward), consistent with the hand
    return Wa.cross(-N).normalized()
_AS = np.array(lm.get("arm_side", [[0.0, lm["arm_y"], lm["arm_y"]]]))
def arm_c(z):
    # arm centre y (m) at height z (m), from the side photo (build_hull arm_side); the arm sits further back
    # toward the shoulder than at the wrist
    return float(np.interp(z * 100, _AS[:, 0], (_AS[:, 1] + _AS[:, 2]) / 2)) * 0.01
sh_pt = Vector((lm["shoulder"][0], lm.get("shoulder_y", lm["arm_y"]), lm["shoulder"][1])) * 0.01
L_arm = (sh_pt - wrist).dot(d)
def section(c, N, rmax=0.08):
    """ARM_SEGS hull points around c in the plane with normal N (re-centred twice). Returns (pts, centre, ok)."""
    c = Vector((c.x, arm_c(c.z), c.z))         # start from the arm's own depth centre at this height
    u, w = Wa, vdir(N)
    ok = True
    for _ in range(2):
        q = []
        for k in range(32):
            a_ = 2 * math.pi * k / 32
            hit = bvh.ray_cast(c, u * math.cos(a_) + w * math.sin(a_), rmax)[0]
            if hit is not None:
                q.append(((hit - c).dot(u), (hit - c).dot(w)))
        if len(q) < 32:
            ok = False
        if len(q) < 16:
            break
        cu = (max(x for x, _ in q) + min(x for x, _ in q)) / 2
        cv = (max(y for _, y in q) + min(y for _, y in q)) / 2
        c = c + u * cu + w * cv
    pts, rad = [], []
    for k in range(ARM_SEGS):
        a_ = 2 * math.pi * (k + 0.5) / ARM_SEGS
        dv = u * math.cos(a_) + w * math.sin(a_)
        hit = bvh.ray_cast(c, dv, rmax)[0]
        if hit is None:
            ok = False
            hit = c + dv * 0.03
        pts.append(hit); rad.append((hit - c).length)
    if max(rad) > 1.9 * min(rad):            # section is no longer one round arm (torso/armpit in the plane)
        ok = False
    return pts, c, ok
# tube top: walk up the arm while the perpendicular section is still a single clean arm section
S_TOP = ARM_TOP * L_arm
s_try = S_TOP
while s_try + 0.01 < ARM_TOP_MAX * L_arm:
    if not section(wrist + d * (s_try + 0.01), d)[2]:
        break
    s_try += 0.01
S_TOP = max(S_TOP, s_try - 0.015)              # one step of margin below the first bad section
# torso half-width per height from the front photo (below the armpit the arm and torso are separate there)
_F = C.RefView(sex, "front")
_c0 = int(round(_F.col_of_u(0.0)))
_xt = {}
_PZ = np.array([p_[0] for p_ in lm.get("pit_line", [])])
_PU = np.array([p_[1] for p_ in lm.get("pit_line", [])])
PIT_TOP = lm.get("pit_top", lm["armpit"])
def x_sep(z):
    # arm/torso separation line (m), from the hull's pit_line: the photo gap, then the contact crease
    return float(np.interp(z * 100, _PZ, _PU)) * 0.01
def slit_hy(z):
    # slit half depth (m) at height z: full below the armpit row, tapering to 0 at PIT_TOP (as cut in the hull)
    t_ = (z * 100 - lm["armpit"]) / max(PIT_TOP - lm["armpit"], 1e-6)
    return lm.get("pit_hy", 5.0) * math.sqrt(max(0.0, 1 - max(t_, 0.0) ** 2)) * 0.01 if t_ < 1 else 0.0
def x_torso(z):
    zc = int(round(z * 100))
    if zc not in _xt:
        if zc >= PIT_TOP:
            _xt[zc] = 0.0
        elif len(_PZ) and zc >= lm["armpit"]:      # arm lies against the chest: torso wall at the slit
            _xt[zc] = x_sep(zc * 0.01) - PIT_SLIT / 2
        else:
            r = int(round(_F.row_of_z(zc)))
            run = next(((a_, b_) for a_, b_ in C.runs_1d(_F.mask[r]) if a_ <= _c0 < b_), None)
            _xt[zc] = _F.u_of_col(run[1] - 1) * 0.01 if run else 0.0
    return _xt[zc]
u_, w_ = Wa, vdir(d)
# --- tube rings (perpendicular to the arm) from the hand stub up to S_TOP
n_r = max(3, int(round((S_TOP - MARGIN) / ARM_STEP)))
ring_pts = [section(wrist + d * (MARGIN + (S_TOP - MARGIN) * i / n_r), d)[0] for i in range(n_r + 1)]
# --- shoulder cap: rings sampled by rays from the shoulder joint J (the shoulder is star-shaped about J, unlike
# about a ring centre near the armpit). Polar angle phi from the down-arm direction, azimuth = the tube's own.
J = sh_pt.copy()
# the cap rays need J clear of the armpit slit, which reaches up to about the estimated joint height beside it
# (rays from inside / next to the slit hit its walls at once). Lift J just above the slit top if needed.
# (walking J away from the nearest surface instead left a flat shelf on top of the male cap)
if len(_PZ) and J.z < PIT_TOP * 0.01 + J_LIFT:
    J.z = PIT_TOP * 0.01 + J_LIFT
print("shoulder joint: moved %.1f cm to %.1f cm clearance" % ((J - sh_pt).length * 100,
      (J - bvh.find_nearest(J)[0]).length * 100), flush=True)
def sph_dir(phi, th):
    return (-d) * math.cos(phi) + (u_ * math.cos(th) + w_ * math.sin(th)) * math.sin(phi)
def sph_of(p_):
    q = p_ - J
    return math.atan2(q.cross(-d).length, q.dot(-d)), math.atan2(q.dot(w_), q.dot(u_)), q.length
top = [sph_of(p_) for p_ in ring_pts[-1]]
# armpit point: torso edge just below the armpit, at the arm's depth. The cap stops ARMPIT_KEEP short of it so the
# join does not crowd into the tight armpit hollow (folded slivers there on the male).
x_ap = x_sep(PIT_TOP * 0.01) if len(_PZ) else x_torso(lm["armpit"] * 0.01 - 0.01)
A_pit = Vector((x_ap, arm_c(PIT_TOP * 0.01), PIT_TOP * 0.01))
phi_max = []
for phi0, th, r0 in top:
    phi, prev, last = phi0, r0, phi0
    why = "max"
    while phi < math.radians(CAP_PHI_MAX):
        phi += math.radians(2.0)
        hit = bvh.ray_cast(J, sph_dir(phi, th), 0.3)[0]
        if hit is None:
            why = "miss"; break
        dist = (hit - J).length
        if dist > 1.35 * prev:                                   # jumped onto the chest/back: cap ends
            why = "jump"; break
        # torso side wall: below the armpit row everywhere; above it only inside the slit's depth (the back of the
        # shoulder is not torso wall: stopping there left a ledge at the back of the cap)
        in_wall = hit.z * 100 < lm["armpit"] or (hit.z < PIT_TOP * 0.01 and
                                                  abs(hit.y - arm_c(hit.z)) < slit_hy(hit.z) + 0.01)
        if in_wall and hit.x < x_torso(hit.z) + 0.012:
            why = "torso"; break
        if hit.x < J.x * 0.55:                                   # heading over the trapezius toward the neck
            why = "neck"; break
        if ((hit - A_pit).length < ARMPIT_KEEP                   # keep clear of the armpit hollow (only the
                and abs(hit.y - arm_c(hit.z)) < slit_hy(min(hit.z, PIT_TOP * 0.01 - 0.01)) + 0.02):  # pit side)
            why = "pit"; break
        prev, last = dist, phi
    if NOSE_DEBUG_ARM:
        print("  CAPCOL th %4.0f phi0 %4.0f stop %4.0f (%s) r0 %.1f" % (math.degrees(th), math.degrees(phi0),
              math.degrees(last), why, r0 * 100), flush=True)
    phi_max.append(max(phi0 + math.radians(6), last - math.radians(3)))
pm = np.array(phi_max)
for _ in range(2):                                               # smooth the cap outline around the arm
    pm = (np.roll(pm, 1) + 2 * pm + np.roll(pm, -1)) / 4
arc = np.mean([(pm[k] - top[k][0]) * top[k][2] for k in range(ARM_SEGS)])
n_cap_miss = 0
K = max(2, int(round(arc / ARM_STEP)))
for j in range(1, K + 1):
    pts = []
    for k, (phi0, th, r0) in enumerate(top):
        phi = phi0 + (pm[k] - phi0) * j / K
        hit = bvh.ray_cast(J, sph_dir(phi, th), 0.3)[0]
        if hit is None:
            n_cap_miss += 1
        pts.append(hit if hit is not None else J + sph_dir(phi, th) * r0)
    ring_pts.append(pts)
if NOSE_DEBUG_ARM:
    k_out = int(np.argmin([abs(math.atan2(math.sin(t[1] - math.pi / 2), math.cos(t[1] - math.pi / 2))) for t in top]))
    for jj, pts in enumerate(ring_pts):
        p_ = pts[k_out]; q = p_ - wrist; sv = q.dot(d)
        print("  COL ring %2d s/L=%.3f r=%.2f cm" % (jj, sv / L_arm, (q - d * sv).length * 100), flush=True)
# even out the vertex spacing along each column across the tube->cap handover: cap rings are spaced by angle from
# the shoulder joint, so on the outer deltoid (furthest from J) the first cap step was ~2x the tube step and one
# long face bridged the dip where the deltoid starts (bump/kink in the front view). Columns are resampled at equal
# arc length along the hull between the ring two below the tube top and the last cap ring (both kept).
j0, j1 = max(0, n_r - 2), len(ring_pts) - 1
tube_step = (S_TOP - MARGIN) / n_r
for k in range(ARM_SEGS):
    # long first cap step (outer deltoid): resample from two tube rings below; short columns (armpit side):
    # resample only the cap part so its tiny, jittery steps become even (the tube rings there stay put)
    ja = j0 if (ring_pts[n_r + 1][k] - ring_pts[n_r][k]).length >= 1.3 * tube_step else n_r
    # very short columns (armpit side: the cap spans only a few degrees there) bunch the cap rings into ~5 mm steps
    # that fold across the armpit apex (crease under the arm): start lower on the tube until steps are >= 0.7 tube step
    def _len(a0):
        return sum((ring_pts[jj + 1][k] - ring_pts[jj][k]).length for jj in range(a0, j1))
    while ja > 1 and _len(ja) < 0.7 * tube_step * (j1 - ja):
        ja -= 1
    path = []
    for jj in range(ja, j1):
        a_, b_ = ring_pts[jj][k], ring_pts[jj + 1][k]
        for t_ in range(8):
            q = a_.lerp(b_, t_ / 8)
            hit = bvh.find_nearest(q)[0]
            path.append(hit if hit is not None else q)
    path.append(ring_pts[j1][k])
    cum = [0.0]
    for pa, pb in zip(path[:-1], path[1:]):
        cum.append(cum[-1] + (pb - pa).length)
    tot = cum[-1]
    for jj in range(ja + 1, j1):
        target = tot * (jj - ja) / (j1 - ja)
        i_ = max(0, min(len(cum) - 2, int(np.searchsorted(cum, target)) - 1))
        f_ = (target - cum[i_]) / max(cum[i_ + 1] - cum[i_], 1e-9)
        q = path[i_].lerp(path[i_ + 1], f_)
        hit = bvh.find_nearest(q)[0]
        ring_pts[jj][k] = hit if hit is not None else q
TH = np.array([t[1] for t in top]); o_ = np.argsort(TH)
THs = np.concatenate([TH[o_] - 2 * np.pi, TH[o_], TH[o_] + 2 * np.pi]); PMs = np.concatenate([pm[o_]] * 3)
def phi_lim(th):
    return float(np.interp(th, THs, PMs))
# --- remove the body's arm + deltoid faces (everything the tube and cap replace)
def replaced(co):
    q = co - wrist; s_ = q.dot(d)
    qa = q - Vector((0.0, arm_c(co.z) - wrist.y, 0.0))     # radial distance from the arm's own centre line
    if s_ < S_TOP and (qa - d * s_).length < 0.08 and co.x > x_torso(co.z) + 0.004:
        return True
    phi, th, r_ = sph_of(co)
    return r_ < 0.3 and s_ >= S_TOP - 0.01 and phi < phi_lim(th) and co.x > x_torso(co.z) + 0.004
kill = [f for f in bm.faces if replaced(f.calc_center_median()) and f.calc_center_median().x > 1e-3]
bmesh.ops.delete(bm, geom=kill, context="FACES")
rings = [[bm.verts.new(p_) for p_ in pts] for pts in ring_pts]
for ra, rb in zip(rings[:-1], rings[1:]):
    for k in range(ARM_SEGS):
        bm.faces.new((ra[k], ra[(k + 1) % ARM_SEGS], rb[(k + 1) % ARM_SEGS], rb[k]))
def boundary_cycles(verts):
    """closed loops formed by open (boundary) edges among verts"""
    vs = set(verts)
    adj = {v: [e.other_vert(v) for e in v.link_edges if e.is_boundary and e.other_vert(v) in vs] for v in vs}
    seen, cycles = set(), []
    for v0 in vs:
        if v0 in seen or len(adj[v0]) != 2:
            continue
        cyc, prev, cur = [v0], None, v0
        seen.add(v0)
        while True:
            nxt = [w for w in adj[cur] if w is not prev]
            if not nxt:
                break
            nx = nxt[0]
            if nx is v0:
                cycles.append(cyc); break
            if nx in seen or len(adj[nx]) != 2:
                break
            cyc.append(nx); seen.add(nx); prev, cur = cur, nx
    return cycles
ring_set = {v for r_ in rings for v in r_}
hole_v = [v for v in bm.verts if v.is_boundary and v.co.x > 1e-4 and v not in ring_set]
cyc_all = boundary_cycles(hole_v)
print("shoulder hole cycles:", [len(c_) for c_ in cyc_all], "cap ray misses", n_cap_miss, flush=True)
top_loop = max(cyc_all, key=len)
# --- zipper the cap's last ring to the hole, both ordered by azimuth around the arm axis through J
def az(v):
    q = v.co - J
    return math.atan2(q.dot(w_), q.dot(u_))
def ordered(seq):
    seq = list(seq)
    P_ = [((v.co - J).dot(u_), (v.co - J).dot(w_)) for v in seq]
    area = sum(P_[i][0] * P_[(i + 1) % len(P_)][1] - P_[(i + 1) % len(P_)][0] * P_[i][1] for i in range(len(P_)))
    if area < 0:
        seq = seq[::-1]
    k0 = min(range(len(seq)), key=lambda i: abs(az(seq[i])))
    return seq[k0:] + seq[:k0]
def unwrap(seq):
    out, prev = [], None
    for v in seq:
        a_ = az(v)
        if prev is not None:
            while a_ < prev - math.pi:
                a_ += 2 * math.pi
            while a_ > prev + math.pi:
                a_ -= 2 * math.pi
        out.append(a_); prev = a_
    return out
LA, LB = ordered(rings[-1]), ordered(top_loop)
AA, AB = unwrap(LA), unwrap(LB)
AB = [x + 2 * math.pi * round((AA[0] - AB[0]) / (2 * math.pi)) for x in AB]
# by azimuth alone, the hole's long run down the armpit slit (many verts in a narrow azimuth) fanned into one cap
# vert (stars of 12-14 edges joined by long slivers): blend in the arc length along each loop (ZIP_ARC)
def arcpar(seq, a0):
    d_ = [0.0] + [(seq[k + 1].co - seq[k].co).length for k in range(len(seq) - 1)]
    c_ = np.cumsum(d_)
    tot = c_[-1] + (seq[0].co - seq[-1].co).length
    return [a0 + 2 * math.pi * x / tot for x in c_]
AA = [(1 - ZIP_ARC) * a + ZIP_ARC * b for a, b in zip(AA, arcpar(LA, AA[0]))]
AB = [(1 - ZIP_ARC) * a + ZIP_ARC * b for a, b in zip(AB, arcpar(LB, AB[0]))]
na, nb = len(LA), len(LB)
i = j = 0
nfaces = 0
while i < na or j < nb:
    ai_next = AA[(i + 1) % na] + (2 * math.pi if i + 1 >= na else 0)
    bj_next = AB[(j + 1) % nb] + (2 * math.pi if j + 1 >= nb else 0)
    if j >= nb or (i < na and ai_next <= bj_next):
        f = (LA[i % na], LA[(i + 1) % na], LB[j % nb]); i += 1
    else:
        f = (LA[i % na], LB[(j + 1) % nb], LB[j % nb]); j += 1
    try:
        bm.faces.new(f); nfaces += 1
    except ValueError:
        pass
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
arm_stub_guard = set(rings[0])   # the wrist ring must stay where the hand joins
# --- blend the join: a few edge rings either side of it relax and snap onto the hull
seam = set(LA) | set(LB)
band, frontier = set(seam), set(seam)
for _ in range(JOIN_RINGS):
    nxt = {e.other_vert(v) for v in frontier for e in v.link_edges} - band
    band |= nxt; frontier = nxt
band_v = [v for v in band if not v.is_boundary]
for _ in range(JOIN_ITERS):
    newp = {}
    for v in band_v:
        nb_ = [e.other_vert(v).co for e in v.link_edges]
        q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.5)
        hit = bvh.find_nearest(q)[0]
        newp[v] = hit if hit is not None else q
    for v, q in newp.items():
        v.co = q
# untangle: faces near the join that point into the body (folded zipper slivers) get their verts relaxed.
# Not inside the arm/torso slit: there the nearest hull surface is often the opposite wall and the vault over the
# slit top is a deliberate U-turn (it closes to a contact crease below).
def in_slit(co):
    return (len(_PZ) and _PZ[0] * 0.01 <= co.z <= PIT_TOP * 0.01 + 0.012
            and abs(co.x - x_sep(min(co.z, PIT_TOP * 0.01))) < PIT_SLIT / 2 + 0.008
            and (co.z * 100 < lm["armpit"] or abs(co.y - arm_c(co.z)) < slit_hy(co.z) + 0.015))
zone = {v for v in band if not in_slit(v.co)}
zone |= {e.other_vert(v) for v in zone for e in v.link_edges if not in_slit(e.other_vert(v).co)}
def folded():
    out = []
    for f in {f for v in zone for f in v.link_faces if not in_slit(f.calc_center_median())}:
        f.normal_update()
        loc, n_, _i, _d = bvh.find_nearest(f.calc_center_median())
        if n_ is not None and (f.normal.dot(n_) < 0.2 or f.calc_area() < 1e-7):
            out.append(f)
    for e in {e for v in zone for e in v.link_edges}:   # sharp creases (slivers folding > ~55 deg)
        if in_slit((e.verts[0].co + e.verts[1].co) / 2):
            continue
        if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < 0.55:
            out.extend(e.link_faces)
    return list(set(out))
n_fold0 = len(folded())
for it in range(65):
    bad = folded()
    if not bad:
        break
    mv = {v for f in bad for v in f.verts}
    if it < 50:
        mv |= {e.other_vert(v) for v in list(mv) for e in v.link_edges}  # one ring of neighbours while snapping
    mv = {v for v in mv if not v.is_boundary and v not in arm_stub_guard and not in_slit(v.co)}
    for v in mv:
        nb_ = [e.other_vert(v).co for e in v.link_edges]
        q = v.co.lerp(sum(nb_, Vector()) / len(nb_), 0.6 if it < 50 else 0.3)
        hit, hn, _i, _d = bvh.find_nearest(q)
        if hit is not None:
            if it < 50:                                   # first snap to the hull, then free relax (tight armpit)
                q = hit
            elif (q - hit).dot(hn) < -PIT_SINK:           # free relax must not dent the armpit into the body
                q = hit - hn * PIT_SINK
        v.co = q
# remaining creases come from how the zipper triangles connect: flip the shared edge of two triangles when
# that makes them fold less
def dihedral(e):
    f1, f2 = e.link_faces
    f1.normal_update(); f2.normal_update()
    return f1.normal.dot(f2.normal)
n_flip = 0
for _ in range(3):
    for e in list({e for v in zone for e in v.link_edges}):
        if not e.is_valid or len(e.link_faces) != 2 or any(len(f.verts) != 3 for f in e.link_faces):
            continue
        before = dihedral(e)
        if before > 0.55:
            continue
        r = bmesh.ops.rotate_edges(bm, edges=[e], use_ccw=False)
        ne = r["edges"][0] if r["edges"] else None
        if ne is None or len(ne.link_faces) != 2:
            continue
        if dihedral(ne) <= before:                       # not better: flip back
            bmesh.ops.rotate_edges(bm, edges=[ne], use_ccw=True)
        else:
            n_flip += 1
print("shoulder join folds: %d -> %d (%d edge flips)" % (n_fold0, len(folded()), n_flip), flush=True)
if NOSE_DEBUG_ARM:
    ring_of = {v: k for k, r_ in enumerate(rings) for v in r_}
    hole_s = set(top_loop)
    for f in folded():
        tags = ["R%d" % ring_of[v] if v in ring_of else ("H" if v in hole_s else ("b" if v in band else "-")) for v in f.verts]
        c = f.calc_center_median()
        print("  FOLD", tags, tuple(round(x * 100, 1) for x in c), flush=True)
# arm against the chest: close the slit to contact. Above the open photo gap (pit_contact) the arm's inner wall
# and the torso wall move onto the separation line, PIT_CONTACT either side: separate surfaces that touch, which
# open into a normal armpit when the arm is raised. Eased in over 2 cm from the gap top.
n_ct = 0
if len(_PZ):
    z_ct = lm.get("pit_contact", lm["armpit"]) * 0.01
    bm.normal_update()
    for v in bm.verts:
        if not (z_ct - 0.02 < v.co.z <= PIT_TOP * 0.01 + 0.004) or v.co.x <= 1e-4:
            continue
        xs_ = x_sep(min(v.co.z, PIT_TOP * 0.01))
        if abs(v.co.x - xs_) > PIT_SLIT / 2 + 0.004:
            continue
        # inside the slit's depth (tapering like the cut) fully; across its front/back edges the move fades out
        # over PIT_EDGE_FADE (a hard cut-off left a 1 cm step between the moved wall and the body surface next to
        # the edge: folded triangles there).
        hy_s, dy = slit_hy(v.co.z), abs(v.co.y - arm_c(v.co.z))
        if dy > hy_s + PIT_EDGE_FADE - 0.003:
            continue
        ty = min(max((hy_s + PIT_EDGE_FADE - 0.003 - dy) / PIT_EDGE_FADE, 0.0), 1.0)
        w = min(max((v.co.z - (z_ct - 0.02)) / 0.02, 0.0), 1.0) * ty * ty * (3 - 2 * ty)
        # arm or torso side by the vert's normal (torso wall faces +x, the arm's inner wall -x); by position only
        # where it is ambiguous (a torso wall vert bulging past the line was moved to the arm side: crossing faces)
        if dy > hy_s - 0.003 and abs(v.normal.x) < 0.6:
            continue        # fade band: only wall-like verts (the arm's front/back surface there dented the arm)
        side = 1 if v.normal.x < -0.3 else (-1 if v.normal.x > 0.3 else (1 if v.co.x > xs_ else -1))
        tgt = xs_ + side * PIT_CONTACT
        v.co.x += (tgt - v.co.x) * w
        n_ct += 1
# the hull's slit has square front/back ends: arm-ring rays either side of an end hit the slit wall or the full
# arm just past it, a kink (dip) on the front/back of the upper arm next to the armpit. Smooth the arm verts along
# the slit ends (no hull snap: the hull holds the corner).
n_es = 0
if len(_PZ):
    z_ct = lm.get("pit_contact", lm["armpit"]) * 0.01
    _ring_v = {v for r_ in rings for v in r_}
    def _end_zone(co):
        if not (z_ct - 0.02 < co.z <= PIT_TOP * 0.01 + 0.01):
            return False
        if abs(co.x - x_sep(min(co.z, PIT_TOP * 0.01))) > 0.03:
            return False
        dy = abs(co.y - arm_c(co.z)) - slit_hy(co.z)
        return -0.015 < dy < 0.02
    _es = [v for v in _ring_v if v.is_valid and _end_zone(v.co)]
    for _ in range(PIT_END_SMOOTH):
        _np = {v: v.co.lerp(sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges), 0.5)
               for v in _es}
        for v, q in _np.items():
            v.co = q
    n_es = len(_es)
# the armpit vault and the slit's front/back ends can fold into sharp notches / bumps (V notch at the front of
# the vault, bumps on the arm behind the armpit): find the sharp verts there (face normals far from their mean) and smooth them with one ring of neighbours;
# verts off the contact walls go back onto the hull
n_vs = 0
if len(_PZ):
    bm.normal_update()
    def _vault_front(co):           # the vault and the slit's front/back ends, down to below the contact
        z_lo = min(PIT_TOP * 0.01 - 0.06, lm.get("pit_contact", lm["armpit"]) * 0.01 - 0.03)
        return (z_lo < co.z < PIT_TOP * 0.01 + 0.01 and co.x > 1e-4
                and abs(co.x - x_sep(min(co.z, PIT_TOP * 0.01))) < 0.04)
    def _sharp(v):
        fn = [f.normal for f in v.link_faces]
        if not fn:
            return False
        avg = sum(fn, Vector())
        return avg.length > 1e-9 and min(n.dot(avg.normalized()) for n in fn) < PIT_VAULT_SHARP
    _sv = {v for v in bm.verts if not v.is_boundary and _vault_front(v.co) and _sharp(v)}
    _vs = [v for v in _sv | {e.other_vert(v) for v in _sv for e in v.link_edges} if not v.is_boundary]
    for _ in range(PIT_VAULT_SMOOTH):
        _np = {}
        for v in _vs:
            q = v.co.lerp(sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges), 0.5)
            if abs(q.x - x_sep(min(q.z, PIT_TOP * 0.01))) > 0.012:
                hit = bvh.find_nearest(q)[0]
                q = hit if hit is not None else q
            _np[v] = q
        for v, q in _np.items():
            v.co = q
    n_vs = len(_vs)
    print("armpit vault front: %d sharp verts, %d smoothed" % (len(_sv), n_vs), flush=True)
# the zipper leaves long thin triangles where it runs down the front/back edges of the slit: flip their shared
# edges toward better shapes (no new connections: only diagonals between triangles that already touch) and
# pair them back into quads
_zt = [f for f in bm.faces if len(_PZ) and len(f.verts) == 3 and f.calc_center_median().x > 1e-4
       and (lm["armpit"] - 3) * 0.01 < f.calc_center_median().z < PIT_TOP * 0.01 + 0.03
       and abs(f.calc_center_median().x - x_sep(min(f.calc_center_median().z, PIT_TOP * 0.01))) < 0.03]
_zs = set(_zt)
_ze = [e for e in {e for f in _zt for e in f.edges} if len(e.link_faces) == 2 and all(f in _zs for f in e.link_faces)]
if _ze:
    _zt = ([f for f in bmesh.ops.beautify_fill(bm, faces=_zt, edges=_ze)["geom"] if isinstance(f, bmesh.types.BMFace)]
           + [f for f in _zt if f.is_valid])
    bmesh.ops.join_triangles(bm, faces=[f for f in set(_zt) if f.is_valid], angle_face_threshold=math.radians(30),
                             angle_shape_threshold=math.radians(45))
# contact walls only 2 x PIT_CONTACT apart can still cross where their triangulations differ: nudge the verts of
# crossing faces in the slit apart (arm side +x, torso side -x), 1 mm a step
n_sep = 0
if len(_PZ):
    for _ in range(6):
        def _sep_zone(co):          # around the contact line, incl. the slit's front/back ends
            return (_PZ[0] * 0.01 <= co.z <= PIT_TOP * 0.01 + 0.02 and co.x > 1e-4
                    and abs(co.x - x_sep(min(co.z, PIT_TOP * 0.01))) < 0.05)
        bm.faces.ensure_lookup_table()
        _t = BVHTree.FromBMesh(bm)
        _bad = set()
        for _i, _j in _t.overlap(_t):
            fi, fj = bm.faces[_i], bm.faces[_j]
            near = _sep_zone(fi.calc_center_median()) or _sep_zone(fj.calc_center_median())
            if _i < _j and near and not (set(fi.verts) & set(fj.verts)):
                _bad |= set(fi.verts) | set(fj.verts)
        if not _bad:
            break
        # unfold (smooth toward the neighbours: folds on one side of the slit, e.g. where the torso wall turns
        # round the slit's end) and nudge apart across the contact line
        _np = {v: v.co.lerp(sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges), 0.5)
               for v in _bad if not v.is_boundary}
        for v, q in _np.items():
            xs_ = x_sep(min(q.z, PIT_TOP * 0.01))
            q.x += 0.001 if q.x > xs_ else -0.001
            v.co = q
        n_sep += len(_bad)
    print("armpit contact separation: %d vert moves" % n_sep, flush=True)
print("armpit contact: %d slit verts moved onto the arm/torso line (z %.1f-%.1f), %d arm verts smoothed at the "
      "slit ends, %d zipper triangles beautified" % (n_ct, lm.get("pit_contact", lm["armpit"]), PIT_TOP, n_es, len(_zs)),
      flush=True)
print("arm tube: %d tube + %d cap rings x %d, tube top %.2f, cap phi %.0f-%.0f deg, hole %d verts, join %d faces" %
      (n_r + 1, K, ARM_SEGS, S_TOP / L_arm, math.degrees(pm.min()), math.degrees(pm.max()), len(top_loop), nfaces), flush=True)
arm_loop_verts = set(rings[0])


# ---- 4. hand (left hand on +X), subdivided cage
hbm, wrist_loop = hand_build.build_hand(hands, lm["hand_len"], sex)
hme = bpy.data.meshes.new("hand"); hbm.to_mesh(hme); hbm.free()
hob = bpy.data.objects.new("hand", hme); bpy.context.scene.collection.objects.link(hob)
m = hob.modifiers.new("sub", "SUBSURF"); m.levels = 1; m.render_levels = 1
apply_mods(hob)
# the shaped hand cage can fold where the thumb base meets the side of the index finger base (thumb web): relax the
# verts of any crossing faces toward their neighbours until none cross
_hb2 = bmesh.new(); _hb2.from_mesh(hob.data)
_nhx = 0
for _ in range(12):
    _hb2.faces.ensure_lookup_table()
    _ht = BVHTree.FromBMesh(_hb2)
    _bad = set()
    for _i, _j in _ht.overlap(_ht):
        if _i < _j and not (set(_hb2.faces[_i].verts) & set(_hb2.faces[_j].verts)):
            _bad |= set(_hb2.faces[_i].verts) | set(_hb2.faces[_j].verts)
    if not _bad:
        break
    _nhx += len(_bad)
    _mv = _bad | {e.other_vert(v) for v in _bad for e in v.link_edges}
    _np = {v: v.co.lerp(sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges), 0.5)
           for v in _mv if not v.is_boundary}
    for v, q in _np.items():
        v.co = q
_hb2.to_mesh(hob.data); _hb2.free()
print("hand untangle: %d vert moves" % _nhx, flush=True)
_d, Lw, W, T, _lean = hand_build.hand_frame(lm)    # follows the forearm's lean in the side photo
print("hand lean: %.1f deg forward (forearm centre line)" % math.degrees(math.atan(_lean)), flush=True)
M = Matrix((W, Lw, T)).transposed()      # columns W, L, T
hme = hob.data
off = len(bm.verts)
# ---- 4b. fit the hand's forearm stub to the arm it joins.
# The stub is built from the hand photo (centred on the straight arm axis, photo forearm width, guessed
# thickness); the low-poly arm comes from the body hull, whose forearm sits ~0.4-0.7 cm dorsal of that axis and
# is a different size. Bridging the two as-is leaves a step + bulge just above the wrist. Morph the stub from the
# photo shape at the wrist crease (y=0) into the arm loop's centre and size at the stub end (smoothstep blend).
AQ = []
for v in arm_loop_verts:
    q = (v.co - wrist) * 100.0
    AQ.append((q.dot(W), q.dot(T)))
AQ = np.array(AQ)
a_cw, a_ct = (AQ[:, 0].max() + AQ[:, 0].min()) / 2, (AQ[:, 1].max() + AQ[:, 1].min()) / 2
a_hw, a_ht = (AQ[:, 0].max() - AQ[:, 0].min()) / 2, (AQ[:, 1].max() - AQ[:, 1].min()) / 2
HV = np.array([v.co[:] for v in hme.vertices])
y_end = HV[:, 1].min()                                   # stub end (cm, negative)
endsel = HV[:, 1] < y_end + 0.3
h_cw, h_ct = (HV[endsel, 0].max() + HV[endsel, 0].min()) / 2, (HV[endsel, 2].max() + HV[endsel, 2].min()) / 2
h_hw, h_ht = (HV[endsel, 0].max() - HV[endsel, 0].min()) / 2, (HV[endsel, 2].max() - HV[endsel, 2].min()) / 2
# stub end matches the arm loop it is bridged to
SHRINK = 1.0   # stub end = arm loop size exactly (tested: 1.04 leaves a ledge)
import math as _m
def polar_radius(P, cw, ct):
    """radius-vs-angle of a closed loop of points (columns w,t) around (cw, ct): linear interpolation in angle
    between the loop's vertices (periodic)."""
    ang = np.arctan2(P[:, 1] - ct, P[:, 0] - cw)
    rad = np.hypot(P[:, 0] - cw, P[:, 1] - ct)
    o = np.argsort(ang); A, Rr = ang[o], rad[o]
    A = np.concatenate([A - 2 * np.pi, A, A + 2 * np.pi]); Rr = np.concatenate([Rr, Rr, Rr])
    return lambda th: float(np.interp(th, A, Rr))
r_arm = polar_radius(AQ, a_cw, a_ct)
EP = HV[endsel][:, [0, 2]]
r_end = polar_radius(EP, h_cw, h_ct)
for v in hme.vertices:
    y = v.co.y
    if y >= 0:
        continue
    u = min(max(y / y_end, 0.0), 1.0)
    u = u * u * (3 - 2 * u)                              # smoothstep: no kink at the wrist crease
    dw, dt = v.co.x - h_cw, v.co.z - h_ct
    th = _m.atan2(dt, dw); r = _m.hypot(dw, dt)
    k = r_arm(th) * SHRINK / max(r_end(th), 1e-6)       # end ring lands exactly on the arm loop outline
    r_new = r * (1 + u * (k - 1))
    v.co.x = h_cw + u * (a_cw - h_cw) + r_new * _m.cos(th)
    v.co.z = h_ct + u * (a_ct - h_ct) + r_new * _m.sin(th)
print("stub fit: centre W %+.2f->%+.2f T %+.2f->%+.2f | half W %.2f->%.2f T %.2f->%.2f cm" %
      (h_cw, a_cw, h_ct, a_ct, h_hw, a_hw, h_ht, a_ht), flush=True)
hand_verts = []
for v in hme.vertices:
    p = wrist + M @ (Vector(v.co) * 0.01)
    hand_verts.append(bm.verts.new(p))
bm.verts.ensure_lookup_table()
for p in hme.polygons:
    bm.faces.new([hand_verts[i] for i in p.vertices])
bpy.data.objects.remove(hob)
hand_set = set(hand_verts)

# ---- 5. bridge arm stump with hand wrist
bm.edges.ensure_lookup_table()
arm_edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in arm_loop_verts and e.verts[1] in arm_loop_verts]
hand_edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in hand_set and e.verts[1] in hand_set]
res = bmesh.ops.bridge_loops(bm, edges=arm_edges + hand_edges, use_pairs=False, use_cyclic=False,
                             use_merge=False, merge_factor=0.5, twist_offset=0)
print("bridge faces", len(res["faces"]), "arm edges", len(arm_edges), "hand edges", len(hand_edges), flush=True)
# (no smoothing of the bridge band: Laplacian relax shrinks the coarse arm loop and pinches the join)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
for v in bm.verts:   # only true seam verts may sit on x=0, or the mirror merge welds inner surfaces
    if not v.is_boundary and v.co.x < 0.002:
        v.co.x = 0.002
bm.verts.index_update()
_hand_idx = [v.index for v in hand_verts]
_arm_idx = [v.index for r_ in rings for v in r_ if v.is_valid] + _hand_idx
_ear_idx = [v.index for v in ear_flap if v.is_valid]
_mouth_idx = [v.index for v in mouth_mid if v.is_valid]
_nostril_idx = [v.index for v in nostril_v if v.is_valid]
_ring_idx = [(v.index, r_i, k_i) for r_i, r_ in enumerate(rings) for k_i, v in enumerate(r_) if v.is_valid]
relink_legs()
_leg_idx = [(v.index, r_i, k_i) for r_i, r_ in enumerate(leg_rings) for k_i, v in enumerate(r_) if v.is_valid]
bm.to_mesh(body.data); bm.free()
# hand_id = 1 + the vertex's index in the subdivided hand cage (same for both sexes): exact male <-> female
# correspondence for build_shared.py (0 = not a hand vert; the mirror copies the id to the other hand). Set on the
# mesh, not as a bmesh layer: adding a layer mid-build invalidates the vert sets used above.
_hid = [0] * len(body.data.vertices)
for i, vi in enumerate(_hand_idx):
    _hid[vi] = i + 1
body.data.attributes.new("hand_id", "INT", "POINT").data.foreach_set("value", _hid)
# arm = 1 on the procedural arm (tube + shoulder cap rings) and the hand: build_shared.py warps and fits the arm
# apart from the torso (in the armpit slit the two surfaces are only a few mm apart)
_arm = [0] * len(body.data.vertices)
for vi in _arm_idx:
    _arm[vi] = 1
body.data.attributes.new("arm", "INT", "POINT").data.foreach_set("value", _arm)
# ear = 1 on the ear flap (the verts build_ear adds): fitted apart from the head, which it lies close to
_ear = [0] * len(body.data.vertices)
for vi in _ear_idx:
    _ear[vi] = 1
body.data.attributes.new("ear", "INT", "POINT").data.foreach_set("value", _ear)
# mouth_slit = 1 on the middle row of the closed mouth's strip (face_build.mouth_strip): build_lips.py tells the
# strip from the lips by it
_ms = [0] * len(body.data.vertices)
for vi in _mouth_idx:
    _ms[vi] = 1
body.data.attributes.new("mouth_slit", "INT", "POINT").data.foreach_set("value", _ms)
# nostril = 1 on the nostril's opening ring and the cavity inside (face_build.build_nose): build_textures.py keeps
# the photos' dark nostrils there only
_ns = [0] * len(body.data.vertices)
for vi in _nostril_idx:
    _ns[vi] = 1
body.data.attributes.new("nostril", "INT", "POINT").data.foreach_set("value", _ns)
# arm_ring = 1 + ring index (wrist ring 0 .. top of the shoulder cap), arm_col = position around the ring
# (ARM_SEGS columns, same frame for both sexes): build_shared.py maps the arm column by column
_ar, _ac = [0] * len(body.data.vertices), [0] * len(body.data.vertices)
for vi, r_i, k_i in _ring_idx:
    _ar[vi], _ac[vi] = r_i + 1, k_i
body.data.attributes.new("arm_ring", "INT", "POINT").data.foreach_set("value", _ar)
body.data.attributes.new("arm_col", "INT", "POINT").data.foreach_set("value", _ac)
# arm_cap = 1 on the shoulder cap rings (above the n_r + 1 tube rings; the cap ring count differs per build):
# build_shared.py maps tube to tube and cap to cap
_cap = [0] * len(body.data.vertices)
for vi, r_i, k_i in _ring_idx:
    _cap[vi] = int(r_i > n_r)
body.data.attributes.new("arm_cap", "INT", "POINT").data.foreach_set("value", _cap)
# leg_ring = 1 + ring index (ankle .. hip), leg_col = position around the ring (LEG_SEGS, k = 0 at the front)
_lr, _lcol = [0] * len(body.data.vertices), [0] * len(body.data.vertices)
for vi, r_i, k_i in _leg_idx:
    _lr[vi], _lcol[vi] = r_i + 1, k_i
body.data.attributes.new("leg_ring", "INT", "POINT").data.foreach_set("value", _lr)
body.data.attributes.new("leg_col", "INT", "POINT").data.foreach_set("value", _lcol)

# ---- 6. relax the bridge zone a bit, mirror
for p in body.data.polygons:
    p.use_smooth = True
# verts next to the centre seam that drifted past x=0 (relax passes) make faces cross their own mirror image:
# keep every non-seam vert just on the +x side
_cb = bmesh.new(); _cb.from_mesh(body.data)
n_clamp = 0
for v in _cb.verts:
    if v.co.x < 3e-4 and not (v.is_boundary and abs(v.co.x) < 1e-6):
        v.co.x = 3e-4; n_clamp += 1
_cb.to_mesh(body.data); _cb.free()
print("centre clamp: %d verts kept on the +x side" % n_clamp, flush=True)
mm = body.modifiers.new("mirror", "MIRROR"); mm.use_clip = True; mm.use_mirror_merge = True
mm.merge_threshold = 0.0005
apply_mods(body)
for p in body.data.polygons:
    p.use_smooth = True
# verts with only two edges (left by the head remesh and the mirror merge): the two faces around such a vert share
# both its edges, and where the vert is off their common line one face folds over the other (breaks UV unwrapping).
# Dissolving the vert merges the two faces.
_cb = bmesh.new(); _cb.from_mesh(body.data)
n_v2 = 0
for _ in range(5):
    _v2 = [v for v in _cb.verts if len(v.link_edges) == 2 and not v.is_boundary]
    if not _v2:
        break
    bmesh.ops.dissolve_verts(_cb, verts=_v2)
    n_v2 += len(_v2)
print("two-edge verts dissolved: %d" % n_v2, flush=True)
# slivers: triangles with an angle under SLIVER_MIN (the shoulder zipper's ends leave fans of needles in the armpit,
# some folded over): their shortest edge collapsed to its middle, in mirrored pairs. Not on the face's front, the ears or the hands.
_lear, _lhand = _cb.verts.layers.int.get("ear"), _cb.verts.layers.int.get("hand_id")
z_face = (hmod["z_men"] - 1.0) * 0.01, (FACE["brow"] + 1.0) * 0.01
_free = lambda v: not v[_lear] and not v[_lhand] and not (v.co.y < -0.03 and z_face[0] < v.co.z < z_face[1])
from mathutils.geometry import normal as _normal
def _collapse_ok(e):
    """the faces around the edge (not on it) keep their facing with its ends moved to its middle"""
    m = (e.verts[0].co + e.verts[1].co) / 2
    for f in {f for v in e.verts for f in v.link_faces} - set(e.link_faces):
        co = [m if v in e.verts else v.co for v in f.verts]
        n = _normal(co) if len(co) > 2 else None
        if n is None or n.length < 1e-9 or n.dot(f.normal) < 0.5:
            return False
    return True
n_sliver = 0
_cb.normal_update()
from mathutils.kdtree import KDTree
def _mirror_edge(e, kd, vs):
    """the edge mirrored in x (the mesh is symmetric), or None"""
    ws = []
    for v in e.verts:
        co, i, d = kd.find(Vector((-v.co.x, v.co.y, v.co.z)))
        if d > 1e-5:
            return None
        ws.append(vs[i])
    return next((x for x in ws[0].link_edges if x.other_vert(ws[0]) is ws[1]), None)
for _ in range(4):
    _cb.verts.ensure_lookup_table()
    vs = _cb.verts
    kd = KDTree(len(vs))
    for i, v in enumerate(vs):
        kd.insert(v.co, i)
    kd.balance()
    cand = []
    for f in _cb.faces:
        if len(f.verts) != 3 or min(math.degrees(l.calc_angle()) for l in f.loops) >= SLIVER_MIN:
            continue
        e = min(f.edges, key=lambda e: e.calc_length())
        if min(v.co.x for v in e.verts) < 1e-5 or not all(_free(v) for v in f.verts):
            continue            # the +x side picks; its mirror edge goes with it (the centre line is left alone)
        me_ = _mirror_edge(e, kd, vs)
        if me_ is not None and _collapse_ok(e) and _collapse_ok(me_):
            cand.append((round(e.calc_length(), 6), round(e.verts[0].co.z + e.verts[1].co.z, 5), e, me_))
    cand.sort(key=lambda t: t[:2])
    used, col = set(), []
    for t in cand:
        near = {w for e in t[2:] for v in e.verts for w in [v] + [x.other_vert(v) for x in v.link_edges]}
        if not (near & used):
            col += t[2:]
            used |= near
    if not col:
        break
    bmesh.ops.collapse(_cb, edges=col, uvs=False)
    _cb.normal_update()
    n_sliver += len(col)
print("slivers: %d short edges collapsed" % n_sliver, flush=True)
# stars: verts with STAR_MIN or more edges, fanned by triangles (the head's collapsed pole, the shoulder zipper's run
# down the armpit slit). Pair the triangles around each into quads (the spoke between two dissolved), best-shaped
# quads first; the scores do not depend on the side, so both halves pair alike. Not on the face's front, the ears or
# the hands (their own loops).
def _quad_score(vs):
    worst = 0.0
    for k in range(4):
        a_, b_, c_ = vs[k - 1].co, vs[k].co, vs[(k + 1) % 4].co
        d1, d2 = a_ - b_, c_ - b_
        if d1.length < 1e-9 or d2.length < 1e-9:
            return None
        ang = math.degrees(d1.angle(d2))
        if ang > 165:
            return None
        worst = max(worst, abs(ang - 90))
    return worst
n_star, n_quad = 0, 0
for _ in range(3):
    stars = [v for v in _cb.verts if len(v.link_edges) >= STAR_MIN and not v[_lear] and not v[_lhand]
             and not (v.co.y < -0.03 and z_face[0] < v.co.z < z_face[1])]
    cand = []
    for v in stars:
        for e in v.link_edges:
            fs = e.link_faces
            if len(fs) != 2 or any(len(f.verts) != 3 for f in fs):
                continue
            a_ = [w for w in fs[0].verts if w not in e.verts][0]
            c_ = [w for w in fs[1].verts if w not in e.verts][0]
            o_ = e.other_vert(v)
            sc = _quad_score([v, a_, o_, c_])
            if sc is not None:
                cand.append((round(sc, 3), round(abs(v.co.x), 5), round(v.co.y, 5), round(v.co.z, 5),
                             round(abs(o_.co.x), 5), round(o_.co.y, 5), round(o_.co.z, 5), e))
    if not cand:
        break
    n_star = max(n_star, len(stars))
    cand.sort(key=lambda t: t[:7])
    used, dis = set(), []
    for t in cand:
        e = t[-1]
        if not (set(e.link_faces) & used):
            dis.append(e)
            used |= set(e.link_faces)
    bmesh.ops.dissolve_edges(_cb, edges=dis, use_verts=False)
    n_quad += len(dis)
_cb.to_mesh(body.data); _cb.free()
print("stars: %d verts with %d+ edges, %d triangle pairs joined into quads" % (n_star, STAR_MIN, n_quad), flush=True)

me = body.data
tris = sum(len(p.vertices) - 2 for p in me.polygons)
import collections
sizes = collections.Counter(len(p.vertices) for p in me.polygons)
bm = bmesh.new(); bm.from_mesh(me)
nonman = sum(1 for e in bm.edges if not e.is_manifold)
for e in bm.edges:
    if not e.is_manifold:
        c = (e.verts[0].co + e.verts[1].co) / 2
        print("  non-manifold edge at", tuple(round(x, 3) for x in c), "faces", len(e.link_faces), flush=True)
# self-intersections (faces crossing that share no vertex): seed selection in run_all prefers builds without them
bm.faces.ensure_lookup_table()
_st = BVHTree.FromBMesh(bm)
selfx = 0
for _i, _j in _st.overlap(_st):
    if _i < _j and not (set(bm.faces[_i].verts) & set(bm.faces[_j].verts)):
        selfx += 1
        if selfx <= 6:
            print("  self-intersection at", tuple(round(x * 100, 1) for x in bm.faces[_i].calc_center_median()), flush=True)
bm.free()
print(f"STATS {sex}: verts={len(me.vertices)} faces={len(me.polygons)} tris={tris} sizes={dict(sizes)} non-manifold-edges={nonman} self-intersections={selfx}", flush=True)

# ---- 7. reference image empties (front/side) for manual work in Blender
for view, rot in (("front", (math.pi / 2, 0, 0)), ("side", (math.pi / 2, 0, math.pi / 2))):
    rv = C.RefView(sex, view)
    img = bpy.data.images.load(os.path.join(C.REF, sex, view + ".png"))
    e = bpy.data.objects.new(f"ref_{view}", None)
    e.empty_display_type = "IMAGE"; e.data = img
    e.empty_display_size = max(rv.w_px, rv.h_px) * rv.s * 0.01
    e.empty_image_offset = (-0.5, -0.5)
    u = rv.u_of_col((rv.w_px - 1) / 2) * 0.01
    z = rv.z_of_row((rv.h_px - 1) / 2) * 0.01
    e.location = (u, 1.0, z) if view == "front" else (-1.0, u, z)
    e.rotation_euler = rot
    e.show_empty_image_perspective = False
    e.show_empty_image_only_axis_aligned = True
    e.use_empty_image_alpha = True; e.color[3] = 0.5
    bpy.context.scene.collection.objects.link(e)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.OUTPUT, f"{sex}_base.blend"))
for o in bpy.context.scene.objects:
    o.select_set(o is body)
bpy.ops.export_scene.fbx(filepath=os.path.join(C.OUTPUT, f"{sex}_base.fbx"), use_selection=True,
                         apply_scale_options="FBX_SCALE_ALL", mesh_smooth_type="FACE")
