"""Low-poly base mesh: half-hull QuadriFlow + procedural hands, mirrored.

Run: blender -b work/<sex>_hull.blend --factory-startup -P scripts/build_lowpoly.py -- <sex> [half_quads]
Out: output/<sex>_base.blend, output/<sex>_base.fbx
"""
import sys, os, json, math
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


# ---- 1-2. half body (below the neck split) and half head, each QuadriFlow'd with open boundaries
body = half_piece(f"{sex}_base", zmax=Z_HEAD - NECK_GAP)
headob = half_piece("head_tmp", zmin=Z_HEAD)
for ob, q in ((body, HALF_QUADS), (headob, HEAD_QUADS)):
    r = op_on(ob, bpy.ops.object.quadriflow_remesh, target_faces=q, use_mesh_symmetry=False,
              use_preserve_sharp=False, use_preserve_boundary=True, smooth_normals=False, mode="FACES", seed=SEED)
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
face_build.build_ear(hb, FACE, hx_at, proj_full, bvh=bvh)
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
print("head faces (half)", len(hb.faces), flush=True)

# ---- 2c. merge head into body and bridge the neck
bm = bmesh.new(); bm.from_mesh(body.data)
for v in bm.verts:
    if v.is_boundary and abs(v.co.x) < 0.01:
        v.co.x = 0.0
vmap = {}
for v in hb.verts:
    vmap[v] = bm.verts.new(v.co)
for f in hb.faces:
    bm.faces.new([vmap[v] for v in f.verts])
head_set = set(vmap.values())
hb.free(); _hbm.free()
bpy.data.objects.remove(headob)
bm.edges.ensure_lookup_table()
zb = Z_HEAD - NECK_GAP
def is_seam(e):
    return all(abs(v.co.x) < 1e-6 for v in e.verts)
neck_b = [e for e in bm.edges if e.is_boundary and not is_seam(e) and e.verts[0] not in head_set
          and all(v.co.z > zb - 0.03 for v in e.verts)]
neck_h = [e for e in bm.edges if e.is_boundary and not is_seam(e) and e.verts[0] in head_set
          and all(v.co.z < Z_HEAD + 0.03 for v in e.verts)]
res = bmesh.ops.bridge_loops(bm, edges=neck_b + neck_h, use_pairs=False, use_cyclic=False,
                             use_merge=False, merge_factor=0.5, twist_offset=0)
print("neck bridge faces", len(res["faces"]), "body edges", len(neck_b), "head edges", len(neck_h), flush=True)

# ---- 3. remove the arm stump beyond (wrist plane - margin)
d2 = lm["arm_dir"]
d = Vector((d2[0], 0, d2[1]))           # up the arm (toward shoulder), +X side
wrist = Vector((lm["wrist"][0], lm["arm_y"], lm["wrist"][1])) * 0.01
# the hand cage includes a forearm stub (FOREARM hand lengths below the wrist crease): cut the arm above it
MARGIN = hand_build.FOREARM * lm["hand_len"] * 0.01 + 0.012
ARM_TOP = 0.70          # tube top as a fraction of wrist->shoulder (below the armpit)
hands["wrist_t"] = lm.get("wrist_w_front", 0.2 * lm["hand_len"]) / lm["hand_len"]
# ---- 3b. procedural arm tube. QuadriFlow lays only ~6 verts around the arms and lets them spiral (female
# twist ~18 deg -> twisted flat faces). Replace the arm from just below the armpit down to the hand with a tube:
# ARM_SEGS verts around, rings every ~ARM_STEP, aligned with the arm axis, each ring sampled from the smooth hull.
ARM_SEGS = 12
ARM_STEP = 0.022
sh_pt = Vector((lm["shoulder"][0], lm["arm_y"], lm["shoulder"][1])) * 0.01
L_arm = (sh_pt - wrist).dot(d)
S_TOP = ARM_TOP * L_arm                                    # tube top: below the armpit, arm only
def near_arm(co, s_max):
    q = co - wrist
    s_ = q.dot(d)
    return s_ < s_max and (q - d * s_).length < 0.08 and co.x > wrist.x - 0.25
arm_faces = [f for f in bm.faces if all(near_arm(v.co, S_TOP + 0.04) for v in f.verts)]
geom = list({g for f in arm_faces for g in list(f.verts) + list(f.edges)}) + arm_faces
bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=wrist + d * S_TOP, plane_no=d, clear_inner=True)
kill = [f for f in bm.faces if near_arm(f.calc_center_median(), S_TOP - 1e-4)]
bmesh.ops.delete(bm, geom=kill, context="FACES")
bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=2e-4)
top_loop = [v for v in bm.verts if v.is_boundary and abs((v.co - wrist).dot(d) - S_TOP) < 2e-3
            and (v.co - wrist - d * (v.co - wrist).dot(d)).length < 0.09]
Wa = Vector((0, -1, 0)); Ta = Wa.cross(-d)                 # same frame as the hand: W across, T dorsal
def hull_section(s_):
    """ARM_SEGS points on the hull around the arm at distance s_ (m) up from the wrist."""
    c = wrist + d * s_
    for _ in range(2):                                      # re-centre once on the actual section
        pts = []
        for k in range(24):
            a_ = 2 * math.pi * k / 24
            dv = Wa * math.cos(a_) + Ta * math.sin(a_)
            hit = bvh.ray_cast(c, dv, 0.08)[0]
            if hit is not None:
                pts.append(hit)
        if len(pts) < 12:
            break
        q = [((p_ - c).dot(Wa), (p_ - c).dot(Ta)) for p_ in pts]
        cw_ = (max(x for x, _ in q) + min(x for x, _ in q)) / 2
        ct_ = (max(t for _, t in q) + min(t for _, t in q)) / 2
        c = c + Wa * cw_ + Ta * ct_
    ring_pts = []
    for k in range(ARM_SEGS):
        a_ = 2 * math.pi * (k + 0.5) / ARM_SEGS
        dv = Wa * math.cos(a_) + Ta * math.sin(a_)
        hit = bvh.ray_cast(c, dv, 0.08)[0]
        ring_pts.append(hit if hit is not None else c + dv * 0.025)
    return ring_pts
n_r = max(3, int(round((S_TOP - MARGIN) / ARM_STEP)))
s_list = [MARGIN + (S_TOP - MARGIN) * i / n_r for i in range(n_r + 1)]
rings = [[bm.verts.new(p_) for p_ in hull_section(s_)] for s_ in s_list[:-1]]
# top ring of the tube: morph the last two rings toward the body's cut outline so the shoulder join is flush
TQ = np.array([((v.co - wrist).dot(Wa), (v.co - wrist).dot(Ta)) for v in top_loop])
t_cw, t_ct = (TQ[:, 0].max() + TQ[:, 0].min()) / 2, (TQ[:, 1].max() + TQ[:, 1].min()) / 2
t_ang = np.arctan2(TQ[:, 1] - t_ct, TQ[:, 0] - t_cw); t_rad = np.hypot(TQ[:, 0] - t_cw, TQ[:, 1] - t_ct)
o_ = np.argsort(t_ang); TA = np.concatenate([t_ang[o_] - 2 * np.pi, t_ang[o_], t_ang[o_] + 2 * np.pi])
TR = np.concatenate([t_rad[o_]] * 3)
for j, frac in ((len(rings) - 1, 0.5), (len(rings) - 2, 0.2)):
    for v in rings[j]:
        q = v.co - wrist
        sv = q.dot(d); w_ = q.dot(Wa); t_ = q.dot(Ta)
        th = math.atan2(t_ - t_ct, w_ - t_cw)
        tw = t_cw + float(np.interp(th, TA, TR)) * math.cos(th)
        tt = t_ct + float(np.interp(th, TA, TR)) * math.sin(th)
        v.co = wrist + d * sv + Wa * (w_ + frac * (tw - w_)) + Ta * (t_ + frac * (tt - t_))
for ra, rb in zip(rings[:-1], rings[1:]):
    for k in range(ARM_SEGS):
        bm.faces.new((ra[k], ra[(k + 1) % ARM_SEGS], rb[(k + 1) % ARM_SEGS], rb[k]))
bm.edges.ensure_lookup_table()
tl = set(top_loop)
top_edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in tl and e.verts[1] in tl]
tube_top = set(rings[-1])
tube_edges = [e for e in bm.edges if e.verts[0] in tube_top and e.verts[1] in tube_top]
res_sh = bmesh.ops.bridge_loops(bm, edges=top_edges + tube_edges, use_pairs=False, use_cyclic=False,
                                use_merge=False, merge_factor=0.5, twist_offset=0)
print("arm tube: %d rings x %d, top loop %d verts, shoulder bridge %d faces" %
      (len(rings), ARM_SEGS, len(top_loop), len(res_sh["faces"])), flush=True)
arm_loop_verts = set(rings[0])

# ---- 4. hand (left hand on +X), subdivided cage
hbm, wrist_loop = hand_build.build_hand(hands, lm["hand_len"], sex)
hme = bpy.data.meshes.new("hand"); hbm.to_mesh(hme); hbm.free()
hob = bpy.data.objects.new("hand", hme); bpy.context.scene.collection.objects.link(hob)
m = hob.modifiers.new("sub", "SUBSURF"); m.levels = 1; m.render_levels = 1
apply_mods(hob)
Lw = -d                                  # toward fingertips
W = Vector((0, -1, 0))                   # thumb side = forward
T = W.cross(Lw)                          # dorsal = outward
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
bm.to_mesh(body.data); bm.free()

# ---- 6. relax the bridge zone a bit, mirror
for p in body.data.polygons:
    p.use_smooth = True
mm = body.modifiers.new("mirror", "MIRROR"); mm.use_clip = True; mm.use_mirror_merge = True
mm.merge_threshold = 0.0005
apply_mods(body)
for p in body.data.polygons:
    p.use_smooth = True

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
bm.free()
print(f"STATS {sex}: verts={len(me.vertices)} faces={len(me.polygons)} tris={tris} sizes={dict(sizes)} non-manifold-edges={nonman}", flush=True)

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
