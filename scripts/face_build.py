"""Face topology on the FULL (mirrored) head, in metres; the caller deletes the x<0 half afterwards.

- eye (+x side only): patch -> inset rings -> loops on orbit / orbital rim / lid crease / lid margin, eye surface inside
- mouth (centred): patch -> inset rings -> loops on nasolabial / chin crease / lip outline / vermilion / lip line;
  every ring has a vertex exactly on the centre line top and bottom so the half can be cut cleanly
- ear (+x side only): patch on the side of the head -> root ring, flap (back rim sticks out), inset rim, concha
- profile: snap centre-line vertices onto profile landmarks (brow, nasion, nose tip, subnasale, chin, menton)
Targets come from head.head_model(...)['face'] (cm, world).
"""
import math
import bmesh
import mathutils.kdtree
import numpy as np
from mathutils import Vector

CM = 0.01
NOSE_DEBUG = False
EAR_RIM_BEVEL = 0.006    # m, ear rim rounding at the back of the ear (full)
EAR_RIM_START = 0.0015   # m, the rounding starts where the flap stands this far off the head (front stays sharp)
EAR_RIM_FIT = 1.3        # rounding at most this x the local flap height (only near the rim ends; wider crosses the head)
EAR_TOP_FADE = (40.0, 130.0)   # deg around the ear centre (0 back, 90 top): rounding fades out over the top
EAR_RIM_MIN_W = 0.08    # rounding scale where it starts (a sliver, never a zero-width face)
EAR_RIM_STRIP = 0.007    # m, width of the flap front between the rim edge and the helix ring (room for the rounding)
EAR_RIM_SEGS = 4         # ear rim bevel segments (0 = hard edge)
EAR_RIM_H_CAP = 0.48     # full rounding at most this x the flap's largest height (low female ear: smaller)
NOSTRIL_C = (0.42, 0.36)  # nostril centre: x the wing half-width out, fraction subnasale -> tip (further back, the
                          # rings behind it folded over onto the lip: spiky creases at the alar base)
NOSTRIL_RIM = (0.22, 0.26)  # nostril rim half-axes (across, front-back) x the wing half-width, before the fit
NOSTRIL_INNER = 0.75      # the opening: this x the rim
NOSTRIL_DZ = 0.004        # m: rim points must land on the underside within this height of the centre (it slopes
                          # down to the tip: a tighter limit shrank the nostril to a slit)
NOSTRIL_TILT = 0.0016   # back edge of the nostril raised into the nose (m): opening faces down/back
WING_BACK_PULL = 0.0    # extra pull of the wing ring toward the rim behind the nostril (0 = off)
NOSE_PATCH = (1.0, 1.25, 1.5)   # nose patch radius x R: widen only until the patch has enough faces
NOSE_PATCH_MIN_FACES = 11
MOUTH_SLIT_BACK = 0.0015  # m: the closed mouth's middle row behind the lip line (a quad strip between the lips)
NOSE_ZONE = {}   # set by build_nose: {'zone': (centre, radius)} for the mouth to avoid


# ---------------------------------------------------------------- helpers
def region_boundary(region):
    """Ordered boundary verts of a disk-like face region (closed loop)."""
    # every vertex on the region outline (no walking: callers order by angle / topology)
    rs = set(region)
    edges = [e for f in rs for e in f.edges if sum(1 for lf in e.link_faces if lf in rs) == 1]
    seen, out = set(), []
    for e in edges:
        for v in e.verts:
            if v not in seen:
                seen.add(v); out.append(v)
    return out


def fill_region(region):
    """Make the face selection a simply connected disk: add faces fully enclosed by it."""
    rs = set(region)
    changed = True
    while changed:
        changed = False
        for f in list(rs):
            for e in f.edges:
                for g in e.link_faces:
                    if g in rs:
                        continue
                    n_in = sum(1 for e2 in g.edges if any(h in rs for h in e2.link_faces if h is not g))
                    if n_in >= len(g.edges) - 1:
                        rs.add(g); changed = True
    return list(rs)


def inset_loops(bm, region, n, thickness):
    """Inset the region n times; returns n+1 ordered boundary loops (outer -> inner)."""
    # NB: bmesh inset moves the original outline verts inward and creates new verts on the old outline,
    # so the rings are recovered afterwards: innermost outline, then step outward along radial edges.
    for _ in range(n):
        bmesh.ops.inset_region(bm, faces=list(region), thickness=thickness, depth=0.0,
                               use_even_offset=True, use_boundary=True)
    cur = region_boundary(region)
    loops = [cur]
    excl = {v for f in region for v in f.verts}
    for _ in range(n):
        cs = set(cur)
        nxt, seen = [], set()
        for v in cur:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in excl and o not in cs and o not in seen:
                    seen.add(o); nxt.append(o)
        excl |= cs
        loops.append(nxt)
        cur = nxt
    return loops[::-1]


def interior_verts(region, exclude):
    ex = set(exclude)
    return list({v for f in region for v in f.verts} - ex)


def relax(verts, iters=4, factor=0.5, project=None, fixed=()):
    fx = set(fixed)
    for _ in range(iters):
        new = {}
        for v in verts:
            if v in fx:
                continue
            nb = [e.other_vert(v).co for e in v.link_edges]
            p = v.co.lerp(sum(nb, Vector()) / len(nb), factor)
            if project:
                p = project(p, v)
            new[v] = p
        for v, p in new.items():
            v.co = p


def cycle_order(loop):
    """Order a closed ring of verts by walking its edges. Returns None if the ring isn't a simple cycle."""
    ls = set(loop)
    adj = {v: [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in ls] for v in loop}
    if any(len(n) != 2 for n in adj.values()):
        return None
    start = loop[0]
    out, prev, cur = [start], None, start
    while True:
        nxt = adj[cur][0] if adj[cur][0] is not prev else adj[cur][1]
        if nxt is start:
            break
        out.append(nxt); prev, cur = cur, nxt
        if len(out) > len(loop):
            return None
    return out if len(out) == len(loop) else None


def assign_closed(loop, cx, cz, fn, coords=None, anchor_top=False):
    """Map loop verts to fn(t) (closed curve), keeping their angular order around (cx, cz) and spacing
    them evenly in t. anchor_top: the vertex nearest the top of the centre line gets t = pi/2 exactly."""
    n = len(loop)
    co = coords or (lambda v: (v.co.x, v.co.z))
    cyc = cycle_order(loop)
    if cyc is not None:
        # walk order (never swaps neighbours); orient it counter-clockwise using the signed area
        P = [co(v) for v in cyc]
        area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
        if area < 0:
            cyc = cyc[::-1]
        loop = cyc
    pts = [co(v) for v in loop]
    ang = np.array([math.atan2(p[1] - cz, p[0] - cx) for p in pts])
    if cyc is not None:
        k0 = int(np.argmin(np.abs(ang)))          # vertex nearest angle 0 starts the walk
        order = np.array([(k0 + i) % n for i in range(n)])
    else:
        order = np.argsort(ang)
    base = 2 * math.pi * np.arange(n) / n
    if anchor_top:
        k0 = min(range(n), key=lambda k: abs(pts[order[k]][0] - cx) + (0 if pts[order[k]][1] > cz else 1.0))
        phase = math.pi / 2 - base[k0]
    else:
        d = ang[order] - base
        phase = math.atan2(np.mean(np.sin(d)), np.mean(np.cos(d)))
    return {loop[i]: fn(phase + base[k]) for k, i in enumerate(order)}


def loop_params(loops, cx, cz, coords=None, anchor_top=False):
    """Curve parameter t for every vertex of a stack of inset loops (outer -> inner).
    The outer loop is parameterised by angle (evenly spaced); each inner vertex inherits t from the
    outer-loop vertex it is connected to, so quads between rings never twist."""
    co = coords or (lambda v: (v.co.x, v.co.z))
    tmap = assign_closed(loops[0], cx, cz, lambda t: t, coords=co, anchor_top=anchor_top)
    for k in range(1, len(loops)):
        prev = set(loops[k - 1])
        for v in loops[k]:
            src = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in prev]
            if src:
                tmap[v] = tmap[src[0]]
        missing = [v for v in loops[k] if v not in tmap]
        if missing:   # fallback: angular
            sub = assign_closed(loops[k], cx, cz, lambda t: t, coords=co, anchor_top=anchor_top)
            for v in missing:
                tmap[v] = sub[v]
    return tmap


def fit_scale(loop, tmap, fn, cx, cz, coords=None):
    """Median ratio between where the loop verts are and where fn puts them (radially from the centre).
    Used so the outer ring lands where the original patch boundary was and the grid outside isn't dragged."""
    co = coords or (lambda v: (v.co.x, v.co.z))
    r = []
    for v in loop:
        px, pz = co(v)
        tx, tz = fn(tmap[v])
        d = math.hypot(tx - cx, tz - cz)
        if d > 1e-6:
            r.append(math.hypot(px - cx, pz - cz) / d)
    return float(np.median(r)) if r else 1.0


def scaled(fn, s, cx, cz):
    def g(t):
        x, z = fn(t)
        return (cx + (x - cx) * s, cz + (z - cz) * s)
    return g


def ring_neighbours(loop, exclude, depth=2):
    cur, seen = set(loop), set(loop) | set(exclude)
    out = set()
    for _ in range(depth):
        nxt = set()
        for v in cur:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in seen:
                    nxt.add(o); seen.add(o)
        out |= nxt
        cur = nxt
    return out


# ---------------------------------------------------------------- features
def build_eye(bm, face, surf_y, project):
    eo, ei = face["eye_outer"], face["eye_inner"]
    cx, cz = (eo[0] + ei[0]) / 2 * CM, (eo[1] + ei[1]) / 2 * CM
    a = abs(eo[0] - ei[0]) / 2 * CM
    tilt = math.atan2((eo[1] - ei[1]) * CM, (eo[0] - ei[0]) * CM)
    up = face["lid_top"] * CM - cz
    dn = cz - face["lid_bottom"] * CM
    brow = face["brow"] * CM - cz
    y_canthus = face["eye_outer_y"] * CM
    ca, sa = math.cos(tilt), math.sin(tilt)

    def ell(ax, su, sd):
        def fn(t):
            x0, s = ax * math.cos(t), math.sin(t)
            z0 = (su if s > 0 else sd) * s
            return (cx + x0 * ca - z0 * sa, cz + x0 * sa + z0 * ca)
        return fn

    pa, pu, pd = a * 1.85, brow * 1.08, brow * 1.05
    def inside(p):
        x, z = p.x - cx, p.z - cz
        return p.x > 0.004 and (x / pa) ** 2 + (z / (pu if z > 0 else pd)) ** 2 < 1.0 and p.y < y_canthus + 0.02
    region = fill_region([f for f in bm.faces if inside(f.calc_center_median())])
    loops = inset_loops(bm, region, 4, 0.0016)
    shapes = [(ell(a * 1.8, brow * 1.02, brow * 1.0), 0.0),            # orbit boundary (blends into grid)
              (ell(a * 1.5, brow * 0.8, brow * 0.78), 0.0008),         # orbital rim / brow underside
              (ell(a * 1.2, up * 2.1, dn * 1.8), 0.0028),              # lid crease / lower lid
              (ell(a * 1.06, up * 1.25, dn * 1.2), 0.0036),            # lid thickness
              (ell(a * 1.0, up, dn), 0.0046)]                          # lid margin (eye opening)
    xo, xi = max(eo[0], ei[0]) * CM, min(eo[0], ei[0]) * CM
    tmap = loop_params(loops, cx, cz)
    s0 = fit_scale(loops[0], tmap, shapes[0][0], cx, cz)
    shapes[0] = (scaled(shapes[0][0], s0, cx, cz), 0.0)
    for k, (loop, (fn, recess)) in enumerate(zip(loops, shapes)):
        for v in loop:
            x, z = fn(tmap[v])
            y = surf_y(x, z) + recess
            if k >= 3:   # lid margin: outer corner tucks back to the canthus depth
                w = min(max((x - xi) / max(xo - xi, 1e-6), 0), 1)
                y += (max(y_canthus, y) - y) * w ** 2
            v.co = Vector((x, y, z))
    inner = interior_verts(region, loops[-1])
    relax(inner, iters=15, factor=0.6, fixed=loops[-1])
    y_m = sum(v.co.y for v in loops[-1]) / len(loops[-1])
    for v in inner:   # eye surface: behind the lid margin, bulging forward at the centre
        r2 = ((v.co.x - cx) / a) ** 2 + ((v.co.z - cz) / max(up, dn)) ** 2
        v.co.y = y_m + 0.0010 - 0.0022 * max(0.0, 1 - r2)
    feat = set().union(*map(set, loops), inner)
    relax(list(ring_neighbours(loops[0], feat, 2)), iters=3, factor=0.35, project=project)
    return loops, inner


def build_mouth(bm, face, surf_y, prof, project, avoid=None):
    am = face["mouth_corner"][0] * CM
    zt, zb, zl = face["lip_top"] * CM, face["lip_bottom"] * CM, face["lip_line"] * CM
    z_sub = prof["z_sub"] * CM
    # upper rings fit between the nose base and the lip: keep them clear of the nostril patches
    top1 = max(z_sub - 0.0065, zt + 0.004)
    top0 = max(z_sub - 0.0035, top1 + 0.0025)
    top2 = zt + 0.45 * (top1 - zt)
    bot0 = zb - 0.0145
    pa = am * 1.7
    zc = (top0 + bot0) / 2
    pu, pd = top0 - zc + 0.002, zc - bot0 + 0.002
    def inside(p):
        z = p.z - zc
        return (p.x / pa) ** 2 + (z / (pu if z > 0 else pd)) ** 2 < 1.0 and p.y < face["mouth_corner_y"] * CM + 0.015
    def blocked(f):   # symmetric keep-out zone around both nose wings / nostrils
        if not avoid:
            return False
        c = f.calc_center_median()
        return (Vector((abs(c.x), c.y, c.z)) - avoid[0]).length < avoid[1]
    region = fill_region([f for f in bm.faces if inside(f.calc_center_median()) and not blocked(f)])
    region = [f for f in region if not blocked(f)]
    loops = inset_loops(bm, region, 5, 0.0015)

    def ell(a, top, bot):
        def fn(t):
            s = math.sin(t)
            z = zl + (top - zl) * s if s > 0 else zl + (zl - bot) * s
            return (a * math.cos(t), z)
        return fn

    shapes = [(ell(am * 1.68, top0, bot0), 0.0),                         # patch boundary
              (ell(am * 1.42, top1, zb - 0.0105), 0.0),                   # nasolabial / chin crease
              (ell(am * 1.18, top2, zb - 0.0045), 0.0),
              (ell(am * 1.0, zt, zb), -0.0006),                          # vermilion border
              (ell(am * 0.98, zl + (zt - zl) * 0.45, zl - (zl - zb) * 0.45), -0.0018),  # lip body (fuller, forward)
              (ell(am * 0.95, zl + 0.0006, zl - 0.0006), 0.0012)]        # lip line
    tmap = loop_params(loops, 0.0, zl, anchor_top=True)
    s0 = fit_scale(loops[0], tmap, shapes[0][0], 0.0, zl)
    shapes[0] = (scaled(shapes[0][0], s0, 0.0, zl), 0.0)
    # keep the rings nested: from the vermilion border (ring 3, fixed by the landmarks) outward, every ring must
    # lie at least 6% further from the mouth centre than the ring inside it at the same parameter t.
    # (fit_scale can shrink the outer ring inside ring 1 at the corners on some head grids -> flipped band.)
    def ell_xy(k, t):
        x, z = shapes[k][0](t)
        return x, z
    for k in (2, 1, 0):
        def fn_k(t, k=k, base=shapes[k][0]):
            x, z = base(t)
            xi, zi = ell_xy(k + 1, t)
            ri = math.hypot(xi, zi - zl)
            r = math.hypot(x, z - zl)
            if r < 1.06 * ri and r > 1e-9:
                f = 1.06 * ri / r
                x, z = x * f, zl + (z - zl) * f
            return x, z
        shapes[k] = (fn_k, shapes[k][1])
    for loop, (fn, recess) in zip(loops, shapes):
        for v in loop:
            x, z = fn(tmap[v])
            if abs(x) < 1e-5:
                x = 0.0
            v.co = Vector((x, surf_y(x, z) + recess, z))
    inner = interior_verts(region, loops[-1])
    mid = {v for v in inner if abs(v.co.x) < 1e-5}
    if NOSE_DEBUG:
        import collections
        ring_of = {v: i for i, l in enumerate(loops) for v in l}
        ring_of.update({v: 9 for v in inner})
        nb = ring_neighbours(loops[0], set(ring_of), 1)
        ring_of.update({v: -1 for v in nb})
        for f in {f for v in ring_of for f in v.link_faces}:
            f.normal_update()
        cnt = collections.Counter(); where = []
        for e in {e for v in ring_of for e in v.link_edges}:
            if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < -0.3:
                key = tuple(sorted(ring_of.get(v, -2) for v in e.verts)); cnt[key] += 1
                c = (e.verts[0].co + e.verts[1].co) / 2
                if c.x > 0: where.append((key, round(c.x * 100, 2), round((c.z - zl) * 100, 2)))
        print("MOUTHFOLDS", dict(cnt), sorted(where)[:12], flush=True)
        print("MOUTHPATCH faces", len(region), "loops", [len(l) for l in loops], "am", round(am * 100, 2), flush=True)
    # closed mouth: the faces inside the lip line (the head grid's own faces, any shape) are replaced by a strip of
    # quads from the upper half of the lip line to the lower, through a middle row MOUTH_SLIT_BACK behind it
    inner = mouth_strip(bm, region, loops[-1], inner)
    feat = set().union(*map(set, loops), inner)
    relax(list(ring_neighbours(loops[0], feat, 2)), iters=3, factor=0.35, project=project)
    return loops, inner


def mouth_strip(bm, region, ring, inner):
    """replace the faces inside the lip-line ring by a quad strip (upper half -> middle row -> lower half); the two
    halves meet at the corners (the ring's vertices furthest out in x). -> the middle row's vertices"""
    rs = set(ring)
    inside = [f for f in region if f.is_valid and all(v in rs or v in set(inner) for v in f.verts)]
    bmesh.ops.delete(bm, geom=inside, context="FACES")          # (with the edges / vertices only they used)
    bmesh.ops.delete(bm, geom=[v for v in inner if v.is_valid], context="VERTS")
    adj = {v: [e.other_vert(v) for e in v.link_edges if e.is_boundary and e.other_vert(v) in rs] for v in ring}
    assert all(len(n) == 2 for n in adj.values()), "mouth: the lip line is not one open loop"
    c0 = min(ring, key=lambda v: (v.co.x, v.co.z))
    c1 = max(ring, key=lambda v: (v.co.x, -v.co.z))
    paths = []
    for first in adj[c0]:
        path, prev = [c0, first], c0
        while path[-1] is not c1:
            nxt = [w for w in adj[path[-1]] if w is not prev][0]
            prev = path[-1]
            path.append(nxt)
        paths.append(path)
    lo, up = sorted(paths, key=lambda p: sum(v.co.z for v in p) / len(p))
    if len(up) != len(lo):                     # the ring is symmetric top / bottom only if the grid was: resample
        raise AssertionError("mouth: lip line halves %d / %d vertices" % (len(up), len(lo)))
    mid = [c0]
    for a, b in zip(up[1:-1], lo[1:-1]):
        c = (a.co + b.co) / 2
        c.y += MOUTH_SLIT_BACK
        if abs(a.co.x) < 1e-5 and abs(b.co.x) < 1e-5:
            c.x = 0.0
        mid.append(bm.verts.new(c))
    mid.append(c1)
    for row_a, row_b in ((up, mid), (mid, lo)):
        for i in range(len(up) - 1):
            vs = []
            for v in (row_a[i], row_a[i + 1], row_b[i + 1], row_b[i]):
                if v not in vs:
                    vs.append(v)
            bm.faces.new(vs)
    return mid[1:-1]


def build_nose(bm, face, prof, prof_y, bvh, project, exclude=()):
    """Loops around the nose wing (ala) and the nostril on the +x side.
    Rings: patch boundary -> alar crease -> nostril rim -> nostril opening; inside pushed up = nostril."""
    from mathutils import Matrix
    xa = face["ala"][0] * CM                    # outer edge of the nose wing (front view)
    za = face["ala"][1] * CM
    z_sub = prof["z_sub"] * CM
    z_tip = prof["z_nose"] * CM
    y_tip, y_sub = prof_y(z_tip), prof_y(z_sub + 0.001)

    def underside(x, y):
        # cast DOWN from inside the nose: the first exit hit is the underside skin (never the lip below)
        loc = bvh.ray_cast(Vector((x, y, z_sub + 0.012)), Vector((0, 0, -1)))[0]
        if loc is None or loc.z < z_sub - 0.003:      # missed the nose (fell through to the lip/chest)
            return None
        return loc

    # nostril centre: on the underside, ~55% out to the wing, 35% of the way from subnasale to the tip
    # patch centre (stable, keeps clear of the mouth) and the actual nostril centre (tucked further back)
    def under_pt(xf, yf):
        x, y = xa * xf, y_sub + yf * (y_tip - y_sub)
        hit = underside(x, y)
        return Vector((x, y, hit.z if hit is not None else z_sub + 0.002))
    Pn = under_pt(0.55, 0.38)
    # nostril centre: a little behind and inside Pn (NOSTRIL_C), snapped to the skin
    Pr = under_pt(NOSTRIL_C[0], NOSTRIL_C[1])
    yn = Pr.y
    # wing centre: on the side of the nose, just inside the outer wing edge
    ya = bvh.ray_cast(Vector((xa * 0.8, 0.0, za + 0.003)), Vector((0, -1, 0)))[0]
    Pa = Vector((xa * 0.8, ya.y if ya is not None else yn, za + 0.003))
    C = (Pa + Pn) / 2
    N = Vector((0.3, -0.68, -0.68)).normalized()        # outward: 45 deg forward-down, a bit out
    U = (Vector((1, 0, 0)) - N * N.x).normalized()        # across (toward the cheek)
    V = N.cross(U).normalized()                          # roughly toward the tip / up
    R = max((Pa - Pn).length * 0.5 + 0.0042, 0.0075)
    exc = set(exclude)
    # densify the nose area once (symmetric about x=0 so the full head stays mirror-identical).
    # A second, tighter pass was tried: it adds star vertices / triangles and is worse on both models.
    def mirrored_dist(f):
        c = f.calc_center_median()
        return (Vector((abs(c.x), c.y, c.z)) - C).length
    for rad in (1.9,):
        near = [f for f in bm.faces if mirrored_dist(f) < R * rad]
        if not near:
            break
        edges = list({e for f in near for e in f.edges})
        before = set(bm.verts)
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True, use_single_edge=True,
                                  quad_corner_type="INNER_VERT")
        newv = [v for v in bm.verts if v not in before]
        mid = {v for v in newv if abs(v.co.x) < 1e-5}
        for _ in range(3):
            for v in newv:
                nb = [e.other_vert(v).co for e in v.link_edges]
                p = bvh.find_nearest(v.co.lerp(sum(nb, Vector()) / len(nb), 0.4))[0]
                if p is not None:
                    v.co = Vector((0.0, p.y, p.z)) if v in mid else p
        if NOSE_DEBUG: print("nose densify r=%.1f faces in patch: %d" % (rad, sum(1 for f in bm.faces if mirrored_dist(f) < R and f.calc_center_median().x > 0)), flush=True)

    patch_k = NOSE_PATCH[0]
    def inside(f):
        c = f.calc_center_median()
        return ((c - C).length < R * patch_k and c.x > 0.0035 and c.z > z_sub - 0.0015
                and not any(v in exc for v in f.verts))
    for patch_k in NOSE_PATCH:   # small nose (male): widen the patch so the rings get room; else keep it tight
        region = fill_region([f for f in bm.faces if inside(f)])
        region = [f for f in region if not any(v in exc for v in f.verts)]
        if len(region) >= NOSE_PATCH_MIN_FACES:
            break
    if len(region) < 4:
        print("nose: patch too small", len(region), flush=True)
        return None, None
    NOSE_ZONE['zone'] = (C.copy(), R * 0.9)
    loops = inset_loops(bm, region, 3, 0.0009)
    pl = lambda v: ((v.co - C).dot(U), (v.co - C).dot(V))
    tmap = loop_params(loops, 0.0, 0.0, coords=pl)

    def onplane(c, a, b):
        cu, cv = (c - C).dot(U), (c - C).dot(V)
        return lambda t: (cu + a * math.cos(t), cv + b * math.sin(t))

    Nd = Vector((0.1, -0.15, -0.98)).normalized()       # nostril rings: project straight onto the underside
    def to_surface(u, v, push=0.0, nrm=None):
        nrm = nrm or N
        p = C + U * u + V * v
        off = 0.02 if nrm is N else 0.006          # short ray under the nose: never start inside the lip
        loc = bvh.ray_cast(p + nrm * off, -nrm)[0]
        if loc is None or (loc - p).length > 0.008:
            loc = bvh.find_nearest(p)[0]
        return loc - N * push

    fn0 = onplane(C, R * 0.95, R * 0.95)
    s0 = fit_scale(loops[0], tmap, fn0, 0.0, 0.0, coords=pl)
    shapes = [(scaled(fn0, s0, 0.0, 0.0), 0.0),
              (onplane(C.lerp(Pn, 0.25), R * 0.72, R * 0.7), 0.0008),     # alar crease (wing outline)
              (onplane(Pr, 0.22 * xa, 0.26 * xa), 0.0),                  # nostril rim (scaled to nose width)
              (onplane(Pr, 0.135 * xa, 0.17 * xa), 0.0012)]              # nostril opening
    # nostril rings: horizontal ellipses at the nostril height, snapped to the nose underside.
    # The rim decides how far each direction t can reach (slides inward where the underside ends);
    # the opening ring uses the SAME reach factor, so it always stays inside the rim (no crossing / flips).
    A_RIM, B_RIM = NOSTRIL_RIM[0] * xa, NOSTRIL_RIM[1] * xa
    INNER = NOSTRIL_INNER                              # opening = this x the rim
    # fit the whole nostril ellipse on the underside: shift the centre away from where the underside runs out,
    # then shrink uniformly until every rim point lands -> clean ellipses, no per-point sliding
    def lands(cx, cy, sc, t):
        hit = underside(cx + sc * A_RIM * math.cos(t), cy - sc * B_RIM * math.sin(t))
        return hit is not None and abs(hit.z - Pr.z) < NOSTRIL_DZ
    ts = [2 * math.pi * i / 24 for i in range(24)]
    cx, cy = Pr.x, Pr.y
    for _ in range(8):   # shift away from where the underside runs out, but keep clear of the columella
        miss = [t for t in ts if not lands(cx, cy, 1.0, t)]
        if not miss:
            break
        mx = sum(math.cos(t) for t in miss) / len(miss); my = sum(-math.sin(t) for t in miss) / len(miss)
        cx = max(cx - 0.25 * A_RIM * mx, 0.4 * xa); cy -= 0.25 * B_RIM * my
    sc = 1.0
    while sc > 0.4 and not all(lands(cx, cy, sc, t) for t in ts):
        sc -= 0.05
    hit = underside(cx, cy)
    Pr = Vector((cx, cy, hit.z if hit is not None else Pr.z))
    A_RIM, B_RIM = A_RIM * sc, B_RIM * sc
    yn = Pr.y
    reach = {}
    def rim_reach(t):
        key = round(t, 6)
        if key not in reach:
            kk = 1.0
            while kk > 0.25:
                hit = underside(Pr.x + kk * A_RIM * math.cos(t), Pr.y - kk * B_RIM * math.sin(t))
                if hit is not None and abs(hit.z - Pr.z) < NOSTRIL_DZ:
                    break
                kk -= 0.05
            reach[key] = max(kk, 0.25)
        return reach[key]
    def nostril_point(t, scale):
        kk = rim_reach(t) * scale
        x, y = Pr.x + kk * A_RIM * math.cos(t), Pr.y - kk * B_RIM * math.sin(t)
        hit = underside(x, y)
        p = hit if hit is not None else Vector((x, y, Pr.z))
        # tilt so the opening faces down/back (hidden from the front): RAISE the back edge into the nose rather
        # than lowering the front edge - on a shallow nose underside a lowered front dips below the skin and folds
        back = min(max((p.y - yn) / (0.3 * xa), 0.0), 1.0)
        return Vector((p.x, p.y, p.z + NOSTRIL_TILT * back))
    for k, (loop, (fn, push)) in enumerate(zip(loops, shapes)):
        for v in loop:
            if k == 2:
                v.co = nostril_point(tmap[v], 1.0)
            elif k == 3:
                v.co = nostril_point(tmap[v], INNER) + Vector((0, 0, 0.0008))
            elif k == 1:
                continue   # placed below, between its outer-ring and rim neighbours
            else:        # outer + wing rings: nearest skin point (a grazing ray along N can overshoot up the nose)
                u, w = fn(tmap[v])
                q = C + U * u + V * w
                loc = bvh.find_nearest(q)[0] or q
                v.co = loc - N * push
    # wing crease ring: between the patch boundary and the nostril rim along each radial edge, snapped to skin,
    # so the three rings stay nested even though the rim is centred further back than the patch
    r0, r2 = set(loops[0]), set(loops[2])
    for v in loops[1]:
        a_ = [e.other_vert(v).co for e in v.link_edges if e.other_vert(v) in r0]
        b_ = [e.other_vert(v).co for e in v.link_edges if e.other_vert(v) in r2]
        if a_ and b_:
            # behind the nostril (toward the lip) the skin drops away: keep the wing ring close to the rim there
            back = min(max((b_[0].y - yn) / (0.3 * xa), 0.0), 1.0)
            q = a_[0].lerp(b_[0], 0.55 + WING_BACK_PULL * back)
            v.co = bvh.find_nearest(q)[0] or q
    # cavity: the faces inside the opening move up and back as one rigid, shrunk disk -> a clean sleeve
    inner = interior_verts(region, loops[-1])
    opening = loops[-1]
    rim_c = sum((v.co for v in opening), Vector()) / len(opening)
    # cavity goes straight up (slightly forward) - going back would exit through the upper lip on a short nose -
    # and only as deep as the nose has room: cast up from the opening to the inside of the nose's top surface
    up = Vector((0.0, -0.15, 1.0)).normalized()
    hit = bvh.ray_cast(rim_c + up * 0.0005, up)[0]
    room = (hit - rim_c).length if hit is not None else 0.004
    depth = max(0.0012, min(0.004, 0.2 * xa, 0.45 * room))
    tin = {}
    for v in inner:   # place interior verts on a smaller copy of the opening ellipse, by angle
        tin[v] = math.atan2(-(v.co.y - rim_c.y) / B_RIM, (v.co.x - rim_c.x) / A_RIM)
    for v in inner:
        t = tin[v]
        kk = rim_reach(t) * INNER * 0.45
        v.co = Vector((Pr.x + kk * A_RIM * math.cos(t), Pr.y - kk * B_RIM * math.sin(t), rim_c.z)) + up * depth
    feat = set().union(*map(set, loops), inner)
    relax(list(ring_neighbours(loops[0], feat | exc, 1)), iters=2, factor=0.3, project=project)
    # untangle: outer-surface faces near the nose must face the same way as the skin under them
    hole = set(loops[3]) | set(inner)
    fixed = set(loops[2]) | hole
    zone = set(loops[0]) | set(loops[1]) | ring_neighbours(loops[0], fixed | set(loops[1]), 2)
    def flipped_faces():
        out = []
        for f in {f for v in zone | set(loops[2]) for f in v.link_faces}:
            if all(v in hole for v in f.verts) or any(v in hole for v in f.verts):
                continue
            f.normal_update()
            loc, n, i_, d_ = bvh.find_nearest(f.calc_center_median())
            if n is not None and f.normal.dot(n) < 0.1:
                out.append(f)
        return out
    for it in range(30):
        bad = flipped_faces()
        if not bad:
            break
        mv = {v for f in bad for v in f.verts if v in zone and not v.is_boundary}
        if not mv:   # only rim verts involved: let the rim verts of bad faces relax too
            mv = {v for f in bad for v in f.verts if v in set(loops[2])}
        for v in mv:
            nb = [e.other_vert(v).co for e in v.link_edges]
            q = v.co.lerp(sum(nb, Vector()) / len(nb), 0.5)
            v.co = bvh.find_nearest(q)[0] or q
    if NOSE_DEBUG:
        left = flipped_faces()
        r_of = {v: i for i, l in enumerate(loops) for v in l}
        print("nose untangle iters", it, "left", len(left), flush=True)
        for f in left:
            c = f.calc_center_median()
            print("  FLIP rings", sorted(r_of.get(v, -1) for v in f.verts),
                  "dx=%.2f dy=%.2f dz=%.2f mm" % ((c.x - Pr.x) * 1000, (c.y - Pr.y) * 1000, (c.z - Pr.z) * 1000), flush=True)
    if NOSE_DEBUG:
        ring_of = {v: i for i, l in enumerate(loops) for v in l}
        ring_of.update({v: 9 for v in inner})
        import collections
        cnt = collections.Counter()
        for f in {f for v in ring_of for f in v.link_faces}:
            f.normal_update()
        for e in {e for v in ring_of for e in v.link_edges}:
            if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < -0.3:
                cnt[tuple(sorted(ring_of.get(v, -1) for v in e.verts))] += 1
        print("NOSEFOLDS", dict(cnt), flush=True)
    return loops, inner


def build_ear(bm, face, hx_at, project, bvh=None):
    """Ear flap on the +x side.
    Side outline: traced contour (face['ear_contour'], world y,z) -> rim follows it exactly.
    Protrusion: per height from the front close-up silhouette (face['ear_out_z']); the back rim reaches the
    silhouette, the front (attached, tragus side) stays close to the head, so the lobe lies near the head."""
    cont = face.get("ear_contour")
    if not cont:
        return None
    P = np.array([(y * CM, z * CM) for y, z in cont])
    cy, cz = P[:, 0].mean(), P[:, 1].mean()
    hy = (P[:, 0].max() - P[:, 0].min()) / 2
    hz = (P[:, 1].max() - P[:, 1].min()) / 2
    y_front, y_back = P[:, 0].min(), P[:, 0].max()     # face side is -y

    # radius of the outline as a function of angle around (cy, cz), measured in (y, z)
    ang_p = np.arctan2(P[:, 1] - cz, P[:, 0] - cy)
    order = np.argsort(ang_p)
    ap, rp = ang_p[order], np.hypot(P[order, 0] - cy, P[order, 1] - cz)
    ap = np.concatenate([ap - 2 * np.pi, ap, ap + 2 * np.pi]); rp = np.concatenate([rp, rp, rp])
    def outline(th, s=1.0):
        r = float(np.interp(th, ap, rp)) * s
        return cy + r * math.cos(th), cz + r * math.sin(th)
    lc = lambda v: (v.co.y, v.co.z)
    def th_of(v):
        return math.atan2(v.co.z - cz, v.co.y - cy)

    def inside(p):
        th = math.atan2(p.z - cz, p.y - cy)
        r = float(np.interp(th, ap, rp))
        return p.x > 0.02 and math.hypot(p.y - cy, p.z - cz) < r * 0.9
    region = fill_region([f for f in bm.faces if inside(f.calc_center_median())])
    if not region:
        return None
    loops = inset_loops(bm, region, 1, 0.0015)
    # parameter = angle of the outer-loop vertex (evenly spaced), inner loop inherits through the radial edges
    tmap = loop_params(loops, cy, cz, coords=lc)

    def surface_x(y, z, x_guess):
        if bvh is not None:
            hit = bvh.ray_cast(Vector((x_guess + 0.05, y, z)), Vector((-1, 0, 0)))[0]
            if hit is not None:
                return hit.x
        return x_guess
    for loop, sc in ((loops[0], 0.97), (loops[1], 0.84)):
        for v in loop:
            y, z = outline(tmap[v], sc)
            v.co = Vector((surface_x(y, z, v.co.x), y, z))
    root = loops[1]
    rs = set(root)
    ext = bmesh.ops.extrude_face_region(bm, geom=region)
    bmesh.ops.delete(bm, geom=region, context="FACES")
    cap = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMFace) and all(v not in rs for v in g.verts)]
    rim = region_boundary(cap)
    for v in rim:     # inherit the angle from the root vertex it was extruded from
        src = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in rs]
        tmap[v] = tmap[src[0]] if src else th_of(v)

    ez, ex = face["ear_out_z"]
    def x_out(z):                                   # silhouette outer x at this height (m)
        return float(np.interp(z / CM, ez, ex)) * CM
    def back_w(y):                                  # 0 at the attached front edge, 1 at the back rim
        t = min(max((y - y_front) / max(y_back - y_front, 1e-6), 0.0), 1.0)
        return (1 - t) ** 0 * (t ** 0.8) * 0.88 + 0.12
    def rim_x(y, z, xs):
        p = max(x_out(z) - xs, 0.002)
        return xs + p * back_w(y)
    for v in rim:
        y, z = outline(tmap[v], 1.0)
        xs = surface_x(y, z, v.co.x)
        v.co = Vector((rim_x(y, z, xs), y, z))
    rim_outer, ring2 = inset_loops(bm, cap, 1, EAR_RIM_STRIP)
    for v in rim_outer:
        tmap[v] = th_of(v)
    ro = set(rim_outer)
    for v in ring2:
        src = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in ro]
        t = tmap[src[0]] if src else th_of(v)
        y, z = outline(t, 0.74)
        xs = surface_x(y, z, v.co.x)
        v.co = Vector((xs + (rim_x(y, z, xs) - xs) * 0.8 + 0.001, y, z))
    bowl = interior_verts(cap, ring2)
    relax(bowl, iters=8, factor=0.6, fixed=ring2)
    for v in bowl:      # concha: a shallow bowl close to the head
        xs = surface_x(v.co.y, v.co.z, v.co.x)
        v.co.x = xs + 0.003 + (rim_x(v.co.y, v.co.z, xs) - xs) * 0.25
    feat = set(root) | set(rim_outer) | set(ring2) | set(bowl)
    relax(list(ring_neighbours(loops[0], feat, 2)), iters=3, factor=0.4, project=project)
    # round the rim (the outer edge of the helix): the back wall meets the front of the flap at one hard edge loop.
    # Bevel it from where the flap lifts off the head (EAR_RIM_START) all the way round, then scale the rounding per
    # vertex by how far the flap stands off the head there: none along the attached front, growing gradually where
    # the edge leaves the head, full (EAR_RIM_BEVEL) at the back where the ear stands out most
    # NB: the outer edge is rim_outer: inset_loops moved the original `rim` verts inward (they are the inner fold
    # of the helix now) and made new verts on the old outline
    h_of = {v: v.co.x - surface_x(v.co.y, v.co.z, v.co.x - 0.01) for v in rim_outer if v.is_valid}
    rset = {v for v, h in h_of.items() if h > EAR_RIM_START}
    rim_edges = [e for e in {e for v in rset for e in v.link_edges} if all(w in rset for w in e.verts)]
    if rim_edges and EAR_RIM_SEGS > 0:
        h_max = max(h_of[v] for v in rset)
        orig = [(v.co.copy(), h_of[v]) for v in rset]
        kd = mathutils.kdtree.KDTree(len(orig))
        for i_, (c_, _h) in enumerate(orig):
            kd.insert(c_, i_)
        kd.balance()
        # not clamped (the clamp held it to ~4 mm); capped by the flap's own height instead, so a low ear (female)
        # gets a smaller roll that does not overrun into the head
        off = min(EAR_RIM_BEVEL, EAR_RIM_H_CAP * h_max)
        res = bmesh.ops.bevel(bm, geom=rim_edges + list(rset), offset=off, offset_type="OFFSET",
                              segments=EAR_RIM_SEGS, profile=0.5, affect="EDGES", clamp_overlap=False)
        print("ear rim bevel: %d rim edges, %d new verts, rounding up to %.1f mm (flap up to %.1f mm high)" %
              (len(rim_edges), len(res["verts"]), off * 1000, h_max * 1000), flush=True)
        # the rounding at each point follows the flap's local height there (EAR_RIM_LOCAL x the height above the start,
        # up to the full rounding): wide over the top and front of the helix soon after it leaves the head, only the
        # attachment itself stays sharp
        # full rounding all along the rim; only right at its ends, where the flap is too low to hold it, is it limited
        # to EAR_RIM_FIT x the local height (a wider roll there runs into the head)
        # over the top of the ear the rounding fades out (angle around the ear centre: 0 = back, 90 = top, 180 =
        # front): full up to EAR_TOP_FADE[0] deg, blending into the plain rim by EAR_TOP_FADE[1] deg
        for v in res["verts"]:
            c0, h0 = orig[kd.find(v.co)[1]]
            w_ = min(1.0, EAR_RIM_FIT * h0 / off)
            th_ = math.degrees(math.atan2(c0.z - cz, c0.y - cy))
            t_ = min(max((th_ - EAR_TOP_FADE[0]) / (EAR_TOP_FADE[1] - EAR_TOP_FADE[0]), 0.0), 1.0)
            w_ *= 1 - t_ * t_ * (3 - 2 * t_)
            v.co = c0 + (v.co - c0) * max(w_, EAR_RIM_MIN_W)
    return root


def snap_profile(bm, prof_y, z_list):
    """Move the nearest centre-line vertex to each landmark height and put front centre-line verts on the profile."""
    seam = [v for v in bm.verts if v.is_boundary and abs(v.co.x) < 1e-6 and v.co.y < 0.2]
    used = set()
    for z in sorted(z_list):
        cand = sorted((abs(v.co.z - z), i) for i, v in enumerate(seam) if i not in used)
        if not cand or cand[0][0] > 0.008:
            continue
        i = cand[0][1]; used.add(i)
        seam[i].co.z = z
    for v in seam:
        y = prof_y(v.co.z)
        if y is not None and abs(y - v.co.y) < 0.02:
            v.co.y = y
