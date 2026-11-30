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
import numpy as np
from mathutils import Vector

CM = 0.01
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


def assign_closed(loop, cx, cz, fn, coords=None, anchor_top=False):
    """Map loop verts to fn(t) (closed curve), keeping their angular order around (cx, cz) and spacing
    them evenly in t. anchor_top: the vertex nearest the top of the centre line gets t = pi/2 exactly."""
    n = len(loop)
    co = coords or (lambda v: (v.co.x, v.co.z))
    pts = [co(v) for v in loop]
    ang = np.array([math.atan2(p[1] - cz, p[0] - cx) for p in pts])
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
    for loop, (fn, recess) in zip(loops, shapes):
        for v in loop:
            x, z = fn(tmap[v])
            if abs(x) < 1e-5:
                x = 0.0
            v.co = Vector((x, surf_y(x, z) + recess, z))
    inner = interior_verts(region, loops[-1])
    mid = {v for v in inner if abs(v.co.x) < 1e-5}
    relax(inner, iters=10, factor=0.6, fixed=loops[-1])
    for v in inner:   # closed mouth: squeeze toward the lip line and tuck inward
        v.co.z = zl + (v.co.z - zl) * 0.3
        if v in mid:
            v.co.x = 0.0
        v.co.y = surf_y(v.co.x, zl) + 0.004
    feat = set().union(*map(set, loops), inner)
    relax(list(ring_neighbours(loops[0], feat, 2)), iters=3, factor=0.35, project=project)
    return loops, inner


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
        loc = bvh.ray_cast(Vector((x, y, z_sub - 0.004)), Vector((0, 0, 1)))[0]
        return loc

    # nostril centre: on the underside, ~55% out to the wing, 35% of the way from subnasale to the tip
    xn, yn = xa * 0.55, y_sub + 0.38 * (y_tip - y_sub)
    hit = underside(xn, yn)
    zn = hit.z if hit is not None else z_sub + 0.002
    Pn = Vector((xn, yn, zn))
    # wing centre: on the side of the nose, just inside the outer wing edge
    ya = bvh.ray_cast(Vector((xa * 0.8, 0.0, za + 0.003)), Vector((0, -1, 0)))[0]
    Pa = Vector((xa * 0.8, ya.y if ya is not None else yn, za + 0.003))
    C = (Pa + Pn) / 2
    N = Vector((0.3, -0.68, -0.68)).normalized()        # outward: 45 deg forward-down, a bit out
    U = (Vector((1, 0, 0)) - N * N.x).normalized()        # across (toward the cheek)
    V = N.cross(U).normalized()                          # roughly toward the tip / up
    R = max((Pa - Pn).length * 0.5 + 0.0042, 0.0075)
    exc = set(exclude)
    # densify the nose area once, symmetric about x=0 so the full head stays mirror-identical
    near = [f for f in bm.faces
            if (Vector((abs(f.calc_center_median().x), f.calc_center_median().y, f.calc_center_median().z)) - C).length < R * 1.9]
    if near:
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

    def inside(f):
        c = f.calc_center_median()
        return ((c - C).length < R and c.x > 0.0035 and c.z > z_sub - 0.0015
                and not any(v in exc for v in f.verts))
    region = fill_region([f for f in bm.faces if inside(f)])
    region = [f for f in region if not any(v in exc for v in f.verts)]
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

    def to_surface(u, v, push=0.0):
        p = C + U * u + V * v
        loc = bvh.ray_cast(p + N * 0.02, -N)[0]
        if loc is None:
            loc = bvh.find_nearest(p)[0]
        return loc - N * push

    fn0 = onplane(C, R * 0.95, R * 0.95)
    s0 = fit_scale(loops[0], tmap, fn0, 0.0, 0.0, coords=pl)
    shapes = [(scaled(fn0, s0, 0.0, 0.0), 0.0),
              (onplane(C.lerp(Pn, 0.25), R * 0.72, R * 0.7), 0.0008),     # alar crease (wing outline)
              (onplane(Pn, 0.235 * xa, 0.31 * xa), 0.0),                 # nostril rim (scaled to nose width)
              (onplane(Pn, 0.145 * xa, 0.20 * xa), 0.0012)]              # nostril opening
    for loop, (fn, push) in zip(loops, shapes):
        for v in loop:
            u, w = fn(tmap[v])
            v.co = to_surface(u, w, push)
    inner = interior_verts(region, loops[-1])
    relax(inner, iters=10, factor=0.6, fixed=loops[-1])
    rim_c = sum((v.co for v in loops[-1]), Vector()) / len(loops[-1])
    up = Vector((0.0, 0.25, 1.0)).normalized()            # nostril cavity goes up into the nose
    for v in inner:
        d = (v.co - rim_c).length
        v.co = rim_c.lerp(v.co, 0.6) + up * (0.0055 * max(0.2, 1 - d / 0.004))
    feat = set().union(*map(set, loops), inner)
    relax(list(ring_neighbours(loops[0], feat | exc, 1)), iters=2, factor=0.3, project=project)
    return loops, inner


def build_ear(bm, face, hx_at, project):
    yt, zt = face["ear_top"]; yb, zb = face["ear_bottom"]
    ybk, _ = face["ear_back"]; yf, _ = face["ear_front"]
    cy, cz = (ybk + yf) / 2 * CM, (zt + zb) / 2 * CM
    hz, hy = (zt - zb) / 2 * CM, (ybk - yf) / 2 * CM
    tilt = math.atan2((yt - yb) * CM, (zt - zb) * CM)       # top leans back (+y)
    ct, st = math.cos(tilt), math.sin(tilt)
    def local(y, z):   # -> (u across (+back), w up)
        dy, dz = y - cy, z - cz
        return dy * ct - dz * st, dy * st + dz * ct
    def world(u, w):
        return cy + u * ct + w * st, cz - u * st + w * ct
    def inside(p):
        u, w = local(p.y, p.z)
        return p.x > 0.02 and (u / (hy * 0.9)) ** 2 + (w / (hz * 0.92)) ** 2 < 1
    region = fill_region([f for f in bm.faces if inside(f.calc_center_median())])
    if not region:
        return None
    loops = inset_loops(bm, region, 1, 0.0015)
    lc = lambda v: local(v.co.y, v.co.z)
    def eshape(t, s):   # ear outline: egg shape, wide helix at the top, narrower lobe
        c, sn = math.cos(t), math.sin(t)
        return hy * s * c * (1.0 if sn > 0 else 0.72 + 0.28 * (1 + sn)), hz * s * sn
    # patch boundary and root ring onto ellipses on the head surface
    tmap = loop_params(loops, 0, 0, coords=lc)
    for loop, sc in ((loops[0], 0.95), (loops[1], 0.82)):
        for v in loop:
            t = tmap[v]
            y, z = world(*eshape(t, sc))
            v.co = project(Vector((v.co.x + 0.01, y, z)), v)
    root = loops[1]
    ext = bmesh.ops.extrude_face_region(bm, geom=region)
    bmesh.ops.delete(bm, geom=region, context="FACES")
    rs = set(root)
    cap = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMFace) and all(v not in rs for v in g.verts)]
    rim = region_boundary(cap)
    x_base = sum(v.co.x for v in root) / len(root)
    p_back = max(face["ear_out"] * CM - hx_at(cz / CM) * CM, 0.008)
    p_front = 0.003
    def protr(u):
        t = min(max((u / hy + 1) / 2, 0), 1)
        return p_front + (p_back - p_front) * t ** 1.3
    for v in rim:     # inherit t from the root vertex it was extruded from
        src = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in rs]
        tmap[v] = tmap[src[0]] if src else math.atan2(lc(v)[1] / hz, lc(v)[0] / hy)
    for v in rim:
        t = tmap[v]
        u, w = eshape(t, 1.0)
        y, z = world(u, w)
        v.co = Vector((x_base + protr(u), y, z))
    rim_outer, ring2 = inset_loops(bm, cap, 1, 0.0035)
    for v in rim_outer:   # rim is on the ear ellipse already: recover t from its position
        u, w = lc(v)
        tmap[v] = math.atan2(w / hz, u / hy)
    rim_s = set(rim_outer)
    rim = rim_outer
    for v in ring2:
        src = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in rim_s]
        t = tmap[src[0]] if src else math.atan2(lc(v)[1] / hz, lc(v)[0] / hy)
        u, w = eshape(t, 0.73)
        y, z = world(u, w)
        v.co = Vector((x_base + protr(eshape(t, 1.0)[0]) * 0.8 + 0.001, y, z))
    bowl = interior_verts(cap, ring2)
    relax(bowl, iters=8, factor=0.6, fixed=ring2)
    for v in bowl:
        u, _ = local(v.co.y, v.co.z)
        v.co.x = x_base + 0.003 + protr(u) * 0.3
    feat = set(loops[1]) | set(rim) | set(ring2) | set(bowl)
    relax(list(ring_neighbours(loops[0], feat, 2)), iters=4, factor=0.5, project=project)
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
