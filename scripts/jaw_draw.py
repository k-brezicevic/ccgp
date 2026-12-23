"""Draw the jaw line (the lower edge of the jaw, where the face turns under towards the neck) over the head close-ups,
and have it read back into face_landmarks.json (front.jaw, side.jaw; build_jaw.py fits the model's jaw edge to it).

  blender -b --python scripts/jaw_draw.py -- make  [sex]           write the templates and the copies to draw on
  blender -b --python scripts/jaw_draw.py -- read  [sex] [--apply] read the drawings (--apply: store them)
  blender -b --python scripts/jaw_draw.py -- clear [sex]           remove the stored lines

work/jaw_draw/<sex>_front.png and <sex>_side.png are the pictures to draw on: the lower face of the front and side
close-ups, enlarged SCALE times, a 5 mm grid over them (every 1 cm stronger), the model's current jaw edge thin cyan
(jaw_edge(): where its skin turns to face down) and the stored line, if any, thin magenta.
  front: draw the jaw's lower edge from below one ear lobe, round the chin, to below the other ear lobe (or one
         side only, ear lobe to the chin's middle: the model is symmetric, the two sides are averaged).
  side:  draw it from the jaw's angle below the ear lobe, along the jaw's lower edge, to under the chin.
Any strong colour (a paint program's stock red / blue / green / yellow do), one line per picture; save over the same
file as PNG. A picture left undrawn keeps its stored line (or none).

read compares each drawing with its _template.png, so only what was painted counts, and takes the stroke's middle
by direction from a point above it (STAR_N directions over the circle, smoothed). <sex>_front_result.png /
<sex>_side_result.png show the model's edge (cyan), the stored line (magenta) and the new one (thick yellow).
--apply stores them and writes fresh templates; then rebuild from the jaw step: scripts/stages.sh --changed jaw.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu

LMK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")
OUT = os.path.join(C.WORK, "jaw_draw")
SCALE = 2            # template px per photo px
ABOVE, BELOW = 60, 90    # photo px shown above the ear lobe / below the menton
STAR_N = 360         # directions the stroke is sampled in
MIN_PX = 80          # template px: less paint is ignored
EDGE_NZ = -0.7       # jaw_edge(): the skin's normal z where the face turns under (45 deg down)
EDGE_DEG = 3.0       # jaw_edge(): half-width of a station's wedge (degrees)
EDGE_BIN = 0.25      # jaw_edge(): cm, the height bins of a station's profile
KEY = "jaw"
CYAN, MAGENTA, YELLOW = (0.1, 0.95, 1.0), (1.0, 0.2, 0.9), (1.0, 0.95, 0.0)


# ------------------------------------------------------------------ photo <-> world (head.py's mapping)
def maps(sex):
    import head as HEAD
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    hm = HEAD.head_model(sex, lm)
    d = hm["dbg"]
    fm, sm, H = d["front_map"], d["side_map"], lm["H"]
    sf, ss = d["s_front"], d["s_side"]
    M = dict(d=d, face=hm["face"], H=H, sf=sf, ss=ss, hm=hm)
    M["f_px"] = lambda x, z: (fm["cx"] + x / sf, fm["top"] + (H - z) / sf)          # world (x, z) -> front col, row
    M["f_w"] = lambda col, row: ((col - fm["cx"]) * sf, H - (row - fm["top"]) * sf)
    def s_px(y, z):
        cf = (y - sm["yc"]) / ss + sm["off"]
        return ((sm["W"] - 1 - cf) if sm["flipped"] else cf, sm["top"] + (H - z) / ss)
    def s_w(col, row):
        cf = (sm["W"] - 1 - col) if sm["flipped"] else col
        return ((cf - sm["off"]) * ss + sm["yc"], H - (row - sm["top"]) * ss)
    M["s_px"], M["s_w"] = s_px, s_w
    return M


def boxes(sex, M, lm):
    f, s = lm[sex]["front"], lm[sex]["side"]
    r_men_f = M["f_px"](0, M["d"]["z_men"])[1]
    r_men_s = M["s_px"](0, M["d"]["z_men"])[1]
    fb = (int(f["ear_outer_col"][0]) - 10, int(f["ear_bottom_row"]) - ABOVE,
          int(f["ear_outer_col"][1]) + 11, int(r_men_f) + BELOW)
    W = M["d"]["side_map"]["W"]
    cols = [s["ear_back"][0], s["mouth_corner"][0]]
    flip = M["d"]["side_map"]["flipped"]
    c0, c1 = (min(cols) - 30, min(max(cols) + 170, W)) if flip else (max(min(cols) - 170, 0), max(cols) + 30)
    sb = (int(c0), int(s["ear_bottom"][1]) - ABOVE, int(c1), int(r_men_s) + BELOW)
    return {"front": fb, "side": sb}


# ------------------------------------------------------------------ the model's jaw edge
def jaw_edge(P, N, sel, d, face):
    """the skin's jaw edge (cm): per station (an angle about a vertical axis at the ear's y, from the chin's front
    round to the jaw's angle), the highest point below the lips where the skin's normal z drops to EDGE_NZ.
    P, N: positions (cm) and unit normals; sel: the vertices to search (skin). -> (n x 3: x >= 0, y, z) chin first"""
    y_c = face["ear_bottom"][0]
    z_lo = d["z_men"] - 2.5
    z_hi0, z_hi1 = face["lip_bottom"] - 1.0, face["ear_bottom"][1]
    x, y = np.abs(P[:, 0]), P[:, 1]
    ang = np.degrees(np.arctan2(x, y_c - y))
    r = np.hypot(x, y_c - y)
    out = []
    for th in np.arange(0.0, 88.0, 2.0):
        z_hi = z_hi0 + (z_hi1 - z_hi0) * th / 90.0
        w = np.nonzero(sel & (np.abs(ang - th) < EDGE_DEG + 1) & (P[:, 2] > z_lo) & (P[:, 2] < z_hi) & (y < y_c))[0]
        if len(w) < 6:
            continue
        # the outer skin's normal z, position by height (bins of BIN cm, top down)
        zb = np.arange(z_hi, z_lo, -EDGE_BIN)
        prof = []
        for z0 in zb:
            b = w[np.abs(P[w, 2] - z0) < EDGE_BIN]
            if not len(b):
                continue
            b = b[r[b] > r[b].max() - 0.6]
            k = np.exp(-((ang[b] - th) / EDGE_DEG) ** 2)
            prof.append((z0, (k @ N[b, 2]) / k.sum(), (k @ x[b]) / k.sum(), (k @ y[b]) / k.sum()))
        if len(prof) < 4:
            continue
        prof = np.array(prof)
        nz = np.convolve(np.pad(prof[:, 1], 1, mode="edge"), np.ones(3) / 3, mode="valid")
        hit = np.nonzero(nz <= EDGE_NZ)[0]
        if not len(hit) or hit[0] == 0:
            continue
        i = hit[0]
        t = (nz[i - 1] - EDGE_NZ) / max(nz[i - 1] - nz[i], 1e-6)
        p = prof[i - 1] + t * (prof[i] - prof[i - 1])
        out.append((p[2], p[3], p[0], th))
    return np.array(out)


def model_edge(sex, M):
    """the current output mesh's jaw edge (cm, chin first) and the skin selection used"""
    import bpy
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, f"{sex}_base.blend"))
    me = bpy.data.objects[f"{sex}_base"].data
    P, N, sel = mesh_arrays(me)
    return jaw_edge(P, N, sel, M["d"], M["face"])


def mesh_arrays(me):
    """positions (cm), unit vertex normals, skin selection (Head material, no cards / mouth / ear) of a mesh"""
    n = len(me.vertices)
    P = np.array([v.co for v in me.vertices]) * 100
    N = np.array([v.normal for v in me.vertices])
    head = np.zeros(n, bool)
    for p in me.polygons:
        if p.material_index == 0:
            head[list(p.vertices)] = True
    sel = head.copy()
    for k in ("eye", "brow", "lash", "hair", "mouth", "mouth_in", "auricle", "auricle_face"):
        a = me.attributes.get(k)
        if a is not None and a.domain == "POINT":
            v = np.zeros(n); a.data.foreach_get("value", v)
            sel &= v == 0
    return P, N, sel


# ------------------------------------------------------------------ pictures
def line(A, pts, col, r, a=1.0):
    h, w = A.shape[:2]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for s in np.linspace(0, 1, n + 1):
            x, y = int(round(x0 + s * (x1 - x0))), int(round(y0 + s * (y1 - y0)))
            ys, xs = slice(max(y - r, 0), min(y + r + 1, h)), slice(max(x - r, 0), min(x + r + 1, w))
            A[ys, xs] = A[ys, xs] * (1 - a) + np.array(col) * a


def to_t(pts, box):
    return [((c - box[0] + 0.5) * SCALE, (r - box[1] + 0.5) * SCALE) for c, r in pts]


def base_image(sex, view, box, s_cm):
    A = iu.load_rgb(os.path.join(C.REF, sex, f"head_{view}.png"))[box[1]:box[3], box[0]:box[2]]
    A = np.repeat(np.repeat(A, SCALE, 0), SCALE, 1).copy()
    mm = 0.1 / s_cm * SCALE
    for i in range(int(max(A.shape[:2]) / (5 * mm)) + 1):
        a = 0.30 if i % 2 == 0 else 0.12
        p = int(i * 5 * mm)
        A[:, p:p + 1] = A[:, p:p + 1] * (1 - a) + a
        A[p:p + 1] = A[p:p + 1] * (1 - a) + a
    return A


def edge_px(E, M, view):
    """the model's edge (cm) as photo px: front both sides (left to right), side as seen"""
    if view == "front":
        half = [M["f_px"](x, z) for x, _, z, _ in E]
        return [M["f_px"](-x, z) for x, _, z, _ in E[::-1]] + half
    return [M["s_px"](y, z) for _, y, z, _ in E]


def picture(sex, view, box, M, E, stored, new=None):
    A = base_image(sex, view, box, M["sf"] if view == "front" else M["ss"])
    if len(E):
        pts = edge_px(E, M, view)
        if view == "front":
            n = len(E)
            line(A, to_t(pts[:n], box), CYAN, 0, 0.9)
            line(A, to_t(pts[n:], box), CYAN, 0, 0.9)
        else:
            line(A, to_t(pts, box), CYAN, 0, 0.9)
    if stored:
        line(A, to_t(stored, box), MAGENTA, 0, 0.9)
    if new is not None:
        line(A, to_t(new, box), YELLOW, 1, 1.0)
    return A


def make(sex, lm, M=None, E=None):
    os.makedirs(OUT, exist_ok=True)
    M = M or maps(sex)
    E = model_edge(sex, M) if E is None else E
    B = boxes(sex, M, lm)
    for view in ("front", "side"):
        A = picture(sex, view, B[view], M, E, lm[sex][view].get(KEY))
        for name in (f"{sex}_{view}_template.png", f"{sex}_{view}.png"):
            iu.save_rgb(os.path.join(OUT, name), A)
        print(f"jaw_draw: wrote {os.path.join(OUT, sex + '_' + view + '.png')} ({A.shape[1]}x{A.shape[0]}, "
              f"1 square = 5 mm)")


# ------------------------------------------------------------------ reading
def paint(sex, view):
    T = iu.load_rgb(os.path.join(OUT, f"{sex}_{view}_template.png"))
    D = iu.load_rgb(os.path.join(OUT, f"{sex}_{view}.png"))
    if T.shape != D.shape:
        sys.exit(f"jaw_draw: {view}: the drawing is {D.shape[1]}x{D.shape[0]}, the template {T.shape[1]}x"
                 f"{T.shape[0]}: keep the size")
    ch = np.abs(D - T).max(2) > 0.12
    mx, mn = D.max(2), D.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return ch & (sat > 0.45) & (mx > 0.3)


def star_line(m, cx, cy):
    """painted pixels (template px) -> the stroke's middle as a polyline (template px), by direction from (cx, cy)"""
    ys, xs = np.nonzero(m)
    a = np.arctan2(ys - cy, xs - cx)
    r = np.hypot(xs - cx, ys - cy)
    k = np.floor((a + np.pi) / (2 * np.pi) * STAR_N).astype(int) % STAR_N
    med = np.full(STAR_N, np.nan)
    for i in np.unique(k):
        sel = k == i
        if sel.sum() >= 2:
            med[i] = np.median(r[sel])
    ok = ~np.isnan(med)
    if ok.sum() < 5:
        return None
    # the stroke's run of directions: the longest run around the circle (the gap is where nothing was drawn)
    idx = np.nonzero(ok)[0]
    gaps = np.diff(np.r_[idx, idx[0] + STAR_N])
    start = idx[(np.argmax(gaps) + 1) % len(idx)]
    order = [(start + j) % STAR_N for j in range(STAR_N) if ok[(start + j) % STAR_N]]
    rr = med[order]
    w = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2); w /= w.sum()
    rr = np.convolve(np.pad(rr, 4, mode="edge"), w, mode="valid")
    th = (np.array(order) + 0.5) / STAR_N * 2 * np.pi - np.pi
    return list(zip(cx + rr * np.cos(th), cy + rr * np.sin(th)))


def centre(sex, view, lm, box):
    """a point above the line (photo px): front between the mouth corners, side between the ear and the mouth corner
    at the lip line"""
    f, s = lm[sex]["front"], lm[sex]["side"]
    if view == "front":
        c = (np.mean([p[0] for p in f["mouth_corner"]]), f["lip_line_row"])
    else:
        c = ((s["ear_bottom"][0] + s["mouth_corner"][0]) / 2, s["lip_line_row"])
    return (c[0] - box[0] + 0.5) * SCALE, (c[1] - box[1] + 0.5) * SCALE


def read(sex, lm, apply):
    M = maps(sex)
    E = model_edge(sex, M)
    B = boxes(sex, M, lm)
    new = {}
    for view in ("front", "side"):
        if not os.path.exists(os.path.join(OUT, f"{sex}_{view}.png")):
            continue
        m = paint(sex, view)
        if m.sum() < MIN_PX:
            print(f"jaw_draw: {view}: nothing drawn ({int(m.sum())} px)")
            continue
        box = B[view]
        cx, cy = centre(sex, view, lm, box)
        pl = star_line(m, cx, cy)
        if pl is None:
            print(f"jaw_draw: {view}: the stroke is too short")
            continue
        pts = [[round(x / SCALE - 0.5 + box[0], 1), round(y / SCALE - 0.5 + box[1], 1)] for x, y in pl[::2]]
        if view == "front":
            pts.sort(key=lambda p: p[0])
        else:
            pts.sort(key=lambda p: p[0], reverse=M["d"]["side_map"]["flipped"])     # jaw angle -> chin
        new[view] = pts
        s_cm = M["sf"] if view == "front" else M["ss"]
        W = [M["f_w"](*p) if view == "front" else M["s_w"](*p) for p in pts]
        zs = [w[1] for w in W]
        print(f"jaw_draw: {view}: {int(m.sum())} painted px -> {len(pts)} points, z {min(zs):.2f} .. {max(zs):.2f} cm "
              f"(model menton {M['d']['z_men']:.2f})")
        A = picture(sex, view, box, M, E, lm[sex][view].get(KEY), pts)
        iu.save_rgb(os.path.join(OUT, f"{sex}_{view}_result.png"), A)
        print(f"jaw_draw: wrote {os.path.join(OUT, sex + '_' + view + '_result.png')}")
    if not new:
        sys.exit("jaw_draw: nothing to read (draw on work/jaw_draw/<sex>_front.png / _side.png and save over them)")
    if apply:
        for view, pts in new.items():
            lm[sex][view][KEY] = pts
        save(lm)
        make(sex, lm, M, E)
        print("jaw_draw: stored in face_landmarks.json (rebuild: scripts/stages.sh --changed jaw)")


def save(lm):
    with open(LMK, "w", newline="") as fh:
        fh.write(json.dumps(lm, indent=1, ensure_ascii=True))


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    mode = a[0] if a else "make"
    sex = next((x for x in a[1:] if not x.startswith("-")), "female")
    lm = json.load(open(LMK))
    if mode == "make":
        make(sex, lm)
    elif mode == "read":
        read(sex, lm, "--apply" in a)
    elif mode == "clear":
        for view in ("front", "side"):
            lm[sex][view].pop(KEY, None)
        save(lm)
        make(sex, lm)
        print(f"jaw_draw: {sex}: stored jaw lines removed")
