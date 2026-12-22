"""Draw the third eyelid (the lacrimal caruncle with the plica semilunaris) over the front close-up's inner eye
corners, and have its outline read back into face_landmarks.json (front.third_eyelid; build_eyes.py builds it).

  blender -b --python scripts/third_eyelid_draw.py -- make  [sex]           write the template and the copy to draw on
  blender -b --python scripts/third_eyelid_draw.py -- read  [sex] [--apply] read the drawing (--apply: store it)
  blender -b --python scripts/third_eyelid_draw.py -- clear [sex]           remove the stored outline
  blender -b --python scripts/third_eyelid_draw.py -- move  [sex] out [up]  move the stored outline (mm; out: towards
                                                                          the iris, negative: towards the nose)

work/third_eyelid_draw/<sex>_corners.png is the picture to draw on: both inner corners of the front close-up (as in
the photo), enlarged SCALE times, a 1 mm grid over it (every 5th line stronger) through the inner corner (marked with
a small white cross: the model's inner corner, where the traced lid margins meet), the traced margins thin white, and
the stored outline, if any, thin cyan. Draw the third eyelid's outline round the pink lobe in any strong colour (a
paint program's stock red / blue / green / yellow do) as a closed line, or fill it in; on one corner or both; and
save over the same file as PNG.

read compares the drawing with <sex>_corners_template.png, so only what was painted counts. Per corner it takes the
shape's outline (a closed line: its middle; a filled shape: its edge) by direction from the shape's middle (OUTLINE_N
directions, smoothed), in mm from the inner corner (out towards the iris, up). Drawn on both corners, the two are
averaged (the model is symmetric); on one, both take it. <sex>_corners_result.png shows the stored outline (thin
cyan) and the new (thick yellow). --apply stores it and writes fresh templates; then rebuild the eyes:
scripts/stages.sh --changed eyes. With no outline stored for either sex there is no third eyelid; with one for only
one sex, both take it.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu
from lid_draw import scale_cm, LMK

OUT = os.path.join(C.WORK, "third_eyelid_draw")
SCALE = 14           # template px per photo px
NOSE, IRIS, VERT = 14, 28, 16   # photo px shown from the inner corner: towards the nose, towards the iris, up / down
GAP = 40             # template px between the two corners
OUTLINE_N = 48       # directions the outline is sampled in
CLOSE_PX = 4         # template px: gaps up to about twice this in a drawn line are closed
MIN_PX = 60          # template px: less paint on a corner is ignored
KEY = "third_eyelid"


def corners(tr):
    """per eye (photo order, left first): inner corner (col, row), the direction towards the iris in columns (+1/-1),
    the window (c0, r0, c1, r1, photo px)"""
    ends = [p[0] for eye in tr["upper"] for p in (eye[0], eye[-1])]
    mid = np.mean(ends)
    out = []
    for eye in tr["upper"]:
        cc, rc = eye[0]                                       # inner -> outer
        so = 1 if np.mean([p[0] for p in eye]) > mid else -1
        c0, c1 = (cc - NOSE, cc + IRIS) if so > 0 else (cc - IRIS, cc + NOSE)
        out.append(dict(cc=cc, rc=rc, so=so, box=(int(round(c0)), int(round(rc - VERT)), int(round(c1)), int(round(rc + VERT)))))
    return sorted(out, key=lambda d: d["cc"])


def line(A, pts, col, r, a=1.0, xr=None):
    """a polyline (template px), drawn only inside A (and columns xr = (x0, x1), if given)"""
    h, w = A.shape[:2]
    lo, hi = xr if xr else (0, w)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, n + 1):
            x, y = int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0)))
            if lo <= x < hi and 0 <= y < h:
                ys, xs = slice(max(y - r, 0), min(y + r + 1, h)), slice(max(x - r, lo), min(x + r + 1, hi))
                A[ys, xs] = A[ys, xs] * (1 - a) + np.array(col) * a


def up(a, k):
    """bilinear upscale k times"""
    h, w = a.shape[:2]
    y = (np.arange(h * k) + 0.5) / k - 0.5
    x = (np.arange(w * k) + 0.5) / k - 0.5
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2); x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    fy = np.clip(y - y0, 0, 1)[:, None, None]; fx = np.clip(x - x0, 0, 1)[None, :, None]
    a00, a01, a10, a11 = a[y0][:, x0], a[y0][:, x0 + 1], a[y0 + 1][:, x0], a[y0 + 1][:, x0 + 1]
    return (a00 * (1 - fx) + a01 * fx) * (1 - fy) + (a10 * (1 - fx) + a11 * fx) * fy


def layout(cs):
    """per corner its panel's left edge in the template, and the template's size"""
    x, xs = 0, []
    for d in cs:
        xs.append(x)
        x += (d["box"][2] - d["box"][0]) * SCALE + GAP
    h = max((d["box"][3] - d["box"][1]) * SCALE for d in cs)
    return xs, (h, x - GAP)


def to_t(d, x0, col, row):
    return x0 + (col - d["box"][0] + 0.5) * SCALE, (row - d["box"][1] + 0.5) * SCALE


def from_mm(d, x0, P, s_mm):
    """outline points (out, up mm) -> template px"""
    return [to_t(d, x0, d["cc"] + d["so"] * o / s_mm, d["rc"] - u / s_mm) for o, u in P]


def base_image(sex, tr, s_mm):
    cs = corners(tr)
    xs, (H, W) = layout(cs)
    A = np.ones((H, W, 3)) * 0.15
    img = iu.load_rgb(os.path.join(C.REF, sex, "head_front.png"))
    mm = SCALE / s_mm                                          # template px per mm
    for d, x0 in zip(cs, xs):
        c0, r0, c1, r1 = d["box"]
        P = np.clip(up(img[r0:r1, c0:c1], SCALE), 0, 1)
        ox, oy = to_t(d, 0, d["cc"], d["rc"])
        for axis, o, n in ((1, ox, P.shape[1]), (0, oy, P.shape[0])):
            for i in range(-int(o / mm) - 1, int((n - o) / mm) + 2):
                q = int(round(o + i * mm))
                if 0 <= q < n:
                    a = 0.28 if i % 5 == 0 else 0.10
                    sl = (slice(None), slice(q, q + 1)) if axis == 1 else (slice(q, q + 1),)
                    P[sl] = P[sl] * (1 - a) + a
        A[:P.shape[0], x0:x0 + P.shape[1]] = P
        for k in ("upper", "lower"):                          # the traced margins
            for eye in tr[k]:
                if abs(eye[0][0] - d["cc"]) < 1e-6:
                    line(A, [to_t(d, x0, c, r) for c, r in eye], (1, 1, 1), 0, 0.6, (x0, x0 + P.shape[1]))
        cx, cy = to_t(d, x0, d["cc"], d["rc"])                # the inner corner
        line(A, [(cx - 10, cy), (cx + 10, cy)], (1, 1, 1), 1, 0.9)
        line(A, [(cx, cy - 10), (cx, cy + 10)], (1, 1, 1), 1, 0.9)
    return A, cs, xs


def draw_outline(A, cs, xs, P, s_mm, col, r, a):
    for d, x0 in zip(cs, xs):
        pts = from_mm(d, x0, P, s_mm)
        line(A, pts + pts[:1], col, r, a, (x0, x0 + (d["box"][2] - d["box"][0]) * SCALE))


def make(sex, lm):
    os.makedirs(OUT, exist_ok=True)
    s_mm = scale_cm(sex) * 10
    A, cs, xs = base_image(sex, lm[sex]["front"]["eye_trace"], s_mm)
    if lm[sex]["front"].get(KEY):
        draw_outline(A, cs, xs, lm[sex]["front"][KEY], s_mm, (0, 0.9, 1), 0, 0.8)
    for name in (f"{sex}_corners_template.png", f"{sex}_corners.png"):
        iu.save_rgb(os.path.join(OUT, name), A)
    print(f"third_eyelid_draw: wrote {os.path.join(OUT, sex + '_corners.png')} ({A.shape[1]}x{A.shape[0]},"
          f" 1 square = 1 mm)")


def fill_holes(M):
    """M with its enclosed holes filled (what the border can't reach through unpainted pixels)"""
    out = np.zeros_like(M)
    out[0], out[-1], out[:, 0], out[:, -1] = ~M[0], ~M[-1], ~M[:, 0], ~M[:, -1]
    while True:
        g = out.copy()
        g[1:] |= out[:-1]; g[:-1] |= out[1:]; g[:, 1:] |= out[:, :-1]; g[:, :-1] |= out[:, 1:]
        g &= ~M
        if (g == out).all():
            return ~out
        out = g


def outline(M):
    """a painted shape (template px mask) -> its outline: OUTLINE_N points (x, y) by direction from its middle"""
    Md = M.copy()                                             # small gaps in a drawn line closed first
    for _ in range(CLOSE_PX):
        g = Md.copy()
        g[1:] |= Md[:-1]; g[:-1] |= Md[1:]; g[:, 1:] |= Md[:, :-1]; g[:, :-1] |= Md[:, 1:]
        Md = g
    R = fill_holes(Md)
    closed = R.sum() > 1.5 * Md.sum()                         # a closed line round it (else: filled in)
    ys, xs = np.nonzero(R)
    m = np.array([xs.mean(), ys.mean()])
    ys, xs = np.nonzero(M if closed else R)
    ang = np.arctan2(ys - m[1], xs - m[0])
    rad = np.hypot(xs - m[0], ys - m[1])
    b = ((ang + np.pi) / (2 * np.pi) * OUTLINE_N).astype(int) % OUTLINE_N
    r = np.full(OUTLINE_N, np.nan)
    for i in range(OUTLINE_N):
        if (b == i).any():
            r[i] = rad[b == i].mean() if closed else rad[b == i].max() + 0.5
    ok = ~np.isnan(r)
    if ok.sum() < OUTLINE_N / 2:
        return None, closed
    ph = -np.pi + (np.arange(OUTLINE_N) + 0.5) * 2 * np.pi / OUTLINE_N
    r = np.interp(ph, ph[ok], r[ok], period=2 * np.pi)
    k = np.array([1, 2, 1], float); k /= k.sum()
    r = np.convolve(np.concatenate([r[-1:], r, r[:1]]), k, mode="valid")
    return np.stack([m[0] + r * np.cos(ph), m[1] + r * np.sin(ph)], 1), closed


def read(sex, lm, apply):
    tr = lm[sex]["front"]["eye_trace"]
    s_mm = scale_cm(sex) * 10
    T = iu.load_rgb(os.path.join(OUT, f"{sex}_corners_template.png"))
    D = iu.load_rgb(os.path.join(OUT, f"{sex}_corners.png"))
    if T.shape != D.shape:
        sys.exit(f"third_eyelid_draw: the drawing is {D.shape[1]}x{D.shape[0]}, the template {T.shape[1]}x{T.shape[0]}:"
                 " keep the size")
    mx, mn = D.max(2), D.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    paint = (np.abs(D - T).max(2) > 0.12) & (sat > 0.5) & (mx > 0.35)
    cs = corners(tr)
    xs, _ = layout(cs)
    shapes = []
    for d, x0 in zip(cs, xs):
        w = (d["box"][2] - d["box"][0]) * SCALE
        M = np.zeros_like(paint)
        M[:, x0:x0 + w] = paint[:, x0:x0 + w]
        side = "left" if d is cs[0] else "right"
        if M.sum() < MIN_PX:
            print(f"  {side} corner: nothing drawn")
            continue
        P, closed = outline(M)
        if P is None:
            print(f"  {side} corner: the shape doesn't go round its middle, ignored")
            continue
        col = d["box"][0] + (P[:, 0] - x0) / SCALE - 0.5
        row = d["box"][1] + P[:, 1] / SCALE - 0.5
        Q = np.stack([d["so"] * (col - d["cc"]), -(row - d["rc"])], 1) * s_mm
        if d["so"] < 0:                                       # the same directions on both (out = the iris side)
            Q = Q[np.argsort(np.arctan2(Q[:, 1] - Q[:, 1].mean(), Q[:, 0] - Q[:, 0].mean()))]
        shapes.append(Q)
        print(f"  {side} corner: {'a closed line' if closed else 'a filled shape'}, {extent(Q)}")
    if not shapes:
        sys.exit("third_eyelid_draw: no outline found (draw round the third eyelid in a strong colour and save over"
                 " the same file)")
    P = resample(shapes[0]) if len(shapes) == 1 else np.mean([resample(q) for q in shapes], 0)
    print(f"third_eyelid_draw: {'both corners averaged' if len(shapes) > 1 else 'both corners take it'}: {extent(P)}")
    A, cs, xs = base_image(sex, tr, s_mm)
    if lm[sex]["front"].get(KEY):
        draw_outline(A, cs, xs, lm[sex]["front"][KEY], s_mm, (0, 0.9, 1), 0, 0.8)
    draw_outline(A, cs, xs, P.tolist(), s_mm, (1, 0.95, 0), 1, 1.0)
    iu.save_rgb(os.path.join(OUT, f"{sex}_corners_result.png"), A)
    print(f"third_eyelid_draw: wrote {os.path.join(OUT, sex + '_corners_result.png')}")
    if apply:
        lm[sex]["front"][KEY] = [[round(float(o), 3), round(float(u), 3)] for o, u in P]
        store(lm)
        make(sex, lm)
        print("third_eyelid_draw: stored in face_landmarks.json (rebuild: scripts/stages.sh --changed eyes)")


def resample(Q):
    """an outline (out, up mm) -> OUTLINE_N points at even directions from its middle"""
    m = Q.mean(0)
    ang = np.arctan2(Q[:, 1] - m[1], Q[:, 0] - m[0])
    rad = np.hypot(Q[:, 0] - m[0], Q[:, 1] - m[1])
    o = np.argsort(ang)
    ph = -np.pi + (np.arange(OUTLINE_N) + 0.5) * 2 * np.pi / OUTLINE_N
    r = np.interp(ph, ang[o], rad[o], period=2 * np.pi)
    return np.stack([m[0] + r * np.cos(ph), m[1] + r * np.sin(ph)], 1)


def extent(Q):
    return (f"{max(-Q[:, 0].min(), 0):.2f} mm in from the corner, {Q[:, 0].max():.2f} mm out towards the iris,"
            f" {Q[:, 1].max():.2f} mm up, {-Q[:, 1].min():.2f} mm down")


def store(lm):
    with open(LMK, "w", newline="") as fh:
        fh.write(json.dumps(lm, indent=1, ensure_ascii=True))


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    mode = a[0] if a else "make"
    sex = next((x for x in a[1:] if not x.startswith("-")), "female")
    lm = json.load(open(LMK))
    if "eye_trace" not in lm[sex]["front"]:
        sys.exit(f"third_eyelid_draw: {sex} has no front.eye_trace")
    if mode == "make":
        make(sex, lm)
    elif mode == "move":
        o = lm[sex]["front"].get(KEY)
        if not o:
            sys.exit(f"third_eyelid_draw: {sex} has no stored outline")
        nums = [float(x) for x in a[1:] if x.lstrip("-").replace(".", "", 1).isdigit()]
        d = (nums + [0.0, 0.0])[:2]
        P = np.array(o) + d
        lm[sex]["front"][KEY] = [[round(float(x), 3), round(float(y), 3)] for x, y in P]
        store(lm)
        make(sex, lm)
        print(f"third_eyelid_draw: moved {d[0]:+.2f} mm out, {d[1]:+.2f} mm up: {extent(P)}"
              " (rebuild: scripts/stages.sh --changed eyes)")
    elif mode == "clear":
        lm[sex]["front"].pop(KEY, None)
        store(lm)
        make(sex, lm)
        print("third_eyelid_draw: removed (rebuild: scripts/stages.sh --changed eyes)")
    else:
        read(sex, lm, "--apply" in a)
