"""Draw the eye-area lines you want over the front close-up, and have them read back into face_landmarks.json.

  blender -b --python scripts/lid_draw.py -- make  [sex]           write the template and the copy to draw on
  blender -b --python scripts/lid_draw.py -- read  [sex] [--apply] read the drawing (--apply: store it)

(male: only the margins, red upper / blue lower, act on the model; build_eyes.TRACE_RINGS)

work/lid_draw/<sex>_eyes.png is the picture to draw on: both eyes of the front close-up, enlarged SCALE times, a
1 mm grid over it (every 5th line stronger), the current traced lines of front.eye_trace drawn thin, and the
17 points of each lid margin numbered from the inner corner. Draw in any paint program, in the colour of the
line to change (COLOURS: only the hue counts, so a program's stock red / blue / green / yellow / purple do),
over one eye or both, the whole line or just the part to change, and save over the same file as PNG.

read compares the drawing with <sex>_eyes_template.png, so only what was painted counts; takes each stroke's
middle per column, and turns it into a shift of the traced line (in rows, by the position between the eye
corners), eased out over TAPER px past the stroke's ends. The model is symmetric (both eyes' traces averaged): drawn
on one eye, the other takes that eye's new line shape between its own corners where the stroke acts (a shift alone
left its own bumps, which averaged half the drawn bends away); drawn on both, the mean shift goes onto both. The corners
stay where they are (the shift eases out over CORNER_PIN px towards them): a stroke moves a line between them. <sex>_eyes_result.png shows the old lines (thin) and the new (thick).
"""
import sys, os, json, colorsys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu

LMK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")
OUT = os.path.join(C.WORK, "lid_draw")
SCALE = 6            # template px per photo px
PAD = 14             # photo px around the traced lines
TAPER = 4.0          # photo px over which a stroke's shift eases out past its ends
SMOOTH = 1.0         # photo px: Gaussian over the stroke's middle line (hand jitter)
MIN_SPAN = 3.0       # photo px: shorter strokes are ignored
HUE_TOL = 22         # degrees
CORNER_PIN = 6.0     # photo px: the shift eases to none at the eye corners over this (a stroke ending short of or
                     # past a corner moved the corner itself, and with it the other lid's end)
# line -> (hue in degrees, colour drawn on the template)
COLOURS = {"upper": (0, (1, 0, 0)), "lower": (235, (0.1, 0.2, 1)), "crease": (125, (0, 0.85, 0.2)),
           "lower_lash": (58, (1, 0.95, 0)), "fold": (300, (0.8, 0.2, 0.85))}
DIGITS = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
          "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001010010010",
          "8": "111101111101111", "9": "111101111001111"}


def crop_box(tr):
    P = np.array([p for v in tr.values() for eye in v for p in eye])
    return (int(P[:, 0].min()) - PAD, int(P[:, 1].min()) - PAD, int(P[:, 0].max()) + PAD + 1, int(P[:, 1].max()) + PAD + 1)


def to_t(col, row, box):
    return (col - box[0] + 0.5) * SCALE, (row - box[1] + 0.5) * SCALE


def line(A, pts, col, r, a=1.0):
    h, w = A.shape[:2]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for s in np.linspace(0, 1, n + 1):
            x, y = int(round(x0 + s * (x1 - x0))), int(round(y0 + s * (y1 - y0)))
            ys, xs = slice(max(y - r, 0), min(y + r + 1, h)), slice(max(x - r, 0), min(x + r + 1, w))
            A[ys, xs] = A[ys, xs] * (1 - a) + np.array(col) * a


def number(A, n, x, y, col, k=2):
    for i, ch in enumerate(str(n)):
        g = np.array(list(DIGITS[ch]), int).reshape(5, 3)
        for r, c in zip(*np.nonzero(g)):
            yy, xx = int(y + r * k), int(x + (i * 4 + c) * k)
            if 0 <= yy < A.shape[0] - k and 0 <= xx < A.shape[1] - k:
                A[yy:yy + k, xx:xx + k] = col


def base_image(sex, box, s_cm):
    A = iu.load_rgb(os.path.join(C.REF, sex, "head_front.png"))[box[1]:box[3], box[0]:box[2]]
    A = np.repeat(np.repeat(A, SCALE, 0), SCALE, 1).copy()
    mm = 0.1 / s_cm * SCALE                                    # template px per mm
    for i in range(int(A.shape[1] / mm) + 1):
        a = 0.28 if i % 5 == 0 else 0.10
        x = int(i * mm); A[:, x:x + 1] = A[:, x:x + 1] * (1 - a) + a
    for i in range(int(A.shape[0] / mm) + 1):
        a = 0.28 if i % 5 == 0 else 0.10
        y = int(i * mm); A[y:y + 1] = A[y:y + 1] * (1 - a) + a
    return A


def draw_trace(A, tr, box, r, a, numbers):
    for k, (_, col) in COLOURS.items():
        for eye in tr[k]:
            line(A, [to_t(c, rw, box) for c, rw in eye], col, r, a)
    if numbers:
        for k, dy in (("upper", -22), ("lower", 10)):
            for eye in tr[k]:
                for i, (c, rw) in enumerate(eye):
                    x, y = to_t(c, rw, box)
                    A[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3] = (1, 1, 1)
                    number(A, i + 1, x - (3 if i < 9 else 7), y + dy, (1, 1, 1))


def scale_cm(sex):
    import head as HEAD
    return HEAD.head_model(sex, json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json"))))["dbg"]["s_front"]


def make(sex, tr, s_cm):
    os.makedirs(OUT, exist_ok=True)
    box = crop_box(tr)
    A = base_image(sex, box, s_cm)
    draw_trace(A, tr, box, 0, 0.75, True)
    for name in (f"{sex}_eyes_template.png", f"{sex}_eyes.png"):
        iu.save_rgb(os.path.join(OUT, name), A)
    print(f"lid_draw: wrote {os.path.join(OUT, sex + '_eyes.png')} ({A.shape[1]}x{A.shape[0]}, 1 square = 1 mm)")


def strokes(sex, box):
    T = iu.load_rgb(os.path.join(OUT, f"{sex}_eyes_template.png"))
    D = iu.load_rgb(os.path.join(OUT, f"{sex}_eyes.png"))
    if T.shape != D.shape:
        sys.exit(f"lid_draw: the drawing is {D.shape[1]}x{D.shape[0]}, the template {T.shape[1]}x{T.shape[0]}: keep the size")
    ch = np.abs(D - T).max(2) > 0.12
    mx, mn = D.max(2), D.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = D[..., 0], D[..., 1], D[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    paint = ch & (sat > 0.5) & (mx > 0.35)
    out, used = {}, np.zeros_like(paint)
    for k, (h0, _) in COLOURS.items():
        m = paint & (np.abs((hue - h0 + 180) % 360 - 180) < HUE_TOL)
        used |= m
        ys, xs = np.nonzero(m)
        if len(xs):
            out[k] = (xs / SCALE - 0.5 + box[0], ys / SCALE - 0.5 + box[1])     # photo cols, rows
    return out, int(ch.sum()), int((paint & ~used).sum())


def corner_frame(L):
    """points (|x|, row) -> t along the corner line (-1..1 from the first to the last point), offset across it (px),
    and the frame (centre, along, across, half-length)"""
    p0, p1 = L[0], L[-1]
    u = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-u[1], u[0]])
    a = np.linalg.norm(p1 - p0) / 2; c = (p0 + p1) / 2
    return ((L - c) @ u) / a, (L - c) @ n, (c, u, n, a)


def midline(cols, rows, lo, hi):
    """a stroke's pixels inside columns lo..hi -> (cols, rows) of its middle, 4 samples per photo px, smoothed"""
    m = (cols >= lo) & (cols <= hi)
    if m.sum() < 4 or np.ptp(cols[m]) < MIN_SPAN:
        return None
    g = np.arange(cols[m].min(), cols[m].max() + 1e-6, 0.25)
    i = np.clip(np.round((cols[m] - g[0]) / 0.25).astype(int), 0, len(g) - 1)
    n = np.bincount(i, minlength=len(g)); s = np.bincount(i, rows[m], minlength=len(g))
    ok = n > 0
    y = np.interp(g, g[ok], s[ok] / n[ok])
    w = np.exp(-0.5 * (np.arange(-12, 13) * 0.25 / SMOOTH) ** 2)
    y = np.convolve(np.pad(y, 12, mode="edge"), w / w.sum(), mode="valid")
    return g, y


def read(sex, lm, apply):
    tr = lm[sex]["front"]["eye_trace"]
    box = crop_box(tr)
    S, changed, odd = strokes(sex, box)
    print(f"lid_draw: {changed} changed px, {odd} painted px in no line's colour")
    if not S:
        sys.exit("lid_draw: no strokes found (draw in a line's colour and save over the same file)")
    s_cm = scale_cm(sex)
    mid = np.mean([p[0] for eye in tr["upper"] for p in (eye[0], eye[-1])])
    new = json.loads(json.dumps(tr))
    tt = np.linspace(0, 1, 17)
    for k, (cols, rows) in S.items():
        shifts, drawn = [], []
        for e, eye in enumerate(tr[k]):
            ec, er = np.array(eye).T                                  # inner -> outer
            lo, hi = min(ec[0], ec[-1]), max(ec[0], ec[-1])
            side = (cols < mid) == (ec[0] < mid)
            ml = midline(cols[side], rows[side], lo, hi)
            if ml is None:
                continue
            g, y = ml
            o = np.argsort(ec)
            d = y - np.interp(g, ec[o], er[o])                        # shift along the stroke
            pc = ec                                                   # the 17 points' columns
            dd = np.interp(pc, g, d)                                  # held past the ends ...
            out = np.maximum(np.maximum(g[0] - pc, pc - g[-1]), 0)
            dd = dd * np.where(out < TAPER, 0.5 + 0.5 * np.cos(np.pi * out / TAPER), 0)   # ... and eased out
            pin = np.clip(np.minimum(np.abs(pc - ec[0]), np.abs(pc - ec[-1])) / CORNER_PIN, 0, 1)
            dd = dd * pin * pin * (3 - 2 * pin)                       # the corners stay
            shifts.append(dd)
            drawn.append(e)
            print(f"  {k}, eye {e}: stroke over points {1 + int(np.argmin(abs(pc - (g[0] if ec[0] < ec[-1] else g[-1]))))}"
                  f"-{1 + int(np.argmin(abs(pc - (g[-1] if ec[0] < ec[-1] else g[0]))))},"
                  f" shift up to {abs(dd).max() * s_cm * 10:.2f} mm ({dd[np.argmax(abs(dd))]:+.1f} px)")
        if not shifts:
            print(f"  {k}: stroke too short, ignored")
            continue
        if len(drawn) == 1:                   # drawn on one eye: the other takes its shape (in its own corners)
            e = drawn[0]
            for p, v in zip(new[k][e], shifts[0]):
                p[1] = round(p[1] + float(v), 1)
            o = 1 - e
            src, dst = np.array(new[k][e], float), np.array(tr[k][o], float)
            src[:, 0] = np.abs(src[:, 0] - mid); dst[:, 0] = np.abs(dst[:, 0] - mid)
            (ts, zs, _), (td, zd, (c, u, n, a)) = corner_frame(src), corner_frame(dst)
            wt = np.clip(np.abs(shifts[0]) / max(np.abs(shifts[0]).max(), 1e-9) * 4, 0, 1)   # where the stroke acts
            zn = zd + wt * (np.interp(td, ts, zs) * a / corner_frame(src)[2][3] - zd)
            q = c + np.outer(td * a, u) + np.outer(zn, n)
            side = 1 if np.mean(np.array(tr[k][o])[:, 0]) > mid else -1
            new[k][o] = [[round(float(mid + side * x), 1), round(float(y), 1)] for x, y in q]
            print(f"  {k}: the other eye takes the drawn shape (between its own corners)")
        else:
            dd = np.mean(shifts, 0)
            for eye in new[k]:
                for p, v in zip(eye, dd):
                    p[1] = round(p[1] + float(v), 1)
    for e in range(2):                                                # the two margins meet at the corners
        for i in (0, -1):
            r = round((new["upper"][e][i][1] + new["lower"][e][i][1]) / 2, 1)
            new["upper"][e][i][1] = new["lower"][e][i][1] = r
    A = base_image(sex, box, s_cm)
    draw_trace(A, tr, box, 0, 0.6, False)
    draw_trace(A, new, box, 1, 1.0, False)
    iu.save_rgb(os.path.join(OUT, f"{sex}_eyes_result.png"), A)
    print(f"lid_draw: wrote {os.path.join(OUT, sex + '_eyes_result.png')}")
    if apply:
        lm[sex]["front"]["eye_trace"] = new
        with open(LMK, "w", newline="") as fh:
            fh.write(json.dumps(lm, indent=1, ensure_ascii=True))
        make(sex, new, s_cm)
        print("lid_draw: stored in face_landmarks.json (rebuild: scripts/stages.sh --changed eyes --with textures)")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    mode = a[0] if a else "make"
    sex = next((x for x in a[1:] if not x.startswith("-")), "female")
    lm = json.load(open(LMK))
    if "eye_trace" not in lm[sex]["front"]:
        sys.exit(f"lid_draw: {sex} has no front.eye_trace")
    if mode == "make":
        make(sex, lm[sex]["front"]["eye_trace"], scale_cm(sex))
    else:
        read(sex, lm, "--apply" in a)
