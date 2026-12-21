"""Draw the eyelashes you want over the head close-ups, and have them read back into scripts/lash_shape.json.

  blender -b --python scripts/lash_draw.py -- make  [sex]           write the templates and the copies to draw on
  blender -b --python scripts/lash_draw.py -- read  [sex] [--apply] [--tips inner] [--roots inner]
                                                       read the drawings (--apply: store them, keep the drawings as
                                                       <sex>_<view>_drawn.png and their templates as
                                                       <sex>_<view>_drawn_template.png)

Two pictures in work/lash_draw (each enlarged SCALE times, a 1 mm grid over it, the model's current lashes on it):

  <sex>_front.png  both eyes of the front close-up. Thin white: each lash of the cards (root to tip); red: the line of
                   the upper lashes' tips, blue: the lower lashes'. Draw the tip line you want (red upper, blue lower),
                   over one eye or both, the whole line or a part: each lash keeps its direction and gets the length that
                   puts its tip on your line (eased back to the current length over TAPER lashes past a stroke's ends).
                   Drawn on one eye, the other takes the same lengths (the model is symmetric); on both, the mean.
  <sex>_side.png   the side close-up. Thin white: the upper card's lashes; red: the upper lash at the top of the lid,
                   blue: the lower lash at the bottom of the lower lid. Draw one lash from its root to its tip (red
                   upper, blue lower): its curve sets the lid's curl (the direction at the root and at the tip, fitted
                   to the stroke) and its length the lid's lash length (the length profile along the lid is kept).

Only the hue counts (a paint program's stock red / blue do); save over the same file as PNG. read compares each
drawing with its template, so only what was painted counts. Where a lash's line crosses two drawn lines, the outer one
is its tip (--tips inner: the inner one). --roots inner: where a lash's root, moved straight away from the opening,
crosses two drawn lines, the inner one is where the root goes (set back onto the skin; build_lashes.py's root), the
outer one the tip. The side drawing is read first (curl, length); with a front drawing too, the side lash's rise (away from
the opening) is made what the front line asks at the middle lash, keeping its forward reach (the two pictures see the
same rise, and hand drawings rarely agree on it): scaled, or, for a lash drawn about flat, added along it; then the front drawing sets the lengths along the lid with that curl. <sex>_front_result.png / <sex>_side_result.png show the old lashes (thin) and the new
(thick). --apply stores the shape in lash_shape.json (build_lashes.py reads it) and writes fresh templates (drawn
from the stored shape on the current lid margins); then rebuild the lashes: scripts/stages.sh --changed lashes.
"""
import sys, os, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu
import build_lashes as BL
from lid_draw import line, SCALE, HUE_TOL

OUT = os.path.join(C.WORK, "lash_draw")
PAD = 10             # photo px around the lashes
TAPER = 3.0          # lashes over which a front stroke's change eases out past its ends
RAY_TOL = 0.6        # photo px: stroke pixels this close to a lash's line (root -> tip, extended) set its tip
GAP_PX = 1.5         # photo px: crossings of a lash's line further apart are separate lines
ROOTS = ["margin"]   # read --roots inner: of two lines per lid on the front picture, the inner one is the lash roots
TIPS = ["outer"]     # which of several lines a lash crosses is its tip: outer (default) or inner (read --tips inner)
RISE_SCALE_MIN = 0.25    # a side lash rising less than this part of what the front tips ask gets the rest added
MIN_PX = 6           # painted photo-px samples below which a stroke is ignored
COLOURS = {"upper": (0, (1, 0, 0)), "lower": (235, (0.1, 0.2, 1))}
LID = {"upper": 0, "lower": 1}


def maps(sex):
    """model (m) -> photo px of the front and side close-ups, and their cm per px"""
    import head as HEAD
    d = HEAD.head_model(sex, json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json"))))["dbg"]
    fm, sm, sf, ss = d["front_map"], d["side_map"], d["s_front"], d["s_side"]
    H = fm["H"]

    def front(P):
        P = np.asarray(P) * 100
        return np.stack([fm["cx"] + P[..., 0] / sf, fm["top"] + (H - P[..., 2]) / sf], -1)

    def side(P):
        P = np.asarray(P) * 100
        cf = (P[..., 1] - sm["yc"]) / ss + sm["off"]
        return np.stack([sm["W"] - 1 - cf if sm["flipped"] else cf, sm["top"] + (H - P[..., 2]) / ss], -1)
    return dict(front=front, side=side, s=dict(front=sf, side=ss), flipped=sm["flipped"])


def box_of(pts):
    P = np.concatenate([np.asarray(p).reshape(-1, 2) for p in pts])
    return (int(P[:, 0].min()) - PAD, int(P[:, 1].min()) - PAD, int(P[:, 0].max()) + PAD + 1, int(P[:, 1].max()) + PAD + 1)


def base(sex, view, box, s_cm):
    A = iu.load_rgb(os.path.join(C.REF, sex, f"head_{view}.png"))[box[1]:box[3], box[0]:box[2]]
    A = np.repeat(np.repeat(A, SCALE, 0), SCALE, 1).copy()
    mm = 0.1 / s_cm * SCALE
    for i in range(int(A.shape[1] / mm) + 1):
        a = 0.28 if i % 5 == 0 else 0.10
        x = int(i * mm); A[:, x:x + 1] = A[:, x:x + 1] * (1 - a) + a
    for i in range(int(A.shape[0] / mm) + 1):
        a = 0.28 if i % 5 == 0 else 0.10
        y = int(i * mm); A[y:y + 1] = A[y:y + 1] * (1 - a) + a
    return A


def to_t(p, box):
    return [((c - box[0] + 0.5) * SCALE, (r - box[1] + 0.5) * SCALE) for c, r in p]


def mid_lash(cd):
    """index of the lash at the top of the upper lid / the bottom of the lower lid"""
    z = cd["P"][:, 0, 2]
    return int(np.argmax(z) if cd["lid"] == 0 else np.argmin(z))


def draw(A, M, cards, box, view, thin, r_col, a_col):
    """the cards onto A: thin white lashes (alpha thin, 0: none), the coloured tip lines (front) / mid lashes (side)"""
    proj = M[view]
    for cd in cards:
        if view == "side" and cd["side"] != 1:
            continue
        Q = proj(cd["P"])
        col = COLOURS[BL.LIDS[cd["lid"]]][1]
        if thin and (view == "front" or cd["lid"] == 0):
            for q in Q:
                line(A, to_t(q, box), (1, 1, 1), 0, thin)
        if view == "front":
            line(A, to_t(Q[:, -1], box), col, r_col, a_col)
        else:
            line(A, to_t(Q[mid_lash(cd)], box), col, r_col, a_col)


def boxes(M, cards, sex):
    tr = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")))[sex]
    front = [M["front"](cd["P"]) for cd in cards]
    if "eye_trace" in tr["front"]:
        front += [np.array(e) for v in tr["front"]["eye_trace"].values() for e in v]
    side = [M["side"](cd["P"]) for cd in cards if cd["side"] == 1]
    return dict(front=box_of(front), side=box_of(side))


def make(sex, M=None):
    os.makedirs(OUT, exist_ok=True)
    M = M or maps(sex)
    cards = BL.lash_geometry(sex)
    for view, bx in boxes(M, cards, sex).items():
        A = base(sex, view, bx, M["s"][view])
        draw(A, M, cards, bx, view, 0.45, 0, 0.9)
        for name in (f"{sex}_{view}_template.png", f"{sex}_{view}.png"):
            iu.save_rgb(os.path.join(OUT, name), A)
        print(f"lash_draw: wrote {os.path.join(OUT, f'{sex}_{view}.png')} ({A.shape[1]}x{A.shape[0]}, 1 square = 1 mm)")


def strokes(sex, view, box):
    """painted pixels per lid colour -> (cols, rows) in photo px; None when the drawing is untouched"""
    T = iu.load_rgb(os.path.join(OUT, f"{sex}_{view}_template.png"))
    D = iu.load_rgb(os.path.join(OUT, f"{sex}_{view}.png"))
    if T.shape != D.shape:
        sys.exit(f"lash_draw: {sex}_{view}.png is {D.shape[1]}x{D.shape[0]}, the template {T.shape[1]}x{T.shape[0]}: "
                 "keep the size (or run make again if the lashes were rebuilt)")
    ch = np.abs(D - T).max(2) > 0.12
    mx, mn = D.max(2), D.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = D[..., 0], D[..., 1], D[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    paint = ch & (sat > 0.5) & (mx > 0.35)
    out = {}
    for k, (h0, _) in COLOURS.items():
        ys, xs = np.nonzero(paint & (np.abs((hue - h0 + 180) % 360 - 180) < HUE_TOL))
        if len(xs) >= MIN_PX:
            out[k] = np.stack([xs / SCALE - 0.5 + box[0], ys / SCALE - 0.5 + box[1]], 1)
    print(f"lash_draw: {view}: {int(ch.sum())} changed px, strokes: {', '.join(out) or 'none'}")
    return out


def fit_curl(F):
    """drawn lash (n x 2: forward, out; cm, from the root) -> ((fwd, out) at the root, at the tip), length (cm): the
    root / tip directions whose card (BL.NV equal segments, directions blended) best meets the stroke"""
    seg = np.linalg.norm(np.diff(F, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    ts = np.arange(1, BL.NV + 1) / BL.NV
    want = np.stack([np.interp(ts * L, s, F[:, k]) for k in range(2)], 1)
    g = np.radians(np.arange(-60, 151, 1.0))
    a0, a1 = np.meshgrid(g, g, indexing="ij")
    u0 = np.stack([np.cos(a0), np.sin(a0)], -1)
    u1 = np.stack([np.cos(a1), np.sin(a1)], -1)
    pos, err = np.zeros(a0.shape + (2,)), 0
    for k in range(BL.NV):
        t = (k + 0.5) / BL.NV
        d = (1 - t) * u0 + t * u1
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        pos = pos + np.where(n > 1e-3, d / np.maximum(n, 1e-3), np.nan) * L / BL.NV
        err = err + ((pos - want[k]) ** 2).sum(-1)
    err = np.where(np.isfinite(err), err, np.inf)
    i, j = np.unravel_index(np.argmin(err), err.shape)
    rms = float(np.sqrt(err[i, j] / BL.NV))
    return ((round(float(np.cos(g[i])), 4), round(float(np.sin(g[i])), 4)),
            (round(float(np.cos(g[j])), 4), round(float(np.sin(g[j])), 4))), float(L), rms


def stroke_line(px, start):
    """a stroke's pixels (n x 2) -> its middle line from the end nearest `start` outwards (by distance, 0.5 px bins)"""
    e = px[np.argmin(np.linalg.norm(px - start, axis=1))]
    r = np.linalg.norm(px - e, axis=1)
    b = np.round(r / 0.5).astype(int)
    pts = [px[b == k].mean(0) for k in range(b.max() + 1) if np.any(b == k)]
    return np.array(pts)


def read_side(sex, M, shape, cards, S, rise=None):
    """the side strokes -> shape with each drawn lid's curl and length; rise: per lid, how far (cm, away from the
    opening) the tip must end up from the root to meet the front drawing's tip line: the drawn lash's rise is scaled
    to it (forward kept), or, when the drawn lash rises less than RISE_SCALE_MIN of it (a lash drawn flat or dipping),
    the missing rise is added along the lash in proportion to its length so far"""
    shape = [dict(sh) for sh in shape]
    ss = M["s"]["side"]
    for k, px in S.items():
        lid = LID[k]
        cd = next(c for c in cards if c["side"] == 1 and c["lid"] == lid)
        i = mid_lash(cd)
        Q = stroke_line(px, M["side"](cd["P"][i, 0]))
        if len(Q) < 3:
            print(f"  side {k}: stroke too short, ignored")
            continue
        d = Q - Q[0]
        fwd = (d[:, 0] if M["flipped"] else -d[:, 0]) * ss           # model -y (forward) in the photo
        oz = cd["out"][i, 2]
        F = np.stack([fwd, -d[:, 1] * ss / oz], 1)                    # cm: forward, away from the opening
        how = ""
        if rise and k in rise:
            T, o_end = rise[k], F[-1, 1]
            if o_end >= RISE_SCALE_MIN * T:
                F[:, 1] *= T / o_end
                how = f"; rise x{T / o_end:.2f} to meet the front line"
            else:
                arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))])
                F[:, 1] += (T - o_end) * arc / arc[-1]
                how = f"; rise {o_end * 10:+.2f} -> {T * 10:.2f} mm (added along the lash) to meet the front line"
        dirs, L, rms = fit_curl(F)
        us = np.linspace(*BL.U_RANGE, BL.NU + 1)
        cur = shape[lid]["length"] * np.interp(us[i], *shape[lid]["profile"])
        shape[lid]["dirs"] = dirs
        shape[lid]["length"] = round(shape[lid]["length"] * (L / 100) / cur, 5)
        ang = [np.degrees(np.arctan2(o, f)) for f, o in dirs]
        print(f"  side {k}: lash {L * 10:.2f} mm (was {cur * 1000:.2f}), root {ang[0]:.0f} deg, tip {ang[1]:.0f} deg "
              f"from forward (fit {rms * 10:.2f} mm rms{how}); longest lash {shape[lid]['length'] * 1000:.2f} mm")
    return shape


def front_ratios(M, cards, S, quiet=False):
    """the front strokes -> per lid, each lash's length factor that puts its tip on the drawn line (the eyes' mean
    where drawn; NaN where no stroke crosses the lash's line); of several lines a lash crosses, TIPS picks"""
    out = {}
    for k, px in S.items():
        lid = LID[k]
        ratios = []
        for cd in (c for c in cards if c["lid"] == lid):
            Q = M["front"](cd["P"])
            R, T = Q[:, 0], Q[:, -1]
            mine = np.sign(px[:, 0] - M["front"](np.array([0.0, 0, 0]))[0]) == cd["side"]
            p = px[mine]
            rt = np.full(len(R), np.nan)
            for i in range(len(R)):
                d = T[i] - R[i]
                n2 = d @ d
                s = (p - R[i]) @ d / n2
                perp = np.abs((p - R[i]) @ np.array([-d[1], d[0]])) / np.sqrt(n2)
                m = (perp < RAY_TOL) & (s > (0.03 if TIPS[0] == "inner" else 0.15)) & (s < 4)   # (not the root line)
                if m.sum() >= 2:
                    sv = np.sort(s[m])                              # the lines the lash crosses, inner to outer
                    cut = np.nonzero(np.diff(sv) * np.sqrt(n2) > GAP_PX)[0]
                    if not len(cut):
                        rt[i] = np.median(sv)
                    elif TIPS[0] == "inner":
                        rt[i] = np.median(sv[:cut[0] + 1])
                    else:
                        rt[i] = np.median(sv[cut[-1] + 1:])
            if np.isfinite(rt).sum() >= 2:
                ratios.append(rt)
                ok = np.nonzero(np.isfinite(rt))[0]
                if not quiet:
                    print(f"  front {k}, eye {'rl'[cd['side'] < 0]}: lashes {ok[0] + 1}-{ok[-1] + 1} of {len(rt)}, "
                          f"length x{np.nanmin(rt):.2f} .. x{np.nanmax(rt):.2f}")
        if not ratios:
            if not quiet:
                print(f"  front {k}: no lash reaches the stroke, ignored")
            continue
        R = np.array(ratios)
        n = np.isfinite(R).sum(0)
        out[k] = np.where(n > 0, np.nansum(R, 0) / np.maximum(n, 1), np.nan)
    return out


def out_lines(M, cards, S):
    """the front strokes -> per lid: (inner, outer, count), each per lash (the eyes' mean; NaN where not crossed): how
    far (mm) from the root on the margin, straight away from the opening, the first / last drawn line lies, and how
    many lines the lash crosses there; cards: built without root offsets"""
    out = {}
    for k, px in S.items():
        res = []
        for cd in (c for c in cards if c["lid"] == LID[k]):
            R3 = cd["P"][:, 0]
            R = M["front"](R3)
            O = M["front"](R3 + cd["out"] * 0.001) - R                  # photo px per mm away from the opening
            mine = np.sign(px[:, 0] - M["front"](np.zeros(3))[0]) == cd["side"]
            p = px[mine]
            r = np.full((3, len(R)), np.nan)
            for i in range(len(R)):
                n2 = O[i] @ O[i]
                t = (p - R[i]) @ O[i] / n2
                perp = np.abs((p - R[i]) @ np.array([-O[i][1], O[i][0]])) / np.sqrt(n2)
                m = (perp < RAY_TOL) & (t > -0.5) & (t < 15)
                if m.sum() >= 2:
                    tv = np.sort(t[m])
                    cl = np.split(tv, np.nonzero(np.diff(tv) * np.sqrt(n2) > GAP_PX)[0] + 1)
                    r[:, i] = np.median(cl[0]), np.median(cl[-1]), len(cl)
            if np.isfinite(r[0]).sum() >= 2:
                res.append(r)
        if res:
            A = np.array(res)
            n = np.isfinite(A).sum(0)
            out[k] = np.where(n > 0, np.nansum(A, 0) / np.maximum(n, 1), np.nan)
    return out


def front_roots(M, lines):
    """out_lines -> per lid, how far (m) each lash's root moves away from the opening to the inner line (ROOTS inner;
    where the lash crosses two lines; eased out over TAPER lashes past them)"""
    us = np.linspace(*BL.U_RANGE, BL.NU + 1)
    out = {}
    for k, (inner, outer, cnt) in lines.items():
        o = np.where(cnt >= 1.5, inner / 1000, np.nan)
        if np.isfinite(o).sum() < 2:
            print(f"  front {k}: no lash crosses two lines, roots kept")
            continue
        ok = np.nonzero(np.isfinite(o))[0]
        idx = np.arange(len(o))
        f = np.interp(idx, ok, o[ok])
        f = np.convolve(np.pad(f, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        d = np.maximum(np.maximum(ok[0] - idx, idx - ok[-1]), 0)
        f = np.maximum(f * np.where(d < TAPER, 0.5 + 0.5 * np.cos(np.pi * d / TAPER), 0), 0)
        out[LID[k]] = ([round(float(u), 4) for u in us], [round(float(v), 6) for v in f])
        print(f"  front {k}: roots on the inner line: moved {f.min() * 1000:.2f} .. {f.max() * 1000:.2f} mm "
              f"(lashes {ok[0] + 1}-{ok[-1] + 1} of {len(o)} measured)")
    return out


def read_front(sex, M, shape, cards, S):
    shape = [dict(sh) for sh in shape]
    us = np.linspace(*BL.U_RANGE, BL.NU + 1)
    for k, rt in front_ratios(M, cards, S).items():
        lid = LID[k]
        ok = np.nonzero(np.isfinite(rt))[0]
        idx = np.arange(len(rt))
        f = np.interp(idx, ok, rt[ok])                                # gaps inside the stroke filled
        f = np.convolve(np.pad(f, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        out = np.maximum(np.maximum(ok[0] - idx, idx - ok[-1]), 0)
        f = 1 + (f - 1) * np.where(out < TAPER, 0.5 + 0.5 * np.cos(np.pi * out / TAPER), 0)
        L = shape[lid]["length"] * np.interp(us, *shape[lid]["profile"]) * f
        shape[lid]["length"] = round(float(L.max()), 5)
        shape[lid]["profile"] = ([round(float(u), 4) for u in us], [round(float(v), 4) for v in L / L.max()])
        print(f"  front {k}: longest lash {L.max() * 1000:.2f} mm")
    return shape


def read(sex, apply):
    M = maps(sex)
    shape0 = BL.shapes(sex)
    cards0 = BL.lash_geometry(sex, shape0)
    bx = boxes(M, cards0, sex)
    Ss, Sf = strokes(sex, "side", bx["side"]), strokes(sex, "front", bx["front"])
    if not Ss and not Sf:
        sys.exit("lash_draw: no strokes found (draw in red / blue and save over the same file)")
    roots, lines, bare = {}, {}, None
    if Sf:
        bare = BL.lash_geometry(sex, [dict(sh, root=None) for sh in shape0])
        lines = out_lines(M, bare, Sf)
        if ROOTS[0] == "inner":
            roots = front_roots(M, lines)

    def with_roots(sh):
        return [dict(x, root=roots.get(lid, x.get("root"))) for lid, x in enumerate(sh)]
    rise = {}         # both drawn: the side lash rises as far as the front tip line asks (forward reach kept)
    for k in set(lines) & set(Ss or {}):
        inner, outer, cnt = lines[k]
        tip = inner if TIPS[0] == "inner" else outer
        cd = next(c for c in bare if c["side"] == 1 and c["lid"] == LID[k])
        ok = np.nonzero(np.isfinite(tip))[0]
        if len(ok) >= 2:
            i = mid_lash(cd)
            r0 = np.interp(np.array(roots[LID[k]][0])[i], *roots[LID[k]]) * 1000 if LID[k] in roots else 0.0
            rise[k] = (float(np.interp(i, ok, tip[ok])) - r0) / 10
    shape = with_roots(read_side(sex, M, shape0, cards0, Ss, rise) if Ss else shape0)
    cards = BL.lash_geometry(sex, shape) if (Ss or roots) else cards0
    if Sf:
        shape = read_front(sex, M, shape, cards, Sf)
        cards = BL.lash_geometry(sex, shape)
    for view in ("front", "side"):
        A = base(sex, view, bx[view], M["s"][view])
        draw(A, M, cards0, bx[view], view, 0, 0, 0.6)
        draw(A, M, cards, bx[view], view, 0.6, 1, 1.0)
        iu.save_rgb(os.path.join(OUT, f"{sex}_{view}_result.png"), A)
        print(f"lash_draw: wrote {os.path.join(OUT, f'{sex}_{view}_result.png')}")
    if apply:
        data = json.load(open(BL.SHAPE_JSON)) if os.path.exists(BL.SHAPE_JSON) else {}
        data[sex] = {name: dict(length=sh["length"], profile=[list(v) for v in sh["profile"]],
                                dirs=[list(v) for v in sh["dirs"]],
                                **{key: [list(v) for v in sh[key]] for key in ("root", "tilt") if sh.get(key)})
                     for name, sh in zip(BL.LIDS, shape)}
        with open(BL.SHAPE_JSON, "w", newline="") as fh:
            fh.write(json.dumps(data, indent=1) + "\n")
        for view in ("front", "side"):                                # the drawings and their templates, kept
            for name in (f"{sex}_{view}", f"{sex}_{view}_template"):
                shutil.copyfile(os.path.join(OUT, name + ".png"), os.path.join(OUT, name.replace(view, view + "_drawn") + ".png"))
        make(sex, M)
        print("lash_draw: stored in lash_shape.json (rebuild: scripts/stages.sh --changed lashes)")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    mode = a[0] if a else "make"
    sex = next((x for x in a[1:] if not x.startswith("-")), "female")
    if mode == "make":
        make(sex)
    else:
        if "--roots" in a:
            ROOTS[0] = a[a.index("--roots") + 1]
        if "--tips" in a:
            TIPS[0] = a[a.index("--tips") + 1]
        read(sex, "--apply" in a)
