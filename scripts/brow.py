"""The eyebrows in the bald front close-up (References/<sex>/head_front_bald.png): outline, colour, hair density.

Used by build_brows.py (the brow cards) and build_textures.py (the brow strand texture). The brow is found as the
hair darker than the forehead skin above the eye (both sides; the model is symmetric, so they are averaged
mirrored about the face centre), per photo column: the extent of the darkest band (half way to the skin's
brightness; where it runs on to the bottom of the search band, the lower edge carried on from the nearest columns),
followed from column to column, trimmed from below where it runs into the shadow beside the nose
bridge (MAX_WIDTH), smoothed. The result is in
world cm (x outward from the face centre, z up) along a centreline from the inner end (head) to the tail.

Card parameterization (shared by the geometry and the texture): u 0..1 along the centreline from CARD_EXTEND
before the head to CARD_EXTEND past the tail (arc length in the front view); v 0..1 across, from the bottom edge
to the top edge of the card, which is the brow's local width x CARD_WIDEN + 2 CARD_PAD wide.
"""
import json
import os

import numpy as np

import common as C
import head as HEAD
import imgutil as iu

DARK = 0.80          # hair: luminance below this fraction of the forehead skin's
CARD_WIDEN = 1.25    # card width = brow width x this + 2 x CARD_PAD (room for strands crossing the edge)
CARD_PAD = 0.15      # cm
CARD_EXTEND = 0.25   # cm beyond each end
SAMPLES = 64         # outline samples along the brow
OPEN_NEAR = 12       # columns whose lower edge carries on where the dark band runs out of the search band
MAX_WIDTH = 1.25     # brow width at most this x its usual width (the middle half's 75th percentile)


def _smooth(a, r):
    if r < 1:
        return a
    k = np.ones(2 * r + 1) / (2 * r + 1)
    pad = np.concatenate([np.full(r, a[0]), a, np.full(r, a[-1])])
    return np.convolve(pad, k, mode="valid")


def _side_runs(lum, rows, c0, c1, ref_row, track):
    """per column in c0..c1 (step +-1, from the inner end): (top, bottom) rows of the brow, or None. The darkest
    point (the hair) near the previous column's centre (first: ref_row), grown up and down while darker than half
    way between it and the skin (the column's bright forehead): the shadow under the brow (upper-lid hollow) is
    lighter than that and stays out. lum: photo luminance; rows: (r0, r1) search band; track: px search radius"""
    r0, r1 = rows
    step = 1 if c1 > c0 else -1
    out = []
    centre = ref_row
    for c in range(c0, c1 + step, step):
        col = _smooth(lum[r0:r1, c - 2:c + 3].mean(1), 1)
        ref = np.percentile(col, 90)
        a, b = int(max(centre - track - r0, 0)), int(min(centre + track - r0, len(col)))
        k = a + int(np.argmin(col[a:b]))
        core = col[k]
        if core > DARK * ref:
            out.append(None)
            continue
        half = (core + ref) / 2
        top, bot = k, k
        while top > 0 and col[top - 1] < half:
            top -= 1
        while bot < len(col) - 1 and col[bot + 1] < half:
            bot += 1
        if bot - top < 3:
            out.append(None)
            continue
        out.append((r0 + top, r0 + bot))
        centre = r0 + (top + bot) / 2
    return out


def detect(sex):
    """-> dict: photo (sRGB image), map (front-photo mapping), x, top, bottom (cm, per |x| sample from the inner
    end), plus the per-side photo columns / rows for the debug image"""
    FL = json.load(open(os.path.join(os.path.dirname(__file__), "face_landmarks.json")))[sex]["front"]
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    d = HEAD.head_model(sex, lm)["dbg"]
    fm, s = d["front_map"], d["s_front"]
    img = iu.load_rgb(os.path.join(C.REF, sex, "head_front_bald.png"))
    lum = img @ np.array([0.30, 0.59, 0.11])
    cx = fm["cx"]
    eye_h = FL["lid_bottom_row"] - FL["lid_top_row"]
    rows = (int(FL["brow_row"] - 2.2 * eye_h), int(FL["lid_top_row"] - 0.25 * eye_h))
    sides = []
    for (oc, _), (ic, _) in zip(FL["eye_outer"], FL["eye_inner"]):
        out = 1 if oc > ic else -1                          # outward direction in the image
        c0 = int(round(ic - out * 0.35 * abs(oc - ic)))     # from beside the inner eye corner (the brow head)
        c1 = int(round(oc + out * 0.45 * abs(oc - ic)))     # to past the outer one (the tail)
        runs = _side_runs(lum, rows, c0, c1, FL["brow_row"], max(4, int(0.25 * eye_h)))
        cols = np.arange(c0, c1 + out, out)
        ok = np.array([r is not None for r in runs])
        # the brow: the longest stretch of columns with hair (gaps up to 3 px bridged)
        best, k = (0, 0), 0
        while k < len(ok):
            if ok[k]:
                j, gap = k, 0
                while j < len(ok) and gap <= 3:
                    gap = 0 if ok[j] else gap + 1
                    j += 1
                j -= gap
                if j - k > best[1] - best[0]:
                    best = (k, j)
                k = j
            else:
                k += 1
        sel = np.arange(best[0], best[1])
        sel = sel[ok[sel]]
        xs = np.abs(cols[sel] - cx) * s
        rt = np.array([runs[i][0] for i in sel], float)
        rb = np.array([runs[i][1] for i in sel], float)
        # a dark band reaching the search band's bottom (the male's brow head, over the shadowed hollow above his
        # hooded lid) has no lower edge: the lower edge carried on at the height of the nearest columns that have one
        # (at least half their width below the top)
        open_ = rb >= rows[1] - 1
        if open_.any() and (~open_).any():
            closed = np.nonzero(~open_)[0]
            for i in np.nonzero(open_)[0]:
                near = closed[np.argsort(np.abs(closed - i))[:OPEN_NEAR]]
                rb[i] = max(np.median(rb[near]), rt[i] + 0.5 * np.median(rb[near] - rt[near]))
        tops = fm["H"] - (rt - fm["top"]) * s
        bots = fm["H"] - (rb + 1 - fm["top"]) * s
        sides.append(dict(x=xs, top=tops, bottom=bots, cols=cols[sel], runs=[runs[i] for i in sel]))
    # average the two sides on a common |x| range
    x0 = max(sd["x"].min() for sd in sides)
    x1 = min(sd["x"].max() for sd in sides)
    x = np.linspace(x0, x1, SAMPLES)
    top = np.mean([np.interp(x, sd["x"], sd["top"]) for sd in sides], 0)
    bot = np.mean([np.interp(x, sd["x"], sd["bottom"]) for sd in sides], 0)
    # at the head, the hair runs into the shadow beside the nose bridge: no wider than MAX_WIDTH x the brow's
    # usual width (middle half), trimmed from below
    w = top - bot
    w_max = MAX_WIDTH * np.percentile(w[SAMPLES // 4:3 * SAMPLES // 4], 75)
    bot = np.maximum(bot, top - w_max)
    r = max(1, SAMPLES // 20)
    top, bot = _smooth(top, r), _smooth(bot, r)
    return dict(photo=img, map=fm, s=s, x=x, top=top, bottom=bot, sides=sides)


def card(b):
    """card frame from detect(): centreline points (n x 2: x, z cm), unit along / across (n x 2), half width (cm)
    and the card's u at each sample; plus length (cm, centreline incl. the extensions)"""
    c = np.stack([b["x"], (b["top"] + b["bottom"]) / 2], 1)
    w = (b["top"] - b["bottom"]) / 2
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    L = arc[-1] + 2 * CARD_EXTEND
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    n *= np.sign(n[:, 1:2])                                 # across: upward
    half = w * CARD_WIDEN + CARD_PAD
    return dict(c=c, t=t, n=n, half=half, u=(arc + CARD_EXTEND) / L, length=L)


def card_point(cd, u, v):
    """(x, z) cm of card coordinates u, v (arrays); u outside the measured brow extrapolates along the end tangent"""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    us = cd["u"]
    ui = np.clip(u, us[0], us[-1])
    c = np.stack([np.interp(ui, us, cd["c"][:, k]) for k in range(2)], -1)
    n = np.stack([np.interp(ui, us, cd["n"][:, k]) for k in range(2)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    half = np.interp(ui, us, cd["half"])
    ext = (u - ui) * cd["length"]                           # beyond an end: along its tangent
    t0, t1 = cd["t"][0], cd["t"][-1]
    t = np.where((u < us[0])[..., None], t0, t1)
    c = c + ext[..., None] * t
    return c + ((v - 0.5) * 2 * half)[..., None] * n


def to_px(b, xz, side):
    """world (|x|, z) cm -> front photo (col, row) on side +1 (image right) / -1"""
    fm, s = b["map"], b["s"]
    return fm["cx"] + side * xz[..., 0] / s, fm["top"] + (fm["H"] - xz[..., 1]) / s
