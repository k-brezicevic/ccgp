"""The scalp hair (a buzz cut) in the head close-ups: where it grows, how thick it is, its colour.

Used by build_hair.py (the hair shell) and build_textures.py (its texture). The close-ups come in pairs, pixel-aligned:
head_<front|side>.png with the hair and head_<front|side>_bald.png with it edited out (the mesh's skull follows the
bald outlines, head.py). So
  coverage: a point of the scalp has hair where the photo with hair is clearly darker than the bald photo's skin
            there (the bald skin brightness is taken from inside the bald silhouette and filled outwards, so pixels on
            the outline, mixed with the background, do not count as dark). Front photo for the front of the head
            (weight: facing it), side photo everywhere (the back and the top are only seen edge-on: their position
            in the side photo still lands on the hair), the other side mirrored.
  colour:   the side close-up's hair pixels, where it sees the scalp well (colour()).
  thickness: the distance from the bald outline out to the outline of the photo with hair (the hair against the
            background), measured along the outline's normal where the outline has hair; one value per head (the
            median over the side close-up, thickness()), tapered to nothing at the hairline by the shell.
All in world cm (x outward = character's left, z up, face towards -y), as in head.py.
"""
import json
import os

import numpy as np

import common as C
import head as HEAD
import imgutil as iu

HAIR_DARK = (0.10, 0.25)   # coverage 0 -> 1 as the photo with hair gets this much darker than the bald skin (fraction)
BG_DIST = 0.06             # outline with hair: colour distance from the background (median of the image border)
MAX_THICK = 1.2            # cm: march at most this far out
INSET = 3                  # px
SIDE_FLOOR = 0.15          # side photo weight for points facing neither photo (the top, the back)
COLOUR_FACING = 0.5        # colour: only where the point faces the side close-up at least this much (cos)


def _fill(img, wgt):
    """pull-push fill of an (h, w, c) image where wgt (h, w) is 0"""
    h, w = wgt.shape
    levels = [(img * wgt[..., None], wgt)]
    while min(levels[-1][1].shape) > 4:
        c, ww = levels[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        c = c[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, -1).sum((1, 3))
        ww = ww[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((c, ww))
    c, ww = levels[-1]
    out = c / np.maximum(ww, 1e-8)[..., None]
    for c, ww in reversed(levels[:-1]):
        up = np.repeat(np.repeat(out, 2, 0), 2, 1)
        up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode="edge")
        a = np.clip(ww, 0, 1)[..., None]
        out = c / np.maximum(ww, 1e-8)[..., None] * a + up * (1 - a)
    return out


class Closeup:
    """one close-up pair: maps world cm -> pixel (col, row); images; hair coverage per pixel"""

    def __init__(self, sex, view, dbg, H):
        self.view = view
        self.img = iu.load_rgb(os.path.join(C.REF, sex, f"head_{view}.png"))
        bald = iu.load_rgb(os.path.join(C.REF, sex, f"head_{view}_bald.png"))
        msk = C.load_mask(sex, f"head_{view}_bald")
        h, w = msk.shape
        if view == "front":
            fm, s = dbg["front_map"], dbg["s_front"]
            self.s = s
            self.to_px = lambda P: (fm["cx"] + P[:, 0] / s, fm["top"] + (H - P[:, 2]) / s)
            self.d = np.array([0.0, 1.0, 0.0])
            self.mirror = 0
        else:
            sm, s = dbg["side_map"], dbg["s_side"]
            self.s = s
            if sm["flipped"]:
                self.to_px = lambda P: ((w - 1) - sm["off"] - (P[:, 1] - sm["yc"]) / s, sm["top"] + (H - P[:, 2]) / s)
                self.d, self.mirror = np.array([1.0, 0.0, 0.0]), 1
            else:
                self.to_px = lambda P: (sm["off"] + (P[:, 1] - sm["yc"]) / s, sm["top"] + (H - P[:, 2]) / s)
                self.d, self.mirror = np.array([-1.0, 0.0, 0.0]), -1
        lum = lambda a: a @ np.array([0.30, 0.59, 0.11])
        # bald skin brightness, from well inside the silhouette, filled out past it
        inner = iu.box_blur(msk.astype(np.float32), 6) > 0.99
        skin = _fill(lum(bald)[..., None], inner.astype(np.float32))[..., 0]
        self.dark = 1 - lum(self.img) / np.maximum(skin, 1e-3)
        self.cov = np.clip((self.dark - HAIR_DARK[0]) / (HAIR_DARK[1] - HAIR_DARK[0]), 0, 1)
        self.cov = iu.box_blur(self.cov, 1)
        # per row, the bald outline's first / last column (-1: no head in that row)
        self.row_l = np.array([np.argmax(r) if r.any() else -1 for r in msk])
        self.row_r = np.array([w - 1 - np.argmax(r[::-1]) if r.any() else -1 for r in msk])
        self.top = int(np.argmax(self.row_l >= 0))
        self.bald_mask = msk
        border = np.concatenate([self.img[:8].reshape(-1, 3), self.img[:, :8].reshape(-1, 3),
                                 self.img[:, -8:].reshape(-1, 3)])
        self.bg = np.median(border, 0)
        dist = np.linalg.norm(np.stack([iu.box_blur(self.img[..., k], 2) for k in range(3)], 2) - self.bg, axis=2)
        self.fg = dist > BG_DIST                                 # the head with hair against the background

    def mirrored(self, P, N):
        if not self.mirror:
            return P, N
        P, N = P.copy(), N.copy()
        f = np.sign(P[:, 0]) == self.mirror
        P[f, 0] *= -1
        N[f, 0] *= -1
        return P, N

    def lookup(self, a, P):
        """bilinear sample of a (h, w[, c]) at points P (cm). Points that project past the bald outline (the mesh's
        back of the head and neck come from the body photos and stick out a little) are moved in along their row to
        INSET px inside it, points above the top of the head (the hair shell) down to INSET px below it; points in
        rows without the head get zero"""
        col, row = self.to_px(P)
        h, w = a.shape[:2]
        row = np.maximum(row, self.top + INSET)
        ri = np.clip(np.round(row).astype(int), 0, h - 1)
        l, r = self.row_l[ri], self.row_r[ri]
        none = (l < 0) | (row < 0) | (row > h - 1)
        col = np.clip(col, l + INSET, np.maximum(r - INSET, l + INSET))
        c0 = np.clip(np.floor(col).astype(int), 0, w - 2)
        r0 = np.clip(np.floor(row).astype(int), 0, h - 2)
        fx, fy = np.clip(col - c0, 0, 1), np.clip(row - r0, 0, 1)
        if a.ndim == 3:
            fx, fy = fx[:, None], fy[:, None]
        out = (a[r0, c0] * (1 - fx) * (1 - fy) + a[r0, c0 + 1] * fx * (1 - fy) +
               a[r0 + 1, c0] * (1 - fx) * fy + a[r0 + 1, c0 + 1] * fx * fy)
        out[none] = 0
        return out

    def weight(self, N):
        f = np.clip(-(N @ self.d), 0, 1)
        return f * f + (SIDE_FLOOR if self.view == "side" else 0.0)

    def thickness_samples(self, z_min):
        """[(3D outward direction, thickness cm)] along the bald outline above z_min (cm), and the debug data. The bald
        photo's own outline, not the mesh's: the pair is pixel-aligned, while the front and side close-ups disagree
        on the top of the head by several mm"""
        m = self.bald_mask
        sm = iu.box_blur(m.astype(np.float32), 3)
        gy, gx = np.gradient(sm)
        edge = m & ~(iu.box_blur(m.astype(np.float32), 1) > 0.999)
        rs, cs = np.nonzero(edge)
        out, dbg = [], []
        step = 0.5
        nmax = int(MAX_THICK / self.s / step)
        h, w = m.shape
        for r, c in zip(rs[::3], cs[::3]):
            g = np.array([gx[r, c], gy[r, c]])
            if np.linalg.norm(g) < 1e-4:
                continue
            n2 = -g / np.linalg.norm(g)                                  # outward, image (col, row)
            # world height of this pixel: invert the row mapping using two probe points
            z = self._z_of_row(r)
            if z < z_min:
                continue
            k = 0
            ci, ri = int(round(c - 2 * n2[0])), int(round(r - 2 * n2[1]))
            if self.cov[ri, ci] < 0.5:                                   # no hair on the outline here (face, ears)
                nmax_here = 0
            else:
                nmax_here = nmax
            while k < nmax_here:
                cc, rr = c + n2[0] * step * (k + 1), r + n2[1] * step * (k + 1)
                ci, ri = int(round(cc)), int(round(rr))
                if not (0 <= ci < w and 0 <= ri < h) or not self.fg[ri, ci]:
                    break
                k += 1
            t = k * step * self.s
            # image (col, row) -> world direction: rows go down (z), cols go +x (front) or with the side mapping
            if self.view == "front":
                d3 = np.array([n2[0], 0.0, -n2[1]])
            else:
                dy = -n2[0] if self.mirror == 1 else n2[0]            # flipped: col decreases with y
                d3 = np.array([0.0, dy, -n2[1]])
            d3 /= np.linalg.norm(d3)
            out.append((d3, t))
            dbg.append((r, c, n2, k * step))
        return out, dict(mask=m, samples=dbg)

    def _z_of_row(self, r):
        P = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]])
        _, rows = self.to_px(P)
        return (r - rows[0]) / (rows[1] - rows[0]) * 100.0


def closeups(sex):
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    dbg = HEAD.head_model(sex, lm)["dbg"]
    return [Closeup(sex, v, dbg, lm["H"]) for v in ("front", "side")], dbg


def coverage(cls, P, N):
    """hair coverage 0..1 of scalp points (cm) with normals N"""
    acc, ws = np.zeros(len(P)), np.zeros(len(P))
    for c in cls:
        Pm, Nm = c.mirrored(P, N)
        w = c.weight(Nm)
        acc += w * c.lookup(c.cov, Pm)
        ws += w
    return acc / np.maximum(ws, 1e-6)


def colour(cls, P, N, gain):
    """photo colour (sRGB -> linear, x the side close-up's colour gain) of scalp points, and its weight: the hair
    pixels of the side close-up (both sides), where the point faces it (at least COLOUR_FACING; hair seen edge-on
    looks darker); the rest is left to the fill. The front close-up shows the hair in different light and mostly
    the sparse hairline (lighter for the male, darker for the female): only its coverage is used"""
    c = [c for c in cls if c.view == "side"][0]
    Pm, Nm = c.mirrored(P, N)
    cov = c.lookup(c.cov, Pm)
    f = np.clip(-(Nm @ c.d), 0, 1)
    w = np.clip((f - COLOUR_FACING) / (1 - COLOUR_FACING), 0, 1) ** 2 * cov ** 2
    col = c.lookup(c.img, Pm)
    return np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4) * gain, w


def thickness(cls, z_min):
    """hair thickness (cm): the median of the side close-up's samples with hair (the top and the back of the head).
    The front pair is only reported: its bald edit narrowed the skull at the sides and lowered the top (it disagrees
    with the side pair by up to 5 mm there)"""
    out = {}
    for c in cls:
        t = np.array([t for _, t in c.thickness_samples(z_min)[0]])
        out[c.view] = float(np.median(t[t > 0]))
    return out["side"], out
