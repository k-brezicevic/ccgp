"""Shared config + reference normalisation (runs inside Blender's Python).

World convention (Blender): Z up, feet on Z=0, character faces -Y, character's left = +X.
Units: centimetres in analysis, metres in the .blend (scale 0.01 at the end).
Front photo: image right = +X.  Side photo: face points image-left, image right = +Y.
"""
import os, json
import numpy as np
import imgutil as iu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "References")
WORK = os.path.join(ROOT, "work")
MASKS = os.path.join(WORK, "masks")
# CCGP_OUTPUT: another output folder (scripts/stages.py --preview runs head steps on copies in work/preview/out)
OUTPUT = os.environ.get("CCGP_OUTPUT") or os.path.join(ROOT, "output")
os.makedirs(OUTPUT, exist_ok=True)

HEIGHT = {"male": 178.0, "female": 165.0}
# eyeball UVs (build_eyes.py) and texture (build_textures.py): UV radius = 0.5 (theta / pi)^EYE_UV_POW around the
# front pole (theta: angle from the gaze axis); the cornea / iris edge at EYE_IRIS_DEG
EYE_UV_POW = 0.6
EYE_IRIS_DEG = 30.0
LASH_V_UP = (0.52, 0.98)  # eyelash cards (build_lashes.py, build_textures.lash_texture): v of the root and
LASH_V_LO = (0.48, 0.02)  # the tip, upper lid in the upper half of the UV square, lower lid in the lower half
TRI_BUDGET = (5000, 10000)
HAND_LEN_RATIO = 0.108   # wrist crease -> middle fingertip, fraction of stature


def bbox(sex, view):
    return json.load(open(os.path.join(MASKS, "bbox.json")))[f"{sex}_{view}"]


def load_mask(sex, view):
    m = iu.load_rgb(os.path.join(MASKS, f"{sex}_{view}.png"))[:, :, 0] > 0.5
    return m


def runs_1d(row):
    """[(start, end_exclusive), ...] of True runs in a 1D bool array."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    s = np.nonzero(d == 1)[0]
    e = np.nonzero(d == -1)[0]
    return list(zip(s, e))


class RefView:
    """Maps between photo pixels and world cm for a full-body view."""

    def __init__(self, sex, view):
        self.sex, self.view = sex, view
        self.mask = load_mask(sex, view)
        b = bbox(sex, view)
        self.top, self.bottom = b["top"], b["bottom"]
        self.h_px, self.w_px = self.mask.shape
        self.s = HEIGHT[sex] / (self.bottom - self.top)  # cm per px
        self.cx = self._centre()

    def _centre(self):
        m, t, hp = self.mask, self.top, self.bottom - self.top
        if self.view in ("front", "back"):
            # midline = median centre of the run under the head, neck..waist
            rows = range(int(t + 0.13 * hp), int(t + 0.45 * hp))
            head = np.nonzero(m[int(t + 0.05 * hp)])[0]
            c0 = int(head.mean())
            cs = []
            for r in rows:
                for a, b in runs_1d(m[r]):
                    if a <= c0 < b:
                        cs.append((a + b - 1) / 2)
            return float(np.median(cs))
        # side: centre of body at waist height (~60% of stature)
        r = int(self.bottom - 0.60 * hp)
        rr = max(runs_1d(m[r]), key=lambda ab: ab[1] - ab[0])
        return (rr[0] + rr[1] - 1) / 2

    # pixel <-> world
    def z_of_row(self, r):
        return (self.bottom - r) * self.s

    def row_of_z(self, z):
        return self.bottom - z / self.s

    def u_of_col(self, c):  # x for front, y for side
        return (c - self.cx) * self.s

    def col_of_u(self, u):
        return self.cx + u / self.s

    def resample(self, zs, us):
        """Nearest-neighbour sample mask on world grid -> (len(zs), len(us)) bool."""
        r = np.clip(np.round(self.row_of_z(zs)).astype(int), 0, self.h_px - 1)
        c = np.clip(np.round(self.col_of_u(us)).astype(int), 0, self.w_px - 1)
        return self.mask[r[:, None], c[None, :]]
