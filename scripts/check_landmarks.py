"""Draw face_landmarks.json over the close-ups -> work/masks/lmk_<sex>.png (front | side)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu

LM = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")))


def dot(img, c, r, col, s=6):
    h, w = img.shape[:2]
    img[max(0, r - s):min(h, r + s + 1), max(0, c - s):min(w, c + s + 1)] = col


def hline(img, r, col, c0=0, c1=None):
    img[max(0, r - 1):r + 2, c0:c1] = col


def vline(img, c, col, r0=0, r1=None):
    img[r0:r1, max(0, c - 1):c + 2] = col


for sex in ("male", "female"):
    f = LM[sex]["front"]; s = LM[sex]["side"]
    A = iu.load_rgb(os.path.join(C.REF, sex, "head_front.png")) * 0.85
    for k, col in (("eye_outer", (1, 0, 0)), ("eye_inner", (0, 1, 0)), ("ala", (0, 1, 1)), ("mouth_corner", (1, 0, 1))):
        for c, r in f[k]:
            dot(A, c, r, col)
    for k, col in (("lid_top_row", (1, 1, 0)), ("lid_bottom_row", (1, 1, 0)), ("brow_row", (1, 0.5, 0)),
                   ("lip_top_row", (0.5, 0.5, 1)), ("lip_bottom_row", (0.5, 0.5, 1)), ("lip_line_row", (1, 0, 1))):
        hline(A, f[k], col, 250, 780)
    for c in f["ear_outer_col"]:
        vline(A, c, (0, 0.6, 1), f["ear_top_row"], f["ear_bottom_row"])
    hline(A, f["ear_top_row"], (0, 0.6, 1)); hline(A, f["ear_bottom_row"], (0, 0.6, 1))
    B = iu.load_rgb(os.path.join(C.REF, sex, "head_side.png")) * 0.85
    for k, col in (("eye_outer", (1, 0, 0)), ("mouth_corner", (1, 0, 1)), ("ear_top", (0, 0.6, 1)),
                   ("ear_bottom", (0, 0.6, 1)), ("ear_back", (0, 1, 0)), ("ear_front", (1, 1, 0))):
        dot(B, s[k][0], s[k][1], col, 8)
    hline(B, s["eye_row"], (1, 0, 0), 700); hline(B, s["lip_line_row"], (1, 0, 1), 700)
    pts = s.get("ear_contour", [])
    for k in range(len(pts)):                      # closed ear outline
        (c0, r0), (c1, r1) = pts[k], pts[(k + 1) % len(pts)]
        for t in np.linspace(0, 1, 40):
            dot(B, int(c0 + (c1 - c0) * t), int(r0 + (r1 - r0) * t), (0, 1, 0.3), 2)
    h = max(A.shape[0], B.shape[0])
    A = np.pad(A, ((0, h - A.shape[0]), (0, 0), (0, 0))); B = np.pad(B, ((0, h - B.shape[0]), (0, 0), (0, 0)))
    iu.save_rgb(os.path.join(C.MASKS, f"lmk_{sex}.png"), iu.downscale(np.concatenate([A, B], 1), 2))
