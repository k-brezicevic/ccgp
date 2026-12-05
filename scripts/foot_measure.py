"""Foot close-ups (foot_side.png, foot_top.png) -> foot profile and plan shape for the hull.

side close-up: heel on the left, toes on the right, sole at the bottom. Scaled so its length at z = 1 cm matches the
  body side photo (heel back and toe tip there); gives, per height above the sole, the foot's front (toe side, -y)
  and back edge in body y (cm). In the body side photo both feet overlap, so its front edge over the instep is the
  union of the two (the far foot turned out sits further forward); the close-up shows a single foot.
top close-up: toes at the bottom, big toe (medial) on the image right. Scaled so the ball width matches the front
  photo; gives the plan shape: inner (medial) and outer edge along the foot, t = 0 heel .. 1 toe tip, as fractions
  of the full width. The heel itself is hidden behind the leg in this view (t < ~0.1).

Run: blender -b --factory-startup -P scripts/foot_measure.py -- <sex>      (writes work/<sex>_foot_meas.json)
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C


def _edges(m, r):
    c = np.nonzero(m[r])[0]
    return (int(c[0]), int(c[-1])) if len(c) else (None, None)


def measure(sex, verbose=False):
    if not (os.path.exists(os.path.join(C.MASKS, f"{sex}_foot_side.png")) and
            os.path.exists(os.path.join(C.MASKS, f"{sex}_foot_top.png"))):
        return None
    # ---- side close-up
    ms = C.load_mask(sex, "foot_side")
    sole = int(np.nonzero(ms.any(1))[0][-1])
    rv = C.RefView(sex, "side")

    def side_run(z):
        c = np.nonzero(rv.mask[int(round(rv.row_of_z(z)))])[0]
        return rv.u_of_col(c[0]), rv.u_of_col(c[-1])
    y0p, y1p = side_run(1.0)
    L = y1p - y0p
    s = 0.016
    for _ in range(6):
        ch, ct = _edges(ms, int(round(sole - 1.0 / s)))
        s = L / (ct - ch)
    side = []
    for z in np.arange(0.25, sole * s - 0.2, 0.25):
        a, b = _edges(ms, int(round(sole - z / s)))
        if a is None:
            continue
        side.append([float(z), float(y1p - (b - ch) * s), float(y1p - (a - ch) * s)])
    # ---- top close-up
    mt = C.load_mask(sex, "foot_top")
    rr = np.nonzero(mt.any(1))[0]
    toe = int(rr[-1])
    F = C.RefView(sex, "front")
    r2 = int(round(F.row_of_z(2.0)))
    c0 = int(F.col_of_u(0))
    cf = np.nonzero(F.mask[r2, c0:])[0]
    W = F.u_of_col(c0 + cf[-1]) - F.u_of_col(c0 + cf[0])
    wid = np.array([(np.nonzero(mt[r])[0][-1] - np.nonzero(mt[r])[0][0]) if mt[r].any() else 0 for r in range(len(mt))])
    ball_r = int(np.argmax(np.where(np.arange(len(mt)) > toe - 0.6 * (toe - rr[0]), wid, 0)))
    st = W / wid[ball_r]
    # the visible foot ends where the ankle bumps start (widening again going up, past the arch)
    plan = []
    for d in np.arange(0.0, 0.92 * L, 0.25):
        r = int(round(toe - d / st))
        if r < 0 or not mt[r].any():
            break
        c = np.nonzero(mt[r])[0]
        plan.append([float(1 - d / L), int(c[-1]), int(c[0])])
    rmax = max(p[1] for p in plan); lmin = min(p[2] for p in plan)
    Wt = rmax - lmin
    plan = [[t, (rmax - ri) / Wt, (rmax - le) / Wt] for t, ri, le in plan]     # inner / outer fraction, medial = 0
    # going from the toe toward the heel, stop where the outline (past the ball) starts widening again: the ankle
    # bones / leg take over the silhouette there
    keep, wmin = [], 1e9
    for p in plan:                                 # plan is toe -> heel (t decreasing)
        w = p[2] - p[1]
        if p[0] < 0.55 and w > wmin * 1.02:
            break
        if p[0] < 0.55:
            wmin = min(wmin, w)
        keep.append(p)
    res = dict(L=float(L), W=float(W), side=side, plan=sorted(keep),
               reg=dict(s=float(s), ch=int(ch), sole=sole, y_heel=float(y1p)))   # close-up px <-> body y, z (cm)
    if verbose:
        print("foot close-ups %s: side scale %.4f cm/px (length %.1f cm), top scale %.4f cm/px (ball width %.1f cm), "
              "plan t %.2f..1, ball at t %.2f" % (sex, s, L, st, W, res["plan"][0][0],
                                                  max(res["plan"], key=lambda p: p[2] - p[1])[0]), flush=True)
    return res


if __name__ == "__main__":
    sex = sys.argv[sys.argv.index("--") + 1]
    r = measure(sex, verbose=True)
    json.dump(r, open(os.path.join(C.WORK, f"{sex}_foot_meas.json"), "w"), indent=1)
