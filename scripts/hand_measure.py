"""Measure finger layout from hand_back masks (dorsal view, fingers up, thumb on the right).

Returns per finger (pinky..index, thumb): polyline of (x, y, width) from tip to web, in units of
hand length (wrist crease -> middle fingertip = 1), with x across (+ = thumb side) and y along (0 = wrist).
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import imgutil as iu


def track_fingers(mask):
    h = mask.shape[0]
    top = int(np.nonzero(mask.any(1))[0][0])
    tracks = []     # dict(rows=[], segs=[], alive=True, merged_at=None)
    for r in range(top, h):
        runs = C.runs_1d(mask[r])
        assigned = [None] * len(runs)
        for t in tracks:
            if not t["alive"]:
                continue
            a, b = t["segs"][-1]
            hits = [i for i, (c, d) in enumerate(runs) if c < b and d > a]
            if not hits:
                t["alive"] = False
                continue
            i = hits[0]
            if runs[i][1] - runs[i][0] > 1.5 * (b - a) + 6 and len(t["rows"]) > 30:
                t["alive"] = False          # run suddenly wider -> joined the palm
                t["merged_at"] = r
                continue
            if assigned[i] is not None:
                # this run is already claimed by another finger -> merge (web reached)
                t["alive"] = False
                t["merged_at"] = r
                other = tracks[assigned[i]]
                if other["merged_at"] is None:
                    other["merged_at"] = r
                    other["alive"] = False
                continue
            assigned[i] = tracks.index(t)
            t["rows"].append(r)
            t["segs"].append(runs[i])
        for i, rr in enumerate(runs):
            if assigned[i] is None and r < h * 0.7 and rr[1] - rr[0] < 0.06 * mask.shape[1]:
                # new finger tip appears (only if no merged palm owns this region)
                if not any(t["merged_at"] is not None and t["segs"][-1][0] <= rr[0] < t["segs"][-1][1] + 50
                           for t in tracks):
                    tracks.append(dict(rows=[r], segs=[rr], alive=True, merged_at=None))
                    assigned[i] = len(tracks) - 1
        if len(tracks) >= 5 and all(not t["alive"] for t in tracks):
            break
    tracks = [t for t in tracks if len(t["rows"]) > 30]
    return sorted(tracks, key=lambda t: -len(t["rows"]))[:5]


def wrist_row(mask):
    """Wrist ~ first row below the palm where width settles to ~forearm width."""
    h = mask.shape[0]
    w = iu.box_blur(mask.astype(np.float32), 0).sum(1)
    w = np.convolve(w, np.ones(9) / 9, mode="same")
    fore = np.min(w[int(h * 0.8):h - 6])
    widest = int(np.argmax(w[: int(h * 0.75)]))
    for r in range(widest, h - 6):
        if w[r] <= 1.12 * fore:
            return r
    return h - 6


def measure(sex, view="hand_back"):
    m = C.load_mask(sex, view)
    tr = track_fingers(m)
    flip = False
    th0 = max(tr, key=lambda t: t["rows"][0])
    if np.mean(th0["segs"][0]) < np.mean([np.mean(t["segs"][0]) for t in tr if t is not th0]):
        m, flip = m[:, ::-1].copy(), True      # thumb on the left (palm photo of the other side): mirror it
        tr = track_fingers(m)
    wr = wrist_row(m)
    tip_row = min(t["rows"][0] for t in tr)
    L = wr - tip_row
    # thumb = the track whose tip is lowest (appears last) ; others sorted by x
    thumb = max(tr, key=lambda t: t["rows"][0])
    fingers = sorted([t for t in tr if t is not thumb], key=lambda t: np.mean(t["segs"][0]))
    # palm centre x: middle of the 4 finger bases
    xs_base = [np.mean(f["segs"][-1]) for f in fingers]
    cx = (xs_base[0] + xs_base[-1]) / 2
    def poly(t):
        out = []
        for r, (a, b) in zip(t["rows"], t["segs"]):
            out.append(((((a + b - 1) / 2) - cx) / L, (wr - r) / L, (b - a) / L))
        return out
    wrist_w = m[wr].sum() / L
    # palm width at the web level of the index/pinky
    web = max(f["merged_at"] or 0 for f in fingers)
    r_palm = int(web + 0.12 * L)
    palm_runs = C.runs_1d(m[r_palm])
    pr = max(palm_runs, key=lambda ab: ab[1] - ab[0])
    res = dict(L_px=L, wrist_w=wrist_w, cx_px=float(cx), wrist_row=int(wr), img_w=int(m.shape[1]), img_h=int(m.shape[0]),
               palm=((pr[0] - cx) / L, (pr[1] - cx) / L, (wr - r_palm) / L),
               fingers=[poly(f)[::max(1, len(f["rows"]) // 12)] + [poly(f)[-1]] for f in fingers],
               thumb=poly(thumb)[::max(1, len(thumb["rows"]) // 12)] + [poly(thumb)[-1]])
    # outline of the palm/wrist/forearm per height (the run that contains the palm centre column)
    edges = []
    for yv in np.arange(-0.34, 0.56, 0.02):
        r = int(round(wr - yv * L))
        if not (0 <= r < m.shape[0]):
            continue
        runs = C.runs_1d(m[r])
        c = int(round(cx))
        run = next(((a_, b_) for a_, b_ in runs if a_ <= c < b_), None)
        if run is None:
            continue
        edges.append((float(yv), float((run[0] - cx) / L), float((run[1] - 1 - cx) / L)))
    res["edges"] = edges
    res["flipped"] = flip
    # debug image
    rgb = iu.load_rgb(os.path.join(C.REF, sex, view + ".png")) * 0.7
    if flip:
        rgb = rgb[:, ::-1].copy()
    cols = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1)]
    for k, t in enumerate(fingers + [thumb]):
        for r, (a, b) in zip(t["rows"], t["segs"]):
            c = (a + b) // 2
            rgb[r, max(0, c - 2):c + 3] = cols[k]
    rgb[wr - 2:wr + 3] = (0, 1, 1)
    rgb[r_palm - 1:r_palm + 2, pr[0]:pr[1]] = (1, 1, 1)
    iu.save_rgb(os.path.join(C.MASKS, f"debug_{sex}_{view}_tracks.png"), rgb)
    return res


if __name__ == "__main__":
    out = {}
    for s in ("male", "female"):
        out[s] = measure(s)
        out[s]["palm_photo"] = measure(s, "hand_palm")   # palm photo: used to nudge the thumb (hand_build)
    json.dump(out, open(os.path.join(C.WORK, "hands.json"), "w"), indent=1)
    for s, r in out.items():
        print("HAND", s, "L_px", r["L_px"], "wrist_w", round(r["wrist_w"], 3), "palm", [round(v, 3) for v in r["palm"]],
              "n_fingers", len(r["fingers"]),
              "tips", [tuple(round(v, 3) for v in f[0]) for f in r["fingers"]],
              "bases", [tuple(round(v, 3) for v in f[-1]) for f in r["fingers"]],
              "thumb tip/base", [round(v, 3) for v in r["thumb"][0]], [round(v, 3) for v in r["thumb"][-1]], flush=True)
