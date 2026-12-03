"""Run: blender -b --factory-startup -P scripts/extract_masks.py
Writes work/masks/<sex>_<view>.png and work/masks/debug_<sex>_<view>.png plus work/masks/bbox.json
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import imgutil as iu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "References")
OUT = os.path.join(ROOT, "work", "masks")
os.makedirs(OUT, exist_ok=True)

VIEWS = ["front", "side", "back", "head_front", "head_side", "head_front_bald", "head_side_bald",
         "hand_back", "hand_palm", "hand_side", "foot_top", "foot_side"]
only = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

info = {}
for sex in ("male", "female"):
    for v in VIEWS:
        key = f"{sex}_{v}"
        if only and key not in only:
            continue
        p = os.path.join(REF, sex, v + ".png")
        if not os.path.exists(p):
            continue
        rgb = iu.load_rgb(p)
        m = iu.segment(rgb)
        ys, xs = np.nonzero(m)
        info[key] = dict(w=int(m.shape[1]), h=int(m.shape[0]),
                         top=int(ys.min()), bottom=int(ys.max()),
                         left=int(xs.min()), right=int(xs.max()))
        iu.save_rgb(os.path.join(OUT, key + ".png"), m.astype(np.float32))
        dbg = rgb * 0.6
        dbg[m] = dbg[m] * 0.5 + np.array([0.0, 0.5, 0.0])
        # outline in red
        e = m ^ (iu.box_blur(m.astype(np.float32), 1) > 0.99)
        dbg[e] = (1, 0, 0)
        iu.save_rgb(os.path.join(OUT, "debug_" + key + ".png"), dbg)
        print(key, info[key], flush=True)

bb = os.path.join(OUT, "bbox.json")
old = json.load(open(bb)) if os.path.exists(bb) else {}
old.update(info)
json.dump(old, open(bb, "w"), indent=1)
