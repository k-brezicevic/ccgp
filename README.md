# CCGP – low-poly base meshes from reference photos

Male (178 cm) and female (165 cm) base meshes in underwear, generated in Blender 5.1 from front/side/back
photos plus head, hand and foot close-ups. Everything runs headless with Blender's bundled Python (numpy only).

## Output

| file | tris | notes |
|---|---|---|
| `output/male_base.blend` / `.fbx` | ~11.8k | A-pose, symmetric, all-quad except ~180 tris (neck/wrist joins, centre line) |
| `output/female_base.blend` / `.fbx` | ~11.9k | same |

Each `.blend` also contains the hidden high-res fitted hull (`<sex>_hull`, useful as a sculpt / shrinkwrap target)
and front/side reference image empties (linked from `References/`, which is not in this repo).

Topology: QuadriFlow body (~2 cm faces) + separately remeshed head (~0.8 cm) joined at the neck; procedural hands
with separate fingers; face rebuilt with concentric loops around the eyes (5), mouth (6), nose wings and nostrils (4 each);
extruded ears with rim and concha. The centre-line profile is fitted to the side close-up to ~1 mm.

## Pipeline

Needs the reference photos in `References/<male|female>/` (`front, side, back, head_front, head_side,
hand_back, hand_palm, hand_side, foot_top, foot_side`.png). From Git Bash:

```bash
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
"$B" -b --factory-startup -P scripts/extract_masks.py          # silhouettes -> work/masks
"$B" -b --factory-startup --python-expr "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import runpy; runpy.run_path('scripts/hand_measure.py', run_name='__main__')"
bash scripts/run_all.sh male female                             # hull -> low-poly -> renders (~5 min)
```

| script | what it does |
|---|---|
| `extract_masks.py`, `imgutil.py` | segment each photo from the grey backdrop |
| `common.py` | photo <-> world mapping (feet at z=0, stature from config) |
| `head.py` | head profile/width from the close-ups, landmark calibration |
| `face_landmarks.json` | hand-placed face landmarks (pixel coords); verify with `check_landmarks.py` |
| `hand_measure.py` | finger layout from `hand_back` |
| `build_hull.py` | visual-hull target mesh (front+side silhouettes, head from close-ups, profile fit) |
| `build_lowpoly.py`, `face_build.py`, `hand_build.py` | retopology, face loops, ears, hands, mirror, export |
| `render_compare.py`, `render_hand.py`, `render_views.py`, `render_zoom.py` | overlay / close-up renders to `work/renders` |
| `profile_check.py` | centre-line profile deviation vs the side photo, in mm |

Settings: stature in `common.py` (`HEIGHT`), mesh density per character in `run_all.sh` (body and head quad targets),
nostril/eye/mouth proportions in `face_build.py`.
