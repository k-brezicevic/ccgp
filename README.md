# CCGP – low-poly base meshes from reference photos

Male (177.5 cm) and female (164.6 cm) bald base meshes in underwear, generated in Blender 5.1 from front/side/back
photos plus head, hand and foot close-ups. Everything runs headless with Blender's bundled Python (numpy only).

## Output

| file | verts / tris | notes |
|---|---|---|
| `output/male_base.blend` / `.fbx` | 10,701 / 21,398 | A-pose, symmetric; 10,444 quads, 460 tris, 16 n-gons; no self-intersections, manifold |
| `output/female_base.blend` / `.fbx` | 10,701 / 21,398 | the male topology refitted to her shape (same vertex order) |
| `output/base_shared.blend` / `.fbx` | 10,701 / 21,398 | male mesh with the parameters as shape keys (`Body_Sex`: 0 male, 1 female) |

`male_base.blend` and `female_base.blend` also contain the hidden high-res fitted hull (`<sex>_hull`, useful as a sculpt / shrinkwrap target)
and front/side reference image empties (linked from `References/`, which is not in this repo).

Topology: QuadriFlow body (~2 cm faces) + separately remeshed head (~0.8 cm) joined at the neck; procedural hands
with separate fingers; face rebuilt with concentric loops around the eyes (5), mouth (6), nose wings and nostrils (4 each);
extruded ears with rim and concha. The centre-line profile is fitted to the side close-up to ~1 mm.

## Pipeline

Needs the reference photos in `References/<male|female>/` (`front, side, back, head_front, head_side,
head_front_bald, head_side_bald, hand_back, hand_palm, hand_side, foot_top, foot_side`.png). From Git Bash:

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

## Parameters (Blender extension)

`output/base_shared.blend` / `.fbx` holds the male mesh with the character parameters as shape keys (morph targets
in UE5). Currently one: `Body_Sex` (0 = male, 1 = female).

`params/ccgp_params.json` lists the parameters: group, label, range, default and end labels. The **CCGP Character**
extension (`blender_ext/ccgp_character/`) shows them as grouped sliders in the 3D view sidebar (N panel, "CCGP" tab),
with reset buttons and "Apply Ranges" (slider ranges from the file). Shape keys the file does not list still appear,
grouped by name prefix (`Face_Jaw` -> "Face").

```bash
bash scripts/build_extension.sh        # -> dist/ccgp_character-<version>.zip
```

Install: Blender > Edit > Preferences > Get Extensions > drop-down (top right) > Install from Disk, pick the zip (or
drag the zip into Blender). With a .blend inside this repo open, the panel reads `params/ccgp_params.json` directly,
so edits show up without rebuilding; elsewhere it uses the copy bundled in the zip.

New parameter: add a shape key named `<Group>_<Name>` and an entry in `params/ccgp_params.json`.
