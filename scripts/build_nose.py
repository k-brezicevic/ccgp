"""Nose for the three outputs: more polygons on the tip and the ridge, the profile fitted to the side close-up (run
after build_rig.py, before build_lips.py and build_eyes.py).

  blender -b --factory-startup -P scripts/build_nose.py

The low-poly face (face_build.py) leaves only a few vertices on the tip of the nose and on the ridge, and the male tip
cut straight back to the columella (up to 5 mm short of the photo). This step (profile_fit.py: one topology in the
three files, a rerun only refits)
  1. subdivides the skin faces of the tip lobule and columella once (within REGION_R of the tip and REGION_X of the
     centre line, clear of the nostrils) and of the ridge (the same strip up to RIDGE_TOP below the nasion: the
     low-poly ridge has too few centre-line vertices to follow the photo's gentle curves); the new vertices are
     marked by the point attribute "nose" (1).
  2. moves the centre-line vertices from the nasion (the move tapers to nothing over the top TOP_TAPER) to FIT_BELOW
     below the subnasale onto the profile of the side close-up with hair, along their normal in the profile plane;
     the rest of the nose follows with a falloff (FIT_SIGMA in the profile plane, FIT_SIGMA_X sideways), so the tip
     moves as a whole and the nostrils a little.
Each sex is fitted to its own photo; base_shared takes the male result as its Basis and the female one in Body_Sex.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import profile_fit as PF  # noqa: E402

REGION_R = 2.0          # cm from the tip: faces subdivided (their centre within)
REGION_X = 0.45         # cm from the centre line (face centre; the nostril rings start further out)
RIDGE_TOP = 0.2         # cm below the nasion: the ridge strip (REGION_X wide) is subdivided up to here
TIP_ABOVE = 1.2         # cm: look for the mesh's tip up to this far above the photo's tip
TOP_TAPER = 0.3         # cm: the fit of the centre line fades out over this much below the nasion
FIT_BELOW = 0.5         # cm: fit the centre line down to this far below the subnasale
FIT_SIGMA = 0.25        # cm, falloff of the fit in the profile plane (y, z)
FIT_SIGMA_X = {"male": 0.7, "female": 0.6}    # cm, falloff sideways


def region(bm, P, skin, prof):
    """skin faces of the tip lobule / columella, and of the ridge (the centre strip up to RIDGE_TOP below the
    nasion): as vertex index tuples"""
    d = prof["d"]
    c = np.nonzero(skin & (np.abs(P[:, 0]) < 1e-3) & (P[:, 2] > d["z_sub"]) & (P[:, 2] < d["z_nose"] + TIP_ABOVE))[0]
    tip = c[np.argmin(P[c, 1])]                  # the most forward centre-line vertex
    z_ridge = d["z_nas"] - RIDGE_TOP
    print("nose tip vertex %d at %s cm" % (tip, np.round(P[tip], 2)), flush=True)
    out = []
    for f in bm.faces:
        if f.material_index != 0:
            continue
        idx = [v.index for v in f.verts]
        if not all(skin[i] for i in idx):
            continue
        m = P[idx].mean(0)
        if abs(m[0]) <= REGION_X and (np.linalg.norm(m - P[tip]) <= REGION_R or
                                       (P[tip, 2] <= m[2] <= z_ridge and m[1] < -3.0)):   # the face, not the back
            out.append(tuple(sorted(idx)))
    return out


def fit_sex(bm, sex, prof):
    d = prof["d"]
    return PF.fit(bm, prof["pts"], d["z_nas"], d["z_sub"] - FIT_BELOW, FIT_SIGMA, FIT_SIGMA_X[sex],
                  taper_top=TOP_TAPER)


PROF = {sex: PF.outline(sex, lambda d: d["z_nas"], lambda d: d["z_sub"] - FIT_BELOW, "nose")
        for sex in ("male", "female")}
PF.run("nose", region, fit_sex, PROF)
