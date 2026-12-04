"""Lips for the three outputs: more polygons on the lips, the profile from below the nose to the chin fitted to the
side close-up (run after build_nose.py, before build_eyes.py).

  blender -b --factory-startup -P scripts/build_lips.py

The low-poly mouth (face_build.build_mouth: rings around a closed mouth, closed by a strip of quads between the upper
and the lower lip edge whose middle row, the lip line, is the point attribute "mouth_slit") has only a few vertices
across each lip, so
the profile could not follow the photo: the male lower lip stood up to 2.5 mm proud, the female crease below the lower
lip was 2 mm too shallow. This step (profile_fit.py: one topology in the three files, a rerun only refits)
  1. subdivides the skin faces of the lips once: those with their centre inside an ellipse around the mouth (the
     mouth corners x 1.05 across, MARGIN above the top and below the bottom of the lips) and of a strip below the
     lower lip down to the pogonion (CHIN_X x the half-width of the mouth: the crease above the chin; the male's
     landmarks, the same faces in the three files) and the mouth's strip; the strip's edges are split on the edge
     (no smoothing, which bowed them out over the slit); the new vertices are marked by the point attribute "lips"
     (1). (Older low-poly meshes without "mouth_slit": the closed mouth's interior is found by interior() and left
     out, only the lips' edges around it split flat.)
  2. moves the centre-line vertices from below the subnasale (the move fades in over TAPER) down to the pogonion
     (fading out over TAPER) onto the profile of the side close-up with hair, along their normal in the profile
     plane. The closed mouth's interior is left out; the lips' edges around it move only forward / back, onto the
     front of the outline at their height (along their normals they went onto the upper and the lower lip,
     opening the mouth); on a rerun they stay as placed (smoothed: step 3). The rest of the lips
     follows with a falloff in height (SIGMA; the lips curve back towards the corners) times one sideways (SIGMA_X
     x the half-width of the mouth), faded out between FADE x the half-width (nothing beyond the mouth corners
     moves as a band). Then the sides of the lips (and
     of the crease below them) are pushed back where they stand in front of the photo's silhouette at their height
     + ARCH x^2 (the low-poly lips are flatter across than the real ones).
  3. (the first time) smooths the lips' edges along the lip line (their centre then back onto the outline at its
     height) and relaxes the closed mouth's interior into a
     smooth surface between them, SLIT_DEPTH behind. The interior is kept in the point attribute "mouth_in" (1).
Each sex is fitted to its own photo; base_shared takes the male result as its Basis and the female one in Body_Sex.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import profile_fit as PF  # noqa: E402

MARGIN = 0.25           # cm above / below the lips: the faces subdivided (their centre within)
CHIN_X = 0.6            # x the half-width of the mouth: the strip below the lower lip, down to the pogonion
TOP = 0.2               # cm below the subnasale: fit from here (the nose step fits down to 0.5 cm below it) ...
TAPER = 0.3             # cm: ... the move fading in / out over this much at both ends
SIGMA = 0.2             # cm, falloff of the fit in height
SIGMA_X = 0.75          # x the half-width of the mouth: falloff sideways
FADE = (0.8, 1.2)       # x the half-width of the mouth: the fit and the push-back fade out sideways over this (by
                        # height alone they moved a band at the lip line out past the mouth corners)
ARCH = 0.12             # 1/cm: off the centre line the lips stay behind the photo's silhouette + ARCH x^2
SLIT_DEPTH = 0.05       # cm: the closed mouth's interior behind the surface spanning the lip line
CORNER_R = 0.25         # cm around each mouth corner: smoothed after the fit ...
CORNER_SMOOTH = 4       # ... this many rounds
RIM_SMOOTH = 4         # rounds of smoothing the lips' edges along the lip line
STRIP = "_mouth_strip"  # face layer (male file, first run): the closed mouth's strip, kept through the subdivision


def region(bm, P, skin, prof):
    """skin faces of the lips: as vertex index tuples"""
    f = prof["face"]
    am, zt, zl, zb = f["mouth_corner"][0], f["lip_top"], f["lip_line"], f["lip_bottom"]
    up, down = zt - zl + MARGIN, zl - zb + MARGIN
    ms = bm.verts.layers.int.get("mouth_slit")
    if ms is not None:          # the low-poly mouth's strip (face_build.mouth_strip): subdivided with the lips, flat
        return strip_region(bm, P, skin, prof, ms)
    # the closed mouth's interior: not subdivided (the smooth subdivision would push its new vertices out of the slit)
    inside = interior(P, skin, prof["face"])
    out = []
    for fc in bm.faces:
        if fc.material_index != 0:
            continue
        idx = [v.index for v in fc.verts]
        if not all(skin[i] for i in idx) or any(i in inside for i in idx):
            continue
        if lips_face(P[idx].mean(0), am, zl, up, down, prof["d"]["z_pog"], zb):
            out.append(tuple(sorted(idx)))
    # the lips' edges along the lip line (around the interior): split on the edge, not smoothed out over the slit
    bm.verts.ensure_lookup_table()
    rim = {e.other_vert(bm.verts[i]).index for i in inside for e in bm.verts[i].link_edges} - inside
    flat = {tuple(sorted(v.index for v in e.verts)) for i in rim for e in bm.verts[i].link_edges
            if all(v.index in rim for v in e.verts)}
    print("lips: mouth half-width %.2f cm, lip top %.2f / line %.2f / bottom %.2f cm; %d vertices of the mouth's "
          "interior left out, %d lip-edge edges split flat" % (am, zt, zl, zb, len(inside), len(flat)), flush=True)
    return out, flat


def lips_face(m, am, zl, up, down, z_pog, zb):
    """a face centre m on the lips (ellipse around the mouth) or on the strip below them down to the pogonion"""
    dz = m[2] - zl
    lips = (m[0] / (1.05 * am)) ** 2 + (dz / (up if dz > 0 else down)) ** 2 < 1.0
    crease = abs(m[0]) <= CHIN_X * am and z_pog <= m[2] <= zb
    return m[1] < -3.0 and (lips or crease)


def strip_region(bm, P, skin, prof, ms):
    """the lips' faces and the closed mouth's strip (faces with a "mouth_slit" vertex: marked by the face layer
    STRIP for fit_sex); flat: all the strip's edges (its new vertices stay on it, between the lips)"""
    f = prof["face"]
    am, zt, zl, zb = f["mouth_corner"][0], f["lip_top"], f["lip_line"], f["lip_bottom"]
    up, down = zt - zl + MARGIN, zl - zb + MARGIN
    lay = bm.faces.layers.int.get(STRIP) or bm.faces.layers.int.new(STRIP)
    out, flat, n_strip = [], set(), 0
    for fc in bm.faces:
        idx = [v.index for v in fc.verts]
        strip = any(v[ms] for v in fc.verts)
        fc[lay] = int(strip)
        if strip:
            n_strip += 1
            flat |= {tuple(sorted(v.index for v in e.verts)) for e in fc.edges}
        elif fc.material_index != 0 or not all(skin[i] for i in idx) or not lips_face(
                P[idx].mean(0), am, zl, up, down, prof["d"]["z_pog"], zb):
            continue
        out.append(tuple(sorted(idx)))
    print("lips: mouth half-width %.2f cm, lip top %.2f / line %.2f / bottom %.2f cm; the closed mouth's strip: %d "
          "faces, %d edges split flat" % (am, zt, zl, zb, n_strip, len(flat)), flush=True)
    return out, flat


def interior(P, skin, face):
    """vertex indices of the closed mouth's interior: tucked in behind the lip line, squeezed flat (face_build.
    build_mouth), so another skin vertex at nearly the same place (x, z) stands in front of each"""
    am, zt, zl, zb = face["mouth_corner"][0], face["lip_top"], face["lip_line"], face["lip_bottom"]
    S = np.nonzero(skin & (np.abs(P[:, 2] - zl) < zt - zb + 2 * MARGIN) & (np.abs(P[:, 0]) < 1.2 * am) &
                   (P[:, 1] < -3.0))[0]
    return {i for i in S if np.any((np.abs(P[S, 0] - P[i, 0]) < 0.15) & (np.abs(P[S, 2] - P[i, 2]) < 0.1) &
                                   (P[S, 1] < P[i, 1] - 0.08))}


def tidy_mouth(bm, inside):
    """the lips' edges along the lip line (the vertices around the interior) smoothed along it (height and depth;
    the fit moves neighbours a little differently: a wavy line), then the interior relaxed into a smooth surface
    spanning the lip line (the edges fixed), set back SLIT_DEPTH: after the fit some of it stuck out between the
    lips"""
    bm.verts.ensure_lookup_table()
    rim = [bm.verts[j] for j in sorted({e.other_vert(bm.verts[i]).index for i in inside
                                        for e in bm.verts[i].link_edges} - set(inside))]
    rs = set(rim)
    for _ in range(RIM_SMOOTH):
        new = {}
        for v in rim:
            nb = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in rs]
            if len(nb) == 2:                        # along the line (the corners stay)
                m = (nb[0].co + nb[1].co) / 2
                new[v] = (0.5 * (v.co.y + m.y), 0.5 * (v.co.z + m.z))
        for v, (y, z) in new.items():
            v.co.y, v.co.z = y, z
    vs = [bm.verts[i] for i in sorted(inside)]
    for _ in range(30):
        new = {v: sum((e.other_vert(v).co for e in v.link_edges), v.co * 0) / len(v.link_edges) for v in vs}
        for v, c in new.items():
            v.co = c
    for v in vs:
        v.co.y += SLIT_DEPTH / 100


def smooth_corners(bm, rim):
    """the vertices within CORNER_R of each mouth corner (the outermost lip-edge vertex) smoothed: the lips' rows
    converge there, and the fit and the push-back moved them by different amounts (the upper and the lower lip's
    faces crossed by a few tenths of a millimetre)"""
    bm.verts.ensure_lookup_table()
    out = []
    for side in (1, -1):
        c = max((bm.verts[i] for i in rim), key=lambda v: side * v.co.x).co.copy()
        out += [v for v in bm.verts if v.link_faces and all(f.material_index == 0 for f in v.link_faces)
                and (v.co - c).length < CORNER_R / 100]
    for _ in range(CORNER_SMOOTH):
        new = {v: sum((e.other_vert(v).co for e in v.link_edges), v.co * 0) / len(v.link_edges) for v in out}
        for v, m in new.items():
            v.co = v.co.lerp(m, 0.5)
    return len(out)


def fit_sex(bm, sex, prof):
    d, am = prof["d"], prof["face"]["mouth_corner"][0]
    bm.verts.ensure_lookup_table()
    P = np.array([v.co for v in bm.verts]) * 100
    lay_in = bm.verts.layers.int.get("mouth_in")
    first = lay_in is None                          # the interior is found once and kept (point attribute
    if first:                                       # "mouth_in"): relaxed, it no longer stands out clearly
        lay_in = bm.verts.layers.int.new("mouth_in")
        st = bm.faces.layers.int.get(STRIP)
        if sex == "male" and st is not None:        # the strip (subdivided): its vertices off the lips
            INSIDE[:] = sorted(v.index for v in bm.verts if v.link_faces and all(f[st] for f in v.link_faces))
        elif sex == "male":                         # one topology: the male's (deeper, clearer) interior for both
            lay = bm.verts.layers.int["lips"]       # among the low-poly vertices: the new rows lie closer together
            old = np.array([v[lay] == 0 for v in bm.verts])
            INSIDE[:] = sorted(interior(P, PF.skin_mask(bm) & old, prof["face"]))
        if st is not None:
            bm.faces.layers.int.remove(st)
        for i in INSIDE:
            bm.verts[i][lay_in] = 1
    inside = {v.index for v in bm.verts if v[lay_in]}
    rim = {e.other_vert(bm.verts[i]).index for i in inside for e in bm.verts[i].link_edges} - inside
    moved, n_mid = PF.fit(bm, prof["pts"], d["z_sub"] - TOP, d["z_pog"], SIGMA, SIGMA_X * am, taper_top=TAPER,
                          taper_bot=TAPER, zonly=True, x_near=FADE[1] * am, front_only=True,
                          x_fade=(FADE[0] * am, FADE[1] * am),
                          skip=inside if first else inside | rim, level=rim if first else ())
    if first:                                       # (once: both work on their own result)
        tidy_mouth(bm, inside)
        pts = prof["pts"]
        for i in rim:                               # the smoothing moved the lips' edges up / down: on the centre
            v = bm.verts[i]                         # line, back onto the outline at their new height
            row = pts[np.abs(pts[:, 1] - v.co.z * 100) < 0.015]
            if abs(v.co.x) < 1e-5 and len(row):
                v.co.y = row[:, 0].min() / 100
    pushed = PF.silhouette(bm, prof["pts"], d["z_sub"] - TOP, d["z_pog"], ARCH, FADE[1] * am,
                           x_fade=(FADE[0] * am, FADE[1] * am))
    n_c = smooth_corners(bm, rim)
    print("%s: mouth interior %d vertices%s; sides pushed back up to %.2f mm; %d corner vertices smoothed" % (
        sex, len(inside), ", relaxed" if first else "", pushed, n_c), flush=True)
    return max(moved, pushed), n_mid


INSIDE = []
PROF = {sex: PF.outline(sex, lambda d: d["z_sub"] - TOP, lambda d: d["z_pog"], "lips") for sex in ("male", "female")}
PF.run("lips", region, fit_sex, PROF)
