"""Skin colour textures from the reference photos, projected onto the shared UVs (run after build_uvs.py).

  blender -b --factory-startup -P scripts/build_textures.py -- [male] [female] [hair]
  mouth: only the mouth interior's map (procedural)
  hair: only the brow, lash and scalp hair textures (with the photo colour gains of the last full run,
        work/<sex>_tex_gains.json)
  eye: only the eyeball map (iris / pupil sizes: common.EYE_IRIS_MM, EYE_PUPIL_MM), with those gains: seconds,
       the same map as a full run
  env: TEX_ALIGN_DEBUG=1 (work/renders/<sex>_align_<view>.png), TEX_RES=2048 (texture size), TEX_PREVIEW=1 (also render the textured mesh next to the photos into
       work/renders/<sex>_tex_*.png), TEX_SEEN_DEBUG=1 (photo coverage per set: work/renders/<sex>_<set>_seen.png,
       grey = photo, red = fill; and the fill's skin detail, _detail.png), TEX_FILL_DETAIL=0 (smooth fill)

Every texel of the Head and Body sets gets its 3D point and normal on <sex>_base (rest pose), and is coloured from
the photos that see it: front, side and back full-body shots, the side re-shoot in a T pose (side_skin_t.png: the
flank, the side of the torso and the outer thigh, which the hanging arm hides in the side photo; its raised arm,
pointing at the camera, masks the shoulder's rows; arm texels do not use it), the bald head close-ups (front and
side), the hand close-ups (back of the hand; the palm, warped onto the mesh hand's outline, also for the inner
forearm; the thumb side) and the foot close-ups (warped onto the mesh foot's outline: the side photo for the outer
side, and flipped for the inner side except the toes; the top photo for the top of the foot and the toes, up to the
instep; the front half of the foot then fades into plain skin colour, FOOT_PLAIN); a <name>_skin.png re-shoot (skin-coloured underwear, no straps) replaces <name>.png, aligned onto its
silhouette (head_side_bald_skin.png too). The
photos are registered to the model exactly as in render_compare.py (orthographic). Per photo, the weight is
  facing^3 (normal towards the camera) x visible (z-buffer of the mesh in that view) x valid (inside the photo's
  silhouette, skin-coloured: background, underwear and straps are excluded; feathered at the edges) x resolution
  (the close-ups count 16x); around the mouth (MOUTH_ZONE) only the front photos. The nostrils are shaded in around
  the mesh openings (point attribute "nostril") at the photos' size: the openings are smaller than the photos'
  nostrils
The side photos show one side of the body; the other side uses them mirrored (so do the hand close-ups: the left
hand). Before blending, each photo's colour is matched to the front photo (median ratio where they overlap). The back
photo also colours the back of the neck, up to just below the hairline (the hair shell's lower edge). Texels no
photo sees (inner legs and upper arms, armpits, soles, the toes' inner side, the back of the skull) get the colour diffused over the mesh
from the seen skin around them (continuous across UV seams), the photos fading into it over EDGE_SOFT cm, plus skin
detail mirrored in from the nearest well-seen skin of the same UV island (fill_detail); pull-push pads the islands for
mipmapping.

Output: output/textures/<sex>_<Head|Body|Eye|Brow|Lash|Hair|Mouth>_BaseColor.png (sRGB; Eye: procedural, colours from
the close-up; Mouth: procedural (mouth bag, teeth and gums, tongue); Brow: procedural hair strands with alpha, shape / density / colour from the close-up; Lash: procedural
lashes with alpha, the brow hair colour darkened; Hair: the scalp hair shell, colour and hairline (alpha) projected
from the close-ups with hair, hair.py).
Shared topology and UVs: every texture fits every
mesh, so the sexes (and future subjects) can be blended.
"""
import itertools
import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import brow as BR  # noqa: E402
import common as C  # noqa: E402
import hair as HR  # noqa: E402
import head as HEAD  # noqa: E402
import imgutil as iu  # noqa: E402

RES = int(os.environ.get("TEX_RES", "2048"))
UV_MARGIN = 1.5          # texels: the islands' edge texels just outside their triangles are sampled too (rasterize_uv):
                          # texture filtering mixes them in along the UV seams
PREVIEW = os.environ.get("TEX_PREVIEW", "0") != "0"
DEBUG_ALIGN = os.environ.get("TEX_ALIGN_DEBUG", "0") != "0"
DEBUG_SEEN = os.environ.get("TEX_SEEN_DEBUG", "0") != "0"
DETAIL = os.environ.get("TEX_FILL_DETAIL", "1") != "0"
SETS = ("Head", "Body")                  # material index 0, 1
TEX_DIR = os.path.join(C.OUTPUT, "textures")
os.makedirs(TEX_DIR, exist_ok=True)
CLOSEUP_WEIGHT = 16.0
THUMB_NAIL = 45.0         # deg: the mesh thumb's nail faces this far from the back of the hand towards the thumb side
                          # (hand_thumb: the hand_side photo's thumb, nail to the camera, projected along it)
THUMB_ERODE = 10          # px (the hand_side photo): the thumb photo's outline left out
# the nail across the hand_side photo's thumb (fractions of its width; the nail at its outer edge, the photo's thumb
# turned a little): put on the mesh thumb at the photo's size, its centre THUMB_NAIL_AT across the mesh thumb's outline
# (from the outer side: where the photo, stretched to the outline, had it), the skin either side stretched to the
# outline, the outer side (next to none in the photo) the inner side's skin mirrored. Stretched with the skin, the
# nail came out too wide and its inner edge ran along the thumb's UV seam
THUMB_NAIL_SPAN = {"male": (0.04, 0.67), "female": (0.045, 0.63)}
THUMB_NAIL_AT = 0.36
# the nail's length in the hand_side photo (px from the thumb's tip to the cuticle) and how much longer it is put on the
# mesh (the skin above it squeezed to make room, within THUMB_NAIL_ROOM nail lengths from the tip)
THUMB_NAIL_LEN = {"male": (103, 1.0), "female": (102, 1.25)}
THUMB_NAIL_ROOM = 2.5
# the grooves along the nail's sides (the photo's skin folds, dark) lightened by this much towards the skin beside
# them, along the nail: on the mesh thumb (no groove in its shape) the inner one, turned away from the view, read as a
# dark seam down the side of the thumb, the nail a pale strip next to it
THUMB_FOLD = 0.8
# the hand_side photo's shadowed gaps between its overlapping fingers (the index finger in front of the middle one): pixels
# darker than this x their surroundings (within the second, px) that run at least the third (px) along the fingers are
# painted over with the skin round them (warped onto the mesh's outline, the gap lay along the index finger's side, on
# its UV seam: a dark line down it)
FINGER_GAPS = (0.9, 8, 15)
FINGER_SHADOW = 0.75      # also any pixel darker than this x its surroundings (the shadows where the fingertips overlap:
                          # a dark spot on the middle fingertip, which only this photo sees)
THUMB_OWN = 0.1           # the thumb photo's weight (x CLOSEUP_WEIGHT) from which the other photos leave the thumb to
                          # it (their nails, seen obliquely, sat elsewhere on it)
# the back of the hand photo's thumbnail is painted over with the skin round it: an ellipse fitted to the nail-coloured
# pixels (less saturated than the thumb's skin by THUMBNAIL_SAT) at the thumb's tip, THUMBNAIL_SIZE standard deviations.
# The photo sees the thumb from above, the nail at an angle, and on the mesh thumb (posed differently) it came out on
# the side of the thumb, by the UV seam, where the thumb photo doesn't reach: a white streak next to the nail
THUMBNAIL_SAT = 0.08
THUMBNAIL_SIZE = 2.6
SIDE_OFF_PALM = (0.2, 0.5)  # the hand_side photo leaves the palm to the palm photo: texels facing the palm's way (normal
                          # . palm normal) more than the first fade out, none past the second
WEB_LIFT = (1.2, 1.0, 0.95, 0.9)  # the palm photo's skin fold at the thumb web (squeezed by the warp onto the mesh's web: a
                          # dark spot): within the first cm of the mesh's web, fading out over the second, pixels darker
                          # than the third x the skin round them (per channel) are lightened towards it by the fourth (in log)
SIDE_DETAIL = (0.3, 0.5)  # the hand_side photo's detail below the first (cm) kept at the second of its contrast (lit at a
                          # grazing angle, its creases on the side of the index finger were brown lines)
JOINT_CREASE_SHIFT = 0.5  # the palm photo's DIP / PIP creases moved this part of the way onto the mesh's joints
PALM_FOREARM = (0.05, 0.3)  # hand weight: the palm photo's forearm part below the first, faded out by the second (the
                            # wrist): its shading by viewing angle divided out, its level matched to the outer forearm
PALM_FOREARM_FADE = 5.0    # cm: on the forearm the palm photo's share fades in from its edge (towards the elbow and the
                            # outer forearm) over this (its weight, 16x the full-body photos', made a sharp edge)
HEAD_FADE = 8.0             # cm: the same for the head close-ups (the neck, the upper back and chest, the shoulders)
HEAD_FADE_FRONT = 4.0       # cm: over the front of the neck (by the skin's facing, from HEAD_FADE at the sides) (the
                            # throat to the front close-up down to near its photo's bottom: over 8 cm the full-body
                            # photo's soft colour had half the throat, the neck muscles and the notch faint)
HEAD_FADE_HOLE = 1.0        # cm: gaps in the head close-ups narrower than about this (moles on the throat the skin test
                            # leaves out) do not start their fade (one did: the throat went to the full-body photo, soft)
HEAD_FRONT_Z = (-4.0, -1.5)  # cm from the neck seam: the front close-up fades in between these heights (the side one
                            # between -8 and -2): over the throat it has the Adam's apple and the neck muscles, which the
                            # full-body photo shows soft; lower, near its photo's bottom, its collarbones sit about a cm
                            # above the mesh's (a second line above them)
HEAD_FADE_TOP = (3.0, 6.0)  # cm above the neck seam: the head close-ups' colour match (edge_match) eased out from the
                            # first to the second (round the ears, the hairline and the face they stay as they are)
EDGE_MATCH = (0.5, 2.0, 6.0)  # cm: edge_match's averaging radius for the close-up's own colour (fine, so its shading
                            # gradients towards the border are matched too), for the others' colour next to it (6 cm further
                            # from them), and how far in it reaches
SEEN_W = 0.05              # a texel's photo weight below which it blends into the fill
PALM_FINGER_MAX = 1.5     # the palm close-up's shading by viewing angle divided out on the fingers: at most this factor
                          # (fully, the finger sides seen at a grazing angle came out pale)
SIDE_MATCH = (0.4, 1.5)   # cm: the hand_side photo's colour matched locally to the back / palm photo where they overlap
                          # (measured within the first), the match fading out over the second (seen at a grazing
                          # angle, its view of the back of the fingers is darker and browner than the back photo's,
                          # its view of the palm side redder: one gain for the photo left a light / dark edge)
THUMB_MATCH = (0.4, 1.0)  # cm: the thumb photo's colour matched to the photos it meets, measured within the first of
                          # this along its edge, the match fading out over the second into the thumb (the photo darkens
                          # towards the thumb's sides, which turn away from its camera)
FOOT_TOP_CUT = 0.6         # foot_top: used up to this fraction of the foot length behind the toe tips
FOOT_TOP_Z = 12.0          # foot_top: the mesh below this height (cm) only
FOOT_TOP_FADE = 3.0        # foot_top: fades in over this many cm from the cut
SOLE_SHADOW = 1.5          # cm above the sole: the foot side close-up's dark pixels there are the contact shadow
FLAT_SCALE = (0.8, 4.0)    # cm: the flipped foot close-up loses its shading between these scales (flatten_shading)
# the front of the foot (the toes) is plain skin colour: from FOOT_PLAIN x the foot length behind the toe tips
# forwards, the texture fades over FOOT_PLAIN_FADE cm into the foot's skin colour (the median of the top of the foot
# just behind that line); no photo detail on the toes
FOOT_PLAIN = 0.5
FOOT_PLAIN_FADE = 3.0
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# side photos: the hanging arm covers the side of the torso and the outer thigh, and the photo's hand reaches further
# (lower, wider) than the mesh hand. The mesh arm's outline grown by ARM_MARGIN cm, and the hand's also extended
# HAND_DROP cm downwards, is taken by arm texels only
ARM_MARGIN = 2.0
HAND_DROP = 8.0
BORDER_LIFT = (1.0, 0.35, 2.0)  # cm: the back photo's border band round the neck (from where its share is between 5 and
                            # 95 %), and the radii between which its brightness is evened out there (lines along it; finer
                            # skin detail kept)
BORDER_LIFT_Z = (-8.0, 8.0)  # cm from the neck seam: where (eased out over 2 cm at both ends)
BORDER_GRAZE = 0.35        # and where the photos see the skin this squarely at most (their weighted facing)
BORDER_LIFT_MAX = 1.3       # at most this factor (either way)
UNDER_JAW_SOFT = 0.6        # cm: the jaw's underside's colour (below) eased out over about this on the skin beyond it
                            # (by the normals alone it ended within a mm or two at the jaw's edge: a line along it; eased
                            # out within it as well, the photos' stretched streaks showed through; its grain, eased out
                            # too, came out streaked on the jaw's front, and taken from next to the wider area, streaked)
UNDER_JAW = (0.45, 0.7, 0.4, 2.0, 0.2)  # the jaw's underside (normals facing down from the first, fully past the
                            # second; next to where most of the skin within 1.5 cm faces down past their mean): the mean
                            # colour within the fourth cm, the detail finer than the third cm kept to +- the fifth
CHIN_GRAIN = (2.4, 1.0, 0.3, 0.15, 0.35, {"male": 1.6, "female": 0.8})  # there the fine detail (stretched, edge-on: streaks) from the chin's front
                            # instead: the skin in the first x second cm rectangle (in UV) nearest it, seen squarely, below
                            # the lips, its detail finer than the fourth cm (to +- the fifth) tiled over it, the tiles
                            # overlapping by the third cm (cross-faded, their contrast kept), its contrast times the
                            # sixth's (the male stubble's coarser shading, beyond the fourth cm, not taken; the female
                            # skin smoother there than on the chin)
CLOSEUP_ORIG = (0.0, 1.5, 1.0)  # the head close-ups' original photos (not the _bald edits) on the lower face, the jaw and
                            # the neck: below the lip line + the first cm (fading in over the second), in the side one also
                            # in front of the ear's bottom + the third cm (behind it, the nape's hair). The bald edits
                            # came out softer there, the side one without the stubble under the jaw
SIDE_CHIN_CUT = (35.0, 55.0, 1.0, (0.1, 0.35))  # deg, cm: below the lip line (fading in over the third cm) the side close-up left out
                            # round the chin, within the first angle of straight ahead seen from below the ear (round the
                            # jaw, as the jaw step's stations), fully in from the second: the chin and the front of the jaw
                            # are the front one's (the two, not quite in register there, averaged: the chin's stubble came
                            # out blurred; by the normals, the rounded chin's lower half, facing aside, kept the side one);
                            # only where the skin faces the front camera by the fourth (from its first to second): the
                            # chin's underside, which it sees edge-on, a light streak, keeps both
UNDER_JAW_FACING = {"male": (0.7, 0.9)}  # per sex: UNDER_JAW's first two instead (the male chin, lowered and
                            # rounded, and his jaw's edge, carved crisper, face down more: from 0.45 their front, which
                            # the photos see squarely enough, came out smoothed, a grey band under a seam across the chin)
UNDER_JAW_CREASE = (1.0, 0.1, 1.0, 0.3)  # next to it (within the first cm, on the throat): the chin's shadow in the
                            # photos (a dark, saturated crescent above the Adam's apple) replaced by the skin around it:
                            # where the brightness within the second cm is below that within the third, the colour within
                            # the third taken (fully from the fourth's fraction darker; never darkened)
BACK_FEATHER = 1.5          # cm: the back photo eased in from its edge (over the skin) round the neck, between
BACK_FEATHER_Z = (-8.0, 8.0)  # these heights from the neck seam (cm)
SIDE_FEATHER = 1.5          # cm: under the jaw, the side close-up's share of the two close-ups' weight eased in from
                            # its edge over about this (its outline of the throat, seen edge-on: its weight, ~8x the front
                            # one's there, ended within 4 mm, a curved line from below the ear along the jaw's underside),
SIDE_FEATHER_Z = (-1.0, 0.5)  # from this far above the neck seam to this far below the lip line, eased out smoothly over
                              # 2 cm (at 2 cm the shield's top corners, 3.3 cm below the lip line, kept a third of the edge;
                              # eased out linearly, a faint line along where it was full)
SIDE_MATCH_Z = (1.0, 2.0)   # cm: and the front close-up's colour matched to the side one's where they meet there (lighter
                            # under the jaw: a shield), from this far above the neck seam to this far below the lip line
                            # (eased in over 2 cm; up to 0.5 cm, a line along the cheek above the jaw)
# the side close-up's eye (face_landmarks.json side: from its outer corner to the cornea's front, the crease to the
# lower lid) left out of it, with this margin (mm): behind the outer corner, in front of the cornea, above, below, and
# eased in over the last (mm). The mesh's outer corner lies deeper in (seen from the side, the skin beside the eye
# socket hides it), so the side view put the photo's corner, lids and crease onto that skin, ~8 mm out from the corner
SIDE_EYE_OUT = (7.0, 2.0, 3.0, 3.0, 6.0)
SIDE_NECK_TOP = (-0.5, -4.5)  # cm from the neck seam: the side photo fades out between these (the front / back: +1 to -3)
NAPE_MARGIN = 1.5         # cm: the back photo's neck skin fades out from this below the nape's hairline to this above it
                          # (ending lower, the back of the neck below the hairline, which no other photo sees, was left to
                          # the fill: a line along the neck seam and one down the Head texture's UV seam)
EDGE_SOFT = 1.0           # cm: the photos fade out over this towards what they do not see (no hard seam to the fill)
SHADOW_EDGE = 3.0         # cm: in the groin, next to what no photo sees (the pouch, whose seams and shadows fail the
SHADOW_REF = 5.0          # skin test; the inner thighs) the photos are shadowed: where darker than SHADOW_LEVEL[0] of
SHADOW_LEVEL = (0.97, 0.15)  # the skin within SHADOW_REF cm (by up to the second more: left out entirely) within
SHADOW_ZONE = (-10.0, 8.0)   # SHADOW_EDGE cm of the fill, the fill takes over (else two dark streaks down the sides
                          # of the pouch onto the thighs). Only between the thighs' axes, this far below / above the hem
SHADOW_HEM = (-1.5, 0.5)  # cm from the hem: its dark line is no shadow, so there shading counts only over 1.2 cm (not
                          # the 0.3 cm elsewhere, which leaves out the hairs), fading back over 0.7 cm beyond
# the female crotch in the front and back photos (crotch_photo): the briefs' gusset meets the leg gap there, and its
# shadowed creases, the shadowed inner thighs and the dark gap fail the skin test and the fabric margin, which threw
# the photos away 3-4 cm around the gap (the fill then drew light skin there: a web between the thighs). In this box
# (|x| cm, z cm; feathered inwards over CROTCH_BOX_SOFT cm) the photos count wherever they are inside the silhouette
CROTCH_BOX = {"female": (3.5, 74.0, 83.0)}
CROTCH_BOX_SOFT = 0.8
# ... eroding the silhouette only this many px there (4 dropped the 0.5 cm above the gap where the shadowed creases
# meet: fill smeared there)
CROTCH_ERODE = 1
CROTCH_EXTEND = 0.6
# the front photo on the strip's front and the gap's top corners, which face mostly down (facing^3 < the seen
# threshold left them to the fill): facing^1 inside this box (|x| cm, z cm)
CROTCH_FACING = {"female": (3.0, 78.5, 81.0)}
# the strip between the legs (crotch_strip): the gap's ceiling, 2.4-3.8 cm wide (build_crotch.py), which no photo
# sees and the fill drew as skin. Texels facing down (normal z below -STRIP[1], full at -STRIP[2]) within |x| <
# STRIP[0] cm, between STRIP[3] and STRIP[4] cm high, get the briefs lofted from the photos' ends of the strip: the
# cross-section of the front photo's gusset just above the gap (z within STRIP_FRONT cm) and of the back photo's
# briefs just above the gap (STRIP_BACK), each from crease to crease (the darkest bins beside the middle; +-1.5 cm
# where there are none, as at the back), stretched
# across the ceiling's width and blended along it, so its fabric and the shadowed creases at its edges run on from
# the front into the back
STRIP = {"female": (3.0, 0.3, 0.6, 78.6, 81.0)}
STRIP_FRONT = (79.5, 80.3)
STRIP_BACK = (79.3, 80.1)
# the inner thighs' fill (no photo sees them; the mirrored detail was streaky, and off deep in the gap): the skin grain
# of the inner thighs by the crotch in <name>.png (a view from below the feet, the thighs pressed together: it does not
# see the gap, so it is not projected), its high-pass over BOTTOM_DETAIL_BLUR px, tiled (mirrored) over the texels' y
# and z at (cm per px across, along the leg; the view foreshortens the thighs along them), between BOTTOM_DETAIL_Z cm
BOTTOM_DETAIL = {"female": ("bottom_skin", [(400, 505, 490, 640), (532, 512, 645, 640)], (0.12, 0.2))}
BOTTOM_DETAIL_BLUR = 4
BOTTOM_DETAIL_Z = (58.0, 81.0)
ARM_SOFT = (0.2, 0.8)     # arm weight: the side photo's hanging-arm mask (which only arm texels may use) and the T-pose
                          # photo (which they may not) eased in from the first to the second over the shoulder and the
                          # armpit (cut at 0.5 they left straight edges between shoulder and arm)
T_ARM_MARGIN = 1.5        # cm: around the raised arm in the T-pose side photo (masked out)
T_ARM_FADE = 4.0          # cm: below that the photo fades in over this (a sharp edge left a line across the armpit)
HIDE_BLEND = 4.0          # cm: width of the transition from the photos to the fill around the masked area
OCC_BLEND = 3.0           # cm: on the body, the full-body photos fade in over this from the skin that faces them but
                          # that the mesh hides from them (by the distance to it: the z-buffer's cut is sharp, and where
                          # the hanging arm hides the flank below the armpit from the side photo, the T-pose one took
                          # over along a hard edge, a darker crease ending in a square corner; blurred, the hidden strip
                          # there was too narrow to fade it); above the waist only (OCC_ABOVE x the mesh's height,
                          # eased in over the next 5 %: round the crotch it moved its tuned edges)
OCC_ABOVE = 0.55
# in the armpits (within ARMPIT_SEEN[1] cm of the lowest point of the arm / body boundary in the rig's weights, easing
# out over the outer 40 %) the photo weight below which a texel blends into the fill is ARMPIT_SEEN[0] x SEEN_W: the
# photos see the hollow only weakly, and the fill (the lighter skin around) cut the shadow in it off along a jagged
# line (the front photo's z-buffer edge); the photos' shadow now runs on into the hollow
ARMPIT_SEEN = (0.2, 10.0)
# around the mouth only the front photos count: the side photos see the line where the lips meet (and the shadow
# at the corners) edge-on, 1.5-2 mm above the mesh's lip line (kept at the front photo's height), and laid it along
# the cheeks up to ~1.6x the mouth's half-width out. An ellipse around the lip line:
# MOUTH_ZONE[0] x the half-width of the mouth across, MOUTH_ZONE[1] cm up / down; the side photos fade back in
# over its outer MOUTH_FADE
# the nostrils as large as in the photos (nostril_shade): the mesh openings are smaller (the hull's nose underside is
# shallow), so the skin facing down around each, and forward-down at the nose's base (seen from the front), is
# shaded towards the nostril colour (NOSTRIL_DARK x the skin around), joining the mesh opening to the photos' own
# nostrils (which landed a little further out and forward)
NOSTRIL_RING = (1.0, 1.5)       # cm from the mesh nostril: the skin colour around
NOSTRIL_SHADE = (0.42, 0.28)    # half-axes (across, front-back) x the wing's half-width (face landmark "ala")
NOSTRIL_SHIFT = 0.1             # x the wing's half-width: the shading's centre further out than the mesh opening
NOSTRIL_FACING = 0.25          # normal z: full shading below this - 0.4, none above (mostly facing forward or up)
NOSTRIL_UP = 0.2                # cm above the opening's centre: the shading fades out by here
NOSTRIL_CORE = 0.45             # full darkness inside this x the ellipse, fading out to its edge
NOSTRIL_STRENGTH = 0.9
NOSTRIL_DARK = (0.07, 0.04, 0.035)  # linear: dark brown in sRGB
MOUTH_ZONE = (2.2, 1.0)
MOUTH_FADE = 0.25
# beside the nose wings and over the cheeks next to them likewise only the front photos (per sex; none: the side
# photos count): the side photos see the groove between the wing and the cheek edge-on, in shadow, and laid it out
# along the cheek as a dark line from the nostril, and shaded the middle of the cheek (a darker blotch), neither of
# which the front photo shows. An ellipse around each wing's outer edge (face landmark "ala"): NOSE_ZONE (cm across,
# cm up / down), the side photos fading back in over its outer NOSE_FADE
NOSE_ZONE = {"female": (3.0, 1.3)}
NOSE_FADE = 0.35
# beside and below the mouth's corners the head close-ups are shaded (~25% darker than the cheek and the chin around
# it: a darker patch next to the corner): there the colour is lifted to the skin's around it (never darkened), its
# detail kept. An ellipse each side: centred MOUTH_SIDE_LIFT[0] cm out from the corner and [1] cm below the lip line,
# [2] x [3] cm half-axes (full inside [8] of it; smaller, the patch's edge was left ~3 cm out from the corner and, on
# the male, at the upper lip's height), not on the lips nor within ~0.6 cm of the corner (its own shadow); the skin
# around: the [7]th percentile of the brightness in a ring out to [4] x the ellipse (not the lips, nor more than 3 cm
# below the lip line: the jaw's underside; averaged locally, the shaded skin under the lower lip and towards the jaw
# kept a grey band; the median, the male stubble kept it), the patch's own within [5] cm, lifted by up to [6]x
MOUTH_SIDE_LIFT = (1.8, 1.0, 2.6, 2.2, 1.4, 0.45, 1.4, 60, 0.6)
# ... and there, after that, the light and dark shapes between the first and the second cm across evened out by the
# third, each colour channel on its own, within [3] .. [4]x (lifted only, a narrow dark stroke down from the corner on
# the female and a vertical stripe beside it on the male stayed; their lighter edges with them; evened out from 0.2 to
# 1 cm only, the female's darker inverted V over a cm across below the corner still showed); the pores and the grain
# finer than the first cm kept; the lips and the corner's shadow not counted in the averages
MOUTH_SIDE_FLAT = (0.1, 1.5, 1.0, 0.5, 2.0)


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# ------------------------------------------------------------------ mesh -> texels
def load_mesh(sex):
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    me = ob.data
    P = np.array([v.co for v in me.vertices]) * 100.0                  # cm
    N = np.array([v.normal for v in me.vertices])
    me.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in me.loop_triangles])
    loops = np.array([t.loops[:] for t in me.loop_triangles])
    mat = np.array([t.material_index for t in me.loop_triangles])
    uvl = me.uv_layers["UVMap"].data
    UV = np.array([d.uv[:] for d in uvl])
    # arm / hand membership from the rig's weights (UE Mannequin bone names)
    names = [g.name for g in ob.vertex_groups]
    hand_g = {i for i, n in enumerate(names) if n.startswith(("hand_",) + FINGERS)}
    arm_g = hand_g | {i for i, n in enumerate(names) if n.startswith(("upperarm", "lowerarm"))}
    arm = np.array([sum(g.weight for g in v.groups if g.group in arm_g) for v in me.vertices])
    hand = np.array([sum(g.weight for g in v.groups if g.group in hand_g) for v in me.vertices])
    thumb_g = {i for i, n in enumerate(names) if n.startswith(("thumb_02", "thumb_03"))}   # the free thumb
    thumb = np.array([sum(g.weight for g in v.groups if g.group in thumb_g) for v in me.vertices])
    # behind the index finger, and its tip (where the photo's index finger, flexed, ends the middle and ring
    # fingers' nails show below it)
    outer_g = {i for i, n in enumerate(names) if n.startswith(("middle_", "ring_", "pinky_", "index_03"))}
    outer = np.array([sum(g.weight for g in v.groups if g.group in outer_g) for v in me.vertices])
    fing_g = {i for i, n in enumerate(names) if n.startswith(("index_", "middle_", "ring_", "pinky_"))}  # the fingers
    fingers = np.array([sum(g.weight for g in v.groups if g.group in fing_g) for v in me.vertices])
    ball_g = {i for i, n in enumerate(names) if n.startswith("ball_")}                     # the toes
    foot_g = ball_g | {i for i, n in enumerate(names) if n.startswith("foot_")}
    foot = np.array([sum(g.weight for g in v.groups if g.group in foot_g) for v in me.vertices])
    ball = np.array([sum(g.weight for g in v.groups if g.group in ball_g) for v in me.vertices])
    # the left fingers' PIP and DIP joints: where the weights of the bones either side of them overlap
    gw = {n: np.zeros(len(me.vertices)) for n in names}
    for v in me.vertices:
        for g in v.groups:
            gw[names[g.group]][v.index] = g.weight
    joints = {}
    for f in ("index", "middle", "ring", "pinky"):
        js = []
        for k in (2, 3):
            a, b = gw.get(f"{f}_0{k - 1}_l"), gw.get(f"{f}_0{k}_l")
            wt = a * b if a is not None and b is not None else np.zeros(len(P))
            js.append(P.T @ wt / wt.sum() if wt.sum() > 0 else None)
        joints[f] = js
    if not arm_g:
        print("WARNING: no arm vertex groups (run the rig step first): no arm occlusion mask", flush=True)
    att = me.attributes.get("nostril")
    nostril = np.zeros(len(me.vertices))
    if att is not None:
        att.data.foreach_get("value", tmp := np.zeros(len(me.vertices), dtype=np.int32))
        nostril = tmp.astype(np.float64)
    att = me.attributes.get("chin_drop")       # cm the jaw step lowered the chin by (see chin_undrop)
    chin_drop = np.zeros(len(me.vertices))
    if att is not None:
        att.data.foreach_get("value", tmp := np.zeros(len(me.vertices), dtype=np.float32))
        chin_drop = tmp.astype(np.float64)
    # the scalp hair shell's lower edge at the back of the head (the nape's hairline)
    hair_i = [i for i, mt in enumerate(me.materials) if mt and mt.name.startswith("Hair")]
    hv = np.unique(tris[np.isin(mat, hair_i)]) if hair_i else np.zeros(0, int)
    hv = hv[P[hv, 1] > 0] if len(hv) else hv
    nape = float(P[hv, 2].min()) if len(hv) else None
    return dict(P=P, N=N, tris=tris, uv=UV[loops], mat=mat, arm=arm, hand=hand, thumb=thumb, outer=outer, fingers=fingers, foot=foot, ball=ball, nostril=nostril, nape=nape, joints=joints, chin_drop=chin_drop)


def rasterize_uv(m, set_index, res, margin=0.0):
    """texel -> (triangle, barycentrics) for the triangles of one material set. margin (texels): texels whose centre
    lies outside every triangle but within this of one take that triangle's plane extended (barycentrics beyond it),
    so the islands' edge texels, which texture filtering mixes in along the seams, are real samples, not padding"""
    tri_id = np.full((res, res), -1, np.int32)
    bary = np.zeros((res, res, 3), np.float32)
    for t in np.where(m["mat"] == set_index)[0]:
        uv = m["uv"][t] * res
        x = uv[:, 0]
        y = res - uv[:, 1]                         # image rows from the top
        c0, c1 = int(np.floor(x.min())), int(np.ceil(x.max()))
        r0, r1 = int(np.floor(y.min())), int(np.ceil(y.max()))
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, res - 1), min(r1, res - 1)
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-12:
            continue
        l0 = ((y[1] - y[2]) * (cc - x[2]) + (x[2] - x[1]) * (rr - y[2])) / d
        l1 = ((y[2] - y[0]) * (cc - x[2]) + (x[0] - x[2]) * (rr - y[2])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not inside.any():
            continue
        ri, ci = np.nonzero(inside)
        tri_id[ri + r0, ci + c0] = t
        bary[ri + r0, ci + c0] = np.stack([l0[inside], l1[inside], l2[inside]], 1)
    if margin <= 0:
        return tri_id, bary
    inner = tri_id >= 0
    best = np.full((res, res), np.inf, np.float32)
    ext_id = np.full((res, res), -1, np.int32)
    ext_b = np.zeros((res, res, 3), np.float32)
    g = int(np.ceil(margin))
    for t in np.where(m["mat"] == set_index)[0]:
        uv = m["uv"][t] * res
        x = uv[:, 0]
        y = res - uv[:, 1]
        c0, c1 = max(int(np.floor(x.min())) - g, 0), min(int(np.ceil(x.max())) + g, res - 1)
        r0, r1 = max(int(np.floor(y.min())) - g, 0), min(int(np.ceil(y.max())) + g, res - 1)
        if c1 < c0 or r1 < r0:
            continue
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-12:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
        l0 = ((y[1] - y[2]) * (cc - x[2]) + (x[2] - x[1]) * (rr - y[2])) / d
        l1 = ((y[2] - y[0]) * (cc - x[2]) + (x[0] - x[2]) * (rr - y[2])) / d
        l2 = 1 - l0 - l1
        # distance outside each edge (texels): -l_i x the triangle's height over the edge opposite vertex i
        h = np.array([abs(d) / max(np.hypot(x[(i + 2) % 3] - x[(i + 1) % 3], y[(i + 2) % 3] - y[(i + 1) % 3]), 1e-9)
                      for i in range(3)])
        out = np.maximum(np.maximum(-l0 * h[0], -l1 * h[1]), -l2 * h[2])
        sub_in = inner[r0:r1 + 1, c0:c1 + 1]
        sub_best = best[r0:r1 + 1, c0:c1 + 1]
        take = (out > 0) & (out <= margin) & ~sub_in & (out < sub_best)
        if not take.any():
            continue
        ri, ci = np.nonzero(take)
        sub_best[take] = out[take]
        ext_id[ri + r0, ci + c0] = t
        ext_b[ri + r0, ci + c0] = np.stack([l0[take], l1[take], l2[take]], 1)
    e = ext_id >= 0
    tri_id[e] = ext_id[e]
    bary[e] = ext_b[e]
    return tri_id, bary


def texel_density(m, set_index, res):
    """texels per cm on the texture of one material set (median over its triangles)"""
    t = m["mat"] == set_index
    uv = m["uv"][t] * res
    P = m["P"][m["tris"][t]]
    a_uv = 0.5 * np.abs(np.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]))
    a_3d = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    ok = a_3d > 1e-6
    return float(np.median(np.sqrt(a_uv[ok] / a_3d[ok])))


def texel_points(m, tri_id, bary):
    sel = tri_id >= 0
    t = tri_id[sel]
    b = bary[sel]
    vi = m["tris"][t]
    P = (m["P"][vi] * b[:, :, None]).sum(1)
    N = (m["N"][vi] * b[:, :, None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    arm = (m["arm"][vi] * b).sum(1) > 0.5
    m["_hand_t"] = (m["hand"][vi] * b).sum(1)              # per texel of the last rasterized set
    m["_arm_t"] = np.clip(((m["arm"][vi] * b).sum(1) - ARM_SOFT[0]) / (ARM_SOFT[1] - ARM_SOFT[0]), 0, 1)
    m["_thumb_t"] = (m["thumb"][vi] * b).sum(1)
    m["_foot_t"] = (m["foot"][vi] * b).sum(1)
    m["_ball_t"] = (m["ball"][vi] * b).sum(1)
    m["_outer_t"] = (m["outer"][vi] * b).sum(1)
    m["_fingers_t"] = (m["fingers"][vi] * b).sum(1)
    m["_nostril_t"] = (m["nostril"][vi] * b).sum(1)
    return sel, P, N, arm


# ------------------------------------------------------------------ photo views
class View:
    """one photo: world cm -> pixel (col, row), viewing direction d (camera looks along d), validity mask"""

    def __init__(self, name, img, to_px, d, valid, mirror_sign=0, weight=1.0, zlim=None):
        self.name, self.img, self.to_px, self.zlim = name, img, to_px, zlim
        self.d = np.array(d, float)
        self.valid, self.mirror_sign, self.weight = valid, mirror_sign, weight
        self.zbuf = None
        self.crotch = None            # (|x|, z0, z1) cm: facing^1 there, not ^3 (CROTCH_FACING)
        self.arm_mask = None          # photo area that only arm texels may use (0..1)
        self.no_arm = False           # arm texels take nothing from this photo (side_t: the arm is raised)
        self.hand_only = False        # only hand texels take from this photo (the hand close-ups)
        self.arm_only = False         # only arm texels (the palm close-up: the hand and the inner forearm)
        self.no_thumb = False         # thumb texels take nothing (hand_side: the photo's thumb is posed differently:
                                      # in front of the palm, the nail to the camera)
        self.thumb_only = False       # only the free thumb's texels (hand_thumb)
        self.no_outer = False         # the middle, ring and little fingers' texels take nothing (hand_side: the
                                      # index finger hides them; the mesh's, not quite in the photo's pose, showed
                                      # through: a dark spot on the middle fingertip from the shadow round the index's),
                                      # nor the index fingertip's (the photo's other nails below it: pale spots on its pad)
        self.off_palm = None          # (palm normal, a, b): texels facing it more than a fade out, none past b (hand_side:
                                      # where the mesh's thumb web is deeper than the palm photo's, its shadowed view of
                                      # the web put a grey patch on the palm). Applied after side_match (off_palm_factor)
        self.foot_only = False        # only foot texels (the foot close-ups)
        self.no_toes = False          # toe texels take nothing (the side close-up used for the inner side)
        self.turn = None              # P -> P: the photo's points turned round the hip (register_hips)
        self.cut = None               # (P, N) -> 0..1: the weight's factor (head_side: SIDE_CHIN_CUT)
        self.hem_clear = None         # P -> z (cm): the underwear hem, which this photo is not registered to
                                      # (register_hem): it takes nothing within HEM_CLEAR of it

    def off_palm_factor(self, P, N):
        if self.off_palm is None:
            return np.ones(len(P))
        pn, a, b = self.off_palm
        return np.clip((b - self.mirrored(P, N)[1] @ pn) / (b - a), 0, 1)

    def mirrored(self, P, N):
        """the side photos: texels on the unseen side use the mirror image of their point"""
        if not self.mirror_sign:
            return P, N
        P, N = P.copy(), N.copy()
        flip = np.sign(P[:, 0]) == self.mirror_sign
        P[flip, 0] *= -1
        N[flip, 0] *= -1
        return P, N

    def build_arm_mask(self, m):
        """the arm's outline in this photo, grown by ARM_MARGIN; the hand's also smeared HAND_DROP downwards"""
        c0, r0 = self.to_px(np.zeros((1, 3)))
        c1, _ = self.to_px(np.array([[0.0, 1.0, 0.0]]) if self.d[0] else np.array([[1.0, 0.0, 0.0]]))
        _, r1 = self.to_px(np.array([[0.0, 0.0, 1.0]]))
        px_cm = float(np.hypot(c1 - c0, 0)[0]), float(abs(r1 - r0)[0])
        tri_arm = m["arm"][m["tris"]].mean(1) > 0.5
        tri_hand = m["hand"][m["tris"]].mean(1) > 0.5
        arm = np.isfinite(self.build_zbuffer(m, m["tris"][tri_arm], store=False))
        hand = np.isfinite(self.build_zbuffer(m, m["tris"][tri_hand], store=False))
        drop = int(round(HAND_DROP * px_cm[1]))
        smear = hand.copy()
        for k in range(1, drop + 1):
            smear[k:] |= hand[:-k]
        grow = max(int(round(ARM_MARGIN * px_cm[0])), 1)
        mask = iu.box_blur((arm | smear).astype(np.float32), grow) > 0.01
        soft = max(int(round(1.0 * px_cm[0])), 1)                       # 1 cm soft edge
        self.arm_mask = np.clip(iu.box_blur(mask.astype(np.float32), soft) * 1.5, 0, 1)
        return self.arm_mask

    def build_t_arm_mask(self, m):
        """side_t: the raised arm points at the camera, so it covers the shoulder and the upper chest / back at its
        height (the arm, foreshortened, and the hand): those rows are masked out of the photo's validity, and all above
        them (the raised shoulder bunches up the trapezius: its fold came out as a dark patch on top of the shoulder).
        Down to two upper-arm radii below the top of the mesh's shoulder (its highest arm vertex), - T_ARM_MARGIN"""
        Pa = m["P"][(m["arm"] > 0.5) & (m["P"][:, 0] > 0)]
        z_top = Pa[:, 2].max()
        ring = Pa[(Pa[:, 2] > z_top - 12) & (Pa[:, 2] < z_top - 8)]
        r = 0.5 * (ring[:, 1].max() - ring[:, 1].min()) if len(ring) else 6.0
        za = z_top - 2 * r - T_ARM_MARGIN
        _, rb = self.to_px(np.array([[0.0, 0.0, za]]))
        _, r1 = self.to_px(np.array([[0.0, 0.0, za + 1.0]]))
        px_cm = float(abs(rb - r1)[0])
        mask = np.zeros(self.valid.shape, np.float32)
        mask[:int(rb[0]) + 1] = 1
        mask = np.clip(iu.box_blur(mask, max(int(round(T_ARM_FADE * px_cm)), 1)) * 2, 0, 1)
        self.valid = self.valid * (1 - mask)
        print(f"   side_t: above z {za:.0f} cm masked (raised arm; upper arm radius {r:.1f} cm)", flush=True)

    def arm_mask_at(self, P, N, arm):
        """per texel: how much of it lies under the arm mask (none for arm texels; arm: bool or 0..1)"""
        if self.turn is not None:
            P = self.turn(P)
        P, N = self.mirrored(P, N)
        col, row = self.to_px(P)
        h, w = self.img.shape[:2]
        ci = np.clip(np.round(col).astype(int), 0, w - 1)
        ri = np.clip(np.round(row).astype(int), 0, h - 1)
        return (1 - np.asarray(arm, np.float64)) * self.arm_mask[ri, ci]

    def build_zbuffer(self, m, tris=None, store=True):
        h, w = self.img.shape[:2]
        z = np.full((h, w), np.inf, np.float32)
        col, row = self.to_px(m["P"] if self.turn is None else self.turn(m["P"]))
        dep = m["P"] @ self.d
        for tri in (m["tris"] if tris is None else tris):
            x, y, dz = col[tri], row[tri], dep[tri]
            c0, c1 = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())), w - 1)
            r0, r1 = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())), h - 1)
            if c1 < c0 or r1 < r0:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(d) < 1e-9:
                continue
            l0 = ((y[1] - y[2]) * (cc - x[2]) + (x[2] - x[1]) * (rr - y[2])) / d
            l1 = ((y[2] - y[0]) * (cc - x[2]) + (x[0] - x[2]) * (rr - y[2])) / d
            l2 = 1 - l0 - l1
            ins = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not ins.any():
                continue
            zz = l0 * dz[0] + l1 * dz[1] + l2 * dz[2]
            sub = z[r0:r1 + 1, c0:c1 + 1]
            np.minimum(sub, np.where(ins, zz, np.inf), out=sub)
        if store:
            self.zbuf = z
        return z

    def sample(self, P, N, tol, arm=None, hand=None, thumb=None, foot=None, ball=None, outer=None, arm_w=None):
        """colour (linear), weight and height factor (zlim) of texels (P, N in cm); arm: texels on the arms (arm_w: how
        much, 0..1, for the arm mask)"""
        if self.turn is not None:
            P = self.turn(P)
        P, N = self.mirrored(P, N)
        col, row = self.to_px(P)
        h, w = self.img.shape[:2]
        inside = (col >= 0) & (col <= w - 1) & (row >= 0) & (row <= h - 1)
        ci = np.clip(np.round(col).astype(int), 0, w - 1)
        ri = np.clip(np.round(row).astype(int), 0, h - 1)
        vis = (P @ self.d) <= self.zbuf[ri, ci] + tol
        self.occluded = ~vis & inside & (self.valid[ri, ci] > 0) & (N @ self.d < -0.05)    # (OCC_BLEND)
        facing = np.clip(-(N @ self.d), 0, 1)
        if self.crotch is not None:
            bx, z0, z1 = self.crotch
            box = (np.abs(P[:, 0]) < bx) & (P[:, 2] > z0) & (P[:, 2] < z1)
            facing = np.where(box, facing, facing ** 3)
        else:
            facing = facing ** 3
        wgt = facing * vis * inside * self.valid[ri, ci] * self.weight
        if self.cut is not None:
            wgt = wgt * self.cut(P, N)
        if self.arm_mask is not None and arm is not None:
            aw = arm.astype(np.float64) if arm_w is None else arm_w
            wgt = wgt * (aw + (1 - aw) * (1.0 - self.arm_mask[ri, ci]))
        if self.no_arm and arm is not None:
            wgt = wgt * (~arm if arm_w is None else 1 - arm_w)
        if self.arm_only:
            wgt = wgt * (arm if arm is not None else 0.0)
        if self.hand_only:
            wgt = wgt * (np.clip((hand - 0.3) / 0.4, 0, 1) if hand is not None else 0.0)
        if self.no_thumb and thumb is not None:
            wgt = wgt * np.clip((0.7 - thumb) / 0.4, 0, 1)
        if self.no_outer and outer is not None:
            wgt = wgt * np.clip((0.7 - outer) / 0.4, 0, 1)
        if self.thumb_only:
            wgt = wgt * (np.clip((thumb - 0.3) / 0.4, 0, 1) if thumb is not None else 0.0)
        if self.foot_only:
            wgt = wgt * (np.clip((foot - 0.3) / 0.4, 0, 1) if foot is not None else 0.0)
        if self.no_toes and ball is not None:
            wgt = wgt * np.clip((0.6 - ball) / 0.4, 0, 1)
        if self.hem_clear is not None:
            a, b = HEM_CLEAR
            clear = np.clip((np.abs(P[:, 2] - self.hem_clear(P)) - a) / (b - a), 0, 1)
            wgt = wgt * (clear if arm is None else np.where(arm, 1.0, clear))     # the hand hanging there keeps it
        zf = np.ones(len(P))
        if self.zlim:                 # (z0, z1): fade in from z0 to z1; z0 > z1: fade out
            z0, z1 = self.zlim
            t = np.clip((P[:, 2] - z0) / (z1 - z0), 0, 1)
            zf = t * t * (3 - 2 * t)
        # bilinear colour
        c0 = np.clip(np.floor(col).astype(int), 0, w - 2)
        r0 = np.clip(np.floor(row).astype(int), 0, h - 2)
        fx = np.clip(col - c0, 0, 1)[:, None]
        fy = np.clip(row - r0, 0, 1)[:, None]
        im = self.img
        c = (im[r0, c0] * (1 - fx) * (1 - fy) + im[r0, c0 + 1] * fx * (1 - fy) +
             im[r0 + 1, c0] * (1 - fx) * fy + im[r0 + 1, c0 + 1] * fx * fy)
        return c, wgt, zf


def side_eye_keep(sex, shape, s_cm):
    """1 outside the side close-up's eye (SIDE_EYE_OUT), 0 inside, eased"""
    L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")))[sex]["side"]
    tr, px = L["eye_trace"], 0.1 / s_cm                     # px per mm
    back, front, above, below, ease = (v * px for v in SIDE_EYE_OUT)
    c0, c1 = L["eye_outer"][0], L["cornea_front"][0]
    fwd = 1 if c1 > c0 else -1
    lo, hi = sorted((c0 - fwd * back, c1 + fwd * front))
    r0 = min(tr["crease_front"][1], tr["upper_lid_front"][1], L["eye_outer"][1]) - above
    r1 = max(tr["lower_lid_front"][1], L["eye_outer"][1]) + below
    rr, cc = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    out = np.maximum(np.maximum(lo - cc, cc - hi), np.maximum(r0 - rr, rr - r1))   # px outside the box (< 0 inside)
    t = np.clip(out / ease, 0, 1)
    print(f"   {sex} side close-up: its eye left out (cols {lo:.0f}-{hi:.0f}, rows {r0:.0f}-{r1:.0f})", flush=True)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def skin_valid(img_srgb, silhouette, feather=6, erode=4, dark=0.0, sat=0.0, fabric_margin=0):
    """inside the silhouette and skin coloured (not background, underwear, straps, hair); the silhouette eroded by
    `erode` px (outline pixels mixed with the background), non-skin areas inside it grown by `fabric_margin` px
    (shadows and light halos along fabric edges); zero at the image border; feathered"""
    r, g, b = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    skin = (r - b > 0.05) & (r > 0.12) & (r >= g)
    if sat:                           # fabric (white / beige / grey underwear, straps): much less saturated than skin
        sa = (r - b) / np.maximum(r, 1e-3)
        skin &= sa > sat * np.median(sa[skin & silhouette])
    if dark:                          # hair and deep shadows: much darker than the median skin
        lum = img_srgb @ np.array([0.3, 0.59, 0.11])
        skin &= lum > dark * np.median(lum[skin & silhouette])
    sil = iu.box_blur(silhouette.astype(np.float32), erode) > 0.99
    v = skin & sil
    if fabric_margin:
        bad = (sil & ~skin).astype(np.float32)
        bad = iu.box_blur(iu.box_blur(bad, 1), fabric_margin) > 0.02 # drop specks, then grow
        v &= ~bad
    v = (iu.box_blur(v.astype(np.float32), 1) > 0.99).astype(np.float32)
    m = feather + 2
    v[:m], v[-m:], v[:, :m], v[:, -m:] = 0, 0, 0, 0
    v = np.clip((iu.box_blur(v, feather) - 0.5) * 2, 0, 1)
    return v


def web_lift(v, sil, cpp):
    """the palm view (thumb on the right): its dark pixels round the mesh's thumb web lightened (WEB_LIFT). The web:
    going up from the wrist, the first row where the outline splits in two (the thumb)"""
    H = sil.shape[0]
    rows = np.nonzero(sil.any(1))[0]
    web = None
    for y in range(rows.max(), rows.min(), -1):
        rr = silhouette_runs(sil[y])
        if len(rr) >= 2:
            web = (y, rr[-2][1])
            break
    if web is None:
        print("   palm: no thumb web found", flush=True)
        return
    full, fade, level, k = WEB_LIFT
    yy, xx = np.mgrid[0:H, 0:sil.shape[1]]
    d = np.hypot(yy - web[0], xx - web[1]) * cpp
    zone = np.clip(1 - (d - full) / fade, 0, 1) * v.valid
    r = max(int(round(0.35 / cpp)), 2)
    val = v.valid.astype(np.float64)
    gain = np.ones_like(v.img)
    for c in range(3):                      # per channel: the fold is redder as well as darker
        ref = iu.box_blur(v.img[..., c] * val, r) / np.maximum(iu.box_blur(val, r), 1e-6)
        gain[..., c] = np.maximum(level * ref / np.maximum(v.img[..., c], 1e-6), 1) ** k
    v.img = v.img * (1 + (gain - 1) * zone[..., None])
    print(f"   palm: thumb web at row {web[0]}, col {web[1]}: {int(((gain.max(2) > 1.05) & (zone > 0.5)).sum())} px "
          f"lightened", flush=True)


def finger_gaps(img_srgb, valid):
    """the photo's long thin dark lines along the fingers (image columns): the shadowed gaps between overlapping
    fingers (FINGER_GAPS), and its deep shadows (FINGER_SHADOW); feathered mask 0..1"""
    k, r, run = FINGER_GAPS
    lum = img_srgb @ np.array([0.3, 0.59, 0.11])
    sil = (valid > 0).astype(np.float64)
    ref = iu.box_blur(lum * sil, r) / np.maximum(iu.box_blur(sil, r), 1e-6)
    dark = (lum < k * ref) & (sil > 0)
    wide = iu.box_blur(dark.astype(np.float64), 1) > 0.2
    c = np.cumsum(np.pad(wide.astype(np.float64), ((run // 2 + 1, run // 2), (0, 0))), 0)
    along = (c[run:] - c[:-run]) / run > 0.7                  # a run down the column (creases and pores: not)
    along = iu.box_blur(along.astype(np.float64), run // 2) > 0
    deep = (lum < FINGER_SHADOW * ref) & (sil > 0)
    gap = iu.box_blur(((dark & along) | deep).astype(np.float64), 2) > 0.1
    return np.clip(iu.box_blur(gap.astype(np.float64), 1) * 2, 0, 1)


def silhouette_runs(row, min_gap=3, min_len=4):
    """[(first, last+1)] of the True runs in a mask row; gaps narrower than min_gap closed, specks dropped"""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    runs = [[a, b] for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    out = []
    for a, b in runs:
        if out and a - out[-1][1] < min_gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= min_len]


def finger_webs(mask, each=False, paths=None):
    """the mean row of the webs between the four fingers (fingers up): from a row where the fingers are four
    separate runs, down each gap, following its middle (the fingers are spread), to where it closes; None if not
    found (each: the three webs' rows; paths: a list to get each gap's {row: middle column})"""
    ys = np.nonzero(mask.any(1))[0]
    four = [y for y in range(ys.min(), ys.max()) if len(silhouette_runs(mask[y])) == 4]
    if not four:
        return None
    y4 = int(np.median(four))
    rr = silhouette_runs(mask[y4])
    webs = []
    for (a, b), (c, d) in zip(rr[:-1], rr[1:]):
        col = (b + c) // 2
        path = {}
        if paths is not None:
            paths.append(path)
        for y in range(y4, mask.shape[0]):
            row = mask[y]
            path[y] = col
            if row[col]:
                webs.append(y)
                break
            l, r = col, col
            while l > 0 and not row[l - 1]:
                l -= 1
            while r < len(row) - 1 and not row[r + 1]:
                r += 1
            col = (l + r) // 2
    if len(webs) != 3:
        return None
    return webs if each else float(np.mean(webs))


def finger_span(mask):
    """(first, last+1) column of the four fingers (fingers up) in a row where they are four separate runs; None"""
    ys = np.nonzero(mask.any(1))[0]
    four = [y for y in range(ys.min(), ys.max()) if len(silhouette_runs(mask[y])) == 4]
    if not four:
        return None
    rr = silhouette_runs(mask[int(np.median(four))])
    return rr[0][0], rr[-1][1]


def finger_creases(lum, mask, each=False):
    """the mean row of the creases at the four fingers' roots on the palm side (fingers up): down each finger's
    middle from a row where the fingers are four separate runs, the darkest dip in the brightness profile (minus its
    moving average) from about half a finger width above the finger's webs to just below them; None if not found
    (each: the four rows)"""
    ys = np.nonzero(mask.any(1))[0]
    four = [y for y in range(ys.min(), ys.max()) if len(silhouette_runs(mask[y])) == 4]
    webs = finger_webs(mask, each=True)
    if not four or webs is None:
        return None
    y4 = int(np.median(four))
    rr = silhouette_runs(mask[y4])
    out = []
    for j, (a, b) in enumerate(rr):
        fw = b - a
        adj = [webs[i] for i in (j - 1, j) if 0 <= i < 3]
        lo, hi = int(min(adj) - 0.6 * fw), int(max(adj) + 0.1 * fw)
        cen, prof = (a + b) / 2, []
        for y in range(y4, hi + 1):
            run = [r for r in silhouette_runs(mask[y]) if r[0] <= cen < r[1]]
            if run and run[0][1] - run[0][0] < 1.4 * fw:
                cen = (run[0][0] + run[0][1]) / 2
            q = int(0.2 * fw)
            prof.append(lum[y, int(cen) - q:int(cen) + q + 1].mean())
        p = np.array(prof)
        k = max(int(0.3 * fw), 3)
        d = p - np.convolve(np.pad(p, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
        i0 = max(lo - y4, 0)
        out.append(y4 + i0 + int(np.argmin(d[i0:])))
    print(f"  finger webs (photo rows) {[round(w) for w in webs]}, root creases {out}", flush=True)
    return out if each else float(np.mean(out))


def finger_tracks(mask):
    """the four fingers (fingers up) of a hand silhouette, left to right: for each, {row: (centre column, width)} up
    its middle from a row where the fingers are four separate runs to its tip, and down while it is a run of its
    own; None if not found"""
    ys = np.nonzero(mask.any(1))[0]
    four = [y for y in range(ys.min(), ys.max()) if len(silhouette_runs(mask[y])) == 4]
    if not four:
        return None
    y4 = int(np.median(four))
    out = []
    for a, b in silhouette_runs(mask[y4]):
        fw, tr = b - a, {}
        for step in (-1, 1):
            cen, y = (a + b) / 2, y4
            while 0 <= y < mask.shape[0]:
                run = [r for r in silhouette_runs(mask[y]) if r[0] <= cen < r[1]]
                if not run or run[0][1] - run[0][0] > 1.4 * fw:
                    break
                cen = (run[0][0] + run[0][1]) / 2
                tr[y] = (cen, run[0][1] - run[0][0])
                y += step
        out.append(tr)
    return out


def joint_creases(lum, track, root):
    """the creases at a finger's DIP and PIP joints on the palm side (fingers up), from its track (finger_tracks) and
    root crease row: the darkest dips in the brightness profile down its middle (slightly smoothed, minus its moving
    average), about two fifths and two thirds of the way from its tip to the root crease (the little finger's a
    little further) -> (DIP row, PIP row)"""
    tip = min(track)
    rows = [y for y in range(tip, int(root) + 1)]
    fw = np.median([w for _, w in track.values()])
    last = track[max(track)]
    prof = []
    for y in rows:
        c, _ = track.get(y, last)
        q = int(0.2 * fw)
        prof.append(lum[y, int(c) - q:int(c) + q + 1].mean())
    p = np.array(prof)
    box = lambda a, k: np.convolve(np.pad(a, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    p = box(p, max(int(0.08 * fw), 1))                         # a crease's few lines as one band
    d = p - box(p, max(int(0.3 * fw), 3))
    L = root - tip
    pick = lambda f0, f1: tip + int(f0 * L) + int(np.argmin(d[int(f0 * L):int(f1 * L)]))
    return pick(0.25, 0.52), pick(0.55, 0.85)


def move_fingers(img, mask, src, dst):
    """move each of the four fingers of a hand photo (fingers up, left to right) along itself, piecewise linearly,
    its rows src (tip ... root crease, increasing) onto rows dst, fading out over the palm below the root crease;
    between the fingers the moves blend across the gaps (finger_webs paths) -> image, mask"""
    paths = []
    finger_webs(mask, paths=paths)
    h, w = mask.shape
    yy = np.arange(h, dtype=np.float64)
    tr = finger_tracks(mask)
    fw = float(np.median([np.median([q for _, q in t.values()]) for t in tr]))
    cols = []
    for path in paths:
        pr = sorted(path)
        cols.append(np.interp(yy, pr, [path[r] for r in pr]))
    x = np.arange(w)[None, :]
    st = [np.clip(0.5 + (x - c[:, None]) / (0.6 * fw), 0, 1) for c in cols]   # right of each gap
    wts = [1 - st[0]] + [st[i - 1] - st[i] for i in range(1, len(st))] + [st[-1]]
    shift = np.zeros((h, w))
    for wt, s_, d_ in zip(wts, src, dst):
        if not (np.all(np.diff(d_) > 0) and d_[0] > 0):
            continue
        end = max(s_[-1], d_[-1]) + 2 * abs(s_[-1] - d_[-1]) + 1
        f = np.interp(yy, [0, *d_, end, max(h - 1, end + 1)], [0, *s_, end, max(h - 1, end + 1)])
        shift += wt * (f - yy)[:, None]
    r = np.clip(yy[:, None] + shift, 0, h - 1.001)
    r0 = np.floor(r).astype(int)
    f = (r - r0)[..., None]
    stack = np.concatenate([img, mask[..., None].astype(img.dtype)], 2)
    out = stack[r0, x] * (1 - f) + stack[r0 + 1, x] * f
    return out[..., :3], out[..., 3] > 0.5


def align_to(img, mask, ref_mask, smooth=4, loose=False, webs=False, joints=None):
    """warp a photo (and its silhouette) onto another photo's silhouette of the same subject and view (a re-shoot:
    slightly different framing and pose). Rows map linearly between the silhouettes' top and bottom; within a row,
    each silhouette run (arm, torso, leg...) maps linearly onto the matching run when both rows have the same runs.
    Other rows take the displacement interpolated from the rows above and below; then smoothed.
    loose: rows with the same number of runs match whatever their centres and widths (the palm close-up: the
    fingers spread differently from the mesh's). webs: rows map piecewise linearly, the ref silhouette's finger webs
    (finger_webs) onto the photo's creases at the finger roots (finger_creases) too (the palm: the photo's fingers are
    longer for their hand than the mesh's, and its root creases landed up the mesh's fingers); where a ref row then
    has fewer runs than the photo's (the photo's finger gaps below the root creases), the photo's runs across the
    narrowest finger gaps go side by side onto one run, the gaps skipped; and first each of the photo's fingers is
    moved along itself (move_fingers), its tip onto the ref's fingertip and, given joints ([(PIP row, DIP row)] of
    the ref's four fingers, left to right), its DIP and PIP creases (joint_creases) JOINT_CREASE_SHIFT of the way
    onto them (the photo's last phalanx is longer for its finger than the mesh's), the little finger's root crease onto its own web (it sits
    lower on the photo's hand than on the mesh's, and with the mean of the creases its creases landed towards the
    palm)
    -> image, silhouette (float) in ref_mask's frame"""
    H, W = ref_mask.shape
    h, w = mask.shape
    ys, xs = np.nonzero(ref_mask)
    yn, xn = np.nonzero(mask)
    gs = (xn.max() - xn.min()) / max(xs.max() - xs.min(), 1)              # whole-silhouette x mapping, to check runs
    gx = lambda v: xn.min() + (v - xs.min()) * gs
    tol = 0.04 * (xs.max() - xs.min())
    ot, ob, nt, nb = ys.min(), ys.max(), yn.min(), yn.max()
    rows = np.arange(H)
    ymap = nt + (rows - ot) * (nb - nt) / max(ob - ot, 1)
    gaps, so, sn, wlow = [], None, None, -1
    if webs:
        so, sn = finger_span(ref_mask), finger_span(mask)
        wlow = max(finger_webs(ref_mask, each=True) or [-1])
        wo, cr = finger_webs(ref_mask), finger_creases(img.mean(2), mask, each=True)
        if wo is not None and cr is not None:
            wn = float(np.mean(cr))
            ymap = np.interp(rows, [ot, wo, ob], [nt, wn, nb])
            print(f"  webs: row {wo:.0f} -> photo root creases row {wn:.0f} "
                  f"(linear: {nt + (wo - ot) * (nb - nt) / max(ob - ot, 1):.0f})", flush=True)
            T = lambda r: float(np.interp(r, rows, ymap))
            wr, wp = finger_webs(ref_mask, each=True), finger_webs(mask, each=True)
            to, tn = finger_tracks(ref_mask), finger_tracks(mask)
            lum = img.mean(2)
            src, dst = [], []
            for j in range(4):
                # the little finger (the outer one with the lower web): its root crease onto its own web
                pinky = j == (0 if wp[0] > wp[-1] else 3)
                root_t = T(wr[0] if j == 0 else wr[-1]) if pinky else cr[j]
                s_, d_ = [min(tn[j]), cr[j]], [T(min(to[j])), root_t]      # its tip onto the ref's
                if joints:                                                  # its DIP and PIP creases onto the joints
                    dip, pip = joint_creases(lum, tn[j], cr[j])
                    s_, d_ = [s_[0], dip, pip, s_[1]], [d_[0], T(joints[j][1]), T(joints[j][0]), d_[1]]
                src.append(s_)
                dst.append(d_)
            if joints:
                # as fractions of the finger from tip to root crease: from where the creases go with the tip and root
                # alone, JOINT_CREASE_SHIFT of the way to the joints
                fr = lambda q: [(q[1] - q[0]) / (q[3] - q[0]), (q[2] - q[0]) / (q[3] - q[0])]
                ch = [np.subtract(fr(d_), fr(s_)) for s_, d_ in zip(src, dst)]
                for s_, d_, c in zip(src, dst, ch):
                    f_ = np.add(fr(s_), JOINT_CREASE_SHIFT * c)
                    d_[1:3] = list(d_[0] + f_ * (d_[3] - d_[0]))
            for j, (s_, d_) in enumerate(zip(src, dst)):
                print(f"  finger {j}: photo rows {[round(q) for q in s_]} -> {[round(q) for q in d_]}", flush=True)
            img, mask = move_fingers(img, mask, src, dst)
            h, w = mask.shape
            sn = finger_span(mask)
        finger_webs(mask, paths=gaps)
    x = np.arange(W, dtype=np.float64)
    dx = np.zeros((H, W))
    ok = np.zeros(H, bool)
    for y in range(ot, ob + 1):
        ro = silhouette_runs(ref_mask[y])
        yn_ = int(np.clip(round(ymap[y]), 0, h - 1))
        rn = silhouette_runs(mask[yn_])
        inf_ = lambda r, sp: r[0] < sp[1] and r[1] > sp[0]
        if gaps and so and sn and y <= wlow and \
                sum(not inf_(r, so) for r in ro) != sum(not inf_(r, sn) for r in rn):
            ro = [r for r in ro if inf_(r, so)]   # above the webs: runs off the fingers' span (the thumb tip) left out
            rn = [r for r in rn if inf_(r, sn)]
        groups = [[r] for r in rn]
        if gaps and so and sn and len(rn) > len(ro):    # close photo finger gaps: those that best match ro's runs
            closable = [i for i in range(len(rn) - 1) if any(rn[i][1] <= p.get(yn_, -1) < rn[i + 1][0] for p in gaps)]
            uo = lambda v: (v - so[0]) / (so[1] - so[0])
            un = lambda v: (v - sn[0]) / (sn[1] - sn[0])
            best = None
            for cl in itertools.combinations(closable, len(rn) - len(ro)):
                g = [[rn[0]]]
                for i in range(1, len(rn)):
                    if i - 1 in cl:
                        g[-1].append(rn[i])
                    else:
                        g.append([rn[i]])
                cost = sum(abs(uo(a) - un(q[0][0])) + abs(uo(b) - un(q[-1][1])) for (a, b), q in zip(ro, g))
                if best is None or cost < best[0]:
                    best = (cost, g)
            if best:
                groups = best[1]
        if not ro or len(ro) != len(groups) or not loose and any(     # same runs: similar centre and width
                abs((a + b) / 2 - gx((c + d) / 2)) > tol or not 0.6 < (b - a) / (gs * (d - c)) < 1.65
                for (a, b), (c, d) in zip(rn, ro)):
            continue
        ko, kn = [], []
        for (a, b), g in zip(ro, groups):       # a merged group: its runs side by side over the run, gaps skipped
            wd = np.array([d - c for c, d in g], np.float64)
            cut = a + (b - a) * np.concatenate([[0], np.cumsum(wd)]) / wd.sum()
            for i, (c, d) in enumerate(g):
                ko += [cut[i] + (0.5 if i else 0), cut[i + 1]]
                kn += [c, d]
        ko, kn = np.array(ko, np.float64), np.array(kn, np.float64)
        ko = np.concatenate([[ko[0] - 1e4], ko, [ko[-1] + 1e4]])       # outside: shift with the nearest edge
        kn = np.concatenate([[kn[0] - 1e4], kn, [kn[-1] + 1e4]])
        dx[y] = np.interp(x, ko, kn) - x
        ok[y] = True
    if ok.sum() < 0.5 * (ob - ot):
        raise RuntimeError("photo alignment: silhouettes too different (%d of %d rows matched)" % (ok.sum(), ob - ot))
    vr = np.nonzero(ok)[0]
    i1 = np.clip(np.searchsorted(vr, rows), 1, len(vr) - 1)
    y0, y1 = vr[i1 - 1], vr[i1]
    t = np.clip((rows - y0) / np.maximum(y1 - y0, 1), 0, 1)[:, None]
    dx = np.where(ok[:, None], dx, dx[y0] * (1 - t) + dx[y1] * t)
    dx = iu.box_blur(dx, smooth)
    col = np.clip(x[None, :] + dx, 0, w - 1.001)
    row = np.clip(np.repeat(ymap[:, None], W, 1), 0, h - 1.001)
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    fx, fy = (col - c0)[..., None], (row - r0)[..., None]
    src = np.concatenate([img, mask[..., None].astype(np.float32)], 2)
    out = (src[r0, c0] * (1 - fx) * (1 - fy) + src[r0, c0 + 1] * fx * (1 - fy) +
           src[r0 + 1, c0] * (1 - fx) * fy + src[r0 + 1, c0 + 1] * fx * fy)
    print("  aligned: %d of %d rows matched" % (ok[ot:ob + 1].sum(), ob - ot + 1), flush=True)
    return out[..., :3], out[..., 3]


def load_photo(sex, name, variant="_skin"):
    """<name><variant>.png (default: the _skin re-shoot in skin-coloured underwear, no straps; "_skin_t": the side
    re-shoot in a T pose) aligned onto <name>.png's silhouette (which the mesh was fitted to) if present, else
    <name>.png (None for a variant other than _skin) -> image (sRGB), silhouette (bool) in <name>.png's frame"""
    ref_mask = C.load_mask(sex, name)
    p = os.path.join(C.REF, sex, name + variant + ".png")
    if not os.path.exists(p):
        if variant != "_skin":
            return None, None
        return iu.load_rgb(os.path.join(C.REF, sex, name + ".png")), ref_mask
    print(f"{sex} {name}: using {name}{variant}.png", flush=True)
    img = iu.load_rgb(p)
    img, m = align_to(img, iu.segment(img), ref_mask)
    if DEBUG_ALIGN:
        old = iu.load_rgb(os.path.join(C.REF, sex, name + ".png"))
        ov = np.stack([ref_mask.astype(np.float32), m, ref_mask.astype(np.float32)], 2)
        sheet = np.concatenate([old, img, 0.5 * old + 0.5 * img, ov], 1)
        os.makedirs(os.path.join(C.WORK, "renders"), exist_ok=True)
        iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_align_{name}{variant}.png"), iu.downscale(sheet, 2))
    return img, ref_mask & (m > 0.5)


def skin_median(img_lin, valid):
    return np.median(img_lin[valid > 0.99], 0)


def crotch_photo(sex, img, sil, valid, rv, extend):
    """the front / back photo's valid weights at the female crotch (CROTCH_BOX): counted wherever inside the
    silhouette"""
    bx, bz0, bz1 = CROTCH_BOX[sex]
    rr, cc = np.mgrid[0:valid.shape[0], 0:valid.shape[1]].astype(np.float64)
    x, z = np.abs(rv.u_of_col(cc)), rv.z_of_row(rr)
    box = (np.clip((bx - x) / CROTCH_BOX_SOFT, 0, 1) * np.clip((z - bz0) / CROTCH_BOX_SOFT, 0, 1)
           * np.clip((bz1 - z) / CROTCH_BOX_SOFT, 0, 1))
    inner = iu.box_blur(sil.astype(np.float32), CROTCH_ERODE) > 0.99
    if extend:
        # the gap's top corners sit lower on the mesh than in the photo (its flat top, ~2 cm wide): each column's
        # photo colour carried down CROTCH_EXTEND cm into the gap (the shadowed creases there, not fill)
        # (from 3 px inside the edge: the edge pixels blend into the grey backdrop)
        img, src = img.copy(), iu.box_blur(sil.astype(np.float32), 3) > 0.99
        for _ in range(3 + int(round(CROTCH_EXTEND / rv.s))):
            m = ~src[1:] & src[:-1] & (box[1:] > 0)
            img[1:][m] = img[:-1][m]
            src[1:] |= m
        inner |= src
    return img, np.maximum(valid, box * inner)


def crotch_strip(sex, P, N, col, w):
    """the fabric strip under the female crotch (STRIP), which no photo sees -> (weight, colour, no-detail) per texel,
    or None"""
    sx, n0, n1, zlo, zhi = STRIP[sex]
    xs, y, z = P[:, 0], P[:, 1], P[:, 2]
    x = np.abs(xs)
    seen = w > 0.8
    zone = (x < sx) * np.clip((z - zlo) / 0.3, 0, 1) * np.clip((zhi - z) / 0.3, 0, 1)
    down = np.clip((-N[:, 2] - n0) / (n1 - n0), 0, 1)
    ceil = (zone * down > 0.5) & ~seen
    if ceil.sum() < 100:
        return None
    ya, yb = np.percentile(y[ceil], [3, 97])

    def profile(m, name):
        """median colour per 0.1 cm of x over the seen texels m, between the creases -> (x of the bins, colours)"""
        bins = np.arange(-3.0, 3.01, 0.1)
        k = np.round((xs[m] + 3.0) / 0.1).astype(int)
        prof = np.full((len(bins), 3), np.nan)
        for i in np.unique(k):
            if (k == i).sum() >= 3:
                prof[i] = np.median(col[m][k == i], 0)
        ok = ~np.isnan(prof[:, 0])
        if ok.sum() < 20:
            return None
        prof = np.stack([np.interp(bins, bins[ok], prof[ok, c]) for c in range(3)], 1)
        prof = np.stack([np.convolve(np.pad(prof[:, c], 1, mode="edge"), np.ones(3) / 3, "valid") for c in range(3)], 1)
        lum = prof @ np.array([0.3, 0.59, 0.11])
        side = lambda lo, hi: np.argmin(np.where((bins > lo) & (bins < hi), lum, np.inf))
        il, ir = side(-2.5, -0.4), side(0.4, 2.5)
        mid = np.median(lum[np.abs(bins) < 0.35])
        if min(lum[il], lum[ir]) > 0.8 * mid:            # no creases (the back's briefs at the gap): +-1.5 cm
            il, ir = np.argmin(np.abs(bins + 1.5)), np.argmin(np.abs(bins - 1.5))
        print("   crotch strip %s: creases at x %.1f / %.1f cm" % (name, bins[il], bins[ir]), flush=True)
        return bins[il:ir + 1], prof[il:ir + 1]

    pf = profile(seen & (y < -3) & (z > STRIP_FRONT[0]) & (z < STRIP_FRONT[1]) & (x < 3), "front")
    pb = profile(seen & (y > 5) & (y < 16) & (z > STRIP_BACK[0]) & (z < STRIP_BACK[1]) & (x < 3), "back")
    if pf is None or pb is None:
        return None
    # the ceiling's half width per 0.25 cm along y (its outermost texel facing down), smoothed along y
    c2 = zone * down > 0.5
    yy = np.arange(ya - 2, yb + 2.25, 0.25)
    k = np.clip(np.round((y[c2] - yy[0]) / 0.25).astype(int), 0, len(yy) - 1)
    edge = np.full(len(yy), np.nan)
    for i in np.unique(k):
        edge[i] = np.percentile(x[c2][k == i], 98)
    ok = ~np.isnan(edge)
    edge = np.interp(yy, yy[ok], edge[ok])
    edge = np.convolve(np.pad(edge, 4, mode="edge"), np.ones(9) / 9, "valid")
    s_ = np.clip(xs / np.maximum(np.interp(y, yy, edge), 0.3), -1, 1)       # -1 .. 1 across the ceiling

    def at(pr):
        bx, pc = pr
        u = (s_ + 1) / 2 * (bx[-1] - bx[0]) + bx[0]
        return np.stack([np.interp(u, bx, pc[:, c]) for c in range(3)], 1)

    t = np.clip((y - ya) / (yb - ya), 0, 1)
    t = (t * t * (3 - 2 * t))[:, None]
    colour = at(pf) * (1 - t) + at(pb) * t
    wgt = (zone * down * np.clip((y - ya + 1.0 - 2.5 * np.clip((x - 1.1) / 0.4, 0, 1)) / 1.0, 0, 1)
           * np.clip((yb + 1.0 - y) / 1.0, 0, 1))      # (beside the gusset starting 2.5 cm further back: the wall tops
    # at the gap's front corners, which face forward-down, stay skin)
    print("   crotch strip: lofted from the front (y %.1f) to the back (y %.1f), %d texels" % (ya, yb, (wgt > 0.05).sum()),
          flush=True)
    # the inner-thigh walls deep in the gap (fill, beside the strip): no mirrored skin detail either (its nearest
    # sources are the photos' stair-stepped gap edge, which CROTCH_BOX counts)
    walls = (np.clip((2.0 - x) / 0.5, 0, 1) * np.clip((z - 73.0) / 1.0, 0, 1) * np.clip((zhi - z) / 1.0, 0, 1)
             * (y > ya - 3) * (y < yb + 3) * (w < 0.5)) * (1 - down)
    return wgt, colour, np.maximum(wgt, walls)


def bottom_detail(sex):
    """BOTTOM_DETAIL: the inner thighs' skin grain from the view from below -> list of (h, w) multipliers, or None"""
    name, boxes, _ = BOTTOM_DETAIL[sex]
    p = os.path.join(C.REF, sex, name + ".png")
    if not os.path.exists(p):
        return None
    img = srgb_to_lin(iu.load_rgb(p))
    L = img @ np.array([0.3, 0.59, 0.11])
    out = []
    for x0, y0, x1, y1 in boxes:
        a = L[y0:y1, x0:x1].astype(np.float32)
        b = a
        for _ in range(2):
            b = iu.box_blur(b, BOTTOM_DETAIL_BLUR)
        out.append(np.clip(a / np.maximum(b, 1e-6), 0.75, 1.3))
    return out


def chin_undrop(m, views, cell=0.25, sigma=0.4):
    """the side close-up sampled at the chin's height before the jaw step lowered it (point attribute "chin_drop"):
    the front close-up fits the lowered chin, the side one (its own scale) showed the chin's edge partway up the mesh
    chin and the throat below it, a seam across the chin. A voxel grid (cell cm) of the drop round the moved vertices,
    filled by a Gaussian (sigma cm) of theirs; View.turn of head_side adds it back to z"""
    dz = m["chin_drop"]
    mv = np.nonzero(dz > 1e-3)[0]
    if not len(mv):
        return
    from mathutils.kdtree import KDTree
    P = m["P"]
    near = np.nonzero(np.all((P >= P[mv].min(0) - 3 * sigma) & (P <= P[mv].max(0) + 3 * sigma), 1))[0]
    kd = KDTree(len(near))
    for k, i in enumerate(near):
        kd.insert(P[i], k)
    kd.balance()
    lo = P[mv].min(0) - 2 * sigma
    n = np.ceil((P[mv].max(0) + 2 * sigma - lo) / cell).astype(int) + 1
    G = np.zeros(n)
    for ijk in np.ndindex(*n):
        hits = kd.find_range(lo + np.array(ijk) * cell, 2 * sigma)
        if hits:
            g = np.exp(-0.5 * (np.array([h[2] for h in hits]) / sigma) ** 2)
            G[ijk] = g @ dz[near[[h[1] for h in hits]]] / g.sum()

    def turn(Q):
        ijk = np.rint((Q - lo) / cell).astype(int)
        ok = np.all((ijk >= 0) & (ijk < n), 1)
        out = Q.copy()
        out[ok, 2] += G[tuple(ijk[ok].T)]
        return out
    for v in views:
        if v.name == "head_side":
            v.turn = turn
    print(f"   chin drop: head_side sampled up to {dz.max():.2f} cm higher round the chin ({len(mv)} verts)",
          flush=True)


def unbald(sex, name, img, z_px, y_px, face):
    """the close-up's original photo (if there, the same frame) blended over its bald edit (CLOSEUP_ORIG); z_px, y_px:
    the pixels' heights and depths (cm; y_px None: the front one)"""
    p = os.path.join(C.REF, sex, name + ".png")
    if not os.path.exists(p):
        return img
    org = iu.load_rgb(p)
    if org.shape != img.shape:
        print(f"WARNING: {name}.png is not the bald edit's size: the bald one alone", flush=True)
        return img
    dz, fz, dy = CLOSEUP_ORIG
    t = np.clip((face["lip_line"] + dz - z_px) / fz, 0, 1)
    if y_px is not None:
        t = t * np.clip((face["ear_bottom"][0] + dy - y_px) / fz, 0, 1)
    t = (t * t * (3 - 2 * t))[..., None]
    print(f"{sex} {name}: the original photo on {(t > 0.5).mean() * 100:.0f}% of it (CLOSEUP_ORIG)", flush=True)
    return img * (1 - t) + org * t


def views_for(sex, z_neck, nape=None):
    out = []
    for name, d, mirror in (("front", (0, 1, 0), 0), ("back", (0, -1, 0), 0), ("side", (-1, 0, 0), -1)):
        rv = C.RefView(sex, name)
        img, sil = load_photo(sex, name)
        if name == "front":
            f = lambda P, rv=rv: (rv.col_of_u(P[:, 0]), rv.row_of_z(P[:, 2]))
        elif name == "back":
            f = lambda P, rv=rv: (rv.col_of_u(-P[:, 0]), rv.row_of_z(P[:, 2]))
        else:
            f = lambda P, rv=rv: (rv.col_of_u(P[:, 1]), rv.row_of_z(P[:, 2]))
        # above the neck the full-body shots show hair: the bald close-ups take over there. The back of the neck
        # (which no close-up sees) from the back photo, up to just below the hairline (the hair shell's lower edge)
        zl = (z_neck + 1, z_neck - 3)
        if name == "side":            # its top, round the neck under the jaw, is lit brighter: the close-ups take over
            zl = (z_neck + SIDE_NECK_TOP[0], z_neck + SIDE_NECK_TOP[1])
        if name == "back" and nape is not None and nape + NAPE_MARGIN > zl[0]:
            zl = (nape + NAPE_MARGIN, nape - NAPE_MARGIN)
        valid = skin_valid(img, sil, erode=4, dark=0.45, sat=0.6, fabric_margin=10)
        if name in ("front", "back") and sex in CROTCH_BOX:
            img, valid = crotch_photo(sex, img, sil, valid, rv, name == "front")
        out.append(View(name, srgb_to_lin(img), f, d, valid, mirror, 1.0, zl))
        out[-1].sil = sil
        if name == "front" and sex in CROTCH_FACING:
            out[-1].crotch = CROTCH_FACING[sex]
    # the side re-shoot in a T pose: the flank, the side of the torso and the outer thigh, which the hanging arm hides
    # in the side photo (see View.build_t_arm_mask)
    img, sil = load_photo(sex, "side", "_skin_t")
    if img is not None:
        rv = C.RefView(sex, "side")
        f = lambda P, rv=rv: (rv.col_of_u(P[:, 1]), rv.row_of_z(P[:, 2]))
        v = View("side_t", srgb_to_lin(img), f, (-1, 0, 0),
                 skin_valid(img, sil, erode=4, dark=0.45, sat=0.6, fabric_margin=10), -1, 1.0, (z_neck + 1, z_neck - 3))
        v.sil = sil
        out.append(v)
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    dbg = HEAD.head_model(sex, lm)["dbg"]
    H = lm["H"]
    fm, sm = dbg["front_map"], dbg["side_map"]
    s = dbg["s_front"]
    face = HEAD.head_model(sex, lm)["face"]
    img, msk = load_photo(sex, "head_front_bald")
    rows = np.arange(img.shape[0])[:, None]
    z_px = H - (rows - fm["top"]) * s + 0 * np.arange(img.shape[1])[None, :]
    img = unbald(sex, "head_front", img, z_px, None, face)
    msk = mask_to_bottom(msk)
    f = lambda P: (fm["cx"] + P[:, 0] / s, fm["top"] + (H - P[:, 2]) / s)
    out.append(View("head_front", srgb_to_lin(img), f, (0, 1, 0),
                    skin_valid(img, msk, 12, 8), 0, CLOSEUP_WEIGHT,
                    (z_neck + HEAD_FRONT_Z[0], z_neck + HEAD_FRONT_Z[1])))
    s2 = dbg["s_side"]
    img, msk = load_photo(sex, "head_side_bald")
    W = img.shape[1]
    rows, cols = np.mgrid[:img.shape[0], :W]
    z_px = H - (rows - sm["top"]) * s2
    y_px = sm["yc"] + ((W - 1) - sm["off"] - cols) * s2 if sm["flipped"] else sm["yc"] + (cols - sm["off"]) * s2
    img = unbald(sex, "head_side", img, z_px, y_px, face)
    if sm["flipped"]:        # the photo shows the right side (camera at -X), face to the image right
        f = lambda P: ((W - 1) - sm["off"] - (P[:, 1] - sm["yc"]) / s2, sm["top"] + (H - P[:, 2]) / s2)
        d, mirror = (1, 0, 0), 1
    else:
        f = lambda P: (sm["off"] + (P[:, 1] - sm["yc"]) / s2, sm["top"] + (H - P[:, 2]) / s2)
        d, mirror = (-1, 0, 0), -1
    valid = skin_valid(img, msk, 12, 8) * side_eye_keep(sex, img.shape[:2], s2)
    out.append(View("head_side", srgb_to_lin(img), f, d, valid, mirror, CLOSEUP_WEIGHT,
                    (z_neck - 8, z_neck - 2)))
    a0, a1, fz, (f0, f1) = SIDE_CHIN_CUT

    def chin_cut(P, N, z_l=face["lip_line"], y_e=face["ear_bottom"][0]):
        ang = np.degrees(np.arctan2(np.abs(P[:, 0]), y_e - P[:, 1]))
        t = np.clip((ang - a0) / (a1 - a0), 0, 1)
        t = t * t * (3 - 2 * t)
        below = np.clip((z_l - P[:, 2]) / fz, 0, 1) * np.clip((-N[:, 1] - f0) / (f1 - f0), 0, 1)
        return 1 - below * (1 - t)
    out[-1].cut = chin_cut
    return out


def mask_to_bottom(msk, back=8):
    """the front close-up's outline carried down to the photo's bottom: its mask ends some way above it (where the
    shoulders reach the photo's sides, the backdrop is not found), so the throat's lower half (the Adam's apple, the neck
    muscles) was left to the full-body photo, soft; below its last wide row (over a third of the photo's width: not a
    speck below it), the span of the row `back` px above"""
    rows = np.nonzero(msk.sum(1) > msk.shape[1] / 3)[0]
    if not len(rows) or rows[-1] >= msk.shape[0] - 1:
        return msk
    r = rows[-1] - back
    cols = np.nonzero(msk[r])[0]
    out = msk.copy()
    out[r:, cols[0]:cols[-1] + 1] = True
    return out


def chin_grain(sex, sel, col, P, N, ok, lip_z, z_neck, dens, under):
    """per Head texel: the fine detail (colour / its blur) of a CHIN_GRAIN square of the chin's front, seen squarely
    below the lips, the nearest (in UV) to the jaw's underside (under > 0), mirror-tiled over the texture"""
    sw, sh, ov, r_hp, mx, gain = CHIN_GRAIN
    gain = gain[sex]
    ins = sel.astype(np.float64)
    r = max(int(round(r_hp * dens / 2)), 1)
    nrm = iu.box_blur(iu.box_blur(ins, r), r)
    ratio = np.ones((RES, RES, 3))
    for c in range(3):
        img = np.zeros((RES, RES)); img[sel] = col[:, c]
        b = iu.box_blur(iu.box_blur(img, r), r) / np.maximum(nrm, 1e-6)
        ratio[..., c] = np.where(sel, img / np.maximum(b, 1e-6), 1.0)
    good = np.zeros((RES, RES))
    good[sel] = (ok & (-N[:, 1] > 0.6) & (P[:, 2] < lip_z - 1.5) & (P[:, 2] > z_neck) & (under < 0.01))
    W, H, O = (max(int(round(v * dens)), 4) for v in (sw, sh, ov))
    cs = np.zeros((RES + 1, RES + 1)); cs[1:, 1:] = good.cumsum(0).cumsum(1)
    box = cs[H:, W:] - cs[:-H, W:] - cs[H:, :-W] + cs[:-H, :-W]          # top-left (y, x) -> good texels in it
    cy, cx = np.nonzero(box >= 0.97 * W * H)
    if len(cy) == 0:
        print(f"   Head: no chin grain rectangle ({box.max() / (W * H):.2f} at best)", flush=True)
        return None
    ys, xs = np.nonzero(sel)
    wu = under / max(under.sum(), 1e-6)
    uy, ux = (ys * wu).sum(), (xs * wu).sum()
    k = np.argmin(np.hypot(cy + H / 2 - uy, cx + W / 2 - ux))
    y0, x0 = cy[k], cx[k]
    d = np.log(np.clip(ratio[y0:y0 + H, x0:x0 + W], 1 - mx, 1 + mx))

    def tile(t, n):                         # period n - O: (index in the tile, the previous tile's, its weight)
        u = np.mod(t, n - O)
        a = np.clip(u / O, 0, 1)
        return u, np.minimum(u + n - O, n - 1), a
    uy_, py_, ay = tile(ys - y0, H)
    ux_, px_, ax = tile(xs - x0, W)
    acc, wsq = 0.0, 0.0
    for iy, wy in ((uy_, ay), (py_, 1 - ay)):
        for ix, wx in ((ux_, ax), (px_, 1 - ax)):
            acc = acc + d[iy, ix] * (wy * wx)[:, None]
            wsq = wsq + (wy * wx) ** 2
    g = np.exp(gain * acc / np.sqrt(np.maximum(wsq, 1e-6))[:, None])
    print(f"   Head: chin grain from the {W} x {H} texels at ({x0}, {y0}) (UV px)", flush=True)
    return np.clip(g, 1 - mx, 1 + mx)


def flatten_shading(img_lin, valid, px_cm):
    """the light and shadow of the photo's relief at FLAT_SCALE (the flipped foot close-up: its outer ankle bone's lit
    bump would land below and behind the mesh's inner one, which sits higher and further forward): the luminance
    divided by its blur at FLAT_SCALE[0] and times its blur at FLAT_SCALE[1] (weighted by valid); finer skin detail and
    the colour kept"""
    lum = img_lin @ np.array([0.2126, 0.7152, 0.0722])
    w = valid.astype(np.float64)

    def blur(a, cm):
        r = max(int(round(cm * px_cm / 2)), 1)
        num, den = a * w, w
        for _ in range(2):
            num, den = iu.box_blur(num, r), iu.box_blur(den, r)
        return num / np.maximum(den, 1e-6)

    ratio = np.clip(blur(lum, FLAT_SCALE[1]) / np.maximum(blur(lum, FLAT_SCALE[0]), 1e-6), 0.6, 1.6)
    return img_lin * ratio[..., None]


def foot_views(sex, m):
    """the foot side close-up (foot_side.png: the outer side of the right foot, heel on the image left, sole at the
    bottom), registered as foot_measure.py scales it (its length 1 cm above the sole = the side photo's), then warped
    onto the mesh foot's outline in that view. foot_side: the outer side (camera at -X; the left foot mirrored);
    foot_side_in: the same photo flipped for the inner side (camera at +X, the right leg alone in the z-buffer), its
    relief's shading flattened (flatten_shading: the outer ankle bone's lit bump is not the inner one's), not
    on the toes (the photo's row of toes, little toe in front, is not what the big toe's side looks like). Only foot
    texels take from them"""
    import foot_measure as FM
    p = os.path.join(C.REF, sex, "foot_side.png")
    if not os.path.exists(p) or not os.path.exists(os.path.join(C.MASKS, f"{sex}_foot_side.png")):
        return []
    reg = FM.measure(sex)["reg"]
    s, ch, sole, y1 = reg["s"], reg["ch"], reg["sole"], reg["y_heel"]
    img0 = iu.load_rgb(p)
    msk0 = C.load_mask(sex, "foot_side")
    Hp, Wp = msk0.shape
    sel = (m["mat"] < len(SETS)) & (m["P"][m["tris"]][:, :, 0].max(1) < 0)      # the right leg
    leg_tris = m["tris"][sel]
    out = []
    for name, d, flip in (("foot_side", (1, 0, 0), False), ("foot_side_in", (-1, 0, 0), True)):
        if flip:
            f = lambda P, Wp=Wp: ((Wp - 1) - (ch + (y1 - P[:, 1]) / s), sole - P[:, 2] / s)
            img, msk = img0[:, ::-1].copy(), msk0[:, ::-1].copy()
        else:
            f = lambda P: (ch + (y1 - P[:, 1]) / s, sole - P[:, 2] / s)
            img, msk = img0, msk0
        v = View(name, None, f, d, None, 1, CLOSEUP_WEIGHT)
        v.img = np.zeros((Hp, Wp, 3))
        sil = np.isfinite(v.build_zbuffer(m, leg_tris, store=False))
        img, wm = align_to(img, msk, sil, loose=True)
        v.img = srgb_to_lin(img)
        # not the contact shadow along the sole: dark pixels left out within SOLE_SHADOW cm of it only (higher up,
        # e.g. the crease under the ankle bone, they are skin in shadow: left out, paler skin would fill them)
        near_sole = (np.arange(Hp) > sole - SOLE_SHADOW / s)[:, None]
        v.valid = np.where(near_sole, skin_valid(img, sil & (wm > 0.5), 6, 4, dark=0.6),
                           skin_valid(img, sil & (wm > 0.5), 6, 4))
        if flip:
            v.img = flatten_shading(v.img, v.valid, 1.0 / s)
        v.foot_only = True
        v.no_toes = flip
        v.build_zbuffer(m, leg_tris)
        out.append(v)
        if DEBUG_ALIGN:
            iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_align_{name}.png"),
                        iu.downscale(np.concatenate([img, np.stack([sil, wm > 0.5, sil], 2).astype(np.float32)], 1), 2))
    # top of the foot (foot_top.png: the right foot from above, toes at the bottom, big toe on the image right; the
    # shin covers the heel): camera looking down. Scaled so the ball width matches the mesh foot's, the toe tips on
    # the photo's lowest row; both outlines cut FOOT_TOP_CUT foot lengths behind the toe tips (the leg above), the
    # gaps between the photo's toes closed for the warp (the mesh's toes are one piece) but not used
    p = os.path.join(C.REF, sex, "foot_top.png")
    if os.path.exists(p) and os.path.exists(os.path.join(C.MASKS, f"{sex}_foot_top.png")):
        img = iu.load_rgb(p)
        msk = C.load_mask(sex, "foot_top")
        Hp, Wp = msk.shape
        fv = (m["foot"] > 0.5) & (m["P"][:, 0] < 0)
        F = m["P"][fv]
        y_toe, y_heel = F[:, 1].min(), F[:, 1].max()
        L = y_heel - y_toe
        front = F[F[:, 1] < y_toe + 0.4 * L]
        bins = np.round((front[:, 1] - y_toe) / 0.5)
        wm_ = max(np.ptp(front[bins == k, 0]) for k in np.unique(bins) if (bins == k).sum() > 3)
        xc = float(np.mean([front[bins == k, 0].min() + np.ptp(front[bins == k, 0]) / 2 for k in np.unique(bins)
                            if (bins == k).sum() > 3 and np.ptp(front[bins == k, 0]) > 0.9 * wm_]))
        rows = np.nonzero(msk.any(1))[0]
        toe = int(rows[-1])
        ext = np.array([(np.nonzero(r)[0][-1] - np.nonzero(r)[0][0]) if r.any() else 0 for r in msk])
        cand = np.arange(Hp) > toe - 0.6 * (toe - rows[0])
        ball = int(np.argmax(np.where(cand, ext, 0)))
        st = wm_ / ext[ball]
        bc = np.nonzero(msk[ball])[0]
        cx = (bc[0] + bc[-1]) / 2
        f = lambda P: (cx + (P[:, 0] - xc) / st, toe - (P[:, 1] - y_toe) / st)
        v = View("foot_top", None, f, (0, 0, -1), None, 1, CLOSEUP_WEIGHT)
        v.img = np.zeros((Hp, Wp, 3))
        low = leg_tris[m["P"][leg_tris][:, :, 2].max(1) < FOOT_TOP_Z]    # from straight above the leg covers it
        sil = np.isfinite(v.build_zbuffer(m, low, store=False))
        cut = int(round(toe - FOOT_TOP_CUT * L / st))
        sil[:max(cut, 0)] = False
        closed = msk.copy()
        closed[:max(cut, 0)] = False
        for r in range(max(cut, 0), Hp):
            c = np.nonzero(closed[r])[0]
            if len(c):
                closed[r, c[0]:c[-1] + 1] = True
        img, wm = align_to(img, closed, sil, loose=True)
        src = np.concatenate([msk[..., None].astype(np.float32)] * 3, 2)
        mw, _ = align_to(src, closed, sil, loose=True)                 # the true (gapped) silhouette, warped alike
        v.img = srgb_to_lin(img)
        v.valid = skin_valid(img, sil & (wm > 0.5) & (mw[..., 0] > 0.5), 6, 4)
        fade = np.clip((np.arange(Hp) - cut) / (FOOT_TOP_FADE / st), 0, 1)       # into the full-body photos
        v.valid = v.valid * (fade * fade * (3 - 2 * fade))[:, None]
        v.foot_only = True
        v.build_zbuffer(m, low)
        out.append(v)
        if DEBUG_ALIGN:
            iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_align_foot_top.png"),
                        iu.downscale(np.concatenate([img, np.stack([sil, wm > 0.5, mw[..., 0] > 0.5], 2).astype(np.float32)], 1), 2))
    return out


def hand_views(sex, m):
    """the hand close-ups (left hand, +X; the right hand uses them mirrored), registered as render_hand.py /
    render_palm.py place their cameras: hand_back (the mesh hand was fitted to it) and hand_palm (thumb on the right;
    mirrored if the photo has it on the left), the palm photo warped onto the mesh hand's outline in that view first
    (its fingers are spread differently), and hand_side (thumb side, also warped onto the mesh's outline; not the
    thumb itself). Only hand texels take from the back of the hand and the side (the full-body photos see the
    forearm); the palm photo also colours the inner forearm"""
    import hand_build as HB
    import hand_measure as HM
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    hm = json.load(open(os.path.join(C.WORK, "hands.json")))[sex]
    _, Lw, W, T, _ = HB.hand_frame(lm)
    Lw, W, T = (np.array(v[:]) for v in (Lw, W, T))
    wrist = np.array([lm["wrist"][0], lm["arm_y"], lm["wrist"][1]])
    hl = lm["hand_len"]
    E = np.array(hm["edges"]); F_ = HB.FOREARM
    fc = float(np.mean([(np.interp(y, E[:, 0], E[:, 1]) + np.interp(y, E[:, 0], E[:, 2])) / 2 for y in (-F_, -F_ / 2)]))
    out = []
    hand_sel = (m["hand"][m["tris"]].mean(1) > 0.5) & (m["mat"] < len(SETS))
    hand_tris = m["tris"][hand_sel]

    def projector(cx, wr, L_px, Wp, Hp):
        cpp = hl / L_px
        O = wrist + W * (((Wp - 1) / 2 - cx) * cpp - fc * hl) + Lw * ((wr - (Hp - 1) / 2) * cpp)
        return lambda P: ((Wp - 1) / 2 + (P - O) @ W / cpp, (Hp - 1) / 2 - (P - O) @ Lw / cpp)

    # back of the hand
    img = iu.load_rgb(os.path.join(C.REF, sex, "hand_back.png"))
    msk = C.load_mask(sex, "hand_back")
    f0 = projector(hm["cx_px"], hm["wrist_row"], hm["L_px"], hm["img_w"], hm["img_h"])
    def f(P):                     # the mesh hand's length axis is remapped from the photo's (HB.proportioned): undo it
        y = (P - wrist) @ Lw / hl
        return f0(P + np.outer(HB.remap_y(y, hm, inverse=True) - y, Lw) * hl)
    v = View("hand_back", srgb_to_lin(img), f, -T, skin_valid(img, msk, 6, 4), -1, CLOSEUP_WEIGHT)
    nail = thumbnail_mask(img, hm)            # (THUMBNAIL_SIZE)
    v.img = np.where(nail[..., None], pull_push(v.img, (~nail & (v.valid > 0.5)).astype(np.float64)), v.img)
    print(f"   hand_back: thumbnail painted over ({int(nail.sum())} px)", flush=True)
    v.hand_only = True
    out.append(v)
    # palm
    img = iu.load_rgb(os.path.join(C.REF, sex, "hand_palm.png"))
    msk = C.load_mask(sex, "hand_palm")
    tr = HM.track_fingers(msk)
    thumb = max(tr, key=lambda t: t["rows"][0])
    others = [t for t in tr if t is not thumb]
    if np.mean(thumb["segs"][0]) < np.mean([np.mean(t["segs"][0]) for t in others]):
        img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
        tr = HM.track_fingers(msk)
        thumb = max(tr, key=lambda t: t["rows"][0])
    fingers = sorted([t for t in tr if t is not thumb], key=lambda t: np.mean(t["segs"][0]))
    wr = HM.wrist_row(msk)
    L_px = wr - min(t["rows"][0] for t in tr)
    cx = (np.mean(fingers[0]["segs"][-1]) + np.mean(fingers[-1]["segs"][-1])) / 2
    Hp, Wp = msk.shape
    f = projector(cx, wr, L_px, Wp, Hp)
    v = View("hand_palm", None, f, T, None, -1, CLOSEUP_WEIGHT)
    v.img = np.zeros((Hp, Wp, 3))
    # the mesh hand and forearm's outline from the palm side, and the photo warped onto it
    arm_sel = (m["arm"][m["tris"]].mean(1) > 0.5) & (m["mat"] < len(SETS))
    arm_tris = m["tris"][arm_sel]
    sil = np.isfinite(v.build_zbuffer(m, arm_tris, store=False))
    jr = []
    for fn in ("index", "middle", "ring", "pinky"):                     # the mesh's joints' rows, left to right
        js = m["joints"][fn]
        if any(j is None for j in js):
            jr = None
            break
        cc, rr_ = f(np.array(js))
        jr.append((float(cc.mean()), float(rr_[0]), float(rr_[1])))
    jr = [(p_, d_) for _, p_, d_ in sorted(jr)] if jr else None
    img, wm = align_to(img, msk, sil, loose=True, webs=True, joints=jr)
    v.img = srgb_to_lin(img)
    v.valid = skin_valid(img, sil & (wm > 0.5), 6, 4)
    web_lift(v, sil, hl / L_px)
    v.arm_only = True                       # the palm and the inner forearm (which no other photo sees)
    out.append(v)
    out[0].build_zbuffer(m, hand_tris)
    out[1].build_zbuffer(m, arm_tris)
    if DEBUG_ALIGN:
        iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_align_hand_palm.png"),
                    iu.downscale(np.concatenate([img, np.stack([sil, wm > 0.5, sil], 2).astype(np.float32)], 1), 2))
    # thumb side (hand_side: the hand hanging, forearm at the top, the back of the hand on the image left): the side
    # of the index finger and the hand's radial edge. Flipped so the back of the hand is on the right,
    # as a camera looking along -W (from the thumb side, fingers down) sees the left hand. The mesh's wrist goes to
    # the photo's narrowest forearm row and its fingertips to the photo's lowest row; then the photo is warped onto
    # the mesh's outline in that view (the fingers are flexed in the photo)
    p = os.path.join(C.REF, sex, "hand_side.png")
    if os.path.exists(p):
        img = iu.load_rgb(p)[:, ::-1].copy()
        msk = C.load_mask(sex, "hand_side")[:, ::-1].copy()
        img0, msk0 = img.copy(), msk.copy()
        Hp, Wp = msk.shape
        ys = np.nonzero(msk.any(1))[0]
        width = msk.sum(1)
        top = int(0.4 * ys.max())
        narrow = int(np.argmin(np.where(width[:top] > 0, width[:top], 1 << 30)))
        # the wrist: the ulnar head's bump below the forearm's narrowest row
        wr = narrow + int(np.argmax(width[narrow:top] > 1.04 * width[narrow]))
        tip = ys.max()
        # the photo's thumb (in front of the palm, the nail to the camera) doesn't match the mesh's (in the palm's
        # plane): cut off where it is a separate silhouette run (palmar = the image left), and above that, the
        # pixels palmar of the gap between the thumb and the hand up to 0.1 hand lengths
        split = []
        for y in range(wr, tip):
            rr = silhouette_runs(msk[y])
            if len(rr) >= 2:
                split.append((y, rr[0][1], rr[1][0]))
            elif split:               # the first block only (lower down the fingertips part)
                break
        for y, end, _ in split:
            msk[y, :end] = False
        if split:
            y0, end, start = split[0]
            for y in range(max(y0 - int(0.1 * (tip - wr)), 0), y0):
                msk[y, :(end + start) // 2] = False
        hv = (m["hand"] > 0.5) & (m["P"][:, 0] > 0)
        tip_cm = float(((m["P"][hv] - wrist) @ Lw).max())
        cpp = tip_cm / (tip - wr)
        row_w = np.nonzero(msk[wr])[0]
        cxp = (row_w.min() + row_w.max()) / 2
        av = (m["arm"] > 0.5) & (m["hand"] < 0.5) & (m["P"][:, 0] > 0)
        near = av & (np.abs((m["P"] - wrist) @ Lw) < 2.0)
        tc = float(np.mean((m["P"][near] - wrist) @ T)) if near.any() else 0.0
        f = lambda P: (cxp + ((P - wrist) @ T - tc) / cpp, wr + (P - wrist) @ Lw / cpp)
        v = View("hand_side", None, f, -W, None, -1, CLOSEUP_WEIGHT)
        v.img = np.zeros((Hp, Wp, 3))
        no_th = m["thumb"][m["tris"]].mean(1) < 0.5
        sil = np.isfinite(v.build_zbuffer(m, arm_tris[no_th[arm_sel]], store=False))
        img, wm = align_to(img, msk, sil, loose=True)
        v.img = srgb_to_lin(img)
        v.valid = skin_valid(img, sil & (wm > 0.5), 6, 4)
        # its gaps painted over with the skin round them (left out instead, the back and palm photos met there and
        # did not match: a line all the same)
        gaps = finger_gaps(img, v.valid)
        skin = pull_push(v.img, v.valid * (gaps == 0))
        v.img = v.img * (1 - gaps[..., None]) + skin * gaps[..., None]
        print(f"   hand_side: {int((gaps > 0.5).sum())} px of gaps between the fingers painted over", flush=True)
        r, k = SIDE_DETAIL                   # its creases, lit from the side, toned down
        rp = max(int(round(r / cpp)), 2)
        val = v.valid.astype(np.float64)
        low = np.stack([iu.box_blur(iu.box_blur(v.img[..., c] * val, rp), rp) for c in range(3)], 2)
        low = low / np.maximum(iu.box_blur(iu.box_blur(val, rp), rp), 1e-6)[..., None]
        v.img = np.where(val[..., None] > 0, low * (np.maximum(v.img, 1e-6) / np.maximum(low, 1e-6)) ** k, v.img)
        v.low = low                          # (side_match: its colour replaced, its detail kept)
        v.hand_only = v.no_thumb = v.no_outer = True
        v.off_palm = (-T, *SIDE_OFF_PALM)
        v.build_zbuffer(m, hand_tris[no_th[hand_sel]])
        out.append(v)
        if DEBUG_ALIGN:
            iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_align_hand_side.png"),
                        iu.downscale(np.concatenate([img, np.stack([sil, wm > 0.5, sil], 2).astype(np.float32)], 1), 2))
        if split:
            out.append(thumb_view(m, img0, msk0, split, wrist, Lw, W, T, cpp, THUMB_NAIL_SPAN[sex], THUMB_NAIL_LEN[sex]))
    return out


def thumbnail_mask(img, hm):
    """the back of the hand photo's thumbnail (img: sRGB; hm: its hands.json measures, the thumb's track from the tip,
    hand lengths): an ellipse fitted to the nail-coloured pixels at the tip (THUMBNAIL_SAT, THUMBNAIL_SIZE)"""
    t = np.array(hm["thumb"])
    L = hm["L_px"]
    px = lambda p: np.array([hm["cx_px"] + p[0] * L, hm["wrist_row"] - p[1] * L])
    tip, nxt = px(t[0]), px(t[3])
    ax = (nxt - tip) / np.linalg.norm(nxt - tip)          # down the thumb
    hw = t[2, 2] * L
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    along = (xx - tip[0]) * ax[0] + (yy - tip[1]) * ax[1]
    across = -(xx - tip[0]) * ax[1] + (yy - tip[1]) * ax[0]
    r, b = img[..., 0], img[..., 2]
    sat = (r - b) / np.maximum(r, 1e-3)
    ref = np.median(sat[(along > 1.6 * hw) & (along < 3 * hw) & (np.abs(across) < 0.8 * hw) & (r > 0.25)])  # its skin
    cand = ((along > -0.3 * hw) & (along < 1.2 * hw) & (np.abs(across) < 0.8 * hw) & (r > 0.25) &
            (sat < ref - THUMBNAIL_SAT))
    p = np.stack([xx[cand], yy[cand]], 1).astype(np.float64)
    p = p[np.linalg.norm(p - np.median(p, 0), axis=1) < 0.6 * hw]     # (stray highlights on the skin left out)
    mu, cov = p.mean(0), np.cov(p.T)
    q = np.stack([xx - mu[0], yy - mu[1]], -1)
    return np.einsum("...i,ij,...j->...", q, np.linalg.inv(cov), q) < THUMBNAIL_SIZE ** 2


def centre_nail(img, wm, tm, wide, sil, span, nail_px):
    """the aligned thumb photo (img, wm: in wide's frame, its rows linear to tm's) with the nail (span: fractions of
    the photo thumb's width) at the photo's size, THUMB_NAIL_AT across the outline, row by row; the skin either side
    stretched to the outline, the side with less room in the photo the other side mirrored"""
    a0, a1 = span
    ys, yp = np.nonzero(wide.any(1))[0], np.nonzero(tm.any(1))[0]
    ot, ob, nt, nb = ys.min(), ys.max(), yp.min(), yp.max()
    nail_top = ob - 1.1 * nail_px * (ob - ot) / max(nb - nt, 1)      # the cuticle, in the aligned frame (and a bit)
    src = np.concatenate([img, wm[..., None]], 2)
    out = src.copy()
    mirror_left = a0 < 1 - a1
    n = 0
    for y in range(ot, ob + 1):
        ro, rs = silhouette_runs(wide[y]), silhouette_runs(sil[y])
        rp = silhouette_runs(tm[int(round(nt + (y - ot) * (nb - nt) / max(ob - ot, 1)))])
        if len(ro) != 1 or len(rs) != 1 or len(rp) != 1:
            continue
        A, B = ro[0][0], ro[0][1] - 1
        if B - A < 8:
            continue
        oc = A + THUMB_NAIL_AT * (B - A)
        nw = min((a1 - a0) * (rp[0][1] - rp[0][0]), 0.8 * (B - A))     # the photo's size
        nl, nr = max(oc - nw / 2, A + 2), min(oc + nw / 2, B - 2)
        x = np.arange(A, B + 1, dtype=np.float64)
        u = np.where(x < nl, (x - A) / (nl - A) * a0, np.where(x > nr, a1 + (x - nr) / (B - nr) * (1 - a1),
                                                                a0 + (x - nl) / (nr - nl) * (a1 - a0)))
        # mirrored: the other side's skin, cross-fading into the photo's own over fw outside the nail's edge (the nail
        # itself all the photo's)
        fw = 0.3 * (nr - nl)
        if mirror_left:
            um = np.where(x < nl, a1 + (nl - x) / (nl - A) * (1 - a1), u)
            t = np.clip((nl - x) / fw, 0, 1)
        else:
            um = np.where(x > nr, a0 - (x - nr) / (B - nr) * a0, u)
            t = np.clip((x - nr) / fw, 0, 1)
        t = t * t * (3 - 2 * t)
        for k in range(src.shape[2]):
            row = src[y, :, k]
            xp = np.arange(src.shape[1])
            out[y, A:B + 1, k] = (np.interp(A + u * (B - A), xp, row) * (1 - t) +
                                  np.interp(A + um * (B - A), xp, row) * t)
        if y >= nail_top:                 # the side grooves lightened to the skin beside them (THUMB_FOLD)
            for e, sg in ((nr, 1), (nl, -1)):
                i0, i1 = sorted((e - sg * 0.08 * (nr - nl), e + sg * 0.25 * (nr - nl)))
                j0, j1 = sorted((e + sg * 0.25 * (nr - nl), e + sg * 0.45 * (nr - nl)))
                i0, i1, j0, j1 = int(max(i0, A)), int(min(i1, B)) + 1, int(max(j0, A)), int(min(j1, B)) + 1
                if i1 <= i0 or j1 <= j0:
                    continue
                ref = np.median(out[y, j0:j1, :3].mean(1))
                f = np.clip(ref / np.maximum(out[y, i0:i1, :3].mean(1), 1e-4), 1, None)
                out[y, i0:i1, :3] *= (1 + (f - 1) * THUMB_FOLD)[:, None]
        n += 1
    print(f"  thumb nail centred on {n} rows", flush=True)
    return out[..., :3], out[..., 3]


def lengthen_nail(img, wm, tm, wide, length):
    """the aligned thumb photo with the nail (length: its length in the photo, px from the tip, and the factor) made
    longer towards the knuckle, the skin above it squeezed within THUMB_NAIL_ROOM nail lengths from the tip"""
    lp, f = length
    if f == 1.0:
        return img, wm
    ys, yp = np.nonzero(wide.any(1))[0], np.nonzero(tm.any(1))[0]
    ot, ob = ys.min(), ys.max()
    L = lp * (ob - ot) / max(yp.max() - yp.min(), 1)                  # in the aligned frame
    R = min(THUMB_NAIL_ROOM * L, ob - ot)
    r = ob - np.arange(img.shape[0], dtype=np.float64)                 # rows above the tip
    rs = np.where(r < L * f, r / f, np.where(r < R, L + (r - L * f) * (R - L) / (R - L * f), r))
    y = np.clip(ob - rs, 0, img.shape[0] - 1.001)
    y0 = np.floor(y).astype(int)
    fy = (y - y0)[:, None]
    src = np.concatenate([img, wm[..., None]], 2)
    out = src[y0] * (1 - fy[..., None]) + src[y0 + 1] * fy[..., None]
    print(f"  thumb nail {f:.2f}x longer ({L:.0f} -> {L * f:.0f} px)", flush=True)
    return out[..., :3], out[..., 3]


def thumb_view(m, img, msk, split, wrist, Lw, W, T, cpp, span, length):
    """the free thumb (hand_thumb): the hand_side photo's thumb below the web (posed in front of the palm, the nail
    to the camera, the IP joint's creases above it), projected onto the mesh thumb face-on to its nail (THUMB_NAIL
    from the back of the hand towards the thumb side), the thumb at the photo's scale and tip and the same length
    from the tip, warped onto its outline. The other photos saw the thumb obliquely (the back of the hand, the
    full-body shots) and each put its nail somewhere else on it"""
    tv = (m["thumb"] > 0.5) & (m["P"][:, 0] > 0)
    Pt = m["P"][tv]
    c = Pt.mean(0)
    a = np.linalg.svd(Pt - c)[2][0]                       # the thumb's axis, to the tip
    tip = Pt[np.argmax((Pt - wrist) @ Lw)]
    if (tip - c) @ a < 0:
        a = -a

    def perp(u):
        u = u - a * (u @ a)
        return u / np.linalg.norm(u)
    t = np.radians(THUMB_NAIL)
    n = perp(np.cos(t) * perp(T) + np.sin(t) * perp(W))  # the nail's normal
    d = -n
    down = a - d * (a @ d)
    down /= np.linalg.norm(down)
    right = np.cross(down, d)                             # the hand to the right of the thumb, as in the photo
    tm = np.zeros_like(msk)
    for y, end, _ in split:
        tm[y, :end] = msk[y, :end]
    tx = float(np.mean([np.nonzero(tm[y])[0].mean() for y, _, _ in split[-20:] if tm[y].any()]))
    ty = split[-1][0]
    f = lambda P: (tx + (P - tip) @ right / cpp, ty + (P - tip) @ down / cpp)
    v = View("hand_thumb", None, f, d, None, -1, CLOSEUP_WEIGHT)
    v.img = np.zeros(img.shape)
    th_tris = m["tris"][(m["thumb"][m["tris"]].mean(1) > 0.5) & (m["mat"] < len(SETS))]
    sil = np.isfinite(v.build_zbuffer(m, th_tris, store=False))
    rows = np.nonzero(sil.any(1))[0]
    sil[:rows.max() - (split[-1][0] - split[0][0])] = False   # as long as the photo's free thumb
    # the photo's outline (dark, mixed with the background) is left out (THUMB_ERODE px): its thumb goes onto the
    # mesh thumb's outline widened by as much, so what is kept still reaches the thumb's sides (else a strip there,
    # between it and the palm photo, no photo saw: filled, and the fill's soft edge, worked out per UV island,
    # stepped at the thumb's seam)
    wide = sil.copy()
    for k in range(1, THUMB_ERODE + 1):
        wide[:, k:] |= sil[:, :-k]
        wide[:, :-k] |= sil[:, k:]
    w0 = wide.copy()                                      # and past the tip (the nail's free edge: the photo's too)
    for k in range(1, THUMB_ERODE + 1):
        wide[k:] |= w0[:-k]
    img, wm = align_to(img, tm, wide, loose=True)
    img, wm = centre_nail(img, wm, tm, wide, sil, span, length[0])
    img, wm = lengthen_nail(img, wm, tm, wide, length)
    v.img = srgb_to_lin(img)
    v.valid = skin_valid(img, wide & (wm > 0.5), THUMB_ERODE + 6, THUMB_ERODE) * sil
    v.thumb_only = True
    v.build_zbuffer(m, th_tris)
    return v


# ------------------------------------------------------------------ fill
def upsample2(a, shape):
    """bilinear x2 (texel centres), padded to shape"""
    h, w = a.shape[:2]
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = np.empty((2 * h, 2 * w, a.shape[2]), a.dtype)
    for dy in (0, 1):
        for dx in (0, 1):
            ny, nx = (0, 1)[dy] * 2 - 1 + 1, (0, 1)[dx] * 2 - 1 + 1     # neighbour offset: -1 or +1 (padded index)
            out[dy::2, dx::2] = (0.5625 * p[1:-1, 1:-1] + 0.1875 * p[ny:ny + h, 1:-1] +
                                 0.1875 * p[1:-1, nx:nx + w] + 0.0625 * p[ny:ny + h, nx:nx + w])
    return np.pad(out, ((0, shape[0] - 2 * h), (0, shape[1] - 2 * w), (0, 0)), mode="edge")


def voxel_blur(P, val, radius, box, vox=1.0):
    """val per point (P, cm) smoothed over the skin in 3D: the mean over a box of +- radius cm, twice (in vox cm
    voxels, read back trilinearly), so the same either side of the UV seams; box: the mesh's bounds"""
    lo = box[0] - (radius + 2 * vox)
    dims = np.ceil((box[1] - lo + radius + 2 * vox) / vox).astype(int)
    q = np.clip((P - lo) / vox - 0.5, 0, dims - 1.001)
    i0 = np.floor(q).astype(int)
    f = q - i0
    flat = lambda ii: (ii[:, 0] * dims[1] + ii[:, 1]) * dims[2] + ii[:, 2]
    S = np.zeros(dims.prod()); Cn = np.zeros(dims.prod())
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    for a, b, c in corners:                     # splat trilinearly
        wgt = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
        k = flat(i0 + np.array([a, b, c]))
        S += np.bincount(k, wgt * val, len(S)); Cn += np.bincount(k, wgt, len(S))
    S, Cn = S.reshape(dims), Cn.reshape(dims)
    r = max(int(round(radius / vox)), 1)

    def box_1d(a, ax):
        c = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in range(3)]), axis=ax)
        hi = [slice(None)] * 3; lo_ = [slice(None)] * 3
        hi[ax] = slice(2 * r + 1, None); lo_[ax] = slice(None, -(2 * r + 1))
        return c[tuple(hi)] - c[tuple(lo_)]
    for _ in range(2):                          # sums and counts: their ratio is the smoothed mean
        for ax in range(3):
            S, Cn = box_1d(S, ax), box_1d(Cn, ax)
    num = np.zeros(len(P)); den = np.zeros(len(P))
    S, Cn = S.ravel(), Cn.ravel()
    for a, b, c in corners:
        wgt = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
        k = flat(i0 + np.array([a, b, c]))
        num += wgt * S[k]; den += wgt * Cn[k]
    return num / np.maximum(den, 1e-9)


def edge_match(points, samples, k, others, gains, names, box, region, label, rad=EDGE_MATCH):
    """per set: the factor (per texel, RGB) for photo k's colour that meets the colour of the photos `others` where
    they border it: the ratio of their colour (averaged over the skin within rad[1] cm, rad[2] further away) to its own
    (within rad[0] cm), in 3D, so across the UV and set seams; full up to about rad[2] cm in from the border, none about
    2 rad[2] cm in; region
    (0..1, all sets' texels in turn) scales it"""
    P = np.concatenate([points[n] for n in points])
    ck = np.concatenate([samples[n][k][0] for n in points]) * gains[names[k]]
    wk = np.concatenate([samples[n][k][1] * samples[n][k][2] for n in points])
    wo = np.concatenate([sum(samples[n][j][1] * samples[n][j][2] for j in others) for n in points])
    co = np.concatenate([sum(samples[n][j][0] * gains[names[j]] * (samples[n][j][1] * samples[n][j][2])[:, None]
                             for j in others) for n in points]) / np.maximum(wo, 1e-9)[:, None]
    own = wk > 1e-3                                 # wherever it adds to the colour
    oth = (wo > wk) & (wo > SEEN_W)                 # where the others do
    corr = np.ones((len(P), 3))
    if own.sum() < 100 or oth.sum() < 100:
        return {n: c for n, c in zip(points, np.split(corr, np.cumsum([len(points[n]) for n in points])[:-1]))}
    reach = voxel_blur(P, oth.astype(np.float64), rad[2], box)      # ~0.5 at the border, 0 2 rad[2] in
    s_ = np.clip(4 * reach, 0, 1) * own * region       # full up to about rad[2] in
    sel = s_ > 1e-3
    vb = lambda v: voxel_blur(P, v, rad[0], box, vox=rad[0] / 1.5)     # fine: follows its shading gradients
    lo = np.stack([vb(ck[:, c] * own) for c in range(3)], 1) / np.maximum(vb(own.astype(np.float64)), 1e-6)[:, None]
    vo = lambda v: voxel_blur(P, v, rad[1], box, vox=0.5)
    far = 0.05                                          # the wide average where none are near
    lo_o = ((np.stack([vo(co[:, c] * oth) + far * voxel_blur(P, co[:, c] * oth, rad[2], box) for c in range(3)], 1))
            / np.maximum(vo(oth.astype(np.float64)) + far * reach, 1e-6)[:, None])
    r = np.clip(lo_o / np.maximum(lo, 1e-6), 0.5, 2.5)
    corr[sel] = 1 + (r[sel] - 1) * s_[sel, None]
    lum = (r[sel & (s_ > 0.9)] @ np.array([0.3, 0.59, 0.11]))
    if len(lum):
        print(f"   edge match {label}: {sel.sum()} texels, ratio (others / it) median {np.median(lum):.2f} "
              f"(5-95%: {np.percentile(lum, 5):.2f}-{np.percentile(lum, 95):.2f})", flush=True)
    return {n: c for n, c in zip(points, np.split(corr, np.cumsum([len(points[n]) for n in points])[:-1]))}


def occlusion_fade(P, occluded, reach, box):
    """per point: 0 on the occluded points, rising smoothly to 1 at `reach` cm from the nearest of them (OCC_BLEND)"""
    from mathutils.kdtree import KDTree
    out = np.ones(len(P))
    q = np.unique(np.round(P[occluded] / 0.3).astype(np.int64), axis=0) * 0.3     # thinned to 3 mm
    kd = KDTree(len(q))
    for i, x in enumerate(q):
        kd.insert(x, i)
    kd.balance()
    cand = np.flatnonzero((voxel_blur(P, occluded.astype(np.float64), reach, box, vox=0.5) > 1e-6) & ~occluded)
    d = np.array([kd.find(P[i])[2] for i in cand])
    out[cand] = smooth(0.0, reach, d)
    out[occluded] = 0.0
    return out


def skin_distance(points, ext, reach, box, vox=0.5):
    """per set: the distance (cm, up to reach) over the skin from the texels ext (per set, bool), in 3D (all sets'
    texel points in vox cm voxels, so across UV and set seams; box: the mesh's bounds, cm)"""
    lo = box[0] - 2 * vox
    dims = tuple(np.ceil((box[1] - lo) / vox).astype(int) + 3)
    cell = {n: np.clip(np.floor((points[n] - lo) / vox).astype(int), 0, np.array(dims) - 1) for n in points}
    grid = np.zeros(dims, bool)
    for n in points:
        q = cell[n][ext[n]]
        grid[q[:, 0], q[:, 1], q[:, 2]] = True
    dist = np.where(grid, 0, 255).astype(np.uint8)
    cur = grid.copy()
    steps = int(np.ceil(reach / vox))
    for st in range(1, steps + 1):         # grow by one voxel (26-neighbourhood: separable)
        g = cur.copy()
        for ax in range(3):
            a = g.copy()
            sl = [slice(None)] * 3
            sl[ax] = slice(1, None); src = [slice(None)] * 3; src[ax] = slice(None, -1)
            a[tuple(sl)] |= g[tuple(src)]
            a[tuple(src)] |= g[tuple(sl)]
            g = a
        dist[g & ~cur] = st
        cur = g
    return {n: np.minimum(dist[cell[n][:, 0], cell[n][:, 1], cell[n][:, 2]] * vox, reach) for n in points}


def feather_edge(points, samples, k, region, fade, box):
    """photo k's weights per set, eased in over `fade` cm (over the skin, 3D) from where it has none; region (per set,
    0..1) scales it"""
    d = skin_distance(points, {n: samples[n][k][1] * samples[n][k][2] <= 1e-4 for n in points}, fade, box)
    out = {}
    for n in points:
        t = np.clip(d[n] / fade, 0, 1)
        t = 1 - (1 - t * t * (3 - 2 * t)) * region[n]
        out[n] = samples[n][k][1] * t
    return out


def fade_in_share(points, samples, ks, others, region, fade, box, to_fill=True, vox=0.5, hole=0.0):
    """the weights per set of the photos ks, taken together (dict k -> name -> weight array; scaled alike, so as they
    share the colour among themselves stays as it was), such that their share of the colour (against the photos
    `others` and the fill, which a photo weight below SEEN_W blends into) rises from 0 where it drops below a tenth to
    all of it `fade` cm in (a number, or per set an array per texel): the distance measured over the skin (texel points of all sets, in `vox` cm voxels, so across
    UV and set seams; box: the mesh's bounds, cm). Texels where they have less than a tenth are left as they are; region
    (per set, 0..1) scales the fade (0: unchanged); to_fill False: against the other photos only (they never give way to
    the fill: at least what tops them up to SEEN_W); hole (cm): gaps in them narrower than about this (a mole the
    photo's skin test leaves out) are not where they end"""
    share, wk_, wo_ = {}, {}, {}
    for n in points:
        wk = sum(samples[n][k][1] * samples[n][k][2] for k in ks)
        wo = sum(samples[n][j][1] * samples[n][j][2] for j in others)
        share[n], wk_[n], wo_[n] = wk / (wk + wo + SEEN_W), wk, wo
    ext = {n: share[n] < 0.1 for n in points}
    if hole:
        names = list(points)
        allP = np.concatenate([points[n] for n in names])
        frac = voxel_blur(allP, np.concatenate([ext[n] for n in names]).astype(np.float64), hole, box, vox=min(vox, hole / 2))
        ext = dict(zip(names, np.split(frac > 0.5, np.cumsum([len(points[n]) for n in names])[:-1])))
    reach = fade if np.isscalar(fade) else max(float(np.max(f_)) for f_ in fade.values())
    dist = skin_distance(points, ext, reach, box, vox)
    out = {k: {} for k in ks}
    for n in points:
        t = np.clip(dist[n] / (fade if np.isscalar(fade) else fade[n]), 0, 1)
        t = t * t * (3 - 2 * t)
        t = 1 - (1 - t) * region[n]
        floor = SEEN_W * t if to_fill else np.maximum(SEEN_W - wo_[n], 0)    # (no fill: tops the others up to it)
        cap = np.maximum(wo_[n] * t / np.maximum(1 - t, 1e-3), floor)
        scale = np.where(share[n] >= 0.1, np.minimum(1, cap / np.maximum(wk_[n], 1e-9)), 1)
        for k in ks:
            out[k][n] = samples[n][k][1] * scale
    return out


def pull_push(col, wgt):
    """fill texels with weight 0 from their neighbourhood (mip pyramid); col (h, w, 3), wgt (h, w) in 0..1"""
    levels = [(col * wgt[..., None], wgt)]
    while levels[-1][1].shape[0] > 4:
        c, w = levels[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        c = c[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, 3).sum((1, 3))
        w = w[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((c, w))
    c, w = levels[-1]
    filled = c / np.maximum(w, 1e-8)[..., None]
    for c, w in reversed(levels[:-1]):
        up = upsample2(filled, c.shape[:2])
        a = np.clip(w, 0, 1)[..., None]
        filled = (c / np.maximum(w, 1e-8)[..., None]) * a + up * (1 - a)
    return filled


# ------------------------------------------------------------------ detail for the fill
# what no photo sees (inner legs and arms, armpits, soles, the back of the skull) is filled with the surrounding
# colour (pull-push: smooth). Skin detail is put on it: the detail (colour / its local mean, DETAIL_RADIUS cm) of the
# nearest well-seen texels of the same UV island, mirrored back and forth within a DETAIL_BAND cm deep strip of the
# seen skin starting DETAIL_START cm from the boundary (right at it the photos see the skin edge-on: blurred), or
# nearer where the seen skin is narrower
DETAIL_RADIUS = 0.35
DETAIL_START = 3.0
DETAIL_BAND = 4.0
DETAIL_CLAMP = (0.7, 1.4)
THUMB_PLAIN = (0.3, 0.6)  # the free thumb's weight over which its filled texels get no mirrored detail: on its side
                          # facing the palm (no photo sees it) the detail mirrored from the nail and the creases
                          # round it came out as pale blotches


def uv_islands(m, set_index, tri_id):
    """per texel: its UV island (triangles of the set joined by shared UV edges); -1 outside"""
    ts = np.where(m["mat"] == set_index)[0]
    parent = {int(t): int(t) for t in ts}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    edges = {}
    for t in ts:
        vi = m["tris"][t]
        uv = np.round(m["uv"][t] * 1e5).astype(np.int64)
        for k in range(3):
            a, b = k, (k + 1) % 3
            key = tuple(sorted(((int(vi[a]), *uv[a]), (int(vi[b]), *uv[b]))))
            o = edges.setdefault(key, int(t))
            if o != t:
                ra, rb = find(o), find(int(t))
                if ra != rb:
                    parent[ra] = rb
    lab = np.full(len(m["tris"]), -1, np.int64)
    roots = {}
    for t in ts:
        lab[t] = roots.setdefault(find(int(t)), len(roots))
    out = np.full(tri_id.shape, -1, np.int64)
    ok = tri_id >= 0
    out[ok] = lab[tri_id[ok]]
    return out


def nearest_seed(seed, island):
    """jump flooding: per texel the nearest seed texel (row, col) of the same island (-1: none)"""
    H, W = seed.shape
    Y, X = np.mgrid[0:H, 0:W].astype(np.int32)
    sy = np.where(seed, Y, -1).astype(np.int32)
    sx = np.where(seed, X, -1).astype(np.int32)
    best = np.where(seed, 0, np.iinfo(np.int32).max).astype(np.int64)
    step = 1 << int(np.ceil(np.log2(max(H, W)))) - 1
    steps = []
    while step >= 1:
        steps.append(step)
        step //= 2
    for step in steps + [1]:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == 0 and dx == 0:
                    continue
                cy = np.full((H, W), -1, np.int32)
                cx = np.full((H, W), -1, np.int32)
                ys, yd = (slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0)))
                xs, xd = (slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0)))
                cy[yd, xd] = sy[ys, xs]
                cx[yd, xd] = sx[ys, xs]
                ok = cy >= 0
                same = np.zeros((H, W), bool)
                same[ok] = island[cy[ok], cx[ok]] == island[ok]
                d = (cy.astype(np.int64) - Y) ** 2 + (cx.astype(np.int64) - X) ** 2
                upd = same & (d < best)
                sy[upd], sx[upd], best[upd] = cy[upd], cx[upd], d[upd]
    return sy, sx


def fill_detail(col, w_t, island, density, exclude=None):
    """detail ratio (H, W, 3) for the texels weakly or not seen (1 elsewhere), see DETAIL_*; exclude: texels not to
    take detail from"""
    good = (w_t > 0.95) & (island >= 0)
    if exclude is not None:
        good &= ~exclude
    r = max(int(round(DETAIL_RADIUS * density / 2)), 1)
    wg = good.astype(np.float64)
    num = col * wg[..., None]
    den = wg
    for _ in range(2):
        num = np.stack([iu.box_blur(num[..., k], r) for k in range(3)], 2)
        den = iu.box_blur(den, r)
    low = num / np.maximum(den, 1e-6)[..., None]
    D = np.where(good[..., None], col / np.maximum(low, 1e-6), 1.0)
    D = np.clip(D, *DETAIL_CLAMP)
    sy, sx = nearest_seed(good, island)
    H, W = w_t.shape
    Y, X = np.mgrid[0:H, 0:W]
    need = (w_t < 0.95) & (island >= 0) & (sy >= 0)
    vy, vx = (sy - Y).astype(np.float64), (sx - X).astype(np.float64)        # towards the seen skin
    dist = np.hypot(vy, vx)
    band = DETAIL_BAND * density
    t = np.mod(dist, 2 * band)
    u = np.where(dist > 0, 1 / np.maximum(dist, 1e-6), 0)
    ok = np.zeros((H, W), bool)
    qy = qx = None
    for start in (DETAIL_START, DETAIL_START / 2, 0.0):                        # deeper first; nearer if not seen
        depth = start * density + np.where(t < band, t, 2 * band - t)          # bounces within the band
        py = np.clip(np.round(sy + vy * u * depth), 0, H - 1).astype(int)
        px = np.clip(np.round(sx + vx * u * depth), 0, W - 1).astype(int)
        hit = need & ~ok & good[py, px] & (island[py, px] == island)
        if qy is None:
            qy, qx = py.copy(), px.copy()
        qy[hit], qx[hit] = py[hit], px[hit]
        ok |= hit
    if DEBUG_SEEN:
        n0 = ((w_t < 0.95) & (island >= 0)).sum()
        print(f"   detail: unseen {n0}, with a seed {need.sum()}, with a source {ok.sum()}; band {band:.0f} px", flush=True)
    out = np.ones((H, W, 3))
    out[ok] = D[qy[ok], qx[ok]]
    a = np.clip((0.95 - w_t) / 0.45, 0, 1)[..., None]                          # fades in where the photos fade out
    return 1 + (out - 1) * a, ok.sum()


def vertex_fill(m, tb, cols, ws, iters=800):
    """per vertex: the weighted mean colour of the seen texels around it (texel -> its triangle's vertices by
    barycentric weight); vertices with too little photo weight get the mean of their neighbours (diffused over the
    skin triangles' edges, the seen ones fixed)"""
    nv = len(m["P"])
    acc = np.zeros((nv, 3))
    wv = np.zeros(nv)
    for name in tb:
        t, b = tb[name]
        vi = m["tris"][t]
        for k in range(3):
            wk = b[:, k] * ws[name]
            wv += np.bincount(vi[:, k], wk, nv)
            for c in range(3):
                acc[:, c] += np.bincount(vi[:, k], wk * cols[name][:, c], nv)
    known = wv > 3.0
    col = np.zeros((nv, 3))
    col[known] = acc[known] / wv[known, None]
    col[~known] = col[known].mean(0)
    tris = m["tris"][m["mat"] < len(SETS)]
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    a, b2 = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(a, minlength=nv).astype(np.float64)
    free = ~known & (deg > 0)
    for _ in range(iters):
        nb = np.stack([np.bincount(a, col[b2, c], nv) for c in range(3)], 1)
        col[free] = nb[free] / deg[free, None]
    print(f"   fill: {known.sum()} vertices with photo colour, {free.sum()} diffused", flush=True)
    return col


# ------------------------------------------------------------------ build
HEM_Z = (65.0, 100.0)     # cm: where the front photo's underwear hem is looked for (thighs to hips)
HEM_STEP = 0.025          # the hem: skin's saturation at least this much higher just below it than the fabric's above
HEM_BIN = 15.0            # deg around the thigh: each photo's hem height is measured per such sector
HEM_FADE = 8.0            # cm: the shift fades out over this above and below the hem (waistband, knees unmoved)
HEM_MAX = 4.0             # cm: the largest shift
HEM_LINE = 3.0            # cm above the saturation step: how far up the hem's dark edge is looked for
HEM_CLEAR = (2.0, 6.0)    # cm from the hem: a photo whose hem is not found there leaves out up to the first, fades in
                          # by the second
WAIST_Z = (92.0, 110.0)   # cm: where the waistband's upper edge is looked for
WAIST_FADE = 6.0          # cm: a photo's waistband shift fades out over this above and below it
HEM_ARC = 15.0            # deg: the inner thigh's synthesized hem (hem_fill) fades into the fill over this beyond its ends
HEM_SPAN = (-3.5, 4.0)    # cm from the hem: the synthesized hem's extent below / above it (fading out over HEM_EDGE)
HEM_EDGE = 2.0
HEM_TEX = (8.0, 30.0, -12.0)  # the inner thighs' texture (hem_fill): mirrored in from the photos past where their hem
                          # ends (skipping the first deg, then over this many), from this far below the hem (cm) up
HEM_DETAIL = -2.0         # cm from the hem: the fill's skin detail left out above this, fading back in over HEM_EDGE
                          # below it; and none of it taken from the photos' hem (from HEM_SPAN, all round the thigh)


def hem_heights(v, P, N, arm, th, z0):
    """one photo's hem height per HEM_BIN sector around the thigh (nan where it does not see the hem clearly), from
    the texels the photo sees well: where the skin-coloured fabric (less saturated) gives way to skin going down -
    the steepest saturation step within HEM_MAX + 2 cm of z0 - and then the hem's dark edge, the darkest line
    (brightness high-passed over 2 cm) from 1 cm below that step to HEM_LINE cm above it (in some photos the step
    is gradual and the line sits up to ~2 cm higher: the line is what shows)"""
    c, w, _ = v.sample(P, N, tol=1.0, arm=arm)
    sat = (c[:, 0] - c[:, 2]) / np.maximum(c[:, 0], 1e-4)
    lum = c @ np.array([0.3, 0.59, 0.11])
    zs = np.arange(z0 - HEM_MAX - 2 - HEM_LINE, z0 + HEM_MAX + 2 + HEM_LINE + 1e-6, 0.25)
    edges = np.arange(-180.0, 180.0, HEM_BIN)
    out = np.full(len(edges), np.nan)
    for i, t0 in enumerate(edges):
        b = (w > 0.2) & (th >= t0) & (th < t0 + HEM_BIN)
        ps, pl = np.full(len(zs), np.nan), np.full(len(zs), np.nan)
        for j, z in enumerate(zs):
            bz = b & (np.abs(P[:, 2] - z) < 0.25)
            if bz.sum() > 8:
                ps[j], pl[j] = np.median(sat[bz]), np.median(lum[bz])
        st = np.full(len(zs), np.nan)
        st[8:-8] = ps[:-16] - ps[16:]                          # 2 cm below minus 2 cm above
        near = np.abs(zs - z0) <= HEM_MAX + 2
        st[~near] = np.nan
        if np.isfinite(st).sum() < 16 or np.nanmax(st) < HEM_STEP:
            continue
        zstep = zs[int(np.nanargmax(st))]
        fill = np.where(np.isfinite(pl), pl, np.nanmean(pl))
        hp = pl / np.convolve(fill, np.ones(9) / 9, "same") - 1      # darker than the 2 cm around it
        cand = np.isfinite(hp) & (zs >= zstep - 1.0) & (zs <= zstep + HEM_LINE)
        cand[:4] = cand[-4:] = False
        if cand.any():
            out[i] = zs[cand][int(np.argmin(hp[cand]))]
    ok = np.isfinite(out)
    if ok.sum():                                              # outliers (creases, the inner thigh's shading)
        out[ok & (np.abs(out - np.nanmedian(out)) > 2.5)] = np.nan
    return edges + HEM_BIN / 2, out


def hem_line(v, z0, edge=True):
    """the hem across the photo's columns (both legs, world x): it is not level, it rises from the inner to the
    outer thigh (male, front and back photos alike: ~1.7 cm). edge: its dark edge (clean in the front photo), else
    where the fabric gives way to skin (the back photo's dark lines are the band's upper edge and the buttock fold)
    -> (p, q, x0, x1): z = p + q |x| (robust line fit), x0 / x1 the inner / outer edge of the thigh in the photo, or
    None"""
    zs = np.arange(z0 - HEM_MAX - 2, z0 + HEM_MAX + 2 + 1e-6, 0.1)
    H, W = v.sil.shape
    X, Z = [], []
    for x in np.arange(1.0, 30.0, 0.5):
        for sgn in (1, -1):
            Q = np.stack([np.full_like(zs, sgn * x), np.zeros_like(zs), zs], 1)
            c, r = v.to_px(Q)
            ci, ri = np.round(c).astype(int), np.round(r).astype(int)
            if ci.min() < 1 or ci.max() >= W - 1 or ri.min() < 0 or ri.max() >= H:
                continue
            if not (v.sil[ri, ci - 1].all() and v.sil[ri, ci].all() and v.sil[ri, ci + 1].all()):
                continue
            col = (v.img[ri, ci - 1] + v.img[ri, ci] + v.img[ri, ci + 1]) / 3
            sat = (col[:, 0] - col[:, 2]) / np.maximum(col[:, 0], 1e-4)
            sat = np.convolve(sat, np.ones(3) / 3, "same")
            lum = col @ np.array([0.3, 0.59, 0.11])
            st = sat[:-10] - sat[10:]                          # 1 cm below minus 1 cm above
            i = int(np.argmax(st[5:-5])) + 5
            zst = zs[i + 5]
            hp = lum - np.convolve(lum, np.ones(21) / 21, "same")
            k = (zs >= zst - 0.5) & (zs <= zst + HEM_LINE)
            k[:10] = k[-10:] = False
            if st[i] < HEM_STEP or not k.any():
                continue
            X.append(x)
            Z.append(zs[np.where(k)[0][np.argmin(hp[k])]] if edge else zst)
    X, Z = np.array(X), np.array(Z)
    ok = np.ones(len(X), bool)
    for _ in range(3):
        if ok.sum() < 10:
            return None
        q, p = np.polyfit(X[ok], Z[ok], 1)
        ok = np.abs(Z - (p + q * X)) < 0.6
    print(f"   hem line ({v.name} photo, {'dark edge' if edge else 'saturation step'}): z {p:.2f} + {q:.3f} |x| from {ok.sum()} of {len(X)} columns, x "
          f"{X[ok].min():.1f}..{X[ok].max():.1f} cm", flush=True)
    return p, q, X[ok].min(), X[ok].max()


def register_hem(m, views):
    """the full-body photos are separate shoots: the underwear's leg hem sits at a different height in each, and
    not by the same amount all round the thigh (male: the T-pose side photo's ~3 cm above the front's, the back's
    1-2 cm), so where they blend (the outer thigh, the back) it shows twice. The front photo's hem is the target:
    not level, it rises from the inner thigh to the outer (as in the back photo): a line in |x| fitted across its
    columns (hem_line), round the thigh a + b cos(angle) (smooth, level at the inner and the outer side), and the
    front photo stays as it is. The back photo is shifted by the difference of its own such line to the front's
    (both where the fabric meets the skin: smooth round the thigh, not a wavy hem from sector-by-sector noise);
    the others' hems are measured per sector around the thigh and the photo shifted in height there to put them
    on the target (interpolated round the thigh between the sectors it sees, fading out HEM_FADE cm above and
    below). A photo whose hem is not found anywhere (the side photo: the hand
    hides the outer thigh) is left out within HEM_CLEAR of it. No clear horizontal hem (the female's briefs:
    diagonal leg openings) -> nothing changes
    -> names of the changed views, (P -> hem z, thigh axis x, y, thigh radius) or None"""
    byname = {v.name: v for v in views}
    if "front" not in byname:
        return set(), None
    tri_id, bary = rasterize_uv(m, SETS.index("Body"), 1024)
    _, P, N, arm = texel_points(m, tri_id, bary)
    keep = ~arm & (P[:, 2] > HEM_Z[0] - HEM_MAX - 3) & (P[:, 2] < HEM_Z[1] + HEM_MAX + 3)
    P, N, arm = P[keep], N[keep], arm[keep]
    # the front photo's hem: the steepest drop of saturation going up, on the front of the thighs
    c, w, _ = byname["front"].sample(P, N, tol=1.0, arm=arm)
    sat = (c[:, 0] - c[:, 2]) / np.maximum(c[:, 0], 1e-4)
    thigh = (w > 0.3) & (-N[:, 1] > 0.8) & (np.abs(P[:, 0]) > 3)
    zs = np.arange(HEM_Z[0], HEM_Z[1], 0.5)
    prof = np.array([np.median(sat[thigh & (np.abs(P[:, 2] - z) < 0.75)])
                     if (thigh & (np.abs(P[:, 2] - z) < 0.75)).sum() > 50 else np.nan for z in zs])
    step = prof[:-4] - prof[4:]                                # 2 cm below minus 2 cm above
    if not np.isfinite(step).any() or np.nanmax(step) < HEM_STEP:
        print(f"   hem registration: no clear hem in the front photo (step "
              f"{np.nanmax(step) if np.isfinite(step).any() else 0:.3f})", flush=True)
        return set(), None
    hem = float(zs[int(np.nanargmax(step)) + 2])
    # the thigh's axis at the hem (the legs mirror each other): angle 0 outwards, -90 to the front, 90 to the back
    V = m["P"]
    ring = V[(np.abs(V[:, 2] - (hem - 4)) < 1) & (V[:, 0] > 1) & (m["arm"] < 0.5)]
    cx, cy = (ring[:, 0].min() + ring[:, 0].max()) / 2, (ring[:, 1].min() + ring[:, 1].max()) / 2
    radius = float(np.hypot(ring[:, 0] - cx, ring[:, 1] - cy).max())
    angle = lambda Q: np.degrees(np.arctan2(Q[:, 1] - cy, np.abs(Q[:, 0]) - cx))
    th = angle(P)
    print(f"   hem registration: front photo's hem at z {hem:.1f} cm (saturation step {np.nanmax(step):.3f}), "
          f"thigh axis x {cx:.1f} y {cy:.1f}", flush=True)
    heights = {}
    for v in views:
        if v.weight == 1:
            heights[v.name] = hem_heights(v, P, N, arm, th, hem)
            centres, h = heights[v.name]
            ok = np.isfinite(h)
            print(f"   hem {v.name}: " + " ".join(f"{a:+.0f}:{z:.1f}" for a, z in zip(centres[ok], h[ok])), flush=True)
    if not np.isfinite(heights["front"][1]).any():
        print("   hem registration: the front photo's hem edge not found, nothing changed", flush=True)
        return set(), None
    line = hem_line(byname["front"], float(np.nanmedian(heights["front"][1])))
    if line is None:
        print("   hem registration: the front photo's hem line not found, nothing changed", flush=True)
        return set(), None
    p, q, lo, hi = line
    xm, xr = (lo + hi) / 2, (hi - lo) / 2
    X = lambda Q: xm + xr * np.cos(np.radians(angle(Q)))       # |x| in the photos, smooth round the thigh

    def hem_z(Q):                                              # the target hem's height at points Q
        return p + q * X(Q)
    steps = {n: hem_line(byname[n], float(np.nanmedian(heights[n][1])) if np.isfinite(heights[n][1]).any()
                         else hem, edge=False) for n in ("front", "back") if n in byname}
    hz = hem_z(P)
    edges = centres - HEM_BIN / 2
    tc = np.array([np.median(hz[(th >= t0) & (th < t0 + HEM_BIN)]) if ((th >= t0) & (th < t0 + HEM_BIN)).any()
                   else p + q * xm for t0 in edges])               # per sector
    print(f"   hem registration: all hems to z {p + q * lo:.2f} (inner thigh) .. {p + q * hi:.2f} cm (outer)", flush=True)
    done = set()
    for v in views:
        if v.name not in heights or v.name == "front":
            continue
        if v.name == "back" and steps.get("front") is not None and steps.get("back") is not None:
            (pf, qf, _, _), (pb, qb, _, _) = steps["front"], steps["back"]
            old = v.to_px

            def to_px(Q, old=old, dp=pb - pf, dq=qb - qf):
                Q = Q.copy()
                Q[:, 2] += (np.clip(dp + dq * X(Q), -HEM_MAX, HEM_MAX)
                            * np.clip(1 - np.abs(Q[:, 2] - hem_z(Q)) / HEM_FADE, 0, 1))
                return old(Q)
            v.to_px = to_px
            done.add(v.name)
            print(f"   hem back: shifted by {pb - pf + (qb - qf) * lo:+.2f} (inner) .. {pb - pf + (qb - qf) * hi:+.2f} cm"
                  f" (outer)", flush=True)
            continue
        centres, h = heights[v.name]
        ok = np.isfinite(h)
        if ok.sum() < 2:                                       # not registered: kept away from the hem
            v.hem_clear = hem_z
            done.add(v.name)
            continue
        d = np.interp(centres, centres[ok], h[ok] - tc[ok], period=360)
        d = np.clip((np.roll(d, 1) + 2 * d + np.roll(d, -1)) / 4, -HEM_MAX, HEM_MAX)
        if np.abs(d).max() < 0.25:
            continue
        old = v.to_px

        def to_px(Q, old=old, d=d, centres=centres):
            Q = Q.copy()
            Q[:, 2] += (np.interp(angle(Q), centres, d, period=360)
                        * np.clip(1 - np.abs(Q[:, 2] - hem_z(Q)) / HEM_FADE, 0, 1))
            return old(Q)
        v.to_px = to_px
        done.add(v.name)
    return done, (hem_z, cx, cy, radius)


def waist_line(v, side=False):
    """the waistband's upper edge across the photo's columns (where skin gives way to the less saturated fabric
    going down): it dips towards the middle (male front photo: ~2.3 cm lower than at the sides; the back photo's is
    nearly level). side: a side photo, whose columns are world y (front to back) -> (coefficients of z in |x| (in y
    for a side photo; robust quadratic fit), the body's edge in the photo (|x|), or (y0, y1)), or None"""
    zs = np.arange(WAIST_Z[0], WAIST_Z[1] + 1e-6, 0.1)
    H, W = v.sil.shape
    X, Z = [], []
    for x in np.arange(-30.0, 30.01, 0.5):
        Q = np.stack([np.zeros_like(zs), np.full_like(zs, x), zs] if side else
                     [np.full_like(zs, x), np.zeros_like(zs), zs], 1)
        c, r = v.to_px(Q)
        ci, ri = np.round(c).astype(int), np.round(r).astype(int)
        if ci.min() < 1 or ci.max() >= W - 1 or ri.min() < 0 or ri.max() >= H:
            continue
        if not (v.sil[ri, ci - 1].all() and v.sil[ri, ci].all() and v.sil[ri, ci + 1].all()):
            continue
        col = (v.img[ri, ci - 1] + v.img[ri, ci] + v.img[ri, ci + 1]) / 3
        sat = np.convolve((col[:, 0] - col[:, 2]) / np.maximum(col[:, 0], 1e-4), np.ones(3) / 3, "same")
        st = sat[10:] - sat[:-10]                              # 1 cm above minus 1 cm below
        i = int(np.argmax(st[5:-5])) + 5
        if st[i] >= HEM_STEP:
            X.append(x if side else abs(x))
            Z.append(zs[i + 5])
    X, Z = np.array(X), np.array(Z)
    ok = np.ones(len(X), bool)
    for _ in range(4):
        if ok.sum() < 10:
            return None
        k = np.polyfit(X[ok], Z[ok], 2)
        ok = np.abs(Z - np.polyval(k, X)) < 0.8
    if side:
        y0, y1 = X[ok].min(), X[ok].max()
        print(f"   waistband ({v.name} photo): z {np.polyval(k, y0):.2f} (front, y {y0:.1f}) .. {np.polyval(k, y1):.2f} cm "
              f"(back, y {y1:.1f}) from {ok.sum()} of {len(X)} columns", flush=True)
        return k, (y0, y1)
    x1 = X[ok].max()
    print(f"   waistband ({v.name} photo): z {np.polyval(k, 0):.2f} (middle) .. {np.polyval(k, x1):.2f} cm (|x| {x1:.1f}) "
          f"from {ok.sum()} of {len(X)} columns", flush=True)
    return k, x1


def register_waist(m, views):
    """the waistband's upper edge, like the leg hem (register_hem): the T-pose side photo (a separate shoot) has
    it ~3 cm higher at the side than the front and back photos, so the band bulged up over the hip. The target is
    the front photo's band on the front half and the back photo's on the back half (waist_line; they agree at the
    sides within ~1 cm), blended across the side; those two stay as they are. A side photo's own band, fitted
    across its columns, is shifted onto the target (smooth: no sector-by-sector measuring, which jumped between
    the band's edges and folds), fading out WAIST_FADE cm above and below
    -> names of the changed views"""
    byname = {v.name: v for v in views}
    if "front" not in byname or "back" not in byname:
        return set()
    lf, lb = waist_line(byname["front"]), waist_line(byname["back"])
    if lf is None or lb is None:
        print("   waistband: not found in the front / back photo, nothing changed", flush=True)
        return set()
    V = m["P"]
    ring = V[(np.abs(V[:, 2] - (lf[0][-1] + lb[0][-1]) / 2) < 1) & (m["arm"] < 0.5)]
    cy = (ring[:, 1].min() + ring[:, 1].max()) / 2
    angle = lambda Q: np.degrees(np.arctan2(Q[:, 1] - cy, np.abs(Q[:, 0])))   # -90 front, 0 side, 90 back

    def waist_z(Q):
        x = np.abs(Q[:, 0])
        zf = np.polyval(lf[0], np.minimum(x, lf[1]))
        zb = np.polyval(lb[0], np.minimum(x, lb[1]))
        wb = np.clip((angle(Q) + 30) / 60, 0, 1)
        return zf * (1 - wb) + zb * wb
    done = set()
    for v in views:
        if v.weight != 1 or v.name in ("front", "back") or getattr(v, "sil", None) is None:
            continue
        ls = waist_line(v, side=True)
        if ls is None:
            continue
        k, (y0, y1) = ls
        old = v.to_px

        def to_px(Q, old=old, k=k, y0=y0, y1=y1):
            Q = Q.copy()
            t = waist_z(Q)
            Q[:, 2] += (np.clip(np.polyval(k, np.clip(Q[:, 1], y0, y1)) - t, -HEM_MAX, HEM_MAX)
                        * np.clip(1 - np.abs(Q[:, 2] - t) / WAIST_FADE, 0, 1))
            return old(Q)
        v.to_px = to_px
        done.add(v.name)
    return done


HIP_Z = (81.0, 98.0)      # cm: the briefs' band (waistband and leg openings at the side) where the side photos are
HIP_FADE = 5.0            # matched round the hip to the front / back ones; the turn fades out over this above / below
HIP_TURN = 12.0           # deg: the largest turn searched
HIP_CORR = 0.4            # a sector's match counts from this correlation
HIP_SEAM_W = (6.0, 3.0)   # deg: the waistband's upper edge passes from one photo to the next over +- this (front
                          # seam, back seam; less where both photos see it over less): the front photo's lit edge
                          # stopped dead over a narrow one
HIP_SEAM_BAND = (1.5, 1.0)  # cm: within this of the edge (fading out over the second; clear of the leg opening)
HIP_SEAM_LIFT = (25.0, 20.0)  # deg: the T-pose side photo's edge moved onto the front / back photo's at the seam,
                          # fading out over this towards the side
HIP_SEAM_FRONT = (-38.0, -26.0)  # deg: the front seam is looked for here (further front the front photo, seeing the
                          # hip edge-on, lets the edge climb too fast), the back seam here
HIP_SEAM_BACK = (15.0, 40.0)
HIP_SEAM_NEAR = 1.0       # cm: the reference photo's edge line is looked for up to this far above the side photo's
                          # (the front photo's lit band edge has a dark line below it too)
SEAMS = {}                # side (+1 / -1) -> (cy, edge z fit in angle, front seam, back seam)
HIP_DROP = (78.0, 100.0, 3.0)  # cm: the briefs, where the side photo gives way to the T-pose one (fading over the
                          # third; hip_seams)


def register_hips(m, views):
    """the briefs (no horizontal leg hem to register, register_hem): the side photos are separate shoots whose
    briefs sit a few degrees round the hip from where the front and back photos put them (the T-pose side photo's
    ~5 deg forward of the back photo's, ~3 deg behind the front photo's), so where they blend the waistband and the
    leg openings doubled and broke off at the sides. Per hip (the mirrored side photos meet the front and back
    photos' other half there), each side photo's texels are laid out round the hip axis (angle x height),
    high-passed along the height, and matched per 10 deg sector to the front photo's (only where it still sees the
    side well, -60..-45 deg) and the back photo's where both see the band (turn round the axis, a little height
    play); the medians of the sectors that match (the front's and the back's) set the turn, interpolated by angle
    between them and fading out HIP_FADE cm above and below the band. Skin outside the torso's outline at that
    angle (the hanging hand of the side photo) is not turned.
    Then the waistband's upper edge (its dark line), which still faded from one photo's into the other's over the
    wide blends (the photos draw it differently: the front photo's lit band edge, the side photo's crease above it;
    the front photo, seeing the hip edge-on, lets it climb too fast): the T-pose side photo's edge line is followed
    round the hip from the side; the seams with the front and back photos go where their own edge line (the
    highest clear dark line from 0.3 cm below the side photo's to HIP_SEAM_NEAR above) is clearest, within
    HIP_SEAM_FRONT / HIP_SEAM_BACK; the side photo is moved in height near its edge onto theirs there, fading out
    over HIP_SEAM_LIFT towards the side (SEAMS: the photos then pass the band over at the seams, hip_seams)
    -> names of the changed views"""
    byname = {v.name: v for v in views}
    movers = [n for n in ("side_t", "side") if n in byname]
    SEAMS.clear()
    if "front" not in byname or "back" not in byname or not movers:
        return set()
    V = m["P"]
    mid = (m["arm"] < 0.5) & (np.abs(V[:, 2] - sum(HIP_Z) / 2) < 1)
    cy = (V[mid, 1].min() + V[mid, 1].max()) / 2
    tri_id, bary = rasterize_uv(m, SETS.index("Body"), 2048)
    _, P0, N0, arm0 = texel_points(m, tri_id, bary)
    TH = np.arange(-100.0, 100.01, 0.5)
    Z = np.arange(HIP_Z[0] - 10, HIP_Z[1] + 8, 0.1)
    ri = np.where((Z >= HIP_Z[0]) & (Z < HIP_Z[1]))[0]
    nt = int(round(HIP_TURN / 0.5))
    tbins = np.arange(-180.0, 181.0, 5.0)
    sides = {}
    for side in (1, -1):
        torso = ((m["arm"] < 0.5) & (V[:, 0] * side > 0) & (V[:, 2] > HIP_Z[0] - HIP_FADE)
                 & (V[:, 2] < HIP_Z[1] + HIP_FADE))
        tv = np.degrees(np.arctan2(V[torso, 1] - cy, np.abs(V[torso, 0])))
        rv = np.hypot(V[torso, 0], V[torso, 1] - cy)
        rmax = np.array([rv[np.abs(tv - t) < 5].max() if (np.abs(tv - t) < 5).any() else 0 for t in tbins])
        k = ~arm0 & (P0[:, 0] * side > 0) & (P0[:, 2] > Z[0]) & (P0[:, 2] < Z[-1])
        ti = np.clip(np.round((np.degrees(np.arctan2(P0[k, 1] - cy, np.abs(P0[k, 0]))) - TH[0]) / 0.5).astype(int),
                     0, len(TH) - 1)
        zi = np.clip(np.round((P0[k, 2] - Z[0]) / 0.1).astype(int), 0, len(Z) - 1)
        sides[side] = (rmax, P0[k], N0[k], arm0[k], ti, zi)

    def unwrap(v, side):               # luminance high-passed along the height (3 cm), and the photo's weight (the
        _, P, N, arm, ti, zi = sides[side]       # whole silhouette: the briefs are what is matched)
        valid = v.valid
        v.valid = v.sil.astype(np.float32)
        c, w, _ = v.sample(P, N, tol=1.0, arm=arm)
        v.valid = valid
        g = w > 0.05
        acc, cnt, ws = np.zeros((len(Z), len(TH))), np.zeros((len(Z), len(TH))), np.zeros((len(Z), len(TH)))
        np.add.at(acc, (zi[g], ti[g]), c[g].mean(1))
        np.add.at(cnt, (zi[g], ti[g]), 1)
        np.add.at(ws, (zi[g], ti[g]), w[g])
        out = np.full(acc.shape, np.nan)
        for j in range(len(TH)):
            ok = cnt[:, j] > 0
            if ok.sum() < 50:
                continue
            col = np.interp(np.arange(len(Z)), np.where(ok)[0], acc[ok, j] / cnt[ok, j])
            b = np.convolve(np.pad(col, 15, mode="edge"), np.ones(31) / 31, "valid")
            sm = np.convolve(np.pad(col, 2, mode="edge"), np.ones(5) / 5, "valid")
            out[:, j] = np.where(ok, sm / b - 1, np.nan)
        return out, ws / np.maximum(cnt, 1)
    turns = {n: {} for n in movers}    # per side: (torso radius by angle, angles, turns)
    for side in (1, -1):
        ref = {n: unwrap(byname[n], side) for n in ("front", "back")}
        for name in movers:
            M, Wm = unwrap(byname[name], side)
            ends = []
            for rn, sectors in (("front", range(-60, -44, 5)), ("back", range(15, 51, 5))):
                R, Wr = ref[rn]
                found = []
                for t0 in sectors:
                    cs = np.where((TH >= t0 - 5) & (TH < t0 + 5))[0]
                    best = None
                    for dt in range(-nt, nt + 1):
                        if cs[0] + dt < 0 or cs[-1] + dt >= len(TH):
                            continue
                        for dz in (-10, -5, 0, 5, 10):
                            a, b = R[np.ix_(ri, cs)], M[np.ix_(ri + dz, cs + dt)]
                            ok = (~np.isnan(a) & ~np.isnan(b) & (Wr[np.ix_(ri, cs)] > 0.05)
                                  & (Wm[np.ix_(ri + dz, cs + dt)] > 0.05))
                            if ok.sum() < 800:
                                continue
                            c = np.corrcoef(a[ok], b[ok])[0, 1]
                            if best is None or c > best[0]:
                                best = (c, dt * 0.5)
                    if best is not None and best[0] > HIP_CORR and abs(best[1]) < HIP_TURN - 1:
                        found.append((t0, best[1]))
                if len(found) >= 2:
                    f = np.array(found)
                    ends.append((float(np.median(f[:, 0])), float(np.median(f[:, 1]))))
                    print(f"   hips {name} -> {rn} ({'left' if side > 0 else 'right'}): turn {ends[-1][1]:+.1f} deg "
                          f"at {ends[-1][0]:+.0f} deg (" + " ".join(f"{t:+.0f}:{d:+.1f}" for t, d in found) + ")",
                          flush=True)
            if ends:
                turns[name][side] = [sides[side][0], [e[0] for e in ends], [e[1] for e in ends], None]

    def make_turn(tr):
        def turn(Q):
            Q = Q.copy()
            for side, (rmax, ta, da, lift) in tr.items():
                s = Q[:, 0] * side > 0
                x, y = np.abs(Q[s, 0]), Q[s, 1] - cy
                t = np.degrees(np.arctan2(y, x))
                r = np.hypot(x, y)
                fade = np.clip(1 + np.minimum(Q[s, 2] - HIP_Z[0], HIP_Z[1] - Q[s, 2]) / HIP_FADE, 0, 1)
                fade = fade * np.clip(np.interp(t, tbins, rmax) + 1.5 - r, 0, 1)      # not the hanging hand
                if lift is not None:          # the waistband's edge onto the front / back photos' at the seams
                    zw, la, ld = lift
                    near = np.clip(1 + (HIP_SEAM_BAND[0] + 1 - np.abs(Q[s, 2] - np.polyval(zw, t)))
                                   / (HIP_SEAM_BAND[1] + 1), 0, 1)
                    Q[s, 2] = Q[s, 2] - np.interp(t, la, ld) * near * fade
                Q[s, 1] = cy + r * np.sin(np.radians(t + np.interp(t, ta, da) * fade))
            return Q
        return turn
    done = set()
    for name in movers:
        if turns[name]:
            byname[name].turn = make_turn(turns[name])
            done.add(name)
    # the waistband's upper edge: the T-pose side photo's (turned), fitted round the hip; the front / back photos'
    # heights at the seams
    if "side_t" not in turns or not turns["side_t"]:
        return done
    for side in (1, -1):
        if side not in turns["side_t"]:
            continue
        uw = {n: unwrap(byname[n], side) for n in ("side_t", "front", "back")}
        H = {n: u[0] for n, u in uw.items()}
        W = {n: u[1] for n, u in uw.items()}

        def trace(n, t0, zr, t1):      # the edge's dark line followed round the hip from where the photo sees it
            out, z, miss = {}, None, 0  # best (t -> z), +- 0.35 cm per 0.5 deg step (bridging up to 8 deg where
            step = 0.5 if t1 > t0 else -0.5    # it is faint), until the photo no longer sees it
            for t in np.arange(t0, t1 + step / 2, step):
                j = np.where(np.abs(TH - t) <= 1.0)[0]
                c = np.nanmean(H[n][:, j], 1)
                w = np.nan_to_num(np.nanmean(W[n][:, j], 1))
                r = ((Z >= zr[0]) & (Z <= zr[1])) if z is None else (np.abs(Z - z) <= 0.35 + 0.05 * miss)
                r &= ~np.isnan(c) & (w > 0.02)
                if r.sum() < 3:
                    break
                i = np.where(r)[0][np.argmin(c[r])]
                if c[i] > -0.006:
                    miss += 1
                    if miss > 16 or z is None:
                        break
                    continue
                miss = 0
                z = float(Z[i])
                out[round(float(t), 1)] = z
            return out
        st = {**trace("side_t", 0.0, (90.8, 94.0), -60.0), **trace("side_t", 0.0, (90.8, 94.0), 60.0)}
        if len(st) < 20:
            continue
        ts = np.array(sorted(st))
        zt = np.array([st[t] for t in ts])

        def seam(n, t0, t1):           # where the reference photo's own edge line is clearest: the highest
            best = None                # clear dark line (only skin above the band) from 0.3 cm below the side
            for t in np.arange(t0, t1 + 0.1, 1.0):     # photo's to HIP_SEAM_NEAR above, both photos seeing the

                t = round(float(t), 1)
                if t not in st:
                    continue
                cov = np.ix_(np.abs(Z - st[t]) <= 1.0, np.abs(TH - t) <= 3.0)    # edge round it -> (angle, offset)
                if min((np.nan_to_num(W[u][cov]) > 0.02).mean() for u in (n, "side_t")) < 0.95:
                    continue
                j = np.where(np.abs(TH - t) <= 1.5)[0]
                c = np.nanmean(H[n][:, j], 1)
                w = np.nan_to_num(np.nanmean(W[n][:, j], 1))
                r = np.where((Z >= st[t] - 0.3) & (Z <= st[t] + HIP_SEAM_NEAR) & ~np.isnan(c) & (w > 0.05))[0]
                if len(r) < 5:
                    continue
                mins = [i for i in r[1:-1] if c[i] <= c[i - 1] and c[i] <= c[i + 1] and c[i] < -0.02]
                if not mins:
                    continue
                i = max(mins)                          # the highest
                if best is None or c[i] < best[0]:
                    best = (float(c[i]), t, float(Z[i]) - st[t])
            return None if best is None else best[1:]
        sf, sb = seam("front", *HIP_SEAM_FRONT), seam("back", *HIP_SEAM_BACK)
        if sf is None or sb is None:
            continue
        (tf, df), (tb, db) = sf, sb
        df, db = float(np.clip(df, -2.0, 2.0)), float(np.clip(db, -2.0, 2.0))
        la = [tf, tf + HIP_SEAM_LIFT[0], tb - HIP_SEAM_LIFT[1], tb]
        ld = [df, 0.0, 0.0, db]
        if la[1] > la[2]:
            la[1] = la[2] = (tf + tb) / 2
        zl = zt + np.interp(ts, la, ld)                    # the edge where it ends up
        zw = np.polyfit(ts, zl, 3)
        turns["side_t"][side][3] = (zw, la, ld)
        SEAMS[side] = (cy, zw, tf, tb)
        print(f"   hips waistband ({'left' if side > 0 else 'right'}): edge z {np.polyval(zw, tf):.1f} .. "
              f"{np.polyval(zw, 0):.1f} .. {np.polyval(zw, tb):.1f} cm; seams at {tf:+.1f} / {tb:+.1f} deg, the side "
              f"photo's edge moved {df:+.1f} / {db:+.1f} cm there", flush=True)
    byname["side_t"].turn = make_turn(turns["side_t"])
    return done


def hip_seams(P, arm, views, samples):
    """the waistband's upper edge (register_hips): within HIP_SEAM_BAND of it the front photo, the T-pose side
    photo and the back photo each take it over a narrow angle (the seams +- HIP_SEAM_W), not the wide blends that
    faded one photo's line into the other's; the side photo (its hanging arm's outline) left out there. Each
    photo's share there follows the seam's ramp whatever its facing, and the seams fit where both photos they join
    see the edge (the front photo's lit edge, outweighed or cut off by the T-pose photo's view starting, stopped
    dead). And over
    the briefs (HIP_DROP) the side photo gives way to the T-pose one where that sees them: its fabric, lit a little
    differently, left a vertical brightness step on the back of the hip where it blended in (the skin matches)
    -> samples"""
    if not SEAMS:
        return samples
    names = [v.name for v in views]
    if not {"front", "back", "side_t"} <= set(names):
        return samples
    band, t, tf, tb = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
    for side, (cy, zw, f, b) in SEAMS.items():
        s = (P[:, 0] * side > 0) & ~arm
        t[s] = np.degrees(np.arctan2(P[s, 1] - cy, np.abs(P[s, 0])))
        tf[s], tb[s] = f, b
        band[s] = np.clip(1 + (HIP_SEAM_BAND[0] - np.abs(P[s, 2] - np.polyval(zw, t[s]))) / HIP_SEAM_BAND[1], 0, 1)
        band[s] *= np.clip((t[s] - f + 25) / 10, 0, 1) * np.clip((b + 25 - t[s]) / 10, 0, 1)
    sm = lambda x: x * x * (3 - 2 * x)
    wf, wb = HIP_SEAM_W
    # each seam fits where both photos it joins see the band: the front / back photo's lit edge stopped dead where the
    # T-pose side photo's view of the band began (on the right hip a few degrees past the measured seam) or would stop
    # where its own ends; narrower where the room is short
    wts = {n: samples[names.index(n)][1] for n in ("front", "back", "side_t")}
    WF, WB = np.full(len(P), float(wf)), np.full(len(P), float(wb))

    def reach(sel, w, rng):                    # the last angle along rng where w sees the band
        last = rng[0] - (rng[1] - rng[0])
        for a in rng:
            k = sel & (np.abs(t - a) < 0.5)
            if k.sum() > 10 and (w[k] > 0.02).mean() < 0.95:
                break
            last = a
        return last
    for side in SEAMS:
        hs = P[:, 0] * side > 0
        s = hs & ~arm & (band > 0.5)
        f0, b0 = tf[s][0], tb[s][0]
        res = []
        for n, s0, w0, d in (("front", f0, wf, 1), ("back", b0, wb, -1)):
            hi = reach(s, wts[n], np.arange(s0 - 15 * d, s0 + 25.1 * d, d))      # the front / back photo, sideways
            lo = reach(s, wts["side_t"], np.arange(s0 + 25 * d, s0 - 15.1 * d, -d)) # the side photo, away from the side
            lo, hi = (lo + d, hi - d)
            if (hi - lo) * d >= 2 * w0:
                c, w1 = (np.clip(s0, lo + w0, hi - w0) if d > 0 else np.clip(s0, hi + w0, lo - w0)), w0
            else:
                c, w1 = (lo + hi) / 2, max(abs(hi - lo) / 2, 1.0)
            res.append((c, w1, lo, hi))
        (f1, w_f, lf, hf), (b1, w_b, lb, hb) = res
        tf[hs], tb[hs], WF[hs], WB[hs] = f1, b1, w_f, w_b
        print(f"   hip seams ({'left' if side > 0 else 'right'}): both photos see the band over {lf:+.0f} .. {hf:+.0f}"
              f" / {hb:+.0f} .. {lb:+.0f} deg; seams at {f1:+.1f} +- {w_f:.1f} / {b1:+.1f} +- {w_b:.1f}", flush=True)
    keep = {"front": sm(np.clip((tf + WF - t) / (2 * WF), 0, 1)),
            "back": sm(np.clip((t - tb + WB) / (2 * WB), 0, 1))}
    keep["side_t"] = (1 - keep["front"]) * (1 - keep["back"])
    keep["side"] = np.zeros(len(P))
    z0, z1, fz = HIP_DROP
    drop = (np.clip(1 + np.minimum(P[:, 2] - z0, z1 - P[:, 2]) / fz, 0, 1) * ~arm
            * np.clip(samples[names.index("side_t")][1] / 0.15, 0, 1))
    # within the band each photo's share is its keep (where it sees the texel), whatever its facing: weighted by
    # facing, the photo seen obliquely there (the front one, a few degrees in front of the side) was outweighed
    # and its lit edge still stopped short over a wide blend
    raw = {v.name: w for v, (c, w, zf) in zip(views, samples) if v.name in keep}
    tot = sum(raw.values())
    share = {n: keep[n] * np.clip(raw[n] / 0.02, 0, 1) for n in raw}
    norm = sum(share.values())
    out = []
    for v, (c, w, zf) in zip(views, samples):
        if v.name in keep:
            w = (1 - band) * w + band * np.where(norm > 1e-6, share[v.name] / np.maximum(norm, 1e-6) * tot,
                                                 w * keep[v.name])
        if v.name == "side":
            w = w * (1 - drop)
        out.append((c, w, zf))
    print(f"   hip seams: the waistband's edge on {(band > 0.5).sum()} texels", flush=True)
    return out


def hem_fill(P, arm, col, w, hem):
    """the inner thighs: no photo sees them (the front / back ones only edge-on), so the fill there had no hem and
    the front and back hems ended in mid-air. The hem is drawn on round the inner thigh at its registered height:
    the photos' colour across the hem (by height relative to it), measured where the front and the back photo still
    see it best nearest the inner side, blended from one to the other along the inner arc. The texture (the hem's
    stitching and fabric, the skin's pores and hairs below it) is mirrored in from the photos a little past where their
    hem ends, at the same height relative to the hem (HEM_TEX): the detail only, its variation round the thigh over
    the local average (the shading across the hem is the drawn colour's)
    -> (weight, colour, detail ratio, its weight, no detail from here, the skin colour the colour is relative to
    and how much (below the hem)) per texel, or None"""
    hem_z, cx, cy, radius = hem
    th = np.degrees(np.arctan2(P[:, 1] - cy, np.abs(P[:, 0]) - cx))
    dz = P[:, 2] - hem_z(P)
    leg = ~arm & (np.hypot(np.abs(P[:, 0]) - cx, P[:, 1] - cy) < 1.3 * radius) & (np.abs(P[:, 0]) > 0.5)
    bins = np.arange(HEM_SPAN[0] - HEM_EDGE, HEM_SPAN[1] + HEM_EDGE + 1e-6, 0.1)
    near = leg & (w > 0.9) & (dz > bins[0] - 0.1) & (dz < bins[-1] + 0.1)
    bi = np.clip(np.round((dz - bins[0]) / 0.1).astype(int), 0, len(bins) - 1)
    lum = col @ np.array([0.3, 0.59, 0.11])

    def dark_line(b, lo=-2.0, hi=2.0):                       # the hem's dark edge (dz) among texels b, or nan
        zs = np.arange(lo - 1, hi + 1 + 1e-6, 0.1)
        pl = np.array([np.median(lum[b & (np.abs(dz - z) < 0.15)]) if (b & (np.abs(dz - z) < 0.15)).sum() >= 3
                       else np.nan for z in zs])
        if not np.isfinite(pl).all():
            return np.nan
        hp = pl - np.convolve(pl, np.ones(21) / 21, "same")
        k = np.arange(10, len(zs) - 10)
        return float(zs[k[np.argmin(hp[k])]])

    ends = []
    for side, sectors in (("front", np.arange(-180.0, 0.0, HEM_BIN)), ("back", np.arange(180.0 - HEM_BIN, -1e-6, -HEM_BIN))):
        for t0 in sectors:                                    # from the inner side outwards: the first well seen
            b = near & (th >= t0) & (th < t0 + HEM_BIN)
            n = np.bincount(bi[b], minlength=len(bins))
            if (n >= 6).all():
                prof = np.array([np.median(col[b & (bi == k)], 0) for k in range(len(bins))])
                prof = (np.roll(prof, 1, 0) + 2 * prof + np.roll(prof, -1, 0)) / 4
                prof[0], prof[-1] = prof[1], prof[-2]
                line = dark_line(b)
                # where the photo's hem ends (the innermost 5 deg it still sees): the drawn hem starts at its height
                fine = np.arange(-180.0, 0.0, 5.0) if side == "front" else np.arange(175.0, -1e-6, -5.0)
                start, at0 = np.nan, t0 + HEM_BIN / 2
                for f0 in fine:
                    start = dark_line(near & (th >= f0) & (th < f0 + 5))
                    if np.isfinite(start):
                        at0 = f0 + 2.5
                        break
                # the colours across the hem from right where the photo's hem ends, if it sees enough there (the
                # band's stitching sits a little differently further out: it would not line up)
                tj = th - at0 if side == "front" else at0 - th      # towards the photo positive
                bj = near & (tj > -3) & (tj < 12)
                src = f"the sector at {t0 + HEM_BIN / 2:+.1f} deg"
                if np.isfinite(start) and (np.bincount(bi[bj], minlength=len(bins)) >= 3).all():
                    pj = np.array([np.median(col[bj & (bi == k)], 0) for k in range(len(bins))])
                    pj = (np.roll(pj, 1, 0) + 2 * pj + np.roll(pj, -1, 0)) / 4
                    pj[0], pj[-1] = pj[1], pj[-2]
                    lj = dark_line(bj)
                    if np.isfinite(lj):
                        prof, line, src = pj, lj, "where its hem ends"
                if not np.isfinite(line) or not np.isfinite(start):
                    line = start = 0.0
                ends.append((at0, prof, line, start))
                print(f"   inner-thigh hem: {side} profile from {src} (hem edge "
                      f"{line:+.2f} cm), the photo's hem ends at {at0:+.1f} deg, {start:+.2f} cm", flush=True)
                break
    if len(ends) < 2:
        print("   inner-thigh hem: the front / back photos' hem not seen, none drawn", flush=True)
        return None
    (tf, pf, lf, sf), (tb, pb, lb, sb) = ends
    arc = (tf - tb) % 360                                     # from the front end through the inner side (180)
    a = (tf - th) % 360
    a = np.where(a > 180 + arc / 2, a - 360, a)               # beyond the front end: negative
    u = np.clip(a / arc, 0, 1)[:, None]
    L = sf * (1 - u[:, 0]) + sb * u[:, 0]                   # the drawn hem's height, from one photo's to the other's
    at = lambda l: np.clip(np.round((dz - L + l - bins[0]) / 0.1).astype(int), 0, len(bins) - 1)
    c = pf[at(lf)] * (1 - u) + pb[at(lb)] * u
    # below the hem only the shading across it counts (relative to the skin at the profile's bottom): its absolute
    # colour, from where the photo's hem ends, is not the skin's further round (a step where it fades out)
    nb = int(round(HEM_EDGE / 0.1))
    cref = pf[:nb].mean(0) * (1 - u) + pb[:nb].mean(0) * u
    rs = np.clip(-(dz - L) / 0.3, 0, 1)                      # from just below its dark edge
    ang = np.clip(1 - np.maximum(-a, a - arc) / HEM_ARC, 0, 1)
    zw = np.clip(np.minimum(dz - HEM_SPAN[0], HEM_SPAN[1] - dz) / HEM_EDGE + 1, 0, 1)
    # the texture: per photo a grid over (deg past where its hem ends, cm from its hem) of the well-seen texels
    skip, width, zlo = HEM_TEX
    zhi = HEM_SPAN[1] + HEM_EDGE
    dg, dzs = 0.5, 0.08                                       # bins: about a texel
    nz, na = int((zhi - zlo) / dzs) + 1, int((skip + width) / dg)
    rel = dz - L                                              # cm from the drawn hem (its dark edge at 0)
    det = np.ones((len(P), 3))
    wsum = np.zeros(len(P))
    for (t0, s0), sgn, wt in (((tf, sf), 1, np.clip((0.6 - u[:, 0]) / 0.2, 0, 1)),
                              ((tb, sb), -1, np.clip((u[:, 0] - 0.4) / 0.2, 0, 1))):
        off = sgn * (th - t0)                                 # towards the photo positive
        M = 20                                                # rows of margin (1.6 cm) for the shifts below
        r = np.floor((dz - s0 - zlo) / dzs).astype(int) + M   # row: cm from this photo's hem where it ends
        src = leg & (w > 0.9) & (off > 0) & (off < skip + width) & (r >= 0) & (r < nz + 2 * M)
        acc = np.zeros((nz + 2 * M, na, 3)); cnt = np.zeros((nz + 2 * M, na))
        np.add.at(acc, (r[src], np.clip((off[src] / dg).astype(int), 0, na - 1)), col[src])
        np.add.at(cnt, (r[src], np.clip((off[src] / dg).astype(int), 0, na - 1)), 1)
        for _ in range(8):                                    # empty bins: from their neighbours
            hole = cnt == 0
            if not hole.any():
                break
            ok = (cnt > 0).astype(float)
            m3 = acc / np.maximum(cnt, 1)[..., None] * ok[..., None]
            a3 = sum(np.roll(np.roll(m3, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            n3 = sum(np.roll(np.roll(ok, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            fillc = hole & (n3 > 0)
            acc[fillc] = a3[fillc] / n3[fillc, None]; cnt[fillc] = 1
        if (cnt == 0).mean() > 0.2:
            continue
        g = acc / np.maximum(cnt, 1)[..., None]
        # each column shifted so its own hem edge (the darkest across the hem, smoothed round it) is at the drawn
        # one's: the photos' hem drifts a little off the height where it ends
        gl = g @ np.array([0.3, 0.59, 0.11])
        gl = gl - np.stack([np.convolve(np.pad(gl[:, j], 10, mode="edge"), np.ones(21) / 21, "valid")
                            for j in range(na)], 1)
        gl = np.stack([gl[:, max(j - 3, 0):j + 4].mean(1) for j in range(na)], 1)
        zero = M - int(round(zlo / dzs))                      # the row of the photo's hem where it ends
        r0, r1 = zero - int(1.2 / dzs), zero + int(1.2 / dzs)
        edge = r0 + np.argmin(gl[r0:r1], 0)
        edge = np.array([np.median(edge[max(j - 4, 0):j + 5]) for j in range(na)]).astype(int)
        g = np.stack([g[np.clip(np.arange(nz) + M + edge[j] - zero, 0, nz + 2 * M - 1), j] for j in range(na)], 1)
        g = g[:, int(skip / dg):]                             # nearest the junction the photos see edge-on: blurred
        # the detail: the variation round the thigh over its local mean, per height (the shading across the hem
        # and down the thigh stays the drawn colour's)
        low = np.stack([iu.box_blur(g[..., k], 1) for k in range(3)], 2)
        low = np.stack([np.stack([np.convolve(np.pad(low[i, :, k], 6, mode="reflect"), np.ones(13) / 13, "valid")
                                  for i in range(nz)]) for k in range(3)], 2)
        D = np.clip(g / np.maximum(low, 1e-6), 0.75, 1.12)   # the bright specks: tamed (repeated, they stand out)
        nw = D.shape[1]
        aa = np.where(sgn > 0, a, arc - a)                    # deg into the inner arc from this photo's end
        t = np.mod(np.abs(aa) / dg, 2 * (nw - 1))
        ja = np.round(np.where(t < nw - 1, t, 2 * (nw - 1) - t)).astype(int)   # mirrored back and forth
        jz = np.clip(np.round((rel - zlo) / dzs).astype(int), 0, nz - 1)
        det += (D[jz, ja] - 1) * wt[:, None]
        wsum += wt
    tw = ang * leg * np.clip((dz - zlo) / 2, 0, 1) * np.clip((zhi - dz) / HEM_EDGE, 0, 1) * (wsum > 0)
    return ang * zw * leg, c, det, tw, leg & (zw > 0), cref, rs


def thumb_match(P, views, samples, gains, label):
    """per texel: the factor for the thumb photo's colour that meets the other photos' colour along its edge
    (THUMB_MATCH), 1 elsewhere"""
    from mathutils.kdtree import KDTree
    names = [v.name for v in views]
    it = names.index("hand_thumb")
    ct, wt, zt = samples[it]
    wt = wt * zt
    acc, wo = np.zeros((len(P), 3)), np.zeros(len(P))
    for v, (c, w, zf) in zip(views, samples):
        if v.name != "hand_thumb":
            acc += c * gains[v.name] * (w * zf)[:, None]
            wo += w * zf
    corr = np.ones((len(P), 3))
    share = wt / np.maximum(wt + wo, 1e-9)
    A = np.nonzero((share > 0.9) & (wt > 1e-4))[0]             # the thumb photo's
    B = np.nonzero((share < 0.1) & (wo > 0.05))[0]             # the others'
    if len(A) < 50 or len(B) < 50:
        return corr
    rad, fade = THUMB_MATCH

    def tree(ix):
        kd = KDTree(len(ix))
        for i, k in enumerate(ix):
            kd.insert(P[k], i)
        kd.balance()
        return kd
    ka, kb = tree(A), tree(B)
    near = A[np.array([kb.find(P[k])[2] for k in A]) < fade]   # thumb texels near the others
    if not len(near):
        return corr
    dB = np.array([kb.find(P[k])[2] for k in near])
    E = near[dB < rad / 2]                                     # the edge
    oc = acc[B] / wo[B, None]
    tc = ct[A] * gains["hand_thumb"]
    pts, rat = [], []
    for k in E[::2]:
        ia = [i for _, i, _ in ka.find_range(P[k], rad)]
        ib = [i for _, i, _ in kb.find_range(P[k], rad)]
        if len(ia) < 10 or len(ib) < 10:
            continue
        pts.append(k)
        rat.append(np.median(oc[ib], 0) / np.maximum(np.median(tc[ia], 0), 1e-6))
    if not pts:
        return corr
    rat = np.clip(np.array(rat), 0.6, 1.8)
    ke = tree(np.array(pts))
    allk = np.nonzero(wt > 1e-4)[0]
    for k in allk:
        hits = ke.find_range(P[k], fade)
        if not hits:
            continue
        d = np.array([h[2] for h in hits])
        wgt = np.exp(-((d - d.min()) / (rad / 2)) ** 2)            # the nearest stretch of the edge
        r = (rat[[h[1] for h in hits]] * wgt[:, None]).sum(0) / wgt.sum()
        f = 1 - d.min() / fade
        corr[k] = 1 + (r - 1) * f * f * (3 - 2 * f)
    lum = rat @ np.array([0.3, 0.59, 0.11])
    print(f"   thumb match {label}: {len(pts)} edge points, ratio (others / thumb) median {np.median(lum):.2f} "
          f"(5-95%: {np.percentile(lum, 5):.2f}-{np.percentile(lum, 95):.2f})", flush=True)
    return corr


def side_match(P, views, samples, gains, label):
    """per texel: the factor that gives the hand_side photo's colour the back / palm photo's colour where both see the
    skin (SIDE_MATCH), keeping only its detail: its own colour smoothed (v.low, SIDE_DETAIL's scale) is replaced by the
    other photos' colour at the nearest overlap with each, mixed by distance (its shading across the side of the
    finger, darker inside the strip than at its edges, went with a match at the edges only); 1 far from both"""
    from mathutils.kdtree import KDTree
    names = [v.name for v in views]
    v = views[names.index("hand_side")]
    cs, ws, zs = samples[names.index("hand_side")]
    ws = ws * zs
    corr = np.ones((len(P), 3))
    Pv = v.turn(P) if v.turn is not None else P
    col, row = v.to_px(v.mirrored(Pv, np.zeros_like(Pv))[0])
    h_, w_ = v.low.shape[:2]
    low = v.low[np.clip(np.round(row).astype(int), 0, h_ - 1), np.clip(np.round(col).astype(int), 0, w_ - 1)]
    low = np.maximum(low * gains["hand_side"], 1e-6)
    rad, fade = SIDE_MATCH
    side = np.nonzero(ws > 1e-4)[0]
    if not len(side):
        return corr
    num, den, strength = np.zeros((len(side), 3)), np.zeros(len(side)), np.zeros(len(side))
    msg = []
    for b in ("hand_back", "hand_palm"):
        cb, wb, zb = samples[names.index(b)]
        wb = wb * zb
        both = np.nonzero((ws > 0.2 * CLOSEUP_WEIGHT) & (wb > 0.2 * CLOSEUP_WEIGHT))[0]
        if len(both) < 50:
            continue
        oc = cb[both] * gains[b]
        rat = oc / np.maximum(cs[both] * gains["hand_side"], 1e-6)
        kd = KDTree(len(both))
        for i, k in enumerate(both):
            kd.insert(P[k], i)
        kd.balance()
        anc, ac, ar = [], [], []               # the other photo's colour (and the ratio), local medians round every
        for i in range(0, len(both), 2):       # other overlap texel
            ii = [j for _, j, _ in kd.find_range(P[both[i]], rad)]
            if len(ii) >= 10:
                anc.append(both[i]); ac.append(np.median(oc[ii], 0)); ar.append(np.median(rat[ii], 0))
        if not anc:
            continue
        ac, ar = np.array(ac), np.array(ar)
        ka = KDTree(len(anc))
        for i, k in enumerate(anc):
            ka.insert(P[k], i)
        ka.balance()
        for n, k in enumerate(side):
            hits = ka.find_range(P[k], fade)
            if not hits:
                continue
            d = np.array([h[2] for h in hits])
            g = np.exp(-((d - d.min()) / (rad / 2)) ** 2)            # the nearest stretch of the overlap
            r = (ac[[h[1] for h in hits]] * g[:, None]).sum(0) / g.sum() / low[k]
            r = np.clip(r, 0.5, 2.0)
            f = 1 - d.min() / fade
            f = f * f * (3 - 2 * f)
            wi = f / (d.min() + 0.1)                                 # the nearer photo counts more
            num[n] += r * wi
            den[n] += wi
            strength[n] = max(strength[n], f)
        lum = ar @ np.array([0.3, 0.59, 0.11])
        msg.append(f"{b} {len(anc)} points, colour ratio there median {np.median(lum):.2f} "
                   f"(5-95%: {np.percentile(lum, 5):.2f}-{np.percentile(lum, 95):.2f})")
    ok = den > 1e-9
    corr[side[ok]] = 1 + (num[ok] / den[ok, None] - 1) * strength[ok, None]
    print(f"   side match {label}: " + "; ".join(msg), flush=True)
    return corr


def angle_shading(v, P, N, c, w, label, only=None):
    """per texel: the photo's median skin brightness at the texel's viewing angle / at facing the camera (<= 1);
    only: measured on these texels only"""
    _, Nm = v.mirrored(P, N)
    cs = np.clip(-(Nm @ v.d), 0, 1)
    lum = c @ np.array([0.3, 0.59, 0.11])
    ok = w > 1e-4
    if only is not None:
        ok = ok & only
    ref = np.median(lum[ok & (cs > 0.85)])
    centres, ratio = [], []
    for lo in np.arange(0.1, 1.0, 0.1):
        b = ok & (cs >= lo) & (cs < lo + 0.1)
        if b.sum() > 500:
            centres.append(lo + 0.05)
            ratio.append(np.median(lum[b]) / ref)
    if len(centres) < 2:
        return np.ones(len(P))
    ratio = np.minimum(np.clip(ratio, 0.5, 1.0), 1.0)
    ratio = np.minimum.accumulate(ratio[::-1])[::-1]           # monotone: never darker towards the camera
    print(f"   angle shading {label}: " + " ".join(f"{a:.2f}:{r:.2f}" for a, r in zip(centres, ratio)), flush=True)
    return np.interp(cs, centres, ratio)


EYE_RES = 1024
# the third eyelid (build_eyes.py, if drawn: the eye map's outer band, C.PLICA_UV, the back of the ball): pale pink on
# the plica, salmon red on the caruncle (as on the head close-ups), times the sclera's colour as shaded by the lids at
# the sides
PLICA_EDGE = (1.0, 0.62, 0.52)
PLICA_DEEP = (0.95, 0.45, 0.36)


def foot_plain(m, t, bary, col):
    """the plain front of the feet (FOOT_PLAIN): per texel its share s of plain skin, and per texel that colour"""
    vi = m["tris"][t]
    P = (m["P"][vi] * bary[:, :, None]).sum(1)
    N = (m["N"][vi] * bary[:, :, None]).sum(1)
    foot = (m["foot"][vi] * bary).sum(1)
    s = np.zeros(len(t))
    skin = np.zeros((len(t), 3))
    for side in (-1, 1):
        F = m["P"][(m["foot"] > 0.5) & (np.sign(m["P"][:, 0]) == side)]
        if not len(F):
            continue
        y_toe = F[:, 1].min()                                  # the toes point to -Y
        y_cut = y_toe + FOOT_PLAIN * (F[:, 1].max() - y_toe)
        on = (np.sign(P[:, 0]) == side) & (foot > 0.3)
        band = on & (foot > 0.5) & (P[:, 1] > y_cut) & (P[:, 1] < y_cut + FOOT_PLAIN_FADE) & (N[:, 2] > 0.3)
        if band.sum() < 50:
            continue
        s[on] = np.clip((y_cut - P[on, 1]) / FOOT_PLAIN_FADE, 0, 1) * np.clip((foot[on] - 0.3) / 0.4, 0, 1)
        skin[on] = np.median(col[band], 0)
        print(f"   plain foot front ({'left' if side > 0 else 'right'}): {(s[on] > 0).sum()} texels, skin "
              f"{np.round(lin_to_srgb(skin[on][0]) * 255).astype(int)} from {band.sum()} texels", flush=True)
    return s, skin


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def eye_texture(sex, view, gain):
    """eyeball colour map (UVs from build_eyes.py: the pupil at the centre out to common.eye_pupil_deg, the iris out to common.eye_iris_deg,
    then the sclera). Procedural (pupil, radial iris fibres, collarette, limbal ring, sclera reddening towards the
    back) with the iris and sclera colours of the bald front close-up inside the lid opening"""
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    f = HEAD.head_model(sex, lm)["face"]
    eo, ei = f["eye_outer"], f["eye_inner"]
    cx, cz = (eo[0] + ei[0]) / 2, (eo[1] + ei[1]) / 2
    a = abs(eo[0] - ei[0]) / 2
    t = math.atan2(eo[1] - ei[1], eo[0] - ei[0])
    up, dn = f["lid_top"] - cz, cz - f["lid_bottom"]
    g = np.linspace(-1, 1, 81)
    x0, z0 = np.meshgrid(g * a, g * max(up, dn))
    inside = np.hypot(x0 / a, z0 / np.where(z0 > 0, up, dn)) < 0.75           # clear of the lids and lashes
    x0, z0 = x0[inside], z0[inside]
    cols = []
    for sx in (1, -1):
        P = np.stack([sx * (cx + x0 * math.cos(t) - z0 * math.sin(t)), np.zeros(len(x0)),
                      cz + x0 * math.sin(t) + z0 * math.cos(t)], 1)
        c, r = view.to_px(P)
        c = np.clip(np.round(c).astype(int), 0, view.img.shape[1] - 1)
        r = np.clip(np.round(r).astype(int), 0, view.img.shape[0] - 1)
        cols.append(view.img[r, c] * gain)
    cols = np.concatenate(cols)
    lum = cols @ np.array([0.2126, 0.7152, 0.0722])
    q = np.percentile(lum, [8, 35, 80])
    iris = np.median(cols[(lum > q[0]) & (lum < q[1])], 0)
    sclera = np.median(cols[lum > q[2]], 0)
    ls = sclera @ np.array([0.2126, 0.7152, 0.0722])
    sclera = ls + 0.25 * (sclera - ls)                                        # off-white: the photo sclera picks up
    sclera = sclera * (0.4 / ls)                                              # the warm light and shading
    print("   eye colours (linear): iris %s, sclera %s" % (np.round(iris, 3), np.round(sclera, 3)), flush=True)
    u = (np.arange(EYE_RES) + 0.5) / EYE_RES
    U, V = np.meshgrid(u, u)
    rho = np.clip(2 * np.hypot(U - 0.5, V - 0.5), 0, 1)
    th = math.pi * rho ** (1 / C.EYE_UV_POW)
    ph = np.arctan2(V - 0.5, U - 0.5)
    ti = math.radians(C.eye_iris_deg(sex))
    tp = math.radians(C.eye_pupil_deg(sex))                                      # the measured sizes (common.py)
    s = (th - tp) / (ti - tp)                                                     # 0 pupil edge .. 1 limbus
    rng = np.random.default_rng(7 if sex == "male" else 11)
    fib = np.zeros_like(th)
    for k in range(24):                                                           # radial fibres, slightly wavy
        fr = rng.integers(18, 110)
        fib += rng.uniform(0.3, 1.0) * np.sin(fr * ph + rng.uniform(0, 2 * math.pi) + rng.uniform(-2, 2) * s)
    fib /= np.abs(fib).max()
    col = iris[None, None, :] * (1 + 0.35 * fib[..., None])
    col *= (1 + 0.35 * np.exp(-((s - 0.28) / 0.1) ** 2))[..., None]               # collarette
    col *= (1 - 0.65 * smooth(0.72, 1.0, s))[..., None]                           # limbal ring
    pupil = smooth(tp + 0.015, tp - 0.015, th)[..., None]
    col = col * (1 - pupil) + 0.004 * pupil
    back = smooth(math.radians(60), math.radians(115), th)[..., None]
    scl = sclera * (1 - back) + sclera * np.array([1.0, 0.78, 0.75]) * back
    scl = scl * (1 - 0.12 * smooth(ti + 0.12, ti, th))[..., None]                 # slightly darker at the limbus
    scl = scl * (1 - 0.3 * smooth(math.radians(40), math.radians(80), th))[..., None]   # shaded by the lids at the sides
    w = smooth(ti - 0.01, ti + 0.04, th)[..., None]
    out = col * (1 - w) + scl * w
    rr = np.hypot(U - 0.5, V - 0.5)                                               # the third eyelid's band
    t = np.clip((rr - C.PLICA_UV[0]) / (C.PLICA_UV[1] - C.PLICA_UV[0]), 0, 1)[..., None]
    pl = sclera * 0.7 * (np.array(PLICA_EDGE) * (1 - t) + np.array(PLICA_DEEP) * t)
    pl = pl * (1 + 0.15 * np.exp(-(t / 0.12) ** 2))                                 # a lighter rim along the edge
    b = smooth(C.PLICA_UV[0] - 0.025, C.PLICA_UV[0] - 0.01, rr)[..., None]
    out = out * (1 - b) + pl * b
    path = os.path.join(TEX_DIR, f"{sex}_Eye_BaseColor.png")
    iu.save_rgb(path, lin_to_srgb(np.clip(out, 0, 1)))
    print(f"{sex} Eye: -> {path}", flush=True)
    rad = {"_doc": "UV radii of the pupil and iris edges in the eye maps (common.eye_uv_radii); the UE eye material "
                   "remaps each map's radius so both line up at the BodySex blend", **C.eye_uv_radii()}
    with open(os.path.join(TEX_DIR, "eye_uv.json"), "w") as fh:
        fh.write(json.dumps(rad, indent=1) + "\n")


MOUTH_RES = 1024
MOUTH_COL = dict(bag_front=(0.30, 0.07, 0.07), bag=(0.17, 0.025, 0.03), bag_back=(0.04, 0.006, 0.008),
                 gum=(0.42, 0.11, 0.11), enamel=(0.60, 0.54, 0.42), cervical=(0.52, 0.42, 0.27),
                 edge=(0.54, 0.51, 0.45), tongue=(0.42, 0.10, 0.10))   # linear
MOUTH_GAP = 0.0035      # u: the dark gap between two teeth (half-width)


def mouth_texture(sex):
    """mouth interior (UVs from build_mouth.py): bag [0, .5] x [0, .5] (u around the opening, v depth), tongue
    [.5, 1] x [0, .5] (u across, the middle at .75; v from the tip), lower teeth [0, 1] x [.5, .75], upper [.75, 1]
    (u along the arch: tooth boundaries at .5 +- k / 14; v across the band: back gum, crown, edge, crown, front gum).
    Procedural, the same for both sexes but the noise"""
    n = MOUTH_RES
    c = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(c, 1 - c)                                   # row 0 = top = v 1
    K = {k: np.array(v) for k, v in MOUTH_COL.items()}
    rng = np.random.default_rng(3 if sex == "male" else 5)
    noise = rng.normal(0, 1, (n // 8, n // 8, 1))
    noise = upsample2(upsample2(upsample2(noise, (n // 4, n // 4)), (n // 2, n // 2)), (n, n))[..., 0]
    fine = rng.normal(0, 1, (n, n))
    out = np.zeros((n, n, 3))
    # bag
    d = np.clip(V / 0.5, 0, 1)                                      # 0 at the lips .. 1 at the back
    bag = (K["bag_front"] * (1 - smooth(0.0, 0.15, d))[..., None] + K["bag"] * smooth(0.0, 0.15, d)[..., None])
    bag = bag * (1 - smooth(0.3, 1.0, d))[..., None] + K["bag_back"] * smooth(0.3, 1.0, d)[..., None]
    bag *= (1 + 0.12 * noise)[..., None]
    m = (U < 0.5) & (V < 0.5)
    out[m] = bag[m]
    # tongue
    a = np.abs(U - 0.75) / 0.25                                     # 0 middle .. 1 the sides
    t = np.clip(V / 0.5, 0, 1)                                      # 0 tip .. 1 back
    tg = K["tongue"] * (1 + 0.18 * noise + 0.10 * fine)[..., None]
    tg *= (1 - 0.35 * np.exp(-(a / 0.05) ** 2) * smooth(0.05, 0.3, t))[..., None]    # the groove
    tg *= (1 - 0.6 * smooth(0.5, 1.0, t))[..., None]                                 # darker towards the throat
    tg *= (1 - 0.2 * smooth(0.6, 1.0, a))[..., None]
    m = (U >= 0.5) & (V < 0.5)
    out[m] = tg[m]
    # teeth
    f = (V % 0.25) / 0.25                                           # across the band
    crown = (f > 0.28) & (f < 0.72)
    e = np.abs(f - 0.5) / 0.22                                      # 0 at the edge .. 1 at the gum line
    en = K["edge"] * (1 - smooth(0.0, 0.2, e))[..., None] + K["enamel"] * smooth(0.0, 0.2, e)[..., None]
    en = en * (1 - smooth(0.6, 1.0, e))[..., None] + K["cervical"] * smooth(0.6, 1.0, e)[..., None]
    en *= (1 + 0.03 * noise)[..., None]
    k = np.abs(U - 0.5) * 14
    gap = np.exp(-((k - np.round(k)) / 14 / MOUTH_GAP) ** 2) * (np.round(k) > 0)
    en *= (1 - 0.75 * gap)[..., None]
    gum = K["gum"] * (1 + 0.08 * noise)[..., None] * (1 - 0.3 * gap)[..., None]
    te = np.where(crown[..., None], en, gum)
    te *= (1 - 0.45 * smooth(1.5, 6.5, k))[..., None]               # the back teeth in the shade
    m = V >= 0.5
    out[m] = te[m]
    path = os.path.join(TEX_DIR, f"{sex}_Mouth_BaseColor.png")
    iu.save_rgb(path, lin_to_srgb(np.clip(out, 0, 1)))
    print(f"{sex} Mouth: -> {path}", flush=True)


BROW_W, BROW_H = 1024, 256
BROW_FEATHER = 0.08      # cm: strand density eases out past the brow outline over this (and the hairs, after BROW_STRAY)
BROW_STRAY = 0.12        # cm: hairs cross the brow outline this far at full strength
BROW_STRANDS = {"male": 1600, "female": 1150}     # hairs per brow
BROW_HAIR_LEN = {"male": (0.40, 0.80), "female": (0.30, 0.60)}   # cm
BROW_HAIR_W = {"male": 1.2, "female": 0.9}      # strand weight (thickness)
# hair direction (deg from the brow axis towards the tail, + = up) along the brow, from its head to its tail
BROW_DIR = ((0.0, 0.12, 0.3, 0.7, 1.0), (75.0, 55.0, 25.0, 12.0, 0.0))


def brow_texture(sex, gain):
    """brow card colour + alpha (UVs: brow.py's card (u, v)). Procedural hair strands: density from the darkness of
    the bald front close-up over the card (both brows, mirrored), direction by the usual growth pattern (upright at
    the head, flattening towards the tail; lower hairs angled up, upper ones down), colour of the photo's brow hair"""
    b = BR.detect(sex)
    cd = BR.card(b)
    v = 1 - (np.arange(BROW_H) + 0.5) / BROW_H                          # row 0 = top of the image = v 1
    u = (np.arange(BROW_W) + 0.5) / BROW_W
    U, V = np.meshgrid(u, v)
    xz = BR.card_point(cd, U, V)
    lum_s, col_l = [], []
    lum_img = b["photo"] @ np.array([0.30, 0.59, 0.11])
    lin = srgb_to_lin(b["photo"]) * gain
    for side in (1, -1):
        c, r = BR.to_px(b, xz, side)
        c = np.clip(np.round(c).astype(int), 0, lin.shape[1] - 1)
        r = np.clip(np.round(r).astype(int), 0, lin.shape[0] - 1)
        lum_s.append(lum_img[r, c])
        col_l.append(lin[r, c])
    lum, col = np.mean(lum_s, 0), np.mean(col_l, 0)
    ref = np.percentile(lum, 90, axis=0)[None, :]                       # skin, per column
    dark = np.percentile(lum, 3)
    dens = np.clip((BR.DARK * ref - lum) / np.maximum(BR.DARK * ref - dark, 1e-3), 0, 1)
    dens = iu.box_blur(dens, 3)
    # only inside the brow's outline (eased out over BROW_FEATHER): the card's pad reaches the dark hollow under the
    # brow head (the male's hooded lid), which drew a solid block of hair down to the card's edge
    w = np.interp(U, cd["u"], (b["top"] - b["bottom"]) / 2)
    dist = np.abs(V - 0.5) * 2 * np.interp(U, cd["u"], cd["half"])
    dens = dens * (1 - smooth(w, w + BROW_FEATHER, dist))
    core = dens > 0.6                                                    # the hair itself: the darkest brow pixels
    lc = lum[core]                                                       # (the rest is hair mixed with skin)
    hair = np.median(col[core][lc <= np.percentile(lc, 15)], 0)
    rng = np.random.default_rng(3 if sex == "male" else 5)
    L = cd["length"]
    half = lambda uu: np.interp(uu, cd["u"], cd["half"])
    u0, u1 = cd["u"][0], cd["u"][-1]
    seeds = []
    while len(seeds) < BROW_STRANDS[sex]:
        su, sv = rng.uniform(0, 1, 4096), rng.uniform(0, 1, 4096)
        d = dens[np.clip(((1 - sv) * BROW_H).astype(int), 0, BROW_H - 1), np.clip((su * BROW_W).astype(int), 0, BROW_W - 1)]
        keep = rng.uniform(0, 1, 4096) < d
        seeds += list(zip(su[keep], sv[keep]))
    seeds = np.array(seeds[:BROW_STRANDS[sex]])
    n = len(seeds)
    ub = np.clip((seeds[:, 0] - u0) / (u1 - u0), 0, 1)
    vrel = (seeds[:, 1] - 0.5) * 2 * BR.CARD_WIDEN
    th = np.radians(np.interp(ub, *BROW_DIR) - 20 * np.clip(vrel, -1, 1) + rng.normal(0, 8, n))
    bend = np.radians(rng.uniform(10, 25, n))                           # curving towards the tail / down
    ln = rng.uniform(*BROW_HAIR_LEN[sex], n)
    shade = rng.uniform(0.6, 1.25, n)
    a0 = seeds[:, 0] * L
    d0 = (seeds[:, 1] - 0.5) * 2 * half(seeds[:, 0])
    px = L / BROW_W                                                      # cm per texel along
    steps = 2 * int(np.ceil(BROW_HAIR_LEN[sex][1] / px))                 # half-texel steps
    t = np.linspace(0, 1, steps)[None, :]
    ang = th[:, None] - bend[:, None] * t
    ds = (ln / steps)[:, None]
    da, dd = np.cumsum(np.cos(ang) * ds, 1), np.cumsum(np.sin(ang) * ds, 1)
    A = a0[:, None] + da - da[:, -1:] / 2                               # the seed is the strand's middle
    D = d0[:, None] + dd - dd[:, -1:] / 2
    uu = A / L
    vv = D / (2 * half(np.clip(uu, 0, 1))) + 0.5
    x = uu * BROW_W - 0.5
    y = (1 - vv) * BROW_H - 0.5
    wgt = BROW_HAIR_W[sex] * 0.5 * (1 - 0.7 * t) * np.ones((n, 1))      # tapering to the tip
    # hairs fade out past the brow's outline (BROW_STRAY, then over BROW_FEATHER): the long upright hairs at the head
    # reached the card's edge and stopped there in a straight line
    uc = np.clip(uu, 0, 1)
    wo = np.interp(uc, cd["u"], (b["top"] - b["bottom"]) / 2)
    out = np.abs(vv - 0.5) * 2 * half(uc) - wo
    wgt = wgt * (1 - smooth(BROW_STRAY, BROW_STRAY + BROW_FEATHER, out))
    cs = hair[None, None, :] * shade[:, None, None] * (1 + 0.4 * t)[..., None]   # lighter tips
    x, y, wgt, cs = x.ravel(), y.ravel(), wgt.ravel(), cs.reshape(-1, 3)
    acc = np.zeros((BROW_H, BROW_W))
    csum = np.zeros((BROW_H, BROW_W, 3))
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + ox, y0 + oy
        ok = (xi >= 0) & (xi < BROW_W) & (yi >= 0) & (yi < BROW_H)
        np.add.at(acc, (yi[ok], xi[ok]), (w * wgt)[ok])
        np.add.at(csum, (yi[ok], xi[ok]), (w * wgt)[ok, None] * cs[ok])
    alpha = 1 - np.exp(-1.6 * acc)
    edge = smooth(0, 0.03, V) * smooth(1, 0.97, V) * smooth(0, 0.01, U) * smooth(1, 0.99, U)
    alpha *= edge
    rgb = np.where(acc[..., None] > 1e-4, csum / np.maximum(acc, 1e-6)[..., None], hair[None, None, :])
    path = os.path.join(TEX_DIR, f"{sex}_Brow_BaseColor.png")
    iu.save_rgb(path, lin_to_srgb(np.clip(rgb, 0, 1)), alpha)
    print("%s Brow: %d hairs, colour (linear) %s, %.0f%% covered -> %s" % (
        sex, n, np.round(hair, 3), 100 * (alpha > 0.5).mean(), path), flush=True)
    return hair


LASH_W, LASH_H = 1024, 512
LASH_COUNT = {"male": (110, 55), "female": (140, 70)}     # upper, lower lashes
LASH_ROOT_PX = {"male": 2.6, "female": 3.0}               # upper lash width at the root (texels), tapering to the tip
LASH_LOWER_W = 0.6                                        # lower lashes: this x thinner
LASH_DARK = 0.5                                           # lash colour = the brow hair colour x this


def lash_texture(sex, hair):
    """eyelash card colour + alpha (UVs: build_lashes.py: u from the inner to the outer corner, v from the root to the
    tip, common.LASH_V_UP / LASH_V_LO). Procedural lashes: roots along the lid, lengths 65-100% of the card, leaning
    towards the outer corner, a little curved, tapering; the colour of the brow hair, darker"""
    rng = np.random.default_rng(13 if sex == "male" else 17)
    acc = np.zeros((LASH_H, LASH_W))
    col = hair * LASH_DARK
    for (v_root, v_tip), n, wf in zip((C.LASH_V_UP, C.LASH_V_LO), LASH_COUNT[sex], (1.0, LASH_LOWER_W)):
        ur = np.sort(rng.uniform(0.01, 0.99, n))
        frac = rng.uniform(0.65, 1.0, n)
        drift = (ur - 0.35) * 0.08 + rng.normal(0, 0.012, n)         # in u over the full length
        curl = rng.normal(0, 0.012, n)
        steps = 2 * int(abs(v_tip - v_root) * LASH_H)
        t = np.linspace(0, 1, steps)[None, :]
        uu = ur[:, None] + drift[:, None] * t + curl[:, None] * t * t
        vv = v_root + (v_tip - v_root) * frac[:, None] * t
        w = wf * LASH_ROOT_PX[sex] * (1 - 0.8 * t) * np.ones((n, 1))
        x = (uu * LASH_W - 0.5).ravel()
        y = ((1 - vv) * LASH_H - 0.5).ravel()
        w = w.ravel()
        for k in np.linspace(-2, 2, 9):                                # across the lash (it runs along v)
            wk = np.clip(w / 2 - abs(k) + 0.25, 0, 1) * 0.5
            xk = x + k
            x0, y0 = np.floor(xk).astype(int), np.floor(y).astype(int)
            fx, fy = xk - x0, y - y0
            for ox, oy, b in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                xi, yi = x0 + ox, y0 + oy
                ok = (xi >= 0) & (xi < LASH_W) & (yi >= 0) & (yi < LASH_H) & (wk > 0)
                np.add.at(acc, (yi[ok], xi[ok]), (b * wk)[ok])
    alpha = 1 - np.exp(-2.5 * acc)
    u = (np.arange(LASH_W) + 0.5) / LASH_W
    alpha *= (smooth(0, 0.01, u) * smooth(1, 0.99, u))[None, :]
    rgb = np.broadcast_to(col, (LASH_H, LASH_W, 3))
    path = os.path.join(TEX_DIR, f"{sex}_Lash_BaseColor.png")
    iu.save_rgb(path, lin_to_srgb(np.clip(rgb, 0, 1)), alpha)
    print("%s Lash: %d + %d lashes, colour (linear) %s -> %s" % (sex, *LASH_COUNT[sex], np.round(col, 3), path), flush=True)


HAIR_RES = 1024
HAIR_SLOT = 5
HAIR_SOLID = 0.6          # hair colour from photo pixels with at least this coverage (the rest filled)
HAIR_BLUR = 0.6           # cm: the photo colour is kept at this scale only (the back is seen edge-on, smeared)
HAIR_LIGHT = 0.35         # photo colour contrast kept (the rest is studio light)
HAIR_RAGGED = 0.12        # hairline: coverage jittered by fine noise of this spread, then made hard (alpha)
HAIR_EDGE = 0.3           # coverage range over which alpha goes from 0 to 1
HAIR_STRAND_LEN = 0.15    # cm, buzz-cut hair seen lying on the scalp
HAIR_STRAND_SPREAD = 25.0 # deg off the direction from the crown
HAIR_STRANDS = 0.5        # strands per texel


def hair_strands(sex, sel, crown, px_cm):
    """detail of the scalp hair texture (mean 1): short strands of random brightness pointing away from the crown
    (texel (col, row); the shell's UVs are conformal: straight out from it on the texture is straight down the
    scalp), the scalp darker in the gaps. px_cm: texels per cm"""
    rng = np.random.default_rng(23 if sex == "male" else 29)
    ys, xs = np.nonzero(sel)
    n = int(HAIR_STRANDS * len(ys))
    k = rng.integers(0, len(ys), n)
    x, y = xs[k] + rng.uniform(0, 1, n), ys[k] + rng.uniform(0, 1, n)
    ang = np.arctan2(y - crown[1], x - crown[0]) + np.radians(rng.normal(0, HAIR_STRAND_SPREAD, n))
    ln = HAIR_STRAND_LEN * px_cm * rng.uniform(0.6, 1.4, n)
    b = rng.uniform(0.55, 1.45, n)
    steps = max(2, int(np.ceil(2 * ln.max())))
    t = np.linspace(0, 1, steps)[None, :]
    X = (x[:, None] + np.cos(ang)[:, None] * ln[:, None] * t).ravel() - 0.5
    Y = (y[:, None] + np.sin(ang)[:, None] * ln[:, None] * t).ravel() - 0.5
    W = np.repeat(1.0 - 0.5 * t, n, 0).ravel()
    B = np.repeat(b, steps)
    acc = np.zeros((HAIR_RES, HAIR_RES))
    bsum = np.zeros((HAIR_RES, HAIR_RES))
    x0, y0 = np.floor(X).astype(int), np.floor(Y).astype(int)
    fx, fy = X - x0, Y - y0
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = np.clip(x0 + ox, 0, HAIR_RES - 1), np.clip(y0 + oy, 0, HAIR_RES - 1)
        np.add.at(acc, (yi, xi), w * W)
        np.add.at(bsum, (yi, xi), w * W * B)
    cover = 1 - np.exp(-1.5 * acc)
    d = np.where(acc > 1e-6, bsum / np.maximum(acc, 1e-6), 1.0) * cover + 0.45 * (1 - cover)
    return d / d[sel].mean()


def hair_texture(sex, m, gains):
    """scalp hair (the shell of build_hair.py, its own UVs) colour + alpha: from the close-ups with hair (hair.py):
    coverage -> alpha, with a ragged edge; the colour of the side close-up's hair pixels (matched to the front photo
    like the skin), filled outwards and kept at HAIR_BLUR scale, times fine procedural strands (hair_strands)"""
    tri_id, bary = rasterize_uv(m, HAIR_SLOT, HAIR_RES)
    sel, P, N, _ = texel_points(m, tri_id, bary)
    if not sel.any():
        print(f"{sex} Hair: no hair shell (run build_hair.py)", flush=True)
        return
    cls, _ = HR.closeups(sex)
    cov = HR.coverage(cls, P, N)
    col, w = HR.colour(cls, P, N, np.array(gains["head_side"]))
    cimg = np.zeros((HAIR_RES, HAIR_RES, 3))
    wimg = np.zeros((HAIR_RES, HAIR_RES))
    cimg[sel] = col
    wimg[sel] = np.clip(w / 0.05, 0, 1) * (cov > HAIR_SOLID)
    rgb = pull_push(cimg, wimg)
    r = max(1, int(round(HAIR_BLUR * texel_density(m, HAIR_SLOT, HAIR_RES))))
    blur = lambda a: iu.box_blur(iu.box_blur(a, r), r)
    rgb = np.stack([blur(rgb[..., k]) for k in range(3)], 2)
    # texels the photo hardly sees (the top, the back: filled) take the median hair colour; the photo's light
    # (brighter towards the camera, shadowed at the back) is damped to HAIR_LIGHT of its contrast
    med = np.median(col[w > 0.3], 0)
    seen = np.clip(blur(wimg) / 0.5, 0, 1)[..., None]
    rgb = med * (np.maximum(rgb, 1e-4) / med) ** (HAIR_LIGHT * seen)
    ys, xs = np.nonzero(sel)
    top = int(np.argmax(P[:, 2]))
    rgb = rgb * hair_strands(sex, sel, (xs[top], ys[top]), texel_density(m, HAIR_SLOT, HAIR_RES))[..., None]
    rng = np.random.default_rng(31 if sex == "male" else 37)
    noise = iu.box_blur(rng.uniform(0, 1, (HAIR_RES, HAIR_RES)), 1)
    noise = (noise - noise.mean()) / noise.std() * HAIR_RAGGED
    cimg = np.zeros((HAIR_RES, HAIR_RES))
    cimg[sel] = cov
    alpha = np.clip((cimg + noise - 0.5) / HAIR_EDGE + 0.5, 0, 1) * sel
    path = os.path.join(TEX_DIR, f"{sex}_Hair_BaseColor.png")
    iu.save_rgb(path, lin_to_srgb(np.clip(rgb, 0, 1)), alpha)
    print("%s Hair: %d texels, %.0f%% hair, colour (linear, median) %s -> %s" % (
        sex, sel.sum(), 100 * (alpha[sel] > 0.5).mean(), np.round(np.median(col[cov > HAIR_SOLID], 0), 3), path),
        flush=True)


def nostril_shade(m, P, N, face):
    """0..1 per texel: dark nostrils as large as the photos' (the mesh openings are smaller: the hull's underside
    is shallow). An ellipse around each mesh opening (NOSTRIL_SHADE half-axes x the wing's half-width, across and
    front-back) on skin facing down, full inside NOSTRIL_CORE of it; the cavity itself fully dark"""
    Q = m["P"][m["nostril"] > 0.5]
    t = m.get("_nostril_t")
    if t is None or not len(Q):
        return None
    xa = abs(face["ala"][0])
    out = np.clip(t * 4, 0, 1)                          # the cavity and the opening ring
    for side in (1, -1):
        q = Q[Q[:, 0] * side > 0]
        if not len(q):
            continue
        c = q.mean(0)
        c[0] += side * NOSTRIL_SHIFT * xa                # the photos' nostrils reach further out
        r = np.hypot((P[:, 0] - c[0]) / (NOSTRIL_SHADE[0] * xa), (P[:, 1] - c[1]) / (NOSTRIL_SHADE[1] * xa))
        # skin facing down, or forward-down at the nose's base (seen from the front); not above the opening
        dz = P[:, 2] - c[2]
        down = np.clip((NOSTRIL_FACING - N[:, 2]) / 0.4, 0, 1) * (dz > -0.6) * (1 - smooth(0.0, NOSTRIL_UP, dz))
        out = np.maximum(out, (1 - smooth(NOSTRIL_CORE, 1.0, r)) * down * NOSTRIL_STRENGTH)
    return out


def nostril_ring(m, P):
    """per texel: the skin NOSTRIL_RING cm around the mesh nostrils (point attribute "nostril"): the skin colour the
    nostril shading darkens"""
    Q = m["P"][m["nostril"] > 0.5]
    out = np.zeros(len(P), dtype=bool)
    if not len(Q):
        return out
    lo, hi = Q.min(0) - NOSTRIL_RING[1], Q.max(0) + NOSTRIL_RING[1]
    cand = np.flatnonzero(np.all((P > lo) & (P < hi), 1))
    if len(cand):
        d = np.min(np.linalg.norm(P[cand, None, :] - Q[None, :, :], axis=2), 1)
        out[cand[(d >= NOSTRIL_RING[0]) & (d < NOSTRIL_RING[1])]] = True
    return out


def mouth_zone(face, P):
    """0..1 per point (cm): 1 around the mouth (MOUTH_ZONE), fading to 0 over its outer MOUTH_FADE"""
    am, zl = face["mouth_corner"][0], face["lip_line"]
    r = np.hypot(P[:, 0] / (MOUTH_ZONE[0] * am), (P[:, 2] - zl) / MOUTH_ZONE[1])
    return (1 - smooth(1 - MOUTH_FADE, 1.0, r)) * (P[:, 1] < 0)


def nose_zone(sex, face, P):
    """0..1 per point (cm): 1 beside the nose wings (NOSE_ZONE), fading to 0 over its outer NOSE_FADE"""
    if sex not in NOSE_ZONE:
        return np.zeros(len(P))
    (xa, za), (rx, rz) = face["ala"], NOSE_ZONE[sex]
    r = np.hypot((np.abs(P[:, 0]) - abs(xa)) / rx, (P[:, 2] - za) / rz)
    return (1 - smooth(1 - NOSE_FADE, 1.0, r)) * (P[:, 1] < 0)


def mouth_side_lift(face, P, cols, ok):
    """per point (cm): the factor (RGB) lifting the shaded skin beside the mouth's corners (MOUTH_SIDE_LIFT)"""
    am, zl = face["mouth_corner"][0], face["lip_line"]
    cx, cz, rx, rz, ring, r_fine, mx, pct, full = MOUTH_SIDE_LIFT
    out = np.ones((len(P), 3))
    near = (np.abs(P[:, 0]) < am + 8) & (np.abs(P[:, 2] - zl) < 7) & (P[:, 1] < 4)
    if near.sum() < 100:
        return out
    Pn, cn, okn = P[near], cols[near], ok[near].astype(np.float64)
    lips = (np.abs(Pn[:, 0]) < am + 0.3) & (np.abs(Pn[:, 2] - zl) < 1.2)
    lipcut = (1 - smooth(1.0, 1.6, np.abs(Pn[:, 2] - zl))) * (1 - smooth(am + 0.3, am + 0.9, np.abs(Pn[:, 0])))
    lw = np.array([0.3, 0.59, 0.11])
    lum = cn @ lw
    zone, ref = np.zeros(len(Pn)), np.zeros(len(Pn))
    for sd in (-1, 1):
        r = np.hypot((Pn[:, 0] - sd * (am + cx)) / rx, (Pn[:, 2] - (zl - cz)) / rz)
        # (an ellipse in x, z: it reaches back along the jaw's side; faded out by depth, not cut: a hard step down
        # the jaw and the neck in front of the ear)
        z_ = (1 - smooth(full, 1.0, r)) * (1 - smooth(-3.0, 2.0, Pn[:, 1])) * (1 - lipcut)
        rg = (r > 1.0) & (r < ring) & (Pn[:, 1] < 2) & (okn > 0) & ~lips & (Pn[:, 2] > zl - 3.0)
        if rg.sum() > 20:
            ref = np.where(z_ > zone, np.percentile(lum[rg], pct), ref)
        zone = np.maximum(zone, z_)
    box = (Pn.min(0), Pn.max(0))
    vb = lambda v, r: voxel_blur(Pn, v, r, box, vox=min(r / 2, 0.5))
    fine = vb(lum * okn, r_fine) / np.maximum(vb(okn, r_fine), 1e-6)
    lift = 1 + (np.clip(ref / np.maximum(fine, 1e-6), 1, mx) - 1) * zone * okn
    f_r, w_r, st, lo, hi = MOUTH_SIDE_FLAT                           # (MOUTH_SIDE_FLAT)
    lifted, wgt = cn * lift[:, None], okn * (1 - lipcut)
    fw, ww = np.maximum(vb(wgt, f_r), 1e-6), np.maximum(vb(wgt, w_r), 1e-6)
    for ch in range(3):
        fine = vb(lifted[:, ch] * wgt, f_r) / fw
        wide = vb(lifted[:, ch] * wgt, w_r) / ww
        out[near, ch] = lift * (1 + (np.clip(wide / np.maximum(fine, 1e-6), lo, hi) - 1) * zone * st * okn)
    return out


def build(sex):
    m = load_mesh(sex)
    face = HEAD.head_model(sex, json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json"))))["face"]
    z_neck = m["P"][np.unique(m["tris"][m["mat"] == 0])][:, 2].min()      # bottom of the Head set (neck seam)
    views = views_for(sex, z_neck, m["nape"])
    chin_undrop(m, views)
    print(f"   neck seam z {z_neck:.1f} cm, nape hairline z {m['nape'] or 0:.1f} cm", flush=True)
    n_main = len(views)
    views += hand_views(sex, m)
    views += foot_views(sex, m)
    skin_tris = m["mat"] < len(SETS)                              # the skin (not the eyeballs, brow cards)
    no_arm_tris = skin_tris & ~(m["arm"][m["tris"]].mean(1) > 0.5)
    valid0 = {v.name: v.valid for v in views[:n_main]}

    def prepare(v):
        v.valid = valid0[v.name]
        if v.name == "side_t":                                     # the arms are raised: they hide nothing
            v.build_zbuffer(m, m["tris"][no_arm_tris])
            v.no_arm = True
            v.build_t_arm_mask(m)
        else:
            v.build_zbuffer(m, m["tris"][skin_tris])
        if v.name == "side" and m["arm"].any():
            print(f"   {v.name}: arm mask {100 * (v.build_arm_mask(m) > 0.5).mean():.1f}% of the photo", flush=True)
    for v in views[:n_main]:
        prepare(v)
    shifted, hem = register_hem(m, views[:n_main])
    if hem is not None:                                            # the boxers' waistband likewise
        shifted |= register_waist(m, views[:n_main])
    else:                                                          # the briefs: round the hip
        shifted |= register_hips(m, views[:n_main])
    for v in views[:n_main]:
        if v.name in shifted:                                      # projection changed: depth and masks again
            prepare(v)
    print(f"{sex}: {len(views)} photos, z-buffers done", flush=True)
    texels, islands, points, normals, forearm = {}, {}, {}, {}, {}
    for si, name in enumerate(SETS):
        tri_id, bary = rasterize_uv(m, si, RES, margin=UV_MARGIN)
        sel, P, N, arm = texel_points(m, tri_id, bary)
        a_, b_ = PALM_FOREARM
        forearm[name] = arm * np.clip((b_ - m["_hand_t"]) / (b_ - a_), 0, 1)
        samples = [v.sample(P, N, tol=1.0 if v.weight == 1 else 0.4, arm=arm, arm_w=m["_arm_t"], hand=m["_hand_t"], thumb=m["_thumb_t"],
                            foot=m["_foot_t"], ball=m["_ball_t"], outer=m["_outer_t"]) for v in views]
        if name == "Body":                                         # (OCC_BLEND)
            top = m["P"][:, 2].max()
            upper = smooth(OCC_ABOVE * top, (OCC_ABOVE + 0.05) * top, P[:, 2])
            for k, v in enumerate(views):
                if v.weight == 1 and (v.occluded & (upper > 0)).any():
                    fade = occlusion_fade(P, v.occluded & (upper > 0), OCC_BLEND, (m["P"].min(0), m["P"].max(0)))
                    samples[k] = (samples[k][0], samples[k][1] * (1 - (1 - fade) * upper), samples[k][2])
        # where the side photo's arm hides the body (side of the torso, outer thigh), the front / back photos see it
        # only at grazing angles (shaded, darker): leave it to the fill from the surrounding side-photo skin
        hidden = np.zeros(len(P))
        for v in views:
            if v.arm_mask is not None:
                sideways = np.clip((np.abs(N @ v.d) - 0.2) / 0.5, 0, 1)   # chest / back: the front / back photos
                hidden = np.maximum(hidden, v.arm_mask_at(P, N, m["_arm_t"]) * sideways)
        # a gradual photo -> fill transition: smoothed over HIDE_BLEND cm over the skin (in 3D, so the same either
        # side of the UV seams: on the texture it left an edge along the seam at the back of the shoulder), and grown
        # so it still covers the masked area fully
        hidden = np.clip(2 * voxel_blur(P, hidden, HIDE_BLEND / 2, (m["P"].min(0), m["P"].max(0))), 0, 1)
        # where the T-pose side photo sees that skin (the outer thigh), the front / back photos stay (their
        # grazing-angle shading is divided out below): cutting them out along the hand's outline left a hard
        # vertical seam down the thigh. Elsewhere under the mask (the inner thighs, which no photo sees well: the
        # front / back ones only edge-on, at the crease between the legs) they stay out
        names = [v.name for v in views]
        if "side_t" in names:
            hidden = hidden * (1 - np.clip(samples[names.index("side_t")][1] / 0.1, 0, 1))
        samples = [(c, w * (1 - hidden) if v.weight == 1 and v.name != "side_t" else w, zf)
                   for v, (c, w, zf) in zip(views, samples)]
        if name == "Body":
            samples = hip_seams(P, arm, views, samples)
        if "hand_thumb" in names:                                  # the thumb photo has the thumb to itself
            own = np.clip(samples[names.index("hand_thumb")][1] / (THUMB_OWN * CLOSEUP_WEIGHT), 0, 1)
            samples = [(c, w if v.name == "hand_thumb" else w * (1 - own), zf) for v, (c, w, zf) in zip(views, samples)]
        mz = np.maximum(mouth_zone(face, P), nose_zone(sex, face, P))
        samples = [(c, w * (1 - mz) if abs(v.d[0]) > 0.5 else w, zf) for v, (c, w, zf) in zip(views, samples)]
        # shading baked into the full-body photos: skin turned away from the camera is darker (flanks in the front
        # photo, the front of the torso in the side photo), so photos disagree where they meet. Per photo, divide out
        # the median brightness by viewing angle, relative to skin facing the camera. Likewise the back of the hand
        # close-up (darker towards the sides of the fingers, it left a dark band along the index finger's side where it
        # blends with the thumb-side photo), and the palm close-up on the fingers only (darker towards their sides, an
        # edge between the palm side and the sides of the fingers; on the palm, its pads at the finger roots, turned
        # away, came out pale); on the inner forearm too, after the colour matching (PALM_FOREARM)
        for k, v in enumerate(views):
            if v.weight == 1 or v.name == "hand_back":
                c, w, zf = samples[k]
                samples[k] = (c / angle_shading(v, P, N, c, w, f"{sex} {name} {v.name}")[:, None], w, zf)
            elif v.name == "hand_palm" and name == "Body":
                c, w, zf = samples[k]
                fg = np.clip((m["_fingers_t"] - 0.3) / 0.4, 0, 1)
                f = 1 / angle_shading(v, P, N, c, w, f"{sex} {name} {v.name} (fingers)", only=fg > 0.5)
                f = np.minimum(f, PALM_FINGER_MAX)
                samples[k] = (c * (1 + (f - 1) * fg)[:, None], w, zf)
        texels[name] = (sel, samples, nostril_ring(m, P) if name == "Head" else None, (tri_id[sel], bary[sel]))
        points[name] = (P, arm)
        normals[name] = N
        islands[name] = uv_islands(m, si, tri_id)
        if name == "Head":
            shade = nostril_shade(m, P, N, face)
    # colour matching. Body photos (same studio): the median skin colour of each photo to the front one's. Close-ups:
    # median ratio to the front photo where both see the face, side close-up chained to the front close-up.
    idx = {v.name: i for i, v in enumerate(views)}
    med = {v.name: skin_median(v.img, v.valid) for v in views if v.weight == 1}
    gains = {n: med["front"] / med[n] for n in med}
    for a, b in (("head_front", "front"), ("head_side", "side")):
        ca, cb = [], []
        for name in SETS:
            sel, samples = texels[name][:2]
            (xa, wa, _), (xb, wb, _) = samples[idx[a]], samples[idx[b]]       # height limits ignored here
            both = (wa > 0.3 * views[idx[a]].weight) & (wb > 0.3 * views[idx[b]].weight)
            ca.append(xa[both]); cb.append(xb[both])
        ca, cb = np.concatenate(ca), np.concatenate(cb)
        gains[a] = np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b]
        print(f"   colour match {a} -> {b}: {len(ca)} texels", flush=True)
    # the back of the hand: to the full-body photo seeing most of it; the palm (no overlap with any other photo):
    # the same session's colour as the back of the hand
    best = None
    for b in ("front", "side", "back"):
        ca, cb = [], []
        for name in SETS:
            sel, samples = texels[name][:2]
            (xa, wa, _), (xb, wb, _) = samples[idx["hand_back"]], samples[idx[b]]
            both = (wa > 0.3 * CLOSEUP_WEIGHT) & (wb > 0.3)
            ca.append(xa[both]); cb.append(xb[both])
        ca, cb = np.concatenate(ca), np.concatenate(cb)
        if len(ca) > 200 and (best is None or len(ca) > best[0]):
            best = (len(ca), b, np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b])
    gains["hand_back"] = best[2] if best else gains["front"]
    print(f"   colour match hand_back -> {best[1] if best else 'none'}: {best[0] if best else 0} texels", flush=True)
    # the palm (and the inner forearm): where another photo sees the same skin at a steeper angle (the hand's and
    # the forearm's edges); else the back of the hand's colour
    best = None
    for b in ("hand_back", "front", "side", "back"):
        ca, cb = [], []
        for name in SETS:
            sel, samples = texels[name][:2]
            (xa, wa, _), (xb, wb, _) = samples[idx["hand_palm"]], samples[idx[b]]
            both = (wa > 0.2 * CLOSEUP_WEIGHT) & (wb > 0.05 * views[idx[b]].weight)
            ca.append(xa[both]); cb.append(xb[both])
        ca, cb = np.concatenate(ca), np.concatenate(cb)
        if len(ca) > 200 and (best is None or len(ca) > best[0]):
            best = (len(ca), b, np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b])
    gains["hand_palm"] = best[2] if best else gains["hand_back"]
    print(f"   colour match hand_palm -> {best[1] if best else 'hand_back'}: {best[0] if best else 0} texels", flush=True)
    # the thumb side: to whichever photo shares most of its skin (the back of the hand, the palm, the full-body shots)
    if "hand_side" in idx:
        best = None
        for b in ("hand_back", "hand_palm", "front", "side", "back"):
            ca, cb = [], []
            for name in SETS:
                sel, samples = texels[name][:2]
                (xa, wa, _), (xb, wb, _) = samples[idx["hand_side"]], samples[idx[b]]
                both = (wa > 0.2 * CLOSEUP_WEIGHT) & (wb > 0.05 * views[idx[b]].weight)
                ca.append(xa[both]); cb.append(xb[both])
            ca, cb = np.concatenate(ca), np.concatenate(cb)
            if len(ca) > 200 and (best is None or len(ca) > best[0]):
                best = (len(ca), b, np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b])
        gains["hand_side"] = best[2] if best else gains["hand_back"]
        if "hand_thumb" in idx:                                    # the same photo
            gains["hand_thumb"] = gains["hand_side"]
        print(f"   colour match hand_side -> {best[1] if best else 'hand_back'}: {best[0] if best else 0} texels", flush=True)
    # the foot close-up: to the full-body side photo (which sees the outer side too); the inner side, same photo
    if "foot_side" in idx:
        best = None
        for b in ("side", "front", "back"):
            ca, cb = [], []
            for name in SETS:
                sel, samples = texels[name][:2]
                (xa, wa, _), (xb, wb, _) = samples[idx["foot_side"]], samples[idx[b]]
                both = (wa > 0.3 * CLOSEUP_WEIGHT) & (wb > 0.3)
                ca.append(xa[both]); cb.append(xb[both])
            ca, cb = np.concatenate(ca), np.concatenate(cb)
            if len(ca) > 200 and (best is None or len(ca) > best[0]):
                best = (len(ca), b, np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b])
        gains["foot_side"] = best[2] if best else gains["side"]
        gains["foot_side_in"] = gains["foot_side"]
        print(f"   colour match foot_side -> {best[1] if best else 'side'}: {best[0] if best else 0} texels", flush=True)
    if "foot_top" in idx:
        best = None
        for b in ("foot_side", "front", "side"):      # the side close-up first (the same session's light)
            if b not in idx or best is not None:
                continue
            ca, cb = [], []
            for name in SETS:
                sel, samples = texels[name][:2]
                (xa, wa, _), (xb, wb, _) = samples[idx["foot_top"]], samples[idx[b]]
                both = (wa > 0.2 * CLOSEUP_WEIGHT) & (wb > 0.05 * views[idx[b]].weight)
                ca.append(xa[both]); cb.append(xb[both])
            ca, cb = np.concatenate(ca), np.concatenate(cb)
            if len(ca) > 200 and (best is None or len(ca) > best[0]):
                best = (len(ca), b, np.median(cb, 0) / np.maximum(np.median(ca, 0), 1e-6) * gains[b])
        gains["foot_top"] = best[2] if best else gains["front"]
        print(f"   colour match foot_top -> {best[1] if best else 'front'}: {best[0] if best else 0} texels", flush=True)
    print("   gains: " + ", ".join(f"{n} {np.round(g, 2)}" for n, g in gains.items()), flush=True)
    if "hand_side" in idx:                                     # the side photo to the back / palm photo, locally
        for name in SETS:
            sel, samples = texels[name][:2]
            if (samples[idx["hand_side"]][1] > 1e-4).any():
                c, w, zf = samples[idx["hand_side"]]
                c = c * side_match(points[name][0], views, samples, gains, name)
                w = w * views[idx["hand_side"]].off_palm_factor(points[name][0], normals[name])
                samples[idx["hand_side"]] = (c, w, zf)
    if "hand_thumb" in idx:                                    # the thumb photo to the photos round it, at its edge
        for name in SETS:
            sel, samples = texels[name][:2]
            if (samples[idx["hand_thumb"]][1] > 1e-4).any():
                c, w, zf = samples[idx["hand_thumb"]]
                samples[idx["hand_thumb"]] = (c * thumb_match(points[name][0], views, samples, gains, name), w, zf)
    # the inner forearm: the palm photo's shading by viewing angle divided out there, and its colour matched to the
    # full-body photos' on the rest of the forearm (the palm's gain is matched at the forearm's and the hand's edges,
    # where it is shaded darker: the middle of the inner forearm came out brighter than the outer forearm)
    ip = idx["hand_palm"]
    for name in SETS:
        sel, samples = texels[name][:2]
        fa = forearm[name]
        c, w, zf = samples[ip]
        if not (fa > 0.99).any() or not (w[fa > 0.99] > 1e-4).any():
            continue
        f = 1 / angle_shading(views[ip], points[name][0], normals[name], c, w, f"{sex} {name} hand_palm (forearm)",
                              only=fa > 0.99)
        c = c * (1 + (np.minimum(f, PALM_FINGER_MAX) - 1) * fa)[:, None]
        wp = w * zf
        wo = sum(samples[idx[n]][1] * samples[idx[n]][2] for n in ("front", "side", "back"))
        own = (wp > 0.9 * (wp + wo)) & (wp > 1e-4) & (fa > 0.99)
        if own.sum() < 200:
            continue
        P = points[name][0]
        z0, z1 = np.percentile(P[own, 2], [5, 95])
        acc = sum(samples[idx[n]][0] * gains[n] * (samples[idx[n]][1] * samples[idx[n]][2])[:, None]
                  for n in ("front", "side", "back"))
        oth = (wo > 0.05) & (wp < 0.1 * (wp + wo)) & (fa > 0.99) & (P[:, 2] > z0) & (P[:, 2] < z1)
        if oth.sum() < 200:
            continue
        r = np.median(acc[oth] / wo[oth, None], 0) / np.maximum(np.median(c[own] * gains["hand_palm"], 0), 1e-6)
        samples[ip] = (c * (1 + (r - 1) * fa[:, None]), w, zf)
        print(f"   palm forearm match {name}: {own.sum()} / {oth.sum()} texels, ratio {np.round(r, 2)}", flush=True)
    # close-ups fade in gradually where they meet the full-body photos or the fill (their weight, CLOSEUP_WEIGHT x the
    # full-body photos', made a sharp edge): the palm photo on the forearm, the head close-ups on the neck, the upper
    # back and chest and the shoulders
    others = [k for k, v in enumerate(views) if v.weight == 1]
    pts = {n: points[n][0] for n in SETS}
    smp = {n: texels[n][1] for n in SETS}
    if "back" in idx:              # the back photo's edge round the neck eased in (it ended within a few mm: a line)
        a_, b_ = BACK_FEATHER_Z
        reg_b = {n: np.clip(np.minimum(pts[n][:, 2] - z_neck - a_, z_neck + b_ - pts[n][:, 2]) / 2, 0, 1) for n in SETS}
        new = feather_edge(pts, smp, idx["back"], reg_b, BACK_FEATHER, (m["P"].min(0), m["P"].max(0)))
        for n in SETS: c, w, zf = smp[n][idx["back"]]; smp[n][idx["back"]] = (c, new[n], zf)
    if "head_side" in idx and "head_front" in idx:   # the side close-up's edge under the jaw eased in (SIDE_FEATHER)
        z0, z1 = z_neck + SIDE_MATCH_Z[0], face["lip_line"] - SIDE_MATCH_Z[1]
        reg_m = np.concatenate([np.clip(np.minimum(pts[n][:, 2] - z0, z1 - pts[n][:, 2]) / 2, 0, 1) for n in SETS])
        reg_m = reg_m * reg_m * (3 - 2 * reg_m)                      # (eased smoothly)
        corr = edge_match(pts, smp, idx["head_front"], [idx["head_side"]], gains, [v.name for v in views],
                          (m["P"].min(0), m["P"].max(0)), reg_m, f"{sex} head_front to head_side")
        for n in SETS:
            c, w, zf = smp[n][idx["head_front"]]
            smp[n][idx["head_front"]] = (c * corr[n], w, zf)
        z0, z1 = z_neck + SIDE_FEATHER_Z[0], face["lip_line"] - SIDE_FEATHER_Z[1]
        ks_, kf_ = idx["head_side"], idx["head_front"]
        sub = {n: (pts[n][:, 2] > z0) & (pts[n][:, 2] < z1) for n in SETS}
        Ps = np.concatenate([pts[n][sub[n]] for n in SETS])
        if len(Ps) > 100:
            ws_ = np.concatenate([smp[n][ks_][1][sub[n]] for n in SETS])
            wf_ = np.concatenate([smp[n][kf_][1][sub[n]] for n in SETS])
            tot = ws_ + wf_
            sh = np.where(tot > 1e-6, ws_ / np.maximum(tot, 1e-6), 0.0)
            box = (Ps.min(0), Ps.max(0))
            hv = (tot > 1e-6).astype(np.float64)
            vb_ = lambda v: voxel_blur(Ps, v * hv, SIDE_FEATHER, box, vox=0.25) / np.maximum(
                voxel_blur(Ps, hv, SIDE_FEATHER, box, vox=0.25), 1e-6)
            # the share smoothed, then 0 at the side close-up's edge and 1 at the front one's (how far in from where
            # each has no weight): continuous at both
            e_s = np.clip(2 * vb_((ws_ > 1e-6).astype(np.float64)) - 1, 0, 1) * (ws_ > 1e-6)
            e_f = np.clip(2 * vb_((wf_ > 1e-6).astype(np.float64)) - 1, 0, 1) * (wf_ > 1e-6)
            eased = 1 - (1 - vb_(sh) * e_s) * e_f
            reg_s = np.clip(np.minimum(Ps[:, 2] - z0, z1 - Ps[:, 2]) / 2, 0, 1)
            reg_s = reg_s * reg_s * (3 - 2 * reg_s)                  # (eased smoothly: linearly, a line where full)
            sh2 = sh + (eased - sh) * reg_s
            cut = np.cumsum([sub[n].sum() for n in SETS])[:-1]
            for n, a2, t2 in zip(SETS, np.split(sh2, cut), np.split(tot, cut)):
                c, w, zf = smp[n][ks_]; w = w.copy(); w[sub[n]] = a2 * t2; smp[n][ks_] = (c, w, zf)
                c, w, zf = smp[n][kf_]; w = w.copy(); w[sub[n]] = (1 - a2) * t2; smp[n][kf_] = (c, w, zf)
            print(f"   side close-up's edge under the jaw: {(np.abs(sh2 - sh) > 0.02).sum()} texels eased", flush=True)
    # the head close-ups together (each on its own, both were cut to the same weight on the face where no full-body
    # photo is: a lighter strip down the chin where only the front one sees, and patches under the jaw)
    for vns, fade, region in ((("hand_palm",), PALM_FOREARM_FADE, forearm),
                              (("head_front", "head_side"),
                               {n: HEAD_FADE + (HEAD_FADE_FRONT - HEAD_FADE) * np.clip(-normals[n][:, 1], 0, 1)
                                for n in SETS}, None)):
        ks = [idx[vn] for vn in vns if vn in idx]
        if ks:
            # the head close-ups: against the full-body photos only (given way to the fill on the neck, its colour and
            # copied detail showed: streaks behind the ear and on the chin, the side of the neck washed out)
            new = fade_in_share(pts, smp, ks, others, region or {n: 1.0 for n in SETS}, fade,
                                (m["P"].min(0), m["P"].max(0)), to_fill=region is not None,
                                hole=HEAD_FADE_HOLE if region is None else 0.0)
            for k in ks:
                for n in SETS:
                    c, w, zf = smp[n][k]
                    smp[n][k] = (c, new[k][n], zf)
    # where the head close-ups meet the full-body photos without overlapping (at the sides of the back of the neck the
    # back photo's outline, eroded, leaves a gap only the side close-up sees: a line where the two met), their colour
    # is matched to the full-body photos' next to them: on the body and the neck, up to HEAD_FADE_TOP above the seam
    a_, b_ = HEAD_FADE_TOP
    reg = np.concatenate([np.clip((z_neck + b_ - pts[n][:, 2]) / (b_ - a_), 0, 1) for n in SETS])
    # (the side close-up only: the front one, matched to the front photo at the neck, came out lighter from under the
    # lower lip over the chin and under the jaw; it fades into the front photo gradually anyway)
    for vn in ("head_side",):
        if vn in idx:
            corr = edge_match(pts, smp, idx[vn], others, gains, [views[j].name for j in range(len(views))],
                              (m["P"].min(0), m["P"].max(0)), reg, f"{sex} {vn}")
            for n in SETS:
                c, w, zf = smp[n][idx[vn]]
                smp[n][idx[vn]] = (c * corr[n], w, zf)
    # pass 1: the photos' colour per texel and its weight (soft-edged towards the unseen texels)
    seen_col, seen_w, seen_frac = {}, {}, {}
    for name in SETS:
        sel, samples, ring = texels[name][:3]
        acc = np.zeros((sel.sum(), 3))
        wsum = np.zeros(sel.sum())
        for v, (c, w, zf) in zip(views, samples):
            acc += c * gains[v.name] * (w * zf)[:, None]
            wsum += w * zf
        seen = wsum > 1e-4
        tmp = np.zeros((sel.sum(), 3))
        tmp[seen] = acc[seen] / wsum[seen, None]
        thr = SEEN_W
        if name == "Body":                                    # (ARMPIT_SEEN)
            a_, r_ = ARMPIT_SEEN
            bv = (m["arm"] > 0.3) & (m["arm"] < 0.7)
            Pt, near = points[name][0], np.zeros(sel.sum())
            for sd in (-1, 1):
                q = m["P"][bv & (m["P"][:, 0] * sd > 0)]
                if len(q):
                    ap = q[np.argmin(q[:, 2])]
                    print(f"   {name}: armpit at {np.round(ap, 1)} cm", flush=True)
                    near = np.maximum(near, 1 - smooth(r_ * 0.6, r_, np.linalg.norm(Pt - ap, axis=1)))
            thr = SEEN_W * (1 - (1 - a_) * near)
        w_t = np.clip(wsum / thr, 0, 1) * seen                # weakly seen texels blend into the fill
        if name == "Head" and shade is not None:              # the nostrils at the photos' size (the cavities
            skin = np.median(tmp[ring & seen], 0)             # are tiny: kept out of the soft edge)
            dark = skin * np.array(NOSTRIL_DARK)
            tmp = np.where(seen[:, None], tmp * (1 - shade[:, None]) + dark * shade[:, None], dark)
            w_t = np.maximum(w_t, shade)
            print(f"   {name}: nostril shading on {(shade > 0.05).sum()} texels", flush=True)
        # shadowed skin along the fill in the groin (SHADOW_*): over the fill
        if name == "Body" and hem is not None:
            dens = texel_density(m, SETS.index(name), RES)
            ins = sel.astype(np.float64)

            def blur(a, cm):
                r = max(int(round(cm / 2 * dens)), 1)
                for _ in range(2):
                    a = iu.box_blur(a, r)
                return a
            img = np.zeros((RES, RES)); img[sel] = (w_t < 0.5)
            near = np.clip(blur(img * ins, SHADOW_EDGE) / np.maximum(blur(ins, SHADOW_EDGE), 1e-6) * 8, 0, 1)[sel]
            lum = np.zeros((RES, RES)); lum[sel] = tmp @ np.array([0.3, 0.59, 0.11])
            good = np.zeros((RES, RES)); good[sel] = w_t > 0.9
            ref = (blur(lum * good, SHADOW_REF) / np.maximum(blur(good, SHADOW_REF), 1e-6))[sel]
            loc = (blur(lum * good, 0.3) / np.maximum(blur(good, 0.3), 1e-6))[sel]   # broad shadows, not hairs
            wide = (blur(lum * good, 1.2) / np.maximum(blur(good, 1.2), 1e-6))[sel]
            a, b = SHADOW_LEVEL
            P = points[name][0]
            dz = P[:, 2] - hem[0](P)
            zone = (np.clip(np.minimum(dz - SHADOW_ZONE[0], SHADOW_ZONE[1] - dz) / 2, 0, 1)
                    * np.clip((hem[1] - np.abs(P[:, 0])) / 2, 0, 1))
            hb = 1 - np.clip(np.maximum(SHADOW_HEM[0] - dz, dz - SHADOW_HEM[1]) / 0.7, 0, 1)
            loc = loc * (1 - hb) + wide * hb
            dark = np.clip((a * ref - loc) / np.maximum(b * ref, 1e-6), 0, 1) * near * zone
            w_t = w_t * (1 - dark)
            print(f"   {name}: shadowed skin along the fill on {(dark > 0.1).sum()} texels", flush=True)
        # a soft edge: the photo weight fades out over EDGE_SOFT cm towards the unseen texels (within the islands)
        wgt = np.zeros((RES, RES))
        wgt[sel] = w_t
        r = max(int(round(EDGE_SOFT * texel_density(m, SETS.index(name), RES) / 2)), 1)
        ins = sel.astype(np.float64)
        b = wgt
        for _ in range(2):
            b = iu.box_blur(b * ins, r) / np.maximum(iu.box_blur(ins, r), 1e-6)
        soft = (wgt * np.clip(2 * b - 0.5, 0, 1))[sel]
        if name == "Head" and shade is not None:
            soft = np.maximum(soft, shade)
        seen_col[name], seen_w[name], seen_frac[name] = tmp, soft, (seen.mean(), (w_t <= 0.5).mean(), w_t)
    # the back photo's border round the neck: a narrow darker line where the side photos take over (its outline
    # shaded, the side close-up's shadowed back of the neck), and the photos' edge to the fill there (the side
    # close-up's outline shaded), and the skin the photos see only edge-on (under the jaw: a lighter band along it, the
    # lit jaw at the photos' outline): evened out with the skin around it (BORDER_LIFT)
    if "back" in idx:
        kb = idx["back"]
        sub = {n: np.abs(points[n][0][:, 2] - z_neck - sum(BORDER_LIFT_Z) / 2) < (BORDER_LIFT_Z[1] - BORDER_LIFT_Z[0]) / 2
               for n in SETS}
        Ps = np.concatenate([points[n][0][sub[n]] for n in SETS])
        if len(Ps) > 100:
            sb, Ls, ok, fc = [], [], [], []
            for n in SETS:
                smp_ = texels[n][1]
                ws = sum(s_[1] * s_[2] for s_ in smp_)
                sb.append((smp_[kb][1] * smp_[kb][2] / np.maximum(ws, 1e-9))[sub[n]])
                fac = sum(s_[1] * s_[2] * np.clip(-(normals[n] @ v.d), 0, 1) for v, s_ in zip(views, smp_))
                fc.append((fac / np.maximum(ws, 1e-9))[sub[n]])     # how squarely the photos it has see it
                Ls.append((seen_col[n] @ np.array([0.3, 0.59, 0.11]))[sub[n]])
                ok.append((seen_frac[n][2] > 0.5)[sub[n]])
            sb, Ls, ok, fc = (np.concatenate(sb), np.concatenate(Ls), np.concatenate(ok).astype(np.float64),
                              np.concatenate(fc))
            box = (Ps.min(0), Ps.max(0))
            vb = lambda v, r: voxel_blur(Ps, v, r, box, vox=min(r, 0.5))
            sm = vb(ok, 0.5)                               # and where the photos give way to the fill
            edge = ((sb > 0.05) & (sb < 0.95)) | ((sm > 0.05) & (sm < 0.95)) | ((fc < BORDER_GRAZE) & (ok > 0))
            band = np.clip(3 * vb(edge.astype(np.float64), BORDER_LIFT[0]), 0, 1)
            band *= np.clip(np.minimum(Ps[:, 2] - z_neck - BORDER_LIFT_Z[0], z_neck + BORDER_LIFT_Z[1] - Ps[:, 2]) / 2, 0, 1)
            fine = vb(Ls * ok, BORDER_LIFT[1]) / np.maximum(vb(ok, BORDER_LIFT[1]), 1e-6)
            wide = vb(Ls * ok, BORDER_LIFT[2]) / np.maximum(vb(ok, BORDER_LIFT[2]), 1e-6)
            lift = 1 + (np.clip(wide / np.maximum(fine, 1e-6), 1 / BORDER_LIFT_MAX, BORDER_LIFT_MAX) - 1) * band
            for n, l_ in zip(SETS, np.split(lift, np.cumsum([sub[n].sum() for n in SETS])[:-1])):
                print(f"   {n}: back photo border, {(np.abs(l_ - 1) > 0.02).sum()} texels evened out ({l_.min():.2f}-{l_.max():.2f})", flush=True)
                seen_col[n][sub[n]] *= l_[:, None]
    # under the chin and the jaw: the photos see the jaw's underside edge-on, their jaw outline and its shadow
    # stretched over it (a darker orange-brown band, sharp-edged against a lighter crescent where it turns into the
    # throat, from jaw to jaw): there the colour smoothed, its fine detail kept faint (UNDER_JAW)
    sub = {n: (points[n][0][:, 2] > z_neck - 4) & (points[n][0][:, 2] < z_neck + 14) & (points[n][0][:, 1] < 2)
           for n in SETS}
    under_grain = None
    Ps = np.concatenate([points[n][0][sub[n]] for n in SETS])
    if len(Ps) > 100:
        Nz = np.concatenate([normals[n][:, 2][sub[n]] for n in SETS])
        ok = np.concatenate([(seen_frac[n][2] > 0.5)[sub[n]] for n in SETS]).astype(np.float64)
        cols = np.concatenate([seen_col[n][sub[n]] for n in SETS])
        box = (Ps.min(0), Ps.max(0))
        vb = lambda v, r: voxel_blur(Ps, v, r, box, vox=min(r / 2, 0.5))
        a_, b_, r_f, r_w, mx = UNDER_JAW
        a_, b_ = UNDER_JAW_FACING.get(sex, (a_, b_))
        under = (-Nz > (a_ + b_) / 2).astype(np.float64)
        shelf = (vb(under, 1.5) > 0.6).astype(np.float64)              # the underside (not the lips' or the nose's)
        # only the skin facing down (the chin's front, the jaw line, the throat and its Adam's apple keep their shape)
        mask_g = np.clip(4 * vb(shelf, 1.0), 0, 1) * np.clip((-Nz - a_) / (b_ - a_), 0, 1)
        mask = np.clip(2 * vb(mask_g, UNDER_JAW_SOFT) / np.maximum(vb(np.ones(len(Ps)), UNDER_JAW_SOFT), 1e-6),
                       0, 1) * ok                                      # (UNDER_JAW_SOFT: outwards only)
        nf, nw = np.maximum(vb(ok, r_f), 1e-6), np.maximum(vb(ok, r_w), 1e-6)
        new, det = np.empty_like(cols), np.empty_like(cols)
        for c in range(3):
            fine = vb(cols[:, c] * ok, r_f) / nf
            new[:, c] = vb(cols[:, c] * ok, r_w) / nw
            det[:, c] = np.clip(cols[:, c] / np.maximum(fine, 1e-6), 1 - mx, 1 + mx)
        if "Head" in SETS:                                             # the chin's grain instead (CHIN_GRAIN)
            off = sum(sub[n].sum() for n in SETS[:SETS.index("Head")])
            hsl = slice(off, off + sub["Head"].sum())
            uh = np.zeros(texels["Head"][0].sum()); uh[sub["Head"]] = (mask_g * ok)[hsl]  # (not eased out)
            g = chin_grain(sex, texels["Head"][0], seen_col["Head"], points["Head"][0], normals["Head"],
                           seen_frac["Head"][2] > 0.5, face["lip_line"], z_neck,
                           texel_density(m, SETS.index("Head"), RES), uh)
            if g is not None:                                         # (on the final texture: also where only
                det[hsl] = 1.0                                        # the fill reaches)
                under_grain = g
        new *= det
        new = cols + (new - cols) * mask[:, None]
        c_n, c_f, c_w, c_mx = UNDER_JAW_CREASE                       # the chin's shadow on the throat
        under_m = (mask_g > 0.5).astype(np.float64)
        near = np.clip(3 * vb(under_m, c_n), 0, 1) * (1 - mask_g) * ok
        # only below the underside (the throat): above it, the chin's front and the jaw's side, the stubble's shadow
        # along the jaw's edge (darker than the skin around) is the photos' own, it came out lightened, a grey band
        z_u = vb(Ps[:, 2] * under_m, c_n) / np.maximum(vb(under_m, c_n), 1e-6)
        near = near * np.clip((z_u - Ps[:, 2]) / 0.3 + 0.5, 0, 1)
        lum = new @ np.array([0.3, 0.59, 0.11])
        fine = vb(lum * ok, c_f) / np.maximum(vb(ok, c_f), 1e-6)
        wide = vb(lum * ok, c_w) / np.maximum(vb(ok, c_w), 1e-6)
        t_ = np.clip((wide / np.maximum(fine, 1e-6) - 1) / c_mx, 0, 1) * near
        nw_ = np.maximum(vb(ok, c_w), 1e-6)
        wcol = np.stack([vb(new[:, c] * ok, c_w) / nw_ for c in range(3)], 1)
        new = new * (1 - t_[:, None]) + np.maximum(wcol, new) * t_[:, None]
        print(f"   under the jaw: {(t_ > 0.05).sum()} texels of the chin's shadow evened out", flush=True)
        if under_grain is not None:                                    # (the grain also on the evened-out shadow)
            mg = np.zeros(len(under_grain)); mg[sub["Head"]] = np.maximum(mask_g, t_)[hsl]
            under_grain = (1 + (under_grain - 1) * mg[:, None], mg)
        for n, c_, n_ in zip(SETS, np.split(new, np.cumsum([sub[n].sum() for n in SETS])[:-1]),
                             np.split(mask, np.cumsum([sub[n].sum() for n in SETS])[:-1])):
            print(f"   {n}: under the jaw, {(n_ > 0.02).sum()} texels smoothed", flush=True)
            seen_col[n][sub[n]] = c_
    if "Head" in SETS:                                                 # beside the mouth's corners (MOUTH_SIDE_LIFT)
        lift = mouth_side_lift(face, points["Head"][0], seen_col["Head"], seen_frac["Head"][2] > 0.5)
        seen_col["Head"] = seen_col["Head"] * lift
        print(f"   beside the mouth's corners: {(lift[:, 0] > 1.02).sum()} texels lifted (up to {lift.max():.2f})",
              flush=True)
    # the fill colour on the mesh (continuous across the UV seams): per vertex the photos' colour of the texels
    # around it, diffused over the skin's edges to the vertices no photo sees
    fill_v = vertex_fill(m, {n: texels[n][3] for n in SETS}, seen_col, seen_w)
    # pass 2: photo colour blended into the fill by its weight, skin detail on the fill, padding
    for name in SETS:
        sel = texels[name][0]
        t, bary = texels[name][3]
        tmp, w = seen_col[name], seen_w[name]
        fill = (fill_v[m["tris"][t]] * bary[:, :, None]).sum(1)
        col = np.zeros((RES, RES, 3))
        plain = np.zeros((RES, RES))
        hemw = np.zeros((RES, RES))
        nodet = np.zeros((RES, RES))                          # the free thumb's fill: plain (THUMB_PLAIN)
        nodet[sel] = smooth(*THUMB_PLAIN, (m["thumb"][m["tris"][t]] * bary).sum(1))
        hemx = np.zeros((RES, RES), bool)
        if name == "Body" and hem is not None:                # the hem round the inner thighs (hem_fill)
            hf = hem_fill(*points[name], tmp, w, hem)
            if hf is not None:
                hemw[sel], hemx[sel] = hf[3], hf[4]           # its own texture: no mirrored fill detail
                c = hf[1] * (1 - hf[6][:, None]) + hf[1] * fill / np.maximum(hf[5], 1e-6) * hf[6][:, None]
                fill = fill * (1 - hf[0][:, None]) + c * hf[0][:, None]
                fill = fill * (1 + (hf[2] - 1) * hf[3][:, None])
        cs = None
        if name == "Body" and sex in STRIP:                   # the fabric strip between the legs (crotch_strip)
            cs = crotch_strip(sex, points[name][0], normals[name], tmp, w)
            if cs is not None:
                fill = fill * (1 - cs[0][:, None]) + cs[1] * cs[0][:, None]
                hemw[sel] = np.maximum(hemw[sel], cs[2])      # fabric, deep walls: no mirrored skin detail
        grain = None
        if name == "Head" and under_grain is not None:       # the chin's grain under the jaw (CHIN_GRAIN)
            grain = np.ones((RES, RES, 3)); grain[sel] = under_grain[0]
            hemw[sel] = np.maximum(hemw[sel], under_grain[1])  # (instead of the mirrored detail)
        if name == "Body" and sex in BOTTOM_DETAIL:          # the inner thighs' fill: the view from below's grain
            ex = bottom_detail(sex)
            if ex is not None:
                P_, N_ = points[name][0], normals[name]
                sy, sz = BOTTOM_DETAIL[sex][2]
                z0, z1 = BOTTOM_DETAIL_Z
                inner = np.clip((-N_[:, 0] * np.sign(P_[:, 0]) - 0.2) / 0.3, 0, 1)    # facing the other thigh
                ww = (inner * np.clip((0.6 - w) / 0.3, 0, 1) * np.clip((P_[:, 2] - z0) / 3.0, 0, 1)
                      * np.clip((z1 - P_[:, 2]) / 1.0, 0, 1) * (np.abs(P_[:, 0]) < 12))
                if cs is not None:
                    ww = ww * (1 - cs[0])                     # (not the strip's fabric)
                mi = lambda t, n: np.where(np.mod(t, 2 * n) < n, np.mod(t, 2 * n), 2 * n - 1 - np.mod(t, 2 * n)).astype(int)
                r = np.ones(len(P_))
                for k, e in enumerate(ex):                    # (left / right thigh: its own in the photo)
                    h_, w_ = e.shape
                    v = e[mi((84.0 - P_[:, 2]) / sz, h_), mi((P_[:, 1] + 10.0) / sy, w_)]
                    r = np.where((P_[:, 0] > 0) if k == 0 else (P_[:, 0] <= 0), v, r)
                grain = np.ones((RES, RES)); grain[sel] = 1 + (r - 1) * ww
                hemw[sel] = np.maximum(hemw[sel], ww)         # (instead of the mirrored detail)
                print(f"   bottom view: inner-thigh grain on {(ww > 0.05).sum()} texels", flush=True)
        col[sel] = tmp * w[:, None] + fill * (1 - w[:, None])
        if name == "Body":                                    # the front of the feet: plain skin (FOOT_PLAIN)
            ps, pc = foot_plain(m, t, bary, col[sel])
            col[sel] = col[sel] * (1 - ps[:, None]) + pc * ps[:, None]
            plain[sel] = ps
        out = pull_push(col, sel.astype(np.float64))          # pads the islands for mipmapping
        if DETAIL:
            seen_img = np.zeros((RES, RES, 3)); seen_img[sel] = tmp
            w_img = np.zeros((RES, RES)); w_img[sel] = w
            det, n_det = fill_detail(seen_img, w_img, islands[name], texel_density(m, SETS.index(name), RES),
                                     hemx)
            keep = np.maximum(np.maximum(plain, hemw), nodet)[..., None]   # the plain feet, the drawn hem, the thumb
            out = out * (det * (1 - keep) + keep)
        if grain is not None:
            out = out * (grain if grain.ndim == 3 else grain[..., None])
            if DEBUG_SEEN:
                iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_{name}_detail.png"),
                            iu.downscale(np.clip((det - 1) * 2 + 0.5, 0, 1), 2))
            print(f"   {name}: skin detail on {n_det} filled texels", flush=True)
        frac_seen, frac_fill, w_t = seen_frac[name]
        if DEBUG_SEEN:                    # photo coverage: grey = weight from the photos, red = fill only
            dbg = np.zeros((RES, RES, 3))
            dbg[sel] = np.where((w_t > 0.5)[:, None], np.stack([w_t] * 3, 1) * 0.8, [[0.9, 0.1, 0.1]])
            iu.save_rgb(os.path.join(C.WORK, "renders", f"{sex}_{name}_seen.png"), iu.downscale(dbg, 2))
        path = os.path.join(TEX_DIR, f"{sex}_{name}_BaseColor.png")
        iu.save_rgb(path, lin_to_srgb(out))
        print(f"{sex} {name}: {sel.sum()} texels, {100 * frac_seen:.1f}% seen by a photo, {100 * frac_fill:.1f}% mostly "
              f"fill -> {path}", flush=True)
    eye_texture(sex, views[idx["head_front"]], gains["head_front"])
    mouth_texture(sex)
    json.dump({k: list(map(float, g)) for k, g in gains.items()}, open(os.path.join(C.WORK, f"{sex}_tex_gains.json"), "w"))
    lash_texture(sex, brow_texture(sex, gains["head_front"]))
    hair_texture(sex, m, gains)


def preview(sex):
    """textured mesh (flat, no lighting) from the photo directions next to the photos"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(os.path.join(C.OUTPUT, f"{sex}_base.blend")) as (src, dst):
        dst.objects = [f"{sex}_base"]
    ob = dst.objects[0]
    ob.modifiers.clear()
    ob.parent = None
    sc = bpy.context.scene
    sc.collection.objects.link(ob)
    for i, name in enumerate(SETS):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.join(TEX_DIR, f"{sex}_{name}_BaseColor.png"))
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(tex.outputs[0], em.inputs[0])
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs[0])
        ob.data.materials[i] = mat
    sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in
        bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    sc.view_settings.view_transform = "Standard"
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0.08, 0.08, 0.08)
    cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
    sc.render.film_transparent = False
    out_dir = os.path.join(C.WORK, "renders")
    import math
    panels = []
    for view, loc, rot in (("front", (0, -5, 0.89), (math.pi / 2, 0, 0)), ("side", (5, 0, 0.89), (math.pi / 2, 0, math.pi / 2)),
                           ("back", (0, 5, 0.89), (math.pi / 2, 0, math.pi))):
        rv = C.RefView(sex, view)
        sc.render.resolution_x, sc.render.resolution_y = rv.w_px, rv.h_px
        cam_data.ortho_scale = max(rv.w_px, rv.h_px) * rv.s * 0.01
        u = rv.u_of_col((rv.w_px - 1) / 2) * 0.01
        z = rv.z_of_row((rv.h_px - 1) / 2) * 0.01
        cam.location = {"front": (u, -5, z), "side": (5, u, z), "back": (-u, 5, z)}[view]
        cam.rotation_euler = rot
        p = os.path.join(out_dir, "_tex_tmp.png")
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        r = iu.load_rgb(p); os.remove(p)
        ph = load_photo(sex, view)[0]
        panels += [ph, r]
    hmax = max(x.shape[0] for x in panels)
    panels = [np.pad(x, ((0, hmax - x.shape[0]), (0, 0), (0, 0))) for x in panels]
    strip = np.concatenate([iu.downscale(x, 2) for x in panels], 1)
    iu.save_rgb(os.path.join(out_dir, f"{sex}_tex_body.png"), strip)
    # head: the bald close-ups' framing
    lm = json.load(open(os.path.join(C.WORK, f"{sex}_landmarks.json")))
    dbg = HEAD.head_model(sex, lm)["dbg"]
    H = lm["H"]
    fm, sm = dbg["front_map"], dbg["side_map"]
    panels = []
    for view in ("front", "side", "back"):
        ph = load_photo(sex, "head_%s_bald" % ("side" if view == "back" else view))[0]
        h, w = ph.shape[:2]
        sc.render.resolution_x, sc.render.resolution_y = w, h
        if view == "front":
            s_ = dbg["s_front"]
            u, z = ((w - 1) / 2 - fm["cx"]) * s_, H - ((h - 1) / 2 - fm["top"]) * s_
            cam.location, cam.rotation_euler = (u * 0.01, -5, z * 0.01), (math.pi / 2, 0, 0)
        else:
            s_ = dbg["s_side"]
            u = ((w - 1) / 2 - sm["off"]) * s_ + sm["yc"]
            z = H - ((h - 1) / 2 - sm["top"]) * s_
            if view == "back":
                cam.location, cam.rotation_euler = (0, 5, z * 0.01), (math.pi / 2, 0, math.pi)
            elif sm["flipped"]:
                cam.location, cam.rotation_euler = (-5, u * 0.01, z * 0.01), (math.pi / 2, 0, -math.pi / 2)
            else:
                cam.location, cam.rotation_euler = (5, u * 0.01, z * 0.01), (math.pi / 2, 0, math.pi / 2)
        cam_data.ortho_scale = max(w, h) * s_ * 0.01
        p = os.path.join(out_dir, "_tex_tmp.png")
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        r = iu.load_rgb(p); os.remove(p)
        panels += ([ph] if view != "back" else []) + [r]
    hmax = max(x.shape[0] for x in panels)
    panels = [np.pad(x, ((0, hmax - x.shape[0]), (0, 0), (0, 0))) for x in panels]
    iu.save_rgb(os.path.join(out_dir, f"{sex}_tex_head.png"), np.concatenate([iu.downscale(x, 2) for x in panels], 1))
    print("preview:", os.path.join(out_dir, f"{sex}_tex_body.png"), os.path.join(out_dir, f"{sex}_tex_head.png"), flush=True)


ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
sexes = [a for a in ARGS if a in ("male", "female")] or ["male", "female"]
for sx in sexes:
    if "mouth" in ARGS:                  # the mouth interior's map only (procedural)
        mouth_texture(sx)
        continue
    if "eye" in ARGS:                    # the eyeball map only, with the colour gains of the last full run
        gains = {k: np.array(g) for k, g in json.load(open(os.path.join(C.WORK, f"{sx}_tex_gains.json"))).items()}
        m = load_mesh(sx)
        z_neck = m["P"][np.unique(m["tris"][m["mat"] == 0])][:, 2].min()
        eye_texture(sx, next(v for v in views_for(sx, z_neck, m["nape"]) if v.name == "head_front"),
                    gains["head_front"])
        continue
    if "hair" in ARGS:                   # hair textures only (brows, lashes, scalp), with the colour gains of the last full run
        gains = {k: np.array(g) for k, g in json.load(open(os.path.join(C.WORK, f"{sx}_tex_gains.json"))).items()}
        lash_texture(sx, brow_texture(sx, gains["head_front"]))
        hair_texture(sx, load_mesh(sx), gains)
        continue
    build(sx)
    if PREVIEW:
        preview(sx)
