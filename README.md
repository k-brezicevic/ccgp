# CCGP – low-poly base meshes from reference photos

Male (177.5 cm) and female (164.6 cm) bald base meshes in underwear, generated in Blender 5.1 from front/side/back
photos plus head, hand and foot close-ups. Everything runs headless with Blender's bundled Python (numpy only).

## Output

| file | verts / tris | notes |
|---|---|---|
| `output/male_base.blend` / `.fbx` | 16,252 / 31,984 | A-pose, symmetric; 15,370 quads, 1,184 tris, 8 n-gons (incl. the eyeballs: 724 verts, 1,440 tris; the brow cards: 170 verts, 256 tris; the lash cards: 400 verts, 576 tris; the hair shell: 1,131 verts, 2,130 tris; the mouth interior: 1,279 verts, 2,608 tris); the low-poly body without self-intersections; expression morph targets: ARKit's 52 blend shapes (below) |
| `output/female_base.blend` / `.fbx` | 16,252 / 31,984 | the male topology refitted to her shape (same vertex order); her own expression morph targets |
| `output/base_shared.blend` / `.fbx` | 16,252 / 31,984 | male mesh with the parameters as shape keys (`Body_Sex`: 0 male, 1 female; `Body_Height`, `Body_Heavy`, `Body_Thin`, `Body_Muscle`: below) and the male expression morph targets |

`male_base.blend` and `female_base.blend` also contain the hidden high-res fitted hull (`<sex>_hull`, useful as a sculpt / shrinkwrap target)
and front/side reference image empties (linked from `References/`, which is not in this repo).
`base_shared.blend` has both sexes' photos as image empties in collection `CCGP_Refs` (`CCGP_Refs_Head`: the
`head_front` / `head_side` close-ups; `CCGP_Refs_Body`: the `front_skin` / `side_skin` full-body photos, warped onto the
silhouette as for the textures, in `work/refs/`). They are aligned like the texture projection and cross-fade with
`Body_Sex` (male at 0, female at 1); the `opacity` property on the `CCGP_Refs` empty (the panel's Compare > Photos
slider, default 1) scales both. They show only in the axis-aligned orthographic views (numpad 1 front; numpad 3 / Ctrl+numpad 3
side, the side whose close-up was taken) with the overlays on, in front of the mesh, and match at the
default body parameters (`Body_Height` etc. 0). The images are linked from the local `References/` and `work/refs/`
(`scripts/build_refs.py` rebuilds them). Its 3D views clip from 1 mm to 10 m (`VIEW_CLIP` in `build_refs.py`): with
Blender's default 0.01-1000 m an orthographic view's depth buffer has ~0.1 mm steps, and up close the lids' white rim
faces where they enter the eyeball showed as a sawtooth.

Topology: QuadriFlow body (~2 cm faces) + separately remeshed head (~0.8 cm) joined at the neck; procedural hands
with separate fingers (laid out from the hand close-ups, then remapped along the hand so the middle finger is as long
as the palm, wrist crease to knuckle: the AI photos' fingers were ~5% long for their hand, `FINGER_FRAC` in `hand_build.py`); face rebuilt with concentric loops around the eyes (5), mouth (6), nose wings and nostrils (4 each);
extruded ears with rim and concha (their front subdivided twice for the relief: below); the nose tip (lobule and
columella), the nose ridge, the lips and the crease below them subdivided once more for a round, even profile.
The closed mouth is a strip of quads between the upper and the lower lip edge, its middle row (the lip line, point
attribute `mouth_slit`) 1.5 mm behind them (triangles at the corners). On the body, QuadriFlow's star poles (9+ edges,
from triangle fans: armpits, shoulder join) are reduced: sliver triangles (an angle under 10°) have their shortest
edge collapsed where no neighbouring face flips, then the stars are thinned by dissolving the spokes between two triangles that leave the
most square quad (`build_lowpoly.py`, not on the face front or the hands/ears); a cluster of tiny faces on the scalp's
centre line (concentric rings shrunk to a point) collapses into two poles, not one of 15 edges; the shoulder join pairs the rings by
azimuth blended with arc length.
The centre-line profile is fitted to the side close-up to ~1 mm (the nose and the lips, from the nasion to the chin, to
~0.5 mm: build_nose.py, build_lips.py; where the lips meet, the front close-up's lip line is kept, 1-2 mm below the
side close-up's).

Jaw: the hull's head sections are as wide as the front photo's silhouette, which runs down the neck under the jaw, so
the jaw came out a flat shelf across the chin fading into a slope at the sides. `build_jaw.py` (after the lips) carves
the skin under the jaw edge drawn over the close-ups (below) in towards the neck at about 14 degrees below the
horizontal, the edge rising from the chin to the jaw's angle below the ear lobe. The skin under the chin and over
the front of the neck is subdivided once first (both sexes, one topology), so the female profile below can follow
the photo's curves.
The female jaw is made a pointier V than drawn along its sides, the chin's tip rounded and cut off flat (`V_SHAPE`,
`V_ROUND`, `V_CUT`, `V_NARROW`: the lower face narrowed towards the chin) and the male chin lowered by 4 mm (`CHIN_DROP`). The female profile under the chin and down the front of the neck is
then moved onto the side close-up's silhouette (`SIDE_FIT`: the centre line projected onto the photo's outline, the
moves spread sideways over ~3 cm, anything still standing out of the silhouette clipped onto it), the under-chin
rising slightly back to the neck, cutting into the neck at the corner, and the throat following the photo's steep
neck line. Last the skin round the female chin's edge is relaxed (`RELAX`), for a smooth silhouette from the
front; the subdivided skin reaches 2.5 cm up over the chin for it.
To change the line, draw it: `scripts/jaw_draw.py` (`make <sex>`) writes `work/jaw_draw/<sex>_front.png` and
`<sex>_side.png` (the lower face of each close-up enlarged, a 5 mm grid, the model's current jaw edge thin cyan).
Draw the jaw's lower edge in any strong colour (front: ear lobe round the chin to ear lobe, or one side; side: from
below the ear lobe to under the chin) and save over the same file; `read <sex>` shows what it found in
`<sex>_front_result.png` / `<sex>_side_result.png`, `read <sex> --apply` stores it in `front.jaw` / `side.jaw`, and
`clear <sex>` removes it. Rebuild with `scripts/stages.sh --changed jaw`.

Eyes: the lid openings are open, with an inner lid rim (a strip from the lid margin back onto the eyeball, so no gap
shows), and each holds an eyeball (12 mm radius, 1 mm corneal bulge, 24 x 16 segments, pole forward) in the third
material slot `Eye` with its own 0-1 UV square (pupil at the centre). The ball is placed from the head close-ups:
its centre at the iris of the front photo, the corneal apex at the cornea of the side photo, looking straight ahead.
The iris and pupil are sized as measured on the front photos (`EYE_IRIS_MM`, `EYE_PUPIL_MM` in `scripts/common.py`;
circles fitted to where the brightness crosses half way between iris and white, pupil and iris): iris 11.5 mm male,
9.7 mm female (smaller than the measured 11.9 / 10.8, by eye); pupil 4.0 mm male, 3.55 mm female. The corneal bulge spans the iris.
The lids are fitted to it (the photo hull filled the sockets): the lid margin follows the eye outline of the front
photo and lies on the ball, 0.3 mm off it, reaching the canthus depth of the side photo at the corners; the next
rings (lid, crease, orbital rim) follow. The lower margin lies on the lower edge of the eye opening traced in the
front photo (`front.lower_lid` in `scripts/face_landmarks.json`: where the sclera and iris meet the lid's wet margin,
not the lash line), smoothed (a low-order curve through the trace, `LOWER_FIT_DEG`: the photo's pixel noise out, the
corners kept), so the lower lid covers the bottom of the iris and rises towards the corners as in the photo;
the faces along the lower margin are subdivided once (21 margin vertices from corner to corner instead of 11), and
then those along the upper margin (21 instead of 11 there too).
The inner rim of both lids runs straight back from the margin onto the ball (not in towards the ball's centre), so
in front view the visible eyeball reaches right to the margin all the way to its ends, without a step (towards the
centre, the upper rim covered a wedge of the ball by each end, where the margin lies well in front of it: a notch
and a steep end on the edge). On the male the lower margin goes a further 1.1 mm
down in the middle of the lid (`LOWER_CUT`, less towards the corners) for a deeper curve: only the margin moves (the
row next to it half as much), the lid in front of it with the lashes' skin stays, so the opening is larger; towards
the corners it is raised (`LOWER_END_RAISE`): on the male up to 0.6 mm by the inner corner, rising over a short
stretch, so the edge runs flat into the inner end of the white beside the caruncle and then bends down (the shoulder
in the photo), and up to 0.8 mm by the outer corner. The whole male lower lid is then raised (`LOWER_OFFSET`, 0.6 mm,
fading only into the corners) so its lowest point just touches the bottom of the iris, the curve kept.
These male shapes are now baked into his traced margins (below): the male is in `TRACED` as well, his `front.eye_trace`
upper / lower being the margins they gave (the edge of the eyeball seen from the front, within 0.03 mm of the margin,
its ends on the margin's corner vertices), so the values above are off for him too (kept in a comment in
`build_eyes.py`). His rings still follow the margins as before (`TRACE_RINGS` is the female only): traced onto his
photo's crease, lower lash line and fold, his hooded upper lid became a puffy roll hiding most of the upper lashes
(the crease he shows is the fold's edge 2.6 mm above the margin). Those traces are kept in `front.eye_trace` /
`side.eye_trace` for later. The one difference to before: the rows just below his lower margin follow it like the
female's (up to 0.6 mm lower where `LOWER_CUT` used to move the margin alone).
The female's eye area is fitted to lines traced by hand on her head close-ups instead (`TRACED`;
`front.eye_trace` / `side.eye_trace` in `scripts/face_landmarks.json`), without the hand-tuned shapes above
(`LOWER_SHAPE` and the female's `LOWER_STRIP_EVEN` / `LOWER_CUT` / `LOWER_END_RAISE` / `LOWER_OFFSET` / `UPPER_*` are
off for her; the code stays for later tweaks). The margins lie on the traced upper and lower lid edges (where the lids
meet the white, the iris and the caruncle; the lower one between the caruncle and the outer corner is the
`front.lower_lid` trace, since reshaped by drawing), smoothed (the upper with an 8th-degree fit, `TRACE_FIT_DEG`, the
lower with a 7th-degree one, `TRACE_LOWER_DEG`: 0.02 / 0.04 mm rms off the traces, so drawn turns such as the lower
lid's S-bend by the inner corner stay). Their corners
are where the white ends at the outer corner (~2.5 mm further in than the landmark corner, which lay out on the
lashes' dark wing) and 6 px (1.2 mm) short of the caruncle's tip at the inner one (past the ball's outline the rim
groove showed as a deep pit). The rings around the margin follow the other traces, each vertex in its direction from
the opening's centre, each ring scaled onto its line (so vertices lying one behind the other keep apart): the
lid's front edge (ring 2) on the lower lash line, the subdivision's row between it and the margin; on the upper lid
both rows parallel to the margin, 0.7 and 1.4 mm outside it as seen from the front (`UPPER_ROWS`: the male's row
spacing; 0.2 mm above the margin and half way, they lay 0.3 and 0.15 mm apart and their small irregularities showed
as jagged, crossing rows next to the ball), a vertex's own small offset in its row dropped (`ROW_EVEN`); ring 3 on the upper lid crease and the fold under the
lower lid, keeping a minimum distance from the ring inside it towards the corners (`TRACE_GAP`); rings 4 and 5 get
half and a fifth of that move. In depth the lids' fronts stand in front of the margin by the lid thickness the side
close-up shows at the middle of each lid (1.4 mm upper, 1.2 mm lower, tapering to none at the corners), the row
between three quarters of the way (a rounded edge); the crease sits a little behind the upper lid's front as in the
side photo, the fold halfway out to the next ring. Her eyeball sits ~1.4 mm further forward than before:
`side.cornea_front` is now the front of the dark iris in the side close-up (it was on its back edge). On the male
the upper margin's middle is on the landmark lid line (`UPPER_DROP` can raise or lower it, less towards the corners,
which stay), its highest point midway between the corners, over the iris centre (`UPPER_PEAK` can move it along the
lid); its height follows
`(1 - |w|^p)^(UPPER_FULL / 2)` (`UPPER_FULL` 2 on the male, so 1 - |w|^p; p per half, `UPPER_POW`, inner / outer:
2.4 on the inner half and 1.4 on the outer, w from the middle to each corner), so it falls slowly from its
highest point (a broad top), the outer half lower than the inner, and both curve the same way all the way into the
corners, without an inflection. The margin sits just outside the ball including the
corneal bulge, so where the lid crosses the iris the cornea doesn't poke through it; towards the ends its depth goes
smoothly over into the canthus depth (a smooth maximum of the two, `LID_DEPTH_SOFT`; a blend by distance from the
ball's centre sank it ~1.5 mm back by the ball's outline, a notch by each corner). The eye opening is ~2.5 mm wider
than the ball at each end (the canthi lie in front of the ball's sides): there, from 1.6 mm inside the ball's outline
on (`RIM_GROOVE`), the upper and lower rim go straight back from the margin and meet on the line through the corners,
a groove running into each corner, rather than being pulled onto the outline (which made the lid's inside there a
block facing forward below the upper lid's ends, and left a gap below the corner line through which the head's
inside showed); the groove's faces are white (the eye material, UVs from their direction from the ball's centre),
so the white of the eye runs on along the margin into each corner instead of ending on the ball's round outline. The
lower rim reaches the corner line only around the outline (0.4 mm either side of it) and goes straight back further
in: slanted up towards the line there, its white faces showed in front of the ball as a jagged strip above a
lowered inner lower margin.
In each inner corner there can be a third eyelid (the lacrimal caruncle with the plica semilunaris on its iris side),
built only where its outline has been drawn (see below; with none drawn for either sex there is none, drawn for one
sex only, both take it). It is a rounded lobe of its own faces (193 vertices: `PLICA_N` 8 rings of `PLICA_SEG` 24) in
the drawn outline, at the depth of the lid margins, so the lids' fronts lie over its top and bottom and the upper lid
overhangs it; it stays behind the lids' skin wherever skin lies in front. Its outline is tucked 0.1 mm behind the
margins, or into the ball where it lies over the open ball (`PLICA_TUCK`). On a plane fitted to that outline it
bulges 0.4 mm (`PLICA_BULGE`), or more if needed to stay 0.15 mm in front of the ball (`PLICA_CLEAR`): the caruncle
is a dome on the nose side, falling to a shallow terrace on the iris side (the plica, from `PLICA_PLICA` of the way
out) with a low ridge by its crescent free edge (`PLICA_RIDGE`). It takes the weights of the nearest margin vertex
and counts as rim (`eye` 2) for the blink. It uses the eye material with its own band of the eye map (`PLICA_UV` in
`scripts/common.py`: the outer ring, the back of the ball, which is never seen), salmon red on the caruncle and pale
pink on the plica (`PLICA_DEEP`, `PLICA_EDGE` in `build_textures.py`).
The ball follows the `head` bone (the rim takes the lid margin's weights), and in `base_shared` `Body_Sex` moves it
to the female position.

To change the traced lines, draw over them: `scripts/lid_draw.py` writes `work/lid_draw/<sex>_eyes.png` (both eyes
enlarged, a 1 mm grid, the current lines and numbered margin points), reads back strokes painted on it in the lines'
colours, and stores them in `front.eye_trace` (see the script's docstring). On the male only the margins (red upper,
blue lower) change the model; his crease, lash line and fold are not used (`TRACE_RINGS`).

To add the third eyelid, draw its outline: `scripts/third_eyelid_draw.py` (`make <sex>`) writes
`work/third_eyelid_draw/<sex>_corners.png` (both inner corners of the front close-up enlarged, a 1 mm grid through the
inner corner, which is marked with a white cross, and the traced margins). Draw round the pink lobe in any strong
colour, as a closed line or filled in, on one corner or both, and save over the same file. `read <sex>` shows the
outline it found in `<sex>_corners_result.png`, and `read <sex> --apply` stores it in `front.third_eyelid` (mm from the
inner corner; both corners averaged); `move <sex> <out> [<up>]` moves the stored outline (mm, negative out:
towards the nose), and `clear <sex>` removes it. Rebuild with `scripts/stages.sh --changed eyes`.

Brows: hair cards, one per brow (16 x 4 quads, 0.4 mm above the skin and lifted further wherever the skin bulges
between the card's vertices) in the fourth material slot `Brow`, with their own 0-1 UV square (u from the head of the
brow to its tail on both sides). Shape and position come from the bald front close-up (`scripts/brow.py`: the
darkest band above each eye, both brows averaged, trimmed where it runs into the shadow beside the nose; where it
runs on into the shadow above a hooded lid, its lower edge is carried on from the nearest columns; hairs stay within
the outline, fading out past it); each card
vertex is projected from the front onto that sex's head. The cards follow the `head` bone, and in `base_shared`
`Body_Sex` moves them to the female brows. The painted brows in the Head texture stay underneath.

Lashes: hair cards, an upper and a lower one per eye (24 x 3 quads), rooted along the front edge of the lid margin from
near the inner corner to near the outer one, leaving the lid forward and curling up (upper) or down (lower); longest
towards the outer corner (upper 6.8 mm male / 8.5 mm female, lower about half). The fifth material slot `Lash`
(two-sided) with its own 0-1 UV square (upper lid in the upper half, lower lid in the lower half). The cards take the
lid margin's weights, and in `base_shared` `Body_Sex` moves them with the female lids.

To change the lashes, draw them: `scripts/lash_draw.py` writes `work/lash_draw/<sex>_front.png` (both eyes of the
front close-up with the current lashes and their tip lines) and `<sex>_side.png` (the side close-up with the lash at
the top of the upper lid and at the bottom of the lower one). A tip line drawn on the front picture sets each lash's
length along the lid; a lash drawn on the side picture sets the curl and the overall length (with both drawn, the
side lash keeps its forward reach and rises as far as the front tips ask; with two lines per lid, the outer one is
the tips, and `--roots inner` moves the roots onto the inner one, set back onto the skin). Red is the upper lid,
blue the lower. The result goes into `scripts/lash_shape.json`, which replaces `build_lashes.py`'s defaults per sex and
lid (see the script's docstring); rebuild with `scripts/stages.sh --changed lashes`. A lid's `tilt` there turns lashes
towards the opening by the given degrees along the lid (the male's inner upper lashes, so they hang over the eye like
the rest). Lash points that would sit inside the skin (the male's lower lid) are brought forward to 0.2 mm in front of
it, which leaves the front view as drawn.

Hair: both reference subjects wear a buzz cut, modelled as a shell over the scalp in the sixth material slot `Hair`.
The head close-ups come in pixel-aligned pairs with and without hair (`scripts/hair.py`): where the photo with hair is
clearly darker than the bald one, the scalp has hair (front close-up for the front of the head, side close-up
elsewhere, mirrored). The shell copies the skin faces with hair (either sex, not the ears) plus one ring, lifted along
the normals by the hair's thickness: the median gap between the side close-ups' outlines with and without hair
(male 2.9 mm, female 4.6 mm; the front pair's bald edit is less reliable). The lift tapers to 0.3 mm at the hairline
and over the shell's outer two rings. One UV island (angle-based unwrap, the same in all three files). Each shell
vertex takes the weights of the skin vertex under it, and in `base_shared` `Body_Sex` moves it with that vertex to the
female shell (where only one sex has hair, the other's texture is transparent).

Hair (`scripts/build_hair_groom.py`): a native Blender **Hair Curves** groom (real strands, rendered by Cycles) in
all three files, collection `CCGP_Hair`, in four styles (the `HairStyle` menu):
- Long, side parting: to the shoulder blades, a parting 2 cm left of the middle, falling beside the face and onto
  the shoulders and the back.
- Long, swept back: the same lengths, all combed back and down, no parting.
- Short: 7 cm on top down to 3 cm at the sides and the back, swept back, no parting.
- Crew cut: 3 cm on top down to 1.2 cm at the sides and the back, no parting.

Not in the FBX (FBX has no hair curves).
- Guides: 240 curves rooted on the hair shell where either sex has hair (the same roots on both bodies), draped on
  each body by a strand simulation (gravity, exact length, straightening, friction, collision with the skin and the
  shell, the ears as ellipsoids, the face kept clear from the hairline down), once per style. Long lengths 34 cm in
  front of the ears, 42 at the sides, 48 at the back (all lengths female; the male x his height ratio). The groom
  switches between the styles' guides (stored on the curves as offsets), so changing the style is instant.
  Swept-back styles hold their combed path near the root (styled hair) instead of draping freely: Long, swept back
  for its first 14 cm, along the scalp; Short and Crew cut all along.
- Strands (Geometry Nodes, Blender's procedural hair node assets): Interpolate Hair Curves (150 per cm², about 78,000 / 89,000
  strands, female / male, where the photos show hair; in the parted style the scalp is cut at the parting so strands
  never mix the two combing directions), Clump (towards the guides, then into small locks about 3 mm apart), a small sway per strand
  (so strands cross rather than run parallel; clumps, sway, frizz and waves scaled down on strands shorter than
  40 cm), Frizz, Hair Curves Noise, a surface deform (each strand rigid with the scalp, from its rest position), Shrinkwrap (out of the skin),
  Trim (the length), Set Hair Curve Profile (0.08 mm across at the root, tapering to a tenth at the tip). Count, thickness, taper and
  clumping are the strands' geometry, so they carry over to a UE5 groom; the material and render settings do not.
- Follows the body: the groom's surface `Hair_Scalp` and its collider `Hair_Collider` carry the body's shape keys
  (driven by the body's) and skin weights, so the hair follows the parameters, the expressions and the pose. In
  `base_shared`, `Body_Sex` blends the male hair into the female hair (at 1 exactly `female_base`'s).
- Material `Hair_Strands`: Principled Hair BSDF (Chiang model), coloured directly, so Cycles and EEVEE (the
  viewport's Material Preview, which ignores melanin) agree: the colour of a preset, or Custom: of melanin and
  redness (as Cycles computes it). Colour locks: random 6 mm patches at the roots (the groom's `lock` attribute)
  in the lock colour; each strand a little darker or lighter; lighter tips. Material only: the UE5 grooms get the
  same colours from their own material (`M_CCGP_HairStrands`, see Hair in UE5).
- UE5: `scripts/export_grooms.py` writes the styles as Alembic grooms, which `CCGPSetup` imports and binds to the
  meshes (see Hair in UE5).
- Parameters: custom properties on the body (the CCGP panel's "Hair" section): `HairStyle` (a menu, above), `HairLength` (cm,
  0-60, trims the style; 0 = the buzz cut, the default in the .blend files: raise it for the style), `HairDensity` (share of the strands in the viewport, default 0.2; renders use all; about 1.5 s per update at 0.2,
  0.1 is as fast as the old groom), `HairClump`, `HairFrizz`, `HairWave`,
  `HairColor` (a menu: Custom, Black, Dark brown, Brown, Light brown, Dark blond, Blond, Platinum blond, Auburn,
  Red, Strawberry blond, White, and dyed Pink, Blue, Purple), `HairMelanin` and `HairRedness` (Custom only),
  `HairLockColor` (a menu, the same presets), `HairLocks` (share of the hair in locks of that colour: highlights,
  streaks, grey), `HairTips` (lighter tips).
- `GROOM_REUSE=1` reuses the last simulated guides (`work/groom_guides_<sex>[_<style>].npy`) to rebuild only the groom.

Ears: part of the head mesh (same surface, `Head` material, UVs and weights). The front of each ear (inside the helix
rim, and out to the head at the front, above the lobe) is subdivided twice, flat (1,240 new vertices), and given relief
traced on the bald side close-up (`face_landmarks.json`: antihelix and its crura, scapha, triangular fossa, concha,
tragus, ear canal): each place stands off the head a fraction of the rim's height there (antihelix 0.8-0.9, scapha
0.45, fossa 0.42, concha 0.14 down to 0.6 mm at the canal; tragus raised 2.8 mm), smoothed, faded in from the edge of
the refined part and towards the rim, and never below the skin in front of the ear. Before that, the flap's front wall
(where it meets the head) is relaxed: the rim's rounding stacked thin faces there. Where the relief would fold that
wall over itself (male, at the notch in front of the lobe), the change of the crossing faces' vertices is evened out
until nothing crosses. Each sex uses its own photo; in
`base_shared` `Body_Sex` moves the ears to the female shape.

Mouth: the closed mouth (the strip of quads between the lips) is cut open along its middle row, corner to corner
(the corners stay joined); the two sides stay 0.2 mm apart, fading to touching at the corners, so the mouth looks
closed until `jawOpen` opens it. Behind the cut, in the seventh material slot `Mouth` (its own 0-1 UV square, the
`<sex>_Mouth_BaseColor.png` map): a mouth bag (rings straight back from the cut, then boxy, around the teeth and
the tongue with 3 mm to spare, kept 1.5 mm inside the skin, as deep as the back teeth / the tongue reach, closed at
the back), an upper and a lower dental arch (14 teeth each, sizes after average adult dentitions, notched between
the teeth, gums above / below the crowns; the upper incisors 8.5 mm behind the front of the lips, the lower arch
behind the upper one with the usual overbite; female x 0.92) and a tongue (a flattened ellipsoid behind the lower
incisors, narrowed until it clears the teeth). All weighted to the head bone; each sex is placed from its own lips;
in `base_shared` `Body_Sex` moves the interior with the lips. Point attribute `mouth` (1 bag, 2 / 3 upper / lower
teeth, 4 tongue, 5 / 6 the cut's upper / lower side).

Expressions: morph targets for all 52 of ARKit's blend shapes, by their names and in their order, in all three files
(each sex its own; `base_shared` the male deltas, which then act on the female shape too), so ARKit / Live Link Face
captures drive them directly. Left / right are the character's own.

- Eyes: `eyeBlink*` (both lids turned about the eyeball's centre until they meet, 30% of the way up from the lower
  lid; the lid rims and lashes with them, the skin fading out towards the brow and the cheek), `eyeLookUp` / `Down` /
  `In` / `Out*` (the eyeball turned 22 / 28 / 28 / 28 degrees; looking up or down the lids follow part of the way),
  `eyeWide*` (the lids opened further), `eyeSquint*` (the lower lid up, the upper a little down, the cheek below
  with it).
- Brows: `browInnerUp`, `browOuterUp*`, `browDown*` (down and in), the skin of the forehead with them, the lids only a
  little.
- Cheeks and nose: `cheekSquint*` (the cheek up towards the eye), `cheekPuff` (both cheeks out beside the mouth
  corners, the lips a little forward), `noseSneer*` (the nose wing and the skin beside it up).
- Jaw: `jawOpen` (the lower jaw turned 18 degrees about the jaw joint, in front of the tragus and below the ear
  canal, and slid 2.5 mm forward; the weights a harmonic field between the chin, lower teeth and tongue and the
  fixed upper face. The lips are soft tissue rather than part of the jaw: the lower lip lags (80% of the jaw's move
  in the middle, stretching below it), the upper lip lifts a little, the corners go 30% of the way down and are drawn
  in, so the opening is an oval rather than a hinged slot), `jawForward` (3.5 mm), `jawLeft` / `Right` (5 mm), each
  with the jaw opened a degree or two so the lower teeth clear the upper.
- Mouth: `mouthClose` (the lips back together with the jaw open: on top of `jawOpen`, as ARKit's; alone it is
  meaningless), `mouthFunnel` / `mouthPucker` (the lips pushed forward and the corners drawn in; funnel parted and
  turned out), `mouthLeft` / `Right` (the whole mouth sideways), `mouthSmile*`, `mouthFrown*`, `mouthDimple*`,
  `mouthStretch*` (the corner up and back / down / back / out, falling off around it), `mouthRollUpper` / `Lower`
  (the lip rolled in over the teeth), `mouthShrugUpper` / `Lower` (the upper lip up / the lower lip and chin pushed
  up), `mouthPress*` (the lips pressed together and thinned), `mouthUpperUp*` / `mouthLowerDown*` (the upper lip up /
  the lower lip down on that side, with no jaw movement).
- `tongueOut`: the tongue stretched about 3 cm forward and lifted over the lower teeth and lip. Like `mouthClose` it
  is meant on top of `jawOpen`; alone it goes through the closed teeth.

Where the mouth's moves draw the cheek over the mouth interior, the interior's sides move with the cheek. None of the
morph targets alone makes skin, eye or mouth faces cross, and neither do the usual combinations: blink, look,
squint, wide and the brows together; smile with squint and cheekSquint; most mouth shapes with `jawOpen`;
`cheekPuff` with pucker or funnel; presses, rolls and shrugs together. The lip combinations were untangled as sums, which costs
press, shrug, roll, pucker and puff 10-30% of their move. Morph targets blend linearly, so a few combinations
still cross:
- `tongueOut` with `jawOpen` is clean with both at 1 (the male also with `jawOpen` at 0.8). With `tongueOut` below 1
  the straight path runs through the lower incisors, and with `jawOpen` below about 0.9 the lifted tongue reaches the
  upper teeth.
- `mouthFunnel` and `mouthPucker` both at 1 (two conflicting shapes) cross the mouth interior beside the corners.

In UE the CCGP Face Guard (below) takes care of the first two: the tongue comes out in two stages with the jaw opened
for it, and funnel + pucker is capped. For that stage the files carry one more morph target, `CCGP_tongueLift` (the
tongue raised behind the lower teeth, in the jaw's frame like `tongueOut`).
- With `jawOpen` (at 1 or 0.5), `jawLeft` / `Right`, `mouthPucker`, `mouthFunnel` and, on the female, `mouthFrown*`,
  `mouthStretch*` and `cheekPuff` leave 1-7 faces crossing, at the mouth corners or inside the mouth.

UVs: one UV map (`UVMap`) shared by all three files, two material slots = two texture sets, each filling its own
0-1 square:

| slot | islands |
|---|---|
| `Head` | head (seams: flat ring at mid neck, back centre line nape -> crown), 2 ears |
| `Body` | torso front + back (side, shoulder and crotch lines), 2 arms (underside line), 2 legs (inside line), 2 hands (back / palm), 2 feet (top + sole, heel line) |

Islands stand upright, left/right are exact mirror images (not overlapping: both sides can be painted separately),
and each set has one texel density (95% of faces within about -15% / +20% of it, for male and female alike: the
unwrap uses the halfway shape). The seams are marked on the mesh, so the layout can be edited in Blender.

Rig: the UE5 Mannequin skeleton (`SK_Mannequin`: same 88 bones, names and hierarchy; the armature object is named
`root`, which UE reads as the root bone), skinned with up to 8 bones per vertex.
- Joints are placed on our mesh. Body and leg joints are transferred from the Mannequin by landmarks (crotch,
  armpit, head top, the body's width and front/back depth at each joint). Checked by predicting the Quinn
  mannequin's joints from Manny's: all within 1.7 cm. The elbow is placed on the arm tube's ring centres; the
  wrist and finger joints come from the procedural hand.
- Each bone keeps the Mannequin's orientation, turned onto our limb. Animations made for the Mannequin pose our
  mesh like the Mannequin: posed with the Mannequin's own reference pose, our mesh takes its bent-elbow A-pose.
- Weights: Blender's automatic weights from joint-to-joint helper bones (twist bones split their limb segment),
  made left/right symmetric, then smoothed around the shoulders (within 10 cm of the shoulder joint, fading out
  by 16 cm). Without that smoothing, the upper arm's twist bone carried the torso side under the armpit, and a raised
  or forward arm folded the armpit into a notch. Male and female share the weights; each has its own joint
  positions.
- Deformation check (`scripts/pose_check.py`, below). Each extreme pose is checked for skin faces crossing (pairs
  that already cross at rest don't count), pinched faces, and the skin collapsing towards a joint. Results with
  linear skinning, as in UE:
  - Bending, arching, twisting, side-bending, the head poses, the splits, the arm raised behind and the kick come
    out clean.
  - With the arms raised and the collarbone lifted (as animations do), only 0–4 face pairs cross, at the armpit. The
    small armpit fold that remains is in the mesh itself, at rest.
  - The other crossings are skin touching skin, which LBS doesn't resolve. That covers arms crossed in front, the
    elbow fully bent, the squat (the test pose also brings the knees together), and the fist (the test curls every
    finger about one palm axis).
  - Raising the arm 120 degrees at the shoulder joint alone (no collarbone) loses volume at the shoulder. Ways round
    that were tried and rejected:
    - Dual quaternion skinning keeps the volume but balloons the chest, so a corrective baked from it would be worse.
    - Wider weight smoothing bleeds into the neck.
    Pose-driven corrective shapes would have to be sculpted.
- `base_shared` carries the male skeleton, and the joints follow `Body_Sex` to the female positions (up to about
  11 cm, rotations stay the male's). In Blender the slider drives the bones; in UE the `CCGP Body Joints` anim node
  (`unreal/CCGPTools`, below) does. `Body_Height` moves the joints the same way. The `Body_Sex` morph target is joint-compensated: the
  female shape minus what the moved joints already do, so morph + moved joints give exactly the male-to-female
  blend at every value. The morph alone, without the joint offsets, does not give the female shape.
- The knees keep the Mannequin's slight forward bend (5 degrees) in the rest pose: UE's leg IK takes the bend
  direction from it.
- The FBX files use the Mannequin's own conventions (Z up, front -Y, centimetres, no transform on `root`); the
  `.blend` files stay in metres.

Skin: `output/textures/<male|female>_<Head|Body>_BaseColor.png` (2048 px, sRGB), the reference photos projected
onto the UVs: front / side / back full-body shots, the side re-shoot in a T pose (`side_skin_t.png`: the flank, the
side of the torso and the outer thigh, which the hanging arm hides in the side photo; its raised arm points at the
camera, so the rows of the shoulder and all above them are left out (the raised shoulder bunches up the trapezius),
fading in over `T_ARM_FADE` below; it blends with the front / back shots by viewing angle), the
bald head close-ups and the hand close-ups (the back of the
hand, its rows remapped like the mesh hand's fingers; the palm, warped onto the mesh hand's outline, its rows piecewise so that the creases at the photo's finger
roots, found from its brightness down each finger, land on the mesh's finger webs (the photo's fingers are longer for
their hand, and those creases sat up the mesh's fingers; first each finger moved along itself, its tip onto the
mesh's fingertip and its DIP and PIP creases `JOINT_CREASE_SHIFT` of the way onto the mesh's joints, from the rig's
weights, as the photo's last phalanx is longer for its finger than the mesh's, and the little finger, set lower on
its hand than the mesh's, its own root crease onto the mesh's little finger web), the photo's finger gaps below them closed up, its fingers
side by side, where the mesh's fingers have already joined, also colours the inner forearm, its skin fold at the thumb web,
squeezed by the warp into a dark spot, lightened, `WEB_LIFT`; the thumb side, `hand_side.png`,
likewise warped, for the side of the index finger and the hand's radial edge (not the middle, ring and little
fingers, which the index hides in it, nor the index fingertip, below which the other fingers' nails show, nor the
palm, `SIDE_OFF_PALM`: where the mesh's thumb web is deeper than the palm photo's it put a grey patch there; its colour
taken locally from the back / palm photo where they overlap, only its detail kept, `SIDE_MATCH`, as seen at a grazing
angle it is darker and browner along the back of the finger, its creases toned down, `SIDE_DETAIL`; the shadowed gap between the index and middle fingers and the shadows round the
overlapping fingertips are painted over with the skin round them, `FINGER_GAPS` / `FINGER_SHADOW`: warped onto the
mesh, the gap lay along the index finger's UV seam as a dark line), its thumb cut off as it is posed
differently from the mesh's; that thumb, below the web, with its nail to the camera and the IP joint's creases, is
projected separately onto the mesh thumb face-on to its nail, 45° from the back of the hand towards the thumb side
(`THUMB_NAIL`), and has the thumb to itself where it sees it: the other photos, seeing the thumb obliquely, each put
its nail somewhere else on it. Its outline is left out, but the photo's thumb goes onto the mesh thumb's outline
widened by as much, so what is kept still reaches the thumb's sides: a strip there that no photo saw was filled, and
the fill's soft edge, worked out per UV island, stepped where the thumb's UV seam crosses the nail. In the photo the
thumb is turned a little, its nail at the outer edge: stretched with the skin onto the mesh thumb, the nail came out too
wide (the female's especially) and its inner edge ran beside the thumb's UV seam. So the nail keeps the photo's size
(`THUMB_NAIL_SPAN`: where it lies across the photo's thumb), placed where the stretched photo had it
(`THUMB_NAIL_AT`); the skin either side is stretched to the outline, the outer side, of which the photo shows next to
nothing, the inner side's skin mirrored, cross-fading into the photo's own just outside the nail (the nail itself is
all the photo's). The back of the hand photo's thumbnail (seen from above, at an angle) is painted over with the
skin round it (`THUMBNAIL_SIZE`: an ellipse fitted to its nail-coloured pixels): on the mesh thumb it came out on the
side, by the UV seam where the thumb photo doesn't reach, as a white streak next to the nail. The grooves along
the nail's sides are lightened towards the skin beside them (`THUMB_FOLD`): with no groove in the mesh's shape, the
inner one read as a dark seam down the side of the thumb. The female nail is made 1.25x longer towards the knuckle, the skin above it squeezed to make room
(`THUMB_NAIL_LEN`). The thumb's outline is widened past the tip too, so the nail's free edge is the thumb photo's, not
the full-body photos'. Its colour is
matched to the photos it meets along its edge, point by point, fading out over 1 cm into the thumb (`THUMB_MATCH`):
the thumb's sides turn away from its camera and came out darker than the palm photo next to them, a lighter strip
along the index-finger side) and the foot side close-up (`foot_side.png`, the outer side of the foot, warped onto
the mesh foot's outline; flipped, it also gives the inner side its skin detail, except on the toes, with its relief's light and shadow at 0.8-4 cm
flattened (the outer ankle bone's lit bump would otherwise land as a bright patch below and behind the inner one,
which sits higher and further forward: `FLAT_SCALE`); its dark pixels are left out only within 1.5 cm of the sole
(the contact shadow), not higher up, where the crease under the ankle bone would otherwise be filled with paler skin
from the other photos (`SOLE_SHADOW`); `foot_top.png`
for the top of the foot and the toes, fading into the full-body photos at the instep). The front half of each foot,
toes included, then fades over 3 cm into plain skin colour (the median of the top of the foot just behind it; no
photo detail there: `FOOT_PLAIN`). Where a `<view>_skin.png`
re-shoot in skin-coloured underwear without straps exists (also `head_side_bald_skin.png`), it is used instead, warped
onto the original photo's silhouette, which the mesh was fitted to: `TEX_ALIGN_DEBUG=1` writes
`work/renders/<sex>_align_<view>.png`. Background, grey / white underwear and hair are masked out, and so is the
hanging arm in the side photo for the body behind it; each photo is colour-matched, and its shading by viewing angle
(skin turned away from the camera is darker) is divided out so the photos agree where they meet (the full-body photos,
the back of the hand close-up, which left a dark band along the index finger's side, and the palm close-up on the
fingers, by at most `PALM_FINGER_MAX`, for an even turn from their palm side to their sides, and on the inner
forearm, its colour there then matched to the full-body photos' on the rest of the forearm, `PALM_FOREARM`: matched
only at the forearm's edges, where it is shaded darker, the inner forearm came out brighter than the outer; and
its share of the colour fading in over `PALM_FOREARM_FADE` from where it takes over, towards the elbow and the outer
forearm, instead of a sharp edge). The close-ups (`CLOSEUP_WEIGHT` x the full-body photos' weight) would take over
with a sharp edge, so the palm photo on the forearm and the head close-ups on the neck, the shoulders and the upper
back and chest fade in over `PALM_FOREARM_FADE` / `HEAD_FADE` from where their share drops below a tenth, the distance
measured over the skin in 3D (across the UV and Head / Body seams; on the front of the neck over the shorter
`HEAD_FADE_FRONT`, and gaps narrower than `HEAD_FADE_HOLE`, moles the skin test leaves out, are not where they end:
one on the male throat had handed the whole throat to the full-body photo, soft, without the Adam's apple and the neck
muscles). The front close-up's mask, which stops where the shoulders reach the photo's sides, is carried down to the
photo's bottom, and the close-up fades in from `HEAD_FRONT_Z` below the neck seam (lower, its collarbones sat a cm
above the mesh's); the two head close-ups fade in together, scaled
alike (each on its own, both were cut to the same weight on the face, where no full-body photo is: a lighter strip
down the chin where only the front one sees), and give way to the full-body photos only, not to the fill (where those are weak, the close-ups only top them up to `SEEN_W`: a fixed floor let
the side close-up's shadowed back of the neck in as a dark vertical line between the back and side photos). The
side close-up's eye is left out (`SIDE_EYE_OUT`: from 7 mm behind its outer corner to 2 mm in front of the cornea, the
crease to below the lower lid, eased in over 6 mm): the mesh's outer corner lies deeper in, hidden from the side by the
skin beside the eye socket, so the side view put the photo's corner, lids and crease onto that skin, about 8 mm out
from the corner; the front close-up's skin takes it there. Wherever
the side close-up adds to the colour next to the full-body photos (at the sides of the back of the neck the back
photo's eroded outline leaves a gap only it sees), its colour is matched to the full-body photos'
nearby, in 3D: its own colour averaged finely (`EDGE_MATCH[0]`, so the side close-up's darkening towards the back of
the neck is matched too), the others' next to it (`EDGE_MATCH[1]`; averaged wider, the darker neck above pulled it
down), fading out over `EDGE_MATCH[2]` (on the body and the neck, up to `HEAD_FADE_TOP` above the neck seam). Under
the jaw the side close-up sees the throat edge-on: its weight (about 8x the front close-up's there) ended within a few
mm at its outline, a curved line from below the ear along the jaw's underside with the lighter front close-up inside
it. There the front close-up's colour is matched to the side one's the same way (`SIDE_MATCH_Z`), and the side
close-up's share of the two is smoothed over the skin and eased to nothing at its edge (and to all of it at the front
close-up's), over about `SIDE_FEATHER` (`SIDE_FEATHER_Z`). That easing reaches up to half a cm below the lip line, so
it is at full strength at the top corners of the lighter patch under the chin, about 3 cm below it; the colour match
stops lower (taken as high, it left a line across the cheek above the jaw). Both fade out smoothly at their ends (a
linear fade left a faint line where it became full). Round
the neck the back photo eases in over `BACK_FEATHER` from its edge (it ended within a few mm, a thin dark line down
from the hair's corners and across the top of the trapezius), and along its border and the photos' edge to the fill
there (`BORDER_LIFT`, `BORDER_LIFT_Z`, eased out at both ends), and where the photos see the skin only edge-on
(`BORDER_GRAZE`), the brightness between the two radii is evened out with the skin around it (lines along the border;
finer skin detail kept). The jaw's underside the photos see edge-on too, their jaw outline and its shadow stretched over
it (a darker orange-brown band sharp-edged against a lighter crescent from jaw to jaw, on the male the stubble in
streaks): there the colour is smoothed over a few cm (`UNDER_JAW`; only the skin facing down, so the chin's front, its
dimple and the jaw line keep their shape; the smoothing eases out over `UNDER_JAW_SOFT` beyond it, as by the normals
alone it ended within a mm or two at the jaw's edge, a line along it), and its fine detail, stretched into streaks, is replaced by the chin's front's:
a small patch below the lips, seen squarely, tiled over it with cross-faded overlaps (`CHIN_GRAIN`; on the final
texture, so also where only the fill reaches; the male's stubble contrast raised, the female's skin kept smoother).
Just below it, on the throat, the chin's shadow in the photos (a dark, saturated crescent above the Adam's apple) is
replaced by the colour of the skin around it, where it is darker than that, the chin's grain carried over it
(`UNDER_JAW_CREASE`; never darkened, so the Adam's apple keeps its shading). Beside and below the mouth's corners
the head close-ups are shaded, about a quarter darker than the cheek and the chin (a darker patch next to each
corner): in an ellipse there, from the lip's height to the jaw and about 4 cm out from the corner (smaller, its edge
was left as a patch ~3 cm out), the colour is lifted to the brightness of the skin in a ring around it, its finer
detail kept (`MOUTH_SIDE_LIFT`; never darkened; not on the lips nor in the corner's own shadow; the ring leaves out
the lips and the jaw's underside, and takes a higher percentile than the median, which on the male the stubble kept
low). There, after that, the light and dark shapes from a mm to about 1.5 cm across are evened out too, each colour
channel on its own (`MOUTH_SIDE_FLAT`: a narrow dark stroke and a darker inverted V over a cm across below the corner
on the female, a vertical stripe beside it on the male), the pores and the finer grain kept; the lips and the corner's
shadow are left out of the averages. The side photo's top, round the neck, is lit brighter than the rest: it fades out
below the neck seam (`SIDE_NECK_TOP`; up to the seam it left a light band across the side of the neck). The back photo's neck skin reaches the nape's hairline (`NAPE_MARGIN`: ending
lower, the back of the neck was left to the fill, a line along the neck seam and one down the Head UV seam). Where the side photo's hanging arm hides the body, the blend to the fill is smoothed in
3D too (`HIDE_BLEND`; on the texture it left an edge along the UV seam at the back of the shoulder), and the arm mask
and the T-pose photo's arm cut-out ease in over the shoulder and the armpit by the rig's arm weight (`ARM_SOFT`)
instead of cutting at 0.5. Above the waist (`OCC_ABOVE`), each full-body photo also fades in over 3 cm, by the
distance, from skin that faces it but that the mesh hides from it (`OCC_BLEND`: where the hanging arm hides the flank
below the armpit from the side photo, the T-pose one took over along the z-buffer's sharp cut, a darker crease ending in
a square corner; a blurred mask faded too little next to the narrow hidden strip there). In the armpits the photos see
the hollow only weakly: there a texel blends into the fill only below a fifth of the usual photo weight (`ARMPIT_SEEN`,
within 10 cm of the lowest point of the arm / body boundary), so the photos' shadow runs on into the hollow instead of
the lighter fill cutting it off along the front photo's jagged z-buffer edge. The underwear's leg
hem sits at a different height in each full-body photo (separate shoots, each camera above the hem, so a level hem
looks lower straight ahead of it: the male's T-pose side photo's up to 4 cm above the front's), so each photo's hem
edge (its dark line, just above where fabric gives way to skin) is found per 15° around the thigh and the photo
shifted there in height onto the front photo's hem, fading out 8 cm above and below. That hem is not level: as in
the front and back photos alike it rises from the inner thigh to the outer (male: 80.1 to 81.6 cm), a line fitted
across the front photo's columns (`hem_line`) and taken smoothly round the thigh; the front photo stays as it is and
the back photo moves by the difference of its own fitted line (smooth, where sector-by-sector shifts made the hem
wavy); a photo whose hem is hidden (the
side photo's, behind the hand) is left out near it, and nothing changes without a horizontal hem, as on the
female's briefs (`register_hem`). The waistband's upper edge likewise: the front photo's band (dipping ~1.7 cm
in the middle) on the front, the back photo's (nearly level) on the back, and the T-pose side photo's band, ~3 cm
higher over the hip, fitted across its columns and moved onto them (`register_waist`). The female's briefs instead
sit a few degrees round the hip apart in the side photos (the T-pose one's ~5° forward of the back photo's), so
their waistband and leg openings doubled and broke off at the sides: per hip, each side photo is matched to the
front and the back photo in the briefs' band (laid out by angle round the hip and height, correlated per 10°
sector) and turned round the hip axis by the measured amount, interpolated between the two and fading out 5 cm
above and below the band (`register_hips`). The waistband's upper edge still faded from one photo's line into
the other's over the wide blends (the front photo draws it as a lit band edge, the side photo as the crease above
it), so within 1.5 cm of it each photo takes it over a narrow angle: the side photo's edge line is followed round
the hip, the seams go where the front / back photo's own line is clearest (26-38° in front of the side and
15-40° behind it), and the side photo is moved in height near its edge onto theirs there, fading out over 20-25°
towards the side. Within that 1.5 cm each photo's share follows the seam's ramp rather than how squarely it
faces the surface, and each seam fits where both photos it joins see the edge (on the right hip the T-pose
photo's view starts only about 33° in front of the side), so the front photo's lit edge fades out over ±6°
(±5° on the right) instead of stopping dead. Over the briefs (78-100 cm) the hanging-arm side photo also gives way to the T-pose one
wherever that sees them: its fabric is lit a little differently and left a vertical brightness step on the back
of the hip where the two blended (`hip_seams`). No photo sees the inner thighs, so the hem is drawn on round them: the photos'
colour across the hem, taken where the front and the back photo still see it nearest the inner side, blended from
one to the other and starting at each photo's own hem height where it ends (`hem_fill`); below the hem's dark edge
only as shading on the skin colour around (its colour where the photo's hem ends is not the skin's further round:
a vertical step where it faded out). Its texture, and the
inner thighs' skin texture down to 12 cm below it, is mirrored in from the photos 8 to 38 degrees past where their hem
ends (nearer, they see the skin edge-on: blurred), by height relative to the hem, each column shifted so its stitching
lines up with the drawn hem: only the variation round the thigh, the shading across the hem staying the drawn
colour's, with the bright specks capped (repeated, they stand out) (`HEM_TEX`). In the groin the photos are shadowed next to what they do not see (the pouch, whose
seams fail the skin test, and the inner thighs): skin there darker than its surroundings is left to the fill, or it
showed as two dark streaks down the sides of the pouch onto the thighs (`SHADOW_*`). At the female crotch the
gusset's shadowed creases, the shadowed inner thighs and the dark leg gap fail the skin test, which threw the front
and back photos away 3-4 cm around the gap: there they count wherever inside the silhouette (`CROTCH_BOX`), so the
briefs reach down to the gap as in the photos (eroded only 1 px there, `CROTCH_ERODE`; the front photo also counts
on the mostly downward-facing strip front, `CROTCH_FACING`, and its colour is carried 0.6 cm down into the gap's top
corners, which sit lower on the mesh, `CROTCH_EXTEND`: the shadowed creases meet at the gap with no smeared fill). The strip between her legs, which no photo sees, is drawn as the
briefs' fabric, lofted from the photos' ends of it: the front photo's gusset just above the gap (its fabric and the
two shadowed creases) and the back photo's briefs just above the gap, each a cross-section stretched across the gap's
downward-facing ceiling and blended along it, so the gusset and its creases run on into the back (`STRIP*`); the inner-thigh walls
deep in the gap get no mirrored skin detail. Instead the inner thighs' fill (crotch to mid-thigh) gets the skin grain
of the inner thighs in `bottom_skin.png`, a view up from below the feet (its high-pass, tiled; the thighs are pressed
together there, so it is not projected: `BOTTOM_DETAIL`). The back photo also
colours the back of the neck up to just below the hairline. About 17% of the skin is seen by no photo (inner legs and
upper arms, armpits, soles, the back of the skull): it gets the colour diffused over the mesh from the skin around it
(continuous across UV seams; the photos fade into it over 1 cm) and skin detail (pores, stubble, body hair) mirrored in
from the nearest well-photographed skin of the same UV island, so no area is smooth (except the free thumb's side
facing the palm, `THUMB_PLAIN`: the detail mirrored there from the nail and its creases showed as pale blotches); `TEX_SEEN_DEBUG=1` writes the
coverage maps (`work/renders/<sex>_<Head|Body>_seen.png`). The texels just outside each UV island (within 1.5
texels, `UV_MARGIN`) are sampled from the photos too, on their triangle's plane extended, rather than padded: texture
filtering mixes them in along the seams, where padding showed as a line through sharp detail. The nostrils are shaded in around the mesh openings at the
photos' size, the openings being smaller. Around the mouth, and on the female beside the nose wings and over the
cheeks next to them (`NOSE_ZONE`), only the front photos count: the side photos see the lip line and the groove
between wing and cheek edge-on, in shadow, and laid them out along the cheeks as dark lines (and a darker blotch in
the middle of the female's cheeks). The textures share the
UVs, so every texture fits every mesh. The `Head` / `Body` materials: photo colour -> skin tone -> Principled BSDF
with subsurface scattering; in `base_shared` the male and female maps blend by `Body_Sex`. The `Eye` material:
`<sex>_Eye_BaseColor.png` (procedural: pupil, iris fibres, limbal ring, sclera; the iris colour from the
bald front close-up, the sclera an off-white of its tint), no skin tone, satin (roughness 0.35, low specular) under a
glossy clear coat (the wet cornea). In `base_shared` each sex's eye map is sampled with its radius remapped so that
both maps' pupil and iris edges sit at the `Body_Sex` blend of their sizes (`common.eye_uv_radii`, also written to
`output/textures/eye_uv.json` for UE): in-between values show one iris, not two overlaid. The `Brow` material: `<sex>_Brow_BaseColor.png` (procedural hair strands with
alpha: density from the darkness of the photo's brow, directions by the usual growth pattern: upright at the head,
flattening towards the tail; the colour of the photo's brow hair), alpha dithered, no skin tone. The `Lash` material:
`<sex>_Lash_BaseColor.png` (procedural lashes with alpha, leaning towards the outer corner, tapering; the brow hair
colour, darker), two-sided, alpha dithered. The `Hair` material: `<sex>_Hair_BaseColor.png` (1024 px; alpha = the
hair coverage from the close-ups, with a ragged hairline; colour = the side close-up's hair, blurred and partly evened
out, unseen parts the median hair colour, times procedural short strands running down from the crown), alpha
dithered, roughness 0.6. The `Mouth` material: `<sex>_Mouth_BaseColor.png` (1024 px, procedural: the bag dark red,
darker towards the back; ivory crowns with dark gaps between the teeth, pink gums, the back teeth in the shade; a pink
tongue with a groove), no skin tone, wet (roughness 0.3), a little subsurface scattering. Skin controls
(object
custom properties, "Skin" in the CCGP extension panel; 0 = as photographed):

| property | range | effect |
|---|---|---|
| `Melanin` | -1 .. 4 | colour x exp(-m (0.88, 1.00, 1.18)): + darker / browner (1 tan, 2 brown, 4 dark brown), - lighter |
| `Haemoglobin` | -0.5 .. 0.5 | colour x exp(-h (0, 1, 0.6)): + redder, - paler |
| `Roughness` | 0.2 .. 0.9 | skin roughness (0.5) |

Expression wrinkles: `scripts/build_wrinkles.py` draws three wrinkle normal maps in the head's UV layout
(`output/textures/Wrinkle_<A|B|C>_Normal.png`, 2048 px, tangent space, OpenGL / +Y up) with a mask texture each
(`Wrinkle_<A|B|C>_Mask.png`, 1024 px, RGBA: one wrinkle zone per channel), placed by the face's own landmarks (eye
corners, nose wings, mouth corners, brows, hairline): forehead lines, the frown's vertical lines between the brows and
the line across the nose root, bunny lines on the sides of the nose, crow's feet, the nasolabial folds and the lip lines.
The expression morph targets weight the zones (`output/textures/wrinkles.json`; weight = clamp(sum of factor x morph
weight, 0, 1)):

| map | R | G | B | A |
|---|---|---|---|---|
| A | forehead (`browInnerUp`) | left forehead (`browOuterUpLeft`) | right forehead (`browOuterUpRight`) | lip lines (`mouthPucker` + 0.6 `mouthFunnel`) |
| B | left frown (`browDownLeft`) | right frown (`browDownRight`) | left bunny lines (`noseSneerLeft`) | right bunny lines (`noseSneerRight`) |
| C | left crow's feet (`eyeSquintLeft` + 0.7 `cheekSquintLeft`) | right crow's feet (`eyeSquintRight` + 0.7 `cheekSquintRight`) | left nasolabial fold and some crow's feet (`mouthSmileLeft`) | right (`mouthSmileRight`) |

Left / right are the character's. In Blender the `Head` material sums the three maps' slopes, each weighted by its
mask and the shape key values (drivers), into its normal; with every expression at 0 the head is smooth as before.
The maps are flat outside the head (the body has no wrinkle maps). `WRINKLE_DEBUG=1` writes
`work/renders/wrinkles_maps.png`.

Not yet: the areas no photo shows carry borrowed detail, not their own (the soles look like the skin beside them, the
back of the skull like its sides), the underwear stays in the texture as skin-coloured fabric, and Melanin also darkens
the lips (more feature masks come with the age / feature phase).

In UE5: import the FBX as a Skeletal Mesh, Skeleton = `SK_Mannequin`, and the Mannequin's animations play on it
(tick Import Morph Targets for the expressions and `base_shared`'s body parameters).

`Body_Sex` and `Body_Height` in UE (`base_shared` only): the `unreal/CCGPTools` plugin has the `CCGP Body Joints`
anim node (adds weight x joint offset to each bone's local translation, weight = the mesh's value for one morph
target; one node per morph target) and a setup commandlet. With the editor closed:

```
"<UE>/Engine/Binaries/Win64/UnrealEditor-Cmd.exe" <project>.uproject -run=CCGPSetup [-Output=<folder with the FBX files>]
```

It imports `base_shared.fbx` -> `/Game/CCGP/SKM_CCGP_Base` (with the morph target) and `female_base.fbx` ->
`SKM_CCGP_Female` (existing assets are replaced in place; material slots the FBX no longer has are removed), computes the `Body_Sex` joint offsets from the two reference
skeletons, reads the `Body_Height` ones from `output/ccgp_joint_offsets.json` (written by `build_params.py`; its
rest joints are checked against the imported skeleton, which also settles the axis convention), builds
`/Game/CCGP/ABP_CCGP_PostProcess` (Input Pose -> CCGP Body Joints (Body_Sex) -> CCGP Body Joints (Body_Height) -> CCGP
Face Guard -> Output Pose) and sets it as the Post Process Anim Blueprint of both meshes. It also builds
`SKM_CCGP_Base_PhysicsAsset` for both meshes: a capsule on each of the Mannequin's 22 body bones (pelvis to head, arms,
hands, legs, feet), fitted to the skin weighted to that bone and its children without a body (fingers into the hand),
jointed to the next body up. UE takes a skeletal mesh's bounds from its physics bodies; an earlier auto-generated asset
had only the pelvis, spine and upper arms, so the head was culled in close-ups. Then Set Morph Target
`Body_Sex` / `Body_Height` on the mesh component moves the mesh and the joints together, with any animation
blueprint (`Body_Height` takes -1..1). `-BodyTest` logs the joints of `SKM_CCGP_Base` for a few body settings:
with `Body_Height` ±1 the pelvis moves ±10.1 cm and the head ±14.6 cm, as in Blender, and the IK bones follow the
hands and feet. See `unreal/README.md` for installing the plugin.

It also imports the skin textures (`T_CCGP_<Male|Female>_<Head|Body|Eye|Brow|Lash|Hair|Mouth>_BaseColor`) and builds the skin material
`M_CCGP_Skin` (Subsurface Profile shading, the same skin-tone formula as in Blender): `MI_CCGP_Head` / `MI_CCGP_Body`
(male and female maps, blended by `BodySex`) on `SKM_CCGP_Base`, `MI_CCGP_Female_Head` / `_Body` (female maps) on
`SKM_CCGP_Female`. `BodySex`, `Melanin` and `Haemoglobin` are read from the mesh component's Custom Primitive Data
0, 1, 2 (Set Custom Primitive Data Float: per character, no dynamic material instance); `Roughness` is a material
parameter. The eyeballs: `T_CCGP_<Sex>_Eye_BaseColor` -> `M_CCGP_Eye` (Clear Coat shading: `Roughness` 0.35,
`ClearCoatRoughness` 0.03; male / female maps blended by `BodySex`, each sampled with its pupil and iris lined up
at the blended size from `output/textures/eye_uv.json`, as in Blender) -> `MI_CCGP_Eye` / `MI_CCGP_Female_Eye`. The
brows: `T_CCGP_<Sex>_Brow_BaseColor` -> `M_CCGP_Brow` (Masked, dithered opacity mask from the texture's alpha,
`Roughness` 0.55) -> `MI_CCGP_Brow` / `MI_CCGP_Female_Brow`; the lashes the same way, two-sided: `M_CCGP_Lash` ->
`MI_CCGP_Lash` / `MI_CCGP_Female_Lash`; the scalp hair too (`Roughness` 0.6): `M_CCGP_Hair` -> `MI_CCGP_Hair` /
`MI_CCGP_Female_Hair`. The mouth interior: `T_CCGP_<Sex>_Mouth_BaseColor` -> `M_CCGP_Mouth` (`Roughness` 0.3) ->
`MI_CCGP_Mouth` / `MI_CCGP_Female_Mouth`. Both meshes are imported with their morph targets (`SKM_CCGP_Base`:
`Body_Sex`, the body parameters, the expressions and `CCGP_tongueLift`; `SKM_CCGP_Female`: the expressions and
`CCGP_tongueLift`).

Expression wrinkles in UE: the wrinkle maps are imported as `T_CCGP_Wrinkle_<A|B|C>_Normal` (normal map, green
flipped for UE's convention) and `T_CCGP_Wrinkle_<A|B|C>_Mask` (masks, linear). `M_CCGP_Skin` has a `Wrinkles` static
switch, on in `MI_CCGP_Head` / `MI_CCGP_Female_Head` only: a Custom node (generated from `wrinkles.json`) sums the
maps' slopes, each weighted by saturate(dot(mask, the channels' weights)), into the normal. The weights come from 15
scalar parameters named after the curves (`browInnerUp`, `eyeSquintLeft`, ...); the commandlet flags those curves as
Material curves (and still morph target curves) on the skeleton and the meshes, so the animation curves that drive the
morph targets (Live Link Face, `A_CCGP_FaceTest`) also set the parameters on the head's dynamic material instance,
which the component creates for that by itself. The `-FaceTest` log lists the values the head material gets at each
sample. Set Morph Target from a blueprint does not reach them; use **CCGP Set Expression** (Mesh, Name, Value) or **CCGP Set
Expressions** (Mesh, a Name -> value map) from the plugin instead: they set the morph target and the same-named
parameter of the head's material (making a dynamic material instance for the `Head` slot when needed; **CCGP Head
Material** returns it). `-BodyTest` checks this on `SKM_CCGP_Base`. A commandlet compiles no
shaders by default; run it once with `-AllowCommandletRendering` (without `-FaceTest`, whose preview world has no
renderer) to have the Wrinkles shaders compiled and their errors reported.

LODs: both meshes get three generated LODs (UE's skeletal mesh reduction of LOD 0, rebuilt on every run):

| LOD | triangles | below screen size | notes |
|---|---|---|---|
| 0 | 31,984 | 1.0 | the FBX |
| 1 | ~16,000 | 0.5 | |
| 2 | ~8,000 | 0.25 | mouth interior and lashes hidden |
| 3 | ~4,000 | 0.125 | mouth interior and lashes hidden |

All morph targets (the body parameters and the expressions) are carried over to every LOD; the imported normals and up to 8
bone influences are kept; vertices are welded only within 0.01 mm (the default 1 mm would close the lips' 0.2 mm gap
for good). From LOD 2 the reduced cheeks cut further inwards than the mouth interior's 1.5 mm clearance, so it would
show through the skin: its section is hidden there (an open mouth is a few pixels at that size, showing what is
behind the head), and so are the lash cards, which break up. The reduced lids no longer close fully with
`eyeBlinkLeft` / `Right` from LOD 2. `-DumpLODs=<dir> [-DumpMorphs=jawOpen,...]` writes each LOD (with those morph
targets applied) as OBJ for checking.

Driving the face: the expression morph targets carry ARKit's names, so any source of ARKit curves drives them. For
Live Link Face, add a Live Link Pose node (the phone's subject) to the character's animation blueprint; its curves
reach the morph targets through the post-process blueprint. There the **CCGP Face Guard** node keeps the curves within
what the morph targets show without the face crossing itself:
- `tongueOut` plays in two stages: up to 0.35 it drives `CCGP_tongueLift` (an extra morph target: the tongue rising
  behind the lower teeth), beyond it `tongueOut` proper (forward and out over them). `jawOpen` is raised to the least
  value at which that tongue clears the teeth (0 up to `tongueOut` 0.3, 0.4 at 0.45, 0.85 at 0.6, 1 at 1; measured on
  both meshes).
- `mouthClose` is capped by `jawOpen`.
- `mouthFunnel` + `mouthPucker` is capped at 1.3 (both scaled down).

Values set with Set Morph Target bypass the pose and are not guarded. `A_CCGP_FaceTest` (built from
`scripts/face_test.json`: blinks, looks, smile, surprise, a few visemes, cheeks blown, tongue out, disgust, anger,
sadness, a smirk and the guarded extremes, 15 s) plays on either mesh as a check. With `-FaceTest=<dir>` the
commandlet plays it on both meshes through the post-process blueprint, logs the curves at its sample times before and
after the guard, and writes LOD 0 with the final weights as OBJ. Checked in Blender at every frame (30 fps), the face
crosses itself on 79 (male) / 82 (female) of the 463 frames without the guard and on none with it, except two
female frames a quarter of the way into and out of the blink (4 faces at the lids).

`-run=CCGPCharacter [-Blueprint=/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter] [-BodySex=1.0] [-BodyHeight=0]
[-BodyHeavy=0] [-BodyThin=0] [-BodyMuscle=0] [-Melanin=0] [-Haemoglobin=0]` sets up a character blueprint for it:
- Mesh = `SKM_CCGP_Base`.
- Instance-editable variables (category CCGP): `BodySex` (0–1), `BodyHeight` (-1..1), `BodyHeavy`, `BodyThin` and
  `BodyMuscle` (0–1), `Melanin` (-1..4) and `Haemoglobin` (-0.5..0.5), and `Expressions` (expression name -> value,
  empty by default: e.g. `mouthSmileLeft` 1 and `browInnerUp` 0.5 for a posed face, wrinkles included, in the editor).
- In the Construction Script (editor preview) and on BeginPlay (game): Mesh -> Set Morph Target (`Body_Sex` from
  `BodySex`, `Body_Height` from `BodyHeight`, and so on) -> CCGP Set Expressions (`Expressions`) -> Set Custom Primitive Data Float (0 `BodySex`,
  1 `Melanin`, 2 `Haemoglobin`). The Construction Script first turns on the Mesh's Update Animation In Editor: the
  morph targets (and the joints) only show once the mesh's animation updates, which characters placed in a level
  otherwise don't do in the editor (development only; no effect in a packaged game).
- With the grooms imported (`DA_CCGP_Hair`, below; `-NoHair`: skipped): a `Hair` groom component (`CCGPGroomComponent`:
  it keeps `HairLength` and applies it again when UE resets it) attached to Mesh,
  variables (category CCGP|Hair) `HairStyle` and `HairColor` (menus, as in Blender), `HairLength` (cm, 0–60, 60: as
  imported), `HairMelanin` and `HairRedness`
  (Custom only), `HairLockColor` (a menu), `HairLocks` and `HairTips` (0–1), and `HairSet` (`DA_CCGP_Hair`); in the
  Construction Script and on BeginPlay, CCGP Set Hair (Hair, ..., `BodySex`) sets the groom and its binding for the
  style and the mesh, the colour parameters on a dynamic instance of the hair material and `HairLength`: the groom
  component's Hair Length Scale, `HairLength` / 60 (UE cuts each strand to that fraction of its own length, where
  Blender's Trim cuts the strands longer than `HairLength`). From `BodySex` 0.5 it sets the style's female groom
  (`SKM_CCGP_Base`: the female hair, below); with a hair deformer (`CCGPSetup -HairDeformer`) it keeps the male groom
  and passes `BodySex` to the deformer instead.
- In the Blueprint editor the CCGP variables have their own **CCGP** tab next to Details (CCGPToolsEditor), not in
  Details / Class Defaults; in the level editor too, for the selected characters, next to the level Details.

### Hair in UE5

```
blender -b --factory-startup -P scripts/export_grooms.py
```

writes `output/grooms/<Base|Female>_<style>.abc` (after `build_hair_groom.py`; tens of MB each, not in git): every
strand of each style at its full length, in the rest pose. `Female` is `female_base` (resampled to a point per cm).
`Base` is `base_shared`'s male hair (`Body_Sex` 0) with `Base_<style>_sex.bin`: per point its offset to the female
hair (`Body_Sex` 1), in his rest space, so that UE can blend them as Blender does. The two hairs have different
strands (the coverage, the trim and the face zone change with `Body_Sex`), so each male strand takes the shape of the
female strand rooted nearest to it (99.5% within 2.5 mm; the female strand turned with its root triangle from her
scalp to his); the few male strands with no female one fade out as `Body_Sex` rises, and the female strands with no
male one (about 3,000) are added to the file and fade in (each strand at its own random value, as the strand density
blends in Blender). Every strand has the same number of points (the style's longest at a point per cm, at most 64).
Long hair moves most (its tips 9 cm, median; crew cut 0.5 cm). `Base_<style>_female.abc`: the female hair as in Blender
(`Body_Sex` 1); `CCGPSetup` turns it into his rest shape (below). UE's binding turns each strand with its root triangle
as the `Body_Sex` morph tilts it, which gives back her hair; the male hair turned that way would stick out (on the nape and by the ears the
morph tilts the skin by up to tens of degrees: long hair, 2,000 strands swing out by over 10 cm, a few by 40 cm). Blender's Alembic export writes positions and widths
only, so `output/grooms/hair_colors.json` carries the colour presets and the material's constants. `CCGPSetup` then (when
`output/grooms` exists; `-NoGrooms`: skipped):
- imports each file -> `/Game/CCGP/Hair/GA_CCGP_<Base|Female>_<style>` (`Base_<style>_female.abc` ->
  `GA_CCGP_Base_<style>_Female`; Alembic Y up, metres: rotation (90, 0, 0),
  scale (100, -100, 100); `-GroomConversion=rx,ry,rz,sx,sy,sz` overrides) and logs how far the roots are from the
  mesh (median about 0.3 cm, at most 0.7 cm: the strands start just above the hair shell);
- turns `GA_CCGP_Base_<style>_Female` into `SKM_CCGP_Base`'s rest shape: each strand from its root's frame on the mesh
  at `Body_Sex` 1 (the morph's positions and normals, the joints moved to `SKM_CCGP_Female`'s) to the same frame at
  rest, with UE's own data (LOD 0's triangles in its vertex order, its vertex normals) and UE's frame (the barycentric
  point, the interpolated normal, the tangent across the triangle's first and third vertex), so that the binding gives
  the female hair back exactly. A strand whose root UE would bind to another triangle (on an edge) is kept if it
  still comes back within 1 cm, else collapsed onto its root (logged), then logs how far each mesh LOD puts the hair
  (styles with strands over 5 cm off at a reduced LOD keep the body at LOD 0, below);
- binds each to its mesh -> `GB_CCGP_<Base|Female>_<style>[_Female]` (`SKM_CCGP_Base` / `SKM_CCGP_Female`), so the
  roots follow the skinning and the morph targets;
- builds `M_CCGP_HairStrands` (Hair shading model): the Blender material's colours, from the scalar parameters
  `HairColor` (0 Custom, 1.. the presets), `Melanin`, `Redness`, `LockColor`, `Locks`, `Tips`, `LockScale` (locks:
  patches of the root UV, which approximate Blender's 6 mm patches) and `Roughness`;
- stores on every groom its strands' lengths and Blender's random trim factor (`CurveLengths`) and on the `Base`
  grooms the Body Sex offsets (`SexOffset`, checked against the imported points);
- writes `DA_CCGP_Hair` (per mesh, the grooms and bindings in the styles' order; `SKM_CCGP_Base` also the female
  ones) for CCGP Set Hair.

Experimental, `-HairDeformer`: it also enables deformation on the grooms and builds two Deformer Graphs from UE's
strands binding (`DG_StrandsBinding`: each strand turned with its root triangle), `DG_CCGP_HairSex` (each point +
`BodySex` x its offset in rest space, the strands not shown at this `BodySex` collapsed onto their root; on
`SKM_CCGP_Base`) and `DG_CCGP_HairTrim` (`SKM_CCGP_Female`), both with Blender's Trim at a `HairLength` variable. In
UE 5.8's editor they do not work yet: the graph does not run until the groom's resources are rebuilt, and then the
strands are drawn about 90 cm above the head.

The plugin enables UE's `HairStrands`, `AlembicHairImporter` and `DeformerGraph` plugins. `SKM_CCGP_Base` has the male
hair below `BodySex` 0.5 and the female hair from 0.5 (no blend in between); `SKM_CCGP_Female` has the female hair. The
female hair is made for LOD 0's triangles: the reduced LODs' coarser triangles turn long strands by other angles (at
LOD 1 about 6,000 strands end up over 5 cm off, a few by 30 cm), so for the long styles `CCGP Set Hair` renders the body
at LOD 0 while that hair is on (`CCGPSetup` logs each LOD's error per style and flags the styles in `DA_CCGP_Hair`). Limits: the grooms
are fixed shapes (the Blender parameters Clump, Frizz and Wave are baked at their defaults; Length is cut at run
time, the shape kept); `HairLength` scales every strand (Blender cuts only the long ones). Light colours look a
little different in UE than in Cycles (different hair shading).

## Pipeline

Needs the reference photos in `References/<male|female>/` (`front, side, back, head_front, head_side,
head_front_bald, head_side_bald, hand_back, hand_palm, hand_side, foot_top, foot_side`.png; optional `_skin` variants
for the skin textures), and for the rig
`ue5/SKM_Manny_Simple.FBX` (in UE5: Content/Characters/Mannequins/Meshes, right-click SKM_Manny_Simple > Asset
Actions > Export > FBX; Epic content, not in this repo). From Git Bash:

```bash
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
"$B" -b --factory-startup -P scripts/extract_masks.py          # silhouettes -> work/masks
"$B" -b --factory-startup --python-expr "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import runpy; runpy.run_path('scripts/hand_measure.py', run_name='__main__')"
bash scripts/run_all.sh male female                             # hull -> low-poly -> shared -> UVs -> rig -> nose -> lips -> eyes -> brows -> lashes -> hair -> ears -> mouth -> expressions -> crotch -> parameters -> skin -> long hair -> renders
```

After a change to one step there is no need for the whole build (about 35 minutes from the eyes on, most of it
the wrinkle maps, textures and long hair). `scripts/stages.sh` runs the steps after the UVs (`run_all.sh` calls it):

```bash
scripts/stages.sh --preview eyes      # ~3 min: the step on copies in work/preview (outputs untouched), then before / after
                                      # sheets against the front close-up: work/preview/<sex>_<region>.png
scripts/stages.sh --preview jaw       # ~1.5 min: the jaw and the head steps after it, on copies (as above)
scripts/stages.sh --changed eyes      # ~6 min: the step and the steps it affects (the slow ones only if they depend on it)
scripts/stages.sh --changed eyes --with textures --sex female   # ~13 min: textures of one sex only (both: ~21)
scripts/stages.sh --changed eyes --with textures --tex eye      # ~7 min: the eyeball maps only (iris / pupil sizes)
scripts/stages.sh --from textures     # from the checkpoint before a step, every step after it
scripts/stages.sh --only materials    # just these steps
scripts/stages.sh --list              # the steps, their last run times, what --changed runs, the checkpoints
scripts/stages.sh --undo              # the outputs as before the last run
```

Before each step it saves the outputs (`.blend`, `.fbx`, joint offsets) to `work/checkpoints/before_<step>/`. The
rig, nose, lips and jaw steps can't run on a finished mesh, so `--changed` restarts them from their checkpoint; the other
steps rebuild their own part on a rerun. Which slow step (wrinkles, textures, long hair, groom export) depends on which
step is the hand-checked `AFFECTS` table in `stages.py`. A step that fails stops the run; logs are kept in
`work/checkpoints/logs/`. The preview sheets show the photo, the photo with the outline of the model's visible
eyeball and mouth opening (red after, blue before; green dots: the traced lower lid edge), and the model before and after; the regions are
`eyes, eye_r, eye_l, nose, mouth, face` (`--regions`), `--sex male` for one sex. The preview files
(`work/preview/out/<sex>_base.blend`) carry that sex's reference photos (`build_refs.py -- <sex>`, at the `opacity`
of the `CCGP_Refs` empty, behind the model; its `model_opacity` fades the model into them): open one in Blender and
compare in the Front / Side views (numpad 1, numpad 3 or Ctrl+numpad 3) without the full build.

| script | what it does |
|---|---|
| `extract_masks.py`, `imgutil.py` | segment each photo from the grey backdrop |
| `common.py` | photo <-> world mapping (feet at z=0, stature from config) |
| `head.py` | head profile/width from the close-ups, landmark calibration |
| `face_landmarks.json` | hand-placed face landmarks (pixel coords); verify with `check_landmarks.py` |
| `hand_measure.py` | finger layout from `hand_back` |
| `build_hull.py` | visual-hull target mesh (front+side silhouettes, head from close-ups, profile fit) |
| `build_lowpoly.py`, `face_build.py`, `hand_build.py` | retopology, face loops, ears, hands, mirror, export |
| `build_shared.py` | refit the male topology to the female shape -> `female_base`, `base_shared` (shape key); her nostrils take the male's ring layout (affine fit to the skin around them: the fit crumpled them on her smaller nose) |
| `build_refs.py` | the reference photo empties in `base_shared.blend`, cross-faded by `Body_Sex`, or one sex's in a preview file (`-- <sex>`; needs `References/`) |
| `build_uvs.py` | seams, UVs and the Head / Body material slots for the three outputs (`UV_DRY=1`: report only) |
| `build_rig.py`, `rig_joints.py` | UE5 Mannequin skeleton + weights for the three outputs (`RIG_DRY=1`: report only) |
| `build_nose.py` | finer nose (one subdivision of the lobule, columella and ridge strip), centre line from the nasion down fitted to the side close-up with hair; each sex to its own photo (after the rig) |
| `build_lips.py` | finer lips and chin crease (one subdivision), profile from below the nose to the chin fitted to the side close-up, the lips' sides kept behind its silhouette, the mouth's strip subdivided flat, its lip line set behind the lips (after the nose, before the eyes) |
| `build_jaw.py`, `jaw_draw.py` | the jaw edge carved to the lines drawn over the close-ups (`front.jaw`, `side.jaw`), vertices moved only (after the lips, before the eyes); the drawing templates and their reading |
| `profile_fit.py` | shared by the nose, lips, jaw and ears steps: photo outline, one subdivision with the same topology in the three files (new vertices renumbered alike: `renumber`), centre-line fit with falloff, `Body_Sex` |
| `build_eyes.py` | eyeballs, open lid openings with inner rims, `Eye` material slot (after the rig: it keeps the weights and `Body_Sex`) |
| `build_brows.py` | brow hair cards, `Brow` material slot (after the eyes) |
| `brow.py` | the brows in the front close-up: outline, card layout (brow cards and brow texture) |
| `build_lashes.py` | eyelash cards (upper and lower lid), `Lash` material slot (after the brows); shape from `lash_shape.json` if present |
| `build_hair.py` | scalp hair shell (buzz cut), `Hair` material slot (after the lashes) |
| `build_ears.py` | ear relief in the head mesh: the ears' front subdivided twice, relief from the anatomy traced on the bald side close-up, front wall relaxed (after the hair, before the mouth) |
| `build_mouth.py` | the lips cut open, mouth bag, teeth and tongue, `Mouth` material slot (after the ears, before the expressions; `MOUTH_REMOVE=1` undoes it exactly: run that before re-running an earlier head step) |
| `build_expressions.py` | expression morph targets: ARKit's 52 blend shapes, by their names and in their order, and `CCGP_tongueLift` for the UE face guard (after the mouth, before the parameters) |
| `build_crotch.py` | female crotch: round inner thighs that meet only along a ~2.3 cm strip under the briefs, the top of the leg gap an arch (the hull's slot left two flat walls ~1.1 cm apart and a sharp V: a skin web between the thighs); the strip, the walls' top and the thighs' front-inner corners raised ~1 cm, so the gap ends where the front photo's shadowed creases meet (~79.5 cm). Moves the female's vertices only (`female_base`, `base_shared`'s `Body_Sex`); a rerun replaces its offsets (after the expressions, before the parameters) |
| `build_params.py` | body parameters on `base_shared`: `Body_Height` (joints and joint-compensated morph, `output/ccgp_joint_offsets.json` for UE), `Body_Heavy`, `Body_Thin`, `Body_Muscle` (after the expressions, before the textures; `PARAMS_PREVIEW=<name>`: renders only, `PARAMS_FOCUS=<z>,<size>` for close-ups) |
| `hair.py` | the scalp hair in the close-ups with / without hair: coverage, thickness, colour (hair shell and hair texture) |
| `fbx_export.py` | FBX export in the Mannequin conventions (rig, eye, brow, lash, hair, ears, mouth and expressions steps) |
| `build_wrinkles.py` | expression wrinkle normal maps and masks in the head's UV layout -> `output/textures/Wrinkle_*`, `wrinkles.json` (curve weights per mask channel), placed by the face's landmarks (after the parameters, before the materials; `WRINKLE_DEBUG=1`: preview of the maps) |
| `build_textures.py` | skin colour textures projected from the photos, eye, brow, lash, hair and mouth textures -> `output/textures` (`TEX_PREVIEW=1`: comparison renders; `-- hair`: brow, lash and hair textures only; `-- mouth`: the mouth map only) |
| `build_materials.py` | skin materials (photo colour, Melanin / Haemoglobin / Roughness, subsurface, the expression wrinkles on the head driven by the shape keys), the eye, brow, lash, hair and mouth materials on the three outputs |
| `build_hair_groom.py` | long hair: a Hair Curves groom (guides draped on both bodies, strands by Geometry Nodes) following the body's shape keys and rig; hair parameters on the body (after the materials) |
| `export_grooms.py` | the hair styles as Alembic grooms for UE5 -> `output/grooms` (after `build_hair_groom.py`; see Hair in UE5) |
| `stages.py`, `stages.sh` | the steps after the UVs with checkpoints, `--changed` / `--from` / `--only` reruns and `--preview` (above) |
| `render_preview.py` | before / after sheets of head crops against the front close-up (`stages.sh --preview`) |
| `render_compare.py`, `render_hand.py`, `render_views.py`, `render_zoom.py` | overlay / close-up renders to `work/renders` |
| `profile_check.py` | centre-line profile deviation vs the side photo, in mm |
| `pose_check.py` | deformation check: extreme poses (arms, elbow, wrist, fist, squat, kick, splits, spine, head), crossing / pinched faces and joint collapse per pose, renders (`POSE_RENDER=<name>`; `POSE_DQS=1`: dual quaternion skinning for comparison): `blender -b output/<sex>_base.blend --factory-startup -P scripts/pose_check.py -- [pose,...]` |

Settings: stature in `common.py` (`HEIGHT`), mesh density per character in `run_all.sh` (body and head quad targets),
nostril/eye/mouth proportions in `face_build.py`.

## Parameters (Blender extension)

`output/base_shared.blend` / `.fbx` holds the male mesh with the character parameters as shape keys (morph targets
in UE5). The expression morph targets (above) are shape keys too.

| shape key | range | what it does |
|---|---|---|
| `Body_Sex` | 0..1 | male to female: body, face and hands; the joints move with it |
| `Body_Height` | -1..1 | about -8% / +8% stature (male 163–192 cm, female 150–180 cm). Legs lengthen most, then the arms, spine and neck; hands and feet change a little, the head not at all. The joints move with it and the feet stay on the ground |
| `Body_Heavy` | 0..1 | more body fat, up to 4.4 cm: belly and waist most, then hips, buttocks, thighs, chest, upper arms, neck and under the chin |
| `Body_Thin` | 0..1 | less body fat in the same places: 40% of `Body_Heavy`, at most 2 cm |
| `Body_Muscle` | 0..1 | larger muscles, up to 2.7 cm: shoulders, chest, back, arms, buttocks, thighs, calves; the waist a little narrower |

`scripts/build_params.py` makes them procedurally on the male mesh; there are no photos of other builds or heights.
- `Body_Height` scales each bone's segment (legs 12%, arms 9%, spine 7%, neck 6%, pelvis 5%, hands and feet 3–4%)
  and skins the mesh with those bones. The morph target is that shape minus what the moved joints already do, like
  `Body_Sex`'s.
- The fat and muscle keys push the skin along its normal, by an amount per bone (from the skin weights) and facing
  (e.g. the belly's front). The joints don't move for them.
  - Each push is limited to 40% of the free space in front of the skin, measured in the male and in the female shape.
  - Where the skin still crosses itself, the push is damped. That is checked for each key alone, for heavy +
    muscle and thin + muscle, at both heights and for both sexes, until nothing new crosses.
- The face is left alone: nothing from 2.5 cm below the mouth up. A heavier face (cheeks, jowls) would need its own
  shapes.
- The keys are computed on the male; with `Body_Sex` they act on the female the same way (the same fat
  distribution).
- `male_base` and `female_base` don't have the body parameters.

`params/ccgp_params.json` lists the parameters: group, label, range, default and end labels. The **CCGP Character**
extension (`blender_ext/ccgp_character/`) shows them as grouped sliders in the 3D view sidebar (N panel, "CCGP" tab),
with reset buttons and "Apply Ranges" (slider ranges from the file). Shape keys the file does not list still appear,
grouped by name prefix (`Face_Jaw` -> "Face").

```bash
bash scripts/build_extension.sh        # -> dist/ccgp_character-<version>.zip
```

The panel starts with a "Hair" section (the long hair's length, density, clumps, frizz, waves and colour) and a
"Skin" section (Melanin, Haemoglobin, Roughness: the skin material's object properties). Whenever a .blend file is
opened, every 3D view shows its sidebar on the "CCGP" tab with the CCGP mesh active, so the parameters are always in
view. "Compare" has two opacity sliders for checking the model against the photos: Model (the materials' alpha; keep
it at 1 for export) and, in `base_shared.blend`, Photos (the reference photo empties: above); the checkbox before
each hides it in the viewport.

**CCGP Screenshot** (Ctrl+Shift+F12, or the camera button in the panel header) saves the Blender window as
`CCGP_<date>_<time>.png` in `work/CCGPScreenshots/` (local, not pushed). If the open .blend is not inside this repo,
it goes to `ccgp_screenshots/` in Blender's user config folder.

Install: Blender > Edit > Preferences > Get Extensions > drop-down (top right) > Install from Disk, pick the zip (or
drag the zip into Blender). With a .blend inside this repo open, the panel reads `params/ccgp_params.json` directly,
so edits show up without rebuilding; elsewhere it uses the copy bundled in the zip.

New parameter: add a shape key named `<Group>_<Name>` and an entry in `params/ccgp_params.json`.
