# CCGP – low-poly base meshes from reference photos

Male (177.5 cm) and female (164.6 cm) bald base meshes in underwear, generated in Blender 5.1 from front/side/back
photos plus head, hand and foot close-ups. Everything runs headless with Blender's bundled Python (numpy only).

## Output

| file | verts / tris | notes |
|---|---|---|
| `output/male_base.blend` / `.fbx` | 27,590 / 42,200 | A-pose, symmetric; 20,514 quads, 1,112 tris, 8 n-gons (incl. the eyeballs: 724 verts, 1,440 tris; the brow cards: 170 verts, 256 tris; the lash cards: 400 verts, 576 tris; the hair shell: 1,131 verts, 2,130 tris; the mouth interior: 1,279 verts, 2,608 tris; the hair cards: 11,440 verts, 10,400 tris); the low-poly body without self-intersections; expression morph targets: ARKit's 52 blend shapes (below); `Hair_Curl` |
| `output/female_base.blend` / `.fbx` | 27,590 / 42,200 | the male topology refitted to her shape (same vertex order); her own expression morph targets and hair cards |
| `output/base_shared.blend` / `.fbx` | 27,590 / 42,200 | male mesh with the parameters as shape keys (`Body_Sex`: 0 male, 1 female; `Body_Height`, `Body_Heavy`, `Body_Thin`, `Body_Muscle`: below; `Hair_Curl`) and the male expression morph targets |

`male_base.blend` and `female_base.blend` also contain the hidden high-res fitted hull (`<sex>_hull`, useful as a sculpt / shrinkwrap target)
and front/side reference image empties (linked from `References/`, which is not in this repo).

Topology: QuadriFlow body (~2 cm faces) + separately remeshed head (~0.8 cm) joined at the neck; procedural hands
with separate fingers; face rebuilt with concentric loops around the eyes (5), mouth (6), nose wings and nostrils (4 each);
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

Eyes: the lid openings are open, with an inner lid rim (a strip from the lid margin back onto the eyeball, so no gap
shows), and each holds an eyeball (12 mm radius, 1 mm corneal bulge, 24 x 16 segments, pole forward) in the third
material slot `Eye` with its own 0-1 UV square (pupil at the centre). The ball is placed from the head close-ups:
its centre at the iris of the front photo, the corneal apex at the cornea of the side photo, looking straight ahead.
The lids are fitted to it (the photo hull filled the sockets): the lid margin follows the eye outline of the front
photo and lies on the ball, 0.3 mm off it, reaching the canthus depth of the side photo at the corners; the next
rings (lid, crease, orbital rim) follow. The ball follows the `head` bone (the rim takes the lid margin's weights),
and in `base_shared` `Body_Sex` moves it to the female position.

Brows: hair cards, one per brow (16 x 4 quads, 0.4 mm above the skin and lifted further wherever the skin bulges
between the card's vertices) in the fourth material slot `Brow`, with their own 0-1 UV square (u from the head of the
brow to its tail on both sides). Shape and position come from the bald front close-up (`scripts/brow.py`: the
darkest band above each eye, both brows averaged, trimmed where it runs into the shadow beside the nose); each card
vertex is projected from the front onto that sex's head. The cards follow the `head` bone, and in `base_shared`
`Body_Sex` moves them to the female brows. The painted brows in the Head texture stay underneath.

Lashes: hair cards, an upper and a lower one per eye (24 x 3 quads), rooted along the front edge of the lid margin from
near the inner corner to near the outer one, leaving the lid forward and curling up (upper) or down (lower); longest
towards the outer corner (upper 6.8 mm male / 8.5 mm female, lower about half). The fifth material slot `Lash`
(two-sided) with its own 0-1 UV square (upper lid in the upper half, lower lid in the lower half). The cards take the
lid margin's weights, and in `base_shared` `Body_Sex` moves them with the female lids.

Hair: both reference subjects wear a buzz cut, modelled as a shell over the scalp in the sixth material slot `Hair`.
The head close-ups come in pixel-aligned pairs with and without hair (`scripts/hair.py`): where the photo with hair is
clearly darker than the bald one, the scalp has hair (front close-up for the front of the head, side close-up
elsewhere, mirrored). The shell copies the skin faces with hair (either sex, not the ears) plus one ring, lifted along
the normals by the hair's thickness: the median gap between the side close-ups' outlines with and without hair
(male 2.9 mm, female 4.6 mm; the front pair's bald edit is less reliable). The lift tapers to 0.3 mm at the hairline
and over the shell's outer two rings. One UV island (angle-based unwrap, the same in all three files). Each shell
vertex takes the weights of the skin vertex under it, and in `base_shared` `Body_Sex` moves it with that vertex to the
female shell (where only one sex has hair, the other's texture is transparent). Under the shell, the skin texture's
scalp is tinted toward the hair's colour (the roots; up to 80%, by the hair coverage softened over 0.8 cm), so no pale
bald skin shows at the hairline or under the shell's edge.

Parametric hair (`scripts/build_hair_cards.py`): 520 hair cards (strips of 10 quads, 2.0 cm wide at the root, 1.3 cm
at the tip) rooted on the shell, blue-noise spaced (about 1 cm apart), in the eighth material slot `HairCard`. Each
card is built at its full length (24 cm ±15%; its segments shorter near the root) and grown as a strand: from the root
along the comb direction (a side parting 2.5 cm left of the middle, combed away from it and back; behind the crown,
away from the crown), bent down by gravity, held at its own height above the skin (0.05-0.8 cm, so the cards stack
instead of crossing), pulled onto the skull above the ears and pushed out of the body; it drapes over the ears and
stays beside the face (not in front of it). The cards lie flat, facing out. Male and female cards are grown on their
own heads from the same roots (one topology); every card vertex takes its root's skin weights (the head), and in
`base_shared` `Body_Sex` moves the cards to the female's. The sliders hide what is not wanted in the material, so only
the curl moves the geometry:
- `HairLength` (cm, 0-28; 0 = the shell's buzz cut of the photos): a card shows up to its length x its own 0.8-1.2
  factor, the cut ragged per strand.
- `HairDensity` (0-1): cards whose random value is above it are hidden (even thinning).
- `Baldness` (0-1): cards whose balding order is below it are hidden, and the shell fades out the same way. Male
  order: the temples recede, a spot opens at the crown, they meet; a horseshoe round the sides and back stays.
  Female: diffuse thinning over the top, the front hairline kept.
- `HairCurl` (0-1): the `Hair_Curl` shape key (5 cm waves of 0.6 cm, lifted up to 1.2 cm off the head for volume)
  and the curly half of the strand texture.
Where a sex has no hair (its coverage at the card's root), the card is hidden. The per-card data travels in three
extra UV maps (`CardData`: cm from the root, random; `CardCover`: male, female coverage; `CardBald`: male, female
balding order, also on the shell). In Blender `HairLength`, `HairDensity` and `Baldness` are object properties
(sidebar, "Hair"), the curl the `Hair_Curl` shape key; in UE they are Custom Primitive Data 3-6 (set by the character
blueprint, below).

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
camera, so the rows of the shoulder are left out), the bald head close-ups and the hand close-ups (the back of the
hand; the palm, warped onto the mesh hand's outline, also colours the inner forearm; the thumb side, `hand_side.png`,
likewise warped, for the side of the index finger and the hand's radial edge, its thumb cut off as it is posed
differently from the mesh's) and the foot side close-up (`foot_side.png`, the outer side of the foot, warped onto
the mesh foot's outline; flipped, it also gives the inner side its skin detail, except on the toes; `foot_top.png`
for the top of the foot and the toes, fading into the full-body photos at the instep). Where a `<view>_skin.png`
re-shoot in skin-coloured underwear without straps exists (also `head_side_bald_skin.png`), it is used instead, warped
onto the original photo's silhouette, which the mesh was fitted to: `TEX_ALIGN_DEBUG=1` writes
`work/renders/<sex>_align_<view>.png`. Background, grey / white underwear and hair are masked out, and so is the
hanging arm in the side photo for the body behind it; each photo is colour-matched, and its shading by viewing angle
(skin turned away from the camera is darker) is divided out so the photos agree where they meet. The back photo also
colours the back of the neck up to just below the hairline. About 17% of the skin is seen by no photo (inner legs and
upper arms, armpits, soles, the back of the skull): it gets the colour diffused over the mesh from the skin around it
(continuous across UV seams; the photos fade into it over 1 cm) and skin detail (pores, stubble, body hair) mirrored in
from the nearest well-photographed skin of the same UV island, so no area is smooth; `TEX_SEEN_DEBUG=1` writes the
coverage maps (`work/renders/<sex>_<Head|Body>_seen.png`). The nostrils are shaded in around the mesh openings at the
photos' size, the openings being smaller. The textures share the
UVs, so every texture fits every mesh. The `Head` / `Body` materials: photo colour -> skin tone -> Principled BSDF
with subsurface scattering; in `base_shared` the male and female maps blend by `Body_Sex`. The `Eye` material:
`<sex>_Eye_BaseColor.png` (procedural: pupil, iris fibres, limbal ring, sclera; the iris colour from the
bald front close-up, the sclera an off-white of its tint), no skin tone, satin (roughness 0.35, low specular) under a
glossy clear coat (the wet cornea). The `Brow` material: `<sex>_Brow_BaseColor.png` (procedural hair strands with
alpha: density from the darkness of the photo's brow, directions by the usual growth pattern: upright at the head,
flattening towards the tail; the colour of the photo's brow hair), alpha dithered, no skin tone. The `Lash` material:
`<sex>_Lash_BaseColor.png` (procedural lashes with alpha, leaning towards the outer corner, tapering; the brow hair
colour, darker), two-sided, alpha dithered. The `HairCard` material: `<sex>_HairCard_BaseColor.png` (1024 x 2048:
procedural strands, 100 per card strip, straight in the left half, curly in the right; the scalp hair's median colour,
roots darker; alpha faded at each strip's sides), two-sided, alpha dithered, times the sliders' visibility (above).
The `Hair` material: `<sex>_Hair_BaseColor.png` (1024 px; alpha = the
hair coverage from the close-ups, with a ragged hairline; colour = the side close-up's hair, blurred and partly evened
out, unseen parts the median hair colour, times procedural short strands running down from the crown), alpha
dithered, roughness 0.6. The `Mouth` material: `<sex>_Mouth_BaseColor.png` (1024 px, procedural: the bag dark red,
darker towards the back; ivory crowns with dark gaps between the teeth, pink gums, the back teeth in the shade; a pink
tongue with a groove), no skin tone, wet (roughness 0.3), a little subsurface scattering. Skin controls
(object
custom properties, "Skin" in the CCGP Character panel; 0 = as photographed):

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
Face Guard -> Output Pose) and sets it as the Post Process Anim Blueprint of both meshes. Then Set Morph Target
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
`ClearCoatRoughness` 0.03; male / female maps blended by `BodySex`) -> `MI_CCGP_Eye` / `MI_CCGP_Female_Eye`. The
brows: `T_CCGP_<Sex>_Brow_BaseColor` -> `M_CCGP_Brow` (Masked, dithered opacity mask from the texture's alpha,
`Roughness` 0.55) -> `MI_CCGP_Brow` / `MI_CCGP_Female_Brow`; the lashes the same way, two-sided: `M_CCGP_Lash` ->
`MI_CCGP_Lash` / `MI_CCGP_Female_Lash`; the scalp hair too (`Roughness` 0.6): `M_CCGP_Hair` -> `MI_CCGP_Hair` /
`MI_CCGP_Female_Hair` (its opacity also fades with `Baldness`, Custom Primitive Data 5). The hair cards:
`T_CCGP_<Sex>_HairCard_BaseColor` -> `M_CCGP_HairCard` (two-sided, Masked, dithered; `Roughness` 0.6; a Custom node
samples the straight / curly halves by `HairCurl` and hides cards by `HairLength`, `HairDensity`, `Baldness` and the
coverage from UV channels 1-3: Custom Primitive Data 3, 4, 5, 6) -> `MI_CCGP_HairCard` / `MI_CCGP_Female_HairCard`. The mouth interior: `T_CCGP_<Sex>_Mouth_BaseColor` -> `M_CCGP_Mouth` (`Roughness` 0.3) ->
`MI_CCGP_Mouth` / `MI_CCGP_Female_Mouth`. Both meshes are imported with their morph targets (`SKM_CCGP_Base`:
`Body_Sex`, the body parameters, the expressions, `Hair_Curl` and `CCGP_tongueLift`; `SKM_CCGP_Female`: the
expressions, `Hair_Curl` and `CCGP_tongueLift`).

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
| 0 | 42,200 | 1.0 | the FBX |
| 1 | 21,100 | 0.5 | the hair cards keep their shape |
| 2 | 10,550 | 0.25 | mouth interior, lashes and hair cards hidden |
| 3 | 5,270 | 0.125 | mouth interior, lashes and hair cards hidden |

All morph targets (the body parameters and the expressions) are carried over to every LOD; the imported normals and up to 8
bone influences are kept; vertices are welded only within 0.01 mm (the default 1 mm would close the lips' 0.2 mm gap
for good). From LOD 2 the reduced cheeks cut further inwards than the mouth interior's 1.5 mm clearance, so it would
show through the skin: its section is hidden there (an open mouth is a few pixels at that size, showing what is
behind the head), and so are the lash cards and the hair cards, which break up (the shell's buzz cut stays). The reduced lids no longer close fully with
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
[-BodyHeavy=0] [-BodyThin=0] [-BodyMuscle=0] [-Melanin=0] [-Haemoglobin=0] [-HairLength=0] [-HairDensity=1] [-Baldness=0]
[-HairCurl=0]` sets up a character blueprint for it:
- Mesh = `SKM_CCGP_Base`.
- Instance-editable variables (category CCGP): `BodySex` (0–1), `BodyHeight` (-1..1), `BodyHeavy`, `BodyThin` and
  `BodyMuscle` (0–1), `Melanin` (-1..4) and `Haemoglobin` (-0.5..0.5), `HairLength` (cm, 0–28), `HairDensity`,
  `Baldness` and `HairCurl` (0–1), and `Expressions` (expression name -> value,
  empty by default: e.g. `mouthSmileLeft` 1 and `browInnerUp` 0.5 for a posed face, wrinkles included, in the editor).
- In the Construction Script (editor preview) and on BeginPlay (game): Mesh -> Set Morph Target (`Body_Sex` from
  `BodySex`, `Body_Height` from `BodyHeight`, and so on, `Hair_Curl` from `HairCurl`) -> CCGP Set Expressions (`Expressions`) -> Set Custom
  Primitive Data Float (0 `BodySex`, 1 `Melanin`, 2 `Haemoglobin`, 3 `HairLength`, 4 `HairDensity`, 5 `Baldness`, 6 `HairCurl`).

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
bash scripts/run_all.sh male female                             # hull -> low-poly -> shared -> UVs -> rig -> nose -> lips -> eyes -> brows -> lashes -> hair -> ears -> mouth -> expressions -> parameters -> hair cards -> skin -> renders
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
| `build_shared.py` | refit the male topology to the female shape -> `female_base`, `base_shared` (shape key); her nostrils take the male's ring layout (affine fit to the skin around them: the fit crumpled them on her smaller nose) |
| `build_uvs.py` | seams, UVs and the Head / Body material slots for the three outputs (`UV_DRY=1`: report only) |
| `build_rig.py`, `rig_joints.py` | UE5 Mannequin skeleton + weights for the three outputs (`RIG_DRY=1`: report only) |
| `build_nose.py` | finer nose (one subdivision of the lobule, columella and ridge strip), centre line from the nasion down fitted to the side close-up with hair; each sex to its own photo (after the rig) |
| `build_lips.py` | finer lips and chin crease (one subdivision), profile from below the nose to the chin fitted to the side close-up, the lips' sides kept behind its silhouette, the mouth's strip subdivided flat, its lip line set behind the lips (after the nose, before the eyes) |
| `profile_fit.py` | shared by the nose, lips and ears steps: photo outline, one subdivision with the same topology in the three files (new vertices renumbered alike: `renumber`), centre-line fit with falloff, `Body_Sex` |
| `build_eyes.py` | eyeballs, open lid openings with inner rims, `Eye` material slot (after the rig: it keeps the weights and `Body_Sex`) |
| `build_brows.py` | brow hair cards, `Brow` material slot (after the eyes) |
| `brow.py` | the brows in the front close-up: outline, card layout (brow cards and brow texture) |
| `build_lashes.py` | eyelash cards (upper and lower lid), `Lash` material slot (after the brows) |
| `build_hair.py` | scalp hair shell (buzz cut), `Hair` material slot (after the lashes) |
| `build_ears.py` | ear relief in the head mesh: the ears' front subdivided twice, relief from the anatomy traced on the bald side close-up, front wall relaxed (after the hair, before the mouth) |
| `build_mouth.py` | the lips cut open, mouth bag, teeth and tongue, `Mouth` material slot (after the ears, before the expressions; `MOUTH_REMOVE=1` undoes it exactly: run that before re-running an earlier head step) |
| `build_expressions.py` | expression morph targets: ARKit's 52 blend shapes, by their names and in their order, and `CCGP_tongueLift` for the UE face guard (after the mouth, before the parameters) |
| `build_params.py` | body parameters on `base_shared`: `Body_Height` (joints and joint-compensated morph, `output/ccgp_joint_offsets.json` for UE), `Body_Heavy`, `Body_Thin`, `Body_Muscle` (after the expressions, before the textures; `PARAMS_PREVIEW=<name>`: renders only, `PARAMS_FOCUS=<z>,<size>` for close-ups) |
| `build_hair_cards.py` | parametric hair: hair cards grown from the shell, `HairCard` material slot, `Hair_Curl` shape key, per-card data in UV maps (after the parameters, before the textures; rerun after `build_hair.py`, which removes them) |
| `hair.py` | the scalp hair in the close-ups with / without hair: coverage, thickness, colour (hair shell and hair texture) |
| `fbx_export.py` | FBX export in the Mannequin conventions (rig, eye, brow, lash, hair, ears, mouth and expressions steps) |
| `build_wrinkles.py` | expression wrinkle normal maps and masks in the head's UV layout -> `output/textures/Wrinkle_*`, `wrinkles.json` (curve weights per mask channel), placed by the face's landmarks (after the parameters, before the materials; `WRINKLE_DEBUG=1`: preview of the maps) |
| `build_textures.py` | skin colour textures projected from the photos, eye, brow, lash, hair, hair card and mouth textures -> `output/textures` (`TEX_PREVIEW=1`: comparison renders; `-- hair`: brow, lash, hair and hair card textures only; `-- mouth`: the mouth map only) |
| `build_panel.py` | the CCGP Character panel embedded in the three .blend files (text block, registered on load), sidebar open, Material Preview, framed (last step) |
| `build_materials.py` | skin materials (photo colour, Melanin / Haemoglobin / Roughness, subsurface, the expression wrinkles on the head driven by the shape keys), the eye, brow, lash, hair, hair card and mouth materials on the three outputs |
| `render_compare.py`, `render_hand.py`, `render_views.py`, `render_zoom.py` | overlay / close-up renders to `work/renders` |
| `profile_check.py` | centre-line profile deviation vs the side photo, in mm |
| `pose_check.py` | deformation check: extreme poses (arms, elbow, wrist, fist, squat, kick, splits, spine, head), crossing / pinched faces and joint collapse per pose, renders (`POSE_RENDER=<name>`; `POSE_DQS=1`: dual quaternion skinning for comparison): `blender -b output/<sex>_base.blend --factory-startup -P scripts/pose_check.py -- [pose,...]` |

Settings: stature in `common.py` (`HEIGHT`), mesh density per character in `run_all.sh` (body and head quad targets),
nostril/eye/mouth proportions in `face_build.py`.

## Parameters (Blender panel)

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
panel (`blender_ext/ccgp_character/`) shows them all as grouped sliders in the 3D view sidebar (N panel, "Item" tab):
Body; Hair (curl, length, density, baldness); Skin (Melanin, Haemoglobin, Roughness: the skin material's object
properties); then, closed, the shape keys the file does not list, grouped by name prefix (`Face_Jaw` -> "Face"; the
ARKit expressions under "Expressions"). Reset buttons per slider and "Reset All"; "Apply Ranges" sets the slider
ranges from the file. It shows the scene's CCGP mesh even when nothing (or something else) is selected.

The panel comes with the output .blend files: `scripts/build_panel.py` (the last pipeline step) embeds it as the text
block `ccgp_character_panel.py`, marked Register, with the parameter file as a fallback, and saves the files with the
sidebar open, in Material Preview, framed on the character. On opening, Blender asks to "Allow Execution" (Python in
the file); allow it (or Preferences > Save & Load > Auto Run Python Scripts) and the panel is there, in the "Item" tab
below Transform (a script cannot choose the sidebar's tab or the panel order). For other files, install the same code
as an extension (then the embedded copy stays idle):

```bash
bash scripts/build_extension.sh        # -> dist/ccgp_character-<version>.zip
```

Install: Blender > Edit > Preferences > Get Extensions > drop-down (top right) > Install from Disk, pick the zip (or
drag the zip into Blender). With a .blend inside this repo open, the panel reads `params/ccgp_params.json` directly,
so edits show up without rebuilding; elsewhere it uses the copy bundled in the zip.

New parameter: add a shape key named `<Group>_<Name>` and an entry in `params/ccgp_params.json`.
