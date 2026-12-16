#!/usr/bin/env bash
# Full pipeline. Usage: scripts/run_all.sh [male|female ...]   (from the CCGP folder, Git Bash)
# QuadriFlow occasionally hangs for a given seed, so each low-poly attempt is time-limited and retried.
cd "$(dirname "$0")/.."
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
SEXES="${@:-male female}"
HALF_QUADS_male="3000 1000"
HALF_QUADS_female="1150 1000"
for s in $SEXES; do
  echo "== $s: hull"
  timeout 600 "$B" -b --factory-startup -P scripts/build_hull.py -- $s 2>&1 | grep -E "islands|crotch gap|male bulge|Error|Traceback"
  q=HALF_QUADS_$s
  ok=0
  best=""
  # QuadriFlow layouts vary a lot by seed: build each seed, keep the one with the fewest remaining armpit-join
  # folds and self-intersections (score = folds + 3 x self-intersections + triangle shortfall; stop early at zero)
  for seed in 0 2 3 4 5 6 7 8 9 10 11 12 20; do
    log=$(QF_SEED=$seed timeout 150 "$B" -b work/${s}_hull.blend --factory-startup -P scripts/build_lowpoly.py -- $s ${!q} 2>&1)
    echo "$log" | grep -qE "non-manifold-edges=0" || { echo "== $s: seed $seed failed/non-manifold"; continue; }
    [ output/${s}_base.blend -nt work/${s}_hull.blend ] || continue
    folds=$(echo "$log" | sed -n 's/.*shoulder join folds: [0-9]* -> \([0-9]*\).*/\1/p')
    selfx=$(echo "$log" | sed -n 's/.*self-intersections=\([0-9]*\).*/\1/p')
    tris=$(echo "$log" | sed -n 's/.*tris=\([0-9]*\).*/\1/p' | tail -1)
    # + 1 per 200 triangles below the 12k target (layouts vary ~10% in density by seed)
    under=$(( (12000 - ${tris:-0}) / 200 )); [ $under -lt 0 ] && under=0
    score=$(( ${folds:-99} + 3 * ${selfx:-99} + under ))
    echo "== $s: seed $seed folds $folds self-intersections $selfx $(echo "$log" | grep -oE 'tris=[0-9]+')"
    if [ -z "$best" ] || [ "$score" -lt "$best" ]; then
      best=$score; cp output/${s}_base.blend work/_best_${s}.blend; cp output/${s}_base.fbx work/_best_${s}.fbx; ok=1
      echo "$log" | grep -E "STATS" > work/_best_${s}.txt
    fi
    [ "$score" = 0 ] && break
  done
  if [ $ok = 1 ]; then
    cp work/_best_${s}.blend output/${s}_base.blend; cp work/_best_${s}.fbx output/${s}_base.fbx; cat work/_best_${s}.txt
  fi
  [ $ok = 1 ] || { echo "low-poly FAILED for $s"; continue; }
done
# shared topology: the female is refitted with the male mesh's vertices and faces (her own build is kept in
# work/female_own.blend); output/base_shared.blend holds the male mesh with a "Body_Sex" shape key
if [ output/male_base.blend -nt work/male_hull.blend ] && [ output/female_base.blend -nt work/female_hull.blend ]; then
  echo "== shared topology: male -> female"
  cp output/female_base.blend work/female_own.blend
  timeout 900 "$B" -b work/female_own.blend --factory-startup -P scripts/build_shared.py -- male female 2>&1 |     grep -E "pairs|RBF|fit:|untangle|distance|STATS|saved|Error|Traceback"
  echo "== UVs + material slots (Head, Body)"
  timeout 600 "$B" -b --factory-startup -P scripts/build_uvs.py 2>&1 | grep -E "islands|coverage|flipped|density|saved|Error|Traceback"
  if [ -f ue5/SKM_Manny_Simple.FBX ]; then
    echo "== rig (UE5 Mannequin skeleton)"
    timeout 900 "$B" -b --factory-startup -P scripts/build_rig.py 2>&1 | grep -E "^(male|female):|heat weights|weights:|Body_Sex|saved|ERROR|Error:|Traceback"
    echo "== nose (finer tip, centre line fitted to the side close-up)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_nose.py 2>&1 | grep -E "tip vertex|verts,|Error|Traceback"
    echo "== lips (finer lips and chin crease, profile fitted to the side close-up)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_lips.py 2>&1 | grep -E "lips:|interior|verts,|Error|Traceback"
    echo "== eyeballs (lid opening, inner lid rim, eyeballs; Eye material slot)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_eyes.py 2>&1 | grep -E "eye surface|eye [rl]:|verts,|Error|Traceback"
    echo "== eyebrows (hair cards; Brow material slot)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_brows.py 2>&1 | grep -E "brows:|verts,|Error|Traceback"
    echo "== eyelashes (hair cards; Lash material slot)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_lashes.py 2>&1 | grep -E "eye [rl]:|verts,|Error|Traceback"
    echo "== scalp hair (shell from the close-ups with hair; Hair material slot)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_hair.py 2>&1 | grep -E "thickness|shell|verts,|Error|Traceback"
    echo "== ears (relief in the head mesh, traced on the bald side close-up)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_ears.py 2>&1 | grep -E "ear verts|Error|Traceback"
    echo "== mouth (the lips cut open, mouth bag, teeth, tongue; Mouth material slot)"
    timeout 900 "$B" -b --factory-startup -P scripts/build_mouth.py 2>&1 | grep -E "mouth:|verts,|Error|Traceback"
    echo "== expressions (morph targets: eyeBlinkLeft / Right, jawOpen, mouthSmileLeft / Right)"
    timeout 900 "$B" -b --factory-startup -P scripts/build_expressions.py 2>&1 | grep -E "^(male|female):|morph targets|Error|Traceback"
    echo "== female crotch (round inner thighs, a narrow strip between the legs)"
    timeout 600 "$B" -b --factory-startup -P scripts/build_crotch.py 2>&1 | grep -E "crotch:|saved|Error|Traceback"
    echo "== body parameters (base_shared: Body_Height, Body_Heavy, Body_Thin, Body_Muscle)"
    timeout 1800 "$B" -b --factory-startup -P scripts/build_params.py 2>&1 | grep -E "Body_|untangle|saved|Error|Traceback"
    echo "== expression wrinkle maps (normal maps + masks in the head UVs, weighted by the expression morph targets)"
    timeout 900 "$B" -b --factory-startup -P scripts/build_wrinkles.py 2>&1 | grep -E "landmarks|^map |saved|Error|Traceback"
  else
    echo "== rig skipped: ue5/SKM_Manny_Simple.FBX not found"
  fi
  echo "== skin, eye, brow, lash, hair and mouth textures (photo projection, procedural) + materials"
  timeout 1800 "$B" -b --factory-startup -P scripts/build_textures.py 2>&1 | grep -E "seen by a photo|gains|Error|Traceback"
  timeout 600 "$B" -b --factory-startup -P scripts/build_materials.py 2>&1 | grep -E "^materials:|Error|Traceback"
  echo "== long hair (Hair Curves groom: guides draped on both bodies, strands by Geometry Nodes)"
  timeout 2400 "$B" -b --factory-startup -P scripts/build_hair_groom.py 2>&1 | grep -E "guides|groom of|Error|Traceback"
  echo "== hair grooms for UE5 (Alembic, output/grooms)"
  timeout 1200 "$B" -b --factory-startup -P scripts/export_grooms.py 2>&1 | grep -E "\.abc|Error|Traceback"
  echo "== reference photos in base_shared.blend (image empties, cross-faded by the Sex slider)"
  timeout 600 "$B" -b output/base_shared.blend --factory-startup -P scripts/build_refs.py 2>&1 | grep -E "Ref_|saved|Error|Traceback"
fi
for s in $SEXES; do
  echo "== $s: renders"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_compare.py -- $s lp wire head 2>&1 | grep -E "IOU|Error"
  HAND_ONLY=1 timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_hand.py -- $s lp 2>&1 | grep -E "IOU|Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_palm.py -- $s lp 2>&1 | grep -E "IOU|Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_views.py -- ${s}_lp wire 2>&1 | grep -E "Error"
done
