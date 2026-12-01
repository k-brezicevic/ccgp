#!/usr/bin/env bash
# Full pipeline. Usage: scripts/run_all.sh [male|female ...]   (from the CCGP folder, Git Bash)
# QuadriFlow occasionally hangs for a given seed, so each low-poly attempt is time-limited and retried.
cd "$(dirname "$0")/.."
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
SEXES="${@:-male female}"
HALF_QUADS_male="1150 1000"
HALF_QUADS_female="1080 1000"
for s in $SEXES; do
  echo "== $s: hull"
  timeout 600 "$B" -b --factory-startup -P scripts/build_hull.py -- $s 2>&1 | grep -E "islands|crotch gap|male bulge|Error|Traceback"
  q=HALF_QUADS_$s
  ok=0
  best=""
  # QuadriFlow layouts vary a lot by seed: build each seed, keep the one with the fewest remaining armpit-join
  # folds and self-intersections (score = folds + 3 x self-intersections; stop early at zero)
  for seed in 0 2 3 4 5 6 7 8 9 10 11 12; do
    log=$(QF_SEED=$seed timeout 150 "$B" -b work/${s}_hull.blend --factory-startup -P scripts/build_lowpoly.py -- $s ${!q} 2>&1)
    echo "$log" | grep -qE "non-manifold-edges=0" || { echo "== $s: seed $seed failed/non-manifold"; continue; }
    [ output/${s}_base.blend -nt work/${s}_hull.blend ] || continue
    folds=$(echo "$log" | sed -n 's/.*shoulder join folds: [0-9]* -> \([0-9]*\).*/\1/p')
    selfx=$(echo "$log" | sed -n 's/.*self-intersections=\([0-9]*\).*/\1/p')
    score=$(( ${folds:-99} + 3 * ${selfx:-99} ))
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
  echo "== $s: renders"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_compare.py -- $s lp wire head 2>&1 | grep -E "IOU|Error"
  HAND_ONLY=1 timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_hand.py -- $s lp 2>&1 | grep -E "IOU|Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_palm.py -- $s lp 2>&1 | grep -E "IOU|Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_views.py -- ${s}_lp wire 2>&1 | grep -E "Error"
done
