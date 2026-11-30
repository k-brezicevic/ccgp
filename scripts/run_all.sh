#!/usr/bin/env bash
# Full pipeline. Usage: scripts/run_all.sh [male|female ...]   (from the CCGP folder, Git Bash)
# QuadriFlow occasionally hangs for a given seed, so each low-poly attempt is time-limited and retried.
cd "$(dirname "$0")/.."
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
SEXES="${@:-male female}"
HALF_QUADS_male="1150 1000"
HALF_QUADS_female="1050 1000"
for s in $SEXES; do
  echo "== $s: hull"
  timeout 600 "$B" -b --factory-startup -P scripts/build_hull.py -- $s 2>&1 | grep -E "islands|Error|Traceback"
  q=HALF_QUADS_$s
  ok=0
  for seed in 0 2 3 4 5 6; do
    echo "== $s: low-poly (seed $seed)"
    if QF_SEED=$seed timeout 150 "$B" -b work/${s}_hull.blend --factory-startup -P scripts/build_lowpoly.py -- $s ${!q} 2>&1 \
        | grep -E "STATS|non-manifold edge|Error|Traceback" ; then
      [ -f output/${s}_base.blend ] && [ output/${s}_base.blend -nt work/${s}_hull.blend ] && ok=1 && break
    fi
  done
  [ $ok = 1 ] || { echo "low-poly FAILED for $s"; continue; }
  echo "== $s: renders"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_compare.py -- $s lp wire head 2>&1 | grep -E "IOU|Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_hand.py -- $s lp 2>&1 | grep -E "Error"
  timeout 300 "$B" -b output/${s}_base.blend --factory-startup -P scripts/render_views.py -- ${s}_lp wire 2>&1 | grep -E "Error"
done
