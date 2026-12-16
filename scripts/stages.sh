#!/usr/bin/env bash
# The build steps after the UVs, with checkpoints, partial reruns and a quick preview: see scripts/stages.py.
#   scripts/stages.sh --changed eyes | --from eyes | --only textures | --preview eyes | --list | --undo
cd "$(dirname "$0")/.."
PY="${CCGP_PY:-/c/Program Files/Blender Foundation/Blender 5.1/5.1/python/bin/python.exe}"
exec "$PY" -u scripts/stages.py "$@"
