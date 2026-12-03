#!/usr/bin/env bash
# Build the CCGP Character Blender extension: dist/ccgp_character-<version>.zip
# (install: Blender > Edit > Preferences > Get Extensions > drop-down > Install from Disk, or drag the zip into Blender)
cd "$(dirname "$0")/.."
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
EXT=blender_ext/ccgp_character
cp params/ccgp_params.json $EXT/params.json          # bundled copy (the repo file stays the source)
mkdir -p dist
"$B" --factory-startup --command extension validate $EXT || exit 1
"$B" --factory-startup --command extension build --source-dir $EXT --output-dir dist
