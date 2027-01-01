#!/usr/bin/env bash
# run.sh CARD [CARD ...]   One, two or four V100s with 32 GB, as nvidia-smi numbers them; two and four linked by NVLink.
# Fetches the V100 Megaspeed Honeypot engine in the version that ENGINE names, then builds, packs and starts it.
# The settings are the engine's: WEIGHTS, PICTURES, CARDS_EACH, PORT, OPTIONS, CUDA, HONEYPOT_HOME (engine/scripts/muse.sh).
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -gt 0 ]] || { echo "Give one, two or four cards, for example: ./run.sh 0 1 2 3" >&2; exit 1; }
version=$(cat ENGINE)
if [[ ! -d engine ]]; then
  git clone --branch "$version" --depth 1 https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git engine
elif [[ $(git -C engine describe --tags --exact-match 2> /dev/null) != "$version" ]]; then # after a git pull of this repository
  git -C engine fetch --depth 1 origin "refs/tags/$version:refs/tags/$version"
  git -C engine checkout -q "$version"
fi
exec engine/scripts/muse.sh "$@"
