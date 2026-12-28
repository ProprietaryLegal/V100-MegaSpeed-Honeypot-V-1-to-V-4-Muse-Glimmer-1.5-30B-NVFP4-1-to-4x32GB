#!/usr/bin/env bash
# The measurements of README.md, on the running server. Use a machine that does nothing else. More words go to tools/bench.py; they win.
# Several servers as one arrangement: scripts/bench.sh --url http://127.0.0.1:18052,http://127.0.0.1:18053 --reads "" --contexts "" --turns ""
source "$(dirname "$0")/env.sh"
out="$MUSE_HOME/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
python3 -I tools/bench.py run --url "$URL" --out "$out" --smi "nvidia-smi -i $CUDA_VISIBLE_DEVICES" "$@"
echo "Figures: $out/results.json and $out/SUMMARY.md"
