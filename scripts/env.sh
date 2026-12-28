#!/usr/bin/env bash
# Every step sources this file: the same folders, tools, cards and port for all of them.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
export MUSE_HOME="${MUSE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/v100-muse}"
if [[ "$MUSE_HOME" != /* || "$(realpath -m "$MUSE_HOME")/" == "$ROOT/"* ]]; then
    echo 'Set MUSE_HOME to an absolute folder outside this checkout.' >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
export CARDS=${#cards[@]}
case "$CARDS" in  # over how many cards every matrix is cut; eight cards are two boards that read together
    1 | 2 | 4) export TP=$CARDS ;;
    8) export TP=4 ;;
    *) echo "CUDA_VISIBLE_DEVICES names $CARDS cards. One server takes 1, 2, 4 or 8." >&2; exit 2 ;;
esac
export PORT="${PORT:-18052}" JOBS="${JOBS:-$(nproc)}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export MODEL_DIR="${MODEL_DIR:-$MUSE_HOME/model}" DRAFTER_DIR="${DRAFTER_DIR:-$MUSE_HOME/drafter}"
export BUILD_DIR="${BUILD_DIR:-$MUSE_HOME/build}" PACK_DIR="${PACK_DIR:-$MUSE_HOME/pack-$TP}" RUN_DIR="$MUSE_HOME/run/$PORT"
ONECAT="$BUILD_DIR/cargo/release/onecat"
URL="http://127.0.0.1:$PORT"

server_pid() {  # prints the process of the server that scripts/start.sh started on this port, nothing when there is none
    local p
    [[ -s "$RUN_DIR/pid" ]] || return 0
    p=$(<"$RUN_DIR/pid")
    [[ -e "/proc/$p" && "$(readlink "/proc/$p/exe" 2>/dev/null)" == "$(realpath -m "$ONECAT")"* ]] && echo "$p" || true
}
