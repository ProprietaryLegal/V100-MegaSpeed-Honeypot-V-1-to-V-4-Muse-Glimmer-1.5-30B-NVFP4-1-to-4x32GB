#!/usr/bin/env bash
# Starts a server on the cards of CUDA_VISIBLE_DEVICES and waits until it answers. More words go to `onecat serve`; they win over the ones here.
#   CUDA_VISIBLE_DEVICES=0 scripts/start.sh                      one card
#   CUDA_VISIBLE_DEVICES=0,1 scripts/start.sh                    two cards
#   scripts/start.sh                                             four cards of one board, 0,1,2,3
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 scripts/start.sh        two boards read together, the first four cards write
# Several servers beside each other: give each its own cards and its own PORT.
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -z "$p" ]] || { echo "A server runs already on this port, process $p, $URL." >&2; exit 1; }
[[ -x "$ONECAT" ]] || { echo 'Run scripts/build.sh first.' >&2; exit 1; }
[[ -s "$PACK_DIR/pack_meta.json" ]] || { echo "There is no pack for $TP in $PACK_DIR. Run scripts/model.sh with the same CUDA_VISIBLE_DEVICES first." >&2; exit 1; }
python3 -I tools/hardware.py --start
while IFS='= ' read -r name value _; do  # what you set yourself wins
    [[ "$name" == ONECAT_* ]] && export "$name=${!name-$value}"
done < "config/switches-$CARDS"

arguments=("$@")
default() {  # a flag of ours, unless you gave the same one
    local word
    for word in "${arguments[@]}"; do [[ "$word" == "$1" || "$word" == "$1="* ]] && return; done
    arguments+=("$@")
}
default --served-name muse-glimmer
default --host 127.0.0.1
default --max-concurrency "$([[ $CARDS == 1 ]] && echo 4 || echo 16)"

mkdir -p "$RUN_DIR"
log="$RUN_DIR/server-$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$log" "$RUN_DIR/server.log"
setsid env ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64" \
    "$ONECAT" serve --model "$MODEL_DIR" --pack-dir "$PACK_DIR" --tp "$TP" --port "$PORT" "${arguments[@]}" > "$log" 2>&1 < /dev/null &
p=$!
echo "$p" > "$RUN_DIR/pid"
echo "Starting on $CARDS card(s), process $p, log $log"
until curl -sf -m 3 "$URL/ready" > /dev/null; do
    [[ -e "/proc/$p" ]] || { echo 'The server ended while starting:' >&2; tail -n 20 "$log" >&2; exit 1; }
    sleep 1
done
echo "Ready at $URL."
