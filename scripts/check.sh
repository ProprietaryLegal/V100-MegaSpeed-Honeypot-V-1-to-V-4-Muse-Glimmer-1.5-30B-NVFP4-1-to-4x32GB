#!/usr/bin/env bash
# check.sh --hardware : are the cards, the links between them, the disks, the memory and the port what this build needs? Changes nothing.
# check.sh            : asks the running server questions with known answers: a sum, a tool call, a picture and a name before a long text.
source "$(dirname "$0")/env.sh"
case "${1:-}" in
    --hardware) exec python3 -I tools/hardware.py ;;
    "") exec python3 -I tools/smoke.py "$URL" ;;
    *) echo "Usage: scripts/check.sh [--hardware]" >&2; exit 2 ;;
esac
