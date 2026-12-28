#!/usr/bin/env bash
# Everything, once: check the machine, build, get the model, start, ask it questions with known answers.
# CUDA_VISIBLE_DEVICES=0,1 scripts/install.sh does it for two cards; one, two, four or eight.
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check.sh --hardware
scripts/build.sh
scripts/model.sh
scripts/start.sh
scripts/check.sh
