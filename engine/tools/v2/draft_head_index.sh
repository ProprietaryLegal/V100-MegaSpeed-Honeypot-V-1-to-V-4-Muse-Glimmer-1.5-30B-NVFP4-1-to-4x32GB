#!/usr/bin/env bash
# Run in an empty working directory. Emit the CPU reference indexes for the
# Muse pack. Only the packed head and selector tables are used.
set -euo pipefail
tp=${2:-4}
[[ $tp = 2 || $tp = 4 ]]
for ((i=0; i<tp; i++)); do
  file="$1/rank$i.1cw"
  read -r start len base <<< "$(od -An -N24 -j16 -tu8 -w24 "$file")"
  test "$start" = 80 && test "$len" -le "$((base-start))"
  dd if="$file" iflag=skip_bytes,count_bytes skip="$start" count="$len" status=none |
    jq -er --argjson rank "$i" --argjson base "$base" --argjson tp "$tp" '
      select(.rank==$rank and .tp_size==$tp and .model_arch=="MuseGlimmerForConditionalGeneration")
      | .file_data_offset_in_arena as $off | .tensors[]
      | select((.name=="lm_head.weight_packed" and .layout=="nvfp4_raw") or
               .name=="lm_head.weight_scale" or (.name|startswith("dflash2.candidate_selector.")))
      | [.name, (if .replicated then 0 else $rank end),
         (.offset+$base-(if .replicated then 0 else $off end)), .nbytes, .global_scale]
      | @tsv' > "rank$i.tsv"
  test "$(wc -l < "rank$i.tsv")" = 5
done
