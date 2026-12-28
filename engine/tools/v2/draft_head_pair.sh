#!/usr/bin/env bash
# Rebind the four Muse ranking tables to a pair of contiguous TP2 shards.
# Usage: bash draft_head_pair.sh TP4_PACK TP2_PACK
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected TP4_PACK TP2_PACK' >&2; exit 2; }
four=$(realpath -e "$1")
two=$(realpath -e "$2")
source_head=$four.head
dest=$two.head
[[ ! -e $dest && ! -L $dest ]] || { echo "$dest already exists" >&2; exit 1; }
index=$(realpath -e "$(dirname "$0")/draft_head_index.sh")
read -r magic width hidden words live ranks seed samples < <(od -An -tu4 -N32 -w32 "$source_head")
[[ $magic == 826820429 && $width == 1536 && $hidden == 6656 && $words == 50560 &&
   $live == 202048 && $ranks == 4 && $seed == 1 && $samples -gt 0 &&
   $(stat -c%s "$source_head") == 185475200 ]] || { echo 'wrong Muse head format' >&2; exit 1; }

work=$(mktemp -d "$dest.XXXXXXXX")
trap 'rm -f "$work"/{two,four}/rank{0,1,2,3}.tsv "$work"/new; rmdir "$work"/{two,four} "$work"' EXIT
mkdir "$work"/{two,four}
(cd "$work/four" && bash "$index" "$four")
(cd "$work/two" && bash "$index" "$two" 2)
for i in 0 1 2 3; do
  r=$((i / 2))
  a=$four/rank$i.1cw
  b=$two/rank$r.1cw
  cmp -n 8 -i "48:$((32 + 8 * i))" "$a" "$source_head"
  while read -r name part off bytes scale; do
    read -r other rank start len gain < <(awk -v key="$name" '$1 == key' "$work/two/rank$r.tsv")
    [[ $other == "$name" && $gain == "$scale" ]]
    if [[ $name == dflash2.candidate_selector.hidden_projection.weight ]]; then
      [[ $rank == 0 && $part == 0 && $len == "$bytes" ]]
      cmp -n "$bytes" -i "$off:$start" "$four/rank0.1cw" "$two/rank0.1cw"
    else
      [[ $part == "$i" && $rank == "$r" && $len == "$((2 * bytes))" ]]
      cmp -n "$bytes" -i "$off:$((start + i % 2 * bytes))" "$a" "$b"
    fi
    echo "verified rank $i -> $r $name ($bytes bytes)"
  done < "$work/four/rank$i.tsv"
done

# Only the local width, rank count and manifest tags change. Preserve
# calibration, rotation and all four tables in their original order.
cp "$source_head" "$work/new"
u32() {
  local x=$1
  for ((i=0; i<4; ++i)); do printf '%b' "$(printf '\\%03o' "$((x >> (8*i) & 255))")"; done
}
u32 "$((2 * words))" | dd of="$work/new" bs=1 seek=12 conv=notrunc status=none
u32 2 | dd of="$work/new" bs=1 seek=20 conv=notrunc status=none
{
  for r in 0 1; do dd if="$two/rank$r.1cw" bs=1 skip=48 count=8 status=none; done
  dd if=/dev/zero bs=16 count=1 status=none
} | dd of="$work/new" bs=1 seek=32 conv=notrunc status=none
ln "$work/new" "$dest"
