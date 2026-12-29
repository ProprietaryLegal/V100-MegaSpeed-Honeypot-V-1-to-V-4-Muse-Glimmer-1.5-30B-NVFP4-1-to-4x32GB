#!/usr/bin/env bash
# Gets Meta's model and drafter at pinned revisions, checks every file, and packs both for the number of cards in CUDA_VISIBLE_DEVICES into $PACK_DIR.
# A pack fits one cut: 1, 2 or 4 cards (eight cards use the one for four). For another number run this again; what is there is not fetched again.
# Goes on where it stopped. The server reads the pack and the small files of the model.
source "$(dirname "$0")/env.sh"
[[ -x "$ONECAT" ]] || { echo 'Run scripts/build.sh first.' >&2; exit 1; }

get() {  # get REPOSITORY REVISION FOLDER LIST GIGABYTES
    local repo=$1 revision=$2 folder=$3 list=$4 gb=$5 file need free
    mkdir -p "$folder"
    need=$(( gb - $(du -s --block-size=1000000000 "$folder" | cut -f1) )) free=$(df -P --block-size=1000000000 "$folder" | awk 'NR == 2 {print $4}')
    (( free >= need )) || { echo "$folder needs $need GB more and has $free." >&2; exit 1; }
    while read -r _ file; do
        [[ -e "$folder/$file" ]] && continue
        echo "$file"
        mkdir -p "$(dirname "$folder/$file")"
        curl -fL -C - --retry 5 -o "$folder/$file.part" "https://huggingface.co/$repo/resolve/$revision/$file"
        mv "$folder/$file.part" "$folder/$file"
    done < "$list"
    echo "Checking $repo."
    (cd "$folder" && sha256sum --quiet -c "$ROOT/$list") ||
        { echo "A file in $folder is not the published one (named above). Delete that file and run scripts/model.sh again." >&2; exit 1; }
}
get meta-models/Muse-Glimmer-1.5-30B-NVFP4 10be8b0abc62ea899ac715f7d9ad29517b203604 "$MODEL_DIR" config/model.sha256 18
get meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant 29586efd3008f8df8f0c6fd573ec283e3cd85e43 "$DRAFTER_DIR" config/drafter.sha256 2

if [[ ! -e "$PACK_DIR/pack_meta.json" ]]; then
    parent=$(dirname "$PACK_DIR")
    mkdir -p "$parent"
    free=$(df -P --block-size=1000000000 "$parent" | awk 'NR == 2 {print $4}')
    (( free >= 24 )) || { echo "$PACK_DIR needs 24 GB and has $free. Set PACK_DIR to a folder on another disk." >&2; exit 1; }
    new=$(mktemp -d "$PACK_DIR.XXXXXX")
    trap 'rm -rf "$new"' EXIT
    echo "Packing for a cut over $TP, one to three minutes."
    CUDA_VISIBLE_DEVICES='' ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64" \
        "$ONECAT" pack --model "$MODEL_DIR" --dflash2-dir "$DRAFTER_DIR" --out "$new" --tp "$TP"
    [[ ! -d "$PACK_DIR" ]] || rmdir "$PACK_DIR"
    chmod 755 "$new"
    mv "$new" "$PACK_DIR"
    trap - EXIT
fi
if grep -q '^ONECAT_MG_HEAD=1' "config/switches-$CARDS" && [[ ! -e "$PACK_DIR.head" ]]; then
    echo 'Making the small table with which the drafter ranks words, about a minute.'
    "$BUILD_DIR/draft_head" "$PACK_DIR" "$TP" config/draft-head-1536.f16 "$PACK_DIR.head.new"
    mv "$PACK_DIR.head.new" "$PACK_DIR.head"
fi
echo "The pack for $TP is complete in $PACK_DIR."
