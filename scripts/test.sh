#!/usr/bin/env bash
# The engine's own tests without a card (Rust, and C++ on the processor), then, with --cards, the kernel tests that need idle cards and no recordings.
source "$(dirname "$0")/env.sh"
export ONECAT_SM70_LIB_DIR="$BUILD_DIR/cpp" CARGO_TARGET_DIR="$BUILD_DIR/cargo-test" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
build() { cmake --build "$BUILD_DIR/cpp" --target "$@" -j "$JOBS"; }
if [[ "${1:-}" == --cards ]]; then
    [[ -z "$(server_pid)" ]] || { echo 'Stop the server first.' >&2; exit 1; }
    build test_nvfp4_rows test_row_copies test_exchange_rounds
    echo "== test_nvfp4_rows"; "$BUILD_DIR/cpp/test_nvfp4_rows"
    [[ "$TP" != 1 ]] || { echo 'The other two are about the exchange between cards. Name two or four to run them.'; exit 0; }
    echo "== test_row_copies"; "$BUILD_DIR/cpp/test_row_copies"
    echo "== test_exchange_rounds"; "$BUILD_DIR/cpp/test_exchange_rounds" --tp "$TP"
else
    python3 -I -B tools/test_model.py
    export CUDA_VISIBLE_DEVICES='' ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp"
    layout=(test_nvfp4_ahead test_nvfp4_gated_receive test_nvfp4_split_rows test_gqa_round test_gqa_round_tp2 test_gqa_one test_gqa_tree test_gqa_tree_tp2 test_gqa_tree_one test_local_sandwich test_draft_round test_projected_head test_tp2_word test_prompt_attention)
    build "${layout[@]}"
    for t in "${layout[@]}"; do echo "== $t, addresses only"; "$BUILD_DIR/cpp/$t"; done
    cargo test --manifest-path engine/crates/Cargo.toml --locked --workspace -j "$JOBS"
fi
