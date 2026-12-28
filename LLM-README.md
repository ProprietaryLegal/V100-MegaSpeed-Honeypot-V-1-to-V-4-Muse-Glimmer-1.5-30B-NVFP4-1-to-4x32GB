# For an agent that works on this build

The engine is in `engine/`, 1CatRT with our changes on top. The first commit of this repository is 1CatRT as published, so `git diff $(git rev-list --max-parents=0 HEAD) HEAD -- engine` shows all that we changed. Upstream's own rules for the code are in `engine/AGENTS.md` and `engine/docs/contributing/`.

## The model in one paragraph

Dense, 52 layers in groups of four: three see the last 2,048 tokens, the fourth the whole chat. Hidden size 6,656, feed-forward 19,968 (SwiGLU), 32 query heads and 2 key-value heads of 128, vocabulary 202,048. Weights are NVFP4: 4 bits, an 8-bit scale for 16 of them. The drafter is DFlash 2 with five layers and proposes up to seven words a round, with 16 candidates each. Tensor parallel over one, two or four cards; the word table and the history of the chats lie on every card in their own part.

## Where a switch is read and what it reaches

Paths are under `engine/crates/onecat-models/src/`, `engine/crates/onecat-engine/src/` and `engine/csrc/`. The names begin with `ONECAT_MG_`. A switch is off when it is absent or 0.

| Switch | Read in | Kernel | Test in `sm70/tests/` |
|---|---|---|---|
| `AHEADG` | its kernel; `muse_glimmer/types.rs` asks whether it is ready, `muse_glimmer/layers.rs` uses it | `sm70/kernels/gemm/nvfp4_gated_receive.cu` | `test_nvfp4_gated_receive` |
| `AHEADQ` | the same | `sm70/kernels/gemm/nvfp4_ahead.cu`, `push_sandwich_receive.cuh` | `test_nvfp4_ahead` |
| `ATTN1`, `COMPACT`, `LONGKV` | the same | `sm70/kernels/attention/gqa_round.cu` | `test_gqa_round`, `test_gqa_round_tp2`, `test_gqa_one` |
| `DRAFTER` | `blocks/mg_clock.rs`, `blocks/dflash2/columns.rs` | `sm70/kernels/gemm/nvfp4_columns.cu`, `norm_quant/draft_norm.cu` | `test_draft_round` |
| `HEAD` | `blocks/mg_clock.rs`, `blocks/dflash2/head.rs`; its table is made by `tools/draft_head.cc` | `sm70/kernels/gemm/projected_topk.cu` | `test_projected_head` |
| `TREE` (needs `ATTN1` and `SURE`) | `muse_glimmer/mod.rs`, `muse_glimmer/tree.rs`, `draft_tree.rs` | `sm70/kernels/attention/gqa_round.cu`, `sm70/kernels/attention/kv_rows_keep.cu` | `test_gqa_tree`, Rust tests |
| `SURE` | `muse_glimmer/mod.rs`, `muse_glimmer/sure.rs` | none of its own | Rust tests |
| `SAMPLED` | `muse_glimmer/mod.rs`, `muse_glimmer/dflash2.rs` | none of its own | Rust tests |
| `COPY`, `WIDECOPY` | `engine/mod.rs`, `scheduler/chat_copy.rs`, `muse_glimmer/dflash2.rs` | none of its own | Rust tests |
| `GLOBAL` | `sm70/kernels/attention/paged_attn_prefill_d128.cu` | `sm70/kernels/attention/paged_attn_prefill_d128_global.cuh` | `test_prompt_attention` |
| `DFROWS` | `muse_glimmer/dflash2.rs`, `blocks/dflash2/own_rows.rs` | none of its own | Rust tests |
| `LASTKV` | `muse_glimmer/mod.rs`; `muse_glimmer/types.rs` (`ends_with_kv`), `muse_glimmer/runner.rs` (`takes_passes_without_words`), `muse_glimmer/layers.rs`, `muse_glimmer/parts.rs` | none of its own | Rust tests |
| `DFSKIP` | `muse_glimmer/mod.rs`, `muse_glimmer/dflash2.rs`, `blocks/dflash2/own_rows.rs`; the places come from `scheduler/tail_snapshot.rs` (`places_to_write_from`) | none of its own | Rust tests |
| `SHAREROWS` | `blocks/mg_clock.rs`, `muse_glimmer/layers.rs` (`SHARED_ROUNDS`) | none of its own | Rust tests |
| `RELAY`, with `RELAY_CUT` (which layers) and `RELAY_PASSES_AS` (one board cuts a prompt as so many boards would) | `engine/relay.rs`, `scheduler/relay_passes.rs`, `muse_glimmer/relay.rs` | none of its own | Rust tests |
| `MANYHEAD`, `MANYDRAFT` | `blocks/mg_clock.rs`, `blocks/dflash2/head.rs`, `blocks/dflash2/columns.rs` | the kernels of `HEAD` and `DRAFTER` with a second block index | `test_projected_head`, `test_draft_round` |
| `SEVERAL` | `sm70/kernels/gemm/nvfp4_split_rows.cuh` | the same file | `test_nvfp4_split_rows` |
| `BEST` | `blocks/mg_clock.rs`, `muse_glimmer/words.rs` | 1CatRT's `onecat_local_argmax_remap_fp16` and `onecat_comm_top1x_argmax` | `test_tp2_word` |
| `ONENORM` | `core/kernels/norm_quant/local_sandwich.cu` | the same file | `test_local_sandwich` |
| `SCRATCH` | `muse_glimmer/single.rs` | none of its own | Rust tests |

## Rules that cost us something

- **A program that waits for another card must be loaded before the first wait.** The first launch of a kernel loads its code under a lock of the process and waits until the card is empty. A card that waits for a neighbour's rows never is, and the neighbour's thread wants the lock. The server loads everything at the start; memory is never allocated while a stream may wait for a peer.
- **Every exchange between the cards has a place in one order.** All of them share two mailboxes and one counter. All ranks read the same switches; a card that chose another program than its neighbours would stand still.
- **A kernel gives a row the same bits whoever is beside it.** Chats share history, and a draft is checked in a batch and later read again alone. Each kernel test compares every row at every place among 1 to 8.
- **Count the drafts in the engine's price list only where the drafter made them.** Copied drafts taught it a wrong price once, and sampled essays became 3 to 4 % slower.
- **The rows of a tree are not words that follow each other.** Log-probabilities, penalties, bias and grammar masks are applied row by row, so a chat that asks for one of them keeps a chain (`scheduler/policy.rs`, `width_is_chosen`). Whoever loosens that must mend these first.
- **Large copies between two boards go in pieces of 64 KB, none across a multiple of it.** On our machine one way between boards delivers damaged words in larger pieces. `RELAY` keeps to that everywhere.
- **Ask a second question before you trust a memory plan.** On one card the engine left one place for the state of a chat. The state behind the answer took the place of the one that the next question starts from, and every question read the whole chat again. No answer was wrong, so only the clock showed it. `tools/bench.py run --turns 900` fails when it happens.
- **Ask the third question too.** With two places, both could be held at the moment when a new question was planned, and its state was never saved. Each later question then read a little more again. The engine now gives a state its place when the pass is done (`prompt_saves_of`).
- **Power is the limit, not the clock.** A kernel that moves less data gains twice.

## Tests

`scripts/test.sh` runs the engine's Rust tests and the C++ tests without a card. `scripts/test.sh --cards` runs the kernel tests that need idle cards and no recordings. The replays (`test_nvfp4_ahead`, `test_nvfp4_gated_receive`, `test_gqa_round`, `test_gqa_tree`, `test_draft_round`, `test_projected_head`, `test_prompt_attention`) want inputs recorded from the running model; each test's first lines say how. `ONECAT_MG_AB=<file>` with a switch set to `ab` writes the time of each round, old and new form by turns.
