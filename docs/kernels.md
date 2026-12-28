# What we changed in the engine, and what it gained

The base is [1CatRT](https://github.com/1CatAI/1CatRT) at `dda0dd0ef4`, which already runs this model well. Everything below lies in `engine/` on top of it; `git diff` between the first two commits of this repository shows it whole. Each change of ours is a switch and off by default. What we took from open pull requests of 1CatRT, except #2348 (`SHAREROWS`), and two faults that we mended, is always on and has [its own table](#always-on). `config/switches-1`, `-2`, `-4` and `-8` turn on the ones that the measured build uses on so many cards.

A round is one step of writing: up to seven drafts of the drafter, or up to 15 words copied from the chat, and one check by the model. "Layer" times are replays with the model's real weights and recorded inputs, old and new in turn in one process. "Server" is the whole server: either a clock that switches between old and new from one block of rounds to the next, or two starts with and two without. All on four cards unless a line says otherwise, power limit 185 or 200 W.

**What stays the same.** A draft is a proposal. The model checks every one, so what changes only the drafts leaves a greedy answer as it is, but for ties: another number of rows in a check, or another place among them, moves the last digits of the scores (0.011 at most in the one of 30 answers where we saw it, with the same words). The kernels in the model's own layers were compared with an FP64 sum of the same weights and inputs: `AHEADQ`, `AHEADG` and `DRAFTER` give the same bits as the programs they replace. `ATTN1`, `COMPACT`, `LONGKV` and `GLOBAL` add in another order, with an error against that sum no larger than 1CatRT's own.

## Writing

| Switch `ONECAT_MG_` | What it does | Measured | Where |
|---|---|---|---|
| `AHEADG` | The sum of the attention's output over the cards, the norm and the gate-and-up multiply are one program. Its blocks read their first weights while the neighbours' numbers are still arriving. | Layer, 8 rows: 127.5 → 122.6 µs. Server: 398 → 412 tokens a second (+3.6 %), the same 14 answers | `gemm/nvfp4_gated_receive.cu` |
| `AHEADQ` | The same for the other exchange of a layer and the query, gate, key and value multiply behind it. | Server: round -1.3 % (8 rows) and -1.7 % (5 rows) | `gemm/nvfp4_ahead.cu`, `gemm/push_sandwich_receive.cuh` |
| `ATTN1`, `COMPACT`, `LONGKV` | Norm, key and value write, attention and the closing sum of a round in one launch. The rows of a chat share the reads of its history, in smaller tiles, with a form of its own for long chats. | Server: round -1.6 % behind 2,000 tokens, -2.2 to -3.3 % behind 30,000, up to -8.6 % behind 100,000 | `attention/gqa_round.cu` |
| `DRAFTER` | The drafter's first matrix is cut by columns over the cards; its five layers get their keys and values in one launch and queries in one; norms keep their numbers in registers. | Server: round -0.35 ms, +3.0 % | `gemm/nvfp4_columns.cu`, `norm_quant/draft_norm.cu`, `blocks/dflash2/columns.rs` |
| `HEAD` | The drafter ranks 202,048 words for every draft. It does so with 1,536 columns in 4 bits instead of 6,656, and gives the best 256 of a card their exact scores. `scripts/model.sh` makes the table from the model. | Server: round -0.23 to -0.25 ms, +2.3 %. On 6,076 draft rows of answers it had not seen no kept draft was lost | `gemm/projected_topk.cu`, `blocks/dflash2/head.rs`, `tools/draft_head.cc` |
| `MANYHEAD`, `MANYDRAFT` | The same two for several chats in one round, `MANYHEAD` for 2 to 8, `MANYDRAFT` for 2. Each block takes eight drafts, whoever they belong to, so every draft is summed in the order it would have alone. | Server, seven drafts a chat: both together a round of two chats -4.7 %; `MANYHEAD` alone -1.7 % with two, -0.9 % with four | `gemm/projected_topk.cu`, `gemm/fp8_lm_head.cu`, `gemm/nvfp4_columns.cu` |
| `SEVERAL` | Two chats in one round, 9 to 16 rows: the query, gate, key and value multiply decodes a weight once and uses it for both groups of eight rows. | Server: a round of two chats -4.0 % (13,843 → 13,289 µs) | `gemm/nvfp4_split_rows.cuh` |
| `SHAREROWS` | Five to seven chats in one round, 33 to 56 rows: in the exchanges of a layer every card adds up and norms its part of the rows for all of them, instead of all rows for itself. After pull request [#2348](https://github.com/1CatAI/1CatRT/pull/2348) by Jozkah. | Server, old and new by turns: 40 rows -3.1 % on four cards and -4.3 % on two, 48 rows -5.4 and -3.5 %, 56 rows -0.9 and -1.1 %. 64 rows are not shorter and keep the old way | `muse_glimmer/layers.rs` |
| `TREE` | The seven drafts of a chat that writes alone are a tree instead of a chain, in the same eight rows: where the drafter was unsure, its second choice and what would follow it are checked in the same round. A small table says which rows see each other; the keys and values of the path that is kept move to their places afterwards. The planner follows [NInfer-all](https://github.com/iamwavecut/ninfer-all), the move an idea of Basalt. | Server, starts with and without it by turns: 262 → 288 tokens a second on four cards (+9.4 %, 44 of 48 questions faster), 170 → 179 on two (+5.2 %, 22 of 24), and +5.7 % on one (20 of 24); on four 3.0 words a round instead of 2.6 | `onecat-models/src/draft_tree.rs`, `muse_glimmer/tree.rs`, `attention/gqa_round.cu`, `attention/kv_rows_keep.cu` |
| `SURE` | How many of the seven drafts are checked follows from how sure the drafter was of them. | Server: +4 % greedy behind 30,000 tokens, +2 to 2.6 % at temperature 1 | `muse_glimmer/sure.rs` |
| `SAMPLED` | At a temperature above 0 the engine multiplied by the vocabulary twice a round and drew the words after the drafter's work. Now it uses the scores of the check, and draws and sends the words before the drafter begins. The words for a seed are the same. | Server: +3.2 to 3.7 % at temperature 1 | `muse_glimmer/dflash2.rs`, `onecat-engine` |
| `COPY`, `WIDECOPY` | When the chat holds the words just written already, what followed them there becomes the drafts, up to 15 instead of 7. | Server: quoting from close by × 1.17, from far back × 2.4; with 15 words another × 1.22 to 1.25. Essays level | `onecat-engine/src/scheduler/chat_copy.rs` |

## Reading

| Switch `ONECAT_MG_` | What it does | Measured | Where |
|---|---|---|---|
| `RELAY` | Two boards of four cards. The second one takes a run of the layers of every pass of a long prompt and hands its results and its part of the history back; the first one writes. From about 2,000 new tokens on. | See the [README](../README.md#reading-a-new-prompt) | `onecat-engine/src/engine/relay.rs`, `muse_glimmer/relay.rs` |
| `GLOBAL` | Attention of the 13 layers that see the whole chat: key tiles in eight fixed groups, pages looked up ahead. | Layer behind 100,000 keys -8.8 %. Server: 84,000 tokens -1.4 %, below 30,000 level | `attention/paged_attn_prefill_d128_global.cuh` |
| `DFROWS` | Every card prepares its own quarter of the drafter's rows. | Server: first word 1 to 4 % sooner | `blocks/dflash2/own_rows.rs` |
| `LASTKV` | A pass that nobody takes a word from ends with the keys and values of the last layer. The rest of that layer was worked out and thrown away. After [Basalt](https://github.com/jesdga95/basalt). | Server, the same texts read again: 8,000 tokens -1.3 % on one, two and four cards; 30,000 tokens -1.6, -1.7 and -1.4 %; 120,000 tokens on four -2.6 % | `muse_glimmer/layers.rs`, `muse_glimmer/parts.rs` |
| `DFSKIP` | The drafter looks back 2,048 tokens. It gets only the rows that it will still see from the places where writing may begin. The end of each pass counts as one, since another chat with the same beginning may join there. After [Silex](https://github.com/rafaelkupper/silex) and Basalt. | Server, the same way, on top of `LASTKV`: 8,000 tokens -0.3 % on one card and on two, 30,000 tokens -0.4 and -0.6 %, shorter in all 15 pairs. Not shown on four and on eight, off there | `blocks/dflash2/own_rows.rs`, `onecat-engine/src/scheduler/tail_snapshot.rs` |
| `--prefill-chunk 8192` (a flag) | Passes of 8,192 tokens instead of 4,096. Not on by default and not in our measurements: it costs 15 % of the room for chats, and other chats wait twice as long for each pass. | Server: +3.3 to 4.5 % | |

## On one and two cards

Most of what makes four cards fast lies around the exchange between them. This is what pays with fewer. `SURE`, `TREE`, `SAMPLED`, `COPY` and `WIDECOPY` work on any number, `DFROWS` on two and four. `MANYDRAFT` did not show a gain on two cards in the settings used here and is off there, as is `SEVERAL`.

With one chat, a round of eight rows on two cards is 6.0 % shorter with the first four rows of this table together.

| Cards | Switch `ONECAT_MG_` | What it does there | Measured |
|---|---|---|---|
| Two | `AHEADG` | A card's half is twice a quarter: the same blocks take a second pass over the other tiles. | Server: round -235 µs |
| Two | `ATTN1`, `COMPACT`, `LONGKV` | A card has sixteen query heads over one key-value head. Two groups of eight share the reads of the history. | Server: round -111 µs; attention of a global layer behind 100,000 tokens 429 → 361 µs |
| Two | `HEAD`, `MANYHEAD` | A card ranks two of the table's four parts and joins both lists before the exchange. | Server: round -2.3 % with one chat, -2.4 % with two; 0.3 ms with four, 0.2 ms with eight |
| Two | `DRAFTER` | Halves instead of quarters. | Server: round -277 µs |
| Two | `BEST` | The best word of a card's half is found with its number in one pass, and the cards swap one packed pair instead of two lists. | Server: greedy round -18 µs (-0.1 %), 667 pairs |
| One | `ATTN1`, `COMPACT`, `LONGKV` | A card has all 32 query heads over two key-value heads. Four groups of eight, two for each, share the reads and the grid. | Server: round -2.1 % behind 30,000 tokens (33.07 → 32.38 ms), -0.5 % behind 2,000 |
| One | `SCRATCH` | The drafter and the attention work in buffers of the feed-forward that hold nothing at that moment, and share one table of angles with the model. | Room for chats: 37,488 tokens more (four chats, pictures on) |
| One | `ONENORM` | Both norms and the sum between them in one pass, with the numbers kept in registers. The same bits. | Server: round -1.2 % (29.90 → 29.54 ms) |
| One | `ONECAT_GLIMMER_PREFIX_SLOTS=2`, 1CatRT's own setting | The state of a chat is kept in two places on the card instead of the one that the engine's memory plan leaves; more go to the computer's memory. | With one place every next question read its whole chat again, with two only what is new. 9,056 tokens of room |

## Always on

| What | From | Here |
|---|---|---|
| A long prompt pass runs in two parts: one computes while the copy engines carry the rows of the other. | [#2204](https://github.com/1CatAI/1CatRT/pull/2204), Jozkah | From 1,025 rows on |
| The drafter picks its words without the scale of the vocabulary's scores. | [#2294](https://github.com/1CatAI/1CatRT/pull/2294), Jozkah | |
| One release instead of a fence by every thread when a step begins. | [#2327](https://github.com/1CatAI/1CatRT/pull/2327), Jozkah | |
| A round of 25 to 63 chats runs a program recorded for 28, 40, 48 or 56 where that is nearer than 32 or 64. | [#2329](https://github.com/1CatAI/1CatRT/pull/2329), Jozkah | Only with `--max-concurrency` above 24; not in our measurements |
| A long message is cut into tokens on several threads. | [#2335](https://github.com/1CatAI/1CatRT/pull/2335), Jozkah | 150,000 tokens in one message: 0.05 s instead of 0.27 |
| When every place for a saved chat is taken, one is emptied a step before it is needed, beside a pass, and no pass waits for the copy. | [#2334](https://github.com/1CatAI/1CatRT/pull/2334), Jozkah | Four cards after 100 chats, the next question of one more: first word after 0.17 s instead of 0.22 |
| After `/v1/sleep` and `/v1/wake` the cards ask again where their neighbours keep their buffers. Before, a server could stand still after a later wake. | [#2363](https://github.com/1CatAI/1CatRT/pull/2363), Jozkah | Two cards, three sleeps one after another: without it no answer came after the third, with it all were right |
| When the end of a chat is edited, reading starts from a place shortly before it. | [#2260](https://github.com/1CatAI/1CatRT/pull/2260), skygunner | |
| More chats come back at once than the card has places for saved chats: the later ones wait one step for a place. Before, they were read again from the first word. | ours | One card, four chats: first word after 0.35 s instead of 5.1 s, together 230 tokens a second instead of 177 |
| Every place is held at the moment when a question is planned: its state gets one when the pass is done. Before, it was never saved. | ours | One card, fifth question of a chat: 405 tokens read instead of 1,573 |

## Built, measured and left off

| What | Why it is off |
|---|---|
| The down projection with its exchange in another shape, 19 versions | None beat 1Cat's loop |
| The attention's output multiply reading its weights while the attention runs, 4 versions | Level. What it taught went into `COMPACT` and `LONGKV` |
| The down projection and the attention's output multiply for two to four chats in one launch | 0.7 to 1 % slower a round, in every lap |
| A down projection of its own for one card | Level |
| The gate-and-up multiply for two to four chats in one launch | 12 % slower with two, level with four |
| `MANYDRAFT` for three to eight chats | Four chats shorter by less than the spread, eight level; on two cards up to 0.9 ms longer |
| The 2,048-token windows of two chats in one launch | A round of equal lengths -1.1 %, real chats at temperature 1 level |
| `GLOBAL` for the 32 query heads of one card | Its largest error against an FP64 sum was 1.9 times the old one's. Not timed |
| Another multiply for prompts: all 68 forms in cuBLAS on this model's four shapes, and NVIDIA's CUTLASS in two tiles and five orders | None of the 68 beats today's form; CUTLASS lies between 2.3 % slower and 4 % faster, the large ones level. The power limit sets the pace |
| Another price for a further draft in greedy rounds | Under 1 %. `SURE` instead |
| `SURE` for two to sixteen chats in one round | Two chats at temperature 1: 7.6 % slower, in every pair. Greedy, four to sixteen chats: 1 to 5 % faster |
| Seeds and limits of a sampled round sent beside the layers | Level (× 1.000) |
