# What is left to do

Sizes are estimates from parts measured alone, for a round of one chat on four cards (about 9 ms) or a pass of 4,096 prompt tokens (about 850 ms), unless a line says otherwise.

## Writing

- **The best words and the draw of a sampled round over the whole card.** Today the best 64 of a row are found on 8 of 80 multiprocessors, and one thread draws. 80 to 100 µs a round. `core/kernels/spec_decode/`.
- **Three boards check eight drafts each of one chat.** Two to three times as fast on copied text, 10 to 17 % otherwise. Large.
- **What a further draft costs on one and on two cards.** The engine decides how many drafts it checks with prices measured on four. A further row costs more on one card. 1 to 3 % there.
- **A tree of drafts for several chats at once.** Today a chat has one only while it writes alone.
- **The small table of the drafter on one card.** One card still ranks all 202,048 words at full width. About 0.7 ms of a round of 29.5 ms, for 185 MB less room for chats.
- **Attention for several chats in one launch.** 3.6 ms of a round of four chats behind 30,000 tokens. Two windows of equal length gave 0.15 ms; four or eight chats, uneven lengths and the 13 global layers are open.

## Reading

- **The feed-forward cut by rows instead of columns.** One exchange a layer fewer, 30 to 60 ms a pass, for 8.7 GB more on every card.
- **Short passes of 300 to 1,000 new tokens.** They leave waves of blocks partly empty; not sized.
- **Eight cards as one server for several chats that read at once.** Today one prompt at a time goes over both boards.

## Server

- **A server over two boards cannot sleep** (`/v1/sleep`), and says so.
- **1CatRT's newest main.** We stand on `dda0dd0ef4`.
- **One card with the pictures' part does not wake up again** (`/v1/wake` refuses and says so). What the server loaded in the meantime stays on the card, so the room that it promised at its start no longer fits: 78,288 tokens of 87,888. Start it anew instead, about 7 seconds. Two and four cards wake up.
- **A process that did not end.** Once, after it had finished its answers and freed the cards, a stopped server stood in NVIDIA's library (`cuDevicePrimaryCtxRelease`) with one processor busy. We have not found the cause. `scripts/stop.sh` says what to do.
