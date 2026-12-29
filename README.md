# V100 Megaspeed Honeypot V-1 to V-8: Muse Glimmer 1.5 30B

![V100 Megaspeed Honeypot V-1 to V-8, Muse Glimmer 1.5 on one to eight V100s: eight cards read a 30K prompt at 7,956 tokens a second, four write 380 on code in one chat, eight write 2,113 on code in 16, and a next turn begins after 0.27 seconds](docs/img/banner.png)

**Meta's 30B model on one, two, four or eight Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

The number is the number of cards. Until December 28, 2026 its name had no number. Old links lead here.

**Since December 29, 2026 this model also runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), on one, two or four cards.** For those, start there; for eight cards, stay here. This page is the build on 1CatRT.

**Four cards write one chat at 240 to 460 tokens a second, 16 chats together at 1,270, and read a prompt at up to 4,900.** One card is enough to run it.

| Cards | One chat writes, tokens a second | Several chats together | Reads a prompt of 30,000 tokens, tokens a second | Room for chats, tokens |
|---|---:|---:|---:|---:|
| **One** | **106** | **230** in 4 chats | **1,292** | 87,888 |
| **Two** | **196** | **801** in 16 chats | **2,480** | 1,050,560 |
| **Four** | **329** | **1,266** in 16 chats | **4,602** | 1,690,384 |
| **Eight** (two boards) | **329** | **1,993** in 16 chats | **7,956** | 1,653,344 |

One chat: the mean of prose, law, code and reasoning in a chat of about 1,000 tokens at temperature 1, the model's own setting. The picture above shows code at temperature 0.

This is Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) in Meta's own NVFP4 weights with Meta's drafter, served by [1CatRT](https://github.com/1CatAI/1CatRT) with 24 switches on top, all but one of them ours. It reads text and pictures and calls tools.

[Run it](RUNNING.md) · [What we changed and what it gained](docs/kernels.md) · [Compared with 1CatRT](#compared-with-1catrt) · [What is left to do](ROADMAP.md) · [Credits](CREDITS.md)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/writing-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/writing-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/writing-dark.svg">
  <img alt="Tokens a second in one chat by kind of text and length of the chat, on one, two and four cards" src="docs/img/writing-light.svg">
</picture>

## Run it

You need Linux on x86-64, one, two, four or eight Tesla V100 with 32 GB (NVLink between those of a board), 24 GB of free memory, 45 GB of disk, NVIDIA driver 525 to 580, the CUDA 12.8 toolkit, CMake, Ninja, g++ and Rust.

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-8-Muse-Glimmer-1.5-30B-NVFP4-1-to-8x32GB.git honeypot
cd honeypot
scripts/install.sh                                # four cards: 0,1,2,3
CUDA_VISIBLE_DEVICES=0,1 scripts/install.sh       # or two, or one: name them
```

It checks the cards, builds the engine, fetches the model (19 GB), starts the server and asks it four questions. Then:

```bash
curl http://127.0.0.1:18052/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

[RUNNING.md](RUNNING.md) has the single steps, eight cards, several servers beside each other, and what to do when something fails.

## What makes it faster

- **A layer reads its weights while the neighbours' results are still on their way.** An exchange and the multiply behind it are one program.
- **The drafter is cut by columns over the cards**, and it ranks 202,048 words with a small table that is made from the model's own head.
- **The drafts of a chat are a tree, not a chain.** Where the drafter was unsure, its second choice is checked in the same round. How many drafts are checked follows from how sure it was.
- **Rounds with a temperature multiply by the vocabulary once instead of twice**, and draw their words before the drafter begins.
- **Text that stands in the chat already is copied as drafts**, up to 15 words a round. The model checks every one.
- **On four cards, when two chats write at once, a weight is decoded once for both**, and each still gets the numbers that it would get alone.
- **Eight cards read one long prompt together**: the second board takes a part of the layers and hands its results back.

[docs/kernels.md](docs/kernels.md) has all of them with their gains, and the ones that did not work.

## Measurements

One machine, December 28, 2026, no other program on the cards. V100-SXM2-32GB, power limit 200 W a card (185 W on the second board), memory clock 1,053 MHz. A V100-SXM2 comes with a limit of 300 W. Every figure is the mean of two runs, and all of them are in [docs/results](docs/results). The prompts are source files of Python's standard library; none was read twice. `scripts/bench.sh` repeats it.

### Writing in one chat

Answers of 500 tokens at `"reasoning_effort": "low"`. How many drafts are kept depends on the text. With its default, `xhigh`, the model first copies the text before the question into its thoughts, and copied words come out several times as fast; that is the next table, not this one.

<details><summary>The figures</summary>

| Text | Chat, tokens | Temperature | One card | Two cards | Four cards |
|---|---|---:|---:|---:|---:|
| Prose | 1,176 | 1 | **81** | **144** | **246** |
|  |  | 0 | **83** | **152** | **267** |
|  | 30,080 | 1 | **76** | **130** | **238** |
|  |  | 0 | **80** | **140** | **250** |
| Law | 1,172 | 1 | **94** | **172** | **282** |
|  |  | 0 | **98** | **178** | **339** |
|  | 30,126 | 1 | **85** | **151** | **263** |
|  |  | 0 | **96** | **164** | **308** |
| Code | 1,178 | 1 | **111** | **204** | **325** |
|  |  | 0 | **116** | **211** | **380** |
|  | 30,102 | 1 | **98** | **176** | **357** |
|  |  | 0 | **116** | **197** | **356** |
| Reasoning | 1,228 | 1 | **137** | **263** | **463** |
|  |  | 0 | **148** | **258** | **448** |
|  | 30,114 | 1 | **138** | **242** | **422** |
|  |  | 0 | **135** | **247** | **452** |
| Mean of all |  | 1 | **102** | **185** | **324** |
|  |  | 0 | **109** | **193** | **350** |

</details>

### Repeating a passage of the chat

Tokens a second while the answer holds a passage of the chat, word for word.

| Passage back, tokens | One card | Two cards | Four cards |
|---|---:|---:|---:|
| 1,398 | **282** | **572** | **933** |
| 30,290 | **305** | **558** | **930** |

### Several chats

Each has 4,000 tokens before it writes. They write prose, law, code and reasoning by turns, so a single chat is prose. Temperature 1, the model's own setting. Eight cards are two servers of four here.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/chats-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/chats-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chats-dark.svg">
  <img alt="Tokens a second of 1 to 16 chats at once on one, two, four and eight cards: all together, and each" src="docs/img/chats-light.svg">
</picture>

<details><summary>The figures, and other ways to share the cards</summary>

| Tokens a second together, with so many chats | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| One card | **77** | **128** | **230** |  |  |
| Two cards | **132** | **226** | **404** | **621** | **801** |
| Four cards, one server | **243** | **402** | **671** | **990** | **1,266** |
| Four cards, two servers of two | **136** | **296** | **538** | **804** | **1,226** |
| Eight cards, two servers of four | **246** | **520** | **920** | **1,324** | **1,993** |
| Eight cards, four servers of two | **141** | **300** | **758** | **1,116** | **1,654** |

</details>

When all of them write code, on eight cards as two servers of four (December 29, 2026):

| Tokens a second together, with so many chats | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Temperature 0 | 385 | 729 | 955 | 1,473 | **2,113** |
| Temperature 1 | 338 | 669 | 944 | 1,331 | **2,117** |

### Reading a new prompt

Eight cards are one server here.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/reading-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/reading-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-dark.svg">
  <img alt="Tokens a second reading a new prompt on one, two, four and eight cards" src="docs/img/reading-light.svg">
</picture>

<details><summary>The figures</summary>

| Prompt, tokens | One card | Two cards | Four cards | Eight cards | First word, four | First word, eight |
|---|---:|---:|---:|---:|---:|---:|
| 1,157 | **1,208** | **2,248** | **3,995** | **4,302** | 0.29 s | 0.28 s |
| 8,136 | **1,352** | **2,630** | **4,883** | **6,612** | 1.67 s | 1.23 s |
| 29,952 | **1,292** | **2,480** | **4,602** | **7,956** | 6.52 s | 3.77 s |
| 49,959 | **1,233** |  |  |  |  |  |
| 119,846 | too long | **2,070** | **3,952** | **7,205** | 30.3 s | 16.6 s |

</details>

### The next turn of a chat

| Cards | New tokens | In a chat of | First word after |
|---|---:|---:|---:|
| One | 976 | 31,054 | **1.01 s** |
| Two | 978 | 31,068 | **0.53 s** |
| Four | 978 | 31,068 | **0.31 s** |
| Eight | 978 | 31,026 | **0.27 s** |

## Limits

- One machine, two days. We have not run it on other V100 boards.
- As in 1CatRT, the history of a chat and the activations are FP16. The weights are Meta's 4 bits, unchanged.
- We did not test the model's answers for quality. Meta's figures are on [its page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4).
- No login unless you start it with `--api-key`, and no TLS. It listens on this machine only.
- One card has room for 87,888 tokens of chat in all and is set to four chats at once. Eight do not fit beside the pictures' part of the model; without it they do (`ONECAT_VISION=0`, [RUNNING.md](RUNNING.md#settings)).
- Eight cards as one server read faster but do not write faster than four.

## Compared with 1CatRT

[1CatRT](https://github.com/1CatAI/1CatRT) v2.1.0, unchanged, answered the same questions on the same cards on the same day. **Both ran at the same power limit, 200 W a card.** (The files in docs/results hold one power reading a second; in a run of a second or two a single one can lie above the limit.)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/compare-writing-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/compare-writing-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-writing-dark.svg">
  <img alt="Tokens a second in one chat by kind of text, this build and 1CatRT v2.1.0 on the same one, two and four cards at the same power limit" src="docs/img/compare-writing-light.svg">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/compare-chats-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/compare-chats-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-chats-dark.svg">
  <img alt="Tokens a second of 1 to 16 chats together, this build and 1CatRT v2.1.0 on the same one, two and four cards at the same power limit" src="docs/img/compare-chats-light.svg">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/compare-quoting-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/compare-quoting-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-quoting-dark.svg">
  <img alt="Tokens a second while a passage of the chat is repeated, this build and 1CatRT v2.1.0 on the same one, two and four cards at the same power limit" src="docs/img/compare-quoting-light.svg">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/compare-reading-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/compare-reading-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-reading-dark.svg">
  <img alt="Tokens a second reading a new prompt, this build and 1CatRT v2.1.0 on the same one, two and four cards at the same power limit" src="docs/img/compare-reading-light.svg">
</picture>

On one card the release does not start with the part that reads pictures, so its figures there are without that part; ours have it.

<details><summary>The figures</summary>

| Tokens a second | One card | 1CatRT | Two cards | 1CatRT | Four cards | 1CatRT |
|---|---:|---:|---:|---:|---:|---:|
| Power limit of a card, W | 200 | 200 | 200 | 200 | 200 | 200 |
| One chat of 1,000 tokens writes | **106** | 80 | **196** | 136 | **329** | 233 |
| One chat of 30,000 tokens writes | **99** | 73 | **175** | 125 | **320** | 208 |
| 2 chats together | **128** | 111 | **226** | 186 | **402** | 314 |
| 4 chats together | **230** | 198 | **404** | 342 | **671** | 542 |
| 8 chats together |  |  | **621** | 534 | **990** | 829 |
| 16 chats together |  |  | **801** | 745 | **1,266** | 1,124 |
| Repeats a passage from 1,000 tokens back | **282** | 233 | **572** | 400 | **933** | 677 |
| Repeats a passage from 30,000 tokens back | **305** | 142 | **558** | 246 | **930** | 397 |
| Reads a prompt of 1,000 tokens | **1,208** | 1,176 | **2,248** | 2,244 | **3,995** | 3,715 |
| Reads a prompt of 8,000 tokens | **1,352** | 1,322 | **2,630** | 2,500 | **4,883** | 4,486 |
| Reads a prompt of 30,000 tokens | **1,292** | 1,251 | **2,480** | 2,356 | **4,602** | 4,259 |
| Reads a prompt of 50,000 tokens | **1,233** | 1,192 |  |  |  |  |
| Reads a prompt of 120,000 tokens |  |  | **2,070** | 1,948 | **3,952** | 3,596 |
| First word of the next turn, seconds | **1.01** | 1.05 | **0.53** | 0.56 | **0.31** | 0.34 |

| Text | Chat, tokens | Temperature | One card | 1CatRT | Two cards | 1CatRT | Four cards | 1CatRT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 1,176 | 1 | **81** | 60 | **144** | 103 | **246** | 169 |
|  |  | 0 | **83** | 64 | **152** | 109 | **267** | 177 |
|  | 30,080 | 1 | **76** | 54 | **130** | 97 | **238** | 153 |
|  |  | 0 | **80** | 59 | **140** | 106 | **250** | 173 |
| Law | 1,172 | 1 | **94** | 66 | **172** | 118 | **282** | 198 |
|  |  | 0 | **98** | 72 | **178** | 125 | **339** | 210 |
|  | 30,126 | 1 | **85** | 64 | **151** | 108 | **263** | 178 |
|  |  | 0 | **96** | 67 | **164** | 129 | **308** | 200 |
| Code | 1,178 | 1 | **111** | 79 | **204** | 128 | **325** | 238 |
|  |  | 0 | **116** | 89 | **211** | 152 | **380** | 252 |
|  | 30,102 | 1 | **98** | 75 | **176** | 130 | **357** | 217 |
|  |  | 0 | **116** | 81 | **197** | 141 | **356** | 237 |
| Reasoning | 1,228 | 1 | **137** | 115 | **263** | 194 | **463** | 330 |
|  |  | 0 | **148** | 125 | **258** | 208 | **448** | 352 |
|  | 30,114 | 1 | **138** | 99 | **242** | 167 | **422** | 286 |
|  |  | 0 | **135** | 101 | **247** | 174 | **452** | 308 |
| Mean of all |  | 1 | **102** | 77 | **185** | 130 | **324** | 221 |
|  |  | 0 | **109** | 82 | **193** | 143 | **350** | 239 |

</details>

### The figures that 1Cat publishes

| Tokens a second | This build | 1CatRT v2.1.0, same cards | 1CatRT v2.1.0, [1Cat's figures](https://1catai.com/results/2.1.0/) | 1CatRT v2.1.0, [a contributor's](https://github.com/1CatAI/1CatRT/issues/2177) |
|---|---:|---:|---:|---:|
| **Four cards** |  |  |  |  |
| Power limit of a card | 200 W | 200 W | not stated | not stated |
| Memory of a chat | FP16 | FP16 | INT8 | INT8 |
| Reads a prompt of 8,000 tokens | **4,883** | 4,486 | 5,580 | 5,554 (24,000 tokens) |
| One chat writes | **329** | 233 | 530 | 209 |
| 4 chats together | **671** | 542 | 1,222 | 603 |
| 8 chats together | **990** | 829 | 1,355 | 936 |
| 16 chats together | **1,266** | 1,124 | 2,031 | 1,383 |
| **Two cards** |  |  |  |  |
| Power limit of a card | 200 W | 200 W | not stated |  |
| Memory of a chat | FP16 | FP16 | INT8 |  |
| Reads a prompt of 8,000 tokens | **2,630** | 2,500 | 2,910 |  |
| One chat writes | **196** | 136 | 289 |  |
| 4 chats together | **404** | 342 | 730 |  |
| 8 chats together | **621** | 534 | 786 |  |

The last two columns are not ours, and neither page says what the cards were allowed to draw. They keep the history of a chat in 8 bits, we in 16, and they wrote other texts, which decides how many drafts are kept. The fair comparison is the one above; these show what the release does elsewhere. For one card and for eight we found no published figure of 1CatRT. Every number is in [docs/results/published.json](docs/results/published.json) with its source.

### The same answers

Our kernels add in another order in some places, so the last digits of a score can differ. We gave both servers 120 texts of 60 to 10,000 tokens on one, two and four cards. The next word was the same in all 360. The 64 words after it were the same in 120 of 120 on one card, 120 on two and 117 on four. 1CatRT against itself on another number of cards gives 119 or 120. `tools/next_word.py` repeats it.

## License

1CatRT is under the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0), and so is this repository. Read Section 2 before you pass it on. The model and the drafter are Meta's, under the [Apache License 2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/LICENSE). See [NOTICE](NOTICE) and [CREDITS](CREDITS.md).
