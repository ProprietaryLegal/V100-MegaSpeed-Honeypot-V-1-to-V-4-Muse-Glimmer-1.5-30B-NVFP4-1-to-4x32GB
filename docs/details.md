# V-1 to V-4 in detail: Muse Glimmer 1.5 30B on one, two or four V100s

[Back to the front page](../README.md) · [Then and now](#then-and-now) · [Run it](#run-it) · [Speed](#speed) · [Which weights](#which-weights) · [Limits](#limits) · [Before our engine](#before-our-engine)

The number in the name is the number of cards. Until December 28, 2026 its name had no number. Old links lead here.

Since December 31, 2026 it runs on our own engine, the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): one program in Rust with CUDA kernels for the V100, and no Python while it serves. It reads text and pictures, calls tools, gives structured output, and answers over the OpenAI and Anthropic protocols. The weights are [our own 4 bits](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4), rounded from Meta's 16-bit original, with Meta's drafter.

## Then and now

Then is this page as it stood on December 28, 2026, at the hour of our last Reddit post: Meta's own 4 bits, 200 W a card, memory at 1,053 MHz. Now is our own engine with our own 4 bits, December 30, 2026: 185 W a card, memory at 877 MHz on one card and 1,053 MHz on two and four. The same cards and the same questions. Tokens a second, then → now:

| | One card | Two cards | Four cards |
|---|---:|---:|---:|
| Writes code | 116 → 123 | 211 → 238 | 380 → 399 |
| Prose | 83 → 96 | 152 → 184 | 267 → 310 |
| Legal text | 98 → 117 | 178 → 224 | 339 → 374 |
| Four chats of 4,000, temperature 1, together | 230 → 320 | 404 → 579 | 671 → 982 |
| Reads a prompt of about 1,000 tokens | 1,208 → 1,442 | 2,248 → 2,650 | 3,995 → 5,063 |
| 8,000 | 1,352 → 1,342 | 2,630 → 2,480 | 4,883 → 4,874 |
| 30,000 | 1,292 → 1,273 | 2,480 → 2,349 | 4,602 → 4,612 |
| First word of a next turn, about 900 new tokens | 1.01 → 0.93 s | 0.53 → 0.51 s | 0.31 → 0.26 s |
| Room for chats, tokens | 87,888 → 558,912 | 1,050,560 → 2,398,016 | 1,690,384 → 2,807,680 |

Long prompts are read no faster than then, at less power: level on four cards, 1 % slower on one, 6 % on two. With Meta's 4 bits our engine writes code at 126, 241 and 425 and four chats together at 313, 569 and 929 ([both side by side](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/muse/README.md#http-measurements)).

## Run it

`run.sh` fetches the engine in the version that the file [ENGINE](../ENGINE) names and starts its [`scripts/muse.sh`](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/muse.sh). That script builds the engine, fetches the weights (19 GB), checks every file, packs them for your cards and starts the server on 127.0.0.1:8000.

- **Settings** go in front of the line: `WEIGHTS=exact` or `maker` ([below](#which-weights)), `PICTURES=1` to read pictures, `CARDS_EACH=1` to give each card the whole model, `PORT`, `HONEYPOT_HOME` for the weights and packs, `CUDA` for the toolkit, `OPTIONS` for anything else the server takes. [Files and settings](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/muse/README.md).
- **It needs** Linux on x86-64, V100 cards with 32 GB, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13, Rust with `rustup`, 24 GB of free memory and 45 to 60 GB of disk (80 to 102 GB for the BF16-INT8 weights below). [Everything it needs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it).
- **To update:** stop the server, `git pull`, and the same line again.

## Speed

| Cards | Reads 1K | 8K | 30K | Writes code | Prose | Legal text | Four chats | Next turn | Room for chats |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 1,442 | 1,342 | 1,273 | **123** | 96 | 117 | 320 | 0.93 s | 558,912 |
| **2** | 2,650 | 2,480 | 2,349 | **238** | 184 | 224 | 579 | 0.51 s | 2,398,016 |
| **4** | 5,063 | 4,874 | 4,612 | **399** | 310 | 374 | 982 | 0.26 s | 2,807,680 |

Tokens a second, over HTTP, December 30, 2026; each speed and time is the median of two runs. V100-SXM2 32 GB, 185 W a card, memory at 877 MHz on one card and 1,053 MHz on two and four. Writing: one chat of about 1,000 tokens at temperature 0 and low reasoning effort. Four chats: about 4,000 tokens in each, temperature 1, their speeds added up. Next turn: about 900 new tokens after 30,000. Room: tokens of all chats together, with pictures on. [How it was measured, and the same with Meta's weights](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/muse/README.md#http-measurements).

## Which weights

| Weights | Cards | Same next word as Meta's 16-bit original | Start it with |
|---|---|---:|---|
| [Our NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4), the default | 1, 2, 4 | 95.48 % | `./run.sh 0` |
| [Our BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8), the closest | 2, 4 | 99.5 % | `WEIGHTS=exact ./run.sh 0 1` |
| [Meta's NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | 1, 2, 4 | 94.35 % | `WEIGHTS=maker ./run.sh 0` |

BF16-INT8 on two cards reads 8,000 tokens at 2,181 tokens a second and writes code at 152; on four cards held to 16 GB each, 3,618 and 259. Both with 200 W a card and memory at 1,053 MHz, December 30, 2026. On 4,750 public test questions it got 92.1 % right, Meta's original 92.3 %.

## Limits

- One machine. Cards with 16 GB themselves are not tried.
- Two or four cards that share the model need NVLink between them. Without it, `CARDS_EACH=1` gives each card the whole model (not with BF16-INT8, which needs two).
- No login unless you set one, and no TLS. It listens on this machine only, unless you change that.

## Before our engine

The package of December 28, 2026 ran Meta's own 4 bits on another server with our kernels. It left the main branch on January 1, 2027. Its last state, with its source, scripts and measurements, is [here](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/tree/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84), under [its own licence](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/LICENSE). Two of its figures have no newer ones beside them yet: 8 and 16 chats at once wrote 990 and 1,266 tokens a second together on four cards, and four cards read a prompt of 120,000 tokens at 3,952.

[All its measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/tree/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84#measurements) · [what we changed and what it gained](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/docs/kernels.md) · [how it runs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/RUNNING.md) · [whose work is in it](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84/CREDITS.md)
