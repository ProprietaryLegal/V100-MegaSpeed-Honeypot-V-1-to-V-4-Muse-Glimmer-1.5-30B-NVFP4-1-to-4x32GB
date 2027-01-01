# V100 Megaspeed Honeypot V-1 to V-4: Muse Glimmer 1.5 30B

![V100 Megaspeed Honeypot V-1 to V-4, Muse Glimmer 1.5 on one, two or four V100s: four cards read a 30K prompt at 4,612 tokens a second, write 399 on code in one chat, have room for 2.8 million tokens of chats, and a next turn begins after 0.26 seconds](docs/img/banner.png)

**Meta's 30B model on one, two or four Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

It runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) in Rust and CUDA, in [our own 4 bits](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4), rounded from Meta's 16-bit original, with Meta's drafter. It reads text and pictures, calls tools, gives structured output, and speaks the OpenAI and Anthropic APIs.

<picture>
  <source media="(max-width: 600px)" srcset="docs/img/then-now-narrow.png">
  <img alt="Then and now, Muse Glimmer 1.5 on one, two and four V100s. On December 28, 2026, the day of our last Reddit post: writing code 116, 211 and 380 tokens a second in one chat, four chats together 230, 404 and 671, room for 88,000, 1,051,000 and 1,690,000 tokens of chats. Now: code 123, 238 and 399, four chats 320, 579 and 982, room for 559,000, 2,398,000 and 2,808,000" src="docs/img/then-now.png" width="100%">
</picture>

## Run it

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB muse-v100
cd muse-v100
./run.sh 0            # one card, as nvidia-smi numbers it
./run.sh 0 1          # or two, linked by NVLink
./run.sh 0 1 2 3      # or four, linked by NVLink
```

Choose one of the three. `run.sh` fetches and builds the engine, downloads the weights (19 GB), checks every file, packs them for your cards and serves on 127.0.0.1:8000. Put `PICTURES=1` in front to read pictures, or `WEIGHTS=exact` for our [BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8), the closest to Meta's original, on two or four cards.

You need V100s with 32 GB, 24 GB of free memory, 45 to 60 GB of disk, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. [Settings and updates](docs/details.md#run-it).

## Speed

| Cards | Reads 8K | Writes code | Writes prose | Four chats | Next turn | Room for chats |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,342 | 123 | 96 | 320 | 0.93 s | 558,912 |
| 2 | 2,480 | 238 | 184 | 579 | 0.51 s | 2,398,016 |
| 4 | 4,874 | 399 | 310 | 982 | 0.26 s | 2,807,680 |

Tokens a second, 185 W a card, December 30, 2026. [Every figure, and how it was measured](docs/details.md#speed). Our 4 bits pick the same next word as Meta's original 95.5 times in 100, BF16-INT8 99.5 times. [Which weights](docs/details.md#which-weights).

## Good to know

- Measured on one machine. Cards with 16 GB themselves are not tried.
- Without NVLink between the cards, `CARDS_EACH=1` gives each card the whole model.
- No login unless you set one, and no TLS.

## More

[Details](docs/details.md) · [Changes](CHANGELOG.md) · [Files and settings](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/muse/README.md) · [Asking it over HTTP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/http.md)

<a id="measurements"></a><a id="run-the-package"></a>The package of December 28, from before our engine: [its last state](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/tree/f1bd3c2de1f441d409a14abe4afb03ed0eef8d84).

## Credits and licence

[Apache License 2.0](LICENSE). The model and the drafter are [Meta's](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), under the same licence and [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md); they are not part of this repository. Whose work is in the engine: [its credits](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#credits). Thanks to 1CatAI, on whose server this build began, to [Jozkah](https://github.com/Jozkah) and [vincent](https://github.com/skygunner), and to [Basalt](https://github.com/jesdga95/basalt), [Silex](https://github.com/rafaelkupper/silex) and [NInfer-all](https://github.com/iamwavecut/ninfer-all) for ideas.
