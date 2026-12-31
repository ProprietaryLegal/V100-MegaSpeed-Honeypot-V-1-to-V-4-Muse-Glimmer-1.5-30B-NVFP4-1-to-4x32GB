# Changes

## December 31, 2026: this build runs on our own engine

- The README leads with the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) and its figures of December 30. The package on 1CatRT stays below, unchanged.

## December 30, 2026: one, two and four cards

- This build is for one, two and four cards now and is called **V100 Megaspeed Honeypot V-1 to V-4**. Eight cards are taken out of the pages, the settings and the scripts. The engine's source is the same.

## December 29, 2026: a download that came out wrong

- `scripts/model.sh` says what to do when a file does not match its checksum: delete it and run the script again. Before, it stopped at the same file every time without a word about the way out. `tools/test_model.py` tests it.

## December 29, 2026: several chats on code

- The README has the speed of 1 to 16 chats that all write code on eight cards. The head picture shows the speeds on code. The build is the same.
- `tools/bench.py run --chat-kinds code` measures it; `--chat-temperature 0` for temperature 0.

## December 28, 2026, the name

This build is now the **V100 Megaspeed Honeypot V-1 to V-8**; the number is the number of cards. GitHub leads old links and old clones to the new address. The code and the settings are the same.

## December 28, 2026, first release

- 1CatRT at `dda0dd0ef4` with our kernels for Muse Glimmer 1.5 on one, two and four V100s, and for two boards that read together. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- Scripts to check the machine, build, fetch the model, start, stop, test and measure.
