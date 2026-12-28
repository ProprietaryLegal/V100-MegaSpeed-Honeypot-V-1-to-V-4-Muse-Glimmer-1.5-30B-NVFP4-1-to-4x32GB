# Run Muse Glimmer 1.5 30B on V100s

## What you need

- **One, two, four or eight Tesla V100 with 32 GB.** Two or four must reach each other over NVLink: `nvidia-smi topo -m` shows `NV1` or `NV2` between them. Eight are two such boards; between the boards PCIe is enough.
- Linux on x86-64 (we use Ubuntu 24.04), NVIDIA driver 525 to 580 (we use 580, the last branch for these cards), 24 GB of free memory.
- 45 GB of disk: 19 GB for the model and the drafter and as much for the weights packed for the cards. Each further number of cards (1, 2, 4) has a pack of its own, 20 GB more. Eight cards use the one for four.
- To build: the [CUDA toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive), CMake 3.20 or newer, Ninja, g++ (we use 13) with OpenMP, and Rust with `rustup` (it fetches version 1.95.0 by itself). Python 3.10 or newer for the checks and the speed test; the server does not need it.

## The steps

`scripts/install.sh` runs these. Go on with the one that failed.

| Step | What it does |
|---|---|
| `scripts/check.sh --hardware` | Looks at the cards, the links, the disk, the memory and the port. Changes nothing. |
| `scripts/build.sh` | Builds the kernels and the server. Four minutes on 32 processors. |
| `scripts/model.sh` | Fetches Meta's files at fixed revisions, checks each against `config/*.sha256`, packs them for your number of cards and makes the drafter's small table. Goes on where it stopped. |
| `scripts/start.sh` | Starts the server and waits until it answers, 7 to 20 seconds on our machine. |
| `scripts/check.sh` | Asks a sum, a tool call, the colours of a picture and a name hidden in front of a long text. |
| `scripts/status.sh`, `scripts/stop.sh` | Is it running; end it. |

## One, two, four or eight cards

The cards you name decide. Use the same setting for every step.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/start.sh                        # one card
CUDA_VISIBLE_DEVICES=0,1 scripts/start.sh                      # two cards of a board
scripts/start.sh                                               # four cards of a board: 0,1,2,3
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 scripts/start.sh          # two boards; the four named first write, all eight read long prompts
```

A new number of cards needs its pack once: run `scripts/model.sh` with the same setting before. Several servers beside each other each get their own cards and port:

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=18052 scripts/start.sh
CUDA_VISIBLE_DEVICES=2,3 PORT=18053 scripts/start.sh
```



## Settings

Set them in the shell, the same for every step.

| Name | Default | |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | the cards, by PCI order |
| `MUSE_HOME` | `~/.local/share/v100-muse` | model, packed weights, build, logs |
| `MODEL_DIR`, `DRAFTER_DIR`, `PACK_DIR`, `BUILD_DIR` | below it | to put them on other disks |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | the toolkit |
| `PORT` | `18052` | where it listens, on this machine only |
| `ONECAT_VISION` | on | `0` leaves out the pictures. One card then has room for 323,760 tokens of chat instead of 87,888 and can write eight chats at once (`--max-concurrency 8`) |

Words after `scripts/start.sh` go to the server. Useful ones: `--max-concurrency 8`, `--prefill-chunk 8192` (reads a long prompt 3.3 to 4.5 % faster on four cards; 15 % less room for chats, and other chats wait twice as long for each pass), `--default-greedy`, `--api-key WORD`. `~/.local/share/v100-muse/build/cargo/release/onecat serve --help` lists them all. A line taken out of `config/switches-4` (or `-1`, `-2`, `-8`) gives 1Cat's own path for that part.

## Talking to it

The server speaks the OpenAI protocol (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic's (`/v1/messages`). The model's name is `muse-glimmer`. Without a temperature in the request it samples at 1.0, top-p 0.95, as Meta recommends. `"reasoning_effort": "low"` in a request makes it think less.

## When something fails

- **`Card 2 is in use`**: another program holds it. The scripts never stop anything that they did not start.
- **`Cards 0 and 1 have no NVLink between them`**: choose cards of one board.
- **The build stops**: the first error is in the output; `scripts/build.sh` goes on where it stopped.
- **The server ends while starting**: the script shows the last lines of its log, `$MUSE_HOME/run/$PORT/server.log`.
- **An `Xid` line in `dmesg`**: note the number, end the server, and look at the card before you start again.
