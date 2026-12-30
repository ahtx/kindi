# The one-command installer

`install.sh` installs Kindi with one command. It finds your NVIDIA and AMD graphics, shows each setup that your
computer can run, with the best one first, and then downloads and checks the models, converts them, checks the
output against llama.cpp and starts the servers as services.

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash
```

On Windows 10 or 11, use the PowerShell installer instead. It sets up WSL2 and then runs this installer inside it
(see [WINDOWS.md](WINDOWS.md)):

```powershell
irm https://amirhusain.com/kindi/install.ps1 | iex
```
For Docker Compose, Podman, servers and automated installs, there are also ready-made images (no build):
[CONTAINERS.md](CONTAINERS.md). The installer builds the same images on your computer.

To see each step and each command before anything changes, do a dry run first:

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash -s -- --dry-run
```

## Install with a checksum check

Download the script, compare its sha256 with the value below, read it, and then run it:

```bash
curl -fsSLO https://amirhusain.com/kindi/install.sh
echo "76f702c9bd7cb146c10310a3e5cc4ad12351ea253f079620c7f48464dbb0c75e  install.sh" | sha256sum -c -
bash install.sh --dry-run
bash install.sh
```

| File | sha256 |
|---|---|
| `install.sh` (Kindi 1.3.7) | `76f702c9bd7cb146c10310a3e5cc4ad12351ea253f079620c7f48464dbb0c75e` |

If `sha256sum -c` does not print `install.sh: OK`, do not run the script. The same script is in the repository root
and in the source archive of the release.

## What it does

| Step | What it does | sudo |
|---|---|---|
| 1. Check the machine | Linux x86-64, RAM, free disk, each NVIDIA GPU with its compute capability, and each AMD RDNA2, RDNA3 or RDNA 3.5 GPU. No GPU: the CPU engine. | no |
| 2. Docker and GPU access | Finds Docker, and the NVIDIA Container Toolkit or the AMD devices `/dev/kfd` and `/dev/dri`. If something is missing, it asks before it installs it (apt). Without the toolkit, it gives the container the NVIDIA devices and the driver libraries directly. | only to install |
| 3. Select the setup | Shows each setup for this computer, the recommended one first, and asks which one (below). | no |
| 4. Build the image | Builds `kindi:1.3.7` (CUDA 10.2), `kindi-rocm:1.3.7` (ROCm 6.3, RDNA3) or `kindi-rocm7:1.3.7` (ROCm 7, RDNA2 and RDNA 3.5) from the release source, and checks that the Kindi modules load. A re-run with the same source does not build again. | no |
| 5. Download the models | Downloads each GGUF from Hugging Face. The sha256 must match the value in the script (table below). | no |
| 6. Convert and verify | `kindi convert`, then `kindi verify` one time for each model on each kind of card. | no |
| 7. Start the servers | One Docker container for each server, with `--restart unless-stopped`, on `127.0.0.1`. It waits until each `/health` answers. | no |

At the end it shows each server's address, model, context and the speed of the check, and the settings for OpenAI
clients and for pi (one provider for each server). It writes no secrets and asks for no keys. The servers listen on
127.0.0.1 only.

If your user is not in the `docker` group, the script uses `sudo docker`.

## Select a setup

The installer lists each setup that your computer can run. A computer with an RTX 3060 and a GTX 1080 shows:

```text
    1) every GPU, one server each: 27B on GPU 0 + 27B on GPU 1 (recommended)
    2) Ternary-Bonsai-2 27B on GPU 0 (NVIDIA GeForce RTX 3060)
    3) NVIDIA Nemotron 3.5 Bolt E4B on GPU 0 (NVIDIA GeForce RTX 3060)
    ...
    7) Ternary-Bonsai-2 27B on GPU 1 (NVIDIA GeForce GTX 1080)
    ...
    12) Ternary-Bonsai-2 2B on the CPU (80 threads; slow, no GPU needed)
```

- One number gives one server.
- Two or more numbers, for example `2,8`, give one server for each setup, side by side.
- `NxK` gives setup N on K cards of the same kind, for example `5x2` for a 4B on each of two K1200 cards.

A kind of card shows one time in the list, also when the computer has many cards of that kind. A card has at most one
server. Each server gets its own container (`kindi`, `kindi-2`, ...), the next free port from 8093, and its own
cache folder when a model runs more than one time.

To select without questions, add `--auto`: the installer takes the recommended setup and continues. In a script, add
`--config` and the numbers, for example `--config 2,8`. `--dry-run` prints the list.

### Place the servers yourself (`--place`), and the plan file

`kindi cards` lists every card: its name, compute capability, memory and free memory, PCIe link, memory bandwidth,
driver, and whether Kindi can use it (or why not). `kindi plan` proposes where each model runs, the best first; with
`--model 27b,2b` it places those models. A card that is too full, or whose memory another program mostly holds
(more than half in use, or less than 1 GB free on a card over 2 GB), is left out, and `kindi plan` and the installer
name it and say why. `kindi plan --use N` and `install.sh --gpu N` still take it. `KINDI_BUSY_SHARE` sets the share
(default 0.5).

To choose yourself, give one `--place` argument for each server, `MODEL:CARDS`:

```bash
bash install.sh --place "27b:0" "2b:1"            # a 27B on card 0 and a 2B on card 1
bash install.sh --place "27b:2,3"                 # one 27B split over cards 2 and 3 by their free memory
bash install.sh --place "dsv41:0+" "27b:3"        # DeepSeek with card 0 as the main card and every other card
                                                  # except card 3 as an expert card; a 27B on card 3
```

`MODEL` is `2b`, `4b`, `9b`, `27b`, `nemotron`, `lightning`, `nanbeige` or `dsv41`. `CARDS` are the card numbers of
`kindi cards` (or `nvidia-smi`), or the card UUIDs. For DeepSeek, `dsv41:0+1,2` names the main card and the expert
cards; `dsv41:0+` takes every card that no other server takes. `@PORT` after the cards sets the port. The installer
checks the placement first: a card in two servers, or a model that does not fit its cards, stops it with the reason.

The placement goes to `~/.kindi/plan.json` (the cards by UUID, so a card that moves to another slot is still found).
A setup chosen from the list is written there too. `--plan FILE` installs the servers of a plan file that
`kindi plan --out FILE` made; `kindi plan --check FILE` says whether a plan still fits the cards.

With two or more servers, the installer also starts the front door, `kindi route` (container `kindi-route`, port
8090, `--route-port`): one OpenAI endpoint for all servers. The request's `"model"` picks the server
(`bonsai2-27b`, `bonsai2-2b`, `deepseek-v4.1-flash`, ...); `/v1/models` lists the models of all servers.

### The recommended setup

| Your computer | Recommended | Other setups in the list |
|---|---|---|
| No GPU | 2B on the CPU | none |
| Quadro K420 1 GB | 2B | 2B on the CPU |
| Quadro K420 2 GB | 4B | 2B, 2B on the CPU |
| One Quadro K1200 4 GB | 9B | Nemotron, 4B, 2B, 2B on the CPU |
| Two Quadro K1200 4 GB | 27B split over both cards (tensor parallel) | Nemotron split over both cards; 9B, Nemotron, 4B or 2B on each card; 2B on the CPU |
| GeForce GTX 1080 8 GB | 27B | Nemotron, 9B, 4B, 2B, 2B on the CPU |
| GeForce RTX 3060 / 3080 (sm_86, 9.5 GB or more) | 27B with tensor cores and the DSpine drafter (the 2B draft model with `--no-dspine`) | Nemotron, 9B, 4B, 2B, 2B on the CPU |
| AMD Radeon 780M (gfx1103) | 27B | Nemotron, 2B, 2B on the CPU |
| AMD RDNA 3.5: Radeon 840M (gfx1152), Radeon 8060S (gfx1151) | 27B (12 GB of graphics memory or more) | 9B, 4B, 2B, 2B on the CPU |
| AMD RDNA2: Radeon PRO W6800 (gfx1030); other gfx1030-gfx1036 cards not yet measured | 27B (12 GB of graphics memory or more) | 9B, 4B, 2B, 2B on the CPU |
| Two or more GPUs that do not split one model | the best model on every GPU, one server each | each setup of each card |

| Profile | Cards | Context asked |
|---|---|---|
| cpu | no GPU, or `--gpu cpu` | 24,576 |
| kepler | sm_30-sm_37 | 24,576; 65,536 at 1.5 GB or more; 23,808 for the 4B on a 2 GB card |
| maxwell | other cards below sm_61 or below 7.5 GB | 24,576 |
| k1200x2 | two cards of 3.8 GB or more, sm_50-sm_60 | 24,576 |
| pascal8 | sm_61 or newer, 7.5 GB or more | 65,536 |
| tc | sm_80 or newer, 9.5 GB or more | 131,072 |
| rocm-gfx1103 | AMD Radeon 780M | 24,576 |
| rocm-gfx1151, rocm-gfx1152 | AMD Radeon 8060S, Radeon 840M (RDNA 3.5) | 24,576 |
| rocm-gfx1030 ... rocm-gfx1036 | AMD Radeon PRO W6800, Radeon RX 6000 series (RDNA2) | 24,576 |

Nemotron always asks for 24,576. The engine fits the context to the free memory and reports what it got. For
example, Nemotron split over two K1200 cards gets 8,448.

## AMD graphics

The Kindi ROCm images hold ROCm, CuPy 14.2.0 and Kindi, so you do not install ROCm on the computer. RDNA3 graphics
get `kindi-rocm` (ROCm 6.3.3). RDNA 3.5 graphics (gfx1150-gfx1152) and RDNA2 graphics (gfx1030-gfx1036) get `kindi-rocm7` (ROCm 7, HIP 7.16). The
computer needs the `amdgpu` driver of Linux (kernel 6.2 or newer and `linux-firmware`) and Docker. The installer gives
the container `/dev/kfd` and `/dev/dri`. On the Radeon 780M it also sets `HSA_OVERRIDE_GFX_VERSION=11.0.2` and
checks the kernel option `amdgpu.cwsr_enable=0` (see [AMD.md](AMD.md)). It asks before it adds that option, and it
never adds it with `--yes` or `--auto`.

## Kernel changes

The installer changes the kernel only when you answer `y` at the keyboard. `--yes` and `--auto` never answer these
questions; they only print what to do.

- **gpu-unlock** (GeForce RTX 30 cards): the installer tells you which cards are not unlocked and offers to download
  and install the third-party [gpu-unlock](https://github.com/Zagitta/gpu-unlock) module at the reviewed version.
  Kindi does not include it.
- **`amdgpu.cwsr_enable=0`** (Radeon 780M): see [AMD.md](AMD.md).

## Model files

`install.sh` and the native installers in `tools/` pin these files. They do not use a file with a different sha256.

| Model | File | Size (bytes) | sha256 |
|---|---|---|---|
| 2B | `Ternary-Bonsai-2-2B-PTQ1_0.gguf` | 429,183,456 | `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa` |
| 4B | `Ternary-Bonsai-2-4B-PTQ1_0.gguf` | 949,549,920 | `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60` |
| 9B | `Ternary-Bonsai-2-9B-PTQ1_0.gguf` | 1,997,486,976 | `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b` |
| 27B | `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | 5,946,648,928 | `53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3` |
| Nemotron | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf` (unsloth) | 4,219,133,120 | `3f8032b9d2c18536c4ac51b97959a563cc27434de99823640c98147edc62ce9b` |
| Bonsai 2.5 27B | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | 5,993,834,848 | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` |
| Nemotron Lightning 30B-A3B | `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf` | 9,472,656,320 | `38854de649212dc2761006b75afbc41412e7531f763c3ff965bd31f969bb14f3` |
| Nanbeige4.3 33B | `AH-Nanbeige4.3-33B-IQ3_XXS.gguf` | 13,108,685,952 | `9d4f18e8a22573c94b18a455147e807a8b9d2cd4b30302f2a4639c2db0a6c239` |
| Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B-Q4_K_M.gguf` | 20,542,732,576 | `f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8` |
| Ornith-1.5-35B-A3B | `Ornith-1.5-35B-Q4_K_M.gguf` | 21,713,463,040 | `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f` |
| Qwen3.8-27B | `Qwen3.8-27B-Q4_K_M.gguf` | 16,810,714,336 | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| Inkling 2 Mini | `Inkling-2-Mini-UD-Q4_K_M.gguf` | 16,610,544,608 | `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae` |
| Qwen4-35B-A3B (1 of 3) | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| Qwen4-35B-A3B (2 of 3) | `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| Qwen4-35B-A3B (3 of 3) | `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |
| Qwen4-35B-A3B-TableFree | `wolle-one-checkpoint-Q3_K_XL.gguf` | 15,521,959,520 | `840186e806863f2d87a79c09ab6dba44976e35d8f3bc1677cb15e3a72d4b3be6` |
| Qwen3.8-Flash-Next (1 of 2) | `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| Qwen3.8-Flash-Next (2 of 2) | `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| DeepSeek V4.1 Flash (1 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf` | 5,780,589 | `cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f` |
| DeepSeek V4.1 Flash (2 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00002-of-00009.gguf` | 48,129,640,000 | `17df217d8fc26a39f21ea40805dc6ab788c7ce8623a59a95c431051df7eafc94` |
| DeepSeek V4.1 Flash (3 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00003-of-00009.gguf` | 48,129,640,000 | `0c8065f620a049cb437024c54ff12c314c94603a1cc683f5191be4689d6d6d3b` |
| DeepSeek V4.1 Flash (4 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00004-of-00009.gguf` | 48,129,640,000 | `3bd8b2ebf8f51d8708a73ae0895f8d4acc7e4c983ba4e89d038492b203cc89ac` |
| DeepSeek V4.1 Flash (5 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00005-of-00009.gguf` | 48,129,640,000 | `929054a6bbf3701765779b58c37988b6c6284a3b8413901858b59c0e95f37cc3` |
| DeepSeek V4.1 Flash (6 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00006-of-00009.gguf` | 48,129,640,000 | `49d3de04bd6a09de786c9ef7db900eae02ee9fd391573f91a923013d7d5b24d3` |
| DeepSeek V4.1 Flash (7 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00007-of-00009.gguf` | 48,129,640,000 | `f18feae5878dd680f1ea87ecd1d84f4fb098480298b25a3162dcbdab8dc2ca5b` |
| DeepSeek V4.1 Flash (8 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00008-of-00009.gguf` | 202,758,032,592 | `12df293355efbd104b088a77e13ee22410fb1ec3f7ab3863947f09896e64bec7` |
| DeepSeek V4.1 Flash (9 of 9) | `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00009-of-00009.gguf` | 9,165,923,392 | `c21ad6105a780bc2f44eb7dd41f9b1a1efb4e8ec87618f60b733bc2652bd2ffe` |

## Options

| Option | What it does |
|---|---|
| `--dry-run` | Shows each step, each command and the list of setups. It changes nothing. |
| `--yes`, `-y` | Answers yes to each question (for scripts) and takes the recommended setup. Kernel changes are never answered. |
| `--auto` | Takes the recommended setup and continues with no questions. Kernel changes are only described. |
| `--config N` | Setup N of the list; `N,M` for several servers; `NxK` for setup N on K cards. |
| `--place P ...` | Your own placement, one `MODEL:CARDS` per server (see above). |
| `--plan FILE` | Install the servers of a plan file (`kindi plan --out FILE`). |
| `--route-port P` | The port of the front door when there are two or more servers (default 8090; `0` = none). |
| `--model M` | Lists only the setups with this model: `2b`, `4b`, `9b`, `27b` or `nemotron`. |
| `--ctx N` | The context length in tokens. |
| `--gpu G` | `N` (one NVIDIA card), `N,M` (two cards), `amd` or `amdN`, `all`, or `cpu`. |
| `--port P` | The port of the first server on 127.0.0.1 (default 8093). Later servers take the next free ports. |
| `--lan` | Also serve your local network, so that other computers can use Kindi. Off by default. The installer makes an API key, keeps it in `~/.kindi/api-key` (only you can read it), and every client must send it as `Authorization: Bearer <key>`. A later `--lan` run keeps the same key. Run the installer again without `--lan` to go back to this computer only. |
| `--api-key K` | The API key that clients must send. With `--lan`, `--api-key none` turns the key off (not recommended). Without `--lan`, it sets a key for local clients. |
| `--no-dspark` | Inkling 2 Mini on NVIDIA cards: does not download the DSpark draft head (384 MiB). Without it, Inkling drafts from the suffix index alone. |
| `--dflash` | Inkling 2 Mini: also downloads inco.ai's DFlash 2 draft model (990 MB, Apache-2.0) on NVIDIA cards under 24 GB. On cards with 24 GB or more it is downloaded by default. |
| `--no-dflash` | Inkling 2 Mini: never downloads DFlash 2, and sets aside an earlier download. Kindi then drafts with DSpark. |

### Use Kindi from other computers (`--lan`)

```sh
bash install.sh --lan
```

The installer publishes each server port on all the network addresses of this computer, not only 127.0.0.1, and
prints the network address (`http://<this computer's address>:8093/v1`). The containers keep their normal Docker
network, so the GPU stays visible to them (changing the Docker network mode by hand can hide the GPU from the
container). On the other computer, use that address and the key in `~/.kindi/api-key`:

```sh
curl http://<address>:8093/v1/chat/completions -H 'Content-Type: application/json' \
  -H "Authorization: Bearer <key>" -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

- Use `--lan` only on a network that you trust. Anyone with the key can use the servers. Do not forward the ports
  from the internet.
- If a firewall is on (for example `ufw`), allow the port for your network:
  `sudo ufw allow from <your network>/24 to any port 8093`.
- `/health` stays open without the key. It shows the model and the server state, not the conversations.
| `--dir D` | The data folder (default `~/.kindi`). |
| `--name N` | The name of the first container (default `kindi`; later ones are `N-2`, `N-3`, ...). |
| `--threads N` | The CPU engine: the number of threads. |
| `--memory M` | The container memory limit, for example `8g`. |
| `--source S` | The Kindi source: a folder, or a `.tar.gz` path or URL (default: the 0.6.0 release). |
| `--with-bridge` | Also installs Kindi Bridge, the terminal workspace for agents on Kindi (see below). |
| `--no-bridge` | Does not ask about Kindi Bridge. |
| `--bridge-source D` | Installs Kindi Bridge from folder D (default: `bridge/` in the Kindi source). |
| `--uninstall` | Removes each server container and image that the installer made, and Kindi Bridge. The models stay. |
| `--uninstall --purge` | Also removes the data folder, and asks before it deletes Bridge's state. |

## Kindi Bridge (optional)

Kindi Bridge is a workspace in the terminal for agents on Kindi: conversations, scheduled prompts, completion
checks, folders of your own documents, and the live state of your Kindi servers. When the installer runs in a
terminal, it asks if you want it. `--with-bridge` installs it with no question. `--yes` and `--auto` alone do not
install it.

Bridge runs on the host, not in a container. It needs Python 3.10 or later with `venv`, tmux 3.2 or later, and the
pi coding agent 1.3.0 (Node.js 22.19 or later). The installer offers to install the missing parts: Python and tmux with
`apt-get`, `dnf`, `pacman` or `zypper`, and pi with `npm` into `~/.local`. On Arch and Manjaro it uses
`pacman -Syu --needed python tmux`, which also updates the system's packages. It puts the program in `~/.kindi/bridge`, the command in
`~/.local/bin/kindi-bridge`, and the state in `~/.local/state/kindi-bridge`. Bridge has its own pi folder there, so
your own pi setup does not change. The installer connects Bridge's agents to the first Kindi server. It can also run
Bridge's scheduler as a systemd user service. Run the installer again to upgrade Bridge. The manual has a chapter
with each menu and option.

## Upgrade, repair and remove

Run the script again to upgrade, repair or change the setup. It keeps the steps that are already correct: the image
(same source), the models (sha256 already checked) and the packs (made from the same files). It always runs
`kindi verify` again and starts new containers. Servers of the earlier install that the new setup does not keep are
removed.

```bash
bash install.sh --uninstall          # the containers and the images; the models stay in ~/.kindi
bash install.sh --uninstall --purge  # also ~/.kindi
```

## Native Windows (without WSL)

The supported way on Windows is WSL2 ([WINDOWS.md](WINDOWS.md)). From 0.7.0, the Windows runtime package
(`kindi-VERSION-windows-x64.zip`: `kindi.exe` with its own Python, CuPy and NVRTC, and Kindi Monitor) does the
steps below for you ([docs/dev/F8-WINDOWS.md](dev/F8-WINDOWS.md)). Kindi also runs natively on Windows with an
NVIDIA card, from the source, without the installer and without Docker. We tested it on Windows 11 with an RTX 3080
(driver 610): `kindi convert`, `kindi verify` (2B, 4B and 27B: all pass, token-exact), and `kindi serve` with a chat
request.

1. Install Python 3.11 from python.org, then make a virtual environment and the packages:

   ```powershell
   py -3.11 -m venv $HOME\kindi-venv
   $HOME\kindi-venv\Scripts\python.exe -m pip install "numpy<2" cupy-cuda12x nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 fastapi uvicorn jinja2
   ```

   For Nemotron E4B add `nvidia-cublas-cu12` (the engine's prompt products use cuBLAS). Kindi puts the CUDA wheels'
   DLL folders on the DLL search path itself. The Windows package does not include cuBLAS (771 MB): `kindi use
   nemotron-e4b` downloads it once (553 MB, sha256 checked) into `~\.kindi\runtime`. Without internet, copy the
   wheel named in the message and run `kindi runtime cublas --from FILE`.

2. CuPy compiles Kindi's kernels with NVRTC. Point `CUDA_PATH` at the NVRTC package, or the first run stops with
   "CuPy failed to load nvrtc64_120_0.dll", and put its `bin` folder first on `PATH`, or NVRTC cannot load
   `nvrtc-builtins64_129.dll`. The `nvidia-cuda-runtime-cu12` package gives the CUDA headers (`cuda_fp16.h`) that
   the kernels include; without it every kernel fails with "cannot open source file cuda_fp16.h":

   ```powershell
   $env:CUDA_PATH = "$HOME\kindi-venv\Lib\site-packages\nvidia\cuda_nvrtc"
   $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
   ```

3. Get the Kindi source (the release `.tar.gz`, or a clone), and run Kindi from its folder:

   ```powershell
   $py = "$HOME\kindi-venv\Scripts\python.exe"
   & $py -m kindi convert C:\models\Ternary-Bonsai-2-2B-PTQ1_0.gguf --out C:\kindi\pack-2b
   & $py -m kindi --pack C:\kindi\pack-2b verify
   & $py -m kindi --pack C:\kindi\pack-2b serve
   ```

- With two NVIDIA cards, pick the one without a display: `$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"` and
  `$env:CUDA_VISIBLE_DEVICES = "1"` (the numbers of `nvidia-smi`). The Windows (WDDM) driver keeps part of the card's
  memory, so the same card gets a smaller context than on Linux.
- The CPU engine needs gcc with OpenMP and does not build on Windows: use WSL2 for it.
- Kindi Bridge, the installer and the Docker images are Linux only.
- `kindi check`, `kindi logs`, `kindi reset` and `kindi uninstall` work in the native package too. The logs of every
  Kindi program are in `%LOCALAPPDATA%\Kindi\logs` ([WINDOWS.md](WINDOWS.md#checks-logs-reset-and-uninstall-native-kindi)).

## macOS (Apple silicon, CPU engine)

The CPU engine runs on Apple silicon with Bonsai 2B, 4B and 9B, and `kindi verify` passes for all three (M1 Pro, 16 GB,
macOS 27). There is no engine for Apple GPUs. The installer and the Docker images are Linux only.

1. Install the Command Line Tools (`xcode-select --install`) and libomp (`brew install libomp`). Apple clang has no
   OpenMP of its own, so Kindi links the Homebrew one in `/opt/homebrew/opt/libomp` (`KINDI_LIBOMP` names another
   prefix).
2. From a clone of this repository, make a virtual environment:

   ```sh
   python3 -m venv ~/kindi-venv
   ~/kindi-venv/bin/pip install numpy fastapi uvicorn
   ```

3. Build the pack, check it and serve:

   ```sh
   ~/kindi-venv/bin/python -m kindi convert Ternary-Bonsai-2-2B-PTQ1_0.gguf
   KINDI_DEVICE=cpu ~/kindi-venv/bin/python -m kindi verify
   KINDI_DEVICE=cpu ~/kindi-venv/bin/python -m kindi serve --port 8093
   ```

- The first start builds the CPU library, which takes about 10 seconds.
- The default thread count is the number of performance cores (8 on an M1 Pro).

## Tested

Each test is a real install, a chat request, a tool-call request and `--uninstall --purge` (Kindi 0.3.0-dev,
2026-10-24).

| Computer | Setup | Result |
|---|---|---|
| 2× Quadro K1200 | 27B split over both cards | PASS: verify 4 of 4 token-exact, 13.4 tokens/s |
| 2× Quadro K1200 | Nemotron split over both cards | PASS: verify 4 of 4 (16-40 of 40 tokens agree), 11.6 tokens/s; context 8,448 |
| 2× Quadro K1200 | `5x2`: a 4B on each card | PASS: verify 4 of 4 token-exact, 39.9 tokens/s; both servers answer |
| GeForce GTX 1080 8 GB, without the toolkit | 27B | PASS: verify 4 of 4 token-exact, 30.3 tokens/s |
| Quadro K6000 12 GB (NVIDIA 470, in a KVM virtual machine) | 27B, context 156,672 | PASS: verify 4 of 4 token-exact, 20.4 tokens/s; the cache answers the second request |
| GeForce GTX 1080 8 GB, without the toolkit | Nemotron | PASS: verify 4 of 4 (16-40 of 40 tokens agree), 24.1 tokens/s |
| AMD Radeon 780M (Ryzen 9 7940HS, 64 GB), without ROCm on the host | 27B, ROCm image built by the installer | PASS: verify 4 of 4 token-exact, 9.7 tokens/s; context 24,576 |

For Nemotron, `kindi verify` compares the first 40 tokens of four prompts with llama.cpp's output for the same file.
A prompt passes when the first 12 or more tokens agree. Kindi's Nemotron engine computes in a different order than
llama.cpp, so long outputs can part on a near tie.
