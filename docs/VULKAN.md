# Vulkan engine (experimental)

The Vulkan engine runs Ternary-Bonsai 2 (2B, 4B and 9B, PTQ1_0 files). `install.sh` installs the 2B and 4B; the 9B
runs with the manual steps below. It needs a card with a Vulkan 1.1 driver:
AMD (Mesa RADV), NVIDIA (the proprietary driver) or Intel (Mesa ANV). It reads the GGUF in place. Kindi ships
the compute shaders as SPIR-V in `kindi/vk/shaders/`, so you do not need a compiler.

## Install

    bash install.sh --gpu vulkan --model 2b        # or 4b

`install.sh` calls `tools/install_vulkan.sh`. It makes a Python environment (numpy, vulkan, FastAPI). It downloads
the model and checks its sha256. It compares the tokens with the llama.cpp reference tokens. Then it adds a systemd
user service (`kindi-vulkan-2b` on port 8118, or `kindi-vulkan-4b` on port 8119).
Options: `--device N|NAME` (the Vulkan device), `--ctx N`, `--port N`, `--no-service`, `--dry-run`.

By hand:

    pip install numpy vulkan fastapi uvicorn jinja2
    python -m kindi vulkan pack Ternary-Bonsai-2-2B-PTQ1_0.gguf PACK_DIR
    KINDI_VULKAN_DEVICE=0 python -m kindi --pack PACK_DIR --state-dir STATE --ctx 4096 serve --port 8118

`KINDI_VULKAN_DEVICE` is a device index or part of the device name. To list the devices, run
`python -c "from kindi.vk import vkc; print(vkc.list_devices())"`.

Without the variable, the engine chooses a card with these rules:

- It never uses a software device.
- It never uses an NVIDIA card on NVIDIA's driver. Kindi's CUDA engine runs those cards. Set the variable to use Vulkan on one.
- It never uses a busy card: more than half of the memory in use by other programs, or less than 1 GB free on a card over 2 GB.
- It prefers a discrete card to an integrated card, and then the card with the most memory.

If no card qualifies, the engine tells you why and asks for the variable. The installer prints the card it uses.

On cards whose driver only emulates the integer dot product (AMD Polaris and older GCN on Mesa RADV), the engine uses the
plain shader. The engine stops with an error that names the card when a device is lost. It also stops when a
submission takes more than `KINDI_VK_TIMEOUT` seconds (default 20). One token takes milliseconds. If the kernel
driver could not reset the GPU (see `sudo dmesg`), reboot the computer. If the model and the context do not fit in the
memory of the card, the engine tells you before it loads the model. It also gives the largest `--ctx` that fits.
The server answers `/v1/chat/completions` (streaming and not) like the
other engines.

## Check

    python -m kindi vulkan MODEL.gguf --ref kindi/reference.json [--device N] [--plain] [--speed 64] [--prefill 512]

`--plain` uses the shader without the integer dot product, for devices that lack it.

## Results in 1.2 (Radeon 780M, Mesa RADV)

The same GGUF files for both engines; llama.cpp's Vulkan backend with flash attention on. Tokens per second.

| Model | Reference tokens | Kindi read 512 / 4,096 | llama.cpp read 512 / 4,096 | Kindi write after 512 / 4,096 | llama.cpp write after 512 / 4,096 |
|---|---|---|---|---|---|
| Ternary Bonsai 2 2B | 192 of 192 | 1,581 / 1,389 | 908 / 881 | 128.4 / 87.5 | 85.7 / 70.9 |
| Ternary Bonsai 2 4B | 190 of 192 (two near-ties) | 644 / 566 | 334 / 332 | 52.5 / 40.9 | 34.1 / 31.4 |
| Ternary Bonsai 2 9B | 165 of 165 | 355 / 332 | 190 / 186 | 32.8 / 29.8 | 24.3 / 23.0 |

Intel HD Graphics 630 (Mesa ANV): Bonsai 2 2B matches 192 of 192 reference tokens. On a GTX 1080 the 2B reads a
512-token prompt at 802 tokens/s, and on an RTX 3080 at 2,698 tokens/s.

## Results in 1.1 (Bonsai 2 2B, greedy, 4,096-token context)

| Card | Driver | Reference tokens | Reads (tokens/s) | Writes (tokens/s) |
|---|---|---|---|---|
| GeForce RTX 3080 | NVIDIA | 192 of 192 | 264 | 276 |
| Radeon 780M | Mesa RADV | 192 of 192 | 108 | 110 |
| GeForce GTX 1080 | NVIDIA 470 | 192 of 192 | 91 | 94 |

Bonsai 2 4B on the RTX 3080: 191 of 192 reference tokens (the one difference is a near-tie), reads 142 and
writes 147 tokens/s.

We installed Bonsai 2 4B from the release archive with `install.sh --gpu vulkan --model 4b`. It matched 190 of 192
reference tokens on the Radeon 780M and on the GTX 1080 (two near-ties on each, no hard misses). Both models install, pass the gate and answer
chat completions (streaming and not) on those two cards.

Remove an install: `systemctl --user disable --now kindi-vulkan-2b` (or `-4b`), delete
`~/.config/systemd/user/kindi-vulkan-*.service` and the data folder the installer printed.

Untested: AMD Polaris (Radeon RX 470-590) has not passed the gate. We tested one RX 580 on Mesa 23.2 RADV. It hung
during the long reference prompt, and the driver could not reset it. Do not rely on Polaris cards with this engine yet.

Limits:

- The engine reads the prompt one token at a time.
- It runs Bonsai 2 2B and 4B only.
- The device needs memory for the model (0.45 GB for 2B, 1 GB for 4B) and for the context.
