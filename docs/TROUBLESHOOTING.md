# Troubleshooting

**`OutOfMemoryError` at start.** Something else holds GPU memory. `nvidia-smi` lists GPU processes (a desktop
session uses a few MB, which is fine; another CUDA or Vulkan program is not). Free the card, or lower `ctx`
(each 1,000 tokens of context is ~12 MB).

**`no model pack at ...`.** Run `kindi convert <model.gguf>` first, or point `pack` at the right directory.

**`needs the PTQ1_0 GGUF`.** Kindi reads the PTQ1_0 files of Ternary-Bonsai-2-2B, -4B, -9B and -27B. The Q2_0 / PQ2_0
files hold the same models in another format, and Kindi does not support them yet.

**CUDA errors such as `no kernel image is available` or `CUDA driver version is insufficient`.** Use the NVIDIA 470
driver and the CUDA 10.2 stack in the Docker image.

**The first start is slow.** Kindi compiles its CUDA kernels with NVRTC on first use (about a minute) and caches them
under `state_dir/kernels`.

**A client times out or retries on the first request.** Kindi reads the first long prompt at about 25-33 tokens/s. Raise the
client's timeout and limit retries (see [AGENTS.md](AGENTS.md)); watch progress with `curl -s
localhost:8093/health`.

**Answers are slow on every turn of an agent.** Check that the agent sends the same tools and system prompt each
time. `/health` and the server log show `prompt: N reused, M read` per request.

**`image input needs PyTorch`** (HTTP 400). The server found a vision tower file, but PyTorch is not installed. The
Windows ZIP does not include PyTorch: in 1.3, image input runs on Linux, WSL and Docker. Text requests work.

**`image input needs Pillow`** (HTTP 400). The server found a vision tower file, but Pillow is not installed. Run
`pip install "Pillow>=12.1"` in Kindi's Python environment and restart. The Docker images include it.

**`model ... has no image input (no mmproj loaded)`** (HTTP 400). The server has no vision tower. Put the model's
`*mmproj*.gguf` next to the model file or pass `--mmproj FILE`, then restart. The log line `vision: tower loaded from
...` shows that the tower loaded. A log line saying that the tower did not load usually means that PyTorch is missing;
the server then runs text only. See [IMAGES.md](IMAGES.md).

**`this engine has no image input`** (HTTP 400). Images do not work with decode slots (`--slots`), tandem mode or the
two-card engine yet. Run the server without them to use images.

**`image ... is not encoded (evicted); send the image again`.** The server keeps the last 64 images. Send the
conversation's images again.

**`401 invalid API key`.** The server has `api_key` set; send `Authorization: Bearer <key>`.

**`the prompt has N tokens; the context is M`.** The conversation outgrew `ctx`. Let the client summarise older turns,
or raise `ctx` if memory allows.

**`could not select device driver "" with capabilities: [[gpu]]`.** The Docker daemon started before you installed the NVIDIA
Container Toolkit. Restart the daemon: `sudo systemctl restart docker`, or `systemctl --user restart docker`
for rootless Docker. Then `docker run --rm --gpus all ubuntu nvidia-smi` must show the cards.

**`PermissionError: [Errno 13] Permission denied: '/data/...'` on rootless Docker.** Remove `-u $(id -u):$(id -g)` from
the `docker run` command. Rootless Docker runs the container's root as your user (see [DOCKER.md](DOCKER.md)).

**`kindi verify` fails.** The pack is from a different model file, or the GPU stack differs from the tested one.
Re-run `kindi convert --force` from the official file and check the driver.

**How `kindi verify` decides a near-tie.** Kindi and llama.cpp add numbers in a different order. When the two best
tokens have almost the same score, the two engines can choose different tokens. Such a difference is a near-tie. It is
not a failure. A difference is a near-tie when one of these two gaps is within the limit of the model family:

- llama.cpp's top-2 gap: the log-probability difference between its two best tokens at that position (from the
  reference file).
- Kindi's top-2 gap: the logit difference between Kindi's two best tokens at the same position.

A difference where both gaps are above the limit fails. On a difference, `kindi verify` writes both gaps, for example
`llama.cpp top-2 gap 0.1890, Kindi top-2 gap 0.0250`. The limits are:

| Model family | Near-tie limit |
|---|---|
| Bonsai (ternary), Nanbeige | under 0.01 |
| MiniCPM5, LFM3 (teacher-forced; at most 2% of the tokens) | under 0.15 |
| Lightning | the noise floor of the reference file (the largest gap where llama.cpp disagrees with itself) |
| Flash-Next, Qwen3.6-35B-A3B, Ornith, Qwen3.8-27B | 0.35 or less |
| DeepSeek V4.1 Flash (`kindi-dsv41 verify`) | 0.75 or less, and 98.5% top-1 agreement |
| Gemma 4, Nemotron | no near-tie rule: the first 12 tokens of each prompt must agree |

Bonsai, Nanbeige and Lightning also accept a difference where llama.cpp itself gives Kindi's token with one token per
batch (the `alt` run of the reference).

## An agent cannot connect

Go through these checks in order. Each one tells you which part is wrong. Replace `127.0.0.1:8093` with your address.

1. **Does the server answer?** `curl -s 127.0.0.1:8093/health` must print `"ok":true`. If it does not, the server is not
   running: `docker ps` (or `podman ps`) lists it, and `docker logs kindi` says why it stopped.
2. **Does the API answer?** `curl -s 127.0.0.1:8093/v1/models` must print the model's name. With an API key, add
   `-H "Authorization: Bearer <key>"`; without it you get `401`.
3. **Does a chat request work?** Use the command in [TUTORIAL.md](TUTORIAL.md), step 3. If this works and the agent does
   not, the problem is in the agent's settings.
4. **Is it the right provider?** The base URL must end in `/v1` (`http://127.0.0.1:8093/v1`, not `.../v1/chat/completions`). The
   API style is "openai-completions" (chat completions). In pi, do not choose the built-in OpenAI provider: it sends the
   request to OpenAI's servers and answers `401`. Add a provider of your own ([DOCKER.md](DOCKER.md)).
5. **Is the agent in a container or another computer?** `127.0.0.1` is then the container or that computer, not the one
   with Kindi. Use `--network host`, or the address of the computer with Kindi and `install.sh --lan`
   ([DOCKER.md](DOCKER.md#serve-your-local-network)).
6. **Windows and WSL2.** An agent on Windows reaches a server in WSL2 at `http://localhost:8093/v1` in current Windows
   builds. If it does not, use the WSL address (`wsl hostname -I`), or run the agent inside WSL ([WINDOWS.md](WINDOWS.md)).
7. **Does it time out on the first request?** Kindi reads a long first prompt at tens of tokens a second. Raise the agent's
   timeout to 30 minutes and allow one retry at most ([AGENTS.md](AGENTS.md)). `curl -s 127.0.0.1:8093/health` shows
   `prompt_read` while it works.
8. **`400` with `context_length_exceeded`.** The conversation is longer than the server's context. Let the agent
   summarise earlier turns, or start with a larger `--ctx`.
9. **Tool calls do not run.** Keep the list of tools the same on every request, and give the model a short system
   prompt. A small model needs few tools ([AGENTS.md](AGENTS.md)).

If every check passes and the agent still does not work, tell us the agent's name and version, the base URL that you set,
and the output of checks 1 to 3.

## Each request reads the whole prompt again

Kindi keeps the prompt state of earlier requests. A new request reads only the tokens after the longest part that
is the same as a kept prompt. A change near the start of the prompt makes Kindi read all the tokens after that
change again. Do these checks:

1. Look at the server log. The line `prompt: N reused, M read` shows how many prompt tokens Kindi reused.
2. Make sure that the system prompt does not contain a clock time, a date, a random ID or a changing tool list.
3. Make sure that the agent does not edit or shorten earlier turns. Some agents compact the history. After a
   compaction, the next request reads the full prompt one time.
4. Add new text only at the end of the prompt (append-only).

## The server restarts during a long prompt (the connection closes)

A large prompt (roughly 40,000 tokens or more) can take the server's host memory past its container memory limit.
The kernel then kills the server process, Docker restarts the container and the client reports a closed connection
("connection closed before message completed" or "Response was interrupted due to a server error"). This is the
large-turn memory issue tracked as #40 on the server side; the card memory is not the limit here.

To confirm it: `dmesg` in the Kindi WSL distro (or the Docker host) shows `Memory cgroup out of memory: Killed
process ... (python3)`; `docker inspect kindi` shows a `RestartCount` above 0; and `kindi logs` or `docker logs kindi`
show a request with a large prompt token count followed by a fresh start (`serving on http://0.0.0.0:8093/v1`), with
no `saved the turn` line between them.

What helps:

- Start a fresh agent session instead of resuming a long one, and cap the prompt budget so the agent compacts its
  history: for Copilot CLI, `kindi launch copilot --ctx 32768 --output 4096` makes the prompt budget `ctx - output`
  (`COPILOT_PROVIDER_MAX_PROMPT_TOKENS`); for other agents set their context or compaction limit
  ([AGENTS.md](AGENTS.md#what-to-set-in-any-client)).
- Give the container more memory if the computer has it: re-run the installer with `install.sh --memory 32g`
  ([INSTALL.md](INSTALL.md)), or on Windows give the WSL2 virtual machine more memory with
  `install.ps1 -WslMemoryGB N` ([WINDOWS.md](WINDOWS.md)).
- Report the prompt size and the `dmesg` line on issue #40.

## The server stops at start with "not enough GPU memory"

Another process holds the card's memory. The message lists the processes (pid, name, MiB). Stop them and start
Kindi again. Kindi does not move to the CPU by itself; set `KINDI_DEVICE=cpu` if you want the CPU. The exit code is 3.

## A long prompt check stops with "CUDA driver error: device not ready" (Qwen4-35B-A3B)

This can happen on a card that does not hold every expert when Kindi streams the prompt's experts through page-locked
host stages (the log says "the prompt's experts streamed through page-locked host stages"). Kindi uses this path when
the RAM is too small to page-lock the experts, or when the system refuses the page lock. It was seen in long-prompt
checks, such as `kindi verify` and benchmark runs, that read a prompt of about 32,000 tokens past the context that
the engine planned its card memory for. A normal server plans its card memory for its own context and stays inside
it.

In 1.3.0 and earlier, set `KINDI_QXG_EXPSEG=0` for such a check. The prompt read speed stays the same. Newer versions
of Kindi use this setting on that path by themselves. If you set `KINDI_QXG_EXPSEG=1` and the error happens, Kindi
stops with a message that names `KINDI_QXG_EXPSEG=0`; run it again with that setting.

## `kindi bench` or `kindi verify` stops with "not enough GPU memory" while the server runs

`kindi bench` and `kindi verify` load their own engine. A running Kindi server holds most of its card's memory, so
the second engine cannot fit. Stop the server (`docker stop kindi`, or the container name that the installer gave),
run the command, then start the server again (`docker start kindi`). `kindi bench` prints a note when a Kindi server
answers on the configured port.

## `kindi use` and `KINDI_PACK`

The installer's containers set `KINDI_PACK` to the pack of the model that you installed. `kindi use MODEL` in such a
container records its choice in `kindi-use.json` next to the packs. After a restart, that choice wins over
`KINDI_PACK` while `KINDI_PACK` has the same value. A new install removes the record. The server log
(`pack ..., selected by ...`) and `kindi info` say which setting selected the pack.

## `Failed to find CUDA headers` with a native CuPy install (not Docker)

The Docker images carry their own CUDA toolkit. If you run Kindi from a Python environment of your own, CuPy compiles Kindi's
kernels at the first start and needs the CUDA headers. A plain `pip install cupy-cuda12x` has no headers, and the first
kernel stops with `RuntimeError: Failed to find CUDA headers`. Install CuPy with its toolkit extra:

```sh
pip install "cupy-cuda12x[ctk]"
```

or point `CUDA_PATH` at a CUDA toolkit. We checked this setup with CuPy 14.2 and the CUDA 12.9 runtime on two Quadro K1200
cards (the 27B passes `kindi verify`, token-exact). On Windows, see the native install steps in [INSTALL.md](INSTALL.md).
