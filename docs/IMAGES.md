# Image input

Kindi 1.3 can read images in chat requests.

**1.3: Linux, WSL and Docker; the Windows ZIP is text-only.** The vision tower runs with PyTorch, and the Windows ZIP
does not include PyTorch. On a server without PyTorch, an image request gets HTTP 400 with the message "image input
needs PyTorch". Text requests work as before.

You need two files:

- the model GGUF;
- its vision tower GGUF. The file name usually contains `mmproj`.

Kindi encodes each image with the vision tower. The resulting rows go into the prompt where the image was, and the
model then answers about the image as it would about text.

## Models

| model | engine | vision tower file | where it runs |
|---|---|---|---|
| Ternary-Bonsai-2-2B (PTQ1_0) | Bonsai | `Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf` from [prism-ml/Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) | NVIDIA card or CPU |
| Qwen3.5-0.8B (Q8_0, BF16) | Flash-Next (`kindi convert`) | `mmproj-F16.gguf` or `mmproj-F32.gguf` from [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) | NVIDIA card |
| Qwen3.5-2B (Q8_0) | Flash-Next (`kindi convert`) | `mmproj-F16.gguf` from [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) | NVIDIA card |
| Molmo3-4B (Q4_K_M) | Deep Dense (`kindi_dense`) | `molmo3-4b-mmproj-f16.gguf` from [mu2solutions/Molmo3-4B-GGUF](https://huggingface.co/mu2solutions/Molmo3-4B-GGUF) | NVIDIA card or CPU |

The Bonsai 2B tower is the Qwen3.5-2B vision tower, stored as Q8_0. The larger Bonsai models (4B, 9B, 27B) have no
vision tower file yet. They stay text only.

**Molmo3 4B (kindi_dense).** `kindi use molmo3-4b` downloads the text GGUF and the mmproj beside it. The tower is
the `clip` / `projector_type molmo2` mmproj: 25 ViT blocks, 1152 hidden, 378x378 crops, blocks 18 and 24 tapped and
pooled 2x2, then the SwiGLU adapter to the text width. The image is cut the same way as the reference processor
(overlapping 378x378 crops, at most 8, plus the low-resolution view); the adapter rows replace the token
embeddings of the `<im_low>` / `<im_patch>` tokens of the image's layout. Image input is Q&A only: the reply is
text. Pointing, segmentation, 3D boxes and video are not produced. The template has no system role: a system
message is folded into the first user message. The tower runs in fp16 on the card (fp32 on the CPU). The
image part's `detail` sets the high-resolution crops: `low` sends one crop of the whole view, `auto` sends up
to 8. Molmo3-8B is not pinned: no GGUF build of it exists.

## Setup

**Python packages.** Image input needs PyTorch and Pillow 12.1 or newer, next to Kindi's usual packages. The
NVIDIA Docker image and the AMD images that carry PyTorch include both; they pin Pillow 12.2.0. For a native install
on Linux or WSL, add them to Kindi's Python environment:

```sh
pip install torch "Pillow>=12.1"
```

Kindi's image resizing was checked against the reference implementation with Pillow 12.1.1, 12.2.0 and 12.3.0, and
gave the same pixels with each. Without PyTorch or Pillow, the server logs one line at start and answers image
requests with HTTP 400 ("image input needs PyTorch" or "image input needs Pillow"). Text requests work.

**The installer does not download vision tower files yet (1.3).** Download the file yourself and put it next to the
model GGUF. A server that the installer set up keeps the model in `~/.kindi/models/` (on Windows,
`%USERPROFILE%\.kindi\models\`). Example for Bonsai 2B:

```sh
cd ~/.kindi/models
curl -LO https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf
```

Then restart the server. Kindi loads a tower from the first of these places:

1. `--mmproj FILE` on `kindi serve` or `kindi chat`, or `KINDI_MMPROJ=FILE`.
2. An `"mmproj"` path in the pack's `kindi_pack.json`.
3. The only `*mmproj*.gguf` file whose width matches the model, next to the model GGUF. When Kindi cannot find
   the model GGUF, it looks in the pack folder.

The server log names the file and the place it came from, in one line:

```
vision: tower loaded from ~/.kindi/models/Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf (found beside the model file): ...
```

If no line appears, the server runs text only. `--no-vision` (or `KINDI_NO_VISION=1`) keeps the server text only
even when a tower file is present. The tower runs with PyTorch. When a tower file is found but PyTorch is not
installed (the Windows ZIP), the log says so in one line at start, and image requests get a 400.

## Requests

These request formats carry images:

- **Chat Completions** (`/v1/chat/completions`):
  `{"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "auto"}}`
- **Responses** (`/v1/responses`): `{"type": "input_image", "image_url": "data:...", "detail": "auto"}`
- **Messages API** (`/v1/messages`):
  `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`

```sh
IMG=$(base64 -w0 photo.png)
curl -s localhost:8093/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "bonsai2-2b",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "What does this picture show?"}]}]
}'
```

Kindi reads PNG, JPEG, WebP, GIF (the first frame) and BMP. A request can mix images and text in any order and can
send several images. `/tokenize` counts the image tokens too.

**Remote URLs.** Kindi fetches `http(s)://` image URLs only when `KINDI_IMAGE_URLS=1` is set; by default, a server
does not fetch addresses that a client sends. The fetch has a size cap, a timeout and at most 3 redirects. Kindi never
reads `file://` URLs.

**The terminal chat.** `kindi chat --image photo.png` attaches an image to the first message. You can repeat
`--image`. In the chat, `/image FILE` attaches an image to the next message.

## Image size and tokens

Kindi scales each image, keeping its aspect ratio, so that both sides are multiples of 32 pixels. Each 32 x 32 block
becomes one prompt token. The `detail` field sets the cap on image tokens:

| detail | image tokens at most |
|---|---|
| `low` | 256 |
| `auto` (default) | 256 on the CPU and on cards with less than 6 GB or older than Volta (sm_70); 1,024 on other cards |
| `high` | 16,384, and at most half the context |

`KINDI_IMAGE_MAX_TOKENS` changes the `auto` cap. An image is always at least 64 tokens (256 x 256 pixels). A small
image is scaled up to that size.

Kindi uses a lower `auto` cap on the CPU because a larger image costs much more time there. Measured with Bonsai 2B on
16 CPU threads (AVX2):

| image | vision tower | image rows in the prompt | total per image |
|---|---|---|---|
| 256 tokens (512 x 512) | 1.0 s | 3.5 s | about 4.5 s |
| 1,024 tokens (1024 x 1024) | 4.9 s | 14 s | about 19 s |

On an RTX 3080, the tower encodes a 1,024-token image in 35 ms. The whole 60-question image test set took 0.9 s per
question on the card with Bonsai 2B, and 4.0 s per question on the CPU.

## Limits

| variable | default | |
|---|---|---|
| `KINDI_IMAGE_MAX_COUNT` | `8` | images per request |
| `KINDI_IMAGE_MAX_MB` | `20` | size of one image |
| `KINDI_IMAGE_MAX_TOTAL_MB` | `50` | all images of one request |
| `KINDI_IMAGE_MAX_TOKENS` | 256 / 1,024 | the `auto` cap on image tokens (above) |
| `KINDI_IMAGE_CACHE_MB` | `256` | memory for encoded images, so that a repeated image is not encoded again |
| `KINDI_IMAGES` | (empty) | `ignore` drops images sent to a model without a tower, instead of answering 400 |
| `KINDI_VISION_DTYPE` | `auto` | the tower's precision on the card: fp16 on Volta and newer, fp32 on older cards, on the CPU and with `KINDI_FAST=0`. `fp32` or `fp16` forces one. |

A request that breaks a limit gets HTTP 400 with the reason. Other requests that get a 400:

- images sent to a model without a tower;
- an image that cannot be decoded.

## The prompt cache

An image works in the prompt cache like the text around it. When a conversation sends the same image again, Kindi
reuses the encoded image and the prompt state, and does not read the image again. The openings and turns that the
cache saves to disk keep only the text before the first image. After a restart, Kindi therefore reads a conversation
with images from its first image on. A running server keeps its last 64 images. If a client continues an older
conversation whose image is gone, the server asks for the image again, and the client must send it.

## Not supported in 1.3

- The Windows ZIP (no PyTorch): image requests get a 400. Use Linux, WSL or Docker.
- Images with decode slots (`--slots`), with tandem mode, and on the two-card engine of the larger models. These
  requests get a 400.
- Qwen3.5 images on the CPU (`KINDI_DEVICE=cpu`). The Bonsai 2B tower runs on the CPU.
- AMD, Intel Arc, Vulkan and Apple: image input has not been tested on them.
- Video.

Text-only requests do not change when a tower is loaded. Kindi's output for them is the same as without image
support, bit for bit.
