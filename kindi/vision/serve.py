"""Image input in a serving backend: find and load the model's tower, encode a request's images, and put their rows
into the prompt's token ids as pseudo-ids (kindi/vision/seq.py), so the prompt caches and the engines' reads take them
as ordinary tokens.

The tower file: KINDI_MMPROJ, else the pack manifest's "mmproj", else one mmproj*.gguf beside the model file whose
projection width matches the model. KINDI_NO_VISION=1 (serve --no-vision) does not load it. A request with images to
a model without a tower is refused (400) unless KINDI_IMAGES=ignore, which keeps the old behaviour (the template's
placeholder token is read without the image).

Token budget of an image (detail): "low" 256 language-model tokens; "auto" KINDI_IMAGE_MAX_TOKENS (default 1,024, or
256 on a card under 6 GB or without fp16 tensor cores); "high" up to 16,384, at most half of the context."""
import glob
import hashlib
import os
import time

from kindi.vision import parts as V
from kindi.vision import preprocess as P
from kindi.vision import seq as S


NEEDS_TORCH = ("image input needs PyTorch, which is not installed on this server (the Windows ZIP serves text only in "
               "1.3); see docs/IMAGES.md")
NEEDS_PILLOW = "image input needs Pillow (pip install \"Pillow>=12.1\"), which is not installed on this server; see docs/IMAGES.md"


class Unavailable(object):
    """a tower file is configured but cannot run here (no PyTorch): image requests get a 400 that says why; text
    requests are unchanged"""
    def __init__(self, path, reason):
        self.path, self.reason = path, reason


def _have_torch():
    import importlib.util
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def _have_pillow():
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    return True


class NoTower(V.ImagePartError):
    pass


def _tower_kv(path):
    """the GGUF metadata of an mmproj file with a vision encoder, else None. Reads only the header, without PyTorch:
    the search runs at every start of a Qwen3.5 / Bonsai server, also on hosts without PyTorch (the CUDA 10.2 image,
    the Windows ZIP)."""
    from kindi.gguf import GGUF
    try:
        kv = GGUF(path).kv
    except Exception:  # noqa: BLE001 - a short or foreign file named *mmproj*.gguf is not a tower
        return None
    return kv if kv.get("general.architecture") == "clip" and kv.get("clip.has_vision_encoder") else None


def find_mmproj(model_path, man=None, width=None):
    p = os.environ.get("KINDI_MMPROJ") or (man or {}).get("mmproj")
    if p:
        return p if os.path.exists(p) else None
    d = os.path.dirname(os.path.abspath(model_path))
    found = []
    for f in sorted(glob.glob(os.path.join(d, "*mmproj*.gguf"))):
        kv = _tower_kv(f)
        if kv is None:
            continue
        if width is None or kv.get("clip.vision.projection_dim") == width:
            found.append(f)
    return found[0] if len(found) == 1 else None


class Vision(object):
    def __init__(self, path, device=None, ctx=None, log=print, source=None):
        import torch
        from kindi.vision import cache, gpu, mmproj
        t0 = time.time()
        self.path, self.log, self.ctx = path, log, ctx
        self.T = mmproj.load(path)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tower = gpu.GpuTower(self.T, device)
        self.cache = cache.EncodedCache()
        self.tid = cache.tower_id(self.T, self.tower.opt)
        dv = self.tower.dev
        small = dv.type != "cuda" or torch.cuda.get_device_properties(dv).total_memory < 6e9 or \
            torch.cuda.get_device_capability(dv)[0] < 7
        self.auto_tokens = int(os.environ.get("KINDI_IMAGE_MAX_TOKENS", "256" if small else "1024"))
        log("vision: tower loaded from %s (%s): %s on %s (%s), %.0f MB, %.1f s; images up to %d tokens (auto)" % (
            path, source or "given", self.T.describe(), dv, str(self.tower.dtype).replace("torch.", ""),
            self.tower.nbytes() / 2 ** 20, time.time() - t0, self.auto_tokens))

    def budget(self, detail):
        if detail == "low":
            return 256
        if detail == "high":
            hi = 16384
            if self.ctx:
                hi = min(hi, max(64, self.ctx // 2))
            return hi
        return self.auto_tokens

    def _prepared(self, ref):
        try:
            img = P.decode(ref.data)
        except P.ImageError as e:
            raise V.ImagePartError(str(e))
        mx = P.budget_pixels(self.budget(ref.detail), self.T.patch_size, self.T.merge)
        try:
            return P.prepare(img, max_px=max(P.MIN_PIXELS, mx), patch=self.T.patch_size, merge=self.T.merge)
        except P.ImageError as e:                 # (a 400 for the client, as a decode error is)
            raise V.ImagePartError(str(e))

    def count(self, ref):
        """the image's language-model token count, without the tower (prompt checks and /tokenize run outside the
        card thread)"""
        img = self._prepared(ref)
        u = self.T.patch_size * self.T.merge
        return (img.shape[0] // u) * (img.shape[1] // u)

    def encode(self, ref):
        """ImageRef -> seq.Encoded"""
        img = self._prepared(ref)

        def run(im):
            return self.tower.encode_image(im)
        e, g, hit = self.cache.encode(self.tid, img, run)
        h = hashlib.sha256(img.tobytes()).hexdigest()[:16]
        return S.Encoded(e, g, "%s:%dx%d:%s" % (self.tid, img.shape[1], img.shape[0], h))


def load_for(model_path, man=None, device=None, ctx=None, width=None, log=print):
    """the backend's Vision, or None (no tower file, or KINDI_NO_VISION=1)"""
    if os.environ.get("KINDI_NO_VISION", "0") == "1":
        return None
    try:
        p = find_mmproj(model_path, man, width)
    except Exception as e:  # noqa: BLE001 - the tower search must not stop the text model
        log("vision: the tower search failed (%s); serving text only" % e)
        return None
    if not p:
        return None
    if not _have_torch():
        log("vision: the tower %s is configured, but PyTorch is not installed: image requests get a 400, text works "
            "(docs/IMAGES.md)" % p)
        return Unavailable(p, NEEDS_TORCH)
    if not _have_pillow():
        log("vision: the tower %s is configured, but Pillow is not installed: image requests get a 400, text works "
            "(docs/IMAGES.md)" % p)
        return Unavailable(p, NEEDS_PILLOW)
    source = ("KINDI_MMPROJ" if os.environ.get("KINDI_MMPROJ") else
              "the pack's mmproj" if (man or {}).get("mmproj") else "found beside the model file")
    try:
        return Vision(p, device=device, ctx=ctx, log=log, source=source)
    except Exception as e:  # noqa: BLE001 - a broken tower must not stop the text model
        log("vision: the tower %s did not load (%s); serving text only" % (p, e))
        return None


def request_images(vision, messages, model_name="this model", check=False):
    """the encoded images of a request, in order ([] for none); check: their token counts only (ints; the tower does
    not run). Raises ImagePartError (400) for bad parts, and NoTower for images to a model without a tower
    (KINDI_IMAGES=ignore: [] instead)."""
    if not V.has_images(messages):
        return []
    if isinstance(vision, Unavailable):
        if os.environ.get("KINDI_IMAGES", "") == "ignore":
            return []
        raise V.ImagePartError(vision.reason)
    if vision is None:
        if os.environ.get("KINDI_IMAGES", "") == "ignore":
            return []
        raise NoTower("model %s has no image input (no mmproj loaded)" % model_name)
    if check:
        return [vision.count(r) for _, _, r in V.collect(messages)]
    out = [vision.encode(r) for _, _, r in V.collect(messages)]
    if vision.tower.dev.type == "cuda":
        import torch
        torch.cuda.empty_cache()        # the encode's activations: back to the card for the engine's prompt read
    return out


def put_images(ids, images, pad=S.IMAGE_PAD):
    """replace the i-th pad of the prompt ids with the i-th image's pseudo-ids (an int: that many pads, for a
    prompt check)"""
    if not images:
        return list(ids)
    where = [i for i, t in enumerate(ids) if t == pad]
    if len(where) != len(images):
        raise V.ImagePartError("the prompt has %d image placeholders for %d images" % (len(where), len(images)))
    out, last = [], 0
    for w, im in zip(where, images):
        out += ids[last:w] + ([pad] * im if isinstance(im, int) else S.image_ids(im))
        last = w + 1
    return out + list(ids[last:])
