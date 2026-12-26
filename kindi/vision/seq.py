"""A prompt with images -> the engine's inputs: token ids with each image's single <|image_pad|> expanded to its N
rows, the embedding rows that replace them, the multimodal rope positions, and a cache key per image.

The chat template writes <|vision_start|><|image_pad|><|vision_end|> once per image (in message order). expand()
replaces the i-th <|image_pad|> with N_i copies (N_i = the image's merged grid gh x gw), so llama.cpp and Kindi read
the same layout (VALIDATION.md: an image of N rows evaluates N + 2 positions with the two wrapper tokens).

Prompt caching and KV saves key a prefix by its token ids; every image's rows have the same id, so the key must say
which image they hold. cache_ids() replaces each image run with pseudo-ids drawn from the image's digest (outside the
vocabulary: negative numbers), so two prompts that differ only in an image never share that prefix."""
import hashlib

import numpy as np

VISION_START, IMAGE_PAD, VISION_END = 248053, 248056, 248054


class Encoded(object):
    """one encoded image: rows [N, H] (torch), the merged grid (gh, gw) and a digest of its pixels + tower"""
    def __init__(self, rows, grid, digest):
        self.rows, self.grid, self.digest = rows, tuple(grid), digest

    @property
    def n(self):
        return self.grid[0] * self.grid[1]


class Prompt(object):
    def __init__(self, ids, embeds, mpos, segments, images):
        self.ids, self.embeds, self.mpos, self.segments, self.images = ids, embeds, mpos, segments, images

    @property
    def delta(self):
        """slots - rope positions after this prompt (the decode's rope shift)"""
        return len(self.ids) - (int(self.mpos.max()) + 1) if len(self.ids) else 0


def expand(ids, images, pad=IMAGE_PAD):
    """ids with one pad per image, images: [Encoded] in order -> Prompt"""
    from kindi.vision import mrope
    ids = list(ids)
    where = [i for i, t in enumerate(ids) if t == pad]
    if len(where) != len(images):
        raise ValueError("the prompt has %d image placeholders for %d images" % (len(where), len(images)))
    out, embeds, segs, last = [], [], [], 0
    for w, im in zip(where, images):
        if im.rows.shape[0] != im.n:
            raise ValueError("image rows %d do not match its grid %s" % (im.rows.shape[0], im.grid))
        text = ids[last:w]
        out += text
        if text:
            segs.append(len(text))
        embeds.append((len(out), im.rows))
        out += [pad] * im.n
        segs.append(mrope.Image(*im.grid))
        last = w + 1
    tail = ids[last:]
    out += tail
    if tail:
        segs.append(len(tail))
    mpos, _ = mrope.positions(segs)
    return Prompt(out, embeds, mpos, segs, list(images))


def cache_ids(prompt):
    """the prompt's ids with each image run replaced by pseudo-ids from its digest (negative, never a real token)"""
    ids = np.asarray(prompt.ids, np.int64).copy()
    for (start, rows), im in zip(prompt.embeds, prompt.images):
        n = rows.shape[0]
        h = hashlib.sha256(im.digest.encode()).digest()
        seed = int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF
        r = np.random.RandomState(seed % (2 ** 32)).randint(1, 2 ** 62, size=n, dtype=np.int64)
        ids[start:start + n] = -r
    return ids.tolist()


# ------------------------------------------------------------------------------------------------ image ids
# An image's rows can also travel as token ids of their own: negative pseudo-ids that name the image (40 bits of its
# digest) and the row. Every prompt-cache layer then sees an image as ordinary tokens (equal ids = equal image row),
# and the model resolves the ids to the encoded rows (REGISTRY) and the multimodal positions (resolve) when it reads
# them. A chunk may end inside an image: the running rope position stays at the image's start until its last row.
ROW_BITS = 21                     # up to 2,097,151 rows an image
REGISTRY = {}                     # image key -> Encoded (bounded: the oldest entries go first)
REGISTRY_MAX = 64


def image_key(digest):
    return int(hashlib.sha256(digest.encode()).hexdigest()[:10], 16)


def register(im):
    k = image_key(im.digest)
    REGISTRY.pop(k, None)
    REGISTRY[k] = im
    while len(REGISTRY) > REGISTRY_MAX:
        REGISTRY.pop(next(iter(REGISTRY)))
    return k


def image_ids(im):
    """the pseudo-ids of an image's rows (registers it)"""
    k = register(im)
    return [-(1 + (k << ROW_BITS) + i) for i in range(im.n)]


def decode_id(t):
    """a pseudo-id -> (image key, row)"""
    v = -int(t) - 1
    return v >> ROW_BITS, v & ((1 << ROW_BITS) - 1)


def has_image_ids(ids):
    return any(int(t) < 0 for t in ids)


def resolve(ids, r0, pad=IMAGE_PAD):
    """ids (with pseudo-ids), r0 the rope position of the first id -> (ids with pad in place of the pseudo-ids,
    embeds [(start, rows)], mpos int64 [3, T], the rope position after the last id). r0 of a continuation: the
    state's pos - mdelta."""
    import torch
    out, embeds, cols, r = [], [], [], int(r0)
    run_s, run_rows, run_key = None, [], None
    for j, t in enumerate(ids):
        t = int(t)
        if t >= 0:
            out.append(t)
            cols.append((r, r, r))
            r += 1
            continue
        k, i = decode_id(t)
        im = REGISTRY.get(k)
        if im is None:
            from kindi.vision.parts import ImagePartError        # (a 400 for the client, not a server error)
            raise ImagePartError("image %x is not encoded (evicted); send the image again" % k)
        gh, gw = im.grid
        if i >= im.n:
            raise ValueError("image row %d past the image's %d rows" % (i, im.n))
        out.append(pad)
        cols.append((r, r + i // gw, r + i % gw))
        if run_key != k or run_s is None or j != run_s + len(run_rows):
            if run_rows:
                embeds.append((run_s, torch.stack(run_rows)))
            run_s, run_rows, run_key = j, [], k
        run_rows.append(im.rows[i])
        if i == im.n - 1:                                  # the image's last row: the position moves past it
            r += max(gh, gw)
    if run_rows:
        embeds.append((run_s, torch.stack(run_rows)))
    if cols:
        mpos = torch.tensor(cols, dtype=torch.int64).T.reshape(3, len(out))
    else:
        mpos = torch.zeros((3, 0), dtype=torch.int64)
    return out, embeds, mpos, r
