"""Multimodal rotary positions of the language model (GGUF rope.dimension_sections, e.g. [11, 11, 10, 0]).

Every token gets three ids (t, h, w). Text: t = h = w = the running position. An image of gh x gw merged tokens
that starts at position p: t = p, h = p + row, w = p + col; the position after it is the largest id used + 1, so
p + max(gh, gw) (Qwen2-VL: "incrementing the maximum position ID of the preceding modality by one"). A two-frame or
video input of nt temporal steps also gives t = p + step, and the next position is p + max(nt, gh, gw).

The rotary frequencies (rope.dimension_count / 2 of them, 32 for 64 dims) are shared out among t, h and w by the
sections. Qwen3-VL "interleaves the t, h and w components across the embedding dimensions"; the pattern is not in
the paper, so the assignment is a named choice:
  "interleaved"  frequency i goes to axis i mod 3 (t, h, w, t, h, w, ...); a full axis passes its turn on
  "chunked"      the first sections[0] frequencies to t, the next sections[1] to h, then w (Qwen2-VL style)
For text all three ids are equal, so every assignment gives the same angles as the plain one-axis rope; only image
tokens tell them apart (a parity sweep against the reference picks one).

The engines' decode needs only a rope position apart from the cache slot: after the images, slot s rotates by
position s - delta (delta = tokens so far - next position)."""
import numpy as np
import torch

ASSIGN = ("interleaved", "chunked")


class Image(object):
    """an image (or a two-frame input) in a token sequence: gh x gw merged tokens over nt temporal steps"""
    def __init__(self, gh, gw, nt=1):
        self.gh, self.gw, self.nt = int(gh), int(gw), int(nt)

    @property
    def n(self):
        return self.gh * self.gw * self.nt

    def __repr__(self):
        return "Image(%d, %d%s)" % (self.gh, self.gw, ", nt=%d" % self.nt if self.nt != 1 else "")


def positions(segments, start=0):
    """segments: ints (text runs) and Image objects, in order -> (int64 [3, T], next position).
    start: the position of the first token (a continuation after a cached prefix)."""
    parts, p = [], int(start)
    for s in segments:
        if isinstance(s, Image):
            t, i, j = np.meshgrid(np.arange(s.nt), np.arange(s.gh), np.arange(s.gw), indexing="ij")
            parts.append(np.stack([p + t.ravel(), p + i.ravel(), p + j.ravel()]))
            p += max(s.nt, s.gh, s.gw)
        else:
            n = int(s)
            if n < 0:
                raise ValueError("negative text run")
            if n:
                r = np.arange(p, p + n)
                parts.append(np.stack([r, r, r]))
                p += n
    pos = np.concatenate(parts, 1) if parts else np.zeros((3, 0), np.int64)
    return torch.from_numpy(pos.astype(np.int64)), p


def delta(segments):
    """tokens - next position: the shift between cache slots and rope positions after these segments"""
    pos, nxt = positions(segments)
    return pos.shape[1] - nxt


def axis_of_freq(sections, n_freq, assign="interleaved"):
    """int64 [n_freq]: 0 (t), 1 (h) or 2 (w) for every rotary frequency"""
    sec = [int(x) for x in list(sections)[:3]]
    if sum(sec) != n_freq:
        raise ValueError("sections %s do not add up to %d frequencies" % (sec, n_freq))
    if assign == "chunked":
        return torch.tensor([0] * sec[0] + [1] * sec[1] + [2] * sec[2], dtype=torch.int64)
    if assign != "interleaved":
        raise ValueError("assign=%r: one of %s" % (assign, ", ".join(ASSIGN)))
    left, out, a = list(sec), [], 0
    for _ in range(n_freq):
        while left[a] == 0:
            a = (a + 1) % 3
        out.append(a)
        left[a] -= 1
        a = (a + 1) % 3
    return torch.tensor(out, dtype=torch.int64)


def angles(pos3, inv_freq, axis):
    """pos3 int64 [3, T], inv_freq [n_freq] (float64 preferred), axis [n_freq] -> float64 [T, n_freq]"""
    p = pos3.to(torch.float64)[axis]                     # [n_freq, T]: each frequency's own axis
    return (p * inv_freq.to(torch.float64)[:, None]).T


def rope_mpos(x, pos3, inv_freq, axis, rope_dim):
    """the half-rotation rope (Kindi's _rope layout: dims i and i + rope_dim/2 pair up, dims past rope_dim pass
    through) with per-axis positions. x [T, heads, hd] -> same."""
    a = angles(pos3, inv_freq, axis).to(x.dtype)
    cos, sin = torch.cos(a)[:, None, :], torch.sin(a)[:, None, :]
    half = rope_dim // 2
    x1, x2, rest = x[..., :half], x[..., half:rope_dim], x[..., rope_dim:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)
