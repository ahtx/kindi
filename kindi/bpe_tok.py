"""Byte-level BPE tokenizers for GGUF files whose pre-tokenizer is a Llama-3-style pattern: MiniCPM5 (GGUF pre
"minicpm5") and LFM3 (GGUF pre "lfm2"). Token-for-token equal to llama.cpp on the same file (kindi verify checks the
ids of every reference prompt).

The patterns, from the models' tokenizer.json files (no `regex` dependency: the alternation is reproduced by hand,
first alternative that matches at each position, greedy):

    P(n) = (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\\r\\n\\p{L}\\p{N}]?\\p{L}+ | \\p{N}{1,n} | ' '?[^\\s\\p{L}\\p{N}]+[\\r\\n]*
           | \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+

- lfm2:     P(3), and a piece that is itself in the vocabulary is one token (ignore_merges).
- minicpm5: two splits in sequence: \\p{N}{1,3} first (digit runs in groups of 3 from the left, isolated), then P(inf)
            on every piece of the first split. Lookahead stops at the end of a piece, so "a  1" gives "a", "  ", "1"
            here and "a", " ", " ", "1" under P(3).

Unlike the Qwen3.5 pattern (kindi/tokenizer.py), \\p{L} is letters only: a combining mark (category M) is "other"
here. Text is split on the control and user-defined tokens (types 3 and 4) first."""
import re

from . import fasttok as _fasttok
from .tokenizer import _B2U, _cat, bpe, gpt2_bytes


def _is_l(ch):
    return _cat(ch) == "L"


def _is_n(ch):
    return _cat(ch) == "N"


def _is_other(ch):
    return not ch.isspace() and _cat(ch) not in ("L", "N")


def pretoken(text, ndig=3):
    """the pieces of text under P(ndig); ndig 0 = unlimited (\\p{N}+)"""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "'" and i + 1 < n:                       # 1 contractions (case-insensitive)
            if text[i:i + 3].lower() in ("'re", "'ve", "'ll"):
                out.append(text[i:i + 3])
                i += 3
                continue
            if text[i:i + 2].lower() in ("'s", "'t", "'m", "'d"):
                out.append(text[i:i + 2])
                i += 2
                continue
        j = None                                          # 2 [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_l(c):
            j = i
        elif not _is_n(c) and c not in "\r\n" and i + 1 < n and _is_l(text[i + 1]):
            j = i + 1
        if j is not None:
            k = j
            while k < n and _is_l(text[k]):
                k += 1
            out.append(text[i:k])
            i = k
            continue
        if _is_n(c):                                      # 3 \p{N}{1,ndig}
            k = i
            while k < n and _is_n(text[k]) and (ndig == 0 or k - i < ndig):
                k += 1
            out.append(text[i:k])
            i = k
            continue
        j = i + 1 if (c == " " and i + 1 < n and _is_other(text[i + 1])) else i
        if _is_other(text[j]):                            # 4 ' '?[^\s\p{L}\p{N}]+[\r\n]*
            k = j
            while k < n and _is_other(text[k]):
                k += 1
            while k < n and text[k] in "\r\n":
                k += 1
            out.append(text[i:k])
            i = k
            continue
        if c.isspace():
            k = i
            while k < n and text[k].isspace():
                k += 1
            last = -1                                     # 5 \s*[\r\n]+
            for q in range(i, k):
                if text[q] in "\r\n":
                    last = q
            if last >= 0:
                out.append(text[i:last + 1])
                i = last + 1
                continue
            if k == n:                                    # 6 \s+(?!\S)
                out.append(text[i:k])
                i = k
                continue
            if k - 1 > i:
                out.append(text[i:k - 1])
                i = k - 1
                continue
            out.append(text[i:k])                         # 7 \s+
            i = k
            continue
        out.append(c)
        i += 1
    return out


def _digit_split(text):
    """\\p{N}{1,3}, isolated: digit groups and the text between them"""
    out = []
    i, n, s = 0, len(text), 0
    while i < n:
        if _is_n(text[i]):
            if s < i:
                out.append(text[s:i])
            k = i
            while k < n and _is_n(text[k]) and k - i < 3:
                k += 1
            out.append(text[i:k])
            i = s = k
        else:
            i += 1
    if s < n:
        out.append(text[s:])
    return out


PRE_ALIAS = {"deepseek-r1-qwen": "qwen2"}


class BPETokenizer(object):
    def __init__(self, kv):
        self.pre = kv.get("tokenizer.ggml.pre", "")
        # DeepSeek-R1-Distill-Qwen ("deepseek-r1-qwen"): its tokenizer.json has Qwen2.5's split pattern
        self.pre = PRE_ALIAS.get(self.pre, self.pre)
        if self.pre not in ("minicpm5", "lfm2", "llama-bpe", "qwen2", "dbrx"):
            raise ValueError("no Kindi tokenizer for the GGUF pre-tokenizer %r" % self.pre)
        self.vocab = kv["tokenizer.ggml.tokens"]
        self.types = kv["tokenizer.ggml.token_type"]
        self.sid = {s: i for i, s in enumerate(self.vocab)}
        self.ranks = {}
        for r, m in enumerate(kv["tokenizer.ggml.merges"]):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        self.ignore_merges = self.pre in ("lfm2", "llama-bpe")   # dbrx (OLMo 3): no ignore_merges flag in its tokenizer.json
        self.bos = kv.get("tokenizer.ggml.bos_token_id")
        self.eos = int(kv.get("tokenizer.ggml.eos_token_id", 2))
        self.add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", False))
        whole = [s for s, t in zip(self.vocab, self.types) if t in (3, 4)]
        self.special = set(whole)
        self.split_re = re.compile("(" + "|".join(re.escape(s) for s in sorted(whole, key=len, reverse=True)) + ")")
        self.u2b = {v: k for k, v in _B2U.items()}
        self.cache = {}

    def pieces(self, text):
        if self.pre == "minicpm5":
            return [p for part in _digit_split(text) for p in pretoken(part, 0)]
        return pretoken(text, 1 if self.pre == "qwen2" else 3)   # Qwen2/3 split digits one by one, Llama 3 in threes

    def _plain(self, text):
        out = []
        for w in self.pieces(text):
            ids = self.cache.get(w)
            if ids is None:
                b = gpt2_bytes(w)
                if self.ignore_merges and b in self.sid:
                    ids = [self.sid[b]]
                else:
                    ids = [self.sid[p] for p in bpe(b, self.ranks)]
                if len(self.cache) < 200000:
                    self.cache[w] = ids
            out.extend(ids)
        return out

    def encode(self, text, special=True, add_bos=None):
        nat = _fasttok.native_for(self, "bpe", len(text)) if type(text) is str else None
        if nat is not None:
            want = self.add_bos if add_bos is None else add_bos
            r = nat.encode(text, bool(special), int(self.bos) if want and self.bos is not None else -1)
            if r is not None:
                return r
        out = [int(self.bos)] if (self.add_bos if add_bos is None else add_bos) and self.bos is not None else []
        parts = self.split_re.split(text) if special else [text]
        for k, part in enumerate(parts):
            if not part:
                continue
            if k % 2 and special:
                out.append(self.sid[part])
                continue
            out.extend(self._plain(part))
        return out

    def decode_bytes(self, i):
        s = self.vocab[i]
        if self.types[i] in (3, 4, 5):
            return s.encode("utf-8")
        if all(ch in self.u2b for ch in s):
            return bytes(self.u2b[ch] for ch in s)
        return s.encode("utf-8")

    def decode(self, ids):
        return b"".join(self.decode_bytes(i) for i in ids).decode("utf-8", errors="replace")
