"""GPT-2 BPE tokenizer straight from the DeepSeek-V4 GGUF (tokenizer.ggml.*).

The GGUF stores the full vocab and merge ranks, so no external tokenizer files are
needed. Pre-tokenization uses the GPT-2 pattern (the exact `joyai-llm` splitter may
differ slightly; merges are only applied inside a pre-token, so text round-trips).

    from kindi.dsv4_tokenizer import Tokenizer
    tok = Tokenizer(path)
    ids = tok.encode("Hello world")
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kindi.gguf import GGUF


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tokenizer:
    def __init__(self, path):
        g = GGUF(path)
        kv = g.kv
        self.tokens = list(kv["tokenizer.ggml.tokens"])
        self.types = list(kv.get("tokenizer.ggml.token_type", [1] * len(self.tokens)))
        merges = kv["tokenizer.ggml.merges"]
        self.ranks = {}
        for i, m in enumerate(merges):
            a, b = m.split(" ", 1)
            self.ranks[(a, b)] = i
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.id = {t: i for i, t in enumerate(self.tokens)}
        self.pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE)

    def _bpe(self, word):
        syms = list(word)
        if len(syms) < 2:
            return syms
        while True:
            best = None
            bi = -1
            for i in range(len(syms) - 1):
                r = self.ranks.get((syms[i], syms[i + 1]))
                if r is not None and (best is None or r < best):
                    best = r
                    bi = i
            if bi < 0:
                break
            syms[bi:bi + 2] = [syms[bi] + syms[bi + 1]]
        return syms

    def encode(self, text, bos=False):
        ids = []
        for m in self.pat.finditer(text):
            piece = "".join(self.b2u[b] for b in m.group(0).encode("utf-8"))
            for s in self._bpe(piece):
                ids.append(self.id[s])
        if bos:
            ids = [0] + ids
        return ids

    def decode(self, ids):
        s = "".join(self.tokens[int(i)] for i in ids if self.types[int(i)] < 3)
        return bytes(self.u2b.get(c, 63) for c in s).decode("utf-8", errors="replace")


if __name__ == "__main__":
    import sys
    tok = Tokenizer(sys.argv[1] if len(sys.argv) > 1 else
                    r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
    text = sys.argv[2] if len(sys.argv) > 2 else "The history of the Roman Empire spans more than a thousand years."
    ids = tok.encode(text)
    print("ids:", ids)
    print("roundtrip:", tok.decode(ids) == text, repr(tok.decode(ids)))
