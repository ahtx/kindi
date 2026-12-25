"""Inkling-2-Mini's pre-tokenizer (GGUF tokenizer.ggml.pre "inkling2"), the pattern of its tokenizer.json:

  [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
  | [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
  | \\p{N}{1,3} | ' '?[^\\s\\p{L}\\p{N}]+[\\r\\n/]* | \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+

It differs from the Qwen3.5 pattern in kindi.tokenizer (one digit per piece, no contraction suffix on words):
numbers split in groups of up to three digits ("call_01" -> "call", "_", "01"), which llama.cpp does too."""
from ..lightning_tokenizer import _alt1, _alt2, _cat, _other, _pre

_CONTR = ("'s", "'t", "'m", "'d", "'re", "'ve", "'ll")


def _contraction_end(text, e):
    for c in _CONTR:
        if text[e:e + len(c)].lower() == c:
            return e + len(c)
    return e


def pretoken(text):
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        starts = (i + 1, i) if _pre(c) else (i,)
        e = -1
        for alt in (_alt1, _alt2):
            for j in starts:
                e = alt(text, j)
                if e > 0:
                    break
            if e > 0:
                break
        if e > 0:
            e = _contraction_end(text, e)
            out.append(text[i:e])
            i = e
            continue
        if _cat(c) == "N":
            e = i + 1
            while e < n and e - i < 3 and _cat(text[e]) == "N":
                e += 1
            out.append(text[i:e])
            i = e
            continue
        j = i + 1 if (c == " " and i + 1 < n and _other(text[i + 1])) else i
        if j < n and _other(text[j]):
            k = j
            while k < n and _other(text[k]):
                k += 1
            while k < n and text[k] in "\r\n/":
                k += 1
            out.append(text[i:k])
            i = k
            continue
        if c.isspace():
            k = i
            while k < n and text[k].isspace():
                k += 1
            last = -1
            for q in range(i, k):
                if text[q] in "\r\n":
                    last = q
            if last >= 0:
                e = last + 1
            elif k == n:
                e = k
            elif k - 1 > i:
                e = k - 1
            else:
                e = k
            out.append(text[i:e])
            i = e
            continue
        out.append(c)
        i += 1
    return out
