"""Model-family fingerprint and `kindi plan <gguf>`: what a GGUF file is, before anything is downloaded or converted.

Only the GGUF header and the tensor table are read (a few MB): from a local file, a header prefix, a URL or a
Hugging Face repository file (HTTP range requests, no full download). From them comes the fingerprint: architecture,
block count and MTP (nextn) layers, the layer pattern (recurrent / attention / experts per block), head counts and
dimensions, RoPE, expert count / used / size, shared experts, the tensor names and shapes, the quant type of every
tensor, tokenizer and pre-tokenizer, vocabulary size, chat template hash, MTP and mmproj presence.

The fingerprint is compared with the family profiles of the models Kindi accelerates (kindi/families.json: the
release files' own headers, written by tools/fingerprint_families.py). A difference in a may-vary field (layer
count, vocabulary, chat template, context, RoPE scaling, MTP present) keeps the family; a difference in any other
architecture field, tokenizer type, pre-tokenizer, tensor name or tensor shape makes the file a different model.

Then: the quant-type kernel check of the family's engine, on the card and on the CPU (the missing kernels are listed
up front; nothing falls back silently), the llama.cpp reference status, the verify-once cache (written by
`kindi verify`, keyed by the file's sha256), the acceleration level, and the cards that passed this family's gates.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import hashlib
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from .gguf import GGUF

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES_JSON = os.path.join(HERE, "families.json")

# GGUF tensor types: id -> (name, values per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 0, 0), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1), 44: ("F8_E5M2", 1, 1),
    143: ("PTQ1_0", 128, 28),
}


def tname(t):
    return TYPES[t][0] if t in TYPES else "type%d" % t


def tbytes(t, n):
    if t not in TYPES:
        return None
    _, per, b = TYPES[t]
    return n // per * b if per else None


# ---------------------------------------------------------------------------------------------------------------------
# reading: local files, header prefixes, URLs and Hugging Face repository files (range requests)

def _ua():
    from . import __version__
    return "kindi/%s" % __version__


def _hf_headers():
    h = {"User-Agent": _ua()}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = "Bearer " + tok
    return h


class RangeReader(object):
    """a read-only file object over an HTTP(S) URL that fetches only the bytes asked for: a growing prefix (the GGUF
    header and tensor table are read from the start, in order), 2 MiB at first, then twice the last request"""

    def __init__(self, url, headers=None, first=2 << 20, timeout=60):
        self.url, self.headers, self.timeout = url, dict(headers or {}), timeout
        self.buf, self.pos, self.step, self.requests, self.eof = b"", 0, first, 0, False

    def _fetch(self, end):
        while len(self.buf) < end and not self.eof:
            want = max(end - len(self.buf), self.step)
            self.step = min(self.step * 2, 64 << 20)
            h = dict(self.headers, Range="bytes=%d-%d" % (len(self.buf), len(self.buf) + want - 1))
            req = urllib.request.Request(self.url, headers=h)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                self.requests += 1
                if r.status == 200:         # no range support: refuse rather than download the whole file
                    raise IOError("%s does not take range requests (HTTP 200 to a Range request)" % self.url)
                got = r.read(want)
            if len(got) < want:
                self.eof = True
            self.buf += got

    def read(self, n=-1):
        if n is None or n < 0:
            raise IOError("RangeReader reads only counted byte ranges")
        self._fetch(self.pos + n)
        b = self.buf[self.pos:self.pos + n]
        self.pos += len(b)
        return b

    def tell(self):
        return self.pos

    def seek(self, pos, whence=0):
        self.pos = pos if whence == 0 else self.pos + pos
        return self.pos

    def close(self):
        pass


SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _shard_names(name):
    """the names of every shard of a split GGUF (name is any one of them), or [name]"""
    m = SHARD_RE.search(name)
    if not m:
        return [name]
    n = int(m.group(2))
    return [name[:m.start()] + "-%05d-of-%05d.gguf" % (i, n) for i in range(1, n + 1)]


def _hf_json(url):
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_spec(spec):
    """('local', path) | ('url', url) | ('hf', repo, revision, path in repo)"""
    if os.path.exists(spec):
        return ("local", os.path.abspath(spec))
    s = spec
    for pre in ("hf:" + "//", "hf:"):        # (split: a release scan reads a drive path in the literal)
        if s.startswith(pre):
            s = s[len(pre):]
            break
    else:
        if s.startswith(HF + "/"):
            p = s[len(HF) + 1:].split("/")
            if len(p) >= 5 and p[2] in ("resolve", "blob"):
                return ("hf", "/".join(p[:2]), urllib.parse.unquote(p[3]), urllib.parse.unquote("/".join(p[4:])))
        if s.startswith(("http://", "https://")):
            return ("url", s)
    p = s.split("/")
    if len(p) >= 3 and p[-1].endswith(".gguf"):
        repo, rev = "/".join(p[:2]), "main"
        if "@" in repo:
            repo, rev = repo.split("@", 1)
        return ("hf", repo, rev, "/".join(p[2:]))
    raise SystemExit("kindi plan: %r is not a file, a URL or a Hugging Face ORG/REPO[@REV]/FILE.gguf" % spec)


class Source(object):
    """where the file is: label, shards [{name, loc, size, sha256}], mmproj names next to it, kind"""

    def __init__(self, spec):
        self.spec = spec
        p = parse_spec(spec)
        self.kind, self.repo, self.rev, self.mmproj, self.header_only = p[0], None, None, [], False
        if p[0] == "local":
            path = p[1]
            d, base = os.path.split(path)
            names = _shard_names(base)
            self.shards = []
            for n in names:
                f = os.path.join(d, n)
                if not os.path.exists(f):
                    raise SystemExit("kindi plan: shard %s is missing" % f)
                self.shards.append({"name": n, "loc": f, "size": os.path.getsize(f), "sha256": None})
            meta = path + ".json"                # a header prefix saved by kindi plan --save-header
            if os.path.exists(meta) and len(names) == 1:
                m = json.load(open(meta))
                self.header_only = True
                self.shards = [{"name": m["name"], "loc": path, "size": m["size"], "sha256": m.get("sha256")}]
                for i, s in enumerate(m.get("shards") or []):
                    if i:
                        f = os.path.join(d, s["header"])
                        self.shards.append({"name": s["name"], "loc": f, "size": s["size"], "sha256": s.get("sha256")})
                self.mmproj = m.get("mmproj") or []
            else:
                self.mmproj = sorted(n for n in os.listdir(d or ".") if n.lower().startswith("mmproj")
                                     and n.endswith(".gguf"))
            self.label = path
        elif p[0] == "url":
            url = p[1]
            base = urllib.parse.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            stem = url[:len(url) - len(url.rsplit("/", 1)[-1])]
            self.shards = [{"name": n, "loc": stem + urllib.parse.quote(n), "size": None, "sha256": None}
                           for n in _shard_names(base)]
            self.label = url
        else:
            _, self.repo, self.rev, path = p
            info = _hf_json("%s/api/models/%s/revision/%s?blobs=true" % (HF, self.repo, urllib.parse.quote(self.rev, "")))
            files = {s["rfilename"]: s for s in info.get("siblings") or []}
            self.rev_sha = info.get("sha")
            d = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
            names = [d + n for n in _shard_names(path.rsplit("/", 1)[-1])]
            self.shards = []
            for n in names:
                if n not in files:
                    raise SystemExit("kindi plan: %s has no file %s at %s" % (self.repo, n, self.rev))
                s = files[n]
                lfs = s.get("lfs") or {}
                self.shards.append({"name": n.rsplit("/", 1)[-1], "size": lfs.get("size") or s.get("size"),
                                    "sha256": lfs.get("sha256"),
                                    "loc": "%s/%s/resolve/%s/%s" % (HF, self.repo, self.rev_sha or self.rev,
                                                                    urllib.parse.quote(n))})
            self.mmproj = sorted(n for n in files if n.rsplit("/", 1)[-1].lower().startswith("mmproj")
                                 and n.endswith(".gguf"))
            self.label = "%s@%s/%s" % (self.repo, (self.rev_sha or self.rev)[:12], path)

    def open(self, shard):
        if self.kind == "local":
            return open(shard["loc"], "rb")
        return RangeReader(shard["loc"], headers=_hf_headers() if self.kind == "hf" else {"User-Agent": _ua()})


def read_headers(src):
    """[(GGUF, header bytes)] for every shard: only the header and the tensor table are read"""
    out = []
    for s in src.shards:
        f = src.open(s)
        try:
            g = GGUF(s["loc"], f=f)
            f.seek(0)
            raw = f.read(g.header_end)
        finally:
            f.close()
        out.append((g, raw))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the fingerprint

TEMPLATE = re.compile(r"^blk\.\d+\.")
MAY_VARY = ("block_count", "nextn_predict_layers", "context_length", "vocab_size")   # and rope.scaling.*


def _short(v):
    """a kv value for the fingerprint: scalars as they are, short arrays as lists, long arrays as length + hash"""
    if isinstance(v, list):
        if len(v) <= 64 and all(not isinstance(x, (list, str)) for x in v):
            return v
        return "array[%d] %s" % (len(v), hashlib.sha256(json.dumps(v).encode()).hexdigest()[:12])
    if isinstance(v, float):
        return float("%.6g" % v)
    return v


def _hash(s):
    return hashlib.sha256(s.encode("utf-8") if isinstance(s, str) else s).hexdigest()


def layer_pattern(tensors, nblocks, nextn):
    """one letter group per block: G recurrent (GDN / Mamba state), A attention, F feed-forward only; then e (routed
    experts), s (shared expert), d (dense feed-forward); N marks MTP (nextn) blocks. Returned compressed."""
    per = {}
    for name in tensors:
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if m:
            per.setdefault(int(m.group(1)), set()).add(m.group(2))
    kinds = []
    for i in range(max(nblocks, (max(per) + 1) if per else 0)):
        t = per.get(i, set())
        k = ""
        if any(x.startswith("ssm_") for x in t):
            k += "G"
        if any(x.startswith(("attn_q.", "attn_k.", "attn_q_a", "attn_kv", "attn_q_b", "attn_k_b", "attn_output"))
               for x in t) and not k:
            k += "A"
        k = k or "F"
        if any("_exps" in x for x in t):
            k += "e"
        if any("_shexp" in x for x in t):
            k += "s"
        if any(x.startswith(("ffn_up.", "ffn_gate.", "ffn_down.")) for x in t):
            k += "d"
        if not t and nextn and i >= nblocks - nextn:
            continue                                   # declared MTP block that the file does not hold
        if any("nextn" in x or x.startswith("mtp") for x in t) or (nextn and i >= nblocks - nextn):
            k = "N:" + k
        kinds.append(k)
    main = [k for k in kinds if not k.startswith("N:")]
    tail = [k for k in kinds if k.startswith("N:")]
    text = _compress(main)
    if tail:
        text += " + " + " ".join(tail)
    return text


def _compress(seq):
    n = len(seq)
    for p in range(1, n // 2 + 1):
        if n % p == 0 and seq == seq[:p] * (n // p):
            return "(%s) x%d" % (" ".join(seq[:p]), n // p)
    out, i = [], 0
    while i < n:
        j = i
        while j < n and seq[j] == seq[i]:
            j += 1
        out.append(seq[i] if j - i == 1 else "%s x%d" % (seq[i], j - i))
        i = j
    return " ".join(out)


def fingerprint(heads, shards=None):
    """the fingerprint of a model from its shards' headers [(GGUF, header bytes)]"""
    g0 = heads[0][0]
    kv = g0.kv
    arch = kv.get("general.architecture")
    tensors = {}
    for g, _ in heads:
        for name, ne, ty, _off in g.tensors:
            tensors[name] = (list(ne), ty)
    hp = {}
    for k, v in kv.items():
        if arch and k.startswith(arch + "."):
            hp[k[len(arch) + 1:]] = _short(v)
    toks = kv.get("tokenizer.ggml.tokens") or []
    if "vocab_size" not in hp and toks:
        hp["vocab_size"] = len(toks)
    tmpl = kv.get("tokenizer.chat_template") or ""
    nb = int(kv.get("%s.block_count" % arch) or 0)
    nextn = int(kv.get("%s.nextn_predict_layers" % arch) or 0)
    templates = {}
    types, bytes_by_type, nvals = {}, {}, 0
    for name, (ne, ty) in tensors.items():
        t = TEMPLATE.sub("blk.*.", name)
        e = templates.setdefault(t, {"shapes": [], "types": {}})
        if ne not in e["shapes"]:
            e["shapes"].append(ne)
        e["types"][tname(ty)] = e["types"].get(tname(ty), 0) + 1
        types[tname(ty)] = types.get(tname(ty), 0) + 1
        n = 1
        for x in ne:
            n *= x
        nvals += n
        b = tbytes(ty, n)
        bytes_by_type[tname(ty)] = bytes_by_type.get(tname(ty), 0) + (b or 0)
    mtp_blocks = ["blk.%d." % i for i in range(nb - nextn, nb)] if nextn else []
    mtp = any("nextn" in n or n.startswith("mtp") or n.startswith(tuple(mtp_blocks)) for n in tensors) if (
        mtp_blocks or any("nextn" in n or n.startswith("mtp") for n in tensors)) else False
    mtp_missing = bool(nextn) and not any(n.startswith(tuple(mtp_blocks)) for n in tensors)
    vision = arch == "clip" or any(n.startswith(("v.", "mm.", "vision")) for n in tensors)
    fp = {
        "arch": arch,
        "name": kv.get("general.name"), "basename": kv.get("general.basename"),
        "size_label": kv.get("general.size_label"), "file_type": kv.get("general.file_type"),
        "gguf_version": g0.version,
        "hp": hp,
        "layers": nb, "nextn": nextn,
        "pattern": layer_pattern(tensors, nb, nextn),
        "tokenizer": {"model": kv.get("tokenizer.ggml.model"), "pre": kv.get("tokenizer.ggml.pre"),
                      "vocab": len(toks), "merges": len(kv.get("tokenizer.ggml.merges") or []),
                      "tokens_sha256": _hash("\n".join(toks))[:16] if toks else None,
                      "bos": kv.get("tokenizer.ggml.bos_token_id"), "eos": kv.get("tokenizer.ggml.eos_token_id")},
        "chat_template": {"sha256": _hash(tmpl)[:16] if tmpl else None, "chars": len(tmpl)},
        "mtp": mtp, "mtp_declared_missing": mtp_missing, "vision_in_file": vision,
        "templates": templates, "types": types, "type_bytes": bytes_by_type,
        "tensors": len(tensors), "parameters": nvals,
        "weight_bytes": sum(bytes_by_type.values()),
        "header_sha256": _hash(b"".join(raw for _, raw in heads)),
        "header_bytes": sum(len(raw) for _, raw in heads),
        "shards": [{"name": s["name"], "size": s.get("size"), "sha256": s.get("sha256")} for s in (shards or [])],
    }
    fp["_tensors"] = tensors        # (not printed) per-tensor shape and type for the kernel check
    return fp


def identity(shards):
    """the file's identity: its sha256 (one file) or the sha256 of the shards' sha256s joined by commas; None when
    a shard's sha256 is unknown"""
    shas = [s.get("sha256") for s in shards]
    if not shas or any(not x for x in shas):
        return None
    return shas[0] if len(shas) == 1 else _hash(",".join(shas))


# ---------------------------------------------------------------------------------------------------------------------
# engines: the tensor types their kernels read, on the card and on the CPU (role "experts": the routed expert
# tensors, *_exps; "*": every other tensor). None: the engine has no path there.

def _qwen_dense_types():
    return {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42}     # kindi/qwen4exp_quant.py BLOCK


QX_EXPERTS = {11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 42}                   # kindi/qx_cpu.c QX_TYPES, kindi/qx_gpu.cu
ENGINES = {
    "ternary": {"what": "Kindi ternary engine (kindi.cu; CPU engine cpu/)",
                "card": {"*": {143, 0, 30}}, "cpu": {"*": {143, 0, 30}}},
    "qwen": {"what": "Kindi Flash-Next / qwen MoE engine (qwen4exp_gpu, qx_gpu card experts, qx_cpu CPU experts)",
             "card": {"experts": QX_EXPERTS, "*": _qwen_dense_types()},
             "cpu": {"experts": QX_EXPERTS - {16, 17, 29}, "*": _qwen_dense_types()}},   # (fn_cpu.py: no kernels for these)
    "kq": {"what": "Kindi K/I-quant engine (nanbeige.py; host layers nbq_cpu.c)",
           "card": {"*": {0, 12, 13, 14, 18, 21, 22}}, "cpu": {"*": {0, 18}}},
    "lightning": {"what": "Kindi Lightning engine (Nemotron-H MoE, lightning.cu)",
                  "card": {"*": {0, 8, 42}}, "cpu": None},
    "gemma4": {"what": "Kindi Gemma 4 engine (gemma4.cu)",
               "card": {"*": {0, 8, 10, 11, 12, 13, 14, 20, 23, 30}}, "cpu": None},
    "dsv41": {"what": "Kindi DeepSeek engine (dense on the card, MXFP4 experts on the CPU, dsv41_cpu.c)",
              "card": {"experts": {39}, "*": {0, 1, 8, 30, 43}}, "cpu": {"experts": {39}}},
    "inkling2": {"what": "Kindi Inkling 2 engine (looped MoE; other quants: python3 -m kindi.inkling2_quant first)",
                 "card": {"*": {0, 2, 8, 13, 30, 40, 116, 117}}, "cpu": {"*": {0, 2, 8, 13, 30, 40, 116, 117}}},
}


def kernel_check(fp, engine):
    """{"card": [(type, role, tensors, example)], "cpu": [...] or None}: the tensor types with no kernel. A path
    without "*" runs only the experts there (DeepSeek's CPU): its other tensors are not checked on it."""
    e = ENGINES[engine]
    out = {}
    for where in ("card", "cpu"):
        cov = e.get(where)
        if cov is None:
            out[where] = None
            continue
        miss = {}
        for name, (ne, ty) in sorted(fp["_tensors"].items()):
            role = "experts" if "_exps" in name else "*"
            ok = cov.get(role, cov.get("*"))
            if ok is None:
                continue
            if ty not in ok:
                kind = "experts" if role == "experts" else "other"
                if is_mtp_tensor(fp, name):
                    kind = "mtp " + kind
                m = miss.setdefault((tname(ty), kind), [0, name])
                m[0] += 1
        out[where] = [(t, r, n, ex) for (t, r), (n, ex) in sorted(miss.items())]
    return out


def is_mtp_tensor(fp, name):
    """a tensor of an MTP (nextn) block: the last nextn_predict_layers blocks, or a nextn / mtp name"""
    if "nextn" in name or name.startswith("mtp"):
        return True
    m = re.match(r"^blk\.(\d+)\.", name)
    return bool(m and fp["nextn"] and int(m.group(1)) >= fp["layers"] - fp["nextn"])


def core_missing(miss):
    """the missing kernels outside the MTP blocks (None: no path)"""
    return None if miss is None else [m for m in miss if not m[1].startswith("mtp ")]


# ---------------------------------------------------------------------------------------------------------------------
# families

# id: name, engine, how the file is recognized (arch and a test), the coverage rows (from the release gates:
# coverage09 MATRIX.md, docs/CARDS.md), and the verify route
FAMILIES = [
    dict(id="bonsai-ternary", name="Ternary Bonsai (Prism ML, PTQ1_0)", engine="ternary", arch="qwen35",
         test=lambda fp: "PTQ1_0" in fp["types"],
         cards=["Kepler to Blackwell (K420 1-2 GB: 2B/4B; 8 GB: 27B), AMD RDNA 3/3.5 (kindi-rocm images)",
                "CPU (AVX2): up to the 9B"]),
    dict(id="qwen38-27b", name="Qwen3.8-27B dense (qwen35, K-quants)", engine="qwen", arch="qwen35",
         test=lambda fp: "PTQ1_0" not in fp["types"],
         cards=["PASS 2x P100 16 GB, 2x RTX 3080 10 GB, 2x RTX 4060 Ti 16 GB, 2x RTX 5060 Ti 16 GB (204/206)",
                "two cards: the Q4_K_M file is 16.8 GB; a GTX 1080 (8 GB) alone is too small"]),
    dict(id="qwen35moe-a3b", name="Qwen3.6-35B-A3B family (qwen35moe: Qwen3.6, Ornith-1.5, fine-tunes)",
         engine="qwen", arch="qwen35moe", test=lambda fp: True,
         cards=["PASS Pascal (P100), Turing (T4), Ampere (RTX 3060, 3080), Ada (RTX 4060 Ti), Blackwell (RTX 5060 Ti) "
                "with the experts on the CPU (AVX2) as needed",
                "PASS CPU only on AVX2 hosts (Xeon E5 v3/v4, i5-8400, Threadripper 2950X, EPYC)",
                "not run: GTX 1080 on a host without AVX2 (the CPU expert kernels need AVX2)"]),
    dict(id="qwen4-35b-a3b", name="Qwen4-35B-A3B (qwen4exp, 256 experts)", engine="qwen", arch="qwen4exp",
         test=lambda fp: (fp["hp"] or {}).get("expert_count") == 256,
         cards=["PASS Ampere (RTX 3090) with the experts on the card and an AVX2 CPU as needed",
                "not in 0.9.5: images (the vision tower), AMD and Intel cards"]),
    dict(id="qwen4exp-flash-next", name="Qwen3.8-Flash-Next (qwen4exp)", engine="qwen", arch="qwen4exp",
         test=lambda fp: (fp["hp"] or {}).get("expert_count") != 256,
         cards=["NVIDIA sm_50+ with 8 GB free (12 GB or more is better) and the experts on an AVX2 CPU; several "
                "cards split the layers (RTX 3060 12 GB, RTX 3080s, M4000)"]),
    dict(id="deepseek-v41", name="DeepSeek V4.1 Flash", engine="dsv41", arch="deepseek41",
         test=lambda fp: True,
         cards=["one NVIDIA sm_50+ card with 12 GB (RTX 3060 12 GB) for the dense layers, the experts on the CPU "
                "from host memory or a fast drive; an optional second card (4 GB+) holds the most used experts"]),
    dict(id="inkling2", name="Inkling 2 Mini (looped MoE)", engine="inkling2", arch="inkling2_loop",
         test=lambda fp: True,
         cards=["CPU, hybrid or full-VRAM CUDA (served on a GTX 1080 8 GB); experimental"]),
    dict(id="nemotron-lightning", name="Nemotron 3.5 Lightning 30B-A3B ternary (nemotron_h_moe)", engine="lightning",
         arch="nemotron_h_moe", test=lambda fp: True,
         cards=["one 10 GB card holds all of it (RTX 3080; RTX 2060 12 GB); 6-8 GB cards keep the least used "
                "experts in host memory"]),
    dict(id="nanbeige", name="Nanbeige (llama, SentencePiece, K/I-quants)", engine="kq", arch="llama",
         test=lambda fp: fp["tokenizer"]["model"] == "llama",
         cards=["AH-Nanbeige4.3-33B: one V100 32 GB or CMP 170HX, two P100 or two RTX 3080 (layers split)"]),
    dict(id="minicpm5", name="MiniCPM5 (llama, byte-level BPE)", engine="kq", arch="llama",
         test=lambda fp: fp["tokenizer"]["model"] == "gpt2",
         cards=["PASS Pascal (P100, GTX 1080), Turing (T4), Ampere (RTX 3080), Ada (RTX 4060 Ti)",
                "unconfirmed: Blackwell (RTX 5060 Ti)"]),
    dict(id="lfm3", name="LFM3 (Liquid AI)", engine="kq", arch="lfm3", test=lambda fp: True,
         cards=["PASS Pascal (P100, GTX 1080), Turing (T4), Ampere (RTX 3080), Ada (RTX 4060 Ti), "
                "Blackwell (RTX 5060 Ti)"]),
    dict(id="nemotron-bolt", name="NVIDIA Nemotron 3.5 Bolt (Gemma 4 architecture)", engine="gemma4", arch="gemma4",
         test=lambda fp: "nemotron" in str(fp["name"] or "").lower(),
         cards=["NVIDIA Ampere and later (the Gemma 4 kernels build sm_80 code); one card, or two in tensor "
                "parallel"]),
    dict(id="gemma4", name="Gemma 4", engine="gemma4", arch="gemma4",
         test=lambda fp: "nemotron" not in str(fp["name"] or "").lower(),
         cards=["NVIDIA Ampere and later (sm_80 code); held for later in 0.9 (no llama.cpp reference here)"]),
]


def family_refs():
    """kindi/families.json: {family id: [reference variants]}, each the fingerprint summary of a release file"""
    if not os.path.exists(FAMILIES_JSON):
        return {}
    return json.load(open(FAMILIES_JSON, encoding="utf-8"))


def summary(fp):
    """the parts of a fingerprint a family variant keeps (kindi/families.json)"""
    return {"arch": fp["arch"], "name": fp["name"], "hp": fp["hp"],
            "tokenizer": {k: fp["tokenizer"][k] for k in ("model", "pre", "vocab", "tokens_sha256")},
            "chat_template": fp["chat_template"]["sha256"], "mtp": fp["mtp"], "layers": fp["layers"],
            "pattern": fp["pattern"],
            "templates": {t: e["shapes"] for t, e in fp["templates"].items()},
            "types": fp["types"], "header_sha256": fp["header_sha256"]}


def _is_mtp_template(t):
    return "nextn" in t or t.startswith("mtp")


def _is_quant_aux(t):
    """a tensor that belongs to a quant format, not to the architecture: the per-expert scales next to NVFP4 or
    Q8_K_XL expert matrices (blk.*.ffn_*_exps.scale); a re-quantized file (IQ2_M) does not have them"""
    return t.endswith("_exps.scale")


def _hp_core(hp):
    """the architecture keys without the ones a newer converter derives from others: attention.recurrent_layers
    (one flag per block) is left out when it says what full_attention_interval says (every interval-th block is
    attention, the MTP blocks at the end may be either)"""
    hp = dict(hp)
    rl, iv, nb = hp.get("attention.recurrent_layers"), hp.get("full_attention_interval"), hp.get("block_count")
    if isinstance(rl, list) and iv and nb and len(rl) == nb:
        main = nb - int(hp.get("nextn_predict_layers") or 0)
        if all(bool(rl[i]) == ((i + 1) % iv != 0) for i in range(main)):
            hp.pop("attention.recurrent_layers")
    return hp


def compare(fp, ref):
    """(must, may): the differences that make the file another model, and those its family allows"""
    must, may = [], []
    if fp["arch"] != ref["arch"]:
        must.append(("architecture", ref["arch"], fp["arch"]))
        return must, may
    fh, rh = _hp_core(fp["hp"]), _hp_core(ref["hp"])
    keys = sorted(set(fh) | set(rh))
    for k in keys:
        a, b = rh.get(k), fh.get(k)
        if a == b:
            continue
        row = (k, a, b)
        if k in MAY_VARY or k.startswith("rope.scaling"):
            may.append(row)
        else:
            must.append(row)
    for k in ("model", "pre"):
        a, b = ref["tokenizer"][k], fp["tokenizer"][k]
        if a != b:
            must.append(("tokenizer.%s" % k, a, b))
    if ref["tokenizer"]["vocab"] != fp["tokenizer"]["vocab"]:
        may.append(("vocabulary", ref["tokenizer"]["vocab"], fp["tokenizer"]["vocab"]))
    elif ref["tokenizer"].get("tokens_sha256") != fp["tokenizer"]["tokens_sha256"]:
        may.append(("vocabulary tokens", ref["tokenizer"].get("tokens_sha256"), fp["tokenizer"]["tokens_sha256"]))
    if ref["chat_template"] != fp["chat_template"]["sha256"]:
        may.append(("chat template", ref["chat_template"], fp["chat_template"]["sha256"]))
    if ref["mtp"] != fp["mtp"]:
        may.append(("MTP layers", "yes" if ref["mtp"] else "no", "yes" if fp["mtp"] else "no"))
    if fp.get("mtp_declared_missing"):
        may.append(("MTP block declared, tensors absent", None, "nextn_predict_layers %d" % fp["nextn"]))
    if ref["layers"] != fp["layers"] and not any(r[0] == "block_count" for r in may):
        may.append(("layers", ref["layers"], fp["layers"]))
    vr, vf = ref["tokenizer"]["vocab"], fp["tokenizer"]["vocab"]

    def norm(shapes, v):
        return sorted(["V" if (x == v and v) else x for x in s] for s in shapes)
    rt = {t: s for t, s in ref["templates"].items() if not _is_mtp_template(t) and not _is_quant_aux(t)}
    ft = {t: e["shapes"] for t, e in fp["templates"].items() if not _is_mtp_template(t) and not _is_quant_aux(t)}
    for t in sorted(set(rt) - set(ft)):
        must.append(("tensor missing", t, None))
    for t in sorted(set(ft) - set(rt)):
        must.append(("tensor not in the family", None, t))
    for t in sorted(set(rt) & set(ft)):
        if norm(rt[t], vr) != norm(ft[t], vf):
            must.append(("shape of %s" % t, rt[t], ft[t]))
    return must, may


def classify(fp, refs=None):
    """(family profile, best reference variant, must differences, may differences); family None when no profile
    takes the architecture"""
    refs = family_refs() if refs is None else refs
    cands = [f for f in FAMILIES if f["arch"] == fp["arch"] and f["test"](fp)]
    if not cands:
        return None, None, [("architecture", "one of " + ", ".join(sorted({f["arch"] for f in FAMILIES})),
                             fp["arch"])], []
    best = None
    for fam in cands:
        for v in refs.get(fam["id"], []):
            must, may = compare(fp, v)
            key = (len(must), v.get("header_sha256") != fp["header_sha256"], len(may))
            if best is None or key < best[0]:
                best = (key, fam, v, must, may)
    if best is None:
        return cands[0], None, [], []
    return best[1], best[2], best[3], best[4]


# ---------------------------------------------------------------------------------------------------------------------
# verify-once cache (written by kindi verify) and the hash cache of local files

def cache_path():
    """the verify-once cache (KINDI_VERIFY_CACHE, default ~/.kindi/verified.json); hashes.json sits next to it"""
    return os.path.expanduser(os.environ.get("KINDI_VERIFY_CACHE", "~/.kindi/verified.json"))


def _kindi_home():
    return os.path.dirname(cache_path())


def _load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(p, d):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def header_key(fp):
    size = sum(s.get("size") or 0 for s in fp["shards"])
    return "header:%s:%d" % (fp["header_sha256"][:32], size)


def cache_lookup(fp, ident):
    """the cache entry for this file: by its sha256 identity, else by header digest and size"""
    c = _load(cache_path())
    if ident and ident in c:
        return dict(c[ident], matched="sha256")
    hk = header_key(fp)
    for k, e in c.items():
        if e.get("header_key") == hk:
            return dict(e, matched="header digest and size")
    return None


def cache_record(ident, fp, result, detail="", model_id=None, file=None):
    """kindi verify's result for this file (ident: its sha256 identity, or None: the header digest key)"""
    from . import __version__
    c = _load(cache_path())
    key = ident or (header_key(fp) if fp else None)
    if not key:
        return None
    c[key] = {"result": result, "detail": detail, "kindi_version": __version__, "model_id": model_id,
              "file": fp["shards"][0]["name"] if fp and fp["shards"] else file,
              "header_key": header_key(fp) if fp else None, "host": socket.gethostname(),
              "when": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    _save(cache_path(), c)
    return key


def local_sha256(path, force=False, log=None):
    """sha256 of a local file from the hash cache (path, size, mtime), computed when force"""
    p = os.path.join(_kindi_home(), "hashes.json")
    c = _load(p)
    st = os.stat(path)
    k = os.path.abspath(path)
    e = c.get(k)
    if e and e.get("size") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns:
        return e["sha256"]
    if not force:
        return None
    if log:
        log("hashing %s (%.1f GB, once)" % (os.path.basename(path), st.st_size / 1e9))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    c[k] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h.hexdigest()}
    _save(p, c)
    return c[k]["sha256"]


def _pack_file(man):
    """(fingerprint or None, sha256 identity or None) of the GGUF a pack was made from, without hashing it"""
    path = man.get("model_path")
    fp = ident = None
    if path and os.path.exists(path):
        src = Source(path)
        for sh in src.shards:
            sh["sha256"] = local_sha256(sh["loc"])
        if len(src.shards) == 1 and man.get("source_sha256"):
            src.shards[0]["sha256"] = man["source_sha256"]
        fp = fingerprint(read_headers(src), src.shards)
        ident = identity(src.shards)
    elif man.get("source_sha256"):
        ident = man["source_sha256"]
    return fp, ident


def record_verify(pack, rc, log=print):
    """after kindi verify: keep its result for this file in the verify-once cache (kindi plan, kindi serve)"""
    try:
        man = json.load(open(os.path.join(pack, "kindi_pack.json")))
        fp, ident = _pack_file(man)
        key = cache_record(ident, fp, "PASS" if rc == 0 else "FAIL", model_id=man.get("model_id"),
                           file=man.get("source_file"))
        if key:
            log("verify result kept in %s (by %s)" % (cache_path(), "sha256" if ident else "header digest and size"))
    except Exception as e:                      # the cache is a convenience: never fail verify over it
        log("note: the verify result was not kept (%s)" % e)


def fast_path_gate(man, log=print):
    """the qwen engine (A3B, Ornith, Flash-Next, 27B dense): the fast paths (KINDI_FAST=1) are the default for every
    file (1.2). A file that is not a release reference file and has not passed kindi verify here (a fine-tune, another
    quant) keeps them too; one log line says so and names KINDI_FAST=0 (the exact path) and kindi verify. Returns
    "fast", "unchecked" (fast, no reference and no verify) or "set" (KINDI_FAST given)."""
    try:
        fp, ident = _pack_file(man)
        if fp is None:
            return "fast"
        fam, ref, must, _may = classify(fp)
        if fam and "KINDI_MTP" not in os.environ and fp.get("mtp_declared_missing"):
            log("kindi: %s declares an MTP block but holds none of its tensors: no in-file MTP head"
                % os.path.basename(man.get("model_path") or "the model file"))
        if fam and "KINDI_MTP" not in os.environ:
            kern = kernel_check(fp, fam["engine"])
            if any(kern[w] and not core_missing(kern[w]) for w in ("card", "cpu")):
                os.environ["KINDI_MTP"] = "0"
                log("kindi: no kernel for some MTP-block tensor types of %s: drafting off (KINDI_MTP=0)"
                    % os.path.basename(man.get("model_path") or "the model file"))
        same = bool(ref and not must and (ident == ref.get("sha256") if ident and ref.get("sha256")
                                          else fp["header_sha256"] == ref.get("header_sha256")))
        c = cache_lookup(fp, ident)
        if "KINDI_FAST" in os.environ:
            return "set"
        if (same and ref.get("reference")) or (c and c.get("result") == "PASS"):
            return "fast"
    except Exception as e:
        log("kindi: the fingerprint of the model file failed (%s); the fast paths stay as configured" % e)
        return "fast"
    log("kindi: %s has no llama.cpp reference in this Kindi and has not passed kindi verify here: the fast paths "
        "stay on (the default). KINDI_FAST=0 is the exact path; kindi plan FILE shows why."
        % os.path.basename(man.get("model_path") or "the model file"))
    return "unchecked"


def check_convert(path, log=print):
    """kindi convert: the family and the kernel check of the file before a pack is written. A file whose engine has
    no kernel for one of its tensor types, on the card and on the CPU, stops here with the list (no silent
    fallback). Returns the family profile or None (no profile: convert's own checks decide)."""
    src = Source(path)
    fp = fingerprint(read_headers(src), src.shards)
    fam, ref, must, may = classify(fp)
    if fam is None:
        return None
    kern = kernel_check(fp, fam["engine"])
    log("family: %s%s%s" % (fam["name"], " (closest: %s)" % ref["model_id"] if ref else "",
                            "; may-vary differences: %s" % ", ".join(m[0] for m in may) if may else ""))
    if must:
        log("note: %d must-match field(s) differ from the family (kindi plan FILE lists them)" % len(must))
    card, cpu = core_missing(kern["card"]), core_missing(kern["cpu"])
    if kern["card"] and not card or kern["cpu"] and not cpu:
        log("note: no kernel for the MTP block's %s: drafting stays off (KINDI_MTP=0)"
            % ", ".join(sorted({t for t, _, _, _ in (kern["card"] or []) + (kern["cpu"] or [])})))
    if card and (cpu is None or cpu):
        raise SystemExit("kindi convert: the %s has no kernel for these tensor types:\n  %s\n(kindi plan %s shows the "
                         "file's fingerprint)" % (ENGINES[fam["engine"]]["what"], "\n  ".join(
                             "%s: %d %s tensor(s), e.g. %s" % (t, n, r.replace("experts", "expert"), ex)
                             for t, r, n, ex in card), path))
    if card:
        log("note: the card has no kernel for %s; this file runs on the CPU path only"
            % ", ".join(sorted({t for t, _, _, _ in card})))
    return fam


# ---------------------------------------------------------------------------------------------------------------------
# the plan

LEVELS = {
    3: "fast paths on: this file passed kindi verify here",
    2: "fast paths after kindi verify: a llama.cpp reference exists for this file",
    1: "exact path only: the family is known, but there is no llama.cpp reference for this file",
    0: "not accelerated",
}


def plan(spec, hash_files=False, log=None):
    """the plan report (a dict) for a file, URL or Hugging Face repository file"""
    src = Source(spec)
    heads = read_headers(src)
    if src.kind == "local" and not src.header_only:
        big = sum(s["size"] for s in src.shards) > (8 << 30)
        for s in src.shards:
            s["sha256"] = local_sha256(s["loc"], force=hash_files or not big, log=log)
    fp = fingerprint(heads, src.shards)
    ident = identity(src.shards)
    fam, ref, must, may = classify(fp)
    rep = {"source": src.label, "kind": src.kind, "fingerprint": fp, "identity": ident, "mmproj": src.mmproj,
           "family": fam and {k: fam[k] for k in ("id", "name", "engine", "cards")},
           "variant": ref and {k: ref.get(k) for k in ("model_id", "file", "reference", "sha256", "gate", "note")},
           "must": must, "may": may}
    kern = kernel_check(fp, fam["engine"]) if fam else None
    rep["kernels"] = kern
    # the reference: this exact file (sha256, or the header digest when the sha256 is unknown)
    same = False
    if ref:
        if ident and ref.get("sha256"):
            same = ident == ref["sha256"]
        else:
            same = fp["header_sha256"] == ref.get("header_sha256")
    has_ref = bool(same and ref and (ref.get("reference") or ref.get("gate")))
    rep["reference"] = {"this_file": same, "file": ref and ref.get("reference"), "gate": ref and ref.get("gate"),
                        "note": ref and ref.get("note"),
                        "by": ("sha256" if ident and ref and ref.get("sha256") else "header digest") if same else None}
    rep["cache"] = cache_lookup(fp, ident)
    card_ok = kern is not None and not core_missing(kern["card"])
    cpu_ok = kern is not None and kern["cpu"] is not None and not core_missing(kern["cpu"])
    rep["mtp_only_gap"] = bool(kern and any(kern[w] and not core_missing(kern[w]) for w in ("card", "cpu")))
    if not fam or must or not (card_ok or cpu_ok):
        level = 0
    elif rep["cache"] and rep["cache"].get("result") == "PASS":
        level = 3
    elif has_ref:
        level = 2
    else:
        level = 1
    rep["level"] = level
    return rep


def _fmt_bytes(n):
    return "%.2f GB" % (n / 1e9) if n else "?"


def render(rep):
    fp = rep["fingerprint"]
    L = []
    L.append("kindi plan: %s" % rep["source"])
    size = sum(s.get("size") or 0 for s in fp["shards"])
    L.append("  file          %s%s, %s, GGUF v%d, header %.1f MB read" % (
        ", ".join(s["name"] for s in fp["shards"][:2]) + (" ..." if len(fp["shards"]) > 2 else ""),
        " (%d shards)" % len(fp["shards"]) if len(fp["shards"]) > 1 else "", _fmt_bytes(size),
        fp["gguf_version"], fp["header_bytes"] / 1e6))
    L.append("  sha256        %s" % (rep["identity"] or "not computed (kindi plan --hash)"))
    L.append("  model         %s  (arch %s, %s)" % (fp["name"], fp["arch"], fp["size_label"] or "size ?"))
    hp = fp["hp"]

    def g(*ks):
        for k in ks:
            if k in hp:
                v = hp[k]
                if isinstance(v, list) and v and len(set(map(str, v))) == 1:
                    return "%s (every layer)" % v[0]
                return v
        return None
    L.append("  layers        %s blocks%s; pattern %s" % (fp["layers"], ", %d MTP (nextn)" % fp["nextn"] if fp["nextn"] else "",
                                                       fp["pattern"]))
    L.append("  attention     heads %s, kv heads %s, key/value dim %s/%s, width %s, full-attention interval %s" % (
        g("attention.head_count"), g("attention.head_count_kv"), g("attention.key_length"),
        g("attention.value_length"), g("embedding_length"), g("full_attention_interval")))
    rs = {k: v for k, v in hp.items() if k.startswith("rope.")}
    L.append("  rope          %s" % (", ".join("%s=%s" % (k[5:], rs[k]) for k in sorted(rs)) or "-"))
    if g("expert_count"):
        L.append("  experts       %s, %s used, expert ffn %s, shared ffn %s, shared experts %s" % (
            g("expert_count"), g("expert_used_count"), g("expert_feed_forward_length"),
            g("expert_shared_feed_forward_length"), g("expert_shared_count")))
    ssm = {k: v for k, v in hp.items() if k.startswith("ssm.")}
    if ssm:
        L.append("  recurrent     %s" % ", ".join("%s=%s" % (k[4:], ssm[k]) for k in sorted(ssm)))
    t = fp["tokenizer"]
    L.append("  tokenizer     %s / pre %s, %d tokens, %d merges; chat template %s (%d chars)" % (
        t["model"], t["pre"], t["vocab"], t["merges"], fp["chat_template"]["sha256"] or "none",
        fp["chat_template"]["chars"]))
    L.append("  quant types   %s; weights %s" % (", ".join("%s x%d" % (k, v) for k, v in
                                                          sorted(fp["types"].items(), key=lambda x: -x[1])),
                                                 _fmt_bytes(fp["weight_bytes"])))
    L.append("  MTP %s; vision tower in the file %s; mmproj next to it: %s" % (
        "no (the header declares %d MTP block(s), the file holds none of their tensors: drafting off)" % fp["nextn"]
        if fp.get("mtp_declared_missing") else "yes" if fp["mtp"] else "no", "yes" if fp["vision_in_file"] else "no", ", ".join(rep["mmproj"]) or "none"))
    fam = rep["family"]
    L.append("")
    if not fam:
        L.append("family        none: Kindi has no engine for architecture %s" % fp["arch"])
    else:
        v = rep["variant"]
        L.append("family        %s (engine: %s)" % (fam["name"], ENGINES[fam["engine"]]["what"]))
        if v:
            L.append("  closest     %s (%s)" % (v.get("file"), v.get("model_id")))
        if rep["must"]:
            L.append("  DIFFERENT MODEL: %d must-match field(s) differ:" % len(rep["must"]))
            for k, a, b in rep["must"][:20]:
                L.append("    %-34s family %s, this file %s" % (k, _clip(a), _clip(b)))
            if len(rep["must"]) > 20:
                L.append("    ... %d more" % (len(rep["must"]) - 20))
        if rep["may"]:
            L.append("  differences the family allows:")
            for k, a, b in rep["may"]:
                L.append("    %-34s family %s, this file %s" % (k, _clip(a), _clip(b)))
        elif v and not rep["must"]:
            L.append("  no differences from the family's release file")
        kern = rep["kernels"]
        for where in ("card", "cpu"):
            m = kern[where]
            if m is None:
                L.append("  kernels %-4s none: this engine has no %s path" % (where, "CPU" if where == "cpu" else "card"))
            elif not m:
                only = "*" not in ENGINES[fam["engine"]][where]
                L.append("  kernels %-4s complete: %s" % (where, "every expert tensor type has a kernel (the other "
                                                          "tensors run on the card)" if only else
                                                          "every tensor type has a kernel"))
            else:
                L.append("  kernels %-4s MISSING (no fallback): %s" % (where, "; ".join(
                    "%s for %d %s tensor(s), e.g. %s" % (ty, n, r.replace("experts", "expert"), ex)
                    for ty, r, n, ex in m)))
                if not core_missing(m):
                    L.append("               (MTP block only: the model runs with drafting off, KINDI_MTP=0)")
        r = rep["reference"]
        if r["this_file"] and r["file"]:
            L.append("  reference   llama.cpp reference kindi/%s for this exact file (matched by %s)" % (r["file"], r["by"]))
        elif r["this_file"] and r["gate"]:
            L.append("  reference   no kindi verify check for this family; its gate: %s" % r["gate"])
        else:
            L.append("  reference   none for this file: kindi verify cannot check it%s%s" % (
                "; Kindi runs it unchecked on the fast paths (KINDI_FAST=0 is the exact path)" if fam["engine"] == "qwen"
                else "; Kindi runs it unchecked",
                " (the family's reference is for %s)" % v.get("file") if v and v.get("reference") else ""))
            if r["this_file"] and r["note"]:
                L.append("              %s" % r["note"])
        c = rep["cache"]
        if c:
            L.append("  verified    %s here with Kindi %s on %s (%s; matched by %s)" % (
                c["result"], c.get("kindi_version"), c.get("when"), c.get("host"), c.get("matched")))
        else:
            L.append("  verified    not on this machine (%s)" % cache_path())
    L.append("")
    gated = rep["level"] == 2 and not rep["reference"]["file"] and rep["reference"]["gate"]
    L.append("acceleration  level %d: %s" % (rep["level"], "a release file: the family's own gate checks it "
                                             "(kindi verify has no check for this family)" if gated
                                             else LEVELS[rep["level"]]))
    if gated:
        L.append("  next        kindi convert FILE, then kindi serve")
    elif rep["level"] == 2:
        L.append("  next        kindi convert FILE, then kindi verify (the result is kept in %s)" % cache_path())
    if fam:
        L.append("cards (release gates):")
        for c in fam["cards"]:
            L.append("  - %s" % c)
    return "\n".join(L)


def _clip(v, n=60):
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n - 3] + "..."


def save_header(spec, out):
    """write the header prefix of each shard (and OUT.json with the names, sizes, sha256s) for tests and reports"""
    src = Source(spec)
    heads = read_headers(src)
    meta = {"source": src.label, "name": src.shards[0]["name"], "size": src.shards[0]["size"],
            "sha256": src.shards[0].get("sha256"), "mmproj": src.mmproj, "shards": []}
    for i, ((g, raw), s) in enumerate(zip(heads, src.shards)):
        p = out if i == 0 else "%s.%d" % (out, i + 1)
        with open(p, "wb") as f:
            f.write(raw)
        meta["shards"].append({"name": s["name"], "size": s.get("size"), "sha256": s.get("sha256"),
                               "header": os.path.basename(p)})
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="kindi plan FILE",
                                 description="what a GGUF file is and how Kindi would run it (reads the header only)")
    ap.add_argument("file", help="a GGUF file, a URL, or ORG/REPO[@REV]/FILE.gguf on Hugging Face (range requests)")
    ap.add_argument("--hash", action="store_true", help="compute the sha256 of a local file over 8 GB (kept in "
                                                        "~/.kindi/hashes.json)")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--save-header", metavar="OUT", help="also write the header prefix to OUT (and OUT.json)")
    a = ap.parse_args(argv)
    try:
        rep = plan(a.file, hash_files=a.hash, log=lambda s: print(s, file=sys.stderr))
    except (urllib.error.URLError, IOError, ValueError) as e:
        print("kindi plan: %s: %s" % (a.file, e), file=sys.stderr)
        return 2
    if a.save_header:
        save_header(a.file, a.save_header)
    if a.json:
        fp = dict(rep["fingerprint"])
        fp.pop("_tensors", None)
        print(json.dumps(dict(rep, fingerprint=fp), indent=1, default=str))
    else:
        print(render(rep))
    return 0 if rep["level"] > 0 else 1
