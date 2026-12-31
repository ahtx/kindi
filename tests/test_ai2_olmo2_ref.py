"""Ai2 OLMo 3 (arch olmo2) dense reference: layer structure parity vs an OLMo3 reference (scn-3),
and YaRN / 3:1 sliding-window behaviour (scn-4).

A tiny synthetic olmo2 GGUF is written to a temp dir (2 layers: sliding, full; GQA 4/2; untied head) and
DenseRef is compared, token for token and logit for logit, with a pure-PyTorch OLMo3 implementation written
from Hugging Face's modeling_olmo3.py: post-norm with no pre-norm, full-width q/k RMSNorm, YaRN on full layers,
plain RoPE on sliding layers, window mask on sliding layers.

Run: python -m unittest tests.test_ai2_olmo2_ref
"""
import math
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kindi import dense_ref  # noqa: E402


# ---------------------------------------------------------------- minimal GGUF v3 writer (F32 tensors)
def _w_str(b, s):
    e = s.encode("utf-8")
    b.append(struct.pack("<Q", len(e)) + e)


def _w_val(b, v):
    if isinstance(v, bool):
        b.append(struct.pack("<I", 7) + struct.pack("<?", v))
    elif isinstance(v, str):
        b.append(struct.pack("<I", 8))
        _w_str(b, v)
    elif isinstance(v, int):
        b.append(struct.pack("<Ii", 5, v))
    elif isinstance(v, float):
        b.append(struct.pack("<If", 6, v))
    elif isinstance(v, (list, tuple)):
        if v and isinstance(v[0], str):
            b.append(struct.pack("<IIQ", 9, 8, len(v)))
            for s in v:
                _w_str(b, s)
        elif v and isinstance(v[0], bool):
            b.append(struct.pack("<IIQ", 9, 7, len(v)))
            b.append(struct.pack("<%d?" % len(v), *v))
        elif v and isinstance(v[0], float):
            b.append(struct.pack("<IIQ", 9, 6, len(v)))
            b.append(struct.pack("<%df" % len(v), *v))
        else:
            b.append(struct.pack("<IIQ", 9, 5, len(v)))
            b.append(struct.pack("<%di" % len(v), *v))
    else:
        raise TypeError(type(v))


def write_gguf(path, kv, tensors):
    """tensors: [(name, np.float32 array)]; 2-D arrays are [rows, cols] -> ne = [cols, rows] (fastest first)"""
    head = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kv))]
    for k, v in kv.items():
        _w_str(head, k)
        _w_val(head, v)
    data = b""
    offs = []
    for name, arr in tensors:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        ne = list(a.shape[::-1]) if a.ndim == 2 else [a.shape[0]]
        raw = a.tobytes()
        pad = (-len(data)) % 32
        data += b"\0" * pad
        offs.append((name, ne, len(data)))
        data += raw
    for name, ne, off in offs:
        _w_str(head, name)
        head.append(struct.pack("<I", len(ne)))
        head.append(struct.pack("<%dQ" % len(ne), *ne))
        head.append(struct.pack("<IQ", 0, off))          # type 0 = F32
    header = b"".join(head)
    start = (len(header) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(header + b"\0" * (start - len(header)) + data)


# ---------------------------------------------------------------- tiny OLMo 3 model
CFG = dict(H=16, nh=4, nkv=2, F=24, V=32, L=2, window=4, pattern=[True, False],
           eps=1e-6, rope_base=10000.0, factor=2.0, orig=8, attn_factor=1.3, beta_fast=32.0, beta_slow=1.0)


def make_olmo2(tmp, name="tiny-olmo2.gguf", factor_key="attn_factor", **over):
    c = dict(CFG)
    c.update(over)
    H, nh, nkv, F, V, L = c["H"], c["nh"], c["nkv"], c["F"], c["V"], c["L"]
    hd = H // nh
    rng = np.random.RandomState(7)

    def w(*shape):
        return (rng.randn(*shape).astype(np.float32) * 0.08)

    tensors = [("token_embd.weight", w(V, H)), ("output.weight", w(V, H)), ("output_norm.weight", 1.0 + w(H) * 0.1)]
    for l in range(L):
        p = "blk.%d." % l
        tensors += [
            (p + "attn_q.weight", w(nh * hd, H)), (p + "attn_k.weight", w(nkv * hd, H)),
            (p + "attn_v.weight", w(nkv * hd, H)), (p + "attn_output.weight", w(H, nh * hd)),
            (p + "attn_q_norm.weight", 1.0 + w(nh * hd) * 0.1), (p + "attn_k_norm.weight", 1.0 + w(nkv * hd) * 0.1),
            (p + "ffn_gate.weight", w(F, H)), (p + "ffn_up.weight", w(F, H)), (p + "ffn_down.weight", w(H, F)),
            (p + "post_attention_norm.weight", 1.0 + w(H) * 0.1), (p + "post_ffw_norm.weight", 1.0 + w(H) * 0.1),
        ]
    kv = {
        "general.architecture": "olmo2", "general.name": "Tiny Olmo3",
        "olmo2.block_count": L, "olmo2.context_length": 64, "olmo2.embedding_length": H,
        "olmo2.feed_forward_length": F, "olmo2.attention.head_count": nh, "olmo2.attention.head_count_kv": nkv,
        "olmo2.attention.key_length": hd, "olmo2.rope.dimension_count": hd,
        "olmo2.rope.freq_base": c["rope_base"], "olmo2.rope.scaling.type": "yarn",
        "olmo2.rope.scaling.factor": c["factor"], "olmo2.rope.scaling.original_context_length": c["orig"],
        "olmo2.rope.scaling.%s" % factor_key: c["attn_factor"],
        "olmo2.rope.scaling.yarn_beta_fast": c["beta_fast"], "olmo2.rope.scaling.yarn_beta_slow": c["beta_slow"],
        "olmo2.attention.sliding_window": c["window"],
        "olmo2.attention.sliding_window_pattern": list(c["pattern"]),
        "olmo2.attention.layer_norm_rms_epsilon": c["eps"],
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "dbrx",
        "tokenizer.ggml.tokens": ["t%d" % i for i in range(V)], "tokenizer.ggml.token_type": [1] * V,
    }
    path = os.path.join(tmp, name)
    write_gguf(path, kv, tensors)
    W = {n: torch.from_numpy(np.ascontiguousarray(a)) for n, a in tensors}
    return path, W, c


# ---------------------------------------------------------------- OLMo 3 reference (HF modeling_olmo3.py structure)
def _yarn(base, dim, factor, orig, bf, bs):
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
    keep = 1.0 - ramp
    return (1.0 / (factor * pos)) * (1 - keep) + (1.0 / pos) * keep


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rope(x, pos, inv, mscale):
    ang = (pos[:, None].double() * inv[None, :]).float()
    c, s = (ang.cos() * mscale)[:, None, :], (ang.sin() * mscale)[:, None, :]
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def ref_logits(ids, W, c, pattern=None, prompt_chunks=None):
    """OLMo 3 forward: x = x + post_attention_norm(attn(x)); x = x + post_ffw_norm(mlp(x)); no pre-norm;
    full-width q/k RMSNorm; YaRN (scaled by attention_factor) on full layers, plain RoPE on sliding layers"""
    ids = list(ids)
    H, nh, nkv, L = c["H"], c["nh"], c["nkv"], c["L"]
    hd = H // nh
    pat = c["pattern"] if pattern is None else pattern
    inv_plain = 1.0 / (c["rope_base"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    inv_yarn = _yarn(c["rope_base"], hd, c["factor"], c["orig"], c["beta_fast"], c["beta_slow"])
    x = W["token_embd.weight"][ids]
    T = len(ids)
    pos = torch.arange(T)
    K, Vv = [], []
    for l in range(L):
        p = "blk.%d." % l
        q = _rms(x @ W[p + "attn_q.weight"].T, W[p + "attn_q_norm.weight"], c["eps"]).view(T, nh, hd)
        k = _rms(x @ W[p + "attn_k.weight"].T, W[p + "attn_k_norm.weight"], c["eps"]).view(T, nkv, hd)
        v = (x @ W[p + "attn_v.weight"].T).view(T, nkv, hd)
        local = bool(pat[l])
        inv = inv_plain if local else inv_yarn
        ms = 1.0 if local else c["attn_factor"]
        q, k = _rope(q, pos, inv, ms), _rope(k, pos, inv, ms)
        K.append(k)
        Vv.append(v)
        qh = q.view(T, nh, hd)
        o = torch.empty(T, nh, hd)
        rep = nh // nkv
        for h in range(nh):
            kv = h // rep
            s = torch.einsum("td,sd->ts", qh[:, h], K[l][:, kv]) / math.sqrt(hd)
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            if local:
                mask = mask & (torch.arange(T)[None, :] > (torch.arange(T)[:, None] - c["window"]))
            s = s.masked_fill(~mask, float("-inf"))
            o[:, h] = torch.einsum("ts,sd->td", torch.softmax(s, -1), Vv[l][:, kv])
        a = _rms(o.reshape(T, nh * hd) @ W[p + "attn_output.weight"].T, W[p + "post_attention_norm.weight"], c["eps"])
        x = x + a
        g = x @ W[p + "ffn_gate.weight"].T
        u = x @ W[p + "ffn_up.weight"].T
        f = _rms((F.silu(g) * u) @ W[p + "ffn_down.weight"].T, W[p + "post_ffw_norm.weight"], c["eps"])
        x = x + f
    z = _rms(x[-1], W["output_norm.weight"], c["eps"])
    return z @ W["output.weight"].T


class TestOLMo2Reference(unittest.TestCase):
    """scn-3: the olmo2 family computes the OLMo 3 layer and matches the reference"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="kindi-olmo2-")
        cls.path, cls.W, cls.c = make_olmo2(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_family_registered(self):
        self.assertIn("olmo2", dense_ref.FAMILIES)
        self.assertTrue(dense_ref.supported("olmo2"))

    def test_logits_match_reference(self):
        m = dense_ref.DenseRef(self.path, device="cpu")
        ids = [3, 9, 1]
        got = m.logits(ids)
        ref = ref_logits(ids, self.W, self.c)
        self.assertEqual(tuple(got.shape), (self.c["V"],))
        self.assertLess(float((got - ref).abs().max()), 1e-4)

    def test_greedy_matches_reference(self):
        m = dense_ref.DenseRef(self.path, device="cpu")
        ids = [3, 9, 1]
        got = m.generate(ids, 3)
        want, cur = [], list(ids)
        for _ in range(3):
            t = int(ref_logits(cur, self.W, self.c).argmax())
            want.append(t)
            cur.append(t)
        self.assertEqual(got, want)

    def test_window_pattern_and_yarn_from_gguf(self):
        m = dense_ref.DenseRef(self.path, device="cpu")
        self.assertTrue(m.is_local(0), "layer 0 is sliding (pattern [True, False])")
        self.assertFalse(m.is_local(1), "layer 1 is full attention")
        self.assertEqual(m.window, 4)
        self.assertAlmostEqual(m.rope_scale, 1.3, places=6)
        inv_plain = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float64) / 4))
        self.assertTrue(torch.allclose(m.inv_local, inv_plain))
        self.assertFalse(torch.allclose(m.inv_freq, inv_plain), "full layers use the YaRN frequencies")

    def test_yarn_attn_factor_key_spelling(self):
        p2, _, _ = make_olmo2(self.tmp, "tiny-olmo2-newkeys.gguf", factor_key="yarn_attn_factor")
        m = dense_ref.DenseRef(p2, device="cpu")
        self.assertAlmostEqual(m.rope_scale, 1.3, places=6)


class TestOLMo2WindowAndYarn(unittest.TestCase):
    """scn-4: sliding layers see only the last `window` keys (ring K/V), full layers see all; YaRN at long positions"""

    def test_prompt_beyond_window_matches_reference(self):
        tmp = tempfile.mkdtemp(prefix="kindi-olmo2-win-")
        try:
            path, W, c = make_olmo2(tmp, window=4, orig=8, pattern=[True, False])
            m = dense_ref.DenseRef(path, device="cpu")
            ids = [5, 2, 9, 1, 7, 3, 8, 4, 6, 0, 12, 11]      # T=12 > window 4 and > original_context_length 8
            got = m.logits(ids)
            ref = ref_logits(ids, W, c)
            self.assertLess(float((got - ref).abs().max()), 1e-4)
            # the window actually cuts: with window == T the sliding-layer answer differs
            c2 = dict(c, window=len(ids))
            self.assertGreater(float((got - ref_logits(ids, W, c2)).abs().max()), 1e-6)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_chunked_prefill_through_ring_matches_one_pass(self):
        tmp = tempfile.mkdtemp(prefix="kindi-olmo2-ring-")
        try:
            path, W, c = make_olmo2(tmp, window=4, orig=8, pattern=[True, False])
            m = dense_ref.DenseRef(path, device="cpu")
            ids = [5, 2, 9, 1, 7, 3, 8, 4, 6, 0, 12, 11, 13, 14, 15, 16]
            one = m.logits(ids)
            st = m.new_state()
            m.logits(ids[:5], st, head=False)              # chunks advance the state: ring rows wrap
            m.logits(ids[5:10], st, head=False)
            chunked = m.logits(ids[10:], st)
            self.assertLess(float((one - chunked).abs().max()), 1e-4)
            self.assertLess(float((one - ref_logits(ids, W, c)).abs().max()), 1e-4)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_yarn_scales_only_full_layers(self):
        tmp = tempfile.mkdtemp(prefix="kindi-olmo2-yarn-")
        try:
            path, _, _ = make_olmo2(tmp)
            m = dense_ref.DenseRef(path, device="cpu")
            pos = torch.arange(3)
            x = torch.ones(3, 1, 4)
            plain = m.rope(x, pos, local=True)
            full = m.rope(x, pos, local=False)
            self.assertFalse(torch.allclose(plain, full))
            self.assertAlmostEqual(m.rope_scale, 1.3, places=6)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
