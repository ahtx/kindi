"""Kindi's server on the Vulkan engine (backend "kindi_vulkan", experimental): the Lightning backend
(kindi/lightning_gen.py: the GGUF chat template, thinking, tool calls, sampling, prompt reuse) over an adapter that gives
the Vulkan Ternary-Bonsai engine (kindi/vk/bonsai.py) its interface. The weights stay in the GGUF;
`kindi vulkan pack MODEL.gguf [DIR]` writes the pack manifest that `kindi serve` reads.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os

import numpy as np

from ..lightning_gen import LightningBackend


class _NumpyCP(object):
    """the two cupy calls LightningBackend makes on a full-vocabulary fallback"""
    flatnonzero = staticmethod(np.flatnonzero)
    asnumpy = staticmethod(np.asarray)


class VkEngine(object):
    """the interface of lightning.Engine over vk.bonsai.Model: pos, ctx, logits, reset, prefill, step, snapshot,
    restore, candidates, generate"""

    def __init__(self, path, ctx, log=print, model=None):
        if model is None:
            from .bonsai import Model
            dev = os.environ.get("KINDI_VULKAN_DEVICE") or None
            model = Model(path, ctx=ctx, device=int(dev) if dev and dev.isdigit() else dev, log=log)
        self.m = model
        self.ctx = model.ctx
        self.cp = _NumpyCP
        self.pos = 0
        self._lg = None
        self.expect = None
        self._snap = None

    @property
    def logits(self):
        """the logits of the last token (read back from the card on first use)"""
        if self._lg is None:
            m = self.m
            self._lg = m.dev.download(m.logits, np.float32, m.V)
        return self._lg

    def reset(self):
        self.m.reset()
        self.pos, self.expect, self._lg = 0, None, None

    def prefill(self, ids, start):
        """Read ids at position start and return the greedy next token."""
        if start == 0:
            self.reset()
        if self.m.pos != start:
            raise RuntimeError("vulkan: prefill at %d, the engine is at %d" % (start, self.m.pos))
        out = self.m.prefill(list(ids))
        self.pos = self.m.pos
        self._lg = None
        self.expect = int(out[-1])
        return self.expect

    def step(self, tok=None):
        tok = self.expect if tok is None else int(tok)
        top = self.m.forward([tok])
        self.pos = self.m.pos
        self._lg = None
        self.expect = int(top[-1])
        return self.expect

    def snapshot(self, edited=False):
        """a copy of the Gated DeltaNet and conv states at self.pos"""
        old = self._snap
        self._snap = (self.m.save_states(old[0] if old else None), self.pos)

    def restore(self, edited=False):
        snap, pos = self._snap
        self.m.load_states(snap)
        self.m.pos = self.pos = pos
        self.expect, self._lg = None, None

    def candidates(self, w):
        z = self.logits
        idx = np.flatnonzero(z >= z.max() - w)
        if idx.size > 4096:
            return None
        return idx.astype(np.int64), z[idx].astype(np.float64)

    def generate(self, ids, n):
        out = [self.prefill(ids, 0)]
        while len(out) < n:
            out.append(self.step(out[-1]))
        return out


class VulkanBackend(LightningBackend):
    name = "Kindi"

    def __init__(self, man, cfg, log=print, engine=None):
        from ..gguf import GGUF
        from ..lightning_tokenizer import LightningTokenizer
        from .. import lightning_gen as _lg
        self.log = log
        self.path = man["model_path"]
        self.tok = LightningTokenizer(GGUF(self.path).kv, user_defined=True)
        self.tok.tokens = self.tok.vocab
        self.name = man.get("model_id") or "Kindi"
        self.stop_ids = {self.tok.eos} | {i for i, t in enumerate(self.tok.types) if t == 3}
        self.im_start = self.tok.sid[_lg.IM_START]
        self.translate = None
        self.eng = engine or VkEngine(self.path, int(cfg["ctx"]), log)
        self.cached = []
        self.snap = []
        log("%s on the Vulkan engine (experimental): ctx %d" % (self.name, self.eng.ctx))

    def health_extra(self):
        """/health: the Vulkan card (the server's own fields assume CUDA and would say cpu)"""
        m = getattr(self.eng, "m", None)
        dev = getattr(m, "dev", None)
        if dev is None:
            return {"device": "vulkan"}
        return {"device": "vulkan", "gpu_name": str(dev.name), "gpu_total_mib": round(dev.vram() / 1048576.0),
                "vulkan_shader": "int dot product" if getattr(m, "dotv", False) else "plain integer"}


def pack(argv):
    """kindi vulkan pack MODEL.gguf [DIR]: the manifest of a pack that runs a Ternary-Bonsai GGUF in place on the
    Vulkan engine"""
    from ..gguf import GGUF
    if not argv or argv[0].startswith("-"):
        print("usage: kindi vulkan pack MODEL.gguf [PACK_DIR]  (default PACK_DIR: MODEL.gguf.vulkan)")
        return 2
    path = os.path.abspath(argv[0])
    out = os.path.abspath(argv[1]) if len(argv) > 1 else path + ".vulkan"
    kv = GGUF(path).kv
    if kv.get("general.architecture") != "qwen35" or "prism.hadamard.block_size" not in kv:
        raise SystemExit("kindi vulkan pack: the Vulkan engine runs Ternary-Bonsai (qwen35, PTQ1_0) GGUF files")
    os.makedirs(out, exist_ok=True)
    from .. import __version__
    man = {"kindi_version": __version__, "backend": "kindi_vulkan", "model": kv.get("general.name"),
           "model_id": None, "source_file": os.path.basename(path), "model_path": path,
           "context_length": kv.get("qwen35.context_length")}
    with open(os.path.join(out, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    print("pack %s: %s on the Vulkan engine (the weights stay in %s); kindi serve --pack %s" % (
        out, man["model"], path, out))
    return 0
