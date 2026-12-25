"""kindi-semantics adapter: Inkling-2-Mini experts -> kindi.moe placement policy.

Bridge between the inkling2 GGUF world (kindi.inkling2p.loader.Spec/Loader) and the
shared placement authority (kindi.moe). Three calls:

- spec(gguf):      MoESpec for the 24 stored blocks, expert bytes derived from
                   the real quant mix of the file (NVFP4 blocks 0-19, Q8_0 20-23).
- usage_from_profile: the profiler's expert-profile.npz -> kindi.moe.Usage
                   (pick counts per stored block x expert).
- place:           thin wrapper over kindi.moe.plan for the P4 single-card setup
                   (min_card = n_exp_used, no host budget: everything off-card
                   stays in pinned host mmap, the kindi "host" tier).

CPU-only; nothing here touches the card.
"""
import os

from .. import moe


def profile_path():
    """The expert profile (routing counts, .npz): INK2_EXPERT_PROFILE ("" = none, no card experts), else
    ~/.kindi/expert-profile.npz. The file need not exist: every expert then counts the same."""
    p = os.environ.get("INK2_EXPERT_PROFILE")
    return p if p is not None else os.path.expanduser("~/.kindi/expert-profile.npz")


def arena_cache_dir():
    """The folder of the arena and requantized-expert caches (made if missing): INK2_ARENA_CACHE_DIR, else
    ~/.kindi/arena-cache."""
    d = os.path.expanduser(os.environ.get("INK2_ARENA_CACHE_DIR") or "~/.kindi/arena-cache")
    os.makedirs(d, exist_ok=True)
    return d


# exact packed sizes of the ggml types used by inkling expert stacks,
# per total element count n (mirrors kindi.inkling2p.loader.Loader.raw's size map)
from .loader import Spec as _Spec
GGML_BYTES = dict(_Spec.GGML_BYTES)           # F32/F16/Q8_0/BF16 and the GSQ-RCO standard quants
GGML_BYTES[40] = lambda n: (n // 64) * 36

EXPERT_KEYS = ("ffn_gate_up_exps.weight", "ffn_down_exps.weight")


def spec(gguf_or_spec):
    """MoESpec from a GGUF (path or kindi.gguf.GGUF object).

    Per-expert bytes per stored block ib:
        expert_bytes[ib] = sum over (gate_up, down) of GGML_BYTES[ty](n_elems) / n_exp
    For Inkling-2-M Mini (ne = [2304, 2304, 128] gate_up, [1152, 2304, 128] down):
        NVFP4 (ty 40, blocks 0-19): (2*1152*2304/64)*36 + (1152*2304/64)*36
                                   = 2985984 + 1492992 = 4478976 bytes/expert
        Q8_0  (ty 8,  blocks 20-23): (2*1152*2304/32)*34 + (1152*2304/32)*34
                                   = 5640192 + 2820096 = 8460288 bytes/expert
    (the per-expert F32 alpha vectors are a separate small tensor, not counted).
    Sizes come from the file's own dtypes/shapes; no hardcoded constants.
    """
    if hasattr(gguf_or_spec, "tensors") or hasattr(gguf_or_spec, "kv"):
        from .loader import Spec
        s, g = Spec(gguf_or_spec), gguf_or_spec
    else:
        from ..gguf import GGUF
        from .loader import Spec
        g = GGUF(os.fspath(gguf_or_spec))
        s = Spec(g)
    blocks, _ = s.inventory(g)
    layers, expert_bytes = [], {}
    for ib in sorted(blocks):
        b = 0
        for key in EXPERT_KEYS:
            ne, ty, _ = blocks[ib].get(key, (None, None, None))
            if ne is None:
                continue
            n = 1
            for d in ne:
                n *= d
            b += GGML_BYTES[ty](n) // s.n_exp
        if b:
            layers.append(ib)
            expert_bytes[ib] = b
    if len(layers) != s.loop.n_stored:
        raise ValueError("expected %d stored MoE blocks, found %d" % (s.loop.n_stored, len(layers)))
    return moe.MoESpec(layers, s.n_exp, s.n_exp_used, expert_bytes, shared=False)


def usage_from_profile(npz_path, sp, meta=None):
    """Usage from the profiler's expert-profile.npz.

    Schema (as consumed by inkling2_engine._build_arenas):
        counts:   int64 [n_stored, n_exp] router pick counts
        weights:  accumulated router weights (not used for placement)
        n_tokens: scalar token count of the profiling run
    Missing file -> uniform counts (all experts equally hot), meta["synthetic"]=True.
    """
    m = {"source": "uniform", "synthetic": True}
    m.update(meta or {})
    counts = {il: [1.0] * sp.n_exp for il in sp.layers}
    if npz_path and os.path.exists(npz_path):
        import numpy as np
        d = np.load(npz_path)
        c = d["counts"]
        if c.shape != (len(sp.layers), sp.n_exp):
            raise ValueError("profile counts shape %s != (%d, %d)" % (c.shape, len(sp.layers), sp.n_exp))
        counts = {il: [float(x) for x in c[i]] for i, il in enumerate(sp.layers)}
        m = {"source": os.path.abspath(npz_path), "synthetic": False,
             "n_tokens": int(d["n_tokens"]) if "n_tokens" in d else None}
        m.update(meta or {})
    return moe.Usage(sp, counts=counts, meta=m)


def place(sp, usage, card_bytes):
    """Placement for the P4 single-card setup: card budget in bytes, everything
    else stays in the pinned host mmap (kindi "host" tier), so host_bytes=None."""
    return moe.plan(sp, usage, card_bytes, host_bytes=None, min_card=sp.n_used)


def placement_tiers(pl):
    """(layer, expert, tier) triples of a Placement — the engine's future
    consumption point when it uploads experts per tier."""
    return [(il, e, pl.tier[il][e]) for il in pl.spec.layers for e in range(pl.spec.n_exp)]
