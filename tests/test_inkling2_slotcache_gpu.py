"""Tests for Inkling-2 unified in-graph LRU expert slot cache, CUDA decode graphs in gpu_pinned
mode, and gpu_pinned DSpark speculative decoding (KINDI_INKLING_SLOT_CACHE).

Verifies on a real CUDA card (e.g. Tesla P4):
  1. In-graph slot cache (KINDI_INKLING_SLOT_CACHE=1, with CUDA graphs active) matches baseline
     gpu_pinned output across prefill + decode and records both slot hits and misses.
  2. Heavy LRU eviction stress (16 slots + extra reserve forcing >1,000 cold experts) restores
     evicted experts' live pointer tables cleanly and emits identical greedy tokens.
  3. GPU DSpark drafter attaches cleanly in gpu_pinned mode with slot cache and emits identical
     greedy tokens via generate_spec_gpu() vs plain generate().
"""
import json
import os
import subprocess
import sys
import unittest

MODEL = os.environ.get("KINDI_INKLING_MODEL", "/mnt/nvme-inking/ab-upstream/AH-Inkling-2-Mini-IQ2_M.gguf")
DSPARK = os.environ.get("KINDI_INKLING_DRAFT", "/mnt/nvme-inking/inking/dspark-Inkling-2-Mini-Q8_0.gguf")


def _cuda_ready():
    if not os.path.isfile(MODEL):
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _run_case(env_extra, mode="plain", max_new=32, ctx=4096):
    """Run one Engine case in a clean subprocess so CUDA memory is fully reclaimed between cases."""
    code = f"""
import json, time
from kindi.inkling2 import Engine
from kindi.inkling2_tokenizer import Inkling2Tokenizer
MODEL = {MODEL!r}
DSPARK = {DSPARK!r}
mode = {mode!r}
eng = Engine(MODEL, ctx={ctx}, log=lambda *a: None, drafter=(DSPARK if mode == "dspark" else None))
tok = Inkling2Tokenizer(eng.gguf.kv)
ids = [int(t) for t in tok.encode("Count from one to twenty in words: one, two, three,")]
try:
    if mode == "dspark":
        plain = eng.generate(ids, max_new={max_new})
        eng.attach_dspark_gpu(DSPARK)
        eng.generate_spec_gpu(ids, max_new=8, k=3)
        t0 = time.perf_counter()
        spec, st = eng.generate_spec_gpu(ids, max_new={max_new}, k=3, return_stats=True)
        dt = time.perf_counter() - t0
        print(json.dumps({{"plain": plain, "spec": spec, "spec_stats": st, "slot": eng.slot_cache_stats(), "tok_s": len(spec)/dt}}))
    else:
        eng.generate(ids, max_new=4)
        t0 = time.perf_counter()
        toks = eng.generate(ids, max_new={max_new})
        dt = time.perf_counter() - t0
        print(json.dumps({{"toks": toks, "slot": eng.slot_cache_stats(), "tok_s": len(toks)/dt}}))
finally:
    eng.close()
"""
    env = dict(os.environ, **env_extra)
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1]
    return json.loads(out)


@unittest.skipUnless(_cuda_ready(), "requires CUDA GPU and Inkling-2-Mini GGUF (KINDI_INKLING_MODEL)")
class SlotCacheGpuTests(unittest.TestCase):
    def test_01_slot_cache_matches_baseline_and_tracks_hits(self):
        """In-graph slot cache with CUDA decode graphs matches baseline tokens and records hits/misses."""
        base = _run_case({"KINDI_INKLING_SLOT_CACHE": "0"}, max_new=32)
        slot = _run_case({"KINDI_INKLING_SLOT_CACHE": "1"}, max_new=32)
        self.assertIsNone(base["slot"])
        self.assertIsNotNone(slot["slot"])
        self.assertGreater(slot["slot"]["hits"], 0, "expected slot cache hits: %r" % (slot["slot"],))
        self.assertEqual(slot["toks"], base["toks"], "slot cache tokens differed from baseline")

    def test_02_heavy_lru_eviction_stress_is_exact(self):
        """With only 16 slots and extra reserve forcing >1,000 cold experts, constant LRU evictions
        must restore evicted experts cleanly and emit identical greedy tokens."""
        ref = _run_case({"KINDI_INKLING_SLOT_CACHE": "128"}, max_new=24)
        ev = _run_case({"KINDI_INKLING_SLOT_CACHE": "16", "KINDI_INKLING2_PINNED_RESERVE_MIB": "2400"}, max_new=24)
        self.assertIsNotNone(ev["slot"])
        self.assertGreater(ev["slot"]["misses"], 64, "expected heavy LRU evictions: %r" % (ev["slot"],))
        self.assertEqual(ev["toks"], ref["toks"], "heavy-eviction tokens differed from reference")

    @unittest.skipUnless(os.path.isfile(DSPARK), "requires DSpark GGUF (KINDI_INKLING_DRAFT)")
    def test_03_gpu_pinned_dspark_speculative_is_lossless(self):
        """DSpark drafter attaches on GPU in gpu_pinned mode with slot cache and emits identical greedy tokens."""
        res = _run_case({"KINDI_INKLING_SLOT_CACHE": "1"}, mode="dspark", max_new=32)
        self.assertEqual(res["spec"], res["plain"], "gpu_pinned DSpark tokens differed from plain greedy")
        self.assertGreater(res["spec_stats"]["passes"], 0)


if __name__ == "__main__":
    unittest.main()
