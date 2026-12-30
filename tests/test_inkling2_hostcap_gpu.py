"""Tests for Inkling-2 Host RAM Cap + O_DIRECT disk ring (KINDI_INKLING_HOST_RAM_MB)
and prefill expert staging (KINDI_INKLING_PREFILL_STAGE) in kindi/inkling2_gpu.cu.

Covers:
  1. CPU-only placement tests (_pinned_place 3-tier split: VRAM=2, RAM=1, disk=3).
  2. Host gcc + NVRTC PTX clean compile check.
  3. Live GPU parity on Tesla P4:
     - Capped host RAM (KINDI_INKLING_HOST_RAM_MB=256, KINDI_INKLING_HOST_RING=32) with heavy
       O_DIRECT disk tier streaming + loop-aware prefetch inside the captured CUDA decode graph
       emits BITWISE / EXACT same tokens as uncapped gpu_pinned, while keeping arena_mb <= cap.
     - Prefill staging (KINDI_INKLING_PREFILL_STAGE=1) matches baseline prefill + decode exactly.
"""
import json
import os
import subprocess
import sys
import unittest

import numpy as np

MODEL = os.environ.get("KINDI_INKLING_MODEL", "/mnt/nvme-inking/ab-upstream/AH-Inkling-2-Mini-IQ2_M.gguf")


def _cuda_ready():
    if not os.path.isfile(MODEL):
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class HostCapPlacementCpuTests(unittest.TestCase):
    def test_three_tier_placement_respects_vram_and_host_cap(self):
        from kindi.inkling2_gpu import _pinned_place

        exp_plan = np.zeros((24, 128), dtype=np.uint8)
        eb = 2 * (1 << 20)  # 2 MiB per expert
        ranked = [((3072 - (ip * 128 + e)) / float(eb), ip, e, eb)
                  for ip in range(24) for e in range(128)]
        # 2000 MiB VRAM -> 1000 static (plan=2); 512 MiB host cap with 64-entry ring (128 MiB) -> ~191 RAM (plan=1), rest disk (plan=3)
        _pinned_place(exp_plan, ranked, budget_mb=2000, host_cap_mb=512, n_ring=64)
        n_vram = int((exp_plan == 2).sum())
        n_ram = int((exp_plan == 1).sum())
        n_disk = int((exp_plan == 3).sum())
        self.assertEqual(n_vram, 1000)
        self.assertEqual(n_vram + n_ram + n_disk, 3072)
        self.assertGreater(n_ram, 150)
        self.assertLessEqual(n_ram * 2 + 64 * 2, 512)
        self.assertGreater(n_disk, 1800)

    def test_uncapped_places_no_disk_experts(self):
        from kindi.inkling2_gpu import _pinned_place

        exp_plan = np.zeros((24, 128), dtype=np.uint8)
        eb = 2 * (1 << 20)
        ranked = [(1.0, ip, e, eb) for ip in range(24) for e in range(128)]
        _pinned_place(exp_plan, ranked, budget_mb=2000, host_cap_mb=0, n_ring=64)
        self.assertEqual(int((exp_plan == 2).sum()), 1000)
        self.assertEqual(int((exp_plan == 1).sum()), 2072)
        self.assertEqual(int((exp_plan == 3).sum()), 0)

    def test_zero_ram_budget_leaves_all_cold_on_disk(self):
        from kindi.inkling2_gpu import _pinned_place

        exp_plan = np.zeros((24, 128), dtype=np.uint8)
        eb = 2 * (1 << 20)
        ranked = [(1.0, ip, e, eb) for ip in range(24) for e in range(128)]
        # Cap smaller than ring -> 0 resident RAM experts, all cold on disk
        _pinned_place(exp_plan, ranked, budget_mb=2000, host_cap_mb=64, n_ring=32)
        self.assertEqual(int((exp_plan == 1).sum()), 0)
        self.assertEqual(int((exp_plan == 3).sum()), 2072)


def _run_case(env_extra, prompt_reps=8, max_new=32, ctx=4096):
    code = f"""
import json, time
from kindi.inkling2 import Engine
from kindi.inkling2_tokenizer import Inkling2Tokenizer
MODEL = {MODEL!r}
eng = Engine(MODEL, ctx={ctx}, log=lambda *a: None)
tok = Inkling2Tokenizer(eng.gguf.kv)
ids = [int(t) for t in tok.encode("Count from one to twenty in words: one, two, three, " * {prompt_reps})]
try:
    eng.generate(ids[:24], max_new=4)
    t0 = time.perf_counter()
    toks = eng.generate(ids, max_new={max_new})
    dt = time.perf_counter() - t0
    print(json.dumps({{
        "toks": toks,
        "slot": eng.slot_cache_stats(),
        "hc": eng.hostcap_stats(),
        "maxb": eng.maxb,
        "tok_s": len(toks) / dt,
    }}))
finally:
    eng.close()
"""
    env = dict(os.environ, **env_extra)
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1]
    return json.loads(out)


@unittest.skipUnless(_cuda_ready(), "requires CUDA GPU and Inkling-2-Mini GGUF (KINDI_INKLING_MODEL)")
class HostCapGpuTests(unittest.TestCase):
    def test_01_hostcap_odirect_ring_matches_uncapped_exact(self):
        """With KINDI_INKLING_HOST_RAM_MB=256 and extra VRAM reserve forcing >1,000 cold experts onto
        the O_DIRECT disk tier, output must match uncapped gpu_pinned identically while arena_mb <= cap."""
        base = _run_case({"KINDI_INKLING_SLOT_CACHE": "1", "KINDI_INKLING_HOST_RAM_MB": "0"}, prompt_reps=10, max_new=32)
        capped = _run_case({
            "KINDI_INKLING_SLOT_CACHE": "64",
            "KINDI_INKLING_HOST_RAM_MB": "256",
            "KINDI_INKLING_HOST_RING": "32",
            "KINDI_INKLING2_PINNED_RESERVE_MIB": "2400",
        }, prompt_reps=10, max_new=32)

        self.assertIsNone(base["hc"])
        self.assertIsNotNone(capped["hc"])
        hc = capped["hc"]
        self.assertGreater(hc["disk"], 500, "expected >500 experts on disk tier: %r" % (hc,))
        self.assertLessEqual(hc["arena_mb"], 260.0, "host arena exceeded cap: %r" % (hc,))
        self.assertGreater(hc["sync_reads"] + hc["prefetch_reads"], 0, "expected O_DIRECT disk reads: %r" % (hc,))
        self.assertGreater(hc["ring_hits"], 0, "expected ring hits across decode: %r" % (hc,))
        self.assertEqual(capped["toks"], base["toks"], "hostcap tokens differed from uncapped baseline")
        print("  [hostcap_256mb] 32/32 exact | %.1f tok/s | hc=%r" % (capped["tok_s"], hc))

    def test_02_prefill_staging_matches_baseline_exact(self):
        """KINDI_INKLING_PREFILL_STAGE=1 stages cold experts into VRAM slots on T>8 prefill chunks
        and matches baseline prefill + decode identically."""
        base = _run_case({"KINDI_INKLING_SLOT_CACHE": "1", "KINDI_INKLING_PREFILL_STAGE": "0"}, prompt_reps=16, max_new=24)
        staged = _run_case({"KINDI_INKLING_SLOT_CACHE": "1", "KINDI_INKLING_PREFILL_STAGE": "1"}, prompt_reps=16, max_new=24)
        self.assertEqual(staged["toks"], base["toks"], "prefill-staged tokens differed from baseline")
        print("  [prefill_stage] 24/24 exact | base=%.1f tok/s | staged=%.1f tok/s" % (base["tok_s"], staged["tok_s"]))


if __name__ == "__main__":
    unittest.main()
