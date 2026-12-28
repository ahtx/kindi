"""CPU + live GPU verification tests for Inkling-2-Mini Part 6:
  - arch: "inkling2" (UD-Q4_K_XL.gguf: loop_res_query/loop_kv_res_query + loop_* aliases + cold Q8 experts)
  - native GSQ-RCO (Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf: BF16 embd, mixed K/IQ4 dense + Q5_K head,
    mixed IQ1/IQ2/IQ3 gate/up with SiTU + IQ4_NL/Q2_0 down via upstream qx_gpu.cu)
  - deterministic --exact / KINDI_INKLING_EXACT=1 mode and fp16-KV reference gate (0 non-tie misses).

Run directly:
    python3 tests/test_inkling2_gsq_gpu.py          # CPU + GPU (when CUDA card available)
    python3 tests/test_inkling2_gsq_gpu.py --cpu    # CPU-only checks
"""
import ctypes
import json
import os
import subprocess
import sys
import time
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

IQ2M_PATH = os.environ.get("KINDI_TEST_INKLING_IQ2M", "/mnt/nvme-inking/ab-upstream/AH-Inkling-2-Mini-IQ2_M.gguf")
UDQ4_PATH = os.environ.get("KINDI_TEST_INKLING_UDQ4", "/mnt/nvme-inking/inking/Inkling-2-Mini-UD-Q4_K_XL.gguf")
GSQ_PATH = os.environ.get("KINDI_TEST_INKLING_GSQ", "/mnt/nvme-inking/inking/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")


def _run_subproc(code, env_extra=None, timeout=300):
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=timeout)
    if p.returncode != 0:
        raise AssertionError("subprocess failed (%d):\nSTDOUT:\n%s\nSTDERR:\n%s" % (p.returncode, p.stdout, p.stderr))
    return p.stdout, p.stderr


class TestInkling2GsqCpu(unittest.TestCase):
    def test_spec_all_three_models(self):
        from kindi.gguf import GGUF
        from kindi.inkling2 import Spec, TY_BF16, TY_Q5K, TY_Q8
        from kindi.inkling2_cli import is_inkling

        checked = 0
        if os.path.isfile(IQ2M_PATH):
            g = GGUF(IQ2M_PATH)
            self.assertTrue(is_inkling(g))
            s = Spec(g)
            self.assertEqual(s.arch, "inkling2_loop")
            self.assertFalse(s.has_qx_dense)
            self.assertFalse(s.has_qx_exps)
            checked += 1

        if os.path.isfile(UDQ4_PATH):
            g = GGUF(UDQ4_PATH)
            self.assertTrue(is_inkling(g))
            s = Spec(g)
            self.assertEqual(s.arch, "inkling2")
            self.assertEqual(s.n_layer, 24)
            self.assertEqual(len(s.swa_pattern), 24)
            self.assertEqual(int(s.g_tys[0]), TY_Q8)
            self.assertEqual(int(s.g_tys[2]), TY_Q8)
            # loop_res_query & loop_kv_res_query present; loop_attn_* aliased into loop_q_ctrl_*
            self.assertGreaterEqual(int(s.g_tys[5]), 0)
            self.assertGreaterEqual(int(s.g_tys[6]), 0)
            self.assertEqual(int(s.l_tys[6 * 42 + 30]), 0)
            self.assertFalse(s.has_qx_dense)
            self.assertFalse(s.has_qx_exps)
            checked += 1

        if os.path.isfile(GSQ_PATH):
            g = GGUF(GSQ_PATH)
            self.assertTrue(is_inkling(g))
            s = Spec(g)
            self.assertEqual(s.arch, "inkling2_loop")
            self.assertEqual(int(s.g_tys[0]), TY_BF16)
            self.assertEqual(int(s.g_tys[2]), TY_Q5K)
            self.assertTrue(s.has_qx_dense)
            self.assertTrue(s.has_qx_exps)
            self.assertGreater(s.vram_weight_bytes(), 8000 << 20)
            checked += 1

        self.assertGreater(checked, 0, "no Inkling-2-Mini GGUF found for CPU spec tests")

    def test_spec_rejects_unknown_arch(self):
        from kindi.inkling2 import Spec

        class _FakeGGUF(object):
            kv = {"general.architecture": "llama"}
            data_start = 0
            tensors = []

        with self.assertRaises(ValueError):
            Spec(_FakeGGUF())

    def test_qx_situ_kernel_registry(self):
        from kindi import qx_gpu
        for name in ("k_fgu_ptrs_situ", "k_fgu_iq1_ptrs_situ", "k_fdn_ptrs", "k_gate_up_ik_situ", "k_down_ik"):
            self.assertIn(name, qx_gpu.KERNELS)


class TestInkling2GsqGpu(unittest.TestCase):
    def test_gpu_qx_situ_and_fdn_bit_parity(self):
        """Bit-exact parity between fast decode kernels (k_fgu_ptrs_situ / k_fgu_iq1_ptrs_situ / k_fdn_ptrs)
        and bucketed prefill kernels (k_gate_up_ik_situ / k_down_ik) at Inkling shapes (K=2304, F=1152),
        covering all GSQ quant types including 36-block IQ4_NL down projection."""
        code = r"""
import ctypes, json, numpy as np, cupy as cp
from kindi.qx_gpu import Kernels, XG_PER, XG_BYTES

K_DIM, F_DIM, T, NSEL, NE = 2304, 1152, 2, 8, 4
rng = np.random.default_rng(12345)
K = Kernels()
st = cp.cuda.Stream.null.ptr
fns = K._ctx(0)

# Input activations x [T, K_DIM] -> quant256
x = cp.asarray(rng.standard_normal((T, K_DIM), dtype=np.float32) * 0.5)
xq = cp.empty((T, K_DIM), dtype=cp.int8)
xd = cp.empty((T, K_DIM // 256), dtype=cp.float32)
nblk_x = T * (K_DIM // 256)
K.launch(0, st, "k_quant256", ((nblk_x + 127) // 128,), 128,
         [("p", x.data.ptr), ("l", nblk_x), ("p", xq.data.ptr), ("p", xd.data.ptr)])

idx_h = np.array([0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0, 1, 0, 3, 2], dtype=np.int32)
idx_d = cp.asarray(idx_h)
# Build matching bucket arrays for k_gate_up_ik_situ / k_down_ik
uniq_e = np.array([0, 1, 2, 3], dtype=np.int32)
u_off = [0]
tok_idx, tok_slot = [], []
for e in uniq_e:
    for p in range(T * NSEL):
        if idx_h[p] == e:
            tok_idx.append(p // NSEL)
            tok_slot.append(p % NSEL)
    u_off.append(len(tok_idx))
d_uniq_e = cp.asarray(uniq_e)
d_u_off = cp.asarray(np.array(u_off, dtype=np.int32))
d_tok_idx = cp.asarray(np.array(tok_idx, dtype=np.int32))
d_tok_slot = cp.asarray(np.array(tok_slot, dtype=np.int32))
d_uniq_n = cp.asarray(np.array([len(uniq_e)], dtype=np.int32))

# Check all GSQ gate_up types with SiTU
gu_types = [16, 17, 18, 19, 22, 29]
results = {}
for ty in gu_types:
    rb = (K_DIM // XG_PER[ty]) * XG_BYTES[ty]
    eb = 2 * F_DIM * rb
    raw_list = []
    for _ in range(NE):
        b = rng.integers(0, 256, size=eb, dtype=np.uint8)
        # Set clean fp16 scale bytes (0x3800 = 0.5) on block headers to avoid NaN/Inf from random fp16
        blk_b = XG_BYTES[ty]
        b_view = b.reshape(-1, blk_b)
        if ty == 29:
            b_view[:, 48:] = 0x38
        else:
            b_view[:, 0] = 0x00
            b_view[:, 1] = 0x38
        raw_list.append(cp.asarray(b))
    ptrs = cp.asarray(np.array([a.data.ptr for a in raw_list], dtype=np.uint64))

    h_fast = cp.empty((T * NSEL, F_DIM), dtype=cp.float32)
    h_bkt = cp.empty((T * NSEL, F_DIM), dtype=cp.float32)
    nw = 256 // K.FS_GL
    kname = "k_fgu_iq1_ptrs_situ" if ty in (19, 29) else "k_fgu_ptrs_situ"
    K.launch(0, st, kname, ((F_DIM + nw - 1) // nw, T * NSEL), 256,
             [("i", ty), ("i", K_DIM), ("i", F_DIM), ("p", idx_d.data.ptr), ("p", ptrs.data.ptr),
              ("p", xq.data.ptr), ("p", xd.data.ptr), ("p", h_fast.data.ptr), ("i", NSEL)])
    K.launch(0, st, "k_gate_up_ik_situ", ((F_DIM + 31) // 32, len(uniq_e)), 256,
             [("i", ty), ("i", K_DIM), ("i", F_DIM), ("p", ptrs.data.ptr),
              ("p", d_uniq_e.data.ptr), ("p", d_u_off.data.ptr), ("p", d_tok_idx.data.ptr),
              ("p", d_uniq_n.data.ptr), ("p", xq.data.ptr), ("p", xd.data.ptr), ("p", h_bkt.data.ptr)])
    cp.cuda.Stream.null.synchronize()

    hf = cp.asnumpy(h_fast)
    hb = cp.asnumpy(h_bkt)
    # Reorder hb from bucket order back to slot order
    hb_slot = np.empty_like(hf)
    for p, (t_, s_) in enumerate(zip(tok_idx, tok_slot)):
        hb_slot[t_ * NSEL + s_] = hb[p]
    diff = float(np.max(np.abs(hf - hb_slot)))
    assert np.all(np.isfinite(hf)), f"non-finite in gu ty={ty}"
    assert diff == 0.0, f"gu ty={ty} max_diff={diff}"
    results[f"gu_{ty}"] = diff

# Check both GSQ down types (IQ4_NL=20 has 36 blocks for F=1152; Q2_0=42 has 18 blocks)
h_in = cp.asarray(rng.standard_normal((T * NSEL, F_DIM), dtype=np.float32) * 0.5)
hq = cp.empty((T * NSEL, F_DIM), dtype=cp.int8)
hd = cp.empty((T * NSEL, F_DIM // 64), dtype=cp.float32)
nblk_h = T * NSEL * (F_DIM // 64)
K.launch(0, st, "k_quant_ab", ((nblk_h + 127) // 128,), 128,
         [("p", h_in.data.ptr), ("l", nblk_h), ("p", hq.data.ptr), ("p", hd.data.ptr), ("i", 64)])
# Bucket-ordered hq/hd for k_down_ik
perm = np.array([t_ * NSEL + s_ for t_, s_ in zip(tok_idx, tok_slot)], dtype=np.int32)
hq_bkt = cp.ascontiguousarray(hq[cp.asarray(perm)])
hd_bkt = cp.ascontiguousarray(hd[cp.asarray(perm)])

for ty in (20, 42):
    rb = (F_DIM // XG_PER[ty]) * XG_BYTES[ty]
    eb = K_DIM * rb
    raw_list = []
    for _ in range(NE):
        b = rng.integers(0, 256, size=eb, dtype=np.uint8)
        b_view = b.reshape(-1, XG_BYTES[ty])
        b_view[:, 0] = 0x00
        b_view[:, 1] = 0x38
        raw_list.append(cp.asarray(b))
    ptrs = cp.asarray(np.array([a.data.ptr for a in raw_list], dtype=np.uint64))
    out_fast = cp.empty((T * NSEL, K_DIM), dtype=cp.float32)
    out_bkt = cp.empty((T * NSEL, K_DIM), dtype=cp.float32)
    K.launch(0, st, "k_fdn_ptrs", ((K_DIM + 15) // 16, T * NSEL), 256,
             [("i", ty), ("i", K_DIM), ("i", F_DIM), ("p", idx_d.data.ptr), ("p", ptrs.data.ptr),
              ("p", hq.data.ptr), ("p", hd.data.ptr), ("p", out_fast.data.ptr)])
    K.launch(0, st, "k_down_ik", ((K_DIM + 31) // 32, len(uniq_e)), 256,
             [("i", ty), ("i", K_DIM), ("i", F_DIM), ("i", NSEL), ("p", ptrs.data.ptr),
              ("p", d_uniq_e.data.ptr), ("p", d_u_off.data.ptr), ("p", d_tok_idx.data.ptr),
              ("p", d_tok_slot.data.ptr), ("p", d_uniq_n.data.ptr),
              ("p", hq_bkt.data.ptr), ("p", hd_bkt.data.ptr), ("p", out_bkt.data.ptr), ("i", 64)])
    cp.cuda.Stream.null.synchronize()
    of = cp.asnumpy(out_fast)
    ob = cp.asnumpy(out_bkt)
    diff = float(np.max(np.abs(of - ob)))
    assert np.all(np.isfinite(of)), f"non-finite in dn ty={ty}"
    assert diff == 0.0, f"dn ty={ty} max_diff={diff}"
    results[f"dn_{ty}"] = diff

print("RESULT:" + json.dumps(results))
"""
        out, _ = _run_subproc(code)
        line = [l for l in out.splitlines() if l.startswith("RESULT:")][-1]
        res = json.loads(line[len("RESULT:"):])
        print("  qx_situ_and_fdn_bit_parity:", res)
        self.assertEqual(len(res), 8)
        for k, v in res.items():
            self.assertEqual(v, 0.0, "%s had diff %s" % (k, v))

    def test_gpu_gsq_rco_native_speed_and_exact_gate(self):
        """Load Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf natively on P4:
        1. Verify coherent generation & decode tok/s in default mode.
        2. Verify --exact mode fp16-KV reference capture + verify_cases (0 hard misses across prompt read & decode)."""
        if not os.path.isfile(GSQ_PATH):
            self.skipTest("GSQ model not present: " + GSQ_PATH)

        # Subprocess 1: default fast mode generation + decode throughput
        code_fast = f"""
import json, time
from kindi.inkling2 import Engine
from kindi.inkling2_tokenizer import Inkling2Tokenizer

eng = Engine({GSQ_PATH!r}, ctx=2048, drafter=None, log=lambda m: None)
try:
    tok = Inkling2Tokenizer(eng.gguf.kv)
    ids = tok.encode("The capital of France is", special=False)
    top = eng.prefill(ids, pos=0)
    out = [int(top)]
    # Warm up 2 decode tokens, then time 32 decode tokens
    for _ in range(2):
        top = eng.step(int(top))
        out.append(int(top))
    t0 = time.perf_counter()
    n_timed = 32
    for _ in range(n_timed):
        top = eng.step(int(top))
        out.append(int(top))
    dt = time.perf_counter() - t0
    txt = tok.decode(out)
    print("RESULT:" + json.dumps({{"mode": eng.mode, "tok_s": round(n_timed / dt, 2), "text": txt}}))
finally:
    eng.close()
"""
        out, _ = _run_subproc(code_fast, timeout=240)
        line = [l for l in out.splitlines() if l.startswith("RESULT:")][-1]
        r_fast = json.loads(line[len("RESULT:"):])
        print("  gsq_fast:", r_fast)
        self.assertIn("Paris", r_fast["text"])

        # Subprocess 2: exact mode reference capture & gate (prompt chunk > 8 tokens + decode)
        code_exact = f"""
import json
from kindi.inkling2 import Engine
from kindi.inkling2_tokenizer import Inkling2Tokenizer
from kindi.inkling2_cli import capture_reference, verify_cases

eng = Engine({GSQ_PATH!r}, ctx=2048, drafter=None, exact=True, log=lambda m: None)
try:
    tok = Inkling2Tokenizer(eng.gguf.kv)
    prompts = [
        {{"name": "factual", "ids": tok.encode("In European geography, the capital city of France is widely known to be", special=False)}},
        {{"name": "python", "ids": tok.encode("def fibonacci(n):\\n    if n <= 1:\\n        return n\\n    return", special=False)}},
    ]
    assert all(len(p["ids"]) > 8 for p in prompts), [len(p["ids"]) for p in prompts]
    cases = capture_reference(eng, prompts, n_decode=16)
    logs = []
    ok = verify_cases(eng, cases, log=logs.append)
    print("RESULT:" + json.dumps({{"ok": ok, "logs": logs, "lens": [len(p["ids"]) for p in prompts]}}))
finally:
    eng.close()
"""
        out, _ = _run_subproc(code_exact, timeout=240)
        line = [l for l in out.splitlines() if l.startswith("RESULT:")][-1]
        r_exact = json.loads(line[len("RESULT:"):])
        print("  gsq_exact:", r_exact["logs"])
        self.assertTrue(r_exact["ok"], "GSQ exact gate failed: %s" % r_exact["logs"])

    def test_gpu_ud_q4_k_xl_arch_inkling2_and_exact_gate(self):
        """Load Inkling-2-Mini-UD-Q4_K_XL.gguf (arch: inkling2) natively on P4 in exact mode,
        verify coherent output and 0 hard misses on capture_reference + verify_cases."""
        if not os.path.isfile(UDQ4_PATH):
            self.skipTest("UD-Q4_K_XL model not present: " + UDQ4_PATH)

        code = f"""
import json
from kindi.inkling2 import Engine
from kindi.inkling2_tokenizer import Inkling2Tokenizer
from kindi.inkling2_cli import capture_reference, verify_cases

eng = Engine({UDQ4_PATH!r}, ctx=2048, drafter=None, exact=True, log=lambda m: None)
try:
    tok = Inkling2Tokenizer(eng.gguf.kv)
    p1 = tok.encode("The capital of France is", special=False)
    top = eng.prefill(p1, pos=0)
    gen = [int(top)]
    for _ in range(12):
        top = eng.step(int(top))
        gen.append(int(top))
    txt = tok.decode(gen)

    prompts = [
        {{"name": "factual", "ids": tok.encode("In European geography, the capital city of France is widely known to be", special=False)}},
    ]
    cases = capture_reference(eng, prompts, n_decode=12)
    logs = []
    ok = verify_cases(eng, cases, log=logs.append)
    print("RESULT:" + json.dumps({{"mode": eng.mode, "arch": eng.spec.arch, "text": txt, "ok": ok, "logs": logs}}))
finally:
    eng.close()
"""
        out, _ = _run_subproc(code, timeout=300)
        line = [l for l in out.splitlines() if l.startswith("RESULT:")][-1]
        r = json.loads(line[len("RESULT:"):])
        print("  ud_q4_k_xl:", r["mode"], r["arch"], repr(r["text"]), r["logs"])
        self.assertEqual(r["arch"], "inkling2")
        self.assertIn("Paris", r["text"])
        self.assertTrue(r["ok"], "UD-Q4_K_XL exact gate failed: %s" % r["logs"])


if __name__ == "__main__":
    cpu_only = "--cpu" in sys.argv
    if cpu_only:
        sys.argv.remove("--cpu")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestInkling2GsqCpu)
    else:
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
