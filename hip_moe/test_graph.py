"""The expert layer as one hipGraph: capture once, replay per token.

k_moe_q8 -> k_moe_gate_up -> k_moe_q8(h) -> k_moe_down, fixed buffers (allocations are illegal
inside a capture). Reports the replay time against the 0.196 ms eager path and checks the output
is unchanged.
Run: python hip_moe/test_graph.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
LAYER = int(os.environ.get("KINDI_MOE_LAYER", "0"))
NU = 8


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    pre = "blk.%d." % LAYER
    tensors = {}
    for k, n in (("g", "ffn_gate_exps.weight"), ("u", "ffn_up_exps.weight"), ("d", "ffn_down_exps.weight")):
        mm, base, ne, ty = m.w.t[pre + n]
        cols, rows = int(ne[0]), int(ne[1])
        eb = Q.nbytes(ty, cols) * rows
        raw = np.frombuffer(mm, np.uint8, eb * NU, base)
        tensors[k] = dict(ty=ty, cols=cols, rows=rows, eb=eb, w=cp.asarray(raw))
    fd, kdim, dcols = tensors["g"]["rows"], tensors["g"]["cols"], tensors["d"]["cols"]

    idx = cp.asarray(np.arange(NU, dtype=np.int32))
    top = rng.rand(NU).astype(np.float32) + 0.5
    top /= top.sum()
    topg = cp.asarray(top)
    xg = cp.asarray(rng.randn(kdim).astype(np.float32) * 0.05)
    # fixed buffers
    xq = cp.empty(kdim, dtype=cp.int8); xs = cp.empty(kdim // 32, dtype=cp.float32); xa = cp.empty(kdim // 32, dtype=cp.int32)
    h = cp.empty(NU * fd, dtype=cp.float32)
    hq = cp.empty(NU * fd, dtype=cp.int8); hs = cp.empty(NU * fd // 32, dtype=cp.float32); ha = cp.empty(NU * fd // 32, dtype=cp.int32)
    y = cp.empty(kdim, dtype=cp.float32)

    def layer():
        K.q8_into(xg, kdim, xq, xs, xa)
        K.gate_up_into(tensors["g"]["ty"], tensors["g"]["w"], tensors["u"]["w"], idx, NU, fd, kdim, xq, xs, xa, h)
        K.q8_into(h, NU * fd, hq, hs, ha)
        K.down_into(tensors["d"]["ty"], tensors["d"]["w"], idx, NU, kdim, dcols, hq, hs, ha, topg, y)

    layer(); cp.cuda.runtime.deviceSynchronize()
    y_eager = cp.asnumpy(y).copy()
    t0 = time.perf_counter(); N = 50
    for _ in range(N):
        layer()
    cp.cuda.runtime.deviceSynchronize()
    eager_ms = 1000 * (time.perf_counter() - t0) / N

    s = cp.cuda.Stream()
    s.begin_capture()
    with s:
        layer()
    g = s.end_capture()
    ex = cp.cuda.runtime.cudaGraphInstantiate(g)
    cp.cuda.runtime.graphLaunch(ex, s.ptr); s.synchronize()
    y_graph = cp.asnumpy(y)
    rel = float(np.linalg.norm(y_graph - y_eager) / (np.linalg.norm(y_eager) + 1e-9))
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter(); N = 200
    for _ in range(N):
        cp.cuda.runtime.graphLaunch(ex, s.ptr)
    s.synchronize()
    graph_ms = 1000 * (time.perf_counter() - t0) / N
    print("eager layer : %.3f ms" % eager_ms)
    print("graph layer : %.3f ms   (%.1fx faster; %.1f GB/s over 15.20 MB)" % (
        graph_ms, eager_ms / graph_ms, 15.20e6 / (graph_ms / 1000) / 1e9))
    print("graph output vs eager: rel = %.9f" % rel)
    print("40 layers   : eager %.2f ms/token, graph %.2f ms/token" % (40 * eager_ms, 40 * graph_ms))


if __name__ == "__main__":
    main()
