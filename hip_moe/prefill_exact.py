"""Exact layer-major prefill for qwen35moe (Ornith-1.5-122B and 35B): every routed expert computed.

Why layer-major: a 512-token prompt routes to every expert of every layer, so an exact prefill must read the
expert tensors at least once (70.2 GB for the 122B).  Processing one layer for all tokens before the next turns
the per-chunk miss stream into a single sequential pass per layer (the union of every chunk's unique set, which is
all 256 experts for a long prompt), the minimum I/O.  The experts are staged through two pinned buffers into device
buffer A/B: a background thread reads the file directly into a pinned buffer (Win32 ReadFile, optionally
FILE_FLAG_NO_BUFFERING) and enqueues async H2D on its own stream while the previous layer's MoE/mixer runs.

For a short prompt the same path reads all 256 experts per layer: a superset of the used set, still exact.

The attention is fp32 attnT2 by default (capped at 4,096 positions). With KINDI_PREFILL_ROT4=1 it
uses the 3-bit rotated cache and the batched rows kernel instead: the whole prompt's K/V is
29 MB per attention layer at 64K, so a real 64K prompt fits in 12 GB (the fp32 cache cannot).
The dense matrices of the IQ2/IQ3 conversions are Q4_K/IQ4_XS etc.; `gemmKB` runs them one
launch per matrix per chunk (8 tokens per weight row) instead of one launch per token.

Run: python hip_moe/prefill_exact.py
Env: KINDI_MOE_MODEL, KINDI_PREFILL_T (32), KINDI_PREFILL_N (512), KINDI_CTX (4096),
     KINDI_PREFILL_IDS (short exactness prompt), KINDI_STAGE_MB (64),
     KINDI_PREFILL_ROT4 (0 fp32 / 1 rot4), KINDI_PROBE (comma-separated rows for the head)
"""
import ctypes
import os
import queue
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from kindi_hip.rocm import get_runtime, HIP_MEMCPY_HOST_TO_DEVICE
from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf")
TMAX = int(os.environ.get("KINDI_PREFILL_T", "32"))
CTX = int(os.environ.get("KINDI_CTX", "4096"))
STAGE = int(float(os.environ.get("KINDI_STAGE_MB", "64")) * 1e6)
DIRECT = int(os.environ.get("KINDI_DIRECT_IO", "1"))
ROT4 = int(os.environ.get("KINDI_PREFILL_ROT4", "0"))
PROBE = [int(x) for x in os.environ.get("KINDI_PROBE", "").split(",") if x.strip()]
MERGE8 = int(os.environ.get("KINDI_PREFILL_MERGE8", "1"))
MULTI_TY = (8, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23)
DEBUG = int(os.environ.get("KINDI_DEBUG", "0"))

rt = get_runtime()
hip = rt.hip


class LayerStreamer(object):
    """Double-buffered file -> pinned -> device uploader on its own thread and stream."""

    def __init__(self, layers, ebg, ebd, n_exp, paths):
        self.layers = layers
        self.ebg, self.ebd, self.n_exp = ebg, ebd, n_exp
        self.paths = paths
        self.handles = {}
        self.direct = bool(DIRECT)
        self.k32 = None
        if os.name == "nt":
            import ctypes.wintypes  # noqa: F401
            self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self.k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                              ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
            self.k32.CreateFileW.restype = ctypes.c_void_p
            self.k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_uint32]
            self.k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                          ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        self.up = cp.cuda.Stream()          # blocking flag: async H2D is dropped on HIP non-blocking streams
        self.pin = [cp.cuda.alloc_pinned_memory(STAGE + 8192), cp.cuda.alloc_pinned_memory(STAGE + 8192)]
        self.copy_ev = [cp.cuda.Event(), cp.cuda.Event()]
        self.moe_done = [cp.cuda.Event(), cp.cuda.Event()]
        self.done = [threading.Event(), threading.Event()]
        self.used = [False, False]
        self.jobs = queue.Queue()
        self.stage_s = 0.0
        self.t_copy = self.t_wait = self.t_memcpy = 0.0
        self.bytes = 0
        self.err = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _read(self, ptr, mm, off, k):
        """read k bytes at absolute file offset off into ptr; returns the source offset inside ptr"""
        if self.k32 is not None:
            path = self.paths[id(mm)]
            h = self.handles.get(path)
            if h is None:
                self.k32.CreateFileW.restype = ctypes.c_void_p
                flags = 0x08000000 | (0x20000000 if self.direct else 0)   # SEQUENTIAL | NO_BUFFERING
                h = self.k32.CreateFileW(path, 0x80000000, 1, None, 3, flags, None)
                if not h:
                    raise OSError("CreateFileW(%s) failed %d" % (path, ctypes.get_last_error()))
                self.handles[path] = h
            delta = 0
            if self.direct:
                aoff = off & ~4095
                delta = off - aoff
                k = ((k + delta + 4095) // 4096) * 4096
                off = aoff
            self.k32.SetFilePointerEx(ctypes.c_void_p(h), off, None, 0)
            got = ctypes.c_uint32(0)
            if not self.k32.ReadFile(ctypes.c_void_p(h), ctypes.c_void_p(ptr), k,
                                     ctypes.byref(got), None) or got.value != k:
                raise OSError("ReadFile(%s, %d) failed %d/%d err %d" % (
                    path, off, got.value, k, ctypes.get_last_error()))
            return delta
        src = np.frombuffer(mm, np.uint8, k, off)
        ctypes.memmove(ptr, src.ctypes.data, k)
        return 0

    def start(self, l, b):
        self.done[b].clear()
        self.jobs.put((l, b))

    def join(self):
        self.jobs.put(None)
        self.thread.join()
        if self.err is not None:
            raise self.err

    def _upload(self, l, b):
        d = self.layers[l]
        which = 0
        for mmk, key, eb in (("gg", "wg", d["ebg"]), ("ggu", "wu", d["ebg"]), ("ggd", "wd", d["ebd"])):
            mm, base = d[mmk]
            n = eb * self.n_exp
            dst = int(d["%s%d" % (key, b)].data.ptr)
            if DEBUG and l == 0 and b == 0:
                print("  upl %s dst=%s base=%d n=%d" % (key, hex(dst), base, n), flush=True)
            for off in range(0, n, STAGE):
                k = min(STAGE, n - off)
                j = which & 1
                if which >= 2:
                    t1 = time.perf_counter()
                    self.copy_ev[j].synchronize()      # this pinned buffer's previous H2D is done
                    self.t_wait += time.perf_counter() - t1
                t1 = time.perf_counter()
                delta = self._read(self.pin[j].ptr, mm, base + off, k)
                self.t_copy += time.perf_counter() - t1
                t1 = time.perf_counter()
                rc = hip.hipMemcpyAsync(ctypes.c_void_p(dst + off), ctypes.c_void_p(self.pin[j].ptr + delta),
                                        ctypes.c_size_t(k), HIP_MEMCPY_HOST_TO_DEVICE,
                                        ctypes.c_void_p(self.up.ptr))
                rt.check(rc, "hipMemcpyAsync")
                self.t_memcpy += time.perf_counter() - t1
                self.copy_ev[j].record(self.up)
                which += 1
                self.bytes += k
    def _run(self):
        try:
            cp.cuda.Device(0).use()
            while True:
                job = self.jobs.get()
                if job is None:
                    return
                l, b = job
                t0 = time.perf_counter()
                if self.used[b]:
                    self.moe_done[b].synchronize()           # do not overwrite a buffer the MoE is reading
                self._upload(l, b)
                self.up.synchronize()
                self.used[b] = True
                self.stage_s += time.perf_counter() - t0
                self.done[b].set()
        except BaseException as e:  # noqa: BLE001 - surface in the main thread
            self.err = e


def main():
    m = Model(P)
    K = Kernels()
    H, L = m.H, m.L
    nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
    nk, nv, dk, dv = m.ssm_groups, m.ssm_heads, m.ssm_state, 128
    eps, nused, n_exp, fd, kw = m.eps, m.n_used, m.n_exp, int(m.w.t["blk.0.ffn_gate_exps.weight"][2][1]), 4
    scale = 1.0 / (hd ** 0.5)
    invf = cp.asarray(m.inv_freq.float().numpy())
    attn_layers = set(l for l in range(L) if (l + 1) % m.interval == 0)

    def up(name):
        mm, base, ne, ty = m.w.t[name]
        cols, rows = int(ne[0]), int(ne[1])
        return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols

    def upv(name):
        mm, base, ne, ty = m.w.t[name]
        return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, ne[0]), base)), ty, int(ne[0])

    def f32(name):
        return cp.asarray(m.w.get(name).float().numpy().reshape(-1))

    w = {}
    max_ebg = max_ebd = 0
    for l in range(L):
        pre = "blk.%d." % l
        d = {"attn_norm": f32(pre + "attn_norm.weight"), "post_norm": f32(pre + "post_attention_norm.weight")}
        d["router"], d["ty_router"], _, _ = up(pre + "ffn_gate_inp.weight")
        d["sh_g"], d["ty_sh_g"], _ = upv(pre + "ffn_gate_inp_shexp.weight")
        for k in ("gate", "up", "down"):
            t, ty, r_, c_ = up(pre + "ffn_%s_shexp.weight" % k)
            d["sh_" + k], d["ty_sh_" + k] = t, ty
        if l in attn_layers:
            for k in ("q", "k", "v", "o"):
                d[k], d["ty_" + k], _, _ = up(pre + "attn_%s.weight" % ("output" if k == "o" else k))
            d["qn"], d["kn"] = f32(pre + "attn_q_norm.weight"), f32(pre + "attn_k_norm.weight")
            rb = (hd // 32) * 14
            if ROT4:
                d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
                d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
            else:
                d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32)
                d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
        else:
            for k in ("qkv", "agate", "ssm_out", "beta", "alpha"):
                d[k], d["ty_" + k], _, _ = up(pre + {"qkv": "attn_qkv.weight", "agate": "attn_gate.weight",
                                                      "ssm_out": "ssm_out.weight", "beta": "ssm_beta.weight",
                                                      "alpha": "ssm_alpha.weight"}[k])
            d["cw"] = cp.asarray(m.w.get(pre + "ssm_conv1d.weight").float().numpy().reshape(-1))
            d["ssma"], d["dtb"] = f32(pre + "ssm_a"), f32(pre + "ssm_dt.bias")
            d["ssm_norm"] = f32(pre + "ssm_norm.weight")
            d["prev"] = cp.zeros((kw - 1, 2 * nk * dk + nv * dv), cp.float32)
            d["S"] = cp.zeros((nv, dk, dv), cp.float32)
        mm, base, ne, ty = m.w.t[pre + "ffn_gate_exps.weight"]
        d["ebg"] = Q.nbytes(ty, int(ne[0])) * int(ne[1])
        d["ty_g"] = int(ty)
        mm, base, ne, ty = m.w.t[pre + "ffn_down_exps.weight"]
        d["ebd"] = Q.nbytes(ty, int(ne[0])) * int(ne[1])
        d["ty_d"] = int(ty)
        max_ebg, max_ebd = max(max_ebg, d["ebg"]), max(max_ebd, d["ebd"])
        mmg = m.w.t[pre + "ffn_gate_exps.weight"]
        mmu = m.w.t[pre + "ffn_up_exps.weight"]
        mmd = m.w.t[pre + "ffn_down_exps.weight"]
        d["gg"], d["ggu"], d["ggd"] = (mmg[0], mmg[1]), (mmu[0], mmu[1]), (mmd[0], mmd[1])
        w[l] = d
    out_w, out_ty, out_rows, out_cols = up("output.weight")
    out_norm = f32("output_norm.weight")
    cp.cuda.runtime.deviceSynchronize()
    print("dense resident, expert max %.3f/%.3f MB, free %.1f GB" % (
        max_ebg / 1e6, max_ebd / 1e6, cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)

    # two full 256-expert sets (sized for the largest layer), shared by all layers and uploaded by the streamer
    sets = [{"wg": cp.zeros(max_ebg * n_exp, np.uint8),
             "wu": cp.zeros(max_ebg * n_exp, np.uint8),
             "wd": cp.zeros(max_ebd * n_exp, np.uint8)} for _ in range(2)]
    for b, s in enumerate(sets):
        for d in w.values():
            d["wg%d" % b], d["wu%d" % b], d["wd%d" % b] = s["wg"], s["wu"], s["wd"]
    paths = {id(mm): fh.name for fh, mm in m.w.files}
    streamer = LayerStreamer(w, max_ebg, max_ebd, n_exp, paths)
    print("two %d-expert sets resident, free %.1f GB" % (2 * n_exp, cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)
    if cp.cuda.runtime.memGetInfo()[0] < 400e6:
        raise SystemExit("VRAM check: less than 400 MB free before the layer loop")

    ids_chk = [int(x) for x in os.environ.get("KINDI_PREFILL_IDS", "").split(",") if x.strip()]
    if ids_chk:
        ids = ids_chk
    else:
        n = int(os.environ.get("KINDI_PREFILL_N", "512"))
        from kindi.gguf import GGUF
        from kindi.lightning_tokenizer import LightningTokenizer
        tokz = LightningTokenizer(GGUF(P).kv, user_defined=True)
        text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
        ids = tokz.encode(text, special=True)
        if len(ids) < n:
            ids = (ids * (n // len(ids) + 1))[:n]
        ids = ids[:n]
    N = len(ids)
    assert N <= CTX

    _emb = {}
    _rows = np.empty((N, H), np.float32)
    for i, tk in enumerate(ids):
        v = _emb.get(int(tk))
        if v is None:
            v = m.w.rows("token_embd.weight", [int(tk)]).float().numpy()[0]
            _emb[int(tk)] = v
        _rows[i] = v
    H_all = cp.asarray(_rows)
    if DEBUG:
        cp.cuda.runtime.deviceSynchronize()
        print("input embeddings |h[N-1]|=%.5f" % float(cp.linalg.norm(H_all[N - 1])), flush=True)
    X_all = cp.zeros((N, H), cp.float32)
    HN_all = cp.zeros((N, H), cp.float32)
    IDX = cp.zeros((N, nused), cp.int32)
    WT = cp.zeros((N, nused), cp.float32)

    T = min(TMAX, N)
    buf = dict(x=cp.zeros((T, H), cp.float32), y=cp.zeros((T, H), cp.float32),
               o=cp.zeros((T, nh * hd), cp.float32), qg=cp.zeros((T, 2 * nh * hd), cp.float32),
               kk=cp.zeros((T, nkv * hd), cp.float32), vv=cp.zeros((T, nkv * hd), cp.float32),
               qkv=cp.zeros((T, 2 * nk * dk + nv * dv), cp.float32), z=cp.zeros((T, nv * dv), cp.float32),
               b=cp.zeros((T, nv), cp.float32), a=cp.zeros((T, nv), cp.float32),
               r=cp.zeros((T, n_exp), cp.float32), idx=cp.zeros((T, nused), cp.int32),
               wt=cp.zeros((T, nused), cp.float32),
               xq=cp.zeros(T * H, cp.int8), xs=cp.zeros(T * H // 32, cp.float32), xa=cp.zeros(T * H // 32, cp.int32),
               oq=cp.zeros(T * nh * hd, cp.int8), os=cp.zeros(T * nh * hd // 32, cp.float32),
               oa=cp.zeros(T * nh * hd // 32, cp.int32),
               he=cp.zeros(T * nused * fd, cp.float32), hq=cp.zeros(T * nused * fd, cp.int8),
               hs=cp.zeros(T * nused * fd // 32, cp.float32), ha=cp.zeros(T * nused * fd // 32, cp.int32),
               parts=cp.zeros(T * nused * H, cp.float32), yexp=cp.zeros((T, H), cp.float32),
               pslot=cp.zeros(T * nused, cp.int32), ptok=cp.zeros(T * nused, cp.int32),
               pwt=cp.zeros(T * nused, cp.float32),
               tile_e=cp.zeros(T * nused // 8 + n_exp, cp.int32),
               tile_t0=cp.zeros(T * nused // 8 + n_exp, cp.int32), ntiles=cp.zeros(1, cp.int32),
               sstart=cp.zeros(n_exp + 1, cp.int32), slen=cp.zeros(n_exp, cp.int32),
               posd=cp.zeros(1, cp.int32), rows=cp.zeros((T, 4), cp.int32), nr=cp.zeros(T, cp.int32),
               shg=cp.zeros((T, fd), cp.float32), shu=cp.zeros((T, fd), cp.float32),
               shh=cp.zeros((T, fd), cp.float32),
               shq=cp.zeros(T * fd, cp.int8), shs=cp.zeros(T * fd // 32, cp.float32),
               sha=cp.zeros(T * fd // 32, cp.int32), ysh=cp.zeros((T, H), cp.float32),
               sg=cp.zeros((T, 1), cp.float32), logits=cp.zeros(out_rows, cp.float32))
    slot_id = cp.arange(n_exp, dtype=cp.int32)

    def gmv(wt_, ty, rows, cols, xq, xs, xa, xf, y, n, ldy):
        nb = cols // 32
        xq, xs, xa, xf = xq.reshape(-1), xs.reshape(-1), xa.reshape(-1), xf.reshape(-1)
        if ty == 8:
            for b0 in range(0, n, 32):
                K.gemmT8(wt_, rows, cols, xq[b0 * cols:], xs[b0 * nb:], y[b0:], min(32, n - b0), ldy)
            return
        if ty == 0:
            K.f32mvT(wt_, rows, cols, xf, y, n, ldy)
            return
        if ty in (1, 30):
            for t in range(n):
                yr = y[t] if getattr(y, "ndim", 2) == 2 else y[t * ldy:t * ldy + rows]
                if ty == 1:
                    K.f16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
                else:
                    K.bf16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
            return
        K.gemmKB(ty, wt_, rows, cols, xq, xs, xa, y, n, ldy)

    def mixer(l):
        d = w[l]
        for t0 in range(0, N, T):
            n = min(T, N - t0)
            h = H_all[t0:t0 + n]
            K.rmsT(h, d["attn_norm"], buf["x"], H, n, eps)
            K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
            if l in attn_layers:
                gmv(d["q"], d["ty_q"], 2 * nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qg"], n, 2 * nh * hd)
                gmv(d["k"], d["ty_k"], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["kk"], n, nkv * hd)
                gmv(d["v"], d["ty_v"], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["vv"], n, nkv * hd)
                buf["posd"][...] = t0
                if ROT4:
                    K.attnKV_rot4(buf["kk"], buf["vv"], d["kn"], invf, buf["posd"], d["kc"], d["vc"],
                                  nkv, hd, rdim, l, eps, n, CTX)
                    K.attn_rows_rot4T(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf,
                                      buf["posd"], d["kc"], d["vc"], buf["rows"], buf["nr"], buf["o"],
                                      nh, nkv, hd, rdim, l, n, 4, eps, scale)
                else:
                    K.attnT2(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf, CTX - n, buf["posd"],
                             d["kc"], d["vc"], buf["o"], nh, nkv, hd, rdim, eps, scale, n, CTX)
                K.q8_into(buf["o"], n * nh * hd, buf["oq"], buf["os"], buf["oa"])
                gmv(d["o"], d["ty_o"], H, nh * hd, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"], n, H)
            else:
                C = 2 * nk * dk + nv * dv
                gmv(d["qkv"], d["ty_qkv"], C, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qkv"], n, C)
                gmv(d["agate"], d["ty_agate"], nv * dv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["z"], n, nv * dv)
                gmv(d["beta"], d["ty_beta"], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["b"], n, nv)
                gmv(d["alpha"], d["ty_alpha"], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["a"], n, nv)
                K.gdnT(buf["qkv"], buf["z"], buf["b"], buf["a"], d["cw"], d["prev"], kw, d["ssma"], d["dtb"],
                       d["ssm_norm"], d["S"], buf["o"], nk, nv, dk, dv, C, eps, n)
                K.q8_into(buf["o"], n * nv * dv, buf["oq"], buf["os"], buf["oa"])
                gmv(d["ssm_out"], d["ty_ssm_out"], H, nv * dv, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"], n, H)
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  L0 stages: |h_in|=%.5f |xn|=%.5f |qkv|=%.5f |z|=%.5f |b|=%.5f |a|=%.5f |o|=%.5f |S|=%.5f |y|=%.5f" % (
                    float(cp.linalg.norm(h[n - 1])), float(cp.linalg.norm(buf["x"][n - 1])),
                    float(cp.linalg.norm(buf["qkv"][n - 1])), float(cp.linalg.norm(buf["z"][n - 1])),
                    float(cp.linalg.norm(buf["b"][n - 1])), float(cp.linalg.norm(buf["a"][n - 1])),
                    float(cp.linalg.norm(buf["o"][n - 1])), float(cp.linalg.norm(d["S"])),
                    float(cp.linalg.norm(buf["y"][n - 1]))), flush=True)
            K.addscale(h, buf["y"], buf["x"], n * H, 1.0)
            K.rmsT(buf["x"], d["post_norm"], HN_all[t0:t0 + n], H, n, eps)
            K.q8_into(HN_all[t0:t0 + n], n * H, buf["xq"], buf["xs"], buf["xa"])
            gmv(d["router"], d["ty_router"], n_exp, H, buf["xq"], buf["xs"], buf["xa"], HN_all[t0:t0 + n],
                buf["r"], n, n_exp)
            K.topkT(buf["r"], n_exp, nused, buf["idx"], buf["wt"], n)
            IDX[t0:t0 + n] = buf["idx"][:n]
            WT[t0:t0 + n] = buf["wt"][:n]
            X_all[t0:t0 + n] = buf["x"][:n]

    def moe(l, b):
        d = w[l]
        wg, wu, wd = d["wg%d" % b], d["wu%d" % b], d["wd%d" % b]
        for t0 in range(0, N, T):
            n = min(T, N - t0)
            h = HN_all[t0:t0 + n]
            K.q8_into(h, n * H, buf["xq"], buf["xs"], buf["xa"])
            np_ = n * nused
            K.route(IDX[t0:t0 + n], slot_id, WT[t0:t0 + n], nused, n, buf["pslot"], buf["ptok"],
                    buf["pwt"], n_exp, buf["sstart"], buf["slen"])
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  route pslot=%s ptok=%s pwt=%s" % (
                    cp.asnumpy(buf["pslot"][:np_]).tolist(), cp.asnumpy(buf["ptok"][:np_]).tolist(),
                    np.round(cp.asnumpy(buf["pwt"][:np_]), 5).tolist()), flush=True)
            if MERGE8 and int(d["ty_g"]) in MULTI_TY and int(d["ty_d"]) in MULTI_TY:
                tmax = np_ // 8 + n_exp
                K.build_tiles(buf["sstart"], buf["slen"], n_exp, 8, tmax, buf["tile_e"],
                              buf["tile_t0"], buf["ntiles"])
                K.gate_up_multi8(d["ty_g"], wg, wu, fd, H, buf["xq"], buf["xs"], buf["xa"],
                                 buf["ptok"], buf["sstart"], buf["slen"], buf["tile_e"],
                                 buf["tile_t0"], tmax, buf["he"], ntiles_dev=buf["ntiles"])
            else:
                K.gate_upT(d["ty_g"], wg, wu, fd, H, buf["xq"], buf["xs"], buf["xa"],
                           buf["pslot"], buf["ptok"], np_, buf["he"])
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  |he|=%.5f |wg|=%.5f" % (float(cp.linalg.norm(buf["he"][:np_ * fd])),
                                                  float(cp.linalg.norm(wg))), flush=True)
            K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
            if MERGE8 and int(d["ty_g"]) in MULTI_TY and int(d["ty_d"]) in MULTI_TY:
                K.down_multi8(d["ty_d"], wd, H, fd, buf["hq"], buf["hs"], buf["ha"],
                              buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"],
                              np_ // 8 + n_exp, buf["parts"], ntiles_dev=buf["ntiles"])
            else:
                K.downT(d["ty_d"], wd, H, fd, buf["hq"], buf["hs"], buf["ha"], buf["pslot"], np_,
                        buf["parts"])
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  |parts|=%.5f" % float(cp.linalg.norm(buf["parts"][:np_ * H])), flush=True)
            K.combineT(buf["parts"], buf["pwt"], buf["ptok"], np_, H, n, buf["yexp"])
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  MoE: |yexp|=%.5f" % float(cp.linalg.norm(buf["yexp"][n - 1])), flush=True)
            gmv(d["sh_gate"], d["ty_sh_gate"], fd, H, buf["xq"], buf["xs"], buf["xa"], h, buf["shg"], n, fd)
            gmv(d["sh_up"], d["ty_sh_up"], fd, H, buf["xq"], buf["xs"], buf["xa"], h, buf["shu"], n, fd)
            K.silu_mul(buf["shg"], buf["shu"], buf["shh"], n * fd)
            K.q8_into(buf["shh"], n * fd, buf["shq"], buf["shs"], buf["sha"])
            gmv(d["sh_down"], d["ty_sh_down"], H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"], buf["ysh"], n, H)
            gmv(d["sh_g"], d["ty_sh_g"], 1, H, buf["xq"], buf["xs"], buf["xa"], h, buf["sg"], n, 1)
            K.addgatedT(buf["yexp"], buf["ysh"], buf["sg"], buf["y"], H, n)
            if DEBUG and l == 0:
                cp.cuda.runtime.deviceSynchronize()
                print("  MoE: |ysh|=%.5f |sg|=%.5f |y|=%.5f" % (
                    float(cp.linalg.norm(buf["ysh"][n - 1])), float(buf["sg"][n - 1, 0]),
                    float(cp.linalg.norm(buf["y"][n - 1]))), flush=True)
            K.addscale(X_all[t0:t0 + n], buf["y"], H_all[t0:t0 + n], n * H, 1.0)
            if DEBUG:
                cp.cuda.runtime.deviceSynchronize()
                print("L%02d h=%.5f x=%.5f hn=%.5f y=%.5f" % (
                    l, float(cp.linalg.norm(H_all[N - 1])), float(cp.linalg.norm(X_all[N - 1])),
                    float(cp.linalg.norm(HN_all[N - 1])), float(cp.linalg.norm(buf["y"][n - 1]))), flush=True)

    NL = int(os.environ.get("KINDI_ONLY_L", "0")) or L
    main_wait = 0.0
    t0 = time.perf_counter()
    streamer.start(0, 0)
    for l in range(NL):
        if l + 1 < NL:
            streamer.start(l + 1, (l + 1) & 1)   # other buffer is free after moe(l-1)
        mixer(l)
        t1 = time.perf_counter()
        streamer.done[l & 1].wait()
        main_wait += time.perf_counter() - t1
        if streamer.err is not None:
            raise streamer.err
        if DEBUG and l == 0:
            cp.cuda.runtime.deviceSynchronize()
            d0 = w[0]
            mm0, base0 = d0["gg"]
            print("  buf0 |wg1M|=%.1f dev@1M=%s src@1M=%s ptr=%s up=%s" % (
                float(cp.linalg.norm(d0["wg0"][:1000000].astype(cp.float32))),
                cp.asnumpy(d0["wg0"][1000000:1000008]).tolist(),
                np.frombuffer(mm0, np.uint8, 8, base0 + 1000000).tolist(),
                hex(int(d0["wg0"].data.ptr)), hex(streamer.up.ptr)), flush=True)
        moe(l, l & 1)
        streamer.moe_done[l & 1].record()
    streamer.join()
    cp.cuda.runtime.deviceSynchronize()
    dt = time.perf_counter() - t0

    print("stage: %.1f s worker, copy %.1f s, wait %.1f s, main wait %.1f s" % (
        streamer.stage_s, streamer.t_copy, streamer.t_wait, main_wait), flush=True)
    print("exact layer-major: %d tokens in %.2f s = %.1f tok/s (%.1f GB staged, %.2f GB/s)" % (
        N, dt, N / dt, streamer.bytes / 1e9, streamer.bytes / 1e9 / dt), flush=True)
    prows = sorted(set([int(x) for x in PROBE if 0 <= int(x) < N] + [N - 1]))
    for r in prows:
        K.rmsT(H_all[r:r + 1], out_norm, buf["x"][:1], H, 1, eps)
        K.q8_into(buf["x"][:H], H, buf["xq"], buf["xs"], buf["xa"])
        gmv(out_w, out_ty, out_rows, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["logits"],
            1, out_rows)
        cp.cuda.runtime.deviceSynchronize()
        lg = cp.asnumpy(buf["logits"])
        print("row %d argmax %d top5 %s" % (r, int(np.argmax(lg)), np.argsort(-lg)[:5].tolist()),
              flush=True)


if __name__ == "__main__":
    main()
