"""Ornith-1.5-122B on the card: dense resident (5.14 GB), head 0.81 GB, experts streamed per layer.

The 122B is the same architecture as the running 35B (attention every 4th layer, Gated DeltaNet
otherwise, 256 experts x top-8, shared expert), with H=3072, C = 2*nk*dk + nv*dv = 12288, Fd=1024.
What does not fit is the 72.8 GB of experts, so each layer's eight picks are uploaded into a small ring
before its MoE - every pick is computed, so the output is exact, not the plan's zero-weight fast path.

Run: python hip_moe/test_ornith122.py
"""
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import torch
torch.ones(1, device="cuda")
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q
from kindi_hip.rocm import get_runtime, HIP_MEMCPY_HOST_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST
from kindi_hip.cupy_shim import get_elapsed_time

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf")
F_IDS = os.environ.get("KINDI_IDS_FILE")
PROMPT = ([int(x) for x in open(F_IDS).read().split()] if F_IDS
          else [int(x) for x in os.environ.get("KINDI_IDS", "760,6511,314").split(",")])
K = Kernels()
m = Model(P)
W = m.w
H, L, nh, nkv, hd, rdim = m.H, m.L, m.nh, m.nkv, m.hd, m.rope_dim
nv, nk, dk, dv = m.ssm_heads, m.ssm_groups, m.ssm_state, 128
C = 2 * nk * dk + nv * dv
n_exp, nused, kw, eps = m.n_exp, m.n_used, 4, m.eps
fd = int(W.t["blk.0.ffn_gate_exps.weight"][2][1])
SLOTS = int(os.environ.get("KINDI_SLOTS", "16"))
SCRATCH = int(os.environ.get("KINDI_SCRATCH", "4"))
OLD_UPLOAD = int(os.environ.get("KINDI_FAST_OLD", "0"))
MODE = os.environ.get("KINDI_MODE", "ring")          # ring | calib | plan
USAGE = os.environ.get("KINDI_USAGE", os.path.join(ROOT, "kindi", "ornith122-experts.json"))
BUDGET = int(float(os.environ.get("KINDI_CARD_GB", "6.0")) * 1e9)
TRACE = None
DEBUG = int(os.environ.get("KINDI_DEBUG", "0"))
NOEXP = int(os.environ.get("KINDI_NOEXP", "0"))
NANCHK = int(os.environ.get("KINDI_DBG_NAN", "0"))
CTX = int(os.environ.get("KINDI_CTX", "256"))
HOST_GB = float(os.environ.get("KINDI_HOST_CACHE_GB", "0"))
ROT4 = int(os.environ.get("KINDI_ROT4", "1"))
ATTN_KG = int(os.environ.get("KINDI_ATTN_KG", "1"))
EXPERT_GB = float(os.environ.get("KINDI_EXPERT_GB", "7.4"))
PROF = int(os.environ.get("KINDI_PROF", "0"))
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
attn_layers = set(l for l in range(L) if (l + 1) % m.interval == 0)
print("H=%d L=%d nh=%d nkv=%d hd=%d | C=%d nk=%d dk=%d nv=%d dv=%d | nexp=%d nused=%d fd=%d | attn %d layers" % (
    H, L, nh, nkv, hd, C, nk, dk, nv, dv, n_exp, nused, fd, len(attn_layers)), flush=True)


def tens(name, nsl=None):
    mm, base, ne, ty = W.t[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    n = nsl if nsl else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows * n, base)), ty, rows, cols


def vec(name):
    return cp.asarray(W.get(name).float().numpy().reshape(-1))


t0 = time.perf_counter()
layers = []
for l in range(L):
    p = "blk.%d." % l
    d = {"an": vec(p + "attn_norm.weight"), "pn": vec(p + "post_attention_norm.weight"),
         "router": tens(p + "ffn_gate_inp.weight"), "shg": tens(p + "ffn_gate_shexp.weight"),
         "shu": tens(p + "ffn_up_shexp.weight"), "shd": tens(p + "ffn_down_shexp.weight"),
         "sh_g": tens(p + "ffn_gate_inp_shexp.weight")}
    if l in attn_layers:
        for k, nm in (("q", "attn_q.weight"), ("k", "attn_k.weight"), ("v", "attn_v.weight"),
                      ("o", "attn_output.weight")):
            d[k] = tens(p + nm)
        d["qn"] = vec(p + "attn_q_norm.weight"); d["kn"] = vec(p + "attn_k_norm.weight")
        if ROT4:
            rb = (hd // 32) * 14
            d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8); d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
        else:
            d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32); d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
    else:
        for k, nm in (("qkv", "attn_qkv.weight"), ("ag", "attn_gate.weight"), ("be", "ssm_beta.weight"),
                      ("al", "ssm_alpha.weight"), ("so", "ssm_out.weight")):
            d[k] = tens(p + nm)
        d["cw"] = vec(p + "ssm_conv1d.weight"); d["ssma"] = vec(p + "ssm_a")
        d["dtb"] = vec(p + "ssm_dt.bias"); d["sn"] = vec(p + "ssm_norm.weight")
        d["prev"] = cp.zeros((kw - 1, C), cp.float32); d["S"] = cp.zeros((nv, dk, dv), cp.float32)
    mmg, baseg, neg, tyg = W.t[p + "ffn_gate_exps.weight"]
    d["ty_g"], d["ebg"] = tyg, Q.nbytes(tyg, int(neg[0])) * int(neg[1])
    mmu, baseu = W.t[p + "ffn_up_exps.weight"][:2]
    mmd, based, ned, tyd = W.t[p + "ffn_down_exps.weight"]
    d["ty_d"], d["ebd"] = tyd, Q.nbytes(tyd, int(ned[0])) * int(ned[1])
    d["gg"] = (mmg, baseg)        # each tensor keeps its own mmap/offset for the ring uploads
    d["ggu"] = (mmu, baseu)
    d["ggd"] = (mmd, based)
    nsl0 = SLOTS if MODE in ("ring", "calib") else 1
    d["wg"] = cp.zeros(d["ebg"] * nsl0, np.uint8)
    d["wu"] = cp.zeros(d["ebg"] * nsl0, np.uint8)
    d["wd"] = cp.zeros(d["ebd"] * nsl0, np.uint8)
    d["nsl"] = nsl0
    d["map"] = {}; d["slot_of"] = {}; d["next"] = 0
    d["sm"] = cp.asarray(np.full(n_exp, -1, np.int32))
    layers.append(d)
out_w, out_ty, out_rows, out_cols = tens("output.weight")
out_norm = vec("output_norm.weight")
cp.cuda.runtime.deviceSynchronize()
print("dense resident in %.1f s, free %.1f GB" % (time.perf_counter() - t0, torch.cuda.mem_get_info()[0] / 1e9), flush=True)


class FastRead(object):
    """Direct ReadFile -> one of four pinned buffers -> async H2D into the expert slot."""

    def __init__(self):
        self.rt = get_runtime()
        self.hip = self.rt.hip
        self.direct = int(os.environ.get("KINDI_DIRECT_IO", "1"))
        self.paths = {id(mm): fh.name for fh, mm in W.files}
        self.handles = {}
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
        size = max(max(d["ebg"] for d in layers), max(d["ebd"] for d in layers)) + 8192
        self.pin = [cp.cuda.alloc_pinned_memory(size) for _ in range(4)]
        maxrec = max(2 * d["ebg"] + d["ebd"] + 3 * 4096 for d in layers)
        self.pin_rec = cp.cuda.alloc_pinned_memory(maxrec + 4096 + 8192)
        self.ev = [cp.cuda.Event() for _ in range(4)]
        self.st = cp.cuda.Stream()
        self.token_done = cp.cuda.Event()
        # async router mailbox: one pinned D2H that waits on topk only
        self.mail_i = cp.cuda.alloc_pinned_memory(2 * nused * 4)
        self.mail_w = cp.cuda.alloc_pinned_memory(nused * 4)
        self.mail_ev = cp.cuda.Event()
        self.mail_done = cp.cuda.Event()
        self.mail_st = cp.cuda.Stream()
        self.stage_ev = cp.cuda.Event()
        self.pslot_pin = [cp.cuda.alloc_pinned_memory(nused * 4) for _ in range(L)]
        self.pwt_pin = [cp.cuda.alloc_pinned_memory(nused * 4) for _ in range(L)]
        self.sync_each = int(os.environ.get("KINDI_FAST_SYNC", "0"))
        self.n = 0
        self.bytes = 0
        # host-RAM expert arena: one LRU slot pool per layer, all reads land here once
        self.host = None
        self.host_nslots = 0
        self.host_map = [dict() for _ in range(L)]
        self.host_free = [0] * L
        self.host_layer_off = [0] * L
        self.host_slot_bytes = [0] * L
        self.host_hits = self.host_misses = 0
        self.host_preload_s = 0.0
        self.n_ssd = 0
        self.t_ssd = self.t_h2d = 0.0

    def setup_host(self, nsl):
        if not nsl or sum(nsl) == 0:
            return 0
        off = 0
        for l, d in enumerate(layers):
            self.host_layer_off[l] = off
            self.host_slot_bytes[l] = 4096 + d.get("rec", 2 * d["ebg"] + d["ebd"] + 3 * 4096)
            off += nsl[l] * self.host_slot_bytes[l]
        self.host = cp.cuda.alloc_pinned_memory(off)
        self.host_nslots = list(nsl)
        self.host_free = [0] * L
        print("host tier: %d experts, %.2f GB pinned" % (sum(nsl), off / 1e9), flush=True)
        return sum(nsl)

    def _read_to(self, dst, mm, off, k):
        delta = (off & 4095) if self.direct else 0
        got = self._read(dst - delta, mm, off, k)
        if got != delta:
            raise RuntimeError("host read alignment %d != %d" % (got, delta))

    def preload(self, l, experts):
        if self.host is None:
            return
        d = layers[l]
        m = self.host_map[l]
        ebg, ebd = d["ebg"], d["ebd"]
        slot = self.host_free[l]
        t0 = time.perf_counter()
        for e in experts:
            e = int(e)
            if e in m:
                continue
            if slot >= self.host_nslots[l]:
                raise RuntimeError("host tier overflow at layer %d" % l)
            base = self.host.ptr + self.host_layer_off[l] + slot * self.host_slot_bytes[l]
            for mmk, dst, eb in (("gg", base + 4096, ebg), ("ggu", base + 4096 + ebg + 4096, ebg),
                                 ("ggd", base + 4096 + 2 * ebg + 2 * 4096, ebd)):
                mm, tbase = d[mmk]
                self._read_to(dst, mm, tbase + e * eb, eb)
            m[e] = slot
            slot += 1
        self.host_free[l] = slot
        self.t_ssd += time.perf_counter() - t0

    def _host_get(self, l, e):
        slot = self.host_map[l].get(int(e))
        if slot is None:
            self.host_misses += 1
            return -1
        self.host_hits += 1
        return slot

    def read_router(self, idx, wt):
        """pinned D2H of top-k ids/weights, waiting on the topk kernel only"""
        self.mail_ev.record()                       # after topk on the compute stream
        self.mail_st.wait_event(self.mail_ev)       # own stream: no wait behind expert uploads
        rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(self.mail_i.ptr), ctypes.c_void_p(int(idx.data.ptr)),
                                     ctypes.c_size_t(2 * nused * 4), HIP_MEMCPY_DEVICE_TO_HOST,
                                     ctypes.c_void_p(self.mail_st.ptr))
        self.rt.check(rc, "hipMemcpyAsync(router)")
        self.mail_done.record(self.mail_st)
        self.mail_done.synchronize()
        raw = np.frombuffer((ctypes.c_int32 * (2 * nused)).from_address(self.mail_i.ptr), dtype=np.int32).copy()
        ids = raw[:nused].tolist()
        ws = raw[nused:].view(np.float32)
        return ids, ws

    def stage_slots(self, l, slots, ws, pdst):
        """one 64 B pslot+pwt upload per layer; the compute stream waits on stage_ev"""
        pw_np[:nused] = slots
        pw_np[nused:] = np.asarray(ws, np.float32).view(np.int32)
        ctypes.memmove(pw_pin[l].ptr, pw_np.ctypes.data, 2 * nused * 4)
        rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(int(pdst.data.ptr)), ctypes.c_void_p(pw_pin[l].ptr),
                                     ctypes.c_size_t(2 * nused * 4), HIP_MEMCPY_HOST_TO_DEVICE,
                                     ctypes.c_void_p(self.st.ptr))
        self.rt.check(rc, "hipMemcpyAsync(slots)")

    def stage_done(self):
        self.stage_ev.record(self.st)
        cp.cuda.Stream.null.wait_event(self.stage_ev)

    def _read(self, ptr, mm, off, k):
        if self.k32 is not None:
            path = self.paths[id(mm)]
            h = self.handles.get(path)
            if h is None:
                flags = 0x08000000 | (0x20000000 if self.direct else 0)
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

    def enqueue(self, l, e, s):
        d = layers[l]
        slot = self._host_get(l, e) if self.host is not None else -1
        if slot >= 0:
            base = self.host.ptr + self.host_layer_off[l] + slot * self.host_slot_bytes[l]
            ebg, ebd = d["ebg"], d["ebd"]
            rec = d.get("rec", 0)
            t0 = time.perf_counter()
            if rec:
                dst = int(d["wg"].data.ptr) + s * rec
                rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(base + 4096),
                                             ctypes.c_size_t(rec), HIP_MEMCPY_HOST_TO_DEVICE,
                                             ctypes.c_void_p(self.st.ptr))
                self.rt.check(rc, "hipMemcpyAsync(record)")
                self.bytes += rec
            else:
                for key, src, eb in (("wg", base + 4096, ebg), ("wu", base + 4096 + ebg + 4096, ebg),
                                     ("wd", base + 4096 + 2 * ebg + 2 * 4096, ebd)):
                    dst = int(d[key].data.ptr) + s * eb
                    rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src),
                                                 ctypes.c_size_t(eb), HIP_MEMCPY_HOST_TO_DEVICE,
                                                 ctypes.c_void_p(self.st.ptr))
                    self.rt.check(rc, "hipMemcpyAsync")
                    self.bytes += eb
            self.t_h2d += time.perf_counter() - t0
            if self.sync_each:
                self.st.synchronize()
            return
        rec = d.get("rec", 0)
        if rec:
            pbase = self.pin_rec.ptr
            ebg, ebd = d["ebg"], d["ebd"]
            for mmk, off, eb in (("gg", 0, ebg), ("ggu", ebg + 4096, ebg),
                                 ("ggd", 2 * ebg + 2 * 4096, ebd)):
                mm, tbase = d[mmk]
                self._read_to(pbase + 4096 + off, mm, tbase + e * eb, eb)
            dst = int(d["wg"].data.ptr) + s * rec
            rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(pbase + 4096),
                                         ctypes.c_size_t(rec), HIP_MEMCPY_HOST_TO_DEVICE,
                                         ctypes.c_void_p(self.st.ptr))
            self.rt.check(rc, "hipMemcpyAsync(record)")
            self.bytes += rec
            if self.sync_each:
                self.st.synchronize()
            return
        for mmk, key, eb in (("gg", "wg", d["ebg"]), ("ggu", "wu", d["ebg"]), ("ggd", "wd", d["ebd"])):
            mm, base = d[mmk]
            j = self.n & 3
            if self.n >= 4:
                self.ev[j].synchronize()
            delta = self._read(self.pin[j].ptr, mm, base + e * eb, eb)
            dst = int(d[key].data.ptr) + s * eb
            rc = self.hip.hipMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(self.pin[j].ptr + delta),
                                         ctypes.c_size_t(eb), HIP_MEMCPY_HOST_TO_DEVICE,
                                         ctypes.c_void_p(self.st.ptr))
            self.rt.check(rc, "hipMemcpyAsync")
            self.ev[j].record(self.st)
            self.n += 1
            self.bytes += eb
        if self.sync_each:
            self.st.synchronize()

    def sync(self):
        self.st.synchronize()


FAST = FastRead()

xq = cp.zeros(C, cp.int8); xs = cp.zeros(C // 32, cp.float32); xa = cp.zeros(C // 32, cp.int32)
hq8 = cp.zeros(H, cp.int8); hs8 = cp.zeros(H // 32, cp.float32); ha8 = cp.zeros(H // 32, cp.int32)
oq = cp.zeros(nv * dv, cp.int8); os_ = cp.zeros(nv * dv // 32, cp.float32); oa = cp.zeros(nv * dv // 32, cp.int32)
qkv = cp.zeros(C, cp.float32); z = cp.zeros(nv * dv, cp.float32)
b = cp.zeros(nv, cp.float32); a = cp.zeros(nv, cp.float32); o = cp.zeros(nv * dv, cp.float32)
qg = cp.zeros(2 * nh * hd, cp.float32); kk = cp.zeros(nkv * hd, cp.float32); vv = cp.zeros(nkv * hd, cp.float32)
oa2 = cp.zeros(nh * hd, cp.float32)
aq = cp.zeros(nh * hd, cp.int8); as_ = cp.zeros(nh * hd // 32, cp.float32); aa = cp.zeros(nh * hd // 32, cp.int32)
h = cp.zeros(H, cp.float32); x = cp.zeros(H, cp.float32); y = cp.zeros(H, cp.float32)
r = cp.zeros(n_exp, cp.float32); mr = cp.zeros(2 * nused, cp.int32)
idx = mr[:nused]; wt = mr[nused:]
pw = cp.zeros((L, 2 * nused), cp.int32)
pmax = nkv * 64 * (nh // nkv)
pm = cp.zeros(pmax, cp.float32); pl = cp.zeros(pmax, cp.float32)
part = cp.zeros((pmax, hd), cp.float32)
ptok = cp.zeros(nused, cp.int32)
pslot = pw[0][:nused]; pwt = pw[0][nused:]
pw_pin = [cp.cuda.alloc_pinned_memory(2 * nused * 4) for _ in range(L)]
pslot_np = np.zeros(nused, np.int32); pwt_np = np.zeros(nused, np.float32)
pw_np = np.zeros(2 * nused, np.int32)
he = cp.zeros(nused * fd, cp.float32); hq = cp.zeros(nused * fd, cp.int8)
hs = cp.zeros(nused * fd // 32, cp.float32); ha = cp.zeros(nused * fd // 32, cp.int32)
parts = cp.zeros(nused * H, cp.float32); yexp = cp.zeros(H, cp.float32)
shg = cp.zeros(fd, cp.float32); shu = cp.zeros(fd, cp.float32); shh = cp.zeros(fd, cp.float32)
shq = cp.zeros(fd, cp.int8); shs = cp.zeros(fd // 32, cp.float32); sha = cp.zeros(fd // 32, cp.int32)
ysh = cp.zeros(H, cp.float32); sg = cp.zeros(1, cp.float32)
logits = cp.zeros(out_rows, cp.float32)
uploads = [0]
ss = cp.zeros(n_exp + 1, cp.int32); sl = cp.zeros(n_exp, cp.int32)
pev = [[cp.cuda.Event() for _ in range(7)] for _ in range(L)] if PROF else None
prof = [0.0] * 7


def setup_plan():
    """static placement: card = hottest picks/byte, host = residual active union + margin, disk = rest"""
    from kindi.moe import MoESpec, Usage, plan
    eb = {l: 2 * layers[l]["ebg"] + layers[l]["ebd"] for l in range(L)}
    spec = MoESpec(range(L), n_exp, nused, eb)
    use = Usage.load(spec, USAGE)
    free = torch.cuda.mem_get_info()[0]
    vram = int(min(EXPERT_GB * 1e9, max(0.0, free - 0.6e9)))
    pl0 = plan(spec, use, vram, min_card=nused)
    need_host = 0.0
    if use.has_counts():
        for l in range(L):
            c = use.counts[l]
            for e in pl0.on(l, "host"):
                if c[e] > 0:
                    need_host += eb[l]
    if HOST_GB > 0:
        host_bytes = int(HOST_GB * 1e9)
    else:
        host_bytes = int(min(24e9, need_host + 2e9)) if need_host else None
    pl = plan(spec, use, vram, host_bytes=host_bytes, min_card=nused)
    hb = sum(eb[l] * pl.count(l, "host") for l in range(L))
    print("plan: %s | host %d experts %.2f GB | disk %d" % (
        pl.describe(), sum(pl.count(l, "host") for l in range(L)), hb / 1e9,
        sum(pl.count(l, "disk") for l in range(L))), flush=True)
    print("  served: card %.1f%% host %.1f%%" % (
        100 * (pl.served("card") or 0.0), 100 * (pl.served("host") or 0.0)), flush=True)
    t0 = time.perf_counter(); total = 0; host_nsl = []
    for l in range(L):
        d = layers[l]
        card = [int(e) for e in pl.on(l, "card")]
        hostl = [int(e) for e in pl.on(l, "host")]
        nsl = len(card); d["nplan"] = nsl; d["nscratch"] = SCRATCH
        d["nsl"] = nsl + SCRATCH; total += nsl
        ebg, ebd = d["ebg"], d["ebd"]
        rec = 2 * ebg + ebd + 3 * 4096
        d["rec"] = rec
        arena = np.zeros(d["nsl"] * rec, np.uint8)
        mmg, bg = d["gg"]; mmu, bu = d["ggu"]; mmd, bd = d["ggd"]
        for i, e in enumerate(card):
            o = i * rec
            arena[o:o + ebg] = np.frombuffer(mmg, np.uint8, ebg, bg + e * ebg)
            arena[o + ebg + 4096:o + 2 * ebg + 4096] = np.frombuffer(mmu, np.uint8, ebg, bu + e * ebg)
            arena[o + 2 * ebg + 2 * 4096:o + 2 * ebg + 2 * 4096 + ebd] = \
                np.frombuffer(mmd, np.uint8, ebd, bd + e * ebd)
        d["arena"] = cp.asarray(arena)
        d["wg"] = d["arena"]
        d["wu"] = d["arena"][ebg + 4096:]
        d["wd"] = d["arena"][2 * ebg + 2 * 4096:]
        d["smap"] = {}; d["sold"] = {}; d["snext"] = 0
        sm = np.full(n_exp, -1, np.int32)
        for i, e in enumerate(card):
            sm[e] = i
        d["smh"] = sm
        d["_host_list"] = hostl
        host_nsl.append(len(hostl))
        d["sm"][...] = cp.asarray(sm)
    cp.cuda.runtime.deviceSynchronize()
    used = sum(layers[l]["rec"] * layers[l]["nplan"] for l in range(L))
    print("resident: %d experts, %.2f GB, uploaded in %.1f s, free %.1f GB" % (
        total, used / 1e9, time.perf_counter() - t0,
        torch.cuda.mem_get_info()[0] / 1e9), flush=True)
    nhost = FAST.setup_host(host_nsl)
    if nhost:
        t0 = time.perf_counter()
        for l in range(L):
            FAST.preload(l, layers[l]["_host_list"])
        print("host preload: %d experts, %.2f s" % (nhost, time.perf_counter() - t0), flush=True)
    FAST.host_hits = FAST.host_misses = 0


def ensure(l, e, pinned):
    d = layers[l]
    s = d["map"].get(e)
    if s is not None:
        pinned.add(s); return s
    for _ in range(SLOTS):
        s = d["next"]; d["next"] = (d["next"] + 1) % SLOTS
        if s not in pinned: break
    old = d["slot_of"].get(s)
    if old is not None:
        del d["map"][old]
    if OLD_UPLOAD:
        for mmk, key, eb in (("gg", "wg", d["ebg"]), ("ggu", "wu", d["ebg"]), ("ggd", "wd", d["ebd"])):
            mm, base = d[mmk]
            d[key][s * eb:(s + 1) * eb] = cp.asarray(np.frombuffer(mm, np.uint8, eb, base + e * eb))
    else:
        FAST.enqueue(l, e, s)
    d["slot_of"][s] = e; d["map"][e] = s; pinned.add(s); uploads[0] += 1
    return s


def upload_slot(l, e, s):
    if OLD_UPLOAD:
        d = layers[l]
        for mmk, key, eb in (("gg", "wg", d["ebg"]), ("ggu", "wu", d["ebg"]), ("ggd", "wd", d["ebd"])):
            mm, base = d[mmk]
            d[key][s * eb:(s + 1) * eb] = cp.asarray(np.frombuffer(mm, np.uint8, eb, base + e * eb))
    else:
        FAST.enqueue(l, e, s)
    uploads[0] += 1


def gmv(w, ty, rows, cols, xq_, xs_, xa_, xf, out, ldy):
    nb = cols // 32
    if ty == 8:
        K.gemmT8(w, rows, cols, xq_, xs_, out, 1, ldy); return
    if ty == 0:
        K.f32mvT(w, rows, cols, xf, out, 1, ldy); return
    K.mv4k(ty, w, rows, cols, xq_, xs_, xa_, out)


def step(tok, pos):
    FAST.token_done.synchronize()   # the previous token's kernels must be done with its slots
    h[...] = cp.asarray(W.rows("token_embd.weight", [tok]).float().numpy()[0])
    posd[...] = pos
    NL = int(os.environ.get("KINDI_ONLY_L", "0")) or L
    for l in range(NL):
        d = layers[l]
        if PROF: pev[l][0].record()
        K.rms(h, d["an"], x, H, eps)
        K.q8_into(x, H, hq8, hs8, ha8)
        if l in attn_layers:
            gmv(d["q"][0], d["q"][1], 2 * nh * hd, H, hq8, hs8, ha8, x, qg, 2 * nh * hd)
            gmv(d["k"][0], d["k"][1], nkv * hd, H, hq8, hs8, ha8, x, kk, nkv * hd)
            gmv(d["v"][0], d["v"][1], nkv * hd, H, hq8, hs8, ha8, x, vv, nkv * hd)
            if ROT4:
                if ATTN_KG:
                    splits = max(1, min(64, (pos + 2048) // 2048))
                    K.attn_rot4_kg(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"],
                                   pm, pl, part, oa2, nh, nkv, hd, rdim, l, splits, eps, scale)
                else:
                    K.attn_rot4(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"], oa2,
                                nh, nkv, hd, rdim, l, eps, scale)
            else:
                K.attn(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"], oa2,
                       nh, nkv, hd, rdim, eps, scale)
            K.q8_into(oa2, nh * hd, aq, as_, aa)
            gmv(d["o"][0], d["o"][1], H, nh * hd, aq, as_, aa, oa2, y, H)
        else:
            gmv(d["qkv"][0], d["qkv"][1], C, H, hq8, hs8, ha8, x, qkv, C)
            gmv(d["ag"][0], d["ag"][1], nv * dv, H, hq8, hs8, ha8, x, z, nv * dv)
            gmv(d["be"][0], d["be"][1], nv, H, hq8, hs8, ha8, x, b, nv)
            gmv(d["al"][0], d["al"][1], nv, H, hq8, hs8, ha8, x, a, nv)
            K.gdnT(qkv, z, b, a, d["cw"], d["prev"], kw, d["ssma"], d["dtb"], d["sn"], d["S"], o,
                   nk, nv, dk, dv, C, eps, 1)
            K.q8_into(o, nv * dv, oq, os_, oa)
            gmv(d["so"][0], d["so"][1], H, nv * dv, oq, os_, oa, o, y, H)
            if DEBUG and l == 0 and pos == len(PROMPT) - 1:
                torch.cuda.synchronize()
                print("  L0 stages: |h_in|=%.5f |xn|=%.5f |qkv|=%.5f |z|=%.5f |b|=%.5f |a|=%.5f |o|=%.5f |S|=%.5f |y|=%.5f" % (
                    float(np.linalg.norm(cp.asnumpy(h))), float(np.linalg.norm(cp.asnumpy(x))),
                    float(np.linalg.norm(cp.asnumpy(qkv))), float(np.linalg.norm(cp.asnumpy(z))),
                    float(np.linalg.norm(cp.asnumpy(b))), float(np.linalg.norm(cp.asnumpy(a))),
                    float(np.linalg.norm(cp.asnumpy(o))), float(np.linalg.norm(cp.asnumpy(d["S"]))),
                    float(np.linalg.norm(cp.asnumpy(y)))), flush=True)
        K.addscale(h, y, x, H, 1.0)
        K.rms(x, d["pn"], h, H, eps)
        K.q8_into(h, H, hq8, hs8, ha8)
        if PROF: pev[l][1].record()
        gmv(d["router"][0], d["router"][1], n_exp, H, hq8, hs8, ha8, h, r, n_exp)
        K.topk(r, n_exp, nused, idx, wt)
        if PROF: pev[l][2].record()
        # shared expert first: the GPU works on it while the CPU stages the routed experts
        gmv(d["shg"][0], d["shg"][1], fd, H, hq8, hs8, ha8, h, shg, fd)
        gmv(d["shu"][0], d["shu"][1], fd, H, hq8, hs8, ha8, h, shu, fd)
        K.silu_mul(shg, shu, shh, fd)
        K.q8_into(shh, fd, shq, shs, sha)
        gmv(d["shd"][0], d["shd"][1], H, fd, shq, shs, sha, shh, ysh, H)
        gmv(d["sh_g"][0], d["sh_g"][1], 1, H, hq8, hs8, ha8, h, sg, 1)
        if PROF: pev[l][3].record()
        if MODE == "plan":
            K.route(idx, d["sm"], wt, nused, 1, pslot, ptok, pwt, d["nsl"], ss, sl)
            psp, pwp = pslot, pwt
        elif MODE == "stream":
            ids, ws = FAST.read_router(idx, wt)
            if os.environ.get("KINDI_DBG_IDS"):
                print("  L%02d ids %s" % (l, ids), flush=True)
            slots = []
            for e in ids:
                e = int(e); s = int(d["smh"][e])
                if s < 0 and SCRATCH > 0:
                    s = d["smap"].get(e)
                    if s is None:
                        s = d["nplan"] + (d["snext"] % SCRATCH); d["snext"] += 1
                        old = d["sold"].get(s)
                        if old is not None: del d["smap"][old]
                        upload_slot(l, e, s); d["smap"][e] = s; d["sold"][s] = e
                if s < 0: s = 0
                slots.append(s)
            pslot_np[:] = slots; pwt_np[:] = ws
            FAST.stage_slots(l, pslot_np, pwt_np, pw[l])
            psp, pwp = pw[l][:nused], pw[l][nused:]
        else:
            ids = cp.asnumpy(idx).tolist(); ws = cp.asnumpy(wt)
            if TRACE is not None:
                for e in ids:
                    TRACE[l][e] += 1.0
            pinned = set()
            slots = [ensure(l, e, pinned) for e in ids]
            pslot_np[:] = slots; pwt_np[:] = ws
            pslot[...] = pslot_np; pwt[...] = pwt_np
            psp, pwp = pslot, pwt
        if DEBUG and l == 0:
            torch.cuda.synchronize()
            print("      L0 picks %s slots %s |h| %.4f" % (ids, slots, float(np.linalg.norm(cp.asnumpy(h)))), flush=True)
        if MODE == "stream":
            FAST.stage_done()
        elif MODE != "plan":
            FAST.sync()
        if PROF: pev[l][4].record()
        if NOEXP:
            yexp[...] = 0
        else:
            K.gate_upT(d["ty_g"], d["wg"], d["wu"], fd, H, hq8, hs8, ha8, psp, ptok, nused, he, stride=d.get("rec", 0))
            K.q8_into(he, nused * fd, hq, hs, ha)
            K.downT(d["ty_d"], d["wd"], H, fd, hq, hs, ha, psp, nused, parts, stride=d.get("rec", 0))
            K.combineT(parts, pwp, ptok, nused, H, 1, yexp)
        if DEBUG and l == 0 and pos == len(PROMPT) - 1:
            torch.cuda.synchronize()
            print("  MoE: |yexp|=%.5f" % float(np.linalg.norm(cp.asnumpy(yexp))), flush=True)
        if PROF: pev[l][5].record()
        K.addgatedT(yexp, ysh, sg, y, H, 1)
        if PROF: pev[l][6].record()
        if DEBUG and l == 0 and pos == len(PROMPT) - 1:
            torch.cuda.synchronize()
            print("  MoE: |ysh|=%.5f |sg|=%.5f |y|=%.5f" % (
                float(np.linalg.norm(cp.asnumpy(ysh))), float(cp.asnumpy(sg)[0]),
                float(np.linalg.norm(cp.asnumpy(y)))), flush=True)
        if NANCHK:
            torch.cuda.synchronize()
            nan_a = cp.asnumpy(yexp)
            if not np.isfinite(nan_a).all():
                print("NAN yexp L%d pos%d |yexp|=%s" % (l, pos, nan_a[:4]), flush=True)
                raise SystemExit(3)
        K.addscale(x, y, h, H, 1.0)
        if DEBUG:
            torch.cuda.synchronize()
            print("   L%02d %s |h| %.4f |y| %.4f |attn/mix| %.4f" % (
                l, "attn" if l in attn_layers else "gdn ", float(np.linalg.norm(cp.asnumpy(h))),
                float(np.linalg.norm(cp.asnumpy(y))), float(np.linalg.norm(cp.asnumpy(x)))), flush=True)
    K.rms(h, out_norm, x, H, eps)
    K.q8_into(x, H, hq8, hs8, ha8)
    K.mv4k(out_ty, out_w, out_rows, H, hq8, hs8, ha8, logits)
    FAST.token_done.record()
    if PROF:
        FAST.token_done.synchronize()
        pairs = ((0, 1, "mix"), (1, 2, "route"), (2, 3, "shared"), (3, 4, "stage+h2d"),
                 (4, 5, "expert"), (5, 6, "add"))
        for a_, b_, nm in pairs:
            prof[["mix", "route", "shared", "stage+h2d", "expert", "add", "tail"].index(nm)] += sum(
                get_elapsed_time(pev[l][a_], pev[l][b_]) for l in range(NL))
    return cp.asnumpy(logits)


if __name__ == "__main__":
    if MODE == "calib":
        TRACE = {l: np.zeros(n_exp, np.float64) for l in range(L)}
    if MODE in ("plan", "stream"):
        setup_plan()
    lg = None
    for pos, tk in enumerate(PROMPT):
        t0 = time.perf_counter()
        lg = step(tk, pos)
        dt = time.perf_counter() - t0
        print("pos %d tok %d -> argmax %d  %.2f s/token, %d uploads" % (
            pos, tk, int(np.argmax(lg)), dt, uploads[0]), flush=True)
    print("card top5 %s" % np.argsort(-lg)[:5].tolist(), flush=True)
    if PROF:
        print("PROF ms/token: " + " ".join("%s=%.1f" % (nm, v) for nm, v in zip(
            ("mix", "route", "shared", "stage+h2d", "expert", "add", "tail"), prof)), flush=True)
    print("host hits %d misses %d ssd %d (%.1f s) h2d-enqueue %.2f s" % (
        FAST.host_hits, FAST.host_misses, FAST.n_ssd, FAST.t_ssd, FAST.t_h2d), flush=True)
    toks = []
    for i in range(int(os.environ.get("KINDI_GEN", "2"))):
        tk = int(np.argmax(lg)); toks.append(tk)
        t0 = time.perf_counter()
        lg = step(tk, len(PROMPT) + i)
        print("gen %d -> %d  %.2f s/token" % (i, tk, time.perf_counter() - t0), flush=True)
    if MODE == "calib":
        from kindi.moe import MoESpec, Usage
        eb = {l: 2 * layers[l]["ebg"] + layers[l]["ebd"] for l in range(L)}
        spec = MoESpec(range(L), n_exp, nused, eb)
        u = Usage(spec)
        u.counts = {l: [float(x) for x in TRACE[l]] for l in range(L)}
        u.save(USAGE)
        print("usage saved to %s" % USAGE, flush=True)
    if os.environ.get("KINDI_REF"):
        t0 = time.perf_counter()
        rl = m.logits(PROMPT, last_n=1).numpy()[-1]
        print("ref argmax %d top5 %s in %.0f s" % (int(np.argmax(rl)), np.argsort(-rl)[:5].tolist(),
                                                   time.perf_counter() - t0), flush=True)
