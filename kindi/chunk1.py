"""Prompt reading in chunks on the single-card engine (engine.py: the 2B, 4B and 9B; 2-bit weights, fp16 K/V).

The same pieces as kindi/chunk.py for the plan engine: one GEMM per weight over up to KINDI_CHUNK tokens (mm_core with
the 2-bit k_g4-layout unpack stage, fp32 - no dp4a, so it runs on sm_30 and sm_50), the decode kernels wrapped for
T tokens per launch (same arithmetic), the GDN conv and delta steps in token order inside one launch each, and a
one-pass attention over the fp16 cache. Engine.feed_batch(toks, pos) feeds whole chunks and the rest one by one.
KINDI_CHUNK=0: off (the engine as before)."""
import os

import numpy as np
import cupy as cp

from . import chunk as _c
from . import ptx80 as _ptx80

i32 = np.int32
WRAP1 = ("k_rmsfold", "k_smfold", "k_fwht_hi", "k_rmsw", "k_rmsw_s", "k_rope", "k_l2w", "k_gdn_gates", "k_fold_fwht")
OWN1 = ("k_mm_g4", "k_mm_g4s", "k_mm_g4k", "k_gdn_conv_T", "k_gdn_delta_T", "k_att_flash16_T", "k_att_flash16k_T", "k_att_merge_T", "k_sumsplits")


class Chunk1Kernels(object):
    def __init__(self, mma_default="1", q32_default="0", log=print):
        base = open(os.path.join(_c.HERE, "kindi.cu"), encoding="utf-8").read()
        wr, self.nptr = _c._wrappers(base, WRAP1)
        own = open(os.path.join(_c.HERE, "chunk.cu"), encoding="utf-8").read()
        own1 = open(os.path.join(_c.HERE, "chunk1.cu"), encoding="utf-8").read()
        major = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["major"]
        # int8 tensor cores for the prompt GEMM (1.0 R1, chunk1mma.cu): sm_80 and later; KINDI_CHUNK_MMA=0: fp32,
        # =1: on; unset: mma_default (see reserve)
        self.mma = (major >= 8 and not cp.cuda.runtime.is_hip
                    and os.environ.get("KINDI_CHUNK_MMA", mma_default) not in ("0", ""))
        mma = open(os.path.join(_c.HERE, "chunk1mma.cu"), encoding="utf-8").read() if self.mma else ""
        if self.mma and os.environ.get("KINDI_CHUNK_ATTN_MMA", "1") != "0":
            mma += "\n" + open(os.path.join(_c.HERE, "chunk1att.cu"), encoding="utf-8").read()
        # the embedding rows of T tokens in one launch (1.0 R1): k_deq_emb3's text with the row from rows[blockIdx.y]
        # and the output row blockIdx.y (the same arithmetic; the per-token launches cost ~45 us a token from Python)
        prm, body = _c._kernel_text(base, "k_deq_emb3")
        emb = ""
        if "int row, int C, int HB" in prm:
            emb = ('extern "C" __global__ void k_deq_emb3_T(' + prm.replace("int row,", "const int* __restrict__ rows, int ldh,") +
                   "){\n  const int row = rows[blockIdx.y]; h += (long long)blockIdx.y * ldh;\n" + body[1:])
        code = base + "\n" + wr + "\n" + own + "\n" + own1 + "\n"
        try:
            mod = self._load(code + mma + "\n" + emb)
        except Exception as e:  # noqa: BLE001
            # the int8 tensor-core kernels do not load (GitHub #113 before 1.2.2: the driver rejected the whole
            # module): the fp32 chunk GEMM, as with KINDI_CHUNK_MMA=0
            if not self.mma:
                raise
            log("KINDI_CHUNK_MMA: the int8 tensor-core prompt kernels do not load on this card and driver (%s: %s); "
                "using the fp32 prompt kernels" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else ""))
            self.mma, mma = False, ""
            mod = self._load(code + emb)
        self.k_deq_emb3_T = mod.get_function("k_deq_emb3_T") if "k_deq_emb3_T(" in emb else None
        if self.mma:
            self.k_mm_g4_mma = mod.get_function("k_mm_g4_mma")
            self.k_q8x_T2 = mod.get_function("k_q8x_T2")
            # 32-column activation scales (less rounding error), opt-in until gated
            self.q32 = os.environ.get("KINDI_CHUNK_Q32", q32_default) == "1"
            if self.q32:
                self.k_q8x_T2 = mod.get_function("k_q8x32_T2")
                self.k_mm_g4_mma = mod.get_function("k_mm_g4_mma32")
            self.k_att_mma_T = mod.get_function("k_att_mma_T") if "k_att_mma_T" in mma else None
            self.k_gdn_delta4_T = mod.get_function("k_gdn_delta4_T") if os.environ.get("KINDI_CHUNK_GDN4", "0") == "1" else None
            self.k_gdn_deltap_T = mod.get_function("k_gdn_deltap_T") if os.environ.get("KINDI_CHUNK_GDNP", "1") != "0" else None
            self.k_gdn_delta4w_T = (mod.get_function("k_gdn_delta4w_T")
                                    if os.environ.get("KINDI_CHUNK_GDN4W", "0") == "1" else None)   # opt-in: gated 12-03 (verify + long refs pass) but 1-2% slower than deltap on a 3080
        for k in WRAP1:
            setattr(self, k + "_T", mod.get_function(k + "_T"))
        for k in OWN1:
            setattr(self, k, mod.get_function(k))

    def _load(self, code):
        """the module with every kernel this class takes loaded now (CuPy loads a RawModule at its first
        get_function, so a load error shows here). With the mma kernels under an NVRTC that has no sm_80 target
        (CUDA 10.2, GitHub #113): the retargeted PTX of kindi.ptx80."""
        if self.mma and _ptx80.needed():
            mod = _ptx80.module(code, "chunk1.cu")
        else:
            mod = cp.RawModule(code=code)
        names = [k + "_T" for k in WRAP1] + list(OWN1)
        if self.mma:
            names += ["k_mm_g4_mma", "k_q8x_T2"]
        for k in names:
            mod.get_function(k)
        return mod


def reserve(eng):
    """the chunk buffers, before the engine fits its context into the free memory"""
    eng.chunk_ok = False
    major = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["major"]
    # 256-token chunks from sm_50 (K1200: 1.2-1.7x); 128 on sm_30 (K420 1 GB: 1.2-1.25x with the Kepler kernels, and
    # the smaller buffers keep the 24,576-token context)
    v = os.environ.get("KINDI_CHUNK", "256" if major >= 5 else "128")
    if v in ("0", "", "1") or eng.HD != 256:
        return
    T = int(v)
    z = lambda n, t=cp.float32: cp.zeros(int(n), dtype=t)  # noqa: E731
    D, NFF, HK, HD, NH, NHKV, NV, NK, CC = eng.D, eng.NFF, eng.HK, eng.HD, eng.NH, eng.NHKV, eng.NV, eng.NK, eng.CONV_CH
    work = max(D, NFF, NV * HK, NH * HD)
    c = eng.chunk = {"T": T, "work": work}
    c["HA"], c["HB"], c["XN"], c["Y"] = z(T * D), z(T * D), z(T * D), z(T * D)
    c["XP"] = z(T * work)
    big = max(NFF, CC + 2 * NK * HK, 2 * NH * HD, NV * HK + CC, 3 * NHKV * HD + 2 * NH * HD)
    c["U1"], c["U2"] = z(T * big), z(T * big)
    c["OUT"], c["GOUT"] = z(T * max(NV * HK, NH * HD)), z(T * NV * HK)
    c["SPL"] = z(8 * T * max(NHKV * HD, D))
    c["GB"], c["GG"] = z(T * NV), z(T * NV)
    c["big"] = big
    prop = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    tv = os.environ.get("KINDI_CHUNK_TILE", "")
    c["small"] = tv == "64" or (tv != "128" and prop["major"] < 5)
    # The Bonsai 2B (D 2048) reads with 32-column activation scales by default (1.0 R1, 12-03): with 128-column
    # scales its int8 prompt path missed the 3,014-token verify row on an RTX 3090 (token 10: llama.cpp gap 0.026,
    # Kindi 0.0224) and passed on a 3080, where only the SM count (the GEMM split order) differs. KINDI_CHUNK_Q32=0:
    # 128-column scales; KINDI_CHUNK_MMA=0: the fp32 chunk GEMM. The 4B and 9B keep 128-column scales.
    eng.ck = Chunk1Kernels(q32_default="1" if D <= 2048 else "0", log=getattr(eng, "log", print))
    if eng.ck.mma:                            # int8 activations of one GEMM input: 4 int8 a word, a scale a group
        c["XQ"] = cp.zeros(T * work // 4, dtype=cp.uint32)
        c["XS"] = z(T * work // 32)                    # per 32 columns with Q32 (the 2B's default), else per 128
    if not cp.cuda.runtime.is_hip:
        # 8-byte shared memory banks (Kepler; the float4 tile loads) and the larger shared memory split (CUDA only;
        # on ROCm the bank layout is fixed)
        import ctypes
        from .gpudrv import libcuda
        drv = libcuda()
        fp = ctypes.c_void_p(eng.ck.k_mm_g4k.kernel.ptr)
        drv.cuFuncSetSharedMemConfig(fp, 2)
        drv.cuFuncSetCacheConfig(fp, 1)
    eng.chunk_ok = True
    eng.batch_max = T


def _gemm(eng, name, X, ldx, Y, ldy, T, same_x=False):
    """same_x: X is unchanged since the previous _gemm call (KINDI_CHUNK_XQ_REUSE=1, opt-in until gated: the int8
    quantization of X is reused when the previous GEMM made it)"""
    with _Part("gemm"):
        _gemm1(eng, name, X, ldx, Y, ldy, T, same_x)


def _gemm1(eng, name, X, ldx, Y, ldy, T, same_x=False):
    c, CK = eng.chunk, eng.ck
    W, S, R, C = eng.w[name]
    R, C = int(R), int(C)
    if CK.mma and R % 128 == 0 and C % 512 == 0 and not eng.lora_by_name:
        _gemm_mma(eng, W, S, R, C, X, ldx, Y, ldy, T, same_x)
        return
    eng.chunk["xq_of"] = None
    # 128 rows x 64 tokens, 16-column steps (13 KB: several blocks per SM): K420 106 vs 57 GFLOPS, K1200 620 vs 465;
    # KINDI_CHUNK_TILE=128: the 128 x 128 tile
    kt = os.environ.get("KINDI_CHUNK_TILE", "") != "128"
    f = CK.k_mm_g4k if kt else CK.k_mm_g4
    gx, gy = (R // 128, (T + 63) // 64) if kt else (R // 128, (T + 127) // 128)
    nb = C // 128
    slots = 2 * eng.nsm
    sp = 1 if gx * gy >= slots else max(1, min(8, nb, -(-2 * slots // (gx * gy)), c["SPL"].size // (T * R)))
    if sp == 1:
        f((gx, gy, 1), (256,), (W, S, i32(R), i32(C), X, i32(ldx), Y, i32(ldy), i32(T)))
    else:
        f((gx, gy, sp), (256,), (W, S, i32(R), i32(C), X, i32(ldx), c["SPL"], i32(R), i32(T)))
        CK.k_sumsplits(((T * R + 255) // 256,), (256,), (c["SPL"], Y, i32(ldy), i32(R), i32(T), i32(sp)))
    if eng.lora_by_name:
        ab = eng.lora_rows(name)
        if ab is not None:                    # the adapter: Y += (X A'^T) B'^T, fp32 (cuBLAS)
            Xv = X[:T * ldx].reshape(T, ldx)[:, :C]
            Yv = Y[:T * ldy].reshape(T, ldy)[:, :R]
            Yv += (Xv @ ab[0].T) @ ab[1].T


def _gemm_mma(eng, W, S, R, C, X, ldx, Y, ldy, T, same_x=False):
    """the int8 tensor-core GEMM (chunk1mma.cu): X quantized per (token, 128 columns), then one mma tile GEMM.
    same_x: the caller has not written X since the previous GEMM; when that GEMM quantized the same X (pointer,
    stride, columns, tokens), XQ / XS still hold it and the quantization is skipped (same bits)."""
    c, CK = eng.chunk, eng.ck
    ldt = T
    key = (int(X.data.ptr), ldx, C, T)
    if not (same_x and c.get("xq_of") == key and os.environ.get("KINDI_CHUNK_XQ_REUSE", "0") == "1"):
        CK.k_q8x_T2((C // 128, (T + 63) // 64), (256,), (X, i32(ldx), c["XQ"], c["XS"], i32(ldt), i32(T)))
    c["xq_of"] = key
    gx, gy, nb = R // 128, (T + 63) // 64, C // 128
    slots = 2 * eng.nsm
    sp = 1 if gx * gy >= slots else max(1, min(8, nb, -(-2 * slots // (gx * gy)), c["SPL"].size // (T * R)))
    if sp == 1:
        CK.k_mm_g4_mma((gx, gy, 1), (256,), (W, S, i32(R), i32(C), c["XQ"], c["XS"], i32(ldt), Y, i32(ldy), i32(T)))
    else:
        CK.k_mm_g4_mma((gx, gy, sp), (256,), (W, S, i32(R), i32(C), c["XQ"], c["XS"], i32(ldt), c["SPL"], i32(R),
                                              i32(T)))
        CK.k_sumsplits(((T * R + 255) // 256,), (256,), (c["SPL"], Y, i32(ldy), i32(R), i32(T), i32(sp)))


def _T(kern, grid, block, args, strides, T):
    g = tuple(grid) if isinstance(grid, tuple) else (grid,)
    kern((g[0], T), block, tuple(args) + (i32(T),) + tuple(i32(x) for x in strides))


def _fold(eng, kern, width, args, strides, xo, T):
    """a fold kernel (Hadamard blocks of HB; above 512: 512-point chunks, then k_fwht_hi) for T rows"""
    (gx,), hb = eng.fold_args(width)
    _T(kern, gx, (512,), tuple(args) + (hb,), strides, T)
    if eng.HB > 512:
        w = eng.chunk["work"]
        _T(eng.ck.k_fwht_hi_T, (width // 512 // (eng.HB // 512) * 512 + 255) // 256, (256,),
           (xo, i32(eng.HB), i32(width)), (w,), T)


PROF = {}                                     # KINDI_CHUNK_PROF=1: seconds per part (synchronized; for measurements)


class _Part(object):
    def __init__(self, name):
        self.name, self.on = name, os.environ.get("KINDI_CHUNK_PROF") == "1"

    def __enter__(self):
        if self.on:
            cp.cuda.Device().synchronize()
            import time
            self.t0 = time.time()

    def __exit__(self, *a):
        if self.on:
            import time
            cp.cuda.Device().synchronize()
            PROF[self.name] = PROF.get(self.name, 0.0) + time.time() - self.t0


def feed_chunk(eng, toks, pos):
    c, CK = eng.chunk, eng.ck
    T = len(toks)
    D, HB, HK, HD, NH, NHKV, NV, NK, CC, NFF = (eng.D, eng.HB, eng.HK, eng.HD, eng.NH, eng.NHKV, eng.NV, eng.NK,
                                                 eng.CONV_CH, eng.NFF)
    G, L, QL, work = NH // NHKV, NHKV * HD, NH * HD, c["work"]
    XP, XN, Y, U1, U2, OUT = c["XP"], c["XN"], c["Y"], c["U1"], c["U2"], c["OUT"]
    st = {"h": c["HA"], "h2": c["HB"], "pending": 0}
    a = eng.w["token_embd.weight"]
    _pe = _Part("embed"); _pe.__enter__()
    if CK.k_deq_emb3_T is not None and eng.HB <= 512 and D <= 6144:
        rows = [int(eng.hs_permpos[tok]) if eng.hsl is not None and eng.head_name == "token_embd.weight" else int(tok)
                for tok in toks]
        CK.k_deq_emb3_T((1, T), (1024,), (a[0], a[1], eng.sD, st["h"], cp.asarray(rows, dtype=cp.int32), i32(D),
                                          i32(D), i32(HB)))
        toks_left = []
    else:
        toks_left = toks
    for k, tok in enumerate(toks_left):
        row = int(eng.hs_permpos[tok]) if eng.hsl is not None and eng.head_name == "token_embd.weight" else int(tok)
        eng.k.k_deq_emb3((1,), (1024,), (a[0], a[1], eng.sD, st["h"][k * D:(k + 1) * D], i32(row), i32(D), i32(HB)))
    _pe.__exit__()

    def mixin(wname):
      with _Part("mixin"):
        (gx,), hb = eng.fold_args(D)
        _T(CK.k_rmsfold_T, gx, (512,), (st["h"], Y, st["h2"], eng.f32(wname), eng.sD, XN, XP, i32(D),
                                        i32(1 if st["pending"] else 0), hb), (D, D, D, 0, 0, D, work), T)
        if HB > 512:
            _T(CK.k_fwht_hi_T, (D // 512 // (HB // 512) * 512 + 255) // 256, (256,), (XP, i32(HB), i32(D)), (work,), T)
        if st["pending"]:
            st["h"], st["h2"] = st["h2"], st["h"]
        st["pending"] = 0

    kvi = 0
    for il in range(eng.NL):
        p = "blk.%d." % il
        last = il == eng.NL - 1
        if (il + 1) % eng.dims["full_attention_interval"] == 0:
            mixin(p + "attn_norm.weight")
            QN, KRO, VB, KN, FO, QR = U1, U2, U2[T * L:], U2[2 * T * L:], U2[3 * T * L:], U2[3 * T * L + T * QL:]
            if not last:
                _gemm(eng, p + "attn_q.weight", XP, work, QN, 2 * QL, T)
            _gemm(eng, p + "attn_k.weight", XP, work, KRO, L, T, same_x=not last)
            _gemm(eng, p + "attn_v.weight", XP, work, VB, L, T, same_x=True)
            _T(CK.k_rmsw_T, (NHKV + 7) // 8, (256,), (KRO, eng.f32(p + "attn_k_norm.weight"), KN, i32(HD), i32(NHKV)),
               (L, 0, L), T)
            rd = eng.cos_t.shape[1]
            cs, sn = eng.cos_t[pos:], eng.sin_t[pos:]
            _T(CK.k_rope_T, NHKV, (256,), (KN, cs, sn, KRO, i32(HD)), (L, rd, rd, L), T)
            eng.Kc[kvi][pos:pos + T] = KRO[:T * L].reshape(T, NHKV, HD)
            eng.Vc[kvi][pos:pos + T] = VB[:T * L].reshape(T, NHKV, HD)
            if not last:
                _T(CK.k_rmsw_s_T, (NH + 7) // 8, (256,), (QN, i32(2 * HD), eng.f32(p + "attn_q_norm.weight"), FO, i32(HD),
                                                         i32(NH)), (2 * QL, 0, QL), T)
                _T(CK.k_rope_T, NH, (256,), (FO, cs, sn, QR, i32(HD)), (QL, rd, rd, QL), T)
                Z = max(1, min(int(os.environ.get("KINDI_CHUNK_SPLIT", "4")), (pos + T) // 1024,
                               XP.size // (NHKV * T * G * 260)))
                fl, rows = (CK.k_att_flash16k_T, 32) if c["small"] else (CK.k_att_flash16_T, 64)
                if getattr(CK, "k_att_mma_T", None) is not None and HD == 256:
                    fl, rows = CK.k_att_mma_T, 64
                with _Part("attn"):
                  fl(((T * G + rows - 1) // rows, NHKV, Z), (256,), (eng.Kc[kvi], eng.Vc[kvi], QR, i32(QL), QN,
                                                                            i32(2 * QL), OUT, i32(QL), i32(pos), i32(T),
                                                                            i32(NHKV), i32(G), i32(NH), XP))
                if Z > 1:
                    CK.k_att_merge_T((T * G, NHKV), (256,), (XP, i32(Z), QN, i32(2 * QL), OUT, i32(QL), i32(T), i32(NHKV),
                                                             i32(G)))
                _fold(eng, CK.k_fold_fwht_T, QL, (OUT, eng.sA, XP), (QL, 0, work), XP, T)
                _gemm(eng, p + "attn_output.weight", XP, work, Y, D, T)
                st["pending"] = 1
            kvi += 1
        else:
            mixin(p + "attn_norm.weight")
            QKV, QK, ZV, CS = U1, U1[T * CC:], U2, U2[T * NV * HK:]
            _gemm(eng, p + "attn_qkv.weight", XP, work, QKV, CC, T)
            _gemm(eng, p + "attn_gate.weight", XP, work, ZV, NV * HK, T, same_x=True)
            _T(CK.k_gdn_gates_T, NV, (256,), (XN, eng.f32(p + "ssm_beta.weight"), eng.f32(p + "ssm_alpha.weight"),
                                              eng.f32(p + "ssm_dt.bias"), eng.f32(p + "ssm_a"), c["GB"], c["GG"], i32(D)),
               (D, 0, 0, 0, 0, NV, NV), T)
            CK.k_gdn_conv_T(((CC + 255) // 256,), (256,), (QKV, i32(CC), eng.conv[il], eng.f32(p + "ssm_conv1d.weight"),
                                                           CS, i32(CC), i32(CC), i32(T)))
            _T(CK.k_l2w_T, (2 * NK + 7) // 8, (256,), (CS, QK, i32(HK), i32(2 * NK)), (CC, 2 * NK * HK), T)
            with _Part("gdn_delta"):
                if getattr(CK, "k_gdn_delta4w_T", None) is not None and HK == 128:
                    dk, db, dg = CK.k_gdn_delta4w_T, 128, (NV, 4)
                elif getattr(CK, "k_gdn_delta4_T", None) is not None and HK == 128:
                    dk, db, dg = CK.k_gdn_delta4_T, 4 * HK, (NV,)
                elif getattr(CK, "k_gdn_deltap_T", None) is not None and HK == 128:
                    dk, db, dg = CK.k_gdn_deltap_T, HK, (NV,)
                else:
                    dk, db, dg = CK.k_gdn_delta_T, HK, (NV,)
                dk(dg, (db,), (eng.M[il], QK, QK[NK * HK:], i32(2 * NK * HK), CS[2 * NK * HK:], i32(CC),
                                                c["GG"], c["GB"], i32(NV), c["GOUT"], i32(NV * HK),
                                                np.float32(1.0 / np.sqrt(HK)), i32(NK), i32(T)))
            if last:
                continue
            _T(CK.k_rmsw_T, (NV + 7) // 8, (256,), (c["GOUT"], eng.f32(p + "ssm_norm.weight"), OUT, i32(HK), i32(NV)),
               (NV * HK, 0, NV * HK), T)
            _fold(eng, CK.k_smfold_T, NV * HK, (ZV, OUT, eng.sV, XP, i32(HK), i32(NK), i32(NV // NK)),
                  (NV * HK, NV * HK, 0, work), XP, T)
            _gemm(eng, p + "ssm_out.weight", XP, work, Y, D, T)
            st["pending"] = 1
        if last:
            continue
        mixin(p + "post_attention_norm.weight")
        _gemm(eng, p + "ffn_gate.weight", XP, work, U1, NFF, T)
        _gemm(eng, p + "ffn_up.weight", XP, work, U2, NFF, T, same_x=True)
        _fold(eng, CK.k_smfold_T, NFF, (U1, U2, eng.sF, XP, i32(0), i32(0), i32(0)), (NFF, NFF, 0, work), XP, T)
        _gemm(eng, p + "ffn_down.weight", XP, work, Y, D, T)
        st["pending"] = 1


def feed_batch(eng, toks, pos):
    """Feed prompt tokens: whole chunks (at least KINDI_CHUNK_MIN tokens) through feed_chunk, the rest one by one."""
    i = 0
    if getattr(eng, "chunk_ok", False):
        T = eng.chunk["T"]
        mn = int(os.environ.get("KINDI_CHUNK_MIN", "32"))
        while len(toks) - i >= mn:
            n = min(T, len(toks) - i)
            if pos + i + n > eng.ctx:
                raise OverflowError("position %d is past the context (%d)" % (pos + i + n - 1, eng.ctx))
            feed_chunk(eng, list(toks[i:i + n]), pos + i)
            i += n
    while i < len(toks):
        eng.feed(toks[i], pos + i)
        i += 1
