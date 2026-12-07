"""Multi-token prediction: the MTP-head drafter (tensor-core path).

KINDI_SPEC=mtp (or auto), KINDI_MTP_HEAD=<head.npz>: after every pass of the main model the head reads that pass's
verified rows into its own K/V window and drafts KINDI_SPEC_K tokens. The main model verifies the draft in one
pass (the speculative verify path), so the output is exactly the main model's (greedy)."""
import json
import os

import numpy as np
import cupy as cp

i32 = np.int32


# a recorder hook for the development tools (None in normal use; the engine calls DUMP.rows when it is set)
DUMP = None
# KINDI_MTP_TRACE=1: the head's draft probability is read back every call (the p_min study)
_TRACE = [os.environ.get("KINDI_MTP_TRACE", "0") == "1"]


# ====================================================================================== the head's kernels
# The head's attention window (positions it keeps): llama.cpp's MTP head owns a full-context KV cache, and the
# 64-position ring the head was first converted with limits how far back a draft can look. MTP_WMAX bounds the
# shared score array; the window itself is per head (KINDI_MTP_W, default the npz's W).
MTP_WMAX = 256
SRC = r"""
extern "C" __global__ void m_gemv8(const signed char* __restrict__ W, const float* __restrict__ sc,
                                   const float* __restrict__ x, float* __restrict__ y, int R, int C, int T){
  /* y[t][r] = sc[r] * sum_c W[r][c] x[t][c], T <= 8 rows. One warp per 4 output rows: each lane loads 16 weights
     of each of its 4 rows once and 16 inputs of each token row once, so every input load serves 4 rows */
  const int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4, lane = threadIdx.x & 31;
  if(r0 >= R) return;
  float acc[4][8];
  #pragma unroll
  for(int r = 0; r < 4; ++r){
    #pragma unroll
    for(int t = 0; t < 8; ++t) acc[r][t] = 0.f;
  }
  #pragma unroll 2
  for(int c = lane * 16; c < C; c += 512){
    int4 q[4];
    #pragma unroll
    for(int r = 0; r < 4; ++r) q[r] = (r0 + r < R) ? *(const int4*)(W + (long long)(r0 + r) * C + c) : make_int4(0, 0, 0, 0);
    #pragma unroll
    for(int t = 0; t < 8; ++t){
      if(t < T){
        const float4* xp = (const float4*)(x + (long long)t * C + c);
        float xv[16];
        #pragma unroll
        for(int i = 0; i < 4; ++i){ const float4 f = xp[i]; xv[4 * i] = f.x; xv[4 * i + 1] = f.y; xv[4 * i + 2] = f.z; xv[4 * i + 3] = f.w; }
        #pragma unroll
        for(int r = 0; r < 4; ++r){
          const signed char* qb = (const signed char*)&q[r];
          float s = 0.f;
          #pragma unroll
          for(int i = 0; i < 16; ++i) s += (float)qb[i] * xv[i];
          acc[r][t] += s;
        }
      }
    }
  }
  #pragma unroll
  for(int r = 0; r < 4; ++r){
    #pragma unroll
    for(int t = 0; t < 8; ++t){
      if(t < T){
        float v = acc[r][t];
        for(int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if(lane == 0 && r0 + r < R) y[(long long)t * R + r0 + r] = v * sc[r0 + r];
      }
    }
  }
}

extern "C" __global__ void m_add(float* __restrict__ a, const float* __restrict__ b, int n){
  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a[i] += b[i];
}

extern "C" __global__ void m_silumul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ f, int n){
  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    f[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}

extern "C" __global__ void m_rms(const float* __restrict__ x, const float* __restrict__ w, float* out, int n,
                                 int ldx, int ldo){
  /* one row per block (256 threads): out = x / rms(x) * w (w = 1 + the Qwen weight); in place is allowed */
  const float* xr = x + (long long)blockIdx.x * ldx;
  float* o = out + (long long)blockIdx.x * ldo;
  __shared__ float red[8];
  float s = 0.f;
  for(int e = threadIdx.x; e < n; e += 256){ const float v = xr[e]; s += v * v; }
  for(int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
  if((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if(threadIdx.x < 32){
    s = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
    for(int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if(threadIdx.x == 0) red[0] = s;
  }
  __syncthreads();
  const float r = rsqrtf(red[0] / n + 1e-6f);
  for(int e = threadIdx.x; e < n; e += 256) o[e] = xr[e] * r * w[e];
}

extern "C" __global__ void m_rope(float* x, int ld, int nh, int p0, int rd, const double* th){
  /* rotate-half RoPE on the first rd dims of row r = t * nh + h (position p0 + t); block rd / 2 threads.
     theta comes from a device scalar so the whole head layer can be one graph (Plan args have no float64). */
  const int r = blockIdx.x, t = r / nh, j = threadIdx.x;
  float* v = x + (long long)r * ld;
  const double ang = (double)(p0 + t) * pow(th[0], -2.0 * j / rd);
  const float c = (float)cos(ang), s = (float)sin(ang);
  const float a = v[j], b = v[j + rd / 2];
  v[j] = a * c - b * s;
  v[j + rd / 2] = a * s + b * c;
}

extern "C" __global__ void m_kvstore(const float* __restrict__ k, const float* __restrict__ v, float* Kr, float* Vr,
                                     int* spos, int p0, int W, int L){
  /* row t -> window slot (p0 + t) % W */
  const int t = blockIdx.x, slot = (p0 + t) % W;
  for(int e = threadIdx.x; e < L; e += 256){
    Kr[(long long)slot * L + e] = k[(long long)t * L + e];
    Vr[(long long)slot * L + e] = v[(long long)t * L + e];
  }
  if(threadIdx.x == 0) spos[slot] = p0 + t;
}

extern "C" __global__ void m_attn(const float* __restrict__ q, const float* __restrict__ Kr,
                                  const float* __restrict__ Vr, const int* __restrict__ spos, float* __restrict__ out,
                                  int p0, int start, int W, int NH, int NHKV){
  /* grid (NH, T), block 256 (= head dim): query (t, h) at position p = p0 + t sees the window slots whose position
     is in [max(start, p - W + 1), p]; q rows are [q | gate] (2 x 256); out = softmax(q.K / 16) V * sigmoid(gate) */
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, p = p0 + t, kv = h / (NH / NHKV), L = NHKV * 256;
  __shared__ float sc[MTP_WMAX];
  if(W > MTP_WMAX) return;
  __shared__ float red[8];
  const float qd = q[((long long)t * NH + h) * 512 + d];
  for(int s = 0; s < W; ++s){
    const int ps = spos[s];
    const bool ok = ps >= start && ps <= p && ps > p - W;
    float v = ok ? qd * Kr[(long long)s * L + kv * 256 + d] : 0.f;
    for(int k = 16; k; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    if((d & 31) == 0) red[d >> 5] = v;
    __syncthreads();
    if(d == 0){
      float a = 0.f;
      for(int i = 0; i < 8; ++i) a += red[i];
      sc[s] = ok ? a * 0.0625f : -1e30f;
    }
    __syncthreads();
  }
  if(d == 0){
    float mx = -1e30f, tot = 0.f;
    for(int s = 0; s < W; ++s) mx = fmaxf(mx, sc[s]);
    for(int s = 0; s < W; ++s){ const float e = sc[s] > -1e29f ? expf(sc[s] - mx) : 0.f; sc[s] = e; tot += e; }
    for(int s = 0; s < W; ++s) sc[s] /= tot;
  }
  __syncthreads();
  float acc = 0.f;
  for(int s = 0; s < W; ++s) if(sc[s] > 0.f) acc += sc[s] * Vr[(long long)s * L + kv * 256 + d];
  const float g = q[((long long)t * NH + h) * 512 + 256 + d];
  out[((long long)t * NH + h) * 256 + d] = acc / (1.f + expf(-g));
}

extern "C" __global__ void m_top2(const float* __restrict__ y, int R, float* __restrict__ out){
  /* out[0] = the gap between the best and the second-best logit: llama.cpp's --spec-draft-p-min
     stopping signal, in the form this head's flat distribution keeps informative */
  __shared__ float w1[32], w2[32];
  float a = -1e30f, b = -1e30f;
  for(int i = threadIdx.x; i < R; i += 1024){
    const float v = y[i];
    if(v > a){ b = a; a = v; } else if(v > b){ b = v; }
  }
#pragma unroll
  for(int o = 16; o; o >>= 1){
    const float x = __shfl_xor_sync(0xffffffffu, a, o), z = __shfl_xor_sync(0xffffffffu, b, o);
    const float na = fmaxf(a, x), nb = fmaxf(fminf(a, x), fmaxf(b, z));
    a = na; b = nb;
  }
  if((threadIdx.x & 31) == 0){ w1[threadIdx.x >> 5] = a; w2[threadIdx.x >> 5] = b; }
  __syncthreads();
  if(threadIdx.x < 32){
    a = threadIdx.x < (blockDim.x >> 5) ? w1[threadIdx.x] : -1e30f;
    b = threadIdx.x < (blockDim.x >> 5) ? w2[threadIdx.x] : -1e30f;
#pragma unroll
    for(int o = 16; o; o >>= 1){
      const float x = __shfl_xor_sync(0xffffffffu, a, o), z = __shfl_xor_sync(0xffffffffu, b, o);
      const float na = fmaxf(a, x), nb = fmaxf(fminf(a, x), fmaxf(b, z));
      a = na; b = nb;
    }
    if(threadIdx.x == 0) out[0] = a - b;
  }
}
"""


class _K(object):
    def __init__(self):
        src = "#define MTP_WMAX %d\n" % MTP_WMAX + SRC
        # the head's dp4a product (kindi/k_h8.cu): int8 codes + one fp32 scale per row, int8 activations
        h8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k_h8.cu")
        if os.path.exists(h8):
            src += "\n" + open(h8, encoding="utf-8").read()
        mod = cp.RawModule(code=src)
        for k in ("m_gemv8", "m_rms", "m_rope", "m_kvstore", "m_attn", "m_top2", "k_h8", "m_add", "m_silumul"):
            if k == "k_h8" and not os.path.exists(h8):
                continue
            setattr(self, k, mod.get_function(k))
        self.silumul = cp.ElementwiseKernel("float32 g, float32 u", "float32 f", "f = g / (1.f + expf(-g)) * u",
                                            "m_silumul")


# ====================================================================================== the drafter
class MTPDraft(object):
    """The MTP head on the main model's card. It drafts with the main model's own output head (its plan kernels)."""

    MATS = ("fc", "q", "k", "v", "o", "gate", "up", "down")
    NORMS = ("e_norm", "h_norm", "in_norm", "post_norm", "q_norm", "k_norm", "out_norm")

    def __init__(self, eng, path, log=print):
        from . import spec as _sp
        from . import tp as _tp
        self.e, s = eng, eng.cards[0]
        self.s = s
        z = np.load(path)
        m = self.meta = json.loads(bytes(z["meta"]).decode())
        if m.get("base_sha256") and m["base_sha256"] != eng.man.get("source_sha256"):
            raise ValueError("the MTP head was made for a different base checkpoint")
        D, NH, NHKV, HD, NFF, W = m["D"], m["NH"], m["NHKV"], m["HD"], m["NFF"], m["W"]
        W = min(MTP_WMAX, int(os.environ.get("KINDI_MTP_W", W) or W))
        assert D == s.D and HD == 256 and 1 <= W <= MTP_WMAX, (D, s.D, HD, W)
        self.D, self.NH, self.NHKV, self.HD, self.NFF, self.W = D, NH, NHKV, HD, NFF, W
        T = _sp.TMAX
        with cp.cuda.Device(s.card):
            self.k = _K()
            self.w = {n: (cp.asarray(z[n + ".w"]), cp.asarray(z[n + ".s"].astype(np.float32))) for n in self.MATS}
            self.n = {n: cp.asarray(z[n].astype(np.float32)) for n in self.NORMS}
            f = lambda n: cp.zeros(int(n), dtype=cp.float32)  # noqa: E731
            L = NHKV * HD
            self.PH, self.HIN = f(T * D), f(D)
            self.EB, self.X2, self.U, self.A, self.Y = f(T * D), f(T * 2 * D), f(T * D), f(T * D), f(T * D)
            self.QG, self.KB, self.VB, self.AO = f(T * NH * 2 * HD), f(T * L), f(T * L), f(T * NH * HD)
            self.G, self.UU, self.F, self.HH = f(T * NFF), f(T * NFF), f(T * NFF), f(T * D)
            self.Kr, self.Vr = f(W * L), f(W * L)
            self.spos = cp.full(W, -(1 << 30), dtype=cp.int32)
            # the output head: the main model's norm + fold + int8 rows + head GEMV + argmax, on HH's last row
            self.src, self.ones = f(D), cp.ones(D, dtype=cp.float32)
            self.xn, self.h2, self.xp = f(D), f(D), f(s.tcb["work"])
            self.yh, self.aout = f(s.R_head), cp.zeros(1, dtype=cp.int32)
            self.marg = f(1)
            self.headg = _sp.Graph(self._head_plan(_sp, _tp))
            # prompt catch-up (llama.cpp's draft-mtp feeds the head the prompt's h_nextn rows): the last W rows of
            # the prompt, staged by feed_batch/chunk.feed and decoded into the head's KV before the first draft
            self.catchup = os.environ.get("KINDI_MTP_CATCHUP", "1") != "0" and eng.W == 1
            self.cap_h = f(2 * W * D)
            self.cap_n, self.cap_pos0, self.cap_tok = 0, 0, []
            # the int8 activation row for the head's dp4a products (k_h8): the widest input and its 32-block scales
            self.xq = cp.empty(max(int(z[n + ".w"].shape[1]) for n in self.MATS), dtype=cp.int8)
            self.xd = cp.empty(self.xq.size // 32, dtype=cp.float32)
            self.kq8 = s.k.k_q8row
            self.dp4a = hasattr(self.k, "k_h8") and os.environ.get("KINDI_MTP_DP4A", "1") == "1"
        self.rc = {k: (int(v[0].shape[0]), int(v[0].shape[1])) for k, v in self.w.items()}
        self.th = cp.asarray(np.float64(m["rope_theta"]))
        self._lgs = {}
        self.start, self.pend = None, None
        # llama.cpp's --spec-draft-p-min stopping rule, as a top-2 logit margin: this head's softmax is flat
        # (top-1 ~0.01 at ~46% top-1 accuracy), but the margin ranks drafts (30% accepted below 0.25, 100%
        # above 2.0 on the 27B). A low margin truncates deeper drafts (the first one is already paid for).
        # KINDI_MTP_PMIN stays the A3B drafter's setting; this head has its own knob, off by default.
        self.mmin = float(os.environ.get("KINDI_MTP_HEAD_MARGIN", "0") or 0.0)
        self.marg_v = None
        self.stats = {"calls": 0, "drafts": 0}
        log("MTP head attached: %s (%.0f MB, window %d)" % (os.path.basename(path), sum(
            a.nbytes for a, _ in self.w.values()) / 1e6, W))

    def _head_plan(self, _sp, _tp):
        s = self.s
        SK, b = s.sk, s.tcb
        D, HB, work = s.D, s.HB, b["work"]
        TT = i32(1)
        P = _tp.Plan()
        P.add(SK.k_rmsfold_qT, (D // HB, 1), (512,), (self.src, b["Y"], self.h2, self.ones, s.sD, self.xn, self.xp,
                                                      i32(D), i32(0), i32(HB), TT, i32(D), i32(D), i32(D), i32(D),
                                                      i32(work), b["XQ"], b["XS"], b["XA"], i32(0)))
        # (the last argument: k_rmsfold_qT's hp flag, 0 = one int8 row per token, as the head GEMV below reads them.
        # 0.5.0 added it to the kernel but not here: the 2B's MTP profile failed with cuGraphAddKernelNode 1, B18)
        _, Wt, R, C = s.w[s.head_name]
        R, C = int(R), int(C)
        nw, sp = _sp.tune(s, R, C)
        gx = (R // 16 + nw - 1) // nw
        if sp == 1:
            P.add(SK.mv[nw], (gx, 1), (32 * nw,), (Wt, self.yh, i32(R), i32(C // 1024), b["XQ"], b["XS"], b["XA"], TT))
        else:
            P.add(SK.mv[nw], (gx, sp), (32 * nw,), (Wt, b["PART"], i32(R), i32(C // 1024), b["XQ"], b["XS"], b["XA"], TT))
            P.add(SK.k_tc_sum, ((R + 255) // 256,), (256,), (b["PART"], self.yh, i32(R), TT, i32(sp)))
        P.add(SK.k_argmax_T, (1, 1), (1024,), (self.yh, i32(s.R_head), self.aout, TT, i32(s.R_head), i32(1)))
        P.add(self.k.m_top2, (1,), (1024,), (self.yh, i32(s.R_head), self.marg))
        return P

    # ------------------------------------------------------------------ history
    def reset(self):
        self.start, self.pend = None, None
        self.spos.fill(-(1 << 30))
        self.clear_stage()

    def gap(self):
        """the main model read tokens without its head (a prompt): the head's history starts again"""
        self.start, self.pend = None, None
        self.spos.fill(-(1 << 30))

    def seen(self, pos, n, nexts):
        """after a main-model pass with the head: rows 0 .. n-1 (positions pos ..) are verified; nexts = the tokens
        that followed them"""
        D = self.D
        self.PH[:n * D] = self.s.tcb["XN"][:n * D]
        self.pend = (pos, n, [int(t) for t in nexts[:n]])
        if self.start is None:
            self.start = pos

    # ------------------------------------------------------------------ the prompt's history
    def clear_stage(self):
        self.cap_n, self.cap_tok = 0, []

    def stage_rows(self, pos, toks, src, n):
        """append n rows of src (row-major, D floats) at positions pos .. (the prompt feed), keeping the last W"""
        if not self.catchup or n <= 0:
            return
        toks = list(toks)
        n = min(int(n), len(toks))
        take, off = min(n, self.W), max(0, n - self.W)
        if self.cap_n and pos + off != self.cap_pos0 + self.cap_n:
            self.clear_stage()                 # not the same prompt: start again from here
        if self.cap_n + take > 2 * self.W:
            keep = self.W
            self.cap_h[:keep * self.D] = cp.array(self.cap_h[(self.cap_n - keep) * self.D:self.cap_n * self.D])
            self.cap_tok = self.cap_tok[self.cap_n - keep:]
            self.cap_pos0 += self.cap_n - keep
            self.cap_n = keep
        a = self.cap_n
        if a == 0:
            self.cap_pos0 = pos + off
        self.cap_h[a * self.D:(a + take) * self.D] = src[off * self.D:(off + take) * self.D]
        self.cap_tok += toks[off:off + take]
        self.cap_n = a + take

    def catchup_prefill(self):
        """decode the staged prompt rows into the head's KV: pairs (h_p, x_{p+1}) at position p, the last draft row
        left for seen() (its next token is the one the target is about to sample)"""
        if not self.catchup or self.cap_n < 2:
            return 0
        n = min(self.cap_n - 1, self.W - 1)
        a = self.cap_n - 1 - n
        p0 = self.start = int(self.cap_pos0 + a)
        h = self.cap_h[a * self.D:(a + n) * self.D]
        for off in range(0, n, 8):
            m = min(8, n - off)
            self._layer(h[off * self.D:(off + m) * self.D], m, p0 + off)
        self.stats["catchup"] = self.stats.get("catchup", 0) + n
        self.clear_stage()
        return n

    # ------------------------------------------------------------------ one call of the head
    def _gemv(self, name, x, y, T):
        W8, sc = self.w[name]
        R, C = W8.shape
        if self.dp4a and T == 1:
            # dp4a: quantise the input row to int8 (k_q8row, per 32-block scale) and run k_h8
            nb = int(C) // 32
            self.kq8(((nb + 31) // 32,), (1024,), (x, self.xq, self.xd, i32(nb)))
            self.k.k_h8(((int(R) + 7) // 8,), (256,), (W8, sc, self.xq, self.xd, y, i32(R), i32(nb)))
            return
        self.k.m_gemv8(((int(R) + 31) // 32,), (256,), (W8, sc, x, y, i32(R), i32(C), i32(T)))

    def _gemv3(self, names, x, ys, T):
        """products of three matrices on the SAME input: the int8 row is quantised once.
        q/k/v share the attention input and gate/up share the FFN input, and the drafter ran k_q8row again for
        each of them - three 4-block launches per token whose only work was already done."""
        mats = [(self.w[n][0], self.w[n][1], int(self.w[n][0].shape[0]), int(self.w[n][0].shape[1])) for n in names]
        C = mats[0][3]
        if self.dp4a and T == 1:
            nb = C // 32
            self.kq8(((nb + 31) // 32,), (1024,), (x, self.xq, self.xd, i32(nb)))
            for (W8, sc, R, _c), y in zip(mats, ys):
                self.k.k_h8(((R + 7) // 8,), (256,), (W8, sc, self.xq, self.xd, y, i32(R), i32(nb)))
            return
        for (W8, sc, R, c), y in zip(mats, ys):
            self.k.m_gemv8(((R + 31) // 32,), (256,), (W8, sc, x, y, i32(R), i32(c), i32(T)))

    def _layer_plan(self, _sp, _tp, start):
        """The head layer for one token as ONE graph. Measured: the layer takes 1.40 ms of which 1.33 ms is host
        submission (27 launches at ~49 us each) and 0.07 ms is GPU work, so the drafter was submission-bound and
        its 61 MB working set (which fits the 96 MB Infinity Cache) was never read at rate. Same kernels, same
        order, so the products are unchanged."""
        k, n = self.k, self.n
        D, NH, NHKV, HD, NFF, W = self.D, self.NH, self.NHKV, self.HD, self.NFF, self.W
        L = NHKV * HD
        rd = int(self.meta["rope_dim"])
        P0 = _tp.Dyn("pos", 0, 1)
        P = _tp.Plan()

        def rms(gx, x, w, out, n_, ldx, ldo):
            P.add(k.m_rms, (gx,), (256,), (x, w, out, i32(n_), i32(ldx), i32(ldo)))

        def h8(name, y):
            R, C = self.rc[name]
            P.add(k.k_h8, ((R + 7) // 8,), (256,), (self.w[name][0], self.w[name][1], self.xq, self.xd, y,
                                                 i32(R), i32(C // 32)))

        def q8(x, C):
            nb = C // 32
            P.add(self.kq8, ((nb + 31) // 32,), (1024,), (x, self.xq, self.xd, i32(nb)))

        rms(1, self.EB, n["e_norm"], self.X2, D, D, 2 * D)
        rms(1, self.HIN, n["h_norm"], self.X2[D:], D, D, 2 * D)
        q8(self.X2, self.rc["fc"][1]); h8("fc", self.U)
        rms(1, self.U, n["in_norm"], self.A, D, D, D)
        q8(self.A, self.rc["q"][1])
        h8("q", self.QG); h8("k", self.KB); h8("v", self.VB)
        rms(NH, self.QG, n["q_norm"], self.QG, HD, 2 * HD, 2 * HD)
        rms(NHKV, self.KB, n["k_norm"], self.KB, HD, HD, HD)
        P.add(k.m_rope, (NH,), (rd // 2,), (self.QG, i32(2 * HD), i32(NH), P0, i32(rd), self.th))
        P.add(k.m_rope, (NHKV,), (rd // 2,), (self.KB, i32(HD), i32(NHKV), P0, i32(rd), self.th))
        P.add(k.m_kvstore, (1,), (256,), (self.KB, self.VB, self.Kr, self.Vr, self.spos, P0, i32(W), i32(L)))
        P.add(k.m_attn, (NH, 1), (256,), (self.QG, self.Kr, self.Vr, self.spos, self.AO, P0, i32(start), i32(W),
                                           i32(NH), i32(NHKV)))
        q8(self.AO, self.rc["o"][1]); h8("o", self.Y)
        P.add(k.m_add, ((D + 255) // 256,), (256,), (self.U, self.Y, i32(D)))
        rms(1, self.U, n["post_norm"], self.A, D, D, D)
        q8(self.A, self.rc["gate"][1])
        h8("gate", self.G); h8("up", self.UU)
        P.add(k.m_silumul, ((NFF + 255) // 256,), (256,), (self.G, self.UU, self.F, i32(NFF)))
        q8(self.F, self.rc["down"][1]); h8("down", self.Y)
        P.add(k.m_add, ((D + 255) // 256,), (256,), (self.U, self.Y, i32(D)))
        rms(1, self.U, n["out_norm"], self.HH, D, D, D)
        return P

    def _lg(self):
        """the layer graph for the current window start (the start position is baked into m_attn's args, so a new
        sequence builds a new graph; that happens once, not per draft)."""
        g = self._lgs.get(self.start)
        if g is None:
            from . import spec as _sp
            from . import tp as _tp
            g = self._lgs[self.start] = _sp.Graph(self._layer_plan(_sp, _tp, self.start))
        return g

    def _call(self, hin, toks, p0):
        """rows (hin[t], toks[t]) at positions p0 + t: K/V into the window, HH = the head's output rows; returns
        the argmax of the last row"""
        s, D = self.s, self.D
        T = len(toks)
        emb, K = s.tp.emb, s.k
        for t, tok in enumerate(toks):
            K.k_deq_emb4((D // s.HB,), (512,), (np.uint64(emb["bc"]), np.uint64(emb["dp"]), s.sD, self.EB[t * D:],
                                                i32(tok), i32(D), i32(s.HB)))
        if self.dp4a and T == 1:
            if hin is not self.HIN:
                self.HIN[:D] = hin[:D]          # one fixed input buffer, so one graph serves every draft
            self._lg().launch([0], p0)
        else:
            self._layer(hin, T, p0)
        self.src[:] = self.HH[(T - 1) * D:T * D]
        self.headg.launch()
        self.stats["calls"] += 1
        out = int(self.aout.get()[0])
        self.marg_v = None
        if self.mmin > 0.0 or _TRACE[0]:
            self.marg_v = float(self.marg.get()[0])
        return out

    def _layer(self, hin, T, p0):
        """EB (the embeddings) and hin -> HH (the head's output rows); K/V of rows p0 .. into the window"""
        k = self.k
        D, NH, NHKV, HD, NFF, W = self.D, self.NH, self.NHKV, self.HD, self.NFF, self.W
        n = self.n
        k.m_rms((T,), (256,), (self.EB, n["e_norm"], self.X2, i32(D), i32(D), i32(2 * D)))
        k.m_rms((T,), (256,), (hin, n["h_norm"], self.X2[D:], i32(D), i32(D), i32(2 * D)))
        self._gemv("fc", self.X2, self.U, T)
        k.m_rms((T,), (256,), (self.U, n["in_norm"], self.A, i32(D), i32(D), i32(D)))
        self._gemv3(("q", "k", "v"), self.A, (self.QG, self.KB, self.VB), T)
        k.m_rms((T * NH,), (256,), (self.QG, n["q_norm"], self.QG, i32(HD), i32(2 * HD), i32(2 * HD)))
        k.m_rms((T * NHKV,), (256,), (self.KB, n["k_norm"], self.KB, i32(HD), i32(HD), i32(HD)))
        rd = int(self.meta["rope_dim"])
        th = np.float64(self.meta["rope_theta"])
        k.m_rope((T * NH,), (rd // 2,), (self.QG, i32(2 * HD), i32(NH), i32(p0), i32(rd), self.th))
        k.m_rope((T * NHKV,), (rd // 2,), (self.KB, i32(HD), i32(NHKV), i32(p0), i32(rd), self.th))
        k.m_kvstore((T,), (256,), (self.KB, self.VB, self.Kr, self.Vr, self.spos, i32(p0), i32(W), i32(NHKV * HD)))
        k.m_attn((NH, T), (256,), (self.QG, self.Kr, self.Vr, self.spos, self.AO, i32(p0), i32(self.start), i32(W),
                                   i32(NH), i32(NHKV)))
        self._gemv("o", self.AO, self.Y, T)
        cp.add(self.U[:T * D], self.Y[:T * D], out=self.U[:T * D])
        k.m_rms((T,), (256,), (self.U, n["post_norm"], self.A, i32(D), i32(D), i32(D)))
        self._gemv3(("gate", "up"), self.A, (self.G, self.UU), T)
        k.silumul(self.G[:T * NFF], self.UU[:T * NFF], self.F[:T * NFF])
        self._gemv("down", self.F, self.Y, T)
        cp.add(self.U[:T * D], self.Y[:T * D], out=self.U[:T * D])
        k.m_rms((T,), (256,), (self.U, n["out_norm"], self.HH, i32(D), i32(D), i32(D)))

    def draft(self, tok, pos, k):
        """k tokens after tok (at pos), or [] when the head has no verified row just before pos"""
        pd, self.pend = self.pend, None
        if pd is None or k < 1:
            return []
        p0, n, nx = pd
        if p0 + n != pos or nx[-1] != tok:
            self.start = None
            return []
        with cp.cuda.Device(self.s.card):
            d = [self._call(self.PH, nx, p0)]
            # --spec-draft-p-min as a top-2 margin: deeper drafts are the ones that are not worth their head
            # call plus the wider verify, so a close call truncates the draft (the first token stays: its head
            # call is already spent, and even a 30% draft beats a plain step)
            if k > 1 and self.marg_v is not None and self.marg_v < self.mmin:
                self.stats["lowm"] = self.stats.get("lowm", 0) + 1
                return d
            last = n - 1                                  # the row of HH the next step reads
            for i in range(1, k):
                self.HIN[:] = self.HH[last * self.D:(last + 1) * self.D]
                d.append(self._call(self.HIN, [d[-1]], pos + i - 1))
                if self.marg_v is not None and self.marg_v < self.mmin:
                    d.pop()
                    break
                last = 0
        self.stats["drafts"] += 1
        return d
