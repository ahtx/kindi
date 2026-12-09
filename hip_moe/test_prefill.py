"""Batched prefill: one chunk of T<=32 tokens through the whole qwen35moe model.

Every kernel here is exact against its per-token oracle (see docs/MOE_AMD_FINDINGS.md). The loop is the
token engine's layer order with the T-batched kernels:
  rmsT -> gemm8c projections -> gdnT/attnT -> addscale -> rmsT -> router gemm8c -> topk per row ->
  host-grouped (slot, token) pairs -> gate_upT/downT/combineT -> shared expert (gemm8c/silu/addgatedT).
The plan resident set is approximate for the 122B: experts not in the plan are clamped to slot 0. Use
`hip_moe/prefill_exact.py` when the tokens must match the exact per-token engine.

Run: python hip_moe/test_prefill.py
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
from kindi.moe import MoESpec, Usage, plan

GRAPH = int(os.environ.get("KINDI_PREFILL_GRAPH", "0"))
NOEXP = int(os.environ.get("KINDI_NOEXP", "0"))   # timing probe: run the chunk with the routed experts skipped
NOHEAD = int(os.environ.get("KINDI_NOHEAD", "0")) # timing probe: skip the final head GEMM
NOSH = int(os.environ.get("KINDI_NOSH", "0"))     # timing probe: skip the shared expert
PROFL = int(os.environ.get("KINDI_PROF_LAYER", "-1"))  # time one layer stage by stage   # measured: neutral on the batched path,
                                                           # harmful when a dense matrix is per-row

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf")
TMAX = int(os.environ.get("KINDI_PREFILL_T", "32"))
CTX = int(os.environ.get("KINDI_CTX", "4096"))
PROMPT = [760, 6511, 314, 9338, 369]


def main():
    m = Model(P)
    K = Kernels()
    H, L = m.H, m.L
    nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
    nk, nv, dk, dv = m.ssm_groups, m.ssm_heads, m.ssm_state, 128
    eps, nused, n_exp, fd, kw = m.eps, m.n_used, m.n_exp, int(m.w.t["blk.0.ffn_gate_exps.weight"][2][1]), 4
    scale = 1.0 / (hd ** 0.5)
    invf = cp.asarray(m.inv_freq.float().numpy())
    attn_layers = [l for l in range(L) if (l + 1) % m.interval == 0]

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
            d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32); d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
        else:
            for k in ("qkv", "agate", "ssm_out", "beta", "alpha"):
                d[k], d["ty_" + k], _, _ = up(pre + {"qkv": "attn_qkv.weight", "agate": "attn_gate.weight",
                                                      "ssm_out": "ssm_out.weight", "beta": "ssm_beta.weight",
                                                      "alpha": "ssm_alpha.weight"}[k])
            d["cw"] = cp.asarray(m.w.get(pre + "ssm_conv1d.weight").float().numpy().reshape(-1))
            d["ssma"], d["dtb"] = f32(pre + "ssm_a"), f32(pre + "ssm_dt.bias")
            d["ssm_norm"] = f32(pre + "ssm_norm.weight")
            d["prev"] = cp.zeros((kw - 1, 8192), cp.float32); d["S"] = cp.zeros((nv, dk, dv), cp.float32)
        mm, base, ne, ty = m.w.t[pre + "ffn_gate_exps.weight"]
        d["ty_g"], d["eb_g"], d["eb_d"] = ty, Q.nbytes(ty, ne[0]) * ne[1], 0
        mm, base, ne, ty = m.w.t[pre + "ffn_down_exps.weight"]
        d["ty_d"], d["eb_d"] = ty, Q.nbytes(ty, ne[0]) * ne[1]
        d["eb_u"] = d["eb_g"]
        w[l] = d
    out_w, out_ty, out_rows, out_cols = up("output.weight")
    out_norm = f32("output_norm.weight")

    # resident expert sets (usage plan, 8 GB)
    spec = MoESpec(range(L), n_exp, nused, {l: w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"] for l in range(L)})
    use = Usage.load(spec, os.environ.get("KINDI_QXG_USAGE") or os.path.join(ROOT, "kindi", "qwen35moe-experts.json"))
    pl = plan(spec, use, int(float(os.environ.get("KINDI_MOE_CARD_GB", "8.0")) * 1e9), min_card=nused)
    print("plan: %s" % pl.describe(), flush=True)
    slotmap = {}
    slotd = {}
    for l in range(L):
        sets = pl.on(l, "card")
        for key, nm in (("wg", "ffn_gate_exps.weight"), ("wu", "ffn_up_exps.weight"), ("wd", "ffn_down_exps.weight")):
            mm, base, ne, ty = m.w.t["blk.%d.%s" % (l, nm)]
            eb = Q.nbytes(ty, ne[0]) * ne[1]
            raw = np.empty(eb * len(sets), np.uint8)
            for s, e in enumerate(sets):
                raw[s * eb:(s + 1) * eb] = np.frombuffer(mm, np.uint8, eb, base + int(e) * eb)
            w[l][key] = cp.asarray(raw)
        sm = np.full(n_exp, -1, np.int32)
        for s, e in enumerate(sets):
            sm[int(e)] = s
        slotmap[l] = sm
        slotd[l] = cp.asarray(sm)
    print("resident: %d experts, %.2f GB" % (sum(len(pl.on(l, "card")) for l in range(L)),
          sum(len(pl.on(l, "card")) * (w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"]) for l in range(L)) / 1e9), flush=True)

    T = TMAX
    buf = dict(h=cp.zeros((T, H), cp.float32), x=cp.zeros((T, H), cp.float32), y=cp.zeros((T, H), cp.float32),
               o=cp.zeros((T, nh * hd), cp.float32), qg=cp.zeros((T, 2 * nh * hd), cp.float32),
               kk=cp.zeros((T, nkv * hd), cp.float32), vv=cp.zeros((T, nkv * hd), cp.float32),
               qkv=cp.zeros((T, 8192), cp.float32), z=cp.zeros((T, nv * dv), cp.float32),
               b=cp.zeros((T, nv), cp.float32), a=cp.zeros((T, nv), cp.float32),
               r=cp.zeros((T, 256), cp.float32), idx=cp.zeros((T, nused), cp.int32), wt=cp.zeros((T, nused), cp.float32),
               xq=cp.zeros(T * H, cp.int8), xs=cp.zeros(T * H // 32, cp.float32), xa=cp.zeros(T * H // 32, cp.int32),
               oq=cp.zeros(T * nh * hd, cp.int8), os=cp.zeros(T * nh * hd // 32, cp.float32),
               oa=cp.zeros(T * nh * hd // 32, cp.int32),
               he=cp.zeros(T * nused * fd, cp.float32), hq=cp.zeros(T * nused * fd, cp.int8),
               hs=cp.zeros(T * nused * fd // 32, cp.float32), ha=cp.zeros(T * nused * fd // 32, cp.int32),
               parts=cp.zeros(T * nused * H, cp.float32), yexp=cp.zeros((T, H), cp.float32),
               pslot=cp.zeros(T * nused, cp.int32), ptok=cp.zeros(T * nused, cp.int32),
               pwt=cp.zeros(T * nused, cp.float32),
               sstart=cp.zeros(n_exp + 1, cp.int32), slen=cp.zeros(n_exp, cp.int32),
               posd=cp.zeros(1, cp.int32),
               shg=cp.zeros((T, fd), cp.float32), shu=cp.zeros((T, fd), cp.float32), shh=cp.zeros((T, fd), cp.float32),
               shq=cp.zeros(T * fd, cp.int8), shs=cp.zeros(T * fd // 32, cp.float32), sha=cp.zeros(T * fd // 32, cp.int32),
               ysh=cp.zeros((T, H), cp.float32), sg=cp.zeros((T, 1), cp.float32),
               logits=cp.zeros((T, out_rows), cp.float32))

    def gmv(wt_, ty, rows, cols, xq, xs, xa, xf, y, n, ldy):
        """dense product by type: the batched 32-row kernels over sub-chunks, else row by row."""
        nb = cols // 32
        xq, xs, xa, xf = xq.reshape(-1), xs.reshape(-1), xa.reshape(-1), xf.reshape(-1)
        if ty == 8:
            for b0 in range(0, n, 32):
                K.gemmT8(wt_, rows, cols, xq[b0 * cols:], xs[b0 * nb:], y[b0:], min(32, n - b0), ldy)
            return
        if ty == 0:
            K.f32mvT(wt_, rows, cols, xf, y, n, ldy)
            return
        for t in range(n):
            yr = y[t] if getattr(y, 'ndim', 2) == 2 else y[t * ldy:t * ldy + rows]
            if ty == 0:
                K.f32mv(wt_, rows, cols, cp.ascontiguousarray(xf[t]), yr)
            elif ty == 8:
                K.mv8i(wt_, rows, cols, cp.ascontiguousarray(xq[t * cols:(t + 1) * cols]),
                       cp.ascontiguousarray(xs[t * nb:(t + 1) * nb]), yr)
            elif ty == 1:
                K.f16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
            elif ty == 30:
                K.bf16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
            else:
                K.mv4k(ty, wt_, rows, cols, cp.ascontiguousarray(xq[t * cols:(t + 1) * cols]),
                       cp.ascontiguousarray(xs[t * nb:(t + 1) * nb]),
                       cp.ascontiguousarray(xa[t * nb:(t + 1) * nb]), yr)

    def chunk_dev(n):
        """every kernel of one chunk, with no host reads: capturable as one graph."""
        prof = {}
        for l in range(L):
            d = w[l]
            tp = [time.perf_counter()] if l == PROFL else None
            def mk(nm):
                if tp is None:
                    return
                cp.cuda.runtime.deviceSynchronize()
                now = time.perf_counter()
                prof[nm] = prof.get(nm, 0.0) + now - tp[0]
                tp[0] = now
            K.rmsT(buf["h"], d["attn_norm"], buf["x"], H, n, eps)
            K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
            if l in attn_layers:
                gmv(d["q"], d["ty_q"], 2 * nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qg"], n, 2 * nh * hd)
                gmv(d["k"], d["ty_k"], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["kk"], n, nkv * hd)
                gmv(d["v"], d["ty_v"], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["vv"], n, nkv * hd)
                K.attnT2(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf, CTX - n, buf["posd"],
                         d["kc"], d["vc"], buf["o"], nh, nkv, hd, rdim, eps, scale, n, CTX)
                K.q8_into(buf["o"], n * nh * hd, buf["oq"], buf["os"], buf["oa"])
                gmv(d["o"], d["ty_o"], H, nh * hd, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"], n, H)
            else:
                gmv(d["qkv"], d["ty_qkv"], 8192, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qkv"], n, 8192)
                gmv(d["agate"], d["ty_agate"], nv * dv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["z"], n, nv * dv)
                gmv(d["beta"], d["ty_beta"], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["b"], n, nv)
                gmv(d["alpha"], d["ty_alpha"], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["a"], n, nv)
                K.gdnT(buf["qkv"], buf["z"], buf["b"], buf["a"], d["cw"], d["prev"], kw, d["ssma"], d["dtb"],
                       d["ssm_norm"], d["S"], buf["o"], nk, nv, dk, dv, 8192, eps, n)
                K.q8_into(buf["o"], n * nv * dv, buf["oq"], buf["os"], buf["oa"])
                gmv(d["ssm_out"], d["ty_ssm_out"], H, nv * dv, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"], n, H)
            mk("mixer+dense")
            K.addscale(buf["h"], buf["y"], buf["x"], n * H, 1.0)
            K.rmsT(buf["x"], d["post_norm"], buf["h"], H, n, eps)
            K.q8_into(buf["h"], n * H, buf["xq"], buf["xs"], buf["xa"])
            gmv(d["router"], d["ty_router"], 256, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["r"], n, 256)
            K.topkT(buf["r"], 256, nused, buf["idx"], buf["wt"], n)
            np_ = n * nused
            nsl = len(pl.on(l, "card"))
            K.route(buf["idx"], slotd[l], buf["wt"], nused, n, buf["pslot"], buf["ptok"], buf["pwt"],
                    nsl, buf["sstart"], buf["slen"])
            if NOEXP:
                buf["yexp"][...] = 0
            else:
                K.gate_upT(d["ty_g"], d["wg"], d["wu"], fd, H, buf["xq"], buf["xs"], buf["xa"],
                           buf["pslot"], buf["ptok"], np_, buf["he"])
                K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
                K.downT(d["ty_d"], d["wd"], H, fd, buf["hq"], buf["hs"], buf["ha"], buf["pslot"], np_, buf["parts"])
                K.combineT(buf["parts"], buf["pwt"], buf["ptok"], np_, H, n, buf["yexp"])
            mk("router+experts")
            if NOSH:
                K.addscale(buf["yexp"], buf["yexp"], buf["y"], H, 0.0) if False else buf["y"].fill(0)
                K.addscale(buf["yexp"], buf["y"], buf["y"], H * n, 1.0)
            else:
                gmv(d["sh_gate"], d["ty_sh_gate"], fd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["shg"], n, fd)
                gmv(d["sh_up"], d["ty_sh_up"], fd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["shu"], n, fd)
                K.silu_mul(buf["shg"], buf["shu"], buf["shh"], n * fd)
                K.q8_into(buf["shh"], n * fd, buf["shq"], buf["shs"], buf["sha"])
                gmv(d["sh_down"], d["ty_sh_down"], H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"], buf["ysh"], n, H)
                gmv(d["sh_g"], d["ty_sh_g"], 1, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["sg"], n, 1)
                K.addgatedT(buf["yexp"], buf["ysh"], buf["sg"], buf["y"], H, n)
            mk("shared")
            K.addscale(buf["x"], buf["y"], buf["h"], n * H, 1.0)
        K.rmsT(buf["h"], out_norm, buf["x"], H, n, eps)
        K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
        if not NOHEAD:
            gmv(out_w, out_ty, out_rows, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["logits"], n, out_rows)
        if PROFL >= 0:
            cp.cuda.runtime.deviceSynchronize()
            print("layer %d stages: %s" % (PROFL, {k: round(1000 * v, 3) for k, v in prof.items()}), flush=True)

    def chunk(ids, pos0, read=True):
        """upload the chunk's embeddings and position, run the kernels (eager or as one graph)."""
        n = len(ids)
        st, ex = graph_for(n)
        st.synchronize()                       # the previous replay must be done with buf["h"]
        buf["h"][:n] = cp.asarray(m.w.rows("token_embd.weight", list(ids)).float().numpy())
        buf["posd"][...] = pos0
        if ex is None:
            chunk_dev(n)
            st.synchronize()
        else:
            cp.cuda.runtime.graphLaunch(ex, st.ptr)
            if not read:
                return None, None
            st.synchronize()
        lg = cp.asnumpy(buf["logits"][n - 1])
        return int(np.argmax(lg)), lg

    dense_keys = ("ty_q", "ty_k", "ty_v", "ty_o", "ty_qkv", "ty_agate", "ty_beta", "ty_alpha",
                  "ty_ssm_out", "ty_router", "ty_sh_gate", "ty_sh_up", "ty_sh_down", "ty_sh_g")
    dense_types = [d[k] for d in w.values() for k in dense_keys if k in d] + [out_ty]
    if GRAPH == 1 and any(t not in (0, 8) for t in dense_types):
        print("graph disabled: this model's dense path is per-row (too many nodes)", flush=True)
        globals()["GRAPH"] = 0
    graphs = {}

    def graph_for(n):
        if n in graphs:
            return graphs[n]
        st = cp.cuda.Stream()
        if GRAPH != 1:
            graphs[n] = (st, None)
            return graphs[n]
        try:
            st.begin_capture()
            with st:
                chunk_dev(n)
            g = st.end_capture()
            ex = cp.cuda.runtime.cudaGraphInstantiate(g)
            graphs[n] = (st, ex)
            print("graph captured for %d-token chunks" % n, flush=True)
        except Exception as e:                  # noqa: BLE001 - eager fallback is always available
            print("graph capture unavailable for n=%d: %s" % (n, e), flush=True)
            try:
                st.end_capture()
            except Exception:
                st = cp.cuda.Stream()
            graphs[n] = (st, None)
        return graphs[n]

    def reset_state():
        for l in range(L):
            d = w[l]
            for k in ("kc", "vc", "prev", "S"):
                if k in d:
                    d[k][...] = 0
        buf["logits"][...] = 0

    if int(os.environ.get("KINDI_PREFILL_T3CHECK", "0")):
        # the verify pass: one chunk of three tokens must reproduce three single-token steps
        # (this is exactly what the MTP loop runs on its candidate tokens)
        ids3 = [760, 6511, 314]
        reset_state()
        singles = []
        for i, tk in enumerate(ids3):
            chunk([tk], i, read=True)
            singles.append(cp.asnumpy(buf["logits"][0]).copy())
            print("single pos %d argmax %d" % (i, int(np.argmax(singles[-1]))), flush=True)
        reset_state()
        chunk(ids3, 0, read=False)
        cp.cuda.runtime.deviceSynchronize()
        tri = cp.asnumpy(buf["logits"][:3]).copy()
        for i in range(3):
            rel = float(np.linalg.norm(tri[i] - singles[i]) / (np.linalg.norm(singles[i]) + 1e-9))
            print("T=3 pos %d: logits rel %.3e  argmax chunk %d / single %d" % (
                i, rel, int(np.argmax(tri[i])), int(np.argmax(singles[i]))), flush=True)

    ids_chk = ([int(x) for x in os.environ.get("KINDI_PREFILL_IDS", "").split(",") if x.strip()] or PROMPT)[:TMAX]
    t0 = time.perf_counter()
    tok, lg = chunk(ids_chk, 0)
    print("prefill %d ids -> last row argmax %d in %.2f s; top5 %s" % (
        len(ids_chk), tok, time.perf_counter() - t0, np.argsort(-lg)[:5].tolist()), flush=True)
    n = int(os.environ.get("KINDI_PREFILL_N", "256"))
    from kindi.gguf import GGUF
    from kindi.lightning_tokenizer import LightningTokenizer
    tokz = LightningTokenizer(GGUF(P).kv, user_defined=True)
    text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
    ids = tokz.encode(text, special=True)
    if len(ids) < n:
        ids = (ids * (n // len(ids) + 1))[:n]
    ids = ids[:n]
    t0 = time.perf_counter()
    last = None
    for p0 in range(0, len(ids), TMAX):
        last = ids[p0:p0 + TMAX]
        chunk(last, p0, read=False)
    cp.cuda.runtime.deviceSynchronize()          # the last chunk's work must be counted
    dt = time.perf_counter() - t0
    lg_end = cp.asnumpy(buf["logits"][len(last) - 1])
    print("last chunk logits argmax %d" % int(np.argmax(lg_end)), flush=True)
    print("prefill %d tokens in %d-token chunks: %.1f tok/s (%.2f ms/chunk)" % (len(ids), TMAX, len(ids) / dt, 1000 * dt / ((len(ids) + TMAX - 1) // TMAX)))


if __name__ == "__main__":
    main()
