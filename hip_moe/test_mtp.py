"""The Tiel-APEX MTP drafter (blk.40) on the card, verified against the CPU oracle's mtp_logits.

The drafter is a pure function (hidden_state h, token id, position) -> logits:
    e  = rms(emb[id], enorm) @ fc_emb          (fc_emb/fc_hid are the column halves of nextn.eh_proj)
    x  = rms(h, hnorm) @ fc_hid + e
    h1 = x + attn_40(rms(x, attn_norm))        (its own KV cache, position pos)
    h2 = h1 + moe_40(rms(h1, post_attention_norm))
    logits = head(rms(h2, shared_head_norm))

Run: python hip_moe/test_mtp.py
"""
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

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf")
K = Kernels()
m = Model(P)
H = m.H
nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
nused, eps = m.n_used, m.eps
fd, nk, dv = 512, m.ssm_groups, 128
nv = m.ssm_heads
scale = 1.0 / (hd ** 0.5)
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
L40 = m.L                      # blk.40 is the MTP block
print("H=%d nh=%d nkv=%d hd=%d fd=%d nused=%d MTP block blk.%d nextn=%d" % (
    H, nh, nkv, hd, fd, nused, L40, m.nextn))


def tens(name, nsl=None):
    mm, base, ne, ty = m.w.t[name]
    cols, rows = int(ne[0]), (int(ne[1]) if len(ne) > 1 else 1)
    n = (nsl if nsl else 1)
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows * n, base)), ty, rows, cols


def f32(name):
    return cp.asarray(m.w.get(name).float().numpy().reshape(-1))


def half(mat, name):
    """first/second column half of an eh_proj-style Q8_0 tensor (32-value blocks, so halves are aligned)"""
    mm, base, ne, ty = m.w.t[name]
    cols, rows = int(ne[0]), int(ne[1])
    rb = Q.nbytes(ty, cols)
    raw = np.frombuffer(mm, np.uint8, rb * rows, base).reshape(rows, rb)
    hb = Q.nbytes(ty, cols // 2)
    return cp.asarray(np.ascontiguousarray(raw[:, :hb] if mat == 0 else raw[:, hb:]))


pre = "blk.%d." % L40
q_w, ty_q, _, _ = tens(pre + "attn_q.weight")
k_w, _, _, _ = tens(pre + "attn_k.weight")
v_w, _, _, _ = tens(pre + "attn_v.weight")
o_w, _, _, _ = tens(pre + "attn_output.weight")
qn, kn = f32(pre + "attn_q_norm.weight"), f32(pre + "attn_k_norm.weight")
attn_norm, post_norm = f32(pre + "attn_norm.weight"), f32(pre + "post_attention_norm.weight")
enorm, hnorm, out_norm = (f32(pre + "nextn.enorm.weight"), f32(pre + "nextn.hnorm.weight"),
                          f32(pre + "nextn.shared_head_norm.weight"))
fc_emb, fc_hid = half(0, pre + "nextn.eh_proj.weight"), half(1, pre + "nextn.eh_proj.weight")
router, ty_r, _, _ = tens(pre + "ffn_gate_inp.weight")          # BF16 [2048, 256]
sh_g_vec, _, _, _ = tens(pre + "ffn_gate_inp_shexp.weight")     # BF16 [2048] (one row)
wg40, ty_g, Fd, Kc = tens(pre + "ffn_gate_exps.weight", 256)
wu40, _, _, _ = tens(pre + "ffn_up_exps.weight", 256)
wd40, ty_d, Kd, Fdd = tens(pre + "ffn_down_exps.weight", 256)
shg_w, _, _, _ = tens(pre + "ffn_gate_shexp.weight")
shu_w, _, _, _ = tens(pre + "ffn_up_shexp.weight")
shd_w, _, _, _ = tens(pre + "ffn_down_shexp.weight")
out_w, ty_o, out_rows, out_cols = tens("output.weight")
print("head %d x %d ty %d; experts %d x %d ty %d / %d x %d ty %d; router ty %d" % (
    out_rows, out_cols, ty_o, Fd, Kc, ty_g, Kd, Fdd, ty_d, ty_r))

# layer-40 expert set: all experts resident, slot = expert id
slot40 = cp.asarray(np.arange(256, dtype=np.int32))
pslot = cp.zeros(nused, cp.int32); ptok = cp.zeros(nused, cp.int32); pwt = cp.zeros(nused, cp.float32)
sstart = cp.zeros(257, cp.int32); slen = cp.zeros(256, cp.int32)
idx = cp.zeros(nused, cp.int32); wt = cp.zeros(nused, cp.float32)
kc = cp.zeros((4096, nkv, hd), cp.float32); vc = cp.zeros((4096, nkv, hd), cp.float32)
xq = cp.zeros(H, cp.int8); xs = cp.zeros(H // 32, cp.float32); xa = cp.zeros(H // 32, cp.int32)
oq = cp.zeros(nh * hd, cp.int8); os_ = cp.zeros(nh * hd // 32, cp.float32); oa = cp.zeros(nh * hd // 32, cp.int32)
he = cp.zeros(nused * fd, cp.float32); hq = cp.zeros(nused * fd, cp.int8)
hs = cp.zeros(nused * fd // 32, cp.float32); ha = cp.zeros(nused * fd // 32, cp.int32)
parts = cp.zeros(nused * H, cp.float32)
qg = cp.zeros(2 * nh * hd, cp.float32); kx = cp.zeros(nkv * hd, cp.float32); vx = cp.zeros(nkv * hd, cp.float32)
o = cp.zeros(nh * hd, cp.float32)
shg = cp.zeros(fd, cp.float32); shu = cp.zeros(fd, cp.float32); shh = cp.zeros(fd, cp.float32)
shq = cp.zeros(fd, cp.int8); shs = cp.zeros(fd // 32, cp.float32); sha = cp.zeros(fd // 32, cp.int32)
ysh = cp.zeros(H, cp.float32); yexp = cp.zeros(H, cp.float32); sg = cp.zeros(1, cp.float32)
r = cp.zeros(256, cp.float32); y = cp.zeros(H, cp.float32)
t1 = cp.zeros(H, cp.float32); t2 = cp.zeros(H, cp.float32); t3 = cp.zeros(H, cp.float32)
t4 = cp.zeros(H, cp.float32); t5 = cp.zeros(H, cp.float32)
x1 = cp.zeros(H, cp.float32); h1 = cp.zeros(H, cp.float32); h2 = cp.zeros(H, cp.float32)
logits = cp.zeros(out_rows, cp.float32)
emb_host = m.w.rows("token_embd.weight", [0]).float().numpy()[0]


def draft(h, tid, pos=0, want_state=False):
    """one drafter step: hidden state h (device H) + the next token id -> (argmax, logits, h2)"""
    e_host = m.w.rows("token_embd.weight", [tid]).float().numpy()[0]
    t1[...] = cp.asarray(e_host)
    K.rms(t1, enorm, t2, H, eps)
    K.q8_into(t2, H, xq, xs, xa)
    K.mv8i(fc_emb, H, H, xq, xs, x1)                     # e
    K.rms(h, hnorm, t2, H, eps)
    K.q8_into(t2, H, xq, xs, xa)
    K.mv8i(fc_hid, H, H, xq, xs, y)                      # h_proj
    K.addscale(y, x1, t3, H, 1.0)                        # x = h_proj + e
    K.rms(t3, attn_norm, t4, H, eps)
    K.q8_into(t4, H, xq, xs, xa)
    K.mv8i(q_w, 2 * nh * hd, H, xq, xs, qg)
    K.mv8i(k_w, nkv * hd, H, xq, xs, kx)
    K.mv8i(v_w, nkv * hd, H, xq, xs, vx)
    K.attn(qg, kx, vx, qn, kn, invf, posd, kc, vc, o, nh, nkv, hd, rdim, eps, scale)
    K.q8_into(o, nh * hd, oq, os_, oa)
    K.mv8i(o_w, H, nh * hd, oq, os_, y)
    K.addscale(t3, y, h1, H, 1.0)
    K.rms(h1, post_norm, t4, H, eps)
    K.bf16mv(router, 256, H, t4, r)
    K.topk(r, 256, nused, idx, wt)
    K.route(idx, slot40, wt, nused, 1, pslot, ptok, pwt, 256, sstart, slen)
    K.q8_into(t4, H, xq, xs, xa)
    K.gate_upT(ty_g, wg40, wu40, fd, H, xq, xs, xa, pslot, ptok, nused, he)
    K.q8_into(he, nused * fd, hq, hs, ha)
    K.downT(ty_d, wd40, H, fd, hq, hs, ha, pslot, nused, parts)
    K.combineT(parts, pwt, ptok, nused, H, 1, yexp)
    K.mv8i(shg_w, fd, H, xq, xs, shg)
    K.mv8i(shu_w, fd, H, xq, xs, shu)
    K.silu_mul(shg, shu, shh, fd)
    K.q8_into(shh, fd, shq, shs, sha)
    K.mv8i(shd_w, H, fd, shq, shs, ysh)
    K.bf16mv(sh_g_vec, 1, H, t4, sg)
    K.addgatedT(yexp, ysh, sg, y, H, 1)
    K.addscale(h1, y, h2, H, 1.0)
    K.rms(h2, out_norm, t5, H, eps)
    K.q8_into(t5, H, xq, xs, xa)
    K.mv4k(ty_o, out_w, out_rows, H, xq, xs, xa, logits)
    lg = cp.asnumpy(logits)
    if want_state:
        return (int(np.argmax(lg)), lg, cp.asnumpy(h2),
                cp.asnumpy(t3), cp.asnumpy(h1), cp.asnumpy(h2))
    return int(np.argmax(lg)), lg, cp.asnumpy(h2)


def oracle_stages(h_np, tid):
    """the same drafter in the oracle, stage by stage"""
    W = m.w
    import torch as T
    with T.no_grad():
        e = m.w.rows("token_embd.weight", [tid]).float()
        from kindi.qwen4exp_ref import rms as _rms
        e = _rms(e, W.get("mtp.norm_emb.weight"), m.eps) @ W.get("mtp.fc_emb.weight").T
        hn = _rms(T.tensor(h_np)[None], W.get("mtp.norm_hid.weight"), m.eps) @ W.get("mtp.fc_hid.weight").T
        x = (hn + e)
        h1 = x + m.attn(m.L, m.mixer(x, "blk.%d.hc_attn" % m.L, inject=False), None)
        h2 = h1 + m.moe(m.L, m.mixer(h1, "blk.%d.hc_ffn" % m.L, inject=False))
        lg = (m.mixer(h2, "mtp.output_hc", inject=False) @ W.get("output.weight").T).numpy()[0]
        return x.numpy()[0], h1.numpy()[0], h2.numpy()[0], lg


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    seq = os.environ.get("KINDI_MTP_ENGINE_SEQ")
    if seq:
        import glob
        fs = sorted(glob.glob(os.path.join(seq, "step_*.npz")))
        tr = [np.load(f) for f in fs]
        toks = [int(d["tok"]) for d in tr]
        print("engine tokens:", toks, flush=True)
        hits = 0
        for i in range(len(tr) - 1):
            posd[...] = 0
            d0, _, _ = draft(cp.asarray(tr[i]["h"].astype(np.float32).reshape(-1)), toks[i])
            hit = (d0 == toks[i + 1])
            hits += int(hit)
            print("step %d: draft %-7d engine-next %-7d %s" % (i, d0, toks[i + 1], "HIT" if hit else "miss"), flush=True)
        n = max(1, len(tr) - 1)
        print("engine-state acceptance %d/%d = %.0f%%" % (hits, n, 100.0 * hits / n), flush=True)
        sys.exit(0)
    eng = os.environ.get("KINDI_MTP_ENGINE_H")
    if eng:
        d = np.load(eng)
        h_e, nxt_e = d["h"].astype(np.float32).reshape(-1), int(d["nxt"])
        posd[...] = 0
        t0 = time.perf_counter()
        a_e, lg_e, _ = draft(cp.asarray(h_e), nxt_e)
        print("engine hidden (norm %.4f) + token %d -> draft %d in %.1f ms (engine's next token: %d)" % (
            float(np.linalg.norm(h_e)), nxt_e, a_e, 1000 * (time.perf_counter() - t0), 13), flush=True)
        sys.exit(0)
    PROMPT = [760, 6511, 314, 9338, 369]
    # a real hidden state: the oracle's own streams after the last layer, per prompt token
    streams = []
    t0 = time.perf_counter()
    lg_main = m.logits(PROMPT, last_n=1, streams=streams)
    h_real = streams[-1][-1].numpy()
    print("oracle main logits argmax %d (%.0f s); h real norm %.4f" % (
        int(np.argmax(lg_main.numpy()[-1])), time.perf_counter() - t0, float(np.linalg.norm(h_real))), flush=True)
    nxt = int(np.argmax(lg_main.numpy()[-1]))
    for tag, h_np in (("random", (rng.randn(H) * 0.1).astype(np.float32)), ("real", h_real)):
        h = cp.asarray(h_np)
        posd[...] = 0
        t0 = time.perf_counter()
        a_gpu, lg_gpu, h_gpu = draft(h, nxt)
        dt = 1000 * (time.perf_counter() - t0)
        lg_o, h_o = m.mtp_logits(torch.tensor(h_np)[None], [nxt], None)
        lg_o = lg_o.numpy()[0]; h_o = h_o.numpy()[0]
        print("%-6s draft argmax gpu %d / oracle %d (want 13)  logits rel %.3e  hidden rel %.3e  %.1f ms" % (
            tag, a_gpu, int(np.argmax(lg_o)),
            float(np.linalg.norm(lg_gpu - lg_o) / (np.linalg.norm(lg_o) + 1e-9)),
            float(np.linalg.norm(h_gpu - h_o) / (np.linalg.norm(h_o) + 1e-9)), dt), flush=True)
        print("       top5 gpu %s" % np.argsort(-lg_gpu)[:5].tolist())
        print("       top5 ora %s" % np.argsort(-lg_o)[:5].tolist())
        if tag == "real":
            a_, l_, h2_, x_g, h1_g, _ = draft(cp.asarray(h_np), nxt, want_state=True)
            import torch as T, torch.nn.functional as F
            with T.no_grad():
                xn = m.mixer(T.tensor(h1_g)[None], "blk.%d.hc_ffn" % m.L, inject=False)
                probs = torch.softmax(xn @ m.w.get("blk.%d.ffn_gate_inp.weight" % m.L).T, dim=-1)
                top, ido = probs.topk(m.n_used, dim=-1)
                top = top / top.sum(-1, keepdim=True)
                routed_o = m._moe_fp32("blk.%d." % m.L, xn, ido, top).numpy()[0]
                sh_o = (F.silu(xn @ m.w.get("blk.%d.ffn_gate_shexp.weight" % m.L).T)
                        * (xn @ m.w.get("blk.%d.ffn_up_shexp.weight" % m.L).T)) \
                    @ m.w.get("blk.%d.ffn_down_shexp.weight" % m.L).T
                sh_o = sh_o.numpy()[0]
                sg_o = float(torch.sigmoid(xn @ m.w.get("blk.%d.ffn_gate_inp_shexp.weight" % m.L)).item())
            g_routed, g_ysh, g_sg = cp.asnumpy(yexp), cp.asnumpy(ysh), float(cp.asnumpy(sg)[0])
            for nm, g_, o_ in (("routed", g_routed, routed_o), ("shexp", g_ysh, sh_o)):
                print("       %-6s rel %.3e  |g| %.4f |o| %.4f" % (
                    nm, float(np.linalg.norm(g_ - o_) / (np.linalg.norm(o_) + 1e-9)),
                    float(np.linalg.norm(g_)), float(np.linalg.norm(o_))))
            import math
            print("       sg raw gpu %.5f -> sigmoid %.5f  oracle %.5f" % (g_sg, 1.0 / (1.0 + math.exp(-g_sg)), sg_o))
            y_g = g_routed + (1.0 / (1.0 + math.exp(-g_sg))) * g_ysh
            h2_ref = h1_g + y_g
            print("       |h1+y-h2_gpu|/|h2| = %.3e   |h2_gpu-h2_ora|/|h2_ora| = %.3e" % (
                float(np.linalg.norm(h2_ref - h2_) / (np.linalg.norm(h2_) + 1e-9)),
                float(np.linalg.norm(h2_ - h_o) / (np.linalg.norm(h_o) + 1e-9))))
            x_o, h1_o, h2_o, lg_o2 = oracle_stages(h_np, nxt)
            # which experts did each side pick?
            gpu_idx = cp.asnumpy(idx).tolist(); gpu_wt = cp.asnumpy(wt)
            import torch as T
            with T.no_grad():
                xn = m.mixer(T.tensor(h1_g)[None], "blk.%d.hc_ffn" % m.L, inject=False)
                rr = (xn @ m.w.get("blk.%d.ffn_gate_inp.weight" % m.L).T).numpy()[0]
                top = np.argsort(-rr)[:nused]
                print("       gpu experts %s  wt %s" % (gpu_idx, np.round(gpu_wt, 4).tolist()))
                print("       ora experts %s  logits %s" % (top.tolist(), np.round(rr[top], 4).tolist()))
            for nm, g_, o_ in (("x(eh_proj)", x_g, x_o), ("h1(attn)", h1_g, h1_o), ("h2(moe)", h2_, h2_o)):
                print("       %-11s rel %.3e   |g| %.4f |o| %.4f" % (
                    nm, float(np.linalg.norm(g_ - o_) / (np.linalg.norm(o_) + 1e-9)),
                    float(np.linalg.norm(g_)), float(np.linalg.norm(o_))))
            # acceptance: draft after each oracle-generated token, compare to the model's own next token
            st = m.new_state()
            sts = []
            lg0 = m.logits(PROMPT, last_n=1, streams=sts, state=st)
            h_cur = np.asarray(sts[-1][-1])
            tok = int(np.argmax(lg0.numpy()[-1]))
            hits = 0
            N = int(os.environ.get("KINDI_MTP_STEPS", "6"))
            for step in range(N):
                posd[...] = step
                d, _, _ = draft(cp.asarray(h_cur), tok)
                sts2 = []
                lg1 = m.logits([tok], last_n=1, streams=sts2, state=st)
                nxt_true = int(np.argmax(lg1.numpy()[-1]))
                hit = (d == nxt_true)
                hits += int(hit)
                print("       step %d: draft %-7d true %-7d %s" % (step, d, nxt_true, "HIT" if hit else "miss"), flush=True)
                h_cur = np.asarray(sts2[-1][-1])
                tok = nxt_true
            print("       acceptance %d/%d = %.0f%%" % (hits, N, 100.0 * hits / N), flush=True)
