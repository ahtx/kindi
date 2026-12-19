"""Vulkan PTQ1_0 GEMV (decode) and GEMM (prompt, --gemm: --nc token rows): verify against an independent CPU decode on
real Bonsai tensors, and micro-benchmark.

  python -m kindi.vk.ptq_test --model <Ternary-Bonsai GGUF> [--device "RTX 3080"|N] [--bench] [--dot] [--gemm --nc 77]
Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import os
import struct
import sys
import time

import numpy as np

from kindi.convert import trits_from_raw
from kindi.gguf import GGUF

HERE = os.path.dirname(os.path.abspath(__file__))
PB = 28


def quant_act(x):
    """x [nc][K] fp32 -> int8 xq [nc][K], fp32 scales [nc][K/256] (absmax / 127 per 256 values, round to nearest even)"""
    nc, K = x.shape
    g = x.reshape(nc, K // 256, 256)
    s = np.abs(g).max(axis=2) / 127.0
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    q = np.clip(np.rint(g / s[:, :, None]), -127, 127).astype(np.int8)
    return q.reshape(nc, K), s


def load_tensor(path, name):
    g = GGUF(path)
    t = {n: (ne, ty, off) for n, ne, ty, off in g.tensors}
    ne, ty, off = t[name]
    assert ty == 143, ty
    K, R = ne[0], ne[1]
    with open(path, "rb") as f:
        f.seek(g.data_start + off)
        raw = np.frombuffer(f.read(R * (K // 128) * PB), np.uint8)
    return raw, R, K


def ref_rows(raw, R, K, rows, xq, xs):
    """exact CPU reference for the given rows: per block integer dot, then float64 scale and sum"""
    nb = K // 128
    blk = raw.reshape(R, nb, PB)[rows].reshape(-1, PB)
    d = blk[:, 26:28].copy().view(np.float16).astype(np.float64).reshape(len(rows), nb)
    t = trits_from_raw(blk).astype(np.int32).reshape(len(rows), nb, 128) - 1
    out = np.zeros((xq.shape[0], len(rows)))
    for c in range(xq.shape[0]):
        s = (t * xq[c].astype(np.int32).reshape(1, nb, 128)).sum(axis=2)          # exact integers
        sc = xs[c].astype(np.float64)[np.arange(nb) // 2]
        out[c] = (d * sc[None, :] * s).sum(axis=1)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dot", action="store_true", help="use the integer-dot-product variant (Vulkan 1.3)")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--nc", type=int, default=1)
    ap.add_argument("--tensors", default="blk.0.ffn_down.weight,blk.0.attn_qkv.weight,token_embd.weight")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--gemm", action="store_true", help="the prompt product ptq_gemm (any --nc)")
    ap.add_argument("--tile", default="64,128", help="ptq_gemm tile: weight rows, tokens")
    ap.add_argument("--coop", action="store_true", help="with --gemm: the cooperative-matrix product (ptq_gemm_cm)")
    ap.add_argument("--flt", action="store_true", help="with --gemm: the fp32 form for devices without the dot product")
    a = ap.parse_args(argv)
    from kindi.vk import vkc
    dev_pick = int(a.device) if a.device and a.device.isdigit() else a.device
    dev = vkc.Device(dev_pick, want_dot=a.dot, want_coop=a.coop)
    if a.coop and not dev.coop:
        print("device: %s has no int8 cooperative matrices" % dev.name)
        return 0
    print("device: %s (Vulkan %d.%d)%s%s" % (dev.name, dev.props.apiVersion >> 22, (dev.props.apiVersion >> 12) & 1023,
                                           " dot4" if dev.dot else "", " coopmat" if dev.coop else ""))
    if a.gemm:
        RT, TT = (int(v) for v in a.tile.split(","))
        if a.coop:
            RT, TT = 64, int(os.environ.get("KINDI_VK_CM_TT", "128"))
            pipe = dev.pipeline(os.path.join(HERE, "shaders", "ptq_gemm_cm.spv"), 6, 20, spec=(
                256 // dev.subgroup_size, TT, int(os.environ.get("KINDI_VK_CM_RW", "36"))))
        else:
            pipe = dev.pipeline(os.path.join(HERE, "shaders", "ptq_gemm_dot.spv" if dev.dot else "ptq_gemm_flt.spv" if a.flt else "ptq_gemm.spv"), 6, 20,
                                spec=(RT, TT))
        prm = vkc.Buf(dev, 32, host=True)
        prm.map()[0:20] = struct.pack("5i", 0, 0, 0, a.nc, 0)
    else:
        pipe = dev.pipeline(os.path.join(HERE, "shaders", "ptq_gemv_dot.spv" if dev.dot else "ptq_gemv.spv"), 5, 24,
                            spec=(a.nc,))
    rng = np.random.RandomState(1)
    ok = True
    for name in a.tensors.split(","):
        raw, R, K = load_tensor(a.model, name)
        x = (rng.standard_normal((a.nc, K)) * np.exp(rng.standard_normal((a.nc, K)) * 0.5)).astype(np.float32)
        xq, xs = quant_act(x)
        wbuf = dev.upload(raw)
        xm = xq.astype(np.int32).reshape(a.nc, K // 128, 128).sum(axis=2).astype(np.int32)
        xqb, xsb, xmb = dev.upload(xq), dev.upload(xs), dev.upload(xm)
        yb = vkc.Buf(dev, 4 * a.nc * R)
        if a.gemm:
            bufs = [wbuf, xqb, xsb, xmb, yb, prm]
            push = struct.pack("5i", R, K, R, 0, 0)
            groups = ((R + RT - 1) // RT, (a.nc + TT - 1) // TT)
        else:
            bufs = [wbuf, xqb, xsb, xmb, yb]
            push = struct.pack("6i", R, K, a.nc, R, 0, 0)
            groups = ((R + 3) // 4,)
        dev.run(pipe, bufs, push, groups)
        y = dev.download(yb, np.float32, a.nc * R).reshape(a.nc, R)
        rows = np.unique(np.concatenate([[0, 1, 2, 3, R - 1, R - 2, R - 3], rng.randint(0, R, 2000)]))
        ref = ref_rows(raw, R, K, rows, xq, xs)
        err = np.abs(y[:, rows] - ref)
        rel = err.max() / np.abs(ref).max()
        passed = rel < 2e-6
        ok &= passed
        print("%-28s R=%-7d K=%-5d nc=%d rows checked %d: max abs err %.3e, rel to max %.2e  %s" % (
            name, R, K, a.nc, len(rows), err.max(), rel, "PASS" if passed else "FAIL"))
        if a.bench:
            dev.run(pipe, bufs, push, groups, reps=3)
            t = min(dev.run(pipe, bufs, push, groups, reps=a.reps, timed=True) for _ in range(3))
            print("    %.1f us per product, %.1f GB/s weight read (%.1f MB), %.1f Gweights/s, %.2f int8 Tops/s" % (
                t * 1e6, raw.nbytes / t / 1e9, raw.nbytes / 1e6, R * K / t / 1e9, 2.0 * R * K * a.nc / t / 1e12))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
