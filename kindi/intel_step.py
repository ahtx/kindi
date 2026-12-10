# SPDX-License-Identifier: AGPL-3.0-only
"""Run one real decode token on an Intel GPU, layer by layer, and compare it with the CPU engine.

`docs/INTEL-ARC-KERNELS.md` puts the kernels cheapest-first and leaves **K3 (the ternary GEMV wiring)**
as the remaining Phase A item: the matvec exists, the norm/fold exists (K1, `kindi/intel_layer.py`), but no
loop sequences them into a layer.  This probe is that loop.

What runs where, per layer (2B geometry: 24 layers, every 4th attention, the rest GDN):

- **Device:** K1's `rms_sum` + `fold_sign` (residual add, RMS, signed FWHT), `pack_gemv4` (or
  `pack_gemv5` for a `trit_pack: 5` pack) for every ternary matrix (qkv+gate, ssm_out, ffn
  gate/up/down, q/k/v/o, head), (K5/K6) the GDN gates
  (`ssm_gates`: beta/alpha f32 matvecs plus sigmoid/softplus on the resident folded input) and the
  depthwise conv + silu (`conv1d_silu`, state on the device), (K7) the per-head L2 norms
  (`l2norm_heads`, in place on cs) plus the delta rule (`gdn_delta`, M state on the device),
  and (ARC-1, opt-in via `KINDI_INTEL_ATTN=1`) the attention head prep plus decode in
  one launch per layer (`attn_fused`: per-row RMS with the q/k norm weight, partial
  RoPE, f16 K/V append, then one online-softmax pass over the f16 K/V cache
  (running max/sum with rescaling: the batch max-shift result up to ~ulp) and the
  gated weighted V -- the K9 (`qk_norm_rope`) + K10 (`attn_decode`) ops fused, no
  `qr`/`kro` round-trip; opt-in via `KINDI_INTEL_ATTN_FUSED=1`, the split kernels
  stay the `KINDI_INTEL_ATTN=1` default for A/B).
  The ARC-1 gate (strictly faster than K7 at 27B) missed, so the default stays the
  K7 path. Finally (K11) the head argmax (`argmax_row`: one
  256-lane work-group, strict `>` so ties resolve to the first index like np.argmax) --
  the 993 KiB logits row never comes back, only the token.
  One enqueue per kernel, one blocking read per GEMV group; in the default path the residual
  stream stays on the host (uploads are 2 KB, the `h += y` adds are host numpy), so every
  enqueue is counted and timed.
- **Resident opt-in (`KINDI_INTEL_RESIDENT=1` / `--resident`):** `h` and the layer intermediates
  stay on the card for the whole layer loop.  `rms_sum` folds the pending block output into `h`
  (`add == 2`), only the embedding row enters and the final logits/argmax leaves, and the 2B/4B/
  9B/27B probes are 1.65-1.79x faster.  It requires the f16 device-attention path; the server
  refuses it because saved openings need host K/V.
- **Host (numpy, fp32, mirroring `kcpu.c`):** the gate+permute and FFN `silu(g)*u`.
  The host K/V cache is reset per run but stays unread on the device path; the argmax
  is host-side only with `KINDI_INTEL_ARGMAX=0` (oracle dlogit comparison needs the row);
  the conv and M state live on the device.  `KINDI_INTEL_GATES=0` keeps the old host gates/conv
  path for A/B measurement; `KINDI_INTEL_DELTA=0` keeps the host L2 norms and delta rule (with
  the host M dict) on top of the device gates path, isolating K7; `KINDI_INTEL_ATTN=1`
  takes the device attention path (split K9+K10 by default, `KINDI_INTEL_ATTN_FUSED=1`
  takes the fused single pass, device K/V cache) instead of the default host
  RMS/RoPE/scores/softmax, isolating ARC-1; `KINDI_INTEL_ARGMAX=0` keeps
  the host argmax over the downloaded logits row (with dlogit comparison) on top of
  the device path, isolating K11.

The oracle is `kindi.cpu.Engine` decode on the same pack: the Arc token's argmax and logits are compared
against the CPU's at each of a few positions, with teacher forcing (both sides see the CPU's token), so a
divergence is local rather than compounded.  This is **not** a support claim: it is the plan's "first
honest token", measured, against the CPU engine, on the 2B pack that fits this host.

    python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 4 --json out.json
"""
import ctypes
import json
import os
import time

import numpy as np

from .intel_cl import (
    CL_CONTEXT_PLATFORM,
    CL_QUEUE_PROFILING_ENABLE,
    CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE,
    CL_MEM_WRITE_ONLY,
    CL_SUCCESS,
    DEFAULT_LOADER,
    _bind,
    _build_log,
    _enumerate,
    _finish,
    _hex,
    _open,
    _read_back,
    _set_arg,
    pick_device,
)
from .intel_layer import FOLD_LANES, RMS_LANES, _launch, _local_arg, _row, _signs
from .intel_layer import SOURCE as NORM_SOURCE
from .intel_pack import SOURCE as GEMV_SOURCE
from .intel_pack import _set_args as _set_gemv_args
from .intel_pack import dpm_view
from .intel_ternary import MAX_PARTS, PHASE, _launch_2d
from .trit5 import check_pack, expected_codes_bytes, row5

# The Arc driver (32.0.101.9175) refuses a single 6.7 GB allocation, so a 27B pack's codes are
# grouped into device buffers of at most this many bytes, on tensor boundaries.
CODES_CHUNK = 2 << 30

DEFAULT_STEPS = 4
ATTN_WG_MAX = 2048               # work-group attention's local score/weight capacity


def _env_on(name, default=False):
    """Read a boolean KINDI_* switch; empty, 0, false, no and off are all off."""
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def _validate_codes(bc, nbytes=None, trit_pack=None):
    """Refuse a pack whose ternary tensors the device GEMV cannot index exactly.

    `pack_gemv4`/`pack_gemv5` walk `cols >> 7` whole 128-weight phases, and `dpm_view`
    carries one scale per phase. A tensor whose `ne0` is not a multiple of 128 therefore loses its
    tail columns without a word, and one with `ne0 < 128` computes no phase at all and leaves the
    output buffer unwritten -- both produce plausible-looking but wrong logits, which is the worst
    failure mode a correctness probe can have. The converter writes 128-multiple shapes, so this
    is a boundary check on a hand-made or truncated pack, not a supported-kind filter.

    When `trit_pack` is given, the code file's size must equal the size the manifest's format
    implies. Without that check a 4-trit blob behind a 5-trit manifest still has plausible
    offsets, so the device walks 26-byte phases through 32-byte bytes and returns wrong rows.
    """
    for name, entry in bc.items():
        rows, cols = int(entry["rows"]), int(entry["ne0"])
        if rows <= 0:
            raise ValueError("pack: %s has rows=%d; a ternary tensor needs at least one row"
                             % (name, rows))
        if cols < PHASE or cols % PHASE:
            raise ValueError("pack: %s has ne0=%d; the GEMV indexes whole %d-weight phases, so the "
                             "columns must be a positive multiple of %d" % (name, cols, PHASE, PHASE))
    # `_codes_buffers` derives each tensor's byte extent from the next tensor's offset, so an
    # unordered index silently hands one tensor another's bytes and a truncated bcodes.bin ends
    # mid-slice (a short buffer that fails much later, or zero-fills). Both are checked here.
    if trit_pack is not None:
        if trit_pack not in (4, 5):
            raise ValueError("pack: trit_pack=%r; expected 4 or 5" % (trit_pack,))
        if nbytes is not None:
            expected = expected_codes_bytes(bc, trit_pack)
            if expected != nbytes:
                raise ValueError("pack: bcodes.bin holds %d bytes but a %d-trit pack of these "
                                 "tensors needs %d" % (nbytes, trit_pack, expected))
    names = sorted(bc, key=lambda n: int(bc[n]["bc_off"]))
    for i, name in enumerate(names):
        off = int(bc[name]["bc_off"])
        if nbytes is not None and off >= nbytes:
            raise ValueError("pack: %s starts at byte %d but bcodes.bin holds %d bytes (truncated pack)"
                             % (name, off, nbytes))
        end = int(bc[names[i + 1]]["bc_off"]) if i + 1 < len(names) else nbytes
        if end is not None and end <= off:
            raise ValueError("pack: %s starts at byte %d and the next tensor at %d; the code index "
                             "must be strictly increasing" % (name, off, end))
MAX_STEPS = 32


def _silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float32)).astype(np.float32))


def _sigm(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)).astype(np.float32))


def _rms_rows(x, w, n):
    """One `rms_rows` row: x[:n] normalised by its own RMS and scaled by w.

    Matches kcpu.c's rms_rows(): the mean square is (double sum)/n cast to float32, then
    1/sqrt(mean + 1e-6f) in float32, and the row is scaled elementwise as (x * sc) * w."""
    x = np.ascontiguousarray(x[:n], dtype=np.float32)
    acc = np.sum(x.astype(np.float64) * x.astype(np.float64))
    ms = np.float32(acc / np.float64(n))
    sc = np.float32(1.0) / np.float32(np.sqrt(ms + np.float32(1e-6)))
    return (((x * sc) * w[:n].astype(np.float32))).astype(np.float32)


def _l2norm_rows(cs, NK, HK):
    """The GDN q/k L2 block: rows [0, 2*NK) of cs scaled to unit L2 norm, v rows untouched.

    Matches kcpu.c: the accumulation is double, cast to float32, then
    1/max(sqrt, 1e-6f) in float32, with no weight and no division by n. This is not RMS."""
    cs = np.ascontiguousarray(cs, dtype=np.float32)
    qk = cs[: 2 * NK * HK].reshape(2 * NK, HK).astype(np.float32)
    out = np.empty_like(qk)
    for r in range(2 * NK):
        xr = qk[r].astype(np.float32)
        acc = np.sum(xr.astype(np.float64) * xr.astype(np.float64))
        sc = np.float32(1.0) / np.maximum(np.float32(np.sqrt(np.float32(acc))),
                                          np.float32(1e-6))
        out[r] = (xr * sc).astype(np.float32)
    return out.reshape(-1)


def _delta_rule_numpy(qk, v, gb, gg, M, norm_w):
    """The GDN delta rule per v head, mirroring kcpu.c's loop order in numpy.

    qk holds the L2-normalized [q | k] rows (2*NK, HK), v the raw v rows (NV, HK), M the
    (NV, HK, HK) state (updated in place, like the C loop). Returns (outn, M): per-head
    RMS-normalized gout, and the updated state. The device `gdn_delta` kernel mirrors this."""
    NK = qk.shape[0] // 2
    NV, HK = v.shape
    scale = np.float32(1.0 / np.sqrt(HK))
    gout = np.empty((NV, HK), dtype=np.float32)
    outn = np.empty((NV, HK), dtype=np.float32)
    for hh in range(NV):
        kh = hh % NK
        ks, qs = qk[NK + kh], qk[kh]
        e = np.exp(gg[hh]).astype(np.float32)
        sk = np.sum(M[hh] * e * ks[:, None], axis=0).astype(np.float32)
        dd = ((v[hh] - sk) * gb[hh]).astype(np.float32)
        M[hh] = (M[hh] * e + ks[:, None] * dd[None, :]).astype(np.float32)
        o_h = np.sum(M[hh] * qs[:, None], axis=0).astype(np.float32) * scale
        gout[hh] = o_h
        outn[hh] = _rms_rows(o_h, norm_w, HK)
    return outn, M


def _qk_norm_rope_numpy(src, w, cs, sn, HD, rh):
    """One qk_norm_rope row: RMS with weight, then the partial RoPE rotation.

    The spec twin of the device K9 kernel: Kahan-compensated float mean square (the
    driver has no fp64), 1/sqrt(mean + 1e-6f) in float32, the row scaled as (x * rcp)
    * w, and the first 2*rh lanes rotated. `src` is one contiguous GEMV row (the
    caller slices the q row at its 2*HD stride); the f16 K/V append needs no twin -
    numpy's float16 cast is the reference. Test-only: the live decode path stays
    vectorized, because a Python triple loop at 27B scale is unmeasurable."""
    s = c = np.float32(0.0)
    for j in range(HD):
        y = np.float32(src[j] * src[j] - c)
        t = np.float32(s + y)
        c = np.float32((t - s) - y)
        s = t
    rcp = np.float32(1.0) / np.float32(np.sqrt(np.float32(s / np.float32(HD))
                                             + np.float32(1e-6)))
    out = np.empty(HD, dtype=np.float32)
    for j in range(HD):
        t = np.float32(np.float32(src[j] * rcp) * w[j])
        if j < 2 * rh:
            j0, j1 = j % rh, j % rh + rh
            a = np.float32(np.float32(src[j0] * rcp) * w[j0])
            b = np.float32(np.float32(src[j1] * rcp) * w[j1])
            t = (np.float32(a * cs[j0] - b * sn[j0]) if j < rh
                 else np.float32(a * sn[j0] + b * cs[j0]))
        out[j] = t
    return out


Q8_BLOCK = 32


def q8_0_encode(x):
    """Quantize rows of head values to q8_0: int8 + one fp16 scale per 32 values.

    The layout the CUDA cache uses (`KINDI_KV=q8_0`) and llama.cpp's `Q8_0`: per block,
    `d = amax / 127` and values round to nearest (ties to even) into [-127, 127]. An
    all-zero block stores `d = 0` and zeros, so it decodes exactly. Returns
    ``(int8 q, float16 d)`` with `d` shaped ``x.shape[:-1] + (x.shape[-1] // 32,)``.
    """
    v = np.ascontiguousarray(x, dtype=np.float32)
    if v.shape[-1] % Q8_BLOCK:
        raise ValueError("kindi: q8_0 needs a multiple of %d values per row, not %d"
                         % (Q8_BLOCK, v.shape[-1]))
    blocks = v.reshape(v.shape[:-1] + (-1, Q8_BLOCK))
    d = (np.max(np.abs(blocks), axis=-1) / np.float32(127.0)).astype(np.float16)
    inv = np.where(d > 0, np.float32(1.0) / d.astype(np.float32), np.float32(0.0))
    q = np.rint(blocks * inv[..., None]).clip(-127, 127).astype(np.int8)
    return q.reshape(v.shape), d


def q8_0_decode(q, d):
    """Inverse of `q8_0_encode`: int8 + fp16 scales -> float32, the stored scale applied."""
    q = np.asarray(q)
    d = np.asarray(d, dtype=np.float16)
    if q.shape[-1] != d.shape[-1] * Q8_BLOCK:
        raise ValueError("kindi: %r values cannot come from %r scales" % (q.shape, d.shape))
    out = q.astype(np.float32) * np.repeat(d.astype(np.float32), Q8_BLOCK, axis=-1)
    return out.astype(np.float32)


def _kv_mode(kv, use_attn, head_dim):
    """The host K/V cache mode, refusing a combination it cannot serve.

    `q8_0` (int8 K and V) and `k8v4` (q8_0 K, symmetric 4-bit V, the CUDA cache's
    asymmetric mode) are the host-attention caches.  The ARC-1 device kernels read f16
    K/V only, so asking for either is a configuration error, not a silent fallback;
    both codecs need whole 32-value blocks (HD is 128 or 256 in this family).  `k8v4`
    is lossy beyond q8_0, so it mirrors the CUDA gate and needs KINDI_KV_EXPERIMENTAL=1.
    """
    mode = (kv or "f16").strip().lower()
    if mode in ("", "fp16"):
        mode = "f16"
    if mode in ("k8v4", "k8_v4"):
        if os.environ.get("KINDI_KV_EXPERIMENTAL", "0") != "1":
            raise SystemExit("kindi: KINDI_KV=k8v4 is an experimental, lossy cache (4-bit V); "
                             "set KINDI_KV_EXPERIMENTAL=1")
        mode = "k8v4"
    if mode not in ("f16", "q8_0", "k8v4"):
        raise SystemExit("kindi: KINDI_KV must be f16, q8_0 or k8v4 on the Arc step (got %r)" % mode)
    if mode != "f16" and use_attn:
        raise SystemExit("kindi: KINDI_KV=%s needs host attention; unset KINDI_INTEL_ATTN "
                         "(the ARC-1 device kernels read f16 K/V)" % mode)
    if mode != "f16" and int(head_dim) % Q8_BLOCK:
        raise SystemExit("kindi: KINDI_KV=%s needs a head dim that is a multiple of 32, not %d"
                         % (mode, int(head_dim)))
    return mode


Q4_BLOCK = 32


def q4_encode(x):
    """Quantize rows to the k8v4 V layout: symmetric 4-bit, one fp16 scale per 32 values.

    The CUDA cache's `q4_block`: `d = amax / 7`, values round to nearest (ties to even)
    into [-8, 7] and store as a nibble + 8 (low nibble = even index).  A zero block
    stores `d = 0` and the neutral nibble 8, so it decodes exactly.  Returns
    ``(uint8 packed, float16 d)``; ``packed`` has half the input's last dimension.
    """
    v = np.ascontiguousarray(x, dtype=np.float32)
    if v.shape[-1] % Q4_BLOCK:
        raise ValueError("kindi: k8v4 needs a multiple of %d values per row, not %d"
                         % (Q4_BLOCK, v.shape[-1]))
    blocks = v.reshape(v.shape[:-1] + (-1, Q4_BLOCK))
    d = (np.max(np.abs(blocks), axis=-1) / np.float32(7.0)).astype(np.float16)
    inv = np.zeros_like(d, dtype=np.float32)
    np.divide(np.float32(1.0), d.astype(np.float32), out=inv, where=d > 0)
    q = np.rint(blocks * inv[..., None]).clip(-8, 7).astype(np.int8)
    nib = (q + 8).astype(np.uint8)
    packed = nib[..., 0::2] | (nib[..., 1::2] << np.uint8(4))
    return packed.reshape(v.shape[:-1] + (-1,)), d


def q4_decode(packed, d):
    """Inverse of `q4_encode`: 16 packed bytes + one fp16 scale per 32 values -> float32."""
    packed = np.asarray(packed)
    d = np.asarray(d, dtype=np.float16)
    if packed.shape[-1] * 2 != d.shape[-1] * Q4_BLOCK:
        raise ValueError("kindi: %r packed values cannot come from %r scales"
                         % (packed.shape, d.shape))
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = (packed & np.uint8(15)).astype(np.float32) - np.float32(8.0)
    out[..., 1::2] = (packed >> np.uint8(4)).astype(np.float32) - np.float32(8.0)
    return (out * np.repeat(d.astype(np.float32), Q4_BLOCK, axis=-1)).astype(np.float32)


def _kv_bytes(mode, cells):
    """The cache's footprint over ``cells`` values: f16 4 B, q8_0 2 B + 1/8, k8v4 1.5 B + 1/8."""
    if mode == "q8_0":
        return 2 * cells + 4 * (cells // Q8_BLOCK)
    if mode == "k8v4":
        return cells + cells // 2 + 4 * (cells // Q8_BLOCK)
    return 4 * cells


def _attn_decode_numpy(q, K, V, gate):
    """One attn_decode head: scores, max-shift softmax, gated weighted V.

    The spec twin of the device K10 kernel: plain sequential accumulation exactly like
    kcpu.c (fmax from -1e30, x1/16, expf twice, t-outer V loop), sigmoid gate from the
    GEMV q output. K and V arrive already as float32 (the h2f step); the f16 storage
    needs no twin. Test-only, like `_qk_norm_rope_numpy`."""
    HD = q.shape[0]
    n = K.shape[0]
    sc = np.empty(n, dtype=np.float32)
    for t in range(n):
        a = np.float32(0.0)
        for j in range(HD):
            a = np.float32(a + np.float32(np.float32(K[t, j]) * np.float32(q[j])))
        sc[t] = np.float32(a * np.float32(0.0625))
    mx = np.float32(-1e30)
    for t in range(n):
        mx = np.maximum(mx, sc[t])
    ex = np.exp(sc - mx)
    pr = (ex / np.sum(ex)).astype(np.float32)
    acc = np.zeros(HD, dtype=np.float32)
    for t in range(n):
        pt = pr[t]
        for j in range(HD):
            acc[j] = np.float32(acc[j] + np.float32(pt * np.float32(V[t, j])))
    return (acc * _sigm(gate)).astype(np.float32)


def _attn_decode_online_numpy(q, K, V, gate):
    """One attn_fused head: scores, online softmax, gated weighted V, single pass.

    The spec twin of the fused device decode: running max + running sum with
    rescaling, entry order, so one pass over K/V. Mathematically the batch max-shift
    softmax -- but the rescale multiplications round differently, so it agrees with
    `_attn_decode_numpy` up to ~ulp, not bit for bit. Assumes finite inputs."""
    HD = q.shape[0]
    n = K.shape[0]
    m = np.float32(-1e30)
    l = np.float32(0.0)
    acc = np.zeros(HD, dtype=np.float32)
    for t in range(n):
        a = np.float32(0.0)
        for j in range(HD):
            a = np.float32(a + np.float32(np.float32(K[t, j]) * np.float32(q[j])))
        s = np.float32(a * np.float32(0.0625))
        m_new = np.maximum(m, s)
        r = np.float32(np.exp(m - m_new))
        e = np.float32(np.exp(s - m_new))
        m = m_new
        l = np.float32(l * r + e)
        for j in range(HD):
            acc[j] = np.float32(acc[j] * r + np.float32(e * np.float32(V[t, j])))
    return ((acc / l) * _sigm(gate)).astype(np.float32)


def _argmax_numpy(row):
    """One argmax_row row: strict-> first max wins, like np.argmax and kcpu.c's head loop.

    The spec twin of the device K11 kernel: each lane strides the row keeping its local
    best with `>`, then lane 0 reduces the locals in lane order -- also with `>`, so a
    tied maximum resolves to the first index. Assumes finite inputs (logits are)."""
    best, bi = row[0], 0
    for i in range(1, len(row)):
        if row[i] > best:
            best, bi = row[i], i
    return int(bi)


def _profile_event(lib, report, key, event, force_wait=False):
    """Wait for one kernel event and add its device time to report['profile'][key].

    Opt-in only (`KINDI_INTEL_PROFILE=1`): the wait serialises the queue, so the wall time of
    a profiled run is not a speed number. The per-kernel GPU totals are still the measurement
    that says which launch family to attack.
    """
    profile = report.get("profile")
    if profile is None or not event:
        return
    if report.get("profile_mode") == "queue" and not force_wait:
        # Keep the event without waiting: the queue stays overlapped, and
        # `finish_profile` totals the device times after the last step.
        report.setdefault("profile_events", []).append((key, event))
        return
    one = (ctypes.c_void_p * 1)(event)
    code = int(lib.clWaitForEvents(1, one))
    if code != CL_SUCCESS:
        raise ValueError("clWaitForEvents returned %s" % _hex(code))
    start = ctypes.c_ulonglong(0)
    end = ctypes.c_ulonglong(0)
    for param, out in ((0x1282, start), (0x1283, end)):   # CL_PROFILING_COMMAND_START/END
        size = ctypes.c_size_t(0)
        code = int(lib.clGetEventProfilingInfo(event, param, ctypes.sizeof(out),
                                               ctypes.byref(out), ctypes.byref(size)))
        if code != CL_SUCCESS:
            raise ValueError("clGetEventProfilingInfo returned %s" % _hex(code))
    lib.clReleaseEvent(event)
    entry = profile.setdefault(key, {"ms": 0.0, "calls": 0})
    entry["ms"] += (end.value - start.value) / 1e6
    entry["calls"] += 1


def _launch_2d_local(lib, queue, kernel, dim0, dim1, loc0, loc1, report, key):
    """Enqueue a 2-D NDRange with an explicit local size (one work-group per dim0 row)."""
    global_size = (ctypes.c_size_t * 2)(dim0, dim1)
    local_size = (ctypes.c_size_t * 2)(loc0, loc1)
    event = ctypes.c_void_p() if report.get("profile") is not None else None
    wait = (ctypes.c_void_p * 1)(event) if event is not None else None
    code = int(lib.clEnqueueNDRangeKernel(queue, kernel, 2, None, global_size, local_size,
                                          0, None, wait))
    report["returncodes"][key] = _hex(code)
    if code != CL_SUCCESS:
        raise ValueError("%s returned %s" % (key, _hex(code)))
    if event is not None:
        _profile_event(lib, report, key, wait[0])


CONCAT_SOURCE = """
/* One read-back per GEMV group: copy each output into the group buffer, then read once. */
__kernel void concat3(__global const float *a, __global const float *b,
                      __global const float *c, __global float *o,
                      uint na, uint nb, uint nc) {
    uint i = get_global_id(0);
    if (i < na) { o[i] = a[i]; }
    if (i < nb) { o[na + i] = b[i]; }
    if (i < nc) { o[na + nb + i] = c[i]; }
}

__kernel void silu_mul(__global const float *g, __global const float *u, __global float *o,
                       uint n) {
    uint i = get_global_id(0);
    if (i < n) {
        float gv = g[i];
        o[i] = (gv / (1.0f + exp(-gv))) * u[i];
    }
}
"""

GATES_SOURCE = """
#pragma OPENCL FP_CONTRACT OFF
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define HAVE_HALF8 1
#else
#define HAVE_HALF8 0
#endif
/* The host adds -DKINDI_NO_HALF8 for a pack whose head_dim is not a multiple of 8: the
   half8 K/V loads index with (base + j) >> 3, exact only when the row start is an 8-half
   multiple, so such a pack takes the scalar tail for every lane instead (see
   _attn_build_options). Without cl_khr_fp16 there is no `half`, `vload_half` or
   `vstore_half` at all, so the f16 K/V cache needs the extension whatever HAVE_HALF8 is. */
#ifdef KINDI_NO_HALF8
#undef HAVE_HALF8
#define HAVE_HALF8 0
#endif
/* K5 (ssm_gates) + K6 (conv1d_silu): the GDN gates and depthwise conv on the device.
///
/// The folded input xn and the qkv GEMV output are already resident when these launch, and the
/// gate/conv weights are uploaded once per layer, so neither kernel adds a read: their outputs
/// (gb, gg, cs) ride the one group read that replaces the old [xn|qkv|gate] read.  FP_CONTRACT is
/// off so the mult/add order is fixed: the conv accumulation is bit-identical to the numpy line,
/// the gate dots reduce sequentially (agreeing with the host BLAS dot to ~1e-7), and only
/// exp/log1p may differ from the host by a ulp, which the token-exact step comparison absorbs. */
/* One work-group per row, 256 lanes with float4 loads: the old kernel gave a row to one
   work-item, so 48 rows of a 5120-wide f32 dot ran as 48 serial walks (405 us/layer,
   19.4 ms/token).  The pairwise lane sum changes the reduction order from that sequential
   walk, which the token gate absorbs; the 27B logits are checked against the CPU twin. */
__kernel void ssm_gates(__global const float *xn,
                        __global const float *w,
                        __global const float *dt,
                        __global const float *sa,
                        __global float *gb,
                        __global float *gg,
                        uint D, uint NV) {
    uint r = get_group_id(0);
    uint lane = get_local_id(0), nt = get_local_size(0);
    if (r >= NV) return;
    __local float sbuf[256], abuf[256];
    __global const float *wb = w + (size_t)r * D;
    __global const float *wa = w + ((size_t)NV + r) * D;
    float sb = 0.0f, sadd = 0.0f;
    for (uint i = lane << 2; i < D; i += nt << 2) {
        float4 x = vload4(0, xn + i);
        float4 b = vload4(0, wb + i);
        float4 a = vload4(0, wa + i);
        sb += b.s0 * x.s0 + b.s1 * x.s1 + b.s2 * x.s2 + b.s3 * x.s3;
        sadd += a.s0 * x.s0 + a.s1 * x.s1 + a.s2 * x.s2 + a.s3 * x.s3;
    }
    sbuf[lane] = sb;
    abuf[lane] = sadd;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) { sbuf[lane] += sbuf[lane + stride]; abuf[lane] += abuf[lane + stride]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        gb[r] = 1.0f / (1.0f + exp(-sbuf[0]));
        float av = abuf[0] + dt[r];
        float sp = av > 20.0f ? av : log1p(exp(fmin(av, 20.0f)));
        gg[r] = sp * sa[r];
    }
}

__kernel void conv1d_silu(__global const float *x,
                          __global const float *w,
                          __global float *state,
                          __global float *o,
                          uint CC, uint base) {
    uint i = get_global_id(0);
    if (i >= CC) return;
    size_t s = (size_t)base + i;
    float s0 = state[s], s1 = state[s + CC], s2 = state[s + 2u * CC];
    float xv = x[i];
    float t0 = s0 * w[4 * i], t1 = s1 * w[4 * i + 1];
    float t2 = s2 * w[4 * i + 2], t3 = xv * w[4 * i + 3];
    float y = t0 + t1;
    y += t2;
    y += t3;
    state[s] = s1;
    state[s + CC] = s2;
    state[s + 2u * CC] = xv;
    o[i] = y / (1.0f + exp(-y));
}

/* The SSM gates and the conv update both read the qkv GEMV output but do not depend on
   each other, so one launch covers both: groups below NV*256 run the gate reduction and
   the following groups run one conv channel per thread.  Group 256 is a multiple of the
   conv range start, so every work-group takes exactly one branch and its barriers are
   uniform. */
__kernel void ssm_gates_conv(__global const float *xn,
                             __global const float *w,
                             __global const float *dt,
                             __global const float *sa,
                             __global float *gb,
                             __global float *gg,
                             __global const float *x,
                             __global const float *cw,
                             __global float *state,
                             __global float *o,
                             uint D, uint NV, uint CC, uint base) {
    uint gid = get_global_id(0);
    uint lane = get_local_id(0), nt = get_local_size(0);
    __local float sbuf[256], abuf[256];
    if (gid < NV * 256u) {
        uint r = gid >> 8;
        __global const float *wb = w + (size_t)r * D;
        __global const float *wa = w + ((size_t)NV + r) * D;
        float sb = 0.0f, sadd = 0.0f;
        for (uint i = lane << 2; i < D; i += nt << 2) {
            float4 xv = vload4(0, xn + i);
            float4 b = vload4(0, wb + i);
            float4 a = vload4(0, wa + i);
            sb += b.s0 * xv.s0 + b.s1 * xv.s1 + b.s2 * xv.s2 + b.s3 * xv.s3;
            sadd += a.s0 * xv.s0 + a.s1 * xv.s1 + a.s2 * xv.s2 + a.s3 * xv.s3;
        }
        sbuf[lane] = sb;
        abuf[lane] = sadd;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
            if (lane < stride) { sbuf[lane] += sbuf[lane + stride]; abuf[lane] += abuf[lane + stride]; }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0) {
            gb[r] = 1.0f / (1.0f + exp(-sbuf[0]));
            float av = abuf[0] + dt[r];
            float sp = av > 20.0f ? av : log1p(exp(fmin(av, 20.0f)));
            gg[r] = sp * sa[r];
        }
    } else {
        uint i = gid - NV * 256u;
        if (i < CC) {
            size_t s = (size_t)base + i;
            float s0 = state[s], s1 = state[s + CC], s2 = state[s + 2u * CC];
            float xv = x[i];
            float t0 = s0 * cw[4 * i], t1 = s1 * cw[4 * i + 1];
            float t2 = s2 * cw[4 * i + 2], t3 = xv * cw[4 * i + 3];
            float y = t0 + t1;
            y += t2;
            y += t3;
            state[s] = s1;
            state[s + CC] = s2;
            state[s + 2u * CC] = xv;
            o[i] = y / (1.0f + exp(-y));
        }
    }
}

/* Four-input concat for the gates group read: [cs | gb | gg | zv], read once. */
__kernel void concat4(__global const float *a, __global const float *b,
                      __global const float *c, __global const float *d,
                      __global float *o, uint na, uint nb, uint nc, uint nd) {
    uint i = get_global_id(0);
    if (i < na) { o[i] = a[i]; }
    if (i < nb) { o[na + i] = b[i]; }
    if (i < nc) { o[na + nb + i] = c[i]; }
    if (i < nd) { o[na + nb + nc + i] = d[i]; }
}

/* Resident-mode bridge kernels.  The default ArcStep keeps the residual stream on the host
   and pays one upload plus one blocking read per layer phase.  With KINDI_INTEL_RESIDENT=1
   the residual stays in `h`, these kernels update it in place, and the layer's intermediate
   vectors stay in device buffers until the head reads the final row. */
__kernel void residual_add(__global float *h, __global const float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) { h[i] += y[i]; }
}

/* GDN gate + permute + silu, exactly the host expression in ArcStep._gdn:
   m[i] = silu(zv[src]) * outn[src], with the q/k/v head permutation applied on the device. */
__kernel void gdn_mix(__global const float *outn, __global const float *zv,
                      __global float *m, uint NV, uint HK, uint NK) {
    uint i = get_global_id(0);
    if (i >= NV * HK) { return; }
    uint grp = i / HK, hd = i % HK;
    uint rep = NV / NK;
    uint src = hd + HK * ((grp / rep) + NK * (grp % rep));
    float g = zv[src];
    m[i] = (g / (1.0f + exp(-g))) * outn[src];
}

#ifdef KINDI_FUSED
/* The resident pair fusions.  The elementwise stage and the signed FWHT used to be
   two launches with a round trip through a scratch buffer; each fused kernel writes
   xn and xp directly, in the same operation order as the pair it replaces.  One
   work-group per Hadamard block, the same block shape fold_sign uses. */
inline void fwht_local(__local float *o, uint hb, uint t, uint nt) {
    for (uint step = 1; step < hb; step <<= 1) {
        uint per = step << 1;
        for (uint m = t; m < (hb >> 1); m += nt) {
            uint i = (m / step) * per + (m % step);
            float a = o[i], c = o[i + step];
            o[i] = a + c;
            o[i + step] = a - c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void silu_fold(__global const float *g, __global const float *u,
                        __global const float *sg, __global float *xn,
                        __global float *xp, uint hb, __local float *o) {
    uint b = get_group_id(0), t = get_local_id(0), nt = get_local_size(0);
    uint base = b * hb;
    for (uint j = t; j < hb; j += nt) {
        uint e = base + j;
        float gv = g[e];
        float m = (gv / (1.0f + exp(-gv))) * u[e];
        xn[e] = m;
        o[j] = sg[e] * m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_local(o, hb, t, nt);
    float sc = 1.0f / sqrt((float)hb);
    for (uint j = t; j < hb; j += nt) { xp[base + j] = o[j] * sc; }
}

__kernel void gdn_mix_fold(__global const float *outn, __global const float *zv,
                           __global const float *sg, __global float *xn,
                           __global float *xp, uint NV, uint HK, uint NK, uint hb,
                           __local float *o) {
    uint b = get_group_id(0), t = get_local_id(0), nt = get_local_size(0);
    uint base = b * hb;
    uint rep = NV / NK;
    for (uint j = t; j < hb; j += nt) {
        uint i = base + j;
        uint grp = i / HK, hd = i % HK;
        uint src = hd + HK * ((grp / rep) + NK * (grp % rep));
        float g = zv[src];
        float m = (g / (1.0f + exp(-g))) * outn[src];
        xn[i] = m;
        o[j] = sg[i] * m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_local(o, hb, t, nt);
    float sc = 1.0f / sqrt((float)hb);
    for (uint j = t; j < hb; j += nt) { xp[base + j] = o[j] * sc; }
}
#endif

/* K7: the GDN delta rule on the device, one work-group per v head.
///
/// `l2norm_heads` normalizes the q/k rows of cs in place, exactly like kcpu.c's L2 block:
/// double accumulation cast to float, 1/max(sqrt, 1e-6), no weight, no division by n. The
/// driver has no fp64, so the sum is Kahan-compensated float, matching the double sum to
/// ~1e-12 relative at HK=128. `gdn_delta` then runs the delta rule per head exactly like
/// kcpu.c: sk = (M*e)^T ks, dd = (v-sk)*gb, M = M*e + ks*dd^T, o = M*qs, gout = o/sqrt(HK),
/// then the per-head RMS norm with ssm_norm (sequential Kahan accumulation of the 128
/// squares in lane 0, the only serialization in the token). M persists in the device buffer
/// across tokens and is re-zeroed by reset(). FP_CONTRACT is off so the mult/add order is
/// fixed: the per-lane i-loop matches kcpu.c's i-outer order, and the mults associate left. */
__kernel void l2norm_heads(__global float *cs, uint NK, uint HK) {
    uint r = get_global_id(0);
    if (r >= 2u * NK) return;
    __global float *row = cs + (size_t)r * HK;
    float sum = 0.0f, c = 0.0f;
    for (uint e = 0; e < HK; e++) {
        float y = row[e] * row[e] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    float sc = 1.0f / fmax(sqrt(sum), 1e-6f);
    for (uint e = 0; e < HK; e++) row[e] *= sc;
}

/* One value head's delta-rule update, shared by `gdn_delta` and `gdn_delta_l2` so the
   order-sensitive loops have one owner.  Eight independent loads per iteration give the
   compiler eight outstanding memory requests; the additions still take the rows in
   i-ascending order, one accumulator each, so the result is the scalar loop's. */
inline void gdn_delta_cell(__global float *M, uint moff, uint h, uint j, uint HK,
                           float e, __local const float *ks, __local const float *qs,
                           __local float *dd, float v, float gbh, __local float *go) {
    float sk = 0.0f;
    if ((HK & 7u) == 0u) {
        for (uint i = 0; i < HK; i += 8u) {
            size_t mb = moff + ((size_t)h * HK + i) * HK + j;
            float m0 = M[mb], m1 = M[mb + HK], m2 = M[mb + 2u * HK], m3 = M[mb + 3u * HK];
            float m4 = M[mb + 4u * HK], m5 = M[mb + 5u * HK], m6 = M[mb + 6u * HK];
            float m7 = M[mb + 7u * HK];
            sk += m0 * e * ks[i];
            sk += m1 * e * ks[i + 1u];
            sk += m2 * e * ks[i + 2u];
            sk += m3 * e * ks[i + 3u];
            sk += m4 * e * ks[i + 4u];
            sk += m5 * e * ks[i + 5u];
            sk += m6 * e * ks[i + 6u];
            sk += m7 * e * ks[i + 7u];
        }
    } else {
        for (uint i = 0; i < HK; i++)
            sk += M[moff + ((size_t)h * HK + i) * HK + j] * e * ks[i];
    }
    dd[j] = (v - sk) * gbh;
    barrier(CLK_LOCAL_MEM_FENCE);
    float o = 0.0f;
    if ((HK & 7u) == 0u) {
        for (uint i = 0; i < HK; i += 8u) {
            size_t mb = moff + ((size_t)h * HK + i) * HK + j;
            float m0 = M[mb], m1 = M[mb + HK], m2 = M[mb + 2u * HK], m3 = M[mb + 3u * HK];
            float m4 = M[mb + 4u * HK], m5 = M[mb + 5u * HK], m6 = M[mb + 6u * HK];
            float m7 = M[mb + 7u * HK];
            float mm0 = m0 * e + ks[i] * dd[j];
            float mm1 = m1 * e + ks[i + 1u] * dd[j];
            float mm2 = m2 * e + ks[i + 2u] * dd[j];
            float mm3 = m3 * e + ks[i + 3u] * dd[j];
            float mm4 = m4 * e + ks[i + 4u] * dd[j];
            float mm5 = m5 * e + ks[i + 5u] * dd[j];
            float mm6 = m6 * e + ks[i + 6u] * dd[j];
            float mm7 = m7 * e + ks[i + 7u] * dd[j];
            M[mb] = mm0; o += mm0 * qs[i];
            M[mb + HK] = mm1; o += mm1 * qs[i + 1u];
            M[mb + 2u * HK] = mm2; o += mm2 * qs[i + 2u];
            M[mb + 3u * HK] = mm3; o += mm3 * qs[i + 3u];
            M[mb + 4u * HK] = mm4; o += mm4 * qs[i + 4u];
            M[mb + 5u * HK] = mm5; o += mm5 * qs[i + 5u];
            M[mb + 6u * HK] = mm6; o += mm6 * qs[i + 6u];
            M[mb + 7u * HK] = mm7; o += mm7 * qs[i + 7u];
        }
    } else {
        for (uint i = 0; i < HK; i++) {
            float mm = M[moff + ((size_t)h * HK + i) * HK + j] * e + ks[i] * dd[j];
            M[moff + ((size_t)h * HK + i) * HK + j] = mm;
            o += mm * qs[i];
        }
    }
    go[j] = o * (1.0f / sqrt((float)HK));
}

__kernel void gdn_delta(__global const float *qk, uint qoff,
                        __global const float *cs, uint voff,
                        __global const float *gb, __global const float *gg,
                        __global float *M, uint moff,
                        __global const float *nw,
                        __global float *outn,
                        uint NK, uint NV, uint HK) {
    uint h = get_group_id(0);
    uint j = get_local_id(1);
    uint n = get_local_size(1);
    __local float ks[128], qs[128], vv[128], dd[128], go[128], red[128];
    uint kh = h % NK;
    float e = exp(gg[h]);
    float gbh = gb[h];
    ks[j] = qk[qoff + (size_t)(NK + kh) * HK + j];
    qs[j] = qk[qoff + (size_t)kh * HK + j];
    vv[j] = cs[voff + (size_t)h * HK + j];
    barrier(CLK_LOCAL_MEM_FENCE);
    gdn_delta_cell(M, moff, h, j, HK, e, ks, qs, dd, vv[j], gbh, go);
    red[j] = go[j] * go[j];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {
        float acc = 0.0f, cc = 0.0f;
        for (uint k = 0; k < n; k++) {
            float y = red[k] - cc;
            float tt = acc + y;
            cc = (tt - acc) - y;
            acc = tt;
        }
        red[0] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sc = 1.0f / sqrt(red[0] / (float)n + 1e-6f);
    outn[(size_t)h * HK + j] = go[j] * sc * nw[j];
}

/* K7 with the L2 normalization folded in: each delta work-group normalizes the one q head
   and one k head it reads, with the same sequential Kahan sum and epsilon as
   `l2norm_heads`, so the separate 48-launch L2 pass leaves the token.  The v rows are
   copied raw as before and `cs`'s q/k rows are scratch after this point. */
__kernel void gdn_delta_l2(__global const float *qk, uint qoff,
                           __global const float *cs, uint voff,
                           __global const float *gb, __global const float *gg,
                           __global float *M, uint moff,
                           __global const float *nw,
                           __global float *outn,
                           uint NK, uint NV, uint HK) {
    uint h = get_group_id(0);
    uint j = get_local_id(1);
    uint n = get_local_size(1);
    __local float ks[128], qs[128], vv[128], dd[128], go[128], red[128], scs[2];
    uint kh = h % NK;
    ks[j] = qk[qoff + (size_t)(NK + kh) * HK + j];
    qs[j] = qk[qoff + (size_t)kh * HK + j];
    vv[j] = cs[voff + (size_t)h * HK + j];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {
        float sum = 0.0f, c = 0.0f;
        for (uint e = 0; e < HK; e++) {
            float y = qs[e] * qs[e] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        scs[0] = 1.0f / fmax(sqrt(sum), 1e-6f);
        sum = 0.0f; c = 0.0f;
        for (uint e = 0; e < HK; e++) {
            float y = ks[e] * ks[e] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        scs[1] = 1.0f / fmax(sqrt(sum), 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float e = exp(gg[h]);
    float gbh = gb[h];
    ks[j] *= scs[1];
    qs[j] *= scs[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    gdn_delta_cell(M, moff, h, j, HK, e, ks, qs, dd, vv[j], gbh, go);
    red[j] = go[j] * go[j];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {
        float acc = 0.0f, cc = 0.0f;
        for (uint k = 0; k < n; k++) {
            float y = red[k] - cc;
            float tt = acc + y;
            cc = (tt - acc) - y;
            acc = tt;
        }
        red[0] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sc = 1.0f / sqrt(red[0] / (float)n + 1e-6f);
    outn[(size_t)h * HK + j] = go[j] * sc * nw[j];
}

/// `qk_norm_rope` (ARC-1/K9) runs the attention head prep exactly like kcpu.c's attn head
/// loop: per-row RMS norm with the q/k norm weight, then the partial RoPE rotation of the
/// first 2*rh lanes, then the f16 K/V append at [pos]. One work-item per q/k row; q rows
/// read the GEMV output at row*2*HD stride (the normalized-over first half), k rows read
/// kr. vstore_half stores round-to-nearest-even, matching kcpu.c's f2h and the float16 cast.
__kernel void qk_norm_rope(__global const float *qn, __global const float *kr,
                           __global const float *vv,
                           __global const float *qnw, __global const float *knw,
                           __global float *qr, __global float *kro,
                           __global ushort *Kdev, __global ushort *Vdev,
                           __global const float *cosall, __global const float *sinall,
                           uint moff, uint pos, uint NH, uint NKV, uint HD, uint rh) {
    uint r = get_global_id(0);
    uint is_q = (r < NH) ? 1u : 0u;
    uint row = is_q ? r : r - NH;
    if (!is_q && row >= NKV) return;
    __global const float *src = is_q ? qn + (size_t)row * 2u * HD : kr + (size_t)row * HD;
    __global const float *w = is_q ? qnw : knw;
    __global float *dst = is_q ? qr + (size_t)row * HD : kro + (size_t)row * HD;
    float sum = 0.0f, c = 0.0f;
    for (uint j = 0; j < HD; j++) {
        float y = src[j] * src[j] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    float rcp = 1.0f / sqrt(sum / (float)HD + 1e-6f);
    __global const float *cs = cosall + (size_t)pos * rh;
    __global const float *sn = sinall + (size_t)pos * rh;
    size_t kvo = moff + ((size_t)pos * NKV + row) * HD;
    uint r2 = 2u * rh;
    for (uint j = 0; j < HD; j++) {
        float v;
        if (j < r2) {
            uint j0 = j % rh, j1 = j0 + rh;
            float a = src[j0] * rcp * w[j0];
            float b = src[j1] * rcp * w[j1];
            v = (j < rh) ? (a * cs[j0] - b * sn[j0]) : (a * sn[j0] + b * cs[j0]);
        } else {
            v = src[j] * rcp * w[j];
        }
        dst[j] = v;
        if (!is_q) {
            vstore_half(v, kvo + j, Kdev);
            vstore_half(vv[(size_t)row * HD + j], kvo + j, Vdev);
        }
    }
}

/* One work-group per q/k row: lane 0 keeps the exact sequential Kahan RMS sum of
   `qk_norm_rope`, then all HD lanes do the weight/rotation/K-V stores in parallel.
   This replaces 28 serial work-items with 28 x HD lanes and keeps the same values. */
__kernel void qk_norm_rope_wg(__global const float *qn, __global const float *kr,
                              __global const float *vv,
                              __global const float *qnw, __global const float *knw,
                              __global float *qr, __global float *kro,
                              __global ushort *Kdev, __global ushort *Vdev,
                              __global const float *cosall, __global const float *sinall,
                              uint moff, uint pos, uint NH, uint NKV, uint HD, uint rh) {
    uint r = get_group_id(0);
    uint j = get_local_id(0);
    uint is_q = (r < NH) ? 1u : 0u;
    uint row = is_q ? r : r - NH;
    __global const float *src = is_q ? qn + (size_t)row * 2u * HD : kr + (size_t)row * HD;
    __global const float *w = is_q ? qnw : knw;
    __global float *dst = is_q ? qr + (size_t)row * HD : kro + (size_t)row * HD;
    __local float rcp_l;
    if (j == 0) {
        float sum = 0.0f, c = 0.0f;
        for (uint e = 0; e < HD; e++) {
            float y = src[e] * src[e] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        rcp_l = 1.0f / sqrt(sum / (float)HD + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rcp = rcp_l;
    __global const float *cs = cosall + (size_t)pos * rh;
    __global const float *sn = sinall + (size_t)pos * rh;
    size_t kvo = moff + ((size_t)pos * NKV + row) * HD;
    uint r2 = 2u * rh;
    float v;
    if (j < r2) {
        uint j0 = j % rh, j1 = j0 + rh;
        float a = src[j0] * rcp * w[j0];
        float b = src[j1] * rcp * w[j1];
        v = (j < rh) ? (a * cs[j0] - b * sn[j0]) : (a * sn[j0] + b * cs[j0]);
    } else {
        v = src[j] * rcp * w[j];
    }
    dst[j] = v;
    if (!is_q) {
        vstore_half(v, kvo + j, Kdev);
        vstore_half(vv[(size_t)row * HD + j], kvo + j, Vdev);
    }
}

/// `attn_decode` (ARC-1/K10) runs one GQA head per work-item exactly like kcpu.c's score,
/// softmax and weighted-V loops: scores from the f16 K cache (vload_half8, lanes left-to-right), x1/16, max-shift.
/// The half8 offset (base+j)>>3 is exact at every vector step: j advances in 8s from 0
/// (scalar tail only runs when HD%8 != 0, after the last full block) and moff is an HD
/// multiple, so base+j stays 8-aligned in half units -- and vloadn needs no alignment anyway.
/// HD > 256 is refused host-side, so the private acc cannot overflow.
/// softmax, then the V accumulation with the sigmoid gate from the GEMV q output. The head
/// accumulator is private (HD <= 256, guarded host-side); the score row is recomputed three
/// times instead of being spilled because n is dynamic. Output lands in h for the fold.
#define ATTN_HD_MAX 256
__kernel void attn_decode(__global const float *qr,
                          __global const ushort *Kdev, __global const ushort *Vdev,
                          uint moff,
                          __global const float *qn, __global float *hout,
                          uint NH, uint G, uint NKV, uint HD, uint n) {
    uint hh = get_global_id(0);
    if (hh >= NH) return;
    uint kv = hh / G;
    __global const float *q = qr + (size_t)hh * HD;
    float mx = -1e30f;
    for (uint t = 0; t < n; t++) {
        size_t base = moff + ((size_t)t * NKV + kv) * HD;
        float a = 0.0f;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 kf = vload_half8((base + j) >> 3, (const __global half *)Kdev);
                float8 qv = vload8(0, q + j);
                float8 pr = kf * qv;
                a += pr.s0; a += pr.s1; a += pr.s2; a += pr.s3;
                a += pr.s4; a += pr.s5; a += pr.s6; a += pr.s7;
                j += 8u;
                continue;
            }
#endif
            a += vload_half(base + j, (const __global half *)Kdev) * q[j];
            j++;
        }
        float s = a * 0.0625f;
        mx = fmax(mx, s);
    }
    float tot = 0.0f;
    for (uint t = 0; t < n; t++) {
        size_t base = moff + ((size_t)t * NKV + kv) * HD;
        float a = 0.0f;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 kf = vload_half8((base + j) >> 3, (const __global half *)Kdev);
                float8 qv = vload8(0, q + j);
                float8 pr = kf * qv;
                a += pr.s0; a += pr.s1; a += pr.s2; a += pr.s3;
                a += pr.s4; a += pr.s5; a += pr.s6; a += pr.s7;
                j += 8u;
                continue;
            }
#endif
            a += vload_half(base + j, (const __global half *)Kdev) * q[j];
            j++;
        }
        tot += exp(a * 0.0625f - mx);
    }
    float acc[ATTN_HD_MAX];
    for (uint j = 0; j < HD; j++) acc[j] = 0.0f;
    for (uint t = 0; t < n; t++) {
        size_t kb = moff + ((size_t)t * NKV + kv) * HD;
        float a = 0.0f;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 kf = vload_half8((kb + j) >> 3, (const __global half *)Kdev);
                float8 qv = vload8(0, q + j);
                float8 pr = kf * qv;
                a += pr.s0; a += pr.s1; a += pr.s2; a += pr.s3;
                a += pr.s4; a += pr.s5; a += pr.s6; a += pr.s7;
                j += 8u;
                continue;
            }
#endif
            a += vload_half(kb + j, (const __global half *)Kdev) * q[j];
            j++;
        }
        float pt = exp(a * 0.0625f - mx) / tot;
        size_t vb = moff + ((size_t)t * NKV + kv) * HD;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 vf = vload_half8((vb + j) >> 3, (const __global half *)Vdev);
                acc[j] += pt * vf.s0; acc[j + 1u] += pt * vf.s1;
                acc[j + 2u] += pt * vf.s2; acc[j + 3u] += pt * vf.s3;
                acc[j + 4u] += pt * vf.s4; acc[j + 5u] += pt * vf.s5;
                acc[j + 6u] += pt * vf.s6; acc[j + 7u] += pt * vf.s7;
                j += 8u;
                continue;
            }
#endif
            acc[j] += pt * vload_half(vb + j, (const __global half *)Vdev);
            j++;
        }
    }
    __global const float *gate = qn + (size_t)hh * 2u * HD + HD;
    for (uint j = 0; j < HD; j++)
        hout[(size_t)hh * HD + j] = acc[j] / (1.0f + exp(-gate[j]));
}

/* Exact context variant: one work-group per head, 256 lanes, up to ATTN_WG_MAX
   positions.  The lanes walk t in 256-wide rounds, computing each score with the
   same j-ascending sum as attn_decode; lane 0 then walks t in order for max,
   exp-sum and the softmax weights, and lanes 0..HD-1 accumulate V over t in
   ascending order.  Every operation order is unchanged, so the result is
   bit-identical; the win is one work-group per head instead of one item per head.
   ATTN_WG_MAX comes from the Python constant as a -D build option, so the two cannot
   drift. */
__kernel void attn_decode_wg(__global const float *qr,
                             __global const ushort *Kdev, __global const ushort *Vdev,
                             uint moff,
                             __global const float *qn, __global float *hout,
                             uint NH, uint G, uint NKV, uint HD, uint n) {
    uint hh = get_group_id(0), t = get_local_id(0);
    if (hh >= NH) return;
    __local float sc[ATTN_WG_MAX], pt[ATTN_WG_MAX];
    uint kv = hh / G;
    __global const float *q = qr + (size_t)hh * HD;
    for (uint tb = 0; tb < n; tb += 256u) {
        uint tt = tb + t;
        if (tt >= n) break;
        size_t base = moff + ((size_t)tt * NKV + kv) * HD;
        float a = 0.0f;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 kf = vload_half8((base + j) >> 3, (const __global half *)Kdev);
                float8 qv = vload8(0, q + j);
                float8 pr = kf * qv;
                a += pr.s0; a += pr.s1; a += pr.s2; a += pr.s3;
                a += pr.s4; a += pr.s5; a += pr.s6; a += pr.s7;
                j += 8u;
                continue;
            }
#endif
            a += vload_half(base + j, (const __global half *)Kdev) * q[j];
            j++;
        }
        sc[tt] = a * 0.0625f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        float mx = -1e30f;
        for (uint tt = 0; tt < n; tt++) mx = fmax(mx, sc[tt]);
        float tot = 0.0f;
        for (uint tt = 0; tt < n; tt++) tot += exp(sc[tt] - mx);
        for (uint tt = 0; tt < n; tt++) pt[tt] = exp(sc[tt] - mx) / tot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < HD) {
        float acc = 0.0f;
        for (uint tt = 0; tt < n; tt++) {
            size_t vb = moff + ((size_t)tt * NKV + kv) * HD;
            acc += pt[tt] * vload_half(vb + t, (const __global half *)Vdev);
        }
        __global const float *gate = qn + (size_t)hh * 2u * HD + HD;
        hout[(size_t)hh * HD + t] = acc / (1.0f + exp(-gate[t]));
    }
}

/// `attn_fused` (ARC-1f) runs one attention layer's head prep (K9) and decode (K10) in a
/// single launch: one work-group of NH items, each item norms + RoPE-rotates its own q
/// row into a private array (the `qr` global round-trip is gone), the first item of each
/// GQA group appends that group's f16 K/V at [pos] exactly like `qk_norm_rope` (the `kro`
/// round-trip is gone too), a global-memory barrier makes the appends visible to the whole
/// group, then one online-softmax pass over the f16 cache (half8 loads, lanes left-to-right; running max + running sum with
/// rescaling) replaces the three score passes of the split K10: the batch max-shift result
/// up to rescale rounding (~ulp), two K-cache read passes saved per layer on top of the one
/// launch and two global round-trips. The single work-group is
/// what lets the barrier cover the appends: NH items (8 at 2B, 24 at 27B) each stage two
/// 256-float private arrays, no LDS spill, and the queue stays in order so no other kernel
/// touches the KV cache concurrently.
__kernel void attn_fused(__global const float *qn, __global const float *kr,
                         __global const float *vv,
                         __global const float *qnw, __global const float *knw,
                         __global ushort *Kdev, __global ushort *Vdev,
                         __global const float *cosall, __global const float *sinall,
                         uint moff, uint pos,
                         __global float *hout,
                         uint NH, uint NKV, uint G, uint HD, uint rh, uint n) {
    uint hh = get_global_id(0);
    if (hh >= NH) return;
    uint kv = hh / G;
    float q[ATTN_HD_MAX];
    {
        __global const float *src = qn + (size_t)hh * 2u * HD;
        float sum = 0.0f, c = 0.0f;
        for (uint j = 0; j < HD; j++) {
            float y = src[j] * src[j] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        float rcp = 1.0f / sqrt(sum / (float)HD + 1e-6f);
        __global const float *cs = cosall + (size_t)pos * rh;
        __global const float *sn = sinall + (size_t)pos * rh;
        uint r2 = 2u * rh;
        for (uint j = 0; j < HD; j++) {
            float v;
            if (j < r2) {
                uint j0 = j % rh, j1 = j0 + rh;
                float a = src[j0] * rcp * qnw[j0];
                float b = src[j1] * rcp * qnw[j1];
                v = (j < rh) ? (a * cs[j0] - b * sn[j0]) : (a * sn[j0] + b * cs[j0]);
            } else {
                v = src[j] * rcp * qnw[j];
            }
            q[j] = v;
        }
    }
    if (hh % G == 0u) {
        __global const float *src = kr + (size_t)kv * HD;
        float sum = 0.0f, c = 0.0f;
        for (uint j = 0; j < HD; j++) {
            float y = src[j] * src[j] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        float rcp = 1.0f / sqrt(sum / (float)HD + 1e-6f);
        __global const float *cs = cosall + (size_t)pos * rh;
        __global const float *sn = sinall + (size_t)pos * rh;
        size_t kvo = moff + ((size_t)pos * NKV + kv) * HD;
        uint r2 = 2u * rh;
        for (uint j = 0; j < HD; j++) {
            float v;
            if (j < r2) {
                uint j0 = j % rh, j1 = j0 + rh;
                float a = src[j0] * rcp * knw[j0];
                float b = src[j1] * rcp * knw[j1];
                v = (j < rh) ? (a * cs[j0] - b * sn[j0]) : (a * sn[j0] + b * cs[j0]);
            } else {
                v = src[j] * rcp * knw[j];
            }
            vstore_half(v, kvo + j, Kdev);
            vstore_half(vv[(size_t)kv * HD + j], kvo + j, Vdev);
        }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    float m = -1e30f;
    float l = 0.0f;
    float acc[ATTN_HD_MAX];
    for (uint j = 0; j < HD; j++) acc[j] = 0.0f;
    for (uint t = 0; t < n; t++) {
        size_t base = moff + ((size_t)t * NKV + kv) * HD;
        float a = 0.0f;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 kf = vload_half8((base + j) >> 3, (const __global half *)Kdev);
                float8 qv = vload8(0, q + j);
                float8 pr = kf * qv;
                a += pr.s0; a += pr.s1; a += pr.s2; a += pr.s3;
                a += pr.s4; a += pr.s5; a += pr.s6; a += pr.s7;
                j += 8u;
                continue;
            }
#endif
            a += vload_half(base + j, (const __global half *)Kdev) * q[j];
            j++;
        }
        float s = a * 0.0625f;
        float m_new = fmax(m, s);
        float r = exp(m - m_new);
        float e = exp(s - m_new);
        m = m_new;
        l = l * r + e;
        for (uint j = 0; j < HD;) {
#if HAVE_HALF8
            if (j + 8u <= HD) {
                float8 vf = vload_half8((base + j) >> 3, (const __global half *)Vdev);
                acc[j] = acc[j] * r + e * vf.s0; acc[j + 1u] = acc[j + 1u] * r + e * vf.s1;
                acc[j + 2u] = acc[j + 2u] * r + e * vf.s2; acc[j + 3u] = acc[j + 3u] * r + e * vf.s3;
                acc[j + 4u] = acc[j + 4u] * r + e * vf.s4; acc[j + 5u] = acc[j + 5u] * r + e * vf.s5;
                acc[j + 6u] = acc[j + 6u] * r + e * vf.s6; acc[j + 7u] = acc[j + 7u] * r + e * vf.s7;
                j += 8u;
                continue;
            }
#endif
            acc[j] = acc[j] * r + e * vload_half(base + j, (const __global half *)Vdev);
            j++;
        }
    }
    __global const float *gate = qn + (size_t)hh * 2u * HD + HD;
    float inv = 1.0f / l;
    for (uint j = 0; j < HD; j++)
        hout[(size_t)hh * HD + j] = (acc[j] * inv) / (1.0f + exp(-gate[j]));
}

/// `argmax_row` (K11) reduces one logits row to its argmax on the device: one work-group
/// of 256 lanes, each striding the row and keeping its local best with strict `>` (first
/// max wins, like np.argmax and kcpu.c's head loop), then lane 0 reduces the 256 locals
/// in lane order. The index lands in out[0]; out[1] carries the value bits for debugging.
__kernel void argmax_row(__global const float *row, uint n, __global uint *out) {
    uint lid = get_local_id(0);
    uint nloc = get_local_size(0);
    __local float bestv[256];
    __local uint besti[256];
    float bv = -3.402823e38f;
    uint bi = 0u;
    for (uint i = lid; i < n; i += nloc) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    bestv[lid] = bv;
    besti[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        float gv = bestv[0];
        uint gi = besti[0];
        for (uint w = 1u; w < nloc; w++) {
            if (bestv[w] > gv) { gv = bestv[w]; gi = besti[w]; }
        }
        out[0] = gi;
        out[1] = as_uint(gv);
    }
}
"""


def _attn_build_options(hd):
    """The attn kernels' build option for a pack with this head_dim.

    ``HAVE_HALF8`` is a compile-time macro (``cl_khr_fp16``): a driver without fp16 cannot build
    these kernels at all (the f16 K/V cache uses ``vstore_half``/``vload_half``), and the scalar
    tail is the lane-alignment fallback on a driver that has it. There the half8 loads index
    with ``(base + j) >> 3``, exact only when ``base = moff + (t * NKV + kv) * HD`` is an 8-half
    multiple -- i.e. when HD is. A pack whose head_dim is not is built with
    ``KINDI_NO_HALF8`` and pays the scalar K/V loop. The work-group capacity is a
    ``-D`` option from the Python constant, not a second literal in the source.
    """
    option = b"-DATTN_WG_MAX=%d" % ATTN_WG_MAX
    return option if int(hd) % 8 == 0 else option + b" -DKINDI_NO_HALF8=1"


def _require_fp16(info):
    """Refuse an OpenCL device without fp16 before any program is built.

    The K/V cache is f16 and the gates/attention sources use ``vstore_half`` and
    ``vload_half``. Without ``cl_khr_fp16`` those kernels cannot build; failing here
    turns a late opaque build error into a named device capability error.
    """
    if "cl_khr_fp16" not in (info.get("extensions") or ""):
        raise ValueError(
            "the selected OpenCL device lacks cl_khr_fp16; the f16 K/V cache and attention "
            "kernels need it (choose another device or the CPU engine)")


class _Device(object):
    """The OpenCL plumbing shared by the kernels: two programs, counted enqueues."""

    def __init__(self, loader, opener, device, device_name, report, attn_options=None, fused=False):
        self.report = report
        self.attn_options = attn_options      # None: half8 loads where the device compiles them
        self.fused = fused                    # build the resident pair kernels only when used
        self.enqueues = 0
        self.buffers, self.kernels, self.programs = [], [], []
        self._released = False
        try:
            self._setup(loader, opener, device, device_name)
        except BaseException:
            # a context, a queue or a kernel build that fails halfway must not stay on the device:
            # the caller never receives this object, so nothing else could release them
            self.release()
            raise

    def _setup(self, loader, opener, device, device_name):
        report = self.report
        lib, error = _open(loader, opener)
        if lib is None:
            raise ValueError(error or "OpenCL loader unavailable")
        self.lib = lib
        try:
            _bind(lib)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("OpenCL loader is missing an API: %s" % exc) from exc
        devices, error = _enumerate(lib, report)
        if devices is None:
            raise ValueError(error or "OpenCL device enumeration failed")
        picked, info, error = pick_device(lib, devices, device, device_name)
        if error or picked is None or info is None:
            raise ValueError((error or "the selected device could not be read"))
        platform, device_handle, platform_entry = devices[picked]
        _require_fp16(info)
        report["platform"] = platform_entry["name"]
        report["device"] = info
        report["fp64"] = "cl_khr_fp64" in (info.get("extensions") or "")
        report["fp16"] = "cl_khr_fp16" in (info.get("extensions") or "")
        report["attn_half8"] = (bool(report["fp16"])
                                and b"KINDI_NO_HALF8" not in (self.attn_options or b""))
        if "arc" not in (info.get("name") or "").lower():
            report["warnings"].append(
                "the selected device is %r, not an Arc: pass --device-name Arc for a run whose "
                "numbers may be quoted as Arc" % (info.get("name"),))
        properties = (ctypes.c_void_p * 3)(CL_CONTEXT_PLATFORM, platform, None)
        handles = (ctypes.c_void_p * 1)(device_handle)
        code = ctypes.c_int(0)
        self.context = lib.clCreateContext(properties, 1, handles, None, None, ctypes.byref(code))
        report["returncodes"]["clCreateContext"] = _hex(code.value)
        if not self.context or code.value != CL_SUCCESS:
            raise ValueError("clCreateContext returned %s" % _hex(code.value))
        code = ctypes.c_int(0)
        queue_flags = CL_QUEUE_PROFILING_ENABLE if report.get("profile") is not None else 0
        self.queue = lib.clCreateCommandQueue(self.context, device_handle, queue_flags,
                                              ctypes.byref(code))
        report["returncodes"]["clCreateCommandQueue"] = _hex(code.value)
        if not self.queue or code.value != CL_SUCCESS:
            raise ValueError("clCreateCommandQueue returned %s" % _hex(code.value))
        self.device_handle = device_handle
        self.handles = handles
        self.rms_program = self._build(NORM_SOURCE, "rms_sum",
                                       options=self._fused_options())
        self.norm_program = self.rms_program
        self.rms = self._kernel(self.rms_program, b"rms_sum")
        self.fold = self._kernel(self.rms_program, b"fold_sign")
        self.norm_fold = (self._kernel(self.rms_program, b"norm_fold")
                          if self.fused else None)
        gemv_program = self._build(GEMV_SOURCE, "pack_gemv4")
        self.gemv_program = gemv_program
        self.gemv4 = self._kernel(gemv_program, b"pack_gemv4")
        self.gemv5 = self._kernel(gemv_program, b"pack_gemv5")
        self.gemv4_wg = self._kernel(gemv_program, b"pack_gemv4_wg")
        self.gemv5_wg = self._kernel(gemv_program, b"pack_gemv5_wg")
        self.gemv4_group = self._kernel(gemv_program, b"pack_gemv4_group")
        self.gemv5_group = self._kernel(gemv_program, b"pack_gemv5_group")
        self.gemv = self.gemv4
        self.gemv_wg = self.gemv4_wg
        self.reduce = self._kernel(gemv_program, b"pack_gemv_reduce")
        self.reduce4 = self._kernel(gemv_program, b"pack_gemv_reduce4")
        concat_program = self._build(CONCAT_SOURCE, "concat3")
        self.concat = self._kernel(concat_program, b"concat3")
        self.silu_mul = self._kernel(concat_program, b"silu_mul")
        gates_program = self._build(GATES_SOURCE, "ssm_gates",
                                    options=self._fused_options(self.attn_options))
        self.gates_program = gates_program
        self.gates = self._kernel(gates_program, b"ssm_gates")
        self.conv1d = self._kernel(gates_program, b"conv1d_silu")
        self.gates_conv = self._kernel(gates_program, b"ssm_gates_conv")
        self.concat4 = self._kernel(gates_program, b"concat4")
        self.l2norm = self._kernel(gates_program, b"l2norm_heads")
        self.delta = self._kernel(gates_program, b"gdn_delta")
        self.delta_l2 = self._kernel(gates_program, b"gdn_delta_l2")
        self.qkrope = self._kernel(gates_program, b"qk_norm_rope")
        self.qkrope_wg = self._kernel(gates_program, b"qk_norm_rope_wg")
        self.attndec = self._kernel(gates_program, b"attn_decode")
        self.attndec_wg = self._kernel(gates_program, b"attn_decode_wg")
        self.attnfused = self._kernel(gates_program, b"attn_fused")
        self.argmax = self._kernel(gates_program, b"argmax_row")
        self.residual_add = self._kernel(gates_program, b"residual_add")
        self.gdn_mix = self._kernel(gates_program, b"gdn_mix")
        self.silu_fold = (self._kernel(gates_program, b"silu_fold")
                          if self.fused else None)
        self.gdn_mix_fold = (self._kernel(gates_program, b"gdn_mix_fold")
                             if self.fused else None)

    def _fused_options(self, base=None):
        """The build options that include the fused resident kernels.

        The guarded sources compile the pair kernels only under KINDI_FUSED, so a
        non-resident device or the `intel-norm` probe does not compile the local-memory
        kernels it will never launch.  `base` carries options such as NO_HALF8.
        """
        if not self.fused:
            return base
        return b"-DKINDI_FUSED=1" + (b" " + base if base else b"")

    def _build(self, source, kernel_name, options=None):
        code = ctypes.c_int(0)
        src = source.encode("utf-8")
        lengths = ctypes.c_size_t(len(src))
        strings = (ctypes.c_char_p * 1)(src)
        program = self.lib.clCreateProgramWithSource(self.context, 1, strings, ctypes.byref(lengths),
                                                     ctypes.byref(code))
        self.report["returncodes"]["clCreateProgramWithSource"] = _hex(code.value)
        if program:
            # registered as soon as the driver returns one: a failed create can still leave a
            # non-null program, and `__init__` only releases what the device already owns
            self.programs.append(program)
        if not program or code.value != CL_SUCCESS:
            raise ValueError("clCreateProgramWithSource returned %s" % _hex(code.value))
        build = int(self.lib.clBuildProgram(program, 1, self.handles, options, None, None))
        self.report["returncodes"]["clBuildProgram"] = _hex(build)
        if build != CL_SUCCESS:
            raise ValueError("the kernel did not build: %s"
                             % _build_log(self.lib, program, self.device_handle))
        return program

    def _kernel(self, program, name):
        code = ctypes.c_int(0)
        kernel = self.lib.clCreateKernel(program, name, ctypes.byref(code))
        self.report["returncodes"]["clCreateKernel/" + name.decode()] = _hex(code.value)
        if not kernel:
            raise ValueError("clCreateKernel failed")
        self.kernels.append(kernel)
        return kernel

    def cached_kernel(self, program, name, args):
        """A private kernel object with its invariant arguments already set.

        clSetKernelArg values persist on the kernel object.  The step launches the same
        per-tensor GEMV and per-layer norm hundreds of times a token, and only one or two
        arguments change; a clone per call site turns 7,637 clSetKernelArg calls into a
        few hundred.  Every clone is registered for release with the base kernels.
        """
        kernel = self._kernel(program, name if isinstance(name, bytes) else name.encode("ascii"))
        for index, value in enumerate(args):
            if value is not None:
                _set_arg(self.lib, kernel, index, value)
        return kernel

    def release(self):
        """Free every OpenCL object this device created, once.

        The buffers, kernels, programs, the queue and the context are all created here and nothing
        else owns them, so a run that ends - or a setup that raises - frees them at one point. The
        queue is drained first: releasing a buffer with work still queued against it is undefined.
        A second call is a no-op, so both the run's `finally` and a caller's cleanup can ask.
        """
        if self._released:
            return 0
        self._released = True
        # a setup that raised before the library loaded has nothing to free
        lib = getattr(self, "lib", None)
        queue = getattr(self, "queue", None)
        context = getattr(self, "context", None)
        if lib is None:
            return 0
        freed = 0
        if queue is not None:
            try:
                _finish(lib, queue, self.report, "clFinishRelease")
            except Exception:                # a failed drain must not keep the allocations
                pass
        try:
            for kernel in self.kernels:
                lib.clReleaseKernel(kernel)
                freed += 1
            for program in self.programs:
                lib.clReleaseProgram(program)
                freed += 1
            for buf in self.buffers:
                lib.clReleaseMemObject(buf)
                freed += 1
            if queue is not None:
                lib.clReleaseCommandQueue(queue)
            if context is not None:
                lib.clReleaseContext(context)
        finally:
            self.kernels, self.programs, self.buffers = [], [], []
            self.queue = self.context = None
        return freed

    def buffer(self, data, flags, key):
        from .intel_ternary import _buffer
        buf = _buffer(self.lib, self.context, flags, data, self.report, key)
        self.buffers.append(buf)
        return buf

    def write(self, buf, data, key):
        """Enqueue a non-blocking host write; counted like every other enqueue.

        The queue is in-order, so a kernel launched after this write reads the new bytes; the
        host must not free or mutate the source before the queue drains, which the blocking
        reads do. A blocking write costs its own sync (~0.2 ms here) and buys nothing."""
        array = np.ascontiguousarray(data, dtype=np.float32)
        queue = self.queue
        if queue is None:
            raise RuntimeError("kindi: this device was released")
        code = int(self.lib.clEnqueueWriteBuffer(
            ctypes.c_void_p(int(queue)), ctypes.c_void_p(int(buf)), ctypes.c_uint(0),
            ctypes.c_size_t(0),
            ctypes.c_size_t(int(array.nbytes)),
            ctypes.cast(array.ctypes.data, ctypes.c_void_p), ctypes.c_uint(0), None, None))
        self.enqueues += 1
        self.report["returncodes"][key] = _hex(code)
        if code != CL_SUCCESS:
            raise ValueError("%s returned %s" % (key, _hex(code)))

    def read(self, buf, elements, key):
        out = _read_back(self.lib, self.queue, buf, elements, self.report, key)
        self.enqueues += 1
        return np.frombuffer(out, dtype=np.float32).copy()

    def read_bytes(self, buf, nbytes, key):
        """Read raw bytes (the f16 K/V mirror is not float32)."""
        nbytes = int(nbytes)
        if nbytes % 4:
            raise ValueError("kindi: raw reads must be a multiple of 4 bytes, not %d" % nbytes)
        out = _read_back(self.lib, self.queue, buf, nbytes // 4, self.report, key)
        self.enqueues += 1
        return out

    def write_bytes(self, buf, data, key, blocking=False):
        """Enqueue raw bytes; unlike `write`, this keeps uint16/f16 payloads intact."""
        array = np.ascontiguousarray(data)
        queue = self.queue
        if queue is None:
            raise RuntimeError("kindi: this device was released")
        code = int(self.lib.clEnqueueWriteBuffer(
            ctypes.c_void_p(int(queue)), ctypes.c_void_p(int(buf)),
            ctypes.c_uint(1 if blocking else 0),
            ctypes.c_size_t(0), ctypes.c_size_t(int(array.nbytes)),
            ctypes.cast(array.ctypes.data, ctypes.c_void_p), ctypes.c_uint(0), None, None))
        self.enqueues += 1
        self.report["returncodes"][key] = _hex(code)
        if code != CL_SUCCESS:
            raise ValueError("%s returned %s" % (key, _hex(code)))


class ArcStep(object):
    """One decode token on the Arc: device folds + GEMVs + gates/conv, host or resident state."""

    def __init__(self, pack_dir, loader=None, opener=None, device=0, device_name=None, ctx=2048,
                 kv=None, resident=None):
        self.report = {"returncodes": {}, "warnings": [], "platforms": [], "pack": {"dir": pack_dir},
                       "loader": {"available": True}, "ok": False}
        profile_mode = os.environ.get("KINDI_INTEL_PROFILE", "").strip().lower()
        if profile_mode not in ("", "0", "false", "no", "off"):
            self.report["profile"] = {}
            self.report["profile_mode"] = "queue" if profile_mode == "queue" else "wait"
        self.pack_dir = pack_dir
        self.use_gates = _env_on("KINDI_INTEL_GATES", True)
        self.use_delta = self.use_gates and _env_on("KINDI_INTEL_DELTA", True)
        # Resident mode keeps the residual stream and the layer intermediates on the card:
        # it requires the f16 device-attention path, because the host attention path returns
        # a vector that would have to be uploaded on every layer.  It is opt-in for the
        # `intel-step`/`intel-run` probes; the server passes its own resident default.
        self.use_resident = (_env_on("KINDI_INTEL_RESIDENT", False) if resident is None
                             else bool(resident))
        # The resident loop's four elementwise/fold pairs are fused by default; FUSE=0
        # keeps the old two-launch pair for an A/B (and is the only reason the split
        # kernels remain in this file).
        self.use_fused = self.use_resident and _env_on("KINDI_INTEL_FUSE", True)
        if self.use_resident and not (self.use_gates and self.use_delta):
            raise ValueError(
                "kindi: KINDI_INTEL_RESIDENT=1 needs the device gates and delta rule; "
                "unset KINDI_INTEL_GATES/KINDI_INTEL_DELTA (they are host fallbacks and "
                "would each force a residual round trip).")
        # ARC-1 lands exact but with no measured win (27B 587.7 -> 591.2/595.5 ms/step,
        # page benchmarks/2026-11-27-i7-8086k-arc-a770-bonsai25-27b-k9k10/), so the K7
        # path stays the default until an attention kernel measures faster.
        attn = _env_on("KINDI_INTEL_ATTN", False)
        self.use_attn = self.use_resident or attn
        attn_env = os.environ.get("KINDI_INTEL_ATTN")
        if (self.use_resident and attn_env is not None and attn_env.strip() and not attn):
            raise ValueError(
                "kindi: KINDI_INTEL_RESIDENT=1 needs the device attention path; "
                "unset KINDI_INTEL_ATTN (host attention would upload every layer's output).")
        # ARC-1f fuses K9+K10 into one launch per attention layer (no qr/kro round-trip),
        # op-for-op identical to the split path; measured a wash at 27B (barrier plus a
        # live q+acc private pair costs what the launch saves), so the split kernels stay
        # the default and KINDI_INTEL_ATTN_FUSED=1 opts into the fused form for A/B.
        self.use_attn_fused = self.use_attn and _env_on("KINDI_INTEL_ATTN_FUSED", False)
        # K11 removes the final host download (993 KiB of logits at 27B vocab); the physics
        # says win-or-wash, and the 27B page below either confirms it or flips this to 0.
        self.use_argmax = _env_on("KINDI_INTEL_ARGMAX", True)
        manifest = json.load(open(os.path.join(pack_dir, "kindi_pack.json"), encoding="utf-8"))
        self.manifest = manifest
        d = manifest["dimensions"]
        self.D, self.NFF = int(d["width"]), int(d["ffn"])
        self.NH, self.NKV, self.HD = int(d["heads"]), int(d["kv_heads"]), int(d["head_dim"])
        self.NK, self.HK = int(d["groups"]), int(d["state_size"])
        self.NV = int(d["gdn_inner"]) // self.HK
        self.HB = int(manifest.get("hadamard_block") or 512)
        self.NL = int(d["layers"])
        self.rh = int(d["rope_dim"]) // 2
        self.rope_dim = int(d["rope_dim"])
        self.rope_base = float(d["rope_base"])
        self.CC = 2 * self.NK * self.HK + self.NV * self.HK
        if self.HK > 128:
            raise ValueError("K7 gdn_delta stages at most 128 head channels, not %d" % self.HK)
        if self.HD > 256:
            raise ValueError("K10 attn_decode / attn_fused stage at most 256 head channels, not %d" % self.HD)
        self.vocab = int(manifest["vocab"])
        self.ctx = ctx
        # The host attention path's K/V cache: f16 (default) or q8_0 (int8 + one fp16
        # scale per 32 values, the CUDA cache's layout).  q8_0 halves the cache's memory;
        # it is lossy against the f16 reference, so the step reports the divergence rather
        # than claiming exactness.  The ARC-1 device path is f16-only (see `_kv_mode`).
        self.kv = _kv_mode(kv or os.environ.get("KINDI_KV", ""), self.use_attn, self.HD)
        # HD % 8 == 0 keeps the half8 K/V loads (the fast path on any fp16 driver); otherwise the attn program
        # is built with KINDI_NO_HALF8 and reads K/V through the scalar tail, which is exact at every head
        # dim. HD > 256 is still refused above: the private accumulator is ATTN_HD_MAX entries.
        self.dev = _Device(loader or DEFAULT_LOADER, opener, device, device_name, self.report,
                           attn_options=_attn_build_options(self.HD), fused=self.use_fused)
        self._load_pack()
        self.report["resident"] = bool(self.use_resident)
        self.report["fused"] = bool(self.use_fused)
        inv = np.float64(self.rope_base) ** (-2.0 * np.arange(self.rh) / self.rope_dim)
        th = np.arange(self.ctx, dtype=np.float64)[:, None] * inv[None, :]
        self.cos, self.sin = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
        self._allocate()
        self.reset()

    # -- pack and device setup --
    def _load_pack(self):
        pack_dir = self.pack_dir
        with open(os.path.join(pack_dir, "bcodes_index.json"), encoding="utf-8") as f:
            bc = json.load(f)
        with open(os.path.join(pack_dir, "kindi_pack.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.trit_pack = check_pack(self.manifest, bc, pack_dir)
        with open(os.path.join(pack_dir, "index.json"), encoding="utf-8") as f:
            idx = json.load(f)
        self.bc = bc["tensors"]
        self.dev.gemv = self.dev.gemv5 if self.trit_pack == 5 else self.dev.gemv4
        self.dev.gemv_wg = self.dev.gemv5_wg if self.trit_pack == 5 else self.dev.gemv4_wg
        size = os.path.getsize(os.path.join(pack_dir, "bcodes.bin"))
        _validate_codes(self.bc, size, self.trit_pack)
        self.report.setdefault("pack", {})["trit_pack"] = self.trit_pack
        self.f32_index = idx["tensors"]
        # memory-mapped, not read: the 27B pack is ~7.1 GB of codes and the embedding row is the
        # only part read back per token, so residency belongs to the page cache, not to this process.
        self.bcodes = np.memmap(os.path.join(pack_dir, "bcodes.bin"), dtype=np.uint8, mode="r")
        self.dpm16 = np.fromfile(os.path.join(pack_dir, "dpm.bin"), dtype=np.uint8).view("<f2")
        self.f32bin = np.fromfile(os.path.join(pack_dir, "f32.bin"), dtype=np.float32)
        self.signs = {int(k): np.fromfile(os.path.join(pack_dir, "signs_%d.f32" % int(k)),
                                          dtype=np.float32).copy()
                      for k in _signs(pack_dir, idx)}
        self.attn_layers = sorted({int(n.split(".")[1]) for n in self.bc
                                   if n.endswith(".attn_q.weight")})
        # The 2B ties its head to the token embedding; the 27B ships a separate `output.weight`, and
        # the manifest names whichever one the model actually uses.
        head = self.manifest.get("head") or "token_embd.weight"
        if head not in self.bc:
            raise ValueError("pack manifest names head %r, which is not in bcodes_index.json" % head)
        self.head = head

    def _f32(self, name):
        entry = self.f32_index[name]
        off, n = int(entry["f32_off"]) // 4, int(entry["nfloats"])
        return self.f32bin[off:off + n].copy()

    def _codes_buffers(self, dev):
        """Split the code blob into device buffers the driver accepts, on tensor boundaries.

        The 27B pack is 6.7 GB of codes and this driver refuses one allocation that size
        (CL_INVALID_BUFFER_SIZE), so the blob is grouped into buffers of at most CODES_CHUNK bytes.
        A tensor never straddles a buffer: its GEMV byte offset becomes relative to its chunk.  The
        slices stay views of the mapping, so no chunk is copied into RAM to upload."""
        length = int(self.bcodes.size)
        names = sorted(self.bc, key=lambda n: int(self.bc[n]["bc_off"]))
        groups, start, items = [], None, []
        for i, n in enumerate(names):
            off = int(self.bc[n]["bc_off"])
            end = int(self.bc[names[i + 1]]["bc_off"]) if i + 1 < len(names) else length
            if start is None:
                start = off
            items.append((n, off))
            if end - start >= CODES_CHUNK:
                groups.append((start, end, items))
                start, items = None, []
        if items:
            groups.append((start, length, items))
        self.codes_buf, self.bc_chunk = [], {}
        for gi, (s0, s1, group) in enumerate(groups):
            buf = dev.buffer(self.bcodes[s0:s1], CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                             "clCreateBufferCodes%d" % gi)
            self.codes_buf.append(buf)
            for n, off in group:
                self.bc_chunk[n] = (buf, off - s0)
        return self.codes_buf

    def _codes_args(self, name):
        """The chunk buffer holding tensor `name`, and its byte offset inside that buffer."""
        return self.bc_chunk[name]

    def _allocate(self):
        dev = self.dev
        self._codes_buffers(dev)
        self.scales = {}
        for name, entry in self.bc.items():
            phases = int(entry["ne0"]) // 128
            tensor = {"rows": int(entry["rows"]), "phases": phases,
                      "dpm_off": int(entry["dpm_off"])}
            self.scales[name] = dev.buffer(
                np.ascontiguousarray(dpm_view(self.dpm16, tensor).astype(np.float32).reshape(-1)),
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, "clCreateBufferScales")
            entry["_phases"] = phases
        # The work-group GEMV reduces its parts in local memory; the old per-part partial
        # buffer (39.7 MB at the 27B head) is no longer allocated.
        self.partial = None
        W = max(self.D, self.NFF, self.NV * self.HK, self.NH * self.HD)
        self.W = W
        z = np.zeros(W, dtype=np.float32)
        # Only the buffers a kernel both writes and reads are READ_WRITE. On this driver a
        # READ_WRITE allocation is measurably slower for the hot small buffers (a blanket change
        # cost 220 -> 566 ms/step on the 27B), so the one-sided flags stay where the kernels
        # honour them: h/xp/... are written by the host or one kernel and only read by others.
        # Resident mode reads and updates the residual in place, so h/res need both
        # directions; the default path keeps the one-sided flags it was measured with.
        hot_flags = CL_MEM_READ_WRITE if self.use_resident else CL_MEM_WRITE_ONLY
        self.h = dev.buffer(z, hot_flags, "clCreateBufferH")
        self.res = dev.buffer(z, hot_flags, "clCreateBufferRes")
        self.xn = dev.buffer(z, CL_MEM_WRITE_ONLY, "clCreateBufferXn")
        self.xp = dev.buffer(z, CL_MEM_WRITE_ONLY, "clCreateBufferXp")
        self.ybuf = dev.buffer(np.zeros(self.vocab, dtype=np.float32), CL_MEM_WRITE_ONLY,
                               "clCreateBufferY")
        self.ybuf2 = dev.buffer(np.zeros(self.vocab, dtype=np.float32), CL_MEM_WRITE_ONLY,
                                "clCreateBufferY2")
        self.ybuf3 = dev.buffer(np.zeros(self.vocab, dtype=np.float32), CL_MEM_WRITE_ONLY,
                                "clCreateBufferY3")
        self.ygroup = dev.buffer(np.zeros(self.vocab, dtype=np.float32), CL_MEM_WRITE_ONLY,
                                 "clCreateBufferYGroup")
        self.sig = dev.buffer(np.ones(W, dtype=np.float32), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              "clCreateBufferSig")
        self.ones = dev.buffer(np.ones(W, dtype=np.float32), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               "clCreateBufferOnes")
        self.sign_buf = {w: dev.buffer(np.ascontiguousarray(s), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       "clCreateBufferSign%d" % w)
                         for w, s in self.signs.items()}
        self.norm_buf = {}
        for name in ("output_norm.weight",):
            self.norm_buf[name] = dev.buffer(
                np.ascontiguousarray(self._f32(name)), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                "clCreateBufferNorm")
        for il in range(self.NL):
            for suf in ("attn_norm.weight", "post_attention_norm.weight"):
                nm = "blk.%d.%s" % (il, suf)
                self.norm_buf[nm] = dev.buffer(
                    np.ascontiguousarray(self._f32(nm)), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    "clCreateBufferNorm")
        # K5/K6 weights, uploaded once per GDN layer: [beta; alpha] stacked, dt/a, conv (CC, 4).
        self.gate = {}
        gate_rows = set()
        for il in range(self.NL):
            if il in self.attn_layers:
                continue
            gp = "blk.%d." % il
            gate_rows.add(int(self.bc[gp + "attn_gate.weight"]["rows"]))
            stacked = np.concatenate([
                self._f32(gp + "ssm_beta.weight").reshape(self.NV, self.D),
                self._f32(gp + "ssm_alpha.weight").reshape(self.NV, self.D)], axis=0)
            flags = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR
            self.gate[il] = {
                "w": dev.buffer(np.ascontiguousarray(stacked, dtype=np.float32), flags,
                                "clCreateBufferGateW%d" % il),
                "dt": dev.buffer(np.ascontiguousarray(self._f32(gp + "ssm_dt.bias")), flags,
                                 "clCreateBufferGateDt%d" % il),
                "a": dev.buffer(np.ascontiguousarray(self._f32(gp + "ssm_a")), flags,
                                "clCreateBufferGateA%d" % il),
                "cw": dev.buffer(np.ascontiguousarray(
                    self._f32(gp + "ssm_conv1d.weight").reshape(self.CC, 4)), flags,
                    "clCreateBufferConvW%d" % il),
                "nw": dev.buffer(np.ascontiguousarray(self._f32(gp + "ssm_norm.weight")), flags,
                                 "clCreateBufferDeltaNw%d" % il),
            }
        if len(gate_rows) != 1:
            raise ValueError("pack: the GDN layers disagree on attn_gate rows %s; the gates group read "
                             "sizes one slice for every layer" % sorted(gate_rows))
        self.gate_rows = gate_rows.pop()
        # COPY_HOST_PTR alone is CL_MEM_READ_WRITE plus the initial copy.
        rwcopy = CL_MEM_COPY_HOST_PTR
        # conv1d_silu writes cs, then l2norm_heads/gdn_delta read it; ssm_gates writes gb/gg,
        # then gdn_delta reads them. WRITE_ONLY is what the kernels were written against and
        # what the driver runs fastest; READ_WRITE here cost 2.5x on the whole step.
        self.cs = dev.buffer(np.zeros(self.CC, dtype=np.float32),
                             CL_MEM_WRITE_ONLY, "clCreateBufferCs")
        self.gb = dev.buffer(np.zeros(self.NV, dtype=np.float32),
                             CL_MEM_WRITE_ONLY, "clCreateBufferGb")
        self.gg = dev.buffer(np.zeros(self.NV, dtype=np.float32),
                             CL_MEM_WRITE_ONLY, "clCreateBufferGg")
        self._conv_zeros = np.zeros(self.NL * 3 * self.CC, dtype=np.float32)
        self.conv_state = dev.buffer(self._conv_zeros, rwcopy, "clCreateBufferConvState")
        self.ggroup = dev.buffer(np.zeros(self.CC + 2 * self.NV + self.gate_rows,
                                          dtype=np.float32),
                                 CL_MEM_WRITE_ONLY, "clCreateBufferGGroup")
        # K7 state, one slot per layer (attn layers waste theirs): M persists on the device
        # across tokens, outn carries one layer's delta output to the group read.
        self._M_zeros = np.zeros(self.NL * self.NV * self.HK * self.HK, dtype=np.float32)
        self.Mdev = dev.buffer(self._M_zeros, rwcopy, "clCreateBufferMState")
        self.outn = dev.buffer(np.zeros(self.NV * self.HK, dtype=np.float32),
                               CL_MEM_WRITE_ONLY, "clCreateBufferOutn")
        # ARC-1 attention state: qr/kro carry one layer's normed q/k to the scores; Kdev/Vdev
        # hold the f16 KV cache for every attention layer ([nA, ctx, NKV, HD] half bits),
        # written by qk_norm_rope at [pos] and read by attn_decode over [0..pos]. The buffers
        # start unwritten, but every slot is written before it is read within a run (runs
        # start at pos 0), so no zeroing is needed. cosall/sinall and the per-layer q/k norm
        # weights are pack constants, uploaded once.
        # qk_norm_rope writes qr/kro and attn_decode reads them, and attention appends K/V at
        # [pos] before reading [0..pos], so the device-attention path needs READ_WRITE: reading
        # a WRITE_ONLY object is undefined and aborted the driver (27B, ~400 tokens, fused).
        # The default host-attention path never launches a kernel over Kdev/Vdev, so allocate
        # them only when the device path is selected: at 27B/2K they are 128 MiB of device
        # memory, and at 24K 1.5 GiB, that the server path previously reserved and never read.
        self.qr = dev.buffer(np.zeros(self.NH * self.HD, dtype=np.float32),
                             CL_MEM_WRITE_ONLY, "clCreateBufferQr")
        self.kro = dev.buffer(np.zeros(self.NKV * self.HD, dtype=np.float32),
                              CL_MEM_WRITE_ONLY, "clCreateBufferKro")
        self.kv_cells = len(self.attn_layers) * self.ctx * self.NKV * self.HD
        self.device_kv_bytes = 0
        if self.use_attn:
            self.Kdev = dev.buffer(np.zeros(self.kv_cells, dtype=np.uint16),
                                   CL_MEM_READ_WRITE, "clCreateBufferKAttn")
            self.Vdev = dev.buffer(np.zeros(self.kv_cells, dtype=np.uint16),
                                   CL_MEM_READ_WRITE, "clCreateBufferVAttn")
            self.device_kv_bytes = 2 * self.kv_cells * 2
        else:
            self.Kdev = self.Vdev = None
        roflags = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR
        self.cosall = dev.buffer(np.ascontiguousarray(self.cos), roflags,
                                 "clCreateBufferCosAll")
        self.sinall = dev.buffer(np.ascontiguousarray(self.sin), roflags,
                                 "clCreateBufferSinAll")
        self.qnwk = {}
        for ail in self.attn_layers:
            agp = "blk.%d." % ail
            self.qnwk[ail] = (
                dev.buffer(np.ascontiguousarray(self._f32(agp + "attn_q_norm.weight")), roflags,
                           "clCreateBufferQnw%d" % ail),
                dev.buffer(np.ascontiguousarray(self._f32(agp + "attn_k_norm.weight")), roflags,
                           "clCreateBufferKnw%d" % ail))
        # K11 token slot: [index, value bits]. The index comes back as 4 bytes instead of
        # the 993 KiB logits row at 27B vocab.
        self.tokbuf = dev.buffer(np.zeros(2, dtype=np.uint32),
                                 CL_MEM_WRITE_ONLY, "clCreateBufferTok")

    def reset(self):
        self.M = {il: np.zeros((self.NV, self.HK, self.HK), dtype=np.float32) for il in range(self.NL)}
        self._xn_cache = None
        self._pending = None
        self.conv = {il: np.zeros(3 * self.CC, dtype=np.float32) for il in range(self.NL)}
        if self.kv in ("q8_0", "k8v4"):
            self.Kc = {il: np.zeros((self.ctx, self.NKV, self.HD), dtype=np.int8)
                       for il in self.attn_layers}
            self.Ks = {il: np.zeros((self.ctx, self.NKV, self.HD // Q8_BLOCK), dtype=np.float16)
                       for il in self.attn_layers}
            if self.kv == "k8v4":
                self.Vc = {il: np.zeros((self.ctx, self.NKV, self.HD // 2), dtype=np.uint8)
                           for il in self.attn_layers}
            else:
                self.Vc = {il: np.zeros((self.ctx, self.NKV, self.HD), dtype=np.int8)
                           for il in self.attn_layers}
            self.Vs = {il: np.zeros((self.ctx, self.NKV, self.HD // Q8_BLOCK), dtype=np.float16)
                       for il in self.attn_layers}
        else:
            self.Kc = {il: np.zeros((self.ctx, self.NKV, self.HD), dtype=np.float16)
                       for il in self.attn_layers}
            self.Vc = {il: np.zeros((self.ctx, self.NKV, self.HD), dtype=np.float16)
                       for il in self.attn_layers}
            self.Ks = self.Vs = {}
        # The cache's own footprint (both tensors over every attention layer), so a run can
        # show what the mode buys instead of asserting it: f16 = 2 bytes/value, q8_0 = one
        # int8 plus one fp16 scale per 32 values (17/16 bytes/value), k8v4 = q8_0 K and a
        # 4-bit V (1 + 1/2 + 1/8 bytes/value).
        cells = self.ctx * self.NKV * self.HD * len(self.attn_layers)
        self.kv_bytes = _kv_bytes(self.kv, cells)
        self.report["kv"] = {"mode": self.kv, "bytes": int(self.kv_bytes), "cells": int(cells),
                             "device_bytes": int(self.device_kv_bytes)}
        # The device conv state persists across tokens like the host dict; reset() re-zeroes it.
        # _conv_zeros is kept alive because the write is non-blocking.
        self.dev.write(self.conv_state, self._conv_zeros, "clEnqueueWriteConvState")
        # The device M state persists the same way; the host M dict below is the fallback path.
        self.dev.write(self.Mdev, self._M_zeros, "clEnqueueWriteMState")

    # -- device calls --
    def _norm_fold(self, h, w_name):
        """rms_sum + fold_sign for width D; leaves the folded input in xp.

        The residual is folded in on the host (h += y after every block), so this is always the
        CPU's add=0 path with h already carrying the sum -- the same xf values either way."""
        dev = self.dev
        dev.write(self.h, h, "clEnqueueWriteH")
        lib, rms, fold = dev.lib, dev.rms, dev.fold
        D, HB = self.D, self.HB
        _set_arg(lib, rms, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, rms, 1, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, rms, 2, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, rms, 3, ctypes.c_uint32(D))
        _set_arg(lib, rms, 4, ctypes.c_uint32(0))
        _local_arg(lib, rms, 5, RMS_LANES * 4)
        _local_arg(lib, rms, 6, RMS_LANES * 4)
        _launch(lib, dev.queue, rms, RMS_LANES, RMS_LANES, self.report, "clEnqueueRmsSum")
        dev.enqueues += 1
        _set_arg(lib, fold, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 1, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 2, ctypes.c_void_p(int(self.norm_buf[w_name])))
        _set_arg(lib, fold, 3, ctypes.c_void_p(int(self.sign_buf[D])))
        _set_arg(lib, fold, 4, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, fold, 5, ctypes.c_void_p(int(self.xn)))
        _set_arg(lib, fold, 6, ctypes.c_void_p(int(self.xp)))
        _set_arg(lib, fold, 7, ctypes.c_uint32(D))
        _set_arg(lib, fold, 8, ctypes.c_uint32(HB))
        _set_arg(lib, fold, 9, ctypes.c_uint32(0))
        _local_arg(lib, fold, 10, HB * 4)
        _launch(lib, dev.queue, fold, (D // HB) * FOLD_LANES, FOLD_LANES, self.report,
                "clEnqueueFoldSign")
        dev.enqueues += 1

    def _fold_in_place(self, width):
        """fold_sign on the vector currently in h (unit weight/scale): the m -> xp step."""
        dev = self.dev
        lib, fold = dev.lib, dev.fold
        _set_arg(lib, fold, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 1, ctypes.c_void_p(int(self.res)))
        _set_arg(lib, fold, 2, ctypes.c_void_p(int(self.ones)))
        _set_arg(lib, fold, 3, ctypes.c_void_p(int(self.sign_buf[width])))
        _set_arg(lib, fold, 4, ctypes.c_void_p(int(self.ones)))
        _set_arg(lib, fold, 5, ctypes.c_void_p(int(self.xn)))
        _set_arg(lib, fold, 6, ctypes.c_void_p(int(self.xp)))
        _set_arg(lib, fold, 7, ctypes.c_uint32(width))
        _set_arg(lib, fold, 8, ctypes.c_uint32(self.HB))
        _set_arg(lib, fold, 9, ctypes.c_uint32(0))
        _local_arg(lib, fold, 10, self.HB * 4)
        _launch(lib, dev.queue, fold, (width // self.HB) * FOLD_LANES, FOLD_LANES,
                self.report, "clEnqueueFoldOnly")
        dev.enqueues += 1

    def _fold_only(self, src, width, sign_width):
        """Fold a host vector with unit weight/scale (the FFN/GDN/attn m -> xp step)."""
        dev = self.dev
        dev.write(self.h, src, "clEnqueueWriteSrc")
        lib, fold = dev.lib, dev.fold
        _set_arg(lib, fold, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 1, ctypes.c_void_p(int(self.res)))
        _set_arg(lib, fold, 2, ctypes.c_void_p(int(self.ones)))
        _set_arg(lib, fold, 3, ctypes.c_void_p(int(self.sign_buf[sign_width])))
        _set_arg(lib, fold, 4, ctypes.c_void_p(int(self.ones)))
        _set_arg(lib, fold, 5, ctypes.c_void_p(int(self.xn)))
        _set_arg(lib, fold, 6, ctypes.c_void_p(int(self.xp)))
        _set_arg(lib, fold, 7, ctypes.c_uint32(width))
        _set_arg(lib, fold, 8, ctypes.c_uint32(self.HB))
        _set_arg(lib, fold, 9, ctypes.c_uint32(0))
        _local_arg(lib, fold, 10, self.HB * 4)
        _launch(lib, dev.queue, fold, (width // self.HB) * FOLD_LANES, FOLD_LANES,
                self.report, "clEnqueueFoldOnly")
        dev.enqueues += 1

    def _norm_fold_fused(self, w_name, add_buf=None):
        """The resident norm+fold pair as one launch, with the residual add included.

        `norm_fold` owns one work-group: it performs the same compensated square sum
        and tree reduction as `rms_sum`, adds the pending block output to h in place
        (add == 2), then butterflies every Hadamard block from local memory with one
        barrier per stage.  One launch replaces two, and the blocks share the stage
        barriers instead of running one after another (their arithmetic is independent,
        so this changes no result).
        """
        dev = self.dev
        lib, k = dev.lib, dev.norm_fold
        D, HB = self.D, self.HB
        if D % HB:
            raise ValueError("kindi: width %d is not a multiple of the %d-wide Hadamard block"
                             % (D, HB))
        if HB & (HB - 1):
            raise ValueError("kindi: Hadamard block %d is not a power of two; the fold's "
                             "stage count and pair coverage are undefined" % HB)
        add = 2 if add_buf is not None else 0
        kname = b"norm_fold"
        obytes = D * 4          # every Hadamard block of the vector stays resident
        cache = self.__dict__.setdefault("_norm_kernels", {})
        k = cache.get(w_name)
        if k is None and getattr(dev, "norm_program", None) is not None:
            k = dev._kernel(dev.norm_program, kname)
            for slot, value in ((0, ctypes.c_void_p(int(self.h))),
                                (2, ctypes.c_void_p(int(self.norm_buf[w_name]))),
                                (3, ctypes.c_void_p(int(self.sign_buf[D]))),
                                (4, ctypes.c_void_p(int(self.xn))),
                                (5, ctypes.c_void_p(int(self.xp))),
                                (6, ctypes.c_uint32(D)), (7, ctypes.c_uint32(HB)),
                                (8, ctypes.c_uint32(add))):
                _set_arg(lib, k, slot, value)
            _local_arg(lib, k, 9, RMS_LANES * 4)
            _local_arg(lib, k, 10, RMS_LANES * 4)
            _local_arg(lib, k, 11, obytes)
            _local_arg(lib, k, 12, 4)
            cache[w_name] = k
        if k is None:
            # a fake device in the unit tests has no program to clone from
            k = dev.norm_fold
            for slot, value in ((0, ctypes.c_void_p(int(self.h))), (2, ctypes.c_void_p(int(self.norm_buf[w_name]))),
                                (3, ctypes.c_void_p(int(self.sign_buf[D]))), (4, ctypes.c_void_p(int(self.xn))),
                                (5, ctypes.c_void_p(int(self.xp))), (6, ctypes.c_uint32(D)),
                                (7, ctypes.c_uint32(HB)), (8, ctypes.c_uint32(add))):
                _set_arg(lib, k, slot, value)
            _local_arg(lib, k, 9, RMS_LANES * 4)
            _local_arg(lib, k, 10, RMS_LANES * 4)
            _local_arg(lib, k, 11, obytes)
            _local_arg(lib, k, 12, 4)
        _set_arg(lib, k, 1, ctypes.c_void_p(int(add_buf if add_buf is not None else self.h)))
        _launch(lib, dev.queue, k, RMS_LANES, RMS_LANES, self.report, "clEnqueueNormFold")
        dev.enqueues += 1

    def _norm_fold_resident(self, w_name, add_buf=None):
        """Resident norm+fold: accumulate the pending block output in h, then fold it.

        `rms_sum` adds `add_buf` into `h` in place (add == 2) and writes only the
        reciprocal RMS into `sig`; `fold_sign` then computes `(h * sig) * w` and
        writes `xn`/`xp`.  The default path uploads h before each layer; here the
        next layer reads the accumulated h without a host read or upload.
        """
        if self.use_fused:
            self._norm_fold_fused(w_name, add_buf)
            return
        dev = self.dev
        lib, rms, fold = dev.lib, dev.rms, dev.fold
        D, HB = self.D, self.HB
        _set_arg(lib, rms, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, rms, 1, ctypes.c_void_p(int(add_buf if add_buf is not None else self.h)))
        _set_arg(lib, rms, 2, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, rms, 3, ctypes.c_uint32(D))
        _set_arg(lib, rms, 4, ctypes.c_uint32(2 if add_buf is not None else 0))
        _local_arg(lib, rms, 5, RMS_LANES * 4)
        _local_arg(lib, rms, 6, RMS_LANES * 4)
        _launch(lib, dev.queue, rms, RMS_LANES, RMS_LANES, self.report, "clEnqueueRmsSum")
        dev.enqueues += 1
        _set_arg(lib, fold, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 1, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, fold, 2, ctypes.c_void_p(int(self.norm_buf[w_name])))
        _set_arg(lib, fold, 3, ctypes.c_void_p(int(self.sign_buf[D])))
        _set_arg(lib, fold, 4, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, fold, 5, ctypes.c_void_p(int(self.xn)))
        _set_arg(lib, fold, 6, ctypes.c_void_p(int(self.xp)))
        _set_arg(lib, fold, 7, ctypes.c_uint32(D))
        _set_arg(lib, fold, 8, ctypes.c_uint32(HB))
        _set_arg(lib, fold, 9, ctypes.c_uint32(0))
        _local_arg(lib, fold, 10, HB * 4)
        _launch(lib, dev.queue, fold, (D // HB) * FOLD_LANES, FOLD_LANES, self.report,
                "clEnqueueFoldSign")
        dev.enqueues += 1

    def _silu_fold_resident(self, width):
        """`silu(ybuf)*ybuf2` and its signed FWHT as one launch, writing xn/xp."""
        dev = self.dev
        lib, k = dev.lib, dev.silu_fold
        HB = self.HB
        if width % HB:
            raise ValueError("kindi: width %d is not a multiple of the %d-wide Hadamard block"
                             % (width, HB))
        cache = self.__dict__.setdefault("_silu_kernels", {})
        k = cache.get(width)
        if k is None and getattr(dev, "gates_program", None) is not None:
            k = dev.cached_kernel(dev.gates_program, "silu_fold", (
                ctypes.c_void_p(int(self.ybuf)), ctypes.c_void_p(int(self.ybuf2)),
                ctypes.c_void_p(int(self.sign_buf[width])), ctypes.c_void_p(int(self.xn)),
                ctypes.c_void_p(int(self.xp)), ctypes.c_uint32(HB)))
            _local_arg(lib, k, 6, HB * 4)
            cache[width] = k
        if k is None:
            k = dev.silu_fold
            for slot, value in ((0, ctypes.c_void_p(int(self.ybuf))), (1, ctypes.c_void_p(int(self.ybuf2))),
                                (2, ctypes.c_void_p(int(self.sign_buf[width]))), (3, ctypes.c_void_p(int(self.xn))),
                                (4, ctypes.c_void_p(int(self.xp))), (5, ctypes.c_uint32(HB))):
                _set_arg(lib, k, slot, value)
            _local_arg(lib, k, 6, HB * 4)
        _launch(lib, dev.queue, k, (width // HB) * FOLD_LANES, FOLD_LANES,
                self.report, "clEnqueueSiluFold")
        dev.enqueues += 1

    def _gdn_mix_fold_resident(self, zv, width):
        """`silu(zv[perm])*outn[perm]` and its signed FWHT as one launch."""
        dev = self.dev
        lib, k = dev.lib, dev.gdn_mix_fold
        HB = self.HB
        if width % HB:
            raise ValueError("kindi: width %d is not a multiple of the %d-wide Hadamard block"
                             % (width, HB))
        cache = self.__dict__.setdefault("_mix_kernels", {})
        k = cache.get(width)
        if k is None and getattr(dev, "gates_program", None) is not None:
            k = dev.cached_kernel(dev.gates_program, "gdn_mix_fold", (
                ctypes.c_void_p(int(self.outn)), ctypes.c_void_p(int(zv)),
                ctypes.c_void_p(int(self.sign_buf[width])), ctypes.c_void_p(int(self.xn)),
                ctypes.c_void_p(int(self.xp)), ctypes.c_uint32(self.NV),
                ctypes.c_uint32(self.HK), ctypes.c_uint32(self.NK), ctypes.c_uint32(HB)))
            _local_arg(lib, k, 9, HB * 4)
            cache[width] = k
        if k is None:
            k = dev.gdn_mix_fold
            for slot, value in ((0, ctypes.c_void_p(int(self.outn))), (1, ctypes.c_void_p(int(zv))),
                                (2, ctypes.c_void_p(int(self.sign_buf[width]))), (3, ctypes.c_void_p(int(self.xn))),
                                (4, ctypes.c_void_p(int(self.xp))), (5, ctypes.c_uint32(self.NV)),
                                (6, ctypes.c_uint32(self.HK)), (7, ctypes.c_uint32(self.NK)),
                                (8, ctypes.c_uint32(HB))):
                _set_arg(lib, k, slot, value)
            _local_arg(lib, k, 9, HB * 4)
        _launch(lib, dev.queue, k, (width // HB) * FOLD_LANES, FOLD_LANES,
                self.report, "clEnqueueGdnMixFold")
        dev.enqueues += 1

    def _fold_resident(self, src, width, sign_width):
        """Fold a device vector in `src` into xp, without a host upload or a host read."""
        dev = self.dev
        lib, fold = dev.lib, dev.fold
        key = (src, width, sign_width)
        cache = self.__dict__.setdefault("_fold_kernels", {})
        fold = cache.get(key)
        if fold is None and getattr(dev, "norm_program", None) is not None:
            fold = dev._kernel(dev.norm_program, b"fold_sign")
            for slot, value in ((0, ctypes.c_void_p(int(src))), (1, ctypes.c_void_p(int(src))),
                                (2, ctypes.c_void_p(int(self.ones))),
                                (3, ctypes.c_void_p(int(self.sign_buf[sign_width]))),
                                (4, ctypes.c_void_p(int(self.ones))),
                                (5, ctypes.c_void_p(int(self.xn))), (6, ctypes.c_void_p(int(self.xp))),
                                (7, ctypes.c_uint32(width)), (8, ctypes.c_uint32(self.HB)),
                                (9, ctypes.c_uint32(0))):
                _set_arg(lib, fold, slot, value)
            _local_arg(lib, fold, 10, self.HB * 4)
            cache[key] = fold
        if fold is None:
            fold = dev.fold
            for slot, value in ((0, ctypes.c_void_p(int(src))), (1, ctypes.c_void_p(int(src))),
                                (2, ctypes.c_void_p(int(self.ones))),
                                (3, ctypes.c_void_p(int(self.sign_buf[sign_width]))),
                                (4, ctypes.c_void_p(int(self.ones))),
                                (5, ctypes.c_void_p(int(self.xn))), (6, ctypes.c_void_p(int(self.xp))),
                                (7, ctypes.c_uint32(width)), (8, ctypes.c_uint32(self.HB)),
                                (9, ctypes.c_uint32(0))):
                _set_arg(lib, fold, slot, value)
            _local_arg(lib, fold, 10, self.HB * 4)
        _launch(lib, dev.queue, fold, (width // self.HB) * FOLD_LANES, FOLD_LANES,
                self.report, "clEnqueueFoldResident")
        dev.enqueues += 1

    def _residual_add(self, y, n):
        """h += y on the device; the next norm/fold reads h without a host round trip."""
        dev = self.dev
        lib = dev.lib
        _set_arg(lib, dev.residual_add, 0, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, dev.residual_add, 1, ctypes.c_void_p(int(y)))
        _set_arg(lib, dev.residual_add, 2, ctypes.c_uint32(n))
        _launch(lib, dev.queue, dev.residual_add, n, 1, self.report, "clEnqueueResidualAdd")
        dev.enqueues += 1

    def _gemv(self, name):
        """One ternary GEMV with the folded input in xp; returns the output row."""
        return self._gemv_multi([name])[0]

    @staticmethod
    def _parts(rows, cols):
        """Parts per GEMV, enough to fill the card without flooding the reduce.

        One part per phase was the measured best on `intel-ternary`'s 4,096-row probe, but at
        27B the phase split writes `parts * rows` floats per matrix: the untied 248,320-row
        head alone wrote 39.7 MB of partials every token, and the reduce measured 22.3 ms of
        the 119 ms step.  Aim for about two rows per work-item per part (8,192 four-row
        work-items): the large matrices keep enough parallelism at 1-7 parts, and only the
        narrow 1,024-row attention tensors still take a phase-per-part split.

        `KINDI_INTEL_PARTS=<n>` forces one value for a sweep; the default is adaptive.
        """
        phases = int(cols) // PHASE
        force = os.environ.get("KINDI_INTEL_PARTS")
        if force not in (None, ""):
            value = int(force)
            if value < 1:
                raise ValueError("KINDI_INTEL_PARTS must be at least 1")
            return max(1, min(phases, MAX_PARTS, value))
        # 28 parts measured best on the 27B after the GEMV groups and the launch argument
        # cache made submission cheaper (61.4 ms/token vs 64.7 at 32); narrow tensors still
        # cap below it.
        return max(1, min(phases, MAX_PARTS, 28))

    def _gemv_queue(self, name, out):
        """Queue one ternary GEMV into `out`, split over its 128-weight phases.

        Every GEMV here used the 2026-11-26 shape (one work-item per four rows, parts=1), which
        leaves the card with ~4.3K row walkers that each step through all 40 phases of a 32-slot
        stride themselves: on a 4096 x 5120 tensor that is 2.310 ms against 0.470 ms at one part
        per phase (`kindi intel-ternary --parts 1` vs `--parts 40` on the A770). The split writes
        one partial per (part, row) and `pack_gemv_reduce` sums the parts in order, so a decode
        step streams the pack near the pack benchmark's rate instead of a fifth of it. The row
        sum order differs from the serial walk (part-major instead of phase-major), which the
        token-exact comparison absorbs; parts=1 keeps the single partial and skips the reduce.
        """
        dev = self.dev
        lib = dev.lib
        entry = self.bc[name]
        rows, cols = int(entry["rows"]), int(entry["ne0"])
        parts = self._parts(rows, cols)
        codes, coff = self._codes_args(name)
        cached = getattr(dev, "gemv_program", None)
        if cached is not None:
            entry = self.__dict__.setdefault("_gemv_kernels", {}).get(name)
            if entry is None:
                kname = ("pack_gemv4" if parts == 1 else "pack_gemv4_wg")
                if self.trit_pack == 5:
                    kname = ("pack_gemv5" if parts == 1 else "pack_gemv5_wg")
                pub = max(1, min(8, 256 // parts))
                kernel = dev.cached_kernel(dev.gemv_program, kname, (
                    ctypes.c_void_p(int(codes)), ctypes.c_void_p(int(self.scales[name])),
                    ctypes.c_void_p(int(self.xp)), None, ctypes.c_uint32(rows),
                    ctypes.c_uint32(cols), ctypes.c_uint32(parts), ctypes.c_uint64(coff),
                    ctypes.c_uint64(0)))
                entry = (kernel, parts, pub)
                self._gemv_kernels[name] = entry
            kernel, parts, pub = entry
            _set_arg(lib, kernel, 3, ctypes.c_void_p(int(out)))
            if parts == 1:
                _launch_2d(lib, dev.queue, kernel, (rows + 3) // 4, parts, self.report,
                           "clEnqueueGemv")
            else:
                blocks = (rows + 3) // 4
                grid0 = (blocks + pub - 1) // pub * pub
                _launch_2d_local(lib, dev.queue, kernel, grid0, parts, pub, parts,
                                 self.report, "clEnqueueGemv")
            dev.enqueues += 1
            return rows
        if parts == 1:
            _set_gemv_args(lib, dev.gemv, int(codes), int(self.scales[name]), int(self.xp),
                           int(out), rows, cols, parts, coff, 0)
            _launch_2d(lib, dev.queue, dev.gemv, (rows + 3) // 4, parts, self.report,
                       "clEnqueueGemv")
            dev.enqueues += 1
            return rows
        # All parts for a row block share one work-group, so the phase sum finishes in the
        # same launch: `partial` and the 400 reduce enqueues are gone.  pub is the local
        # row-block count; WG_MAX_BLOCKS is 8, so keep it at or below 8 while reaching 256
        # threads for the 32/64-part shapes.
        pub = max(1, min(8, 256 // parts))
        blocks = (rows + 3) // 4
        grid0 = (blocks + pub - 1) // pub * pub
        _set_gemv_args(lib, dev.gemv_wg, int(codes), int(self.scales[name]), int(self.xp),
                       int(out), rows, cols, parts, coff, 0)
        _launch_2d_local(lib, dev.queue, dev.gemv_wg, grid0, parts, pub, parts, self.report,
                         "clEnqueueGemv")
        dev.enqueues += 1
        return rows

    def _gemv_launch(self, names):
        """Launch one ternary GEMV per name into ybuf/ybuf2/ybuf3; the caller reads later."""
        bufs = (self.ybuf, self.ybuf2, self.ybuf3)
        rows_list = [self._gemv_queue(name, bufs[i]) for i, name in enumerate(names)]
        return bufs, rows_list

    def _gemv_group(self, names, outs):
        """One launch for the two to four GEMVs that share an input vector.

        qkv+gate, q/k/v and gate+up are independent reads of the same folded input, so
        their row blocks are concatenated into one grid instead of paying a driver enqueue
        per matrix.  The four-row arithmetic and phase sum are the same as `_gemv_queue`,
        so the outputs stay bit-identical.
        """
        dev = self.dev
        lib = dev.lib
        if not (2 <= len(names) <= 4) or not getattr(dev, "gemv_program", None):
            bufs = tuple(outs)
            return bufs, [self._gemv_queue(name, outs[i]) for i, name in enumerate(names)]
        rows = [int(self.bc[name]["rows"]) for name in names]
        cols = [int(self.bc[name]["ne0"]) for name in names]
        parts = [self._parts(row, col) for row, col in zip(rows, cols)]
        if len(set(cols)) != 1 or len(set(parts)) != 1:
            bufs = tuple(outs)
            return bufs, [self._gemv_queue(name, outs[i]) for i, name in enumerate(names)]
        cols0, parts0 = cols[0], parts[0]
        blocks = [(row + 3) // 4 for row in rows]
        total = sum(blocks)
        key = (tuple(names), tuple(int(out) for out in outs), cols0, parts0)
        cache = self.__dict__.setdefault("_gemv_groups", {})
        kernel = cache.get(key)
        if kernel is None:
            first = names[0]
            codes0, coff0 = self._codes_args(first)
            scale0 = self.scales[first]
            args = []
            for i in range(4):
                if i < len(names):
                    codes, coff = self._codes_args(names[i])
                    args.extend((ctypes.c_void_p(int(codes)), ctypes.c_void_p(int(self.scales[names[i]])),
                                 ctypes.c_void_p(int(outs[i])), ctypes.c_uint32(rows[i]),
                                 ctypes.c_uint64(coff), ctypes.c_uint64(0)))
                else:
                    args.extend((ctypes.c_void_p(int(codes0)), ctypes.c_void_p(int(scale0)),
                                 ctypes.c_void_p(int(outs[0])), ctypes.c_uint32(0),
                                 ctypes.c_uint64(coff0), ctypes.c_uint64(0)))
            bounds = [blocks[0], blocks[0] + blocks[1], total, total]
            if len(names) >= 3:
                bounds[2] = blocks[0] + blocks[1] + blocks[2]
            args.extend((ctypes.c_uint32(len(names)), ctypes.c_uint32(cols0),
                         ctypes.c_uint32(parts0), ctypes.c_uint32(bounds[0]),
                         ctypes.c_uint32(bounds[1]), ctypes.c_uint32(bounds[2]),
                         ctypes.c_uint32(total), ctypes.c_void_p(int(self.xp))))
            name = "pack_gemv5_group" if self.trit_pack == 5 else "pack_gemv4_group"
            kernel = dev.cached_kernel(dev.gemv_program, name, tuple(args))
            if kernel is None:
                bufs = tuple(outs)
                return bufs, [self._gemv_queue(n, outs[i]) for i, n in enumerate(names)]
            cache[key] = kernel
        pub = max(1, min(8, 256 // parts0))
        grid0 = (total + pub - 1) // pub * pub
        _launch_2d_local(lib, dev.queue, kernel, grid0, parts0, pub, parts0,
                         self.report, "clEnqueueGemv")
        dev.enqueues += 1
        return tuple(outs), rows

    def _gemv_multi_xn(self, names):
        """The pre-gates group read: [xn | out0 | out1], copied on the device, read once.

        Only the KINDI_INTEL_GATES=0 fallback uses this; the device-gates path reads
        [cs | gb | gg | zv] instead, at the same read count."""
        dev = self.dev
        lib = dev.lib
        bufs, rows_list = self._gemv_launch(names)
        counts = (rows_list + [0, 0])[:2]
        _set_arg(lib, dev.concat, 0, ctypes.c_void_p(int(self.xn)))
        _set_arg(lib, dev.concat, 1, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.concat, 2, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.concat, 3, ctypes.c_void_p(int(self.ygroup)))
        _set_arg(lib, dev.concat, 4, ctypes.c_uint32(self.D))
        _set_arg(lib, dev.concat, 5, ctypes.c_uint32(counts[0]))
        _set_arg(lib, dev.concat, 6, ctypes.c_uint32(counts[1]))
        _launch(lib, dev.queue, dev.concat, max(counts + [self.D]), 1, self.report,
                "clEnqueueConcat")
        dev.enqueues += 1
        total = self.D + counts[0] + counts[1]
        raw = dev.read(self.ygroup, total, "clEnqueueReadY")
        self._xn_cache = raw[: self.D].copy()
        out, off = [], self.D
        for rows in rows_list:
            out.append(raw[off:off + rows].copy())
            off += rows
        return out

    def _gemv_multi(self, names):
        """Several independent GEMVs launched back to back, concatenated on the device, one read.

        The GEMVs of one phase (qkv+gate, q/k/v, FFN gate+up) share the folded input and do not
        depend on each other's output, so they queue before the host waits. Each blocking read
        is a ~0.5 ms queue drain, so a group is copied into one buffer and read once: 151 reads
        and 90 ms/step before this, ~55 reads after."""
        dev = self.dev
        lib = dev.lib
        bufs = (self.ybuf, self.ybuf2, self.ybuf3)
        rows_list = [self._gemv_queue(name, bufs[i]) for i, name in enumerate(names)]
        counts = (rows_list + [0, 0, 0])[:3]
        _set_arg(lib, dev.concat, 0, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.concat, 1, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.concat, 2, ctypes.c_void_p(int(bufs[2])))
        _set_arg(lib, dev.concat, 3, ctypes.c_void_p(int(self.ygroup)))
        _set_arg(lib, dev.concat, 4, ctypes.c_uint32(counts[0]))
        _set_arg(lib, dev.concat, 5, ctypes.c_uint32(counts[1]))
        _set_arg(lib, dev.concat, 6, ctypes.c_uint32(counts[2]))
        _launch(lib, dev.queue, dev.concat, max(counts), 1, self.report, "clEnqueueConcat")
        dev.enqueues += 1
        total = sum(rows_list)
        raw = dev.read(self.ygroup, total, "clEnqueueReadY")
        out, off = [], 0
        for rows in rows_list:
            out.append(raw[off:off + rows].copy())
            off += rows
        return out

    def _xn(self):
        return self.dev.read(self.xn, self.D, "clEnqueueReadXn")[: self.D]

    # -- host layer math, mirroring kcpu.c --
    def _gdn(self, il, h, pos):
        D, NV, NK, HK, CC = self.D, self.NV, self.NK, self.HK, self.CC
        p = "blk.%d." % il
        self._norm_fold(h, p + "attn_norm.weight")
        # `use_gates`/`use_delta` are fixed for a pack, so exactly one branch below fills these;
        # binding them first makes the one-branch-only assignment explicit (Pylint E0606) and
        # keeps their element type an array rather than None for the type checkers.
        empty = np.zeros(0, dtype=np.float32)
        cs = gb = gg = zv = outn = empty
        if self.use_gates and self.use_delta:
            outn_d, zv = self._gdn_delta(il, p, CC, NV, NK, HK)
            outn = outn_d.reshape(NV, HK)
        elif self.use_gates:
            cs, gb, gg, zv = self._gdn_gates(il, p, CC, NV)
        else:
            qkv, zv = self._gemv_multi_xn([p + "attn_qkv.weight", p + "attn_gate.weight"])
            xn = self._xn_cache
            beta_w = self._f32(p + "ssm_beta.weight").reshape(NV, D)
            alpha_w = self._f32(p + "ssm_alpha.weight").reshape(NV, D)
            gb = _sigm(beta_w @ xn)
            a = alpha_w @ xn + self._f32(p + "ssm_dt.bias")
            gg = np.where(a > 20.0, a, np.log1p(np.exp(np.minimum(a, 20.0)))).astype(np.float32) \
                * self._f32(p + "ssm_a")
            conv_w = self._f32(p + "ssm_conv1d.weight").reshape(CC, 4)
            cv = self.conv[il]
            nwent = qkv[:CC]
            o = cv[:CC] * conv_w[:, 0] + cv[CC:2 * CC] * conv_w[:, 1] \
                + cv[2 * CC:] * conv_w[:, 2] + nwent * conv_w[:, 3]
            cv[:CC] = cv[CC:2 * CC].copy()
            cv[CC:2 * CC] = cv[2 * CC:].copy()
            cv[2 * CC:] = nwent
            cs = _silu(o.astype(np.float32))
        if not (self.use_gates and self.use_delta):
            qk = _l2norm_rows(cs, NK, HK).reshape(2 * NK, HK)
            v = cs[2 * NK * HK:].reshape(NV, HK)
            outn, _ = _delta_rule_numpy(qk, v, gb, gg, self.M[il],
                                        self._f32(p + "ssm_norm.weight"))
        rep = NV // NK
        if rep > 1:
            grp = np.arange(NV * HK) // HK
            hd = np.arange(NV * HK) % HK
            src_idx = hd + HK * (grp // rep + NK * (grp % rep))
        else:
            src_idx = np.arange(NV * HK)
        m = (_silu(zv[src_idx]) * outn.reshape(-1)[src_idx]).astype(np.float32)
        self._fold_only(m, NV * HK, NV * HK)
        y = self._gemv(p + "ssm_out.weight")
        return h, y

    def _gdn_resident(self, il):
        """GDN layer with h and the layer intermediates resident on the card.

        The norm+fold reads h, the gates/delta kernels keep their state and output on the
        device, `gdn_mix` applies the host expression `silu(zv[perm]) * outn[perm]`, the fold
        consumes that device vector, and the ssm_out GEMV becomes the pending residual for the
        next norm.  No blocking read and no host upload occurs inside the layer.
        """
        NV, NK, HK, CC = self.NV, self.NK, self.HK, self.CC
        p = "blk.%d." % il
        self._norm_fold_resident(p + "attn_norm.weight", self._pending)
        self._pending = None
        bufs, _gate_rows = self._gdn_delta_launch(il, p, CC, NV, NK, HK)
        if self.use_fused:
            self._gdn_mix_fold_resident(bufs[1], NV * HK)
        else:
            dev, lib = self.dev, self.dev.lib
            _set_arg(lib, dev.gdn_mix, 0, ctypes.c_void_p(int(self.outn)))
            _set_arg(lib, dev.gdn_mix, 1, ctypes.c_void_p(int(bufs[1])))
            _set_arg(lib, dev.gdn_mix, 2, ctypes.c_void_p(int(self.res)))
            _set_arg(lib, dev.gdn_mix, 3, ctypes.c_uint32(NV))
            _set_arg(lib, dev.gdn_mix, 4, ctypes.c_uint32(HK))
            _set_arg(lib, dev.gdn_mix, 5, ctypes.c_uint32(NK))
            _launch(lib, dev.queue, dev.gdn_mix, NV * HK, 1, self.report, "clEnqueueGdnMix")
            dev.enqueues += 1
            self._fold_resident(self.res, NV * HK, NV * HK)
        self._gemv_queue(p + "ssm_out.weight", self.ybuf)
        self._pending = self.ybuf

    def _gdn_device(self, il, p, CC, NV):
        # K5 + K6 launches, no reads: ssm_gates reads the folded input xn (resident since
        # _norm_fold) and the uploaded gate weights; conv1d_silu reads the qkv GEMV output
        # and the per-layer device conv state, which it rotates in place. Returns the GEMV
        # buffers and the gate row count; the caller adds its own group read.
        dev, lib = self.dev, self.dev.lib
        bufs, rows_list = self._gemv_group([p + "attn_qkv.weight", p + "attn_gate.weight"],
                                          [self.ybuf, self.ybuf2])
        g = self.gate[il]
        fused_cache = self.__dict__.setdefault("_gates_conv_kernels", {})
        fused = fused_cache.get(il)
        if fused is None and getattr(dev, "gates_conv", None) is not None:
            fused = dev.cached_kernel(dev.gates_program, "ssm_gates_conv", (
                ctypes.c_void_p(int(self.xn)), ctypes.c_void_p(int(g["w"])),
                ctypes.c_void_p(int(g["dt"])), ctypes.c_void_p(int(g["a"])),
                ctypes.c_void_p(int(self.gb)), ctypes.c_void_p(int(self.gg)),
                ctypes.c_void_p(int(bufs[0])), ctypes.c_void_p(int(g["cw"])),
                ctypes.c_void_p(int(self.conv_state)), ctypes.c_void_p(int(self.cs)),
                ctypes.c_uint32(self.D), ctypes.c_uint32(NV), ctypes.c_uint32(CC),
                ctypes.c_uint32(il * 3 * CC)))
            fused_cache[il] = fused
        if fused is not None:
            _launch(lib, dev.queue, fused, NV * 256 + CC, 256, self.report,
                    "clEnqueueSsmGatesConv")
            dev.enqueues += 1
            return bufs, rows_list[1]
        cache = self.__dict__.setdefault("_gate_kernels", {})
        gates = cache.get(il)
        if gates is None and getattr(dev, "gates_program", None) is not None:
            gates = dev.cached_kernel(dev.gates_program, "ssm_gates", (
                ctypes.c_void_p(int(self.xn)), ctypes.c_void_p(int(g["w"])),
                ctypes.c_void_p(int(g["dt"])), ctypes.c_void_p(int(g["a"])),
                ctypes.c_void_p(int(self.gb)), ctypes.c_void_p(int(self.gg)),
                ctypes.c_uint32(self.D), ctypes.c_uint32(NV)))
            cache[il] = gates
        if gates is None:
            gates = dev.gates
            for slot, value in ((0, ctypes.c_void_p(int(self.xn))), (1, ctypes.c_void_p(int(g["w"]))),
                                (2, ctypes.c_void_p(int(g["dt"]))), (3, ctypes.c_void_p(int(g["a"]))),
                                (4, ctypes.c_void_p(int(self.gb))), (5, ctypes.c_void_p(int(self.gg))),
                                (6, ctypes.c_uint32(self.D)), (7, ctypes.c_uint32(NV))):
                _set_arg(lib, gates, slot, value)
        _launch(lib, dev.queue, gates, NV * 256, 256, self.report, "clEnqueueSsmGates")
        dev.enqueues += 1
        convs = self.__dict__.setdefault("_conv_kernels", {})
        conv = convs.get(il)
        if conv is None and getattr(dev, "gates_program", None) is not None:
            conv = dev.cached_kernel(dev.gates_program, "conv1d_silu", (
                ctypes.c_void_p(int(bufs[0])), ctypes.c_void_p(int(g["cw"])),
                ctypes.c_void_p(int(self.conv_state)), ctypes.c_void_p(int(self.cs)),
                ctypes.c_uint32(CC), ctypes.c_uint32(il * 3 * CC)))
            convs[il] = conv
        if conv is None:
            conv = dev.conv1d
            for slot, value in ((0, ctypes.c_void_p(int(bufs[0]))), (1, ctypes.c_void_p(int(g["cw"]))),
                                (2, ctypes.c_void_p(int(self.conv_state))), (3, ctypes.c_void_p(int(self.cs))),
                                (4, ctypes.c_uint32(CC)), (5, ctypes.c_uint32(il * 3 * CC))):
                _set_arg(lib, conv, slot, value)
        _launch(lib, dev.queue, conv, CC, 1, self.report, "clEnqueueConv1dSilu")
        dev.enqueues += 1
        return bufs, rows_list[1]

    def _gdn_gates(self, il, p, CC, NV):
        # K5 + K6 on the device, one group read as [cs|gb|gg|zv]: the same read count as
        # the old [xn|qkv|gate] read, fewer bytes.
        dev, lib = self.dev, self.dev.lib
        bufs, gate_rows = self._gdn_device(il, p, CC, NV)
        total = CC + 2 * NV + gate_rows
        _set_arg(lib, dev.concat4, 0, ctypes.c_void_p(int(self.cs)))
        _set_arg(lib, dev.concat4, 1, ctypes.c_void_p(int(self.gb)))
        _set_arg(lib, dev.concat4, 2, ctypes.c_void_p(int(self.gg)))
        _set_arg(lib, dev.concat4, 3, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.concat4, 4, ctypes.c_void_p(int(self.ggroup)))
        _set_arg(lib, dev.concat4, 5, ctypes.c_uint32(CC))
        _set_arg(lib, dev.concat4, 6, ctypes.c_uint32(NV))
        _set_arg(lib, dev.concat4, 7, ctypes.c_uint32(NV))
        _set_arg(lib, dev.concat4, 8, ctypes.c_uint32(gate_rows))
        _launch(lib, dev.queue, dev.concat4, total, 1, self.report, "clEnqueueConcatGates")
        dev.enqueues += 1
        raw = dev.read(self.ggroup, total, "clEnqueueReadGates")
        return (raw[:CC].copy(), raw[CC:CC + NV].copy(),
                raw[CC + NV:CC + 2 * NV].copy(), raw[CC + 2 * NV:].copy())

    def _gdn_delta_launch(self, il, p, CC, NV, NK, HK):
        """Launch K7 and leave its output in device buffers; no host read.

        Returns the qkv/gate GEMV buffers and the gate row count.  `_gdn_delta` uses the same
        launch sequence and then performs the group read the default host path needs; the
        resident path feeds `outn` and `bufs[1]` straight into `gdn_mix`.
        """
        dev, lib = self.dev, self.dev.lib
        bufs, gate_rows = self._gdn_device(il, p, CC, NV)
        fused_l2 = getattr(dev, "delta_l2", None) is not None
        if not fused_l2:
            l2s = self.__dict__.setdefault("_l2_kernels", {})
            l2 = l2s.get(il)
            if l2 is None and getattr(dev, "gates_program", None) is not None:
                l2 = dev.cached_kernel(dev.gates_program, "l2norm_heads", (
                    ctypes.c_void_p(int(self.cs)), ctypes.c_uint32(NK), ctypes.c_uint32(HK)))
                l2s[il] = l2
            if l2 is None:
                l2 = dev.l2norm
                _set_arg(lib, l2, 0, ctypes.c_void_p(int(self.cs)))
                _set_arg(lib, l2, 1, ctypes.c_uint32(NK))
                _set_arg(lib, l2, 2, ctypes.c_uint32(HK))
            _launch(lib, dev.queue, l2, 2 * NK, 1, self.report, "clEnqueueL2Norm")
            dev.enqueues += 1
        deltas = self.__dict__.setdefault("_delta_kernels", {})
        delta = deltas.get(il)
        if delta is None and getattr(dev, "gates_program", None) is not None:
            delta = dev.cached_kernel(dev.gates_program,
                                      "gdn_delta_l2" if fused_l2 else "gdn_delta", (
                ctypes.c_void_p(int(self.cs)), ctypes.c_uint32(0),
                ctypes.c_void_p(int(self.cs)), ctypes.c_uint32(2 * NK * HK),
                ctypes.c_void_p(int(self.gb)), ctypes.c_void_p(int(self.gg)),
                ctypes.c_void_p(int(self.Mdev)), ctypes.c_uint32(il * NV * HK * HK),
                ctypes.c_void_p(int(self.gate[il]["nw"])), ctypes.c_void_p(int(self.outn)),
                ctypes.c_uint32(NK), ctypes.c_uint32(NV), ctypes.c_uint32(HK)))
            deltas[il] = delta
        if delta is None:
            if fused_l2:
                # The fused kernel could not be created; run the split L2 pass the fused
                # kernel replaced, then the plain delta, so the q/k rows are never left
                # unnormalized.  This is the same fallback the non-fused path uses.
                l2s = self.__dict__.setdefault("_l2_kernels", {})
                l2 = l2s.get(il)
                if l2 is None and getattr(dev, "gates_program", None) is not None:
                    l2 = dev.cached_kernel(dev.gates_program, "l2norm_heads", (
                        ctypes.c_void_p(int(self.cs)), ctypes.c_uint32(NK),
                        ctypes.c_uint32(HK)))
                    l2s[il] = l2
                if l2 is None:
                    l2 = dev.l2norm
                    _set_arg(lib, l2, 0, ctypes.c_void_p(int(self.cs)))
                    _set_arg(lib, l2, 1, ctypes.c_uint32(NK))
                    _set_arg(lib, l2, 2, ctypes.c_uint32(HK))
                _launch(lib, dev.queue, l2, 2 * NK, 1, self.report, "clEnqueueL2Norm")
                dev.enqueues += 1
            delta = dev.delta
            for slot, value in ((0, ctypes.c_void_p(int(self.cs))), (1, ctypes.c_uint32(0)),
                                (2, ctypes.c_void_p(int(self.cs))), (3, ctypes.c_uint32(2 * NK * HK)),
                                (4, ctypes.c_void_p(int(self.gb))), (5, ctypes.c_void_p(int(self.gg))),
                                (6, ctypes.c_void_p(int(self.Mdev))), (7, ctypes.c_uint32(il * NV * HK * HK)),
                                (8, ctypes.c_void_p(int(self.gate[il]["nw"]))),
                                (9, ctypes.c_void_p(int(self.outn))), (10, ctypes.c_uint32(NK)),
                                (11, ctypes.c_uint32(NV)), (12, ctypes.c_uint32(HK))):
                _set_arg(lib, delta, slot, value)
        _launch_2d_local(lib, dev.queue, delta, NV, HK, 1, HK, self.report,
                         "clEnqueueGdnDelta")
        dev.enqueues += 1
        return bufs, gate_rows

    def _gdn_delta(self, il, p, CC, NV, NK, HK):
        # K7 on the device, then the group read the host path needs: [outn|zv].
        dev, lib = self.dev, self.dev.lib
        bufs, gate_rows = self._gdn_delta_launch(il, p, CC, NV, NK, HK)
        on, zn = NV * HK, gate_rows
        _set_arg(lib, dev.concat4, 0, ctypes.c_void_p(int(self.outn)))
        _set_arg(lib, dev.concat4, 1, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.concat4, 2, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, dev.concat4, 3, ctypes.c_void_p(int(self.sig)))
        _set_arg(lib, dev.concat4, 4, ctypes.c_void_p(int(self.ggroup)))
        _set_arg(lib, dev.concat4, 5, ctypes.c_uint32(on))
        _set_arg(lib, dev.concat4, 6, ctypes.c_uint32(zn))
        _set_arg(lib, dev.concat4, 7, ctypes.c_uint32(0))
        _set_arg(lib, dev.concat4, 8, ctypes.c_uint32(0))
        _launch(lib, dev.queue, dev.concat4, on + zn, 1, self.report, "clEnqueueConcatDelta")
        dev.enqueues += 1
        raw = dev.read(self.ggroup, on + zn, "clEnqueueReadDelta")
        return raw[:on].copy(), raw[on:].copy()

    def _device_kv(self):
        """The two device K/V buffers, refusing a device-attention call without them.

        They exist only on the opt-in device-attention path; the default host path
        does not allocate them (128 MiB at 27B/2K, 1.5 GiB at 24K).
        """
        if self.Kdev is None or self.Vdev is None:
            raise RuntimeError("device attention buffers are not allocated; "
                               "set KINDI_INTEL_ATTN=1 before constructing the step")
        return self.Kdev, self.Vdev

    def read_kv_mirror(self, n):
        """Copy positions ``[0:n)`` of the device f16 K/V cache into ``Kc``/``Vc``.

        The device layout is ``[attention_layer, ctx, NKV, HD]`` in one buffer,
        so a prefix cannot be read with an offset; the whole cache is read and
        only the used prefix is copied into the host arrays.  The server calls
        this lazily at checkpoints/openings, not per token.
        """
        if self.Kdev is None or self.Vdev is None:
            return
        n = max(0, min(int(n), int(self.ctx)))
        if n == 0:
            return
        layers = len(self.attn_layers)
        cells = layers * self.ctx * self.NKV * self.HD
        shape = (layers, self.ctx, self.NKV, self.HD)
        for name, buf, dsts in (("K", self.Kdev, self.Kc), ("V", self.Vdev, self.Vc)):
            raw = self.dev.read_bytes(buf, cells * 2, "clEnqueueRead%sMirror" % name)
            values = np.frombuffer(raw, dtype=np.uint16)[:cells].reshape(shape).view(np.float16)
            for ai, il in enumerate(self.attn_layers):
                np.copyto(dsts[il][:n], values[ai, :n])

    def write_kv_mirror(self):
        """Upload ``Kc``/``Vc`` back to the device f16 cache after a restore.

        The whole interleaved cache is written because the device layout cannot
        address one layer's prefix; this runs only on a saved-opening/turn
        restore, not in the decode loop.
        """
        if self.Kdev is None or self.Vdev is None:
            return
        layers = len(self.attn_layers)
        shape = (layers, self.ctx, self.NKV, self.HD)
        for name, buf, srcs in (("K", self.Kdev, self.Kc), ("V", self.Vdev, self.Vc)):
            values = np.empty(shape, dtype=np.uint16)
            for ai, il in enumerate(self.attn_layers):
                values[ai] = np.ascontiguousarray(srcs[il]).view(np.uint16)
            # Blocking: `values` is local and must outlive the copy; the server
            # only does this on a restore, not in the decode loop.
            self.dev.write_bytes(buf, values, "clEnqueueWrite%sMirror" % name, blocking=True)

    def _attn_device(self, il, p, pos, NH, NKV, HD, rh, G, bufs, h):
        """ARC-1 on the device: head prep (K9) then decode (K10), no host read until o.

        The GEMV outputs stay resident in ybuf/ybuf2/ybuf3; qk_norm_rope norms them, rotates
        them and appends f16 K/V at [pos], attn_decode writes the gated head outputs straight
        into the device h, and the fold + o GEMV run as usual. Returns (h, y) like `_attn`:
        the residual stream is untouched by attention, so the host h passes through."""
        dev, lib = self.dev, self.dev.lib
        Kdev, Vdev = self._device_kv()
        ai = self.attn_layers.index(il)
        moff = ai * self.ctx * self.NKV * self.HD
        qnw, knw = self.qnwk[il]
        _set_arg(lib, dev.qkrope, 0, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.qkrope, 1, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.qkrope, 2, ctypes.c_void_p(int(bufs[2])))
        _set_arg(lib, dev.qkrope, 3, ctypes.c_void_p(int(qnw)))
        _set_arg(lib, dev.qkrope, 4, ctypes.c_void_p(int(knw)))
        _set_arg(lib, dev.qkrope, 5, ctypes.c_void_p(int(self.qr)))
        _set_arg(lib, dev.qkrope, 6, ctypes.c_void_p(int(self.kro)))
        _set_arg(lib, dev.qkrope, 7, ctypes.c_void_p(int(Kdev)))
        _set_arg(lib, dev.qkrope, 8, ctypes.c_void_p(int(Vdev)))
        _set_arg(lib, dev.qkrope, 9, ctypes.c_void_p(int(self.cosall)))
        _set_arg(lib, dev.qkrope, 10, ctypes.c_void_p(int(self.sinall)))
        _set_arg(lib, dev.qkrope, 11, ctypes.c_uint32(moff))
        _set_arg(lib, dev.qkrope, 12, ctypes.c_uint32(pos))
        _set_arg(lib, dev.qkrope, 13, ctypes.c_uint32(NH))
        _set_arg(lib, dev.qkrope, 14, ctypes.c_uint32(NKV))
        _set_arg(lib, dev.qkrope, 15, ctypes.c_uint32(HD))
        _set_arg(lib, dev.qkrope, 16, ctypes.c_uint32(rh))
        _launch(lib, dev.queue, dev.qkrope, NH + NKV, 1, self.report, "clEnqueueQkNormRope")
        dev.enqueues += 1
        _set_arg(lib, dev.attndec, 0, ctypes.c_void_p(int(self.qr)))
        _set_arg(lib, dev.attndec, 1, ctypes.c_void_p(int(Kdev)))
        _set_arg(lib, dev.attndec, 2, ctypes.c_void_p(int(Vdev)))
        _set_arg(lib, dev.attndec, 3, ctypes.c_uint32(moff))
        _set_arg(lib, dev.attndec, 4, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.attndec, 5, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, dev.attndec, 6, ctypes.c_uint32(NH))
        _set_arg(lib, dev.attndec, 7, ctypes.c_uint32(G))
        _set_arg(lib, dev.attndec, 8, ctypes.c_uint32(NKV))
        _set_arg(lib, dev.attndec, 9, ctypes.c_uint32(HD))
        _set_arg(lib, dev.attndec, 10, ctypes.c_uint32(pos + 1))
        _launch(lib, dev.queue, dev.attndec, NH, 1, self.report, "clEnqueueAttnDecode")
        dev.enqueues += 1
        self._fold_in_place(NH * HD)
        y = self._gemv(p + "attn_output.weight")
        return h, y

    def _attn_fused(self, il, p, pos, NH, NKV, HD, rh, G, bufs, h):
        """ARC-1f on the device: K9 head prep + K10 decode in one launch, no qr/kro traffic.

        One work-group of NH items: each item norms + RoPE-rotates its own q row into a
        private array, the first item of each GQA group appends that group's f16 K/V at
        [pos], a barrier makes the appends visible, then the same softmax + gated V as
        `_attn_device` runs from the f16 cache. Returns (h, y) like `_attn`: the residual
        stream is untouched by attention, so the host h passes through."""
        dev, lib = self.dev, self.dev.lib
        Kdev, Vdev = self._device_kv()
        ai = self.attn_layers.index(il)
        moff = ai * self.ctx * self.NKV * self.HD
        qnw, knw = self.qnwk[il]
        _set_arg(lib, dev.attnfused, 0, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.attnfused, 1, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.attnfused, 2, ctypes.c_void_p(int(bufs[2])))
        _set_arg(lib, dev.attnfused, 3, ctypes.c_void_p(int(qnw)))
        _set_arg(lib, dev.attnfused, 4, ctypes.c_void_p(int(knw)))
        _set_arg(lib, dev.attnfused, 5, ctypes.c_void_p(int(Kdev)))
        _set_arg(lib, dev.attnfused, 6, ctypes.c_void_p(int(Vdev)))
        _set_arg(lib, dev.attnfused, 7, ctypes.c_void_p(int(self.cosall)))
        _set_arg(lib, dev.attnfused, 8, ctypes.c_void_p(int(self.sinall)))
        _set_arg(lib, dev.attnfused, 9, ctypes.c_uint32(moff))
        _set_arg(lib, dev.attnfused, 10, ctypes.c_uint32(pos))
        _set_arg(lib, dev.attnfused, 11, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, dev.attnfused, 12, ctypes.c_uint32(NH))
        _set_arg(lib, dev.attnfused, 13, ctypes.c_uint32(NKV))
        _set_arg(lib, dev.attnfused, 14, ctypes.c_uint32(G))
        _set_arg(lib, dev.attnfused, 15, ctypes.c_uint32(HD))
        _set_arg(lib, dev.attnfused, 16, ctypes.c_uint32(rh))
        _set_arg(lib, dev.attnfused, 17, ctypes.c_uint32(pos + 1))
        _launch(lib, dev.queue, dev.attnfused, NH, NH, self.report, "clEnqueueAttnFused")
        dev.enqueues += 1
        self._fold_in_place(NH * HD)
        y = self._gemv(p + "attn_output.weight")
        return h, y

    def _attn_device_resident(self, il, p, pos, NH, NKV, HD, rh, G, bufs):
        """Split K9/K10 attention writing to `res`, with no host round trip."""
        dev, lib = self.dev, self.dev.lib
        Kdev, Vdev = self._device_kv()
        ai = self.attn_layers.index(il)
        moff = ai * self.ctx * self.NKV * self.HD
        qnw, knw = self.qnwk[il]
        qk_wg = getattr(dev, "qkrope_wg", None) is not None
        qk_name = "qk_norm_rope_wg" if qk_wg else "qk_norm_rope"
        qks = self.__dict__.setdefault("_qk_kernels", {})
        qk = qks.get(il)
        if qk is None and getattr(dev, "gates_program", None) is not None:
            qk = dev.cached_kernel(dev.gates_program, qk_name, (
                ctypes.c_void_p(int(bufs[0])), ctypes.c_void_p(int(bufs[1])),
                ctypes.c_void_p(int(bufs[2])), ctypes.c_void_p(int(qnw)),
                ctypes.c_void_p(int(knw)), ctypes.c_void_p(int(self.qr)),
                ctypes.c_void_p(int(self.kro)), ctypes.c_void_p(int(Kdev)),
                ctypes.c_void_p(int(Vdev)), ctypes.c_void_p(int(self.cosall)),
                ctypes.c_void_p(int(self.sinall)), ctypes.c_uint32(moff), None,
                ctypes.c_uint32(NH), ctypes.c_uint32(NKV), ctypes.c_uint32(HD),
                ctypes.c_uint32(rh)))
            qks[il] = qk
        if qk is None:
            qk_wg = False
            qk = dev.qkrope
            for slot, value in ((0, ctypes.c_void_p(int(bufs[0]))), (1, ctypes.c_void_p(int(bufs[1]))),
                                (2, ctypes.c_void_p(int(bufs[2]))), (3, ctypes.c_void_p(int(qnw))),
                                (4, ctypes.c_void_p(int(knw))), (5, ctypes.c_void_p(int(self.qr))),
                                (6, ctypes.c_void_p(int(self.kro))), (7, ctypes.c_void_p(int(Kdev))),
                                (8, ctypes.c_void_p(int(Vdev))), (9, ctypes.c_void_p(int(self.cosall))),
                                (10, ctypes.c_void_p(int(self.sinall))), (11, ctypes.c_uint32(moff)),
                                (13, ctypes.c_uint32(NH)), (14, ctypes.c_uint32(NKV)),
                                (15, ctypes.c_uint32(HD)), (16, ctypes.c_uint32(rh))):
                _set_arg(lib, qk, slot, value)
        _set_arg(lib, qk, 12, ctypes.c_uint32(pos))
        if qk_wg:
            _launch(lib, dev.queue, qk, (NH + NKV) * HD, HD, self.report, "clEnqueueQkNormRope")
        else:
            _launch(lib, dev.queue, qk, NH + NKV, 1, self.report, "clEnqueueQkNormRope")
        dev.enqueues += 1
        ads = self.__dict__.setdefault("_attn_kernels", {})
        fast = (getattr(dev, "attndec_wg", None) is not None and pos + 1 <= ATTN_WG_MAX
                and HD <= 256)
        aname = "attn_decode_wg" if fast else "attn_decode"
        attn = ads.get((il, fast))
        if attn is None and getattr(dev, "gates_program", None) is not None:
            attn = dev.cached_kernel(dev.gates_program, aname, (
                ctypes.c_void_p(int(self.qr)), ctypes.c_void_p(int(Kdev)),
                ctypes.c_void_p(int(Vdev)), ctypes.c_uint32(moff),
                ctypes.c_void_p(int(bufs[0])), ctypes.c_void_p(int(self.res)),
                ctypes.c_uint32(NH), ctypes.c_uint32(G), ctypes.c_uint32(NKV),
                ctypes.c_uint32(HD), None))
            if attn is not None:
                ads[(il, fast)] = attn
        if attn is None:
            fast = False
            attn = dev.attndec
            for slot, value in ((0, ctypes.c_void_p(int(self.qr))), (1, ctypes.c_void_p(int(Kdev))),
                                (2, ctypes.c_void_p(int(Vdev))), (3, ctypes.c_uint32(moff)),
                                (4, ctypes.c_void_p(int(bufs[0]))), (5, ctypes.c_void_p(int(self.res))),
                                (6, ctypes.c_uint32(NH)), (7, ctypes.c_uint32(G)),
                                (8, ctypes.c_uint32(NKV)), (9, ctypes.c_uint32(HD))):
                _set_arg(lib, attn, slot, value)
        _set_arg(lib, attn, 10, ctypes.c_uint32(pos + 1))
        _launch(lib, dev.queue, attn, NH * 256 if fast else NH, 256 if fast else 1,
                self.report, "clEnqueueAttnDecode")
        dev.enqueues += 1

    def _attn_fused_resident(self, il, p, pos, NH, NKV, HD, rh, G, bufs):
        """Fused K9+K10 attention writing to `res`, with no host round trip."""
        dev, lib = self.dev, self.dev.lib
        Kdev, Vdev = self._device_kv()
        ai = self.attn_layers.index(il)
        moff = ai * self.ctx * self.NKV * self.HD
        qnw, knw = self.qnwk[il]
        _set_arg(lib, dev.attnfused, 0, ctypes.c_void_p(int(bufs[0])))
        _set_arg(lib, dev.attnfused, 1, ctypes.c_void_p(int(bufs[1])))
        _set_arg(lib, dev.attnfused, 2, ctypes.c_void_p(int(bufs[2])))
        _set_arg(lib, dev.attnfused, 3, ctypes.c_void_p(int(qnw)))
        _set_arg(lib, dev.attnfused, 4, ctypes.c_void_p(int(knw)))
        _set_arg(lib, dev.attnfused, 5, ctypes.c_void_p(int(Kdev)))
        _set_arg(lib, dev.attnfused, 6, ctypes.c_void_p(int(Vdev)))
        _set_arg(lib, dev.attnfused, 7, ctypes.c_void_p(int(self.cosall)))
        _set_arg(lib, dev.attnfused, 8, ctypes.c_void_p(int(self.sinall)))
        _set_arg(lib, dev.attnfused, 9, ctypes.c_uint32(moff))
        _set_arg(lib, dev.attnfused, 10, ctypes.c_uint32(pos))
        _set_arg(lib, dev.attnfused, 11, ctypes.c_void_p(int(self.res)))
        _set_arg(lib, dev.attnfused, 12, ctypes.c_uint32(NH))
        _set_arg(lib, dev.attnfused, 13, ctypes.c_uint32(NKV))
        _set_arg(lib, dev.attnfused, 14, ctypes.c_uint32(G))
        _set_arg(lib, dev.attnfused, 15, ctypes.c_uint32(HD))
        _set_arg(lib, dev.attnfused, 16, ctypes.c_uint32(rh))
        _set_arg(lib, dev.attnfused, 17, ctypes.c_uint32(pos + 1))
        _launch(lib, dev.queue, dev.attnfused, NH, NH, self.report, "clEnqueueAttnFused")
        dev.enqueues += 1

    def _attn_resident(self, il, pos):
        NH, NKV, HD, rh = self.NH, self.NKV, self.HD, self.rh
        G = NH // NKV
        p = "blk.%d." % il
        self._norm_fold_resident(p + "attn_norm.weight", self._pending)
        self._pending = None
        bufs, _ = self._gemv_group([p + "attn_q.weight", p + "attn_k.weight",
                                    p + "attn_v.weight"],
                                   [self.ybuf, self.ybuf2, self.ybuf3])
        if self.use_attn_fused:
            self._attn_fused_resident(il, p, pos, NH, NKV, HD, rh, G, bufs)
        else:
            self._attn_device_resident(il, p, pos, NH, NKV, HD, rh, G, bufs)
        self._fold_resident(self.res, NH * HD, NH * HD)
        self._gemv_queue(p + "attn_output.weight", self.ybuf)
        self._pending = self.ybuf

    def _attn(self, il, h, pos):
        NH, NKV, HD, rh = self.NH, self.NKV, self.HD, self.rh
        G = NH // NKV
        p = "blk.%d." % il
        self._norm_fold(h, p + "attn_norm.weight")
        if self.use_attn:
            bufs, _ = self._gemv_group([p + "attn_q.weight", p + "attn_k.weight",
                                        p + "attn_v.weight"],
                                       [self.ybuf, self.ybuf2, self.ybuf3])
            if self.use_attn_fused:
                return self._attn_fused(il, p, pos, NH, NKV, HD, rh, G, bufs, h)
            return self._attn_device(il, p, pos, NH, NKV, HD, rh, G, bufs, h)
        qn, kr, vv = self._gemv_multi([p + "attn_q.weight", p + "attn_k.weight",
                                      p + "attn_v.weight"])
        cs_, sn_ = self.cos[pos], self.sin[pos]
        qr = np.empty((NH, HD), dtype=np.float32)
        kro = np.empty((NKV, HD), dtype=np.float32)
        for r in range(NH + NKV):
            if r < NH:
                tmp = _rms_rows(qn[r * 2 * HD:r * 2 * HD + HD], self._f32(p + "attn_q_norm.weight"), HD)
                dst = qr[r]
            else:
                tmp = _rms_rows(kr[(r - NH) * HD:(r - NH + 1) * HD], self._f32(p + "attn_k_norm.weight"), HD)
                dst = kro[r - NH]
            a_, b_ = tmp[:rh], tmp[rh:2 * rh]
            dst[:rh] = a_ * cs_ - b_ * sn_
            dst[rh:2 * rh] = a_ * sn_ + b_ * cs_
            dst[2 * rh:] = tmp[2 * rh:]
            if r >= NH:
                kv = r - NH
                if self.kv == "q8_0":
                    q8, d8 = q8_0_encode(dst)
                    self.Kc[il][pos, kv], self.Ks[il][pos, kv] = q8, d8
                    q8, d8 = q8_0_encode(vv[kv * HD:(kv + 1) * HD])
                    self.Vc[il][pos, kv], self.Vs[il][pos, kv] = q8, d8
                elif self.kv == "k8v4":
                    q8, d8 = q8_0_encode(dst)
                    self.Kc[il][pos, kv], self.Ks[il][pos, kv] = q8, d8
                    q4, d4 = q4_encode(vv[kv * HD:(kv + 1) * HD])
                    self.Vc[il][pos, kv], self.Vs[il][pos, kv] = q4, d4
                else:
                    self.Kc[il][pos, kv] = dst.astype(np.float16)
                    self.Vc[il][pos, kv] = vv[kv * HD:(kv + 1) * HD].astype(np.float16)
        n = pos + 1
        att = np.empty((NH, HD), dtype=np.float32)
        for kv in range(NKV):
            if self.kv == "q8_0":
                K = q8_0_decode(self.Kc[il][:n, kv], self.Ks[il][:n, kv])
                V = q8_0_decode(self.Vc[il][:n, kv], self.Vs[il][:n, kv])
            elif self.kv == "k8v4":
                K = q8_0_decode(self.Kc[il][:n, kv], self.Ks[il][:n, kv])
                V = q4_decode(self.Vc[il][:n, kv], self.Vs[il][:n, kv])
            else:
                K = self.Kc[il][:n, kv].astype(np.float32)
                V = self.Vc[il][:n, kv].astype(np.float32)
            for hh in range(kv * G, (kv + 1) * G):
                q = qr[hh]
                sc = np.sum(K * q[None, :], axis=1).astype(np.float32) * np.float32(0.0625)
                mx = np.max(sc)
                ex = np.exp(sc - mx)
                pr = (ex / np.sum(ex)).astype(np.float32)
                acc = np.sum(V * pr[:, None], axis=0).astype(np.float32)
                att[hh] = acc * _sigm(qn[hh * 2 * HD + HD:hh * 2 * HD + 2 * HD])
        self._fold_only(att.reshape(-1), NH * HD, NH * HD)
        y = self._gemv(p + "attn_output.weight")
        return h, y

    def _ffn(self, il, h):
        """norm/fold -> gate+up GEMVs -> silu(gate)*up folded -> down GEMV, one read at the end.

        The silu*up and the FWHT fold both run on the device (K4 ewise): gate and up never come
        back to the host, and the m vector is never written either."""
        p = "blk.%d." % il
        dev = self.dev
        lib = dev.lib
        self._norm_fold(h, p + "post_attention_norm.weight")
        self._gemv_group([p + "ffn_gate.weight", p + "ffn_up.weight"],
                         [self.ybuf, self.ybuf2])
        NFF = self.NFF
        _set_arg(lib, dev.silu_mul, 0, ctypes.c_void_p(int(self.ybuf)))
        _set_arg(lib, dev.silu_mul, 1, ctypes.c_void_p(int(self.ybuf2)))
        _set_arg(lib, dev.silu_mul, 2, ctypes.c_void_p(int(self.h)))
        _set_arg(lib, dev.silu_mul, 3, ctypes.c_uint32(NFF))
        _launch(lib, dev.queue, dev.silu_mul, NFF, 1, self.report, "clEnqueueSiluMul")
        dev.enqueues += 1
        self._fold_in_place(NFF)
        rows = self._gemv_queue(p + "ffn_down.weight", self.ybuf)
        return dev.read(self.ybuf, rows, "clEnqueueReadY")[:rows]

    def _ffn_resident(self, il):
        """FFN with silu(gate)*up and the down residual kept on the card."""
        p = "blk.%d." % il
        dev, lib = self.dev, self.dev.lib
        self._norm_fold_resident(p + "post_attention_norm.weight", self._pending)
        self._pending = None
        self._gemv_group([p + "ffn_gate.weight", p + "ffn_up.weight"],
                         [self.ybuf, self.ybuf2])
        NFF = self.NFF
        if self.use_fused:
            self._silu_fold_resident(NFF)
        else:
            _set_arg(lib, dev.silu_mul, 0, ctypes.c_void_p(int(self.ybuf)))
            _set_arg(lib, dev.silu_mul, 1, ctypes.c_void_p(int(self.ybuf2)))
            _set_arg(lib, dev.silu_mul, 2, ctypes.c_void_p(int(self.res)))
            _set_arg(lib, dev.silu_mul, 3, ctypes.c_uint32(NFF))
            _launch(lib, dev.queue, dev.silu_mul, NFF, 1, self.report, "clEnqueueSiluMul")
            dev.enqueues += 1
            self._fold_resident(self.res, NFF, NFF)
        self._gemv_queue(p + "ffn_down.weight", self.ybuf)
        self._pending = self.ybuf

    def _step_resident(self, tok, pos, head=True):
        """One token with h resident on the device; only the final head leaves it."""
        h = self._embed(tok)
        self.dev.write(self.h, h, "clEnqueueWriteH")
        self._pending = None
        for il in range(self.NL):
            if il in self.attn_layers:
                self._attn_resident(il, pos)
            else:
                self._gdn_resident(il)
            self._ffn_resident(il)
        if not head:
            # The caller only warms the state in this mode; apply the final pending
            # block output so the returned residual matches the default path.
            if self._pending is not None:
                self._residual_add(self._pending, self.D)
                self._pending = None
            return self.dev.read(self.h, self.D, "clEnqueueReadH")[:self.D]
        self._norm_fold_resident("output_norm.weight", self._pending)
        self._pending = None
        if self.use_argmax:
            bufs, _ = self._gemv_launch([self.head])
            return self._argmax_device(bufs[0], self.vocab)
        logits = self._gemv(self.head)
        return int(np.argmax(logits)), logits

    def _embed(self, tok):
        """kc embed(): h = sD * FWHT_blocks(row), the sign applied after the transform."""
        row = self._embed_row(tok).astype(np.float32)
        o = row.reshape(-1, self.HB).copy()
        for i in range(o.shape[0]):
            b = o[i]
            h_ = 1
            while h_ < self.HB:
                v = b.reshape(-1, 2 * h_)
                a = v[:, :h_].copy()
                c = v[:, h_:].copy()
                v[:, :h_] = (a + c).astype(np.float32)
                v[:, h_:] = (a - c).astype(np.float32)
                h_ <<= 1
            b *= np.float32(1.0 / np.sqrt(self.HB))
            o[i] = b
        return (o.reshape(-1) * self.signs[self.D]).astype(np.float32)

    def step(self, tok, pos, head=True):
        """One decode token: returns (greedy token, logits) or just the residual after the stack."""
        if not 0 <= int(pos) < self.ctx:
            # the K/V cache is indexed by pos: an out-of-range position would write past it
            raise ValueError("kindi: position %d is outside the context (0..%d)" % (pos, self.ctx - 1))
        if self.use_resident:
            return self._step_resident(tok, pos, head=head)
        h = self._embed(tok)
        for il in range(self.NL):
            if il in self.attn_layers:
                _, y = self._attn(il, h, pos)
            else:
                _, y = self._gdn(il, h, pos)
            h = (h + y).astype(np.float32)
            y = self._ffn(il, h)
            h = (h + y).astype(np.float32)
        if not head:
            return h
        self._norm_fold(h, "output_norm.weight")
        if self.use_argmax:
            bufs, _ = self._gemv_launch([self.head])
            return self._argmax_device(bufs[0], self.vocab)
        logits = self._gemv(self.head)
        return int(np.argmax(logits)), logits

    def _mtp_eng(self):
        """The output-projection stub the blk.64 head needs: the pack's own head GEMV.

        ``x`` arrives already folded -- ``mtp_cpu.Head._logits`` folds it on the host, the
        same way the twin does -- so it goes straight into the GEMV's input buffer and
        through the same ternary kernel the trunk's own argmax uses, read back to the host.
        No new kernel, and the trunk greedy path is untouched (the head only reads the
        residual this returns). Each call costs one full head GEMV plus one full
        readback (the [lo:hi] slice happens on the host), so this stub is measurement
        only: a future verify loop would want a row-sliced or batched projection
        instead of paying O(vocab) traffic per draft row."""
        step = self

        class _Eng(object):
            head_name = step.head
            man = step.manifest      # source_sha256 the upstream head's base_sha256 is checked against
            ylog_n = step.vocab
            head_off = 0

            def gemv_rows(self, name, rows, x):
                lo, hi = int(rows[0]), int(rows[1])
                step.dev.write(step.xp, np.ascontiguousarray(x, dtype=np.float32),
                               "clEnqueueWriteXp")
                return step._gemv(name)[lo:hi].copy()

        return _Eng()

    def _embed_row(self, tok):
        """One token-embedding row in the pack's own code layout."""
        decode = row5 if self.trit_pack == 5 else _row
        return decode(self.bcodes, self.dpm16, self.bc["token_embd.weight"], int(tok))

    def _mtp_embed(self, tok):
        """The raw PTQ1_0 embedding row, unfolded: what blk.64's Q4_0 matrices were trained on."""
        return self._embed_row(tok).astype(np.float32)

    def mtp_draft(self, toks, pos, k=1, head=None):
        """Draft up to k tokens with the blk.64 head after the trunk's own residual.

        ``toks`` are the committed tokens with ``toks[-1]`` at ``pos`` (so ``pos`` must be
        ``len(toks) - 1``); the trunk step runs headless and the head reads its residual plus
        the raw embedding row, exactly the row convention the head was trained on.  Returns
        the draft list.  With no head, the pack dir's ``mtp_blk64.npz`` sidecar loads (built
        by ``tools/mtp_arc_extract.py``); the trunk's greedy output never changes -- the head
        only reads."""
        from . import intel_mtp
        toks = [int(t) for t in toks]
        pos, k = int(pos), int(k)
        if k < 1 or len(toks) < 2:
            return []
        if pos != len(toks) - 1:
            raise ValueError("kindi: mtp_draft needs pos == len(toks) - 1 (got %d for %d toks)"
                             % (pos, len(toks)))
        if head is None:
            # One head per draft length is kept for the instance: building it parses the npz, checks
            # its sha256 and dequantizes every Q4_0 matrix (~700 MB of I/O), which must not repeat per
            # draft round.  The cache is keyed by the sidecar's stat, not by k alone: the file can be
            # regenerated in place (`tools/mtp_arc_extract.py`), and a stale head would keep drafting
            # from the old blk.64 for the life of the process.  One stat per round is microseconds; the
            # stamp is path + mtime_ns + size, which changes on any rewrite the tool performs.
            heads = self.__dict__.setdefault("_mtp_heads", {})
            stamps = self.__dict__.setdefault("_mtp_head_stamp", {})
            sidecar = os.path.join(self.pack_dir, intel_mtp.SIDECAR)
            try:
                st = os.stat(sidecar)
            except OSError:
                raise ValueError(
                    "kindi: no MTP head sidecar at %s "
                    "(run tools/mtp_arc_extract.py --gguf <mtp.gguf> --pack %s)"
                    % (sidecar, self.pack_dir)) from None
            stamp = (sidecar, st.st_mtime_ns, st.st_size)
            head = heads.get(k) if stamps.get(k) == stamp else None
            if head is None:
                head = intel_mtp.Head(sidecar, self._mtp_eng(), self._mtp_embed,
                                      self.signs[self.D], self.HB, k=k)
                heads[k] = head
                stamps[k] = stamp
        h = self.step(toks[-1], pos, head=False)
        return head.draft(toks, h, k)

    def _argmax_device(self, logits_buf, n):
        """K11 on the device: reduce the resident head row to its argmax, read back 8 bytes.

        Returns (token, None): the full logits row never comes back, so oracle dlogit
        comparison is skipped on this path and token identity is the gate."""
        dev, lib = self.dev, self.dev.lib
        argmax = self.__dict__.get("_argmax_kernel")
        if argmax is None and getattr(dev, "gates_program", None) is not None:
            argmax = dev.cached_kernel(dev.gates_program, "argmax_row", (
                ctypes.c_void_p(int(logits_buf)), ctypes.c_uint32(n),
                ctypes.c_void_p(int(self.tokbuf))))
            self._argmax_kernel = argmax
        if argmax is None:
            argmax = dev.argmax
            _set_arg(lib, argmax, 0, ctypes.c_void_p(int(logits_buf)))
            _set_arg(lib, argmax, 1, ctypes.c_uint32(n))
            _set_arg(lib, argmax, 2, ctypes.c_void_p(int(self.tokbuf)))
        _launch(lib, dev.queue, argmax, 256, 256, self.report, "clEnqueueArgmax")
        dev.enqueues += 1
        raw = _read_back(lib, dev.queue, int(self.tokbuf), 2, self.report,
                         "clEnqueueReadTok")
        # Counted like every other queue op (cf. `Device.read`): the 8-byte token read is
        # still a blocking drain.
        dev.enqueues += 1
        return int(np.frombuffer(raw, dtype=np.uint32)[0]), None

    def profile_finish(self):
        """Drain the queue, then total the events recorded by the queue profile mode."""
        self.finish()
        events = self.report.pop("profile_events", [])
        for key, event in events:
            _profile_event(self.dev.lib, self.report, key, event,
                           force_wait=True)

    def finish(self):
        _finish(self.dev.lib, self.dev.queue, self.report, "clFinish")

    def close(self):
        """Drain the queue, then free the device's buffers, kernels, programs, queue and context."""
        try:
            self.finish()
        finally:
            self.dev.release()


def run_step(pack_dir, prefix_ids, nsteps, loader=None, opener=None, device=0, device_name=None,
             ctx=2048):
    """Verify the Arc decode step against the CPU engine, teacher-forced, and time it."""
    if prefix_ids is None:
        prefix_ids = (128, 2562, 2027, 31823)
    report = {"returncodes": {}, "warnings": [], "ok": False,
              "pack": {"dir": pack_dir}, "loader": {"available": True}, "steps": [],
              "platforms": [], "prefix": list(prefix_ids), "nsteps": nsteps}
    runner = None
    try:
        runner = ArcStep(pack_dir, loader=loader, opener=opener, device=device,
                         device_name=device_name, ctx=ctx)
        report.update(runner.report)
        report["device"] = runner.report["device"]
        dev = runner.dev
        # Oracle: the CPU engine, fed the same prefix.
        from . import cpu
        eng = cpu.Engine(pack_dir, ctx=ctx, threads=2, log=None)
        for pos, tok in enumerate(prefix_ids[:-1]):
            eng.feed(tok, pos)
        toks: list[int] = list(prefix_ids)
        pos = len(prefix_ids) - 1
        # Warm the Arc state on the prefix (layers only, like the CPU's feed).
        for p0, tok in enumerate(prefix_ids[:-1]):
            runner.step(tok, p0, head=False)
        dev.enqueues = 0
        for _ in range(nsteps):
            tok = toks[-1]
            ref_tok = eng.step(tok, pos)
            ref_logits = np.array(eng.logits, dtype=np.float32)
            t0 = time.perf_counter()
            got_tok, got_logits = runner.step(tok, pos)
            dt = (time.perf_counter() - t0) * 1e3
            toks.append(ref_tok)
            # The K11 device-argmax path returns no logits (the row never comes back),
            # so dlogit comparison is skipped there and token identity is the gate.
            if got_logits is None:
                max_abs, max_rel = None, None
            else:
                diff = np.abs(got_logits - ref_logits)
                rel = diff / (np.abs(ref_logits) + 1e-6)
                max_abs, max_rel = float(diff.max()), float(rel.max())
            report["steps"].append({"pos": pos, "tok": tok, "ref_tok": ref_tok, "got_tok": got_tok,
                                     "match": bool(ref_tok == got_tok),
                                     "max_abs_diff": max_abs,
                                     "max_rel_diff": max_rel,
                                     "ms": round(dt, 3), "enqueues": dev.enqueues})
            dev.enqueues = 0
            pos += 1
        if hasattr(eng, "close"):  # main-line Engine releases its workers; this branch predates close()
            eng.close()
        report["ok"] = all(s["match"] for s in report["steps"])
        total_s = sum(s["ms"] for s in report["steps"]) / 1000.0
        report["decode_tok_s"] = round(len(report["steps"]) / total_s, 2) if total_s > 0 else None
        report["enqueues_per_step"] = round(sum(s["enqueues"] for s in report["steps"]) / len(report["steps"]), 1)
    except Exception as exc:                       # noqa: BLE001 - report the failure with the trace
        report["error"] = repr(exc)
        import traceback
        report["traceback"] = traceback.format_exc()
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
    return report


def load_tokenizer(pack_dir):
    """The pack's own vocabulary and merges, so a run decodes text without the CPU engine."""
    from .tokenizer import Tok
    with open(os.path.join(pack_dir, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    return Tok(vocab, os.path.join(pack_dir, "merges.txt"))


def _stop_ids(tok):
    return {i for s, i in tok.sid.items() if s in ("<|im_end|>", "<|endoftext|>")}


def run_generate(pack_dir, prompt_ids, ntokens, loader=None, opener=None, device=0,
                 device_name=None, ctx=2048, tok=None):
    """Greedy decode on the Arc: prefill the prompt, then emit ntokens tokens.

    No CPU engine is constructed, so this runs packs whose weights do not fit in RAM (the 27B).  The
    step it repeats in a loop is the one `run_step` verifies teacher-forced against `cpu.Engine`."""
    report = {"returncodes": {}, "warnings": [], "ok": False, "pack": {"dir": pack_dir},
              "prefix": list(prompt_ids), "ntokens": int(ntokens), "tokens": [],
              "steps": [], "platforms": [], "device": None}
    runner = None
    try:
        runner = ArcStep(pack_dir, loader=loader, opener=opener, device=device,
                         device_name=device_name, ctx=ctx)
        report.update(runner.report)
        report["device"] = runner.report["device"]
        dev = runner.dev
        stop = _stop_ids(tok) if tok is not None else set()
        started = time.perf_counter()
        pos = 0
        for t in prompt_ids[:-1]:
            runner.step(int(t), pos, head=False)
            pos += 1
        dev.enqueues = 0
        cur = int(prompt_ids[-1])
        for _ in range(int(ntokens)):
            t0 = time.perf_counter()
            got, _logits = runner.step(cur, pos)
            dt = (time.perf_counter() - t0) * 1e3
            report["steps"].append({"pos": pos, "tok": cur, "got_tok": got,
                                    "ms": round(dt, 3), "enqueues": dev.enqueues})
            if len(report["steps"]) == 1:
                report["ttft_s"] = round(time.perf_counter() - started, 3)
            report["tokens"].append(got)
            dev.enqueues = 0
            pos += 1
            cur = got
            if got in stop:
                report["stopped_on"] = got
                break
        report["text"] = tok.decode(report["tokens"]) if tok is not None else None
        report["ok"] = bool(report["tokens"])
        if report["steps"]:
            n = len(report["steps"])
            total_s = sum(x["ms"] for x in report["steps"]) / 1000.0
            report["decode_tok_s"] = round(n / total_s, 2) if total_s > 0 else None
            report["enqueues_per_step"] = round(sum(x["enqueues"] for x in report["steps"]) / n, 1)
    except Exception as exc:                       # noqa: BLE001 - report the failure with the trace
        report["error"] = repr(exc)
        import traceback
        report["traceback"] = traceback.format_exc()
    finally:
        if runner is not None:
            # Queue-profile events are valid only while the device is open: total them before
            # close() releases it. A profiling failure must not hide the run itself.
            if report.get("profile_mode") == "queue":
                try:
                    runner.profile_finish()
                except Exception:
                    pass
            try:
                runner.close()
            except Exception:
                pass
    return report


def render_generate(report):
    lines = ["Arc generation: greedy decode on the device (no CPU engine, so packs larger than RAM "
             "can run)"]
    pack = report["pack"]
    lines.append("  pack: %s" % pack.get("dir"))
    if report.get("device"):
        device = report["device"]
        lines.append("  device: %s; %s CU(s), %s MiB" % (
            device.get("name"), device.get("compute_units"), device.get("global_mem_mib")))
    if report.get("error"):
        lines.append("  error: %s" % report["error"])
        return "\n".join(lines)
    lines.append("  prompt tokens: %d -> %s" % (len(report["prefix"]), report["prefix"][:12]))
    rate = report.get("decode_tok_s")
    if rate is None and report.get("ms_per_step"):
        rate = round(1000.0 / report["ms_per_step"], 2)
    ttft = report.get("ttft_s")
    lines.append("  %d tokens at %.2f tokens/s, %.1f enqueues/step%s" % (
        len(report["tokens"]), rate or 0.0, report["enqueues_per_step"],
        "" if ttft is None else "; TTFT %.3f s" % ttft))
    lines.append("  output tokens: %s" % report["tokens"])
    text = report.get("text") or ""
    lines.append("  text: %s" % ascii(text))
    return "\n".join(lines)


def render(report):
    lines = ["Arc decode step (K3 wiring): device folds + GEMVs + gates/conv, host delta/attention; "
             "compared against the CPU engine, teacher-forced"]
    pack = report["pack"]
    lines.append("  pack: %s" % pack.get("dir"))
    if report.get("device"):
        device = report["device"]
        lines.append("  device: %s; %s CU(s), %s MiB" % (
            device.get("name"), device.get("compute_units"), device.get("global_mem_mib")))
    if report.get("error"):
        lines.append("  error: %s" % report["error"])
        return "\n".join(lines)
    for s in report["steps"]:
        head = "  pos %d: tok %d -> ref %d / arc %d%s" % (
            s["pos"], s["tok"], s["ref_tok"], s["got_tok"], "" if s["match"] else "  MISMATCH")
        if s["max_abs_diff"] is None:
            # None means the device-argmax (K11) path returned no logits row to compare, which is
            # its normal mode. Printing "nan" here read like a NaN in the logits, so the line says
            # what actually happened; the JSON keeps null, where a number is expected only when
            # the comparison ran.
            lines.append(head + "  max|dlogit| skipped (argmax: no logits row)  %.2f tokens/s, %d enqueues"
                         % (1000.0 / s["ms"] if s["ms"] else 0.0, s["enqueues"]))
        else:
            lines.append(head + "  max|dlogit| %.4g (%.3g rel)  %.2f tokens/s, %d enqueues"
                         % (s["max_abs_diff"], s["max_rel_diff"],
                            1000.0 / s["ms"] if s["ms"] else 0.0, s["enqueues"]))
    rate = report.get("decode_tok_s")
    if rate is None and report.get("ms_per_step"):
        rate = round(1000.0 / report["ms_per_step"], 2)
    lines.append("  verdict: %s; %.2f tokens/s, %.1f enqueues/step" % (
        "token-exact" if report["ok"] else "DIVERGED", rate or 0.0,
        report["enqueues_per_step"]))
    return "\n".join(lines)


def dumps(report):
    return json.dumps(report, indent=2, sort_keys=True) + "\n"
