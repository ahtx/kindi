"""The routed experts of Qwen3.8-Flash-Next (qwen4exp) on the host CPUs: qx_cpu.c on the thread pool of moe_cpu.c,
optionally with the expert reads of xstore.c. Built on first use with gcc into KINDI_CPU_CACHE (default
~/.cache/kindi).

Settings:
  KINDI_QX_CPUS      the pool's cores (default: one per physical core, kindi.cores); one thread per core, the calling thread becomes thread 0
  KINDI_QX_XS_GB     > 0: stream the experts through xstore.c with a RAM cache of that many GB (direct I/O from the
                     model file); default 0: read them in place from the mapped file (the page cache)
  KINDI_XS_THREADS   xstore I/O threads (default 8 here), KINDI_XS_CHUNK bytes per read (default 1 MB)

The kernels give the same bits for a token whatever the batch, the threads and the expert source; see qx_cpu.c."""
import ctypes
import hashlib
import os
import sys
import subprocess

import numpy as np

from .gguf import GGUF

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ("moe_cpu.c", "xstore.c", "qx_cpu.c", "moeaccel.c", "fncpu.c")
COMPAT = ("avx2_compat.h", "sse_compat.h")
_lib = None
_pool = None


def lib():
    global _lib
    if _lib is None:
        from kindi import cpu_isa
        isa = cpu_isa.tier()
        files = [f for f in SOURCES if not (isa == "sse" and f == "fncpu.c")]       # fncpu.c (KINDI_FN_FCPU) needs AVX
        srcs = [open(os.path.join(HERE, f), encoding="utf-8").read() for f in files]
        grids = open(os.path.join(HERE, "nbq_grids.h"), encoding="utf-8").read()
        cache = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
        os.makedirs(cache, exist_ok=True)
        hdr = open(os.path.join(HERE, "moeaccel.h"), encoding="utf-8").read()
        compat = "".join(open(os.path.join(HERE, h), encoding="utf-8").read() for h in COMPAT if os.path.exists(os.path.join(HERE, h)))
        tag = hashlib.sha1(("qx1" + grids + hdr + compat + "".join(srcs) + " ".join(cpu_isa.cc_flags(isa))).encode()).hexdigest()[:12]
        so = os.path.join(cache, "qx_cpu_%s%s.so" % (tag, cpu_isa.cache_tag(isa)))
        if not os.path.exists(so):
            objs = []
            for name, src in zip(files, srcs):
                c = os.path.join(cache, "%s_%s.c" % (name[:-2], tag))
                with open(c, "w", encoding="utf-8", newline="") as f:
                    f.write(src)
                subprocess.check_call(["gcc", "-O3"] + cpu_isa.cc_flags(isa) + ["-pthread", "-fPIC", "-ffp-contract=off",
                                       "-I", HERE, "-c", "-o", c + ".o", c])
                objs.append(c + ".o")
            subprocess.check_call(["gcc", "-shared", "-pthread", "-o", so + ".tmp"] + objs + ["-lm", "-ldl"])
            os.replace(so + ".tmp", so)
            for o in objs:
                os.remove(o)
                os.remove(o[:-2])
        L = ctypes.CDLL(so)
        L.isa = isa
        if isa != "avx2":                    # the fused multiply-add is emulated: KINDI_CPUX_FASTFMA=1 (fast mode) takes mul + add
            ctypes.c_int.in_dll(L, "kx_fast_fma").value = int(os.environ.get("KINDI_CPUX_FASTFMA", "0") == "1")
        V, I, Fl, D, Lo = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_double, ctypes.c_long
        L.moe_pool_init.argtypes = [V, I, I, Fl]
        L.moe_pool_init.restype = I
        L.moe_pool_stop.restype = None
        L.qx_map.argtypes = [ctypes.c_char_p, ctypes.POINTER(Lo)]
        L.qx_map.restype = V
        L.qx_add_layer.argtypes = [I, I, I, I, I, V, V, V]
        L.qx_add_layer.restype = I
        L.qx_layer_set_xs.argtypes = [I, I]
        L.qx_forward.argtypes = [I, I, V, I, V, V, V]
        L.qx_forward.restype = I
        L.qx_forward_parts.argtypes = [I, I, V, I, V, V, V]
        L.qx_forward_parts.restype = I
        L.qx_expf.argtypes = [Fl]
        L.qx_expf.restype = Fl
        L.qx_dequant.argtypes = [I, V, Lo, V]
        L.qx_dequant.restype = I
        L.qx_quant.argtypes = [V, I, V, V]
        L.qx_row_dot.argtypes = [I, V, I, I, V, V, V]
        L.qx_row_dot_ref.argtypes = [I, V, I, V, V]
        L.qx_row_dot_ref.restype = Fl
        L.qx_quant256.argtypes = [V, I, V, V]
        L.qx_row_dot256.argtypes = [I, V, I, I, V, V, V]
        L.qx_row_dot256_ref.argtypes = [I, V, I, V, V]
        L.qx_row_dot256_ref.restype = Fl
        L.qx_transcode.argtypes = [I, V, Lo, V]
        L.qx_transcode.restype = I
        L.moe_pool_set_spin.argtypes = [ctypes.c_long]
        L.moe_pool_prof.argtypes = [V, V]
        L.moe_pool_prof.restype = I
        L.qx_ma_ctx_new.argtypes = [I, I, I, V, V]
        L.qx_ma_ctx_new.restype = V
        L.qx_ma_fn_ptr.restype = V
        L.qx_ma_ctx_set_note.argtypes = [V, V]
        # KINDI_QX_VDEC: the code decodes (qx_cpu.c qx_vdec; bit 0 vector Q2_0, bit 1 gathered i-quant grids)
        # KINDI_QX_DN: the down input's activation block, 32 or 64 (item G; the card reads the same variable)
        ctypes.c_int.in_dll(L, "qx_dn").value = int(os.environ.get("KINDI_QX_DN", "32"))
        # KINDI_QXG_FACT_CPU (set by the card model for Qwen4-35B-A3B): K-quant experts on float activations
        ctypes.c_int.in_dll(L, "qx_fact").value = int(os.environ.get("KINDI_QXG_FACT_CPU", "0") == "1")
        if os.environ.get("KINDI_QX_ONE"):            # 0: no one-vector kernels (qx_one, A/B)
            ctypes.c_int.in_dll(L, "qx_one").value = int(os.environ["KINDI_QX_ONE"])
        if os.environ.get("KINDI_QX_DIRECT_PARTS") == "1":
            ctypes.c_int.in_dll(L, "qx_direct_parts").value = 1
        if os.environ.get("KINDI_QX_FUSE_GATE_QUANT") == "1":
            ctypes.c_int.in_dll(L, "qx_fuse_gate_quant").value = 1
        pipeline = os.environ.get("KINDI_QX_VERIFY_EXPERT_PIPELINE", "auto")
        if os.environ.get("KINDI_QXG_TIMELINE") != "1":
            ctypes.c_int.in_dll(L, "qx_verify_expert_pipeline").value = {"1": 1, "auto": -1}.get(pipeline, 0)
        if os.environ.get("KINDI_QX_VDEC"):
            ctypes.c_int.in_dll(L, "qx_vdec").value = int(os.environ["KINDI_QX_VDEC"])
        if hasattr(L, "fc_repack"):                  # not in the SSE tier (fncpu.c needs AVX)
            L.fc_repack.argtypes = [I, V, I, I, I]
            L.fc_repack.restype = V
            L.fc_bytes.argtypes = [V]
            L.fc_bytes.restype = ctypes.c_size_t
            L.fc_set_layer.argtypes = [I, V, V, V]
            L.fc_forward_parts.argtypes = [I, I, V, I, V, V, V]
            L.fc_forward_parts.restype = I
            L.fc_fits.argtypes = [I, I]
            L.fc_fits.restype = I
            L.fc_stats.argtypes = [V]
        L.qx_ma_ctx_set_fetch.argtypes = [V, V, I]
        L.qx_ma_ctx_set_tail.argtypes = [V, I, I]
        L.qx_ma_ctx_dropped.argtypes = [V]
        L.qx_ma_ctx_dropped.restype = ctypes.c_longlong
        L.qx_ma_ctx_stats.argtypes = [V, V]
        L.ma_box_layout.argtypes = [I, I, Lo, Lo, I, V]
        L.ma_box_serve_pass.argtypes = [V, I, I, I, Lo, Lo, I, ctypes.c_uint, V, V, D]
        L.ma_box_serve_pass.restype = I
        L.ma_timeline.argtypes = [V, I]
        L.ma_timeline.restype = None
        L.qx_phases.argtypes = [V, I]
        L.qx_phases.restype = None
        L.qx_read_bw.argtypes = [I, I]
        L.qx_read_bw.restype = ctypes.c_double
        L.qx_row_bytes.argtypes = [I, I]
        L.qx_row_bytes.restype = Lo
        L.qx_stats.argtypes = [V, ctypes.POINTER(D)]
        L.xs_add_file.argtypes = [V, Lo, ctypes.c_char_p]
        L.xs_add_file.restype = I
        L.xs_add_layer.argtypes = [I, V, V, V, Lo, Lo]
        L.xs_add_layer.restype = I
        L.xs_start.argtypes = [D, I, Lo]
        L.xs_start.restype = I
        L.xs_print_stats.argtypes = [ctypes.c_char_p]
        # 4A: decode-pick counts, the next-layer read-ahead, the store's placement calls
        L.qx_layer_set_next.argtypes = [I, V, I, I]
        L.qx_layer_picks.argtypes = [I, V, I]
        L.qx_observe.argtypes = [I, I, V, I, V]
        L.qx_observe.restype = I
        L.qx_pf_stats.argtypes = [V]
        L.xs_mark_oncard.argtypes = [I, I]
        L.xs_seed.argtypes = [I, I, Fl]
        L.xs_pin.argtypes = [I, I]
        L.xs_pin.restype = I
        L.xs_prefetch.argtypes = [I, I, V]
        L.xs_prefetch.restype = I
        L.xs_resident.argtypes = [I, I]
        L.xs_resident.restype = I
        L.xs_stats.argtypes = [V, V]
        L.xs_pf_counts.argtypes = [V]
        ctypes.c_int.in_dll(L, "qx_pf_on").value = int(os.environ.get("KINDI_XS_PREDICT", "0") == "1")
        ctypes.c_int.in_dll(L, "qx_pf_extra").value = int(os.environ.get("KINDI_XS_PREDICT_EXTRA", "2"))
        _lib = L
    return _lib


def _nodes_of(cl):
    """the NUMA nodes that hold the cores of cl: [set of cores of node 0, of node 1, ...] (nodes without one of
    them left out)"""
    fake = os.environ.get("KINDI_QX_NUMA_FAKE")         # tests on one node: the first n cores play node 0
    if fake:
        return [set(cl[:int(fake)]), set(cl[int(fake):])]
    out = []
    base = "/sys/devices/system/node"
    try:
        names = sorted((n for n in os.listdir(base) if n.startswith("node") and n[4:].isdigit()), key=lambda n: int(n[4:]))
    except OSError:
        return [set(cl)]
    for n in names:
        try:
            with open(os.path.join(base, n, "cpulist")) as f:
                cs = set(cpus(f.read().strip()))
        except OSError:
            continue
        if cs & set(cl):
            out.append(cs)
    return out or [set(cl)]


def Q_nbytes(ty, ne):
    from .qwen4exp_quant import nbytes
    n = 1
    for v in ne:
        n *= int(v)
    return nbytes(ty, n)


def _mem_available():
    """the RAM free for this process: MemAvailable, capped by a memory cgroup's room (kindi.hostram.available; in a
    container /proc/meminfo is the host's, and copies sized by it pushed a 10 GB-capped run into its limit)"""
    from . import hostram
    try:
        return int(hostram.available() or 0)
    except Exception:  # noqa: BLE001
        return 0


def _copy_plan(nib, dnc, need, dneed, xs_gb, locked, avail=None, total=None):
    """-> (nibble copy, down copy): KINDI_QX_NIB / KINDI_QX_DNCOPY ("1", "0", "auto"), the copies' bytes, the bytes
    the engine page-locks (taken or planned). auto: the available RAM holds the copy (as before) and the one budget
    of kindi.memfit.qx_copies (the total RAM less the locks and the headroom) holds it too; logged when it drops one"""
    from . import hostram, memfit
    if xs_gb > 0:
        return False, False
    avail = _mem_available() if avail is None else avail
    total = hostram.total() if total is None else total
    forced = (need if nib == "1" else 0) + (dneed if dnc == "1" else 0)         # forced copies take their RAM too
    kn, kd, room = memfit.qx_copies(total, locked + forced, need if nib == "auto" else 0,
                                    dneed if dnc == "auto" else 0)
    on = nib == "1" or nib == "auto" and avail > 1.5 * need + 8e9 and kn
    dn = dnc == "1" or dnc == "auto" and avail > 1.5 * dneed + 8e9 + (need if on else 0) and kd
    if (nib == "auto" and need and not kn) or (dnc == "auto" and dneed and not kd):
        print("qx_cpu: RAM %.1f GB, %.1f GB page-locked (experts + tables), %.0f GB headroom: %.1f GB left; nibble "
              "copy %.1f GB %s, down copy %.1f GB %s (KINDI_QX_NIB / KINDI_QX_DNCOPY=1 force them)" % (
                  total / 1e9, locked / 1e9, memfit.HEADROOM / 1e9, room / 1e9, need / 1e9, "on" if on else "off",
                  dneed / 1e9, "on" if dn else "off"), file=sys.stderr, flush=True)
    return on, dn


def _default_cpus():
    from .cores import default_cpu_list
    return default_cpu_list()


def cpus(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class Experts(object):
    """the routed experts of every MoE layer of a qwen4exp GGUF (all shards), on the CPU"""

    def __init__(self, path, cpu_list=None, xs_gb=None, locked=0):
        from .qwen4exp_ref import shards
        L = lib()
        # (the card model may set KINDI_QXG_FACT_CPU after the library was first loaded)
        ctypes.c_int.in_dll(L, "qx_fact").value = int(os.environ.get("KINDI_QXG_FACT_CPU", "0") == "1")
        cl = cpus(cpu_list or os.environ.get("KINDI_QX_CPUS") or _default_cpus())
        self.files, t = [], {}
        for p in shards(path):
            g = GGUF(p)
            size = ctypes.c_long()
            base = L.qx_map(p.encode(), ctypes.byref(size))
            if not base:
                raise OSError("qx_cpu: cannot map %s" % p)
            self.files.append((p, base, size.value))
            for name, ne, ty, off in g.tensors:
                t[name] = (base + g.data_start + off, ne, ty)
        xs_gb = float(os.environ.get("KINDI_QX_XS_GB", "0")) if xs_gb is None else xs_gb
        if xs_gb > 0:
            for p, base, size in self.files:
                L.xs_add_file(base, size, p.encode())
        # the i-quant gate/up in nibble form (qx_transcode: same values, a faster decode) when the RAM allows it
        # one RAM budget with the engine's page locks (locked: bytes of experts and tables locked, taken or planned;
        # kindi.memfit.qx_copies): the nibble copy is dropped first, then the down copy; KINDI_QX_NIB/DNCOPY=0/1 win
        nib = os.environ.get("KINDI_QX_NIB", "auto")
        dnc = os.environ.get("KINDI_QX_DNCOPY", "auto")
        need = 0
        for name, (ptr_, ne, ty) in t.items():
            if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight")) and ty in (18, 21, 22):
                need += ne[0] // 256 * ne[1] * ne[2] * 146
        dneed = sum(Q_nbytes(ty, ne) for name, (ptr_, ne, ty) in t.items() if name.endswith("ffn_down_exps.weight"))
        on, dn_on = _copy_plan(nib, dnc, need, dneed, xs_gb, locked)
        ctypes.c_int.in_dll(L, "qx_nib").value = 1 if on else 0
        ctypes.c_int.in_dll(L, "qx_collapse").value = int(os.environ.get("KINDI_QX_COLLAPSE", "1"))
        # the down matrices in anonymous memory (KINDI_QX_DNCOPY, auto: when the RAM holds them beside the nibble
        # copies; xstore keeps the file mapping)
        ctypes.c_int.in_dll(L, "qx_dncopy").value = 1 if dn_on else 0
        # the K-quant gate/up matrices in anonymous memory too (KINDI_QX_GUCOPY=1, opt-in; auto: when the RAM holds
        # them beside the down copies). a 30 GB, 4-core host: the expert reads 2.6 -> 7.1 GB/s alone, but the whole
        # engine slower (7.5 against 14.8 tok/s: the card's cache and prompt read the file pages too), so off by default
        guc = os.environ.get("KINDI_QX_GUCOPY", "0")
        gneed = sum(Q_nbytes(ty, ne) for name, (ptr_, ne, ty) in t.items()
                    if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight")) and ty in (12, 13))
        ctypes.c_int.in_dll(L, "qx_gucopy").value = 1 if xs_gb <= 0 and gneed and (
            guc == "1" or guc == "auto" and _mem_available() > 1.1 * (dneed + gneed) + 4e9) else 0
        # the pool: per NUMA node when the cores span two nodes and the RAM holds a node copy of every expert (each
        # node's threads then read only their node's memory); it stays awake between calls (KINDI_MOE_SPIN pauses,
        # default 4,000,000: the card's part of a layer is shorter than a sleep and a wake-up); the calling thread
        # (the host side of every call) stays on the pool's first core (KINDI_QX_HOSTPIN=0: back to all cores)
        global _pool
        self.numa = None
        if _pool is None:
            nodes = _nodes_of(cl)
            numa = os.environ.get("KINDI_QX_NUMA", "auto")
            copy = 0
            for name, (ptr_, ne, ty) in t.items():
                if "_exps.weight" in name:
                    if on and ty in (18, 21, 22) and not name.endswith("ffn_down_exps.weight"):
                        copy += ne[0] // 256 * ne[1] * ne[2] * 146
                    else:
                        copy += Q_nbytes(ty, ne)
            split = (len(nodes) == 2 and numa != "0" and xs_gb <= 0
                     and (numa == "1" or _mem_available() > 1.3 * copy + 16e9))
            if split:
                c0 = [c for c in cl if c in nodes[0]]
                c1 = [c for c in cl if c in nodes[1]]
                order, n0, n1 = c0 + c1, len(c0), len(c1)
            else:
                order, n0, n1 = cl, len(cl), 0
            keep = os.sched_getaffinity(0)
            arr = (ctypes.c_int * len(order))(*order)
            if L.moe_pool_init(arr, n0, n1, (n0 / float(n0 + n1)) if n1 else 1.0) != 0:
                raise RuntimeError("qx_cpu: pool init failed")
            L.moe_pool_set_spin(int(os.environ.get("KINDI_MOE_SPIN", "4000000")))
            if os.environ.get("KINDI_QX_HOSTPIN", "1") == "0":
                os.sched_setaffinity(0, keep)
            ctypes.c_int.in_dll(L, "qx_numa").value = 1 if split else 0
            _pool = len(order)
            self.numa = (n0, n1) if split else None
        self.threads = _pool
        self.tensors = t                    # name -> (host address in the mapping, shape, type): the P5 card share
        self.layer, self.types, self.xs_layer = {}, {}, {}
        l = 0
        while "blk.%d.ffn_gate_exps.weight" % l in t:
            pre = "blk.%d.ffn_" % l
            g, u, d = t[pre + "gate_exps.weight"], t[pre + "up_exps.weight"], t[pre + "down_exps.weight"]
            K, F, E = g[1][0], g[1][1], g[1][2]
            if u[2] != g[2]:
                raise ValueError("layer %d: gate and up types differ" % l)
            h = L.qx_add_layer(K, F, E, g[2], d[2], g[0], u[0], d[0])
            if h < 0:
                raise ValueError("layer %d: expert types %d/%d are not supported" % (l, g[2], d[2]))
            if xs_gb > 0:
                xl = L.xs_add_layer(E, g[0], u[0], d[0], L.qx_row_bytes(g[2], K) * F, L.qx_row_bytes(d[2], F) * K)
                if xl < 0:
                    raise RuntimeError("xstore: layer %d not added (%d)" % (l, xl))
                L.qx_layer_set_xs(h, xl)
                self.xs_layer[l] = xl
            self.layer[l] = h
            self.types[l] = (g[2], d[2])
            self.K = K
            l += 1
        if xs_gb > 0 and L.xs_start(xs_gb * 1e9, int(os.environ.get("KINDI_XS_THREADS", "8")),
                                    int(os.environ.get("KINDI_XS_CHUNK", str(1 << 20)))) < 1:
            raise RuntimeError("xstore: start failed")
        self.xs = xs_gb > 0
        # KINDI_FN_FCPU=1 (0.8 C1): the experts repacked into fncpu.c's forms and computed by its kernels (the
        # mailbox step and forward_parts use them); the file mapping stays for the card's cache
        self.fc = {}
        # (not with KINDI_QXG_FACT_CPU: fncpu.c has only the int8 activation forms)
        if os.environ.get("KINDI_FN_FCPU", "0") == "1" and not hasattr(L, "fc_repack"):
            raise RuntimeError("KINDI_FN_FCPU=1 needs AVX (fncpu.c); this CPU runs the SSE tier of the CPU experts")
        if os.environ.get("KINDI_FN_FCPU", "0") == "1" and not self.xs and                 os.environ.get("KINDI_QXG_FACT_CPU", "0") != "1":
            import time as _t
            t0, fb = _t.time(), 0
            for l in range(len(self.layer)):
                hs = []
                for part in ("gate", "up", "down"):
                    ptr, ne, ty = t["blk.%d.ffn_%s_exps.weight" % (l, part)]
                    h = L.fc_repack(ty, ptr, ne[1], ne[0], ne[2])
                    if not h:
                        raise RuntimeError("fncpu: layer %d %s (type %d) cannot be repacked" % (l, part, ty))
                    fb += L.fc_bytes(h)
                    hs.append(h)
                L.fc_set_layer(l, *hs)
                self.fc[l] = hs
            print("qx_cpu: KINDI_FN_FCPU=1: %d layers of experts repacked for fncpu, %.1f GB (%.0f s)" % (
                len(self.fc), fb / 1e9, _t.time() - t0), file=sys.stderr, flush=True)
        gb = lambda n: ctypes.c_longlong.in_dll(L, n).value / 1e9          # noqa: E731
        ahp = 0
        try:
            with open("/proc/self/smaps_rollup") as f:
                for line in f:
                    if line.startswith("AnonHugePages:"):
                        ahp = int(line.split()[1]) * 1024
        except OSError:
            pass
        print("qx_cpu: %d layers, nibble gate/up %.2f GB, down copies %.2f GB (KINDI_QX_DNCOPY), node copies %.2f GB; "
              "process AnonHugePages %.2f GB" % (l, gb("qx_nib_bytes"), gb("qx_dncopy_bytes"), gb("qx_numa_bytes"),
                                                 ahp / 1e9), file=sys.stderr, flush=True)

    def forward(self, l, x, ids, weights):
        """x [T, K] float32, ids [T, n] int32, weights [T, n] float32 -> [T, K] float32 (routed experts only)"""
        x = np.ascontiguousarray(x, np.float32)
        ids = np.ascontiguousarray(ids, np.int32)
        weights = np.ascontiguousarray(weights, np.float32)
        T, n = ids.shape
        out = np.empty((T, self.K), np.float32)
        r = lib().qx_forward(self.layer[l], T, x.ctypes.data, n, ids.ctypes.data, weights.ctypes.data,
                             out.ctypes.data)
        if r < 0:
            raise ValueError("qx_cpu: layer %d call failed (%d)" % (l, r))
        return out

    def forward_parts(self, l, x, ids, skip, parts):
        """the value rows of the (token, slot) pairs not marked in skip [T, n] (uint8) into parts [T, n, K] float32
        (a writable C-contiguous array; the marked rows are left as they are)"""
        x = np.ascontiguousarray(x, np.float32)
        ids = np.ascontiguousarray(ids, np.int32)
        skip = np.ascontiguousarray(skip, np.uint8)
        T, n = ids.shape
        assert parts.flags.c_contiguous and parts.dtype == np.float32 and parts.shape == (T, n, self.K)
        if l in self.fc and lib().fc_fits(T, n):
            r = lib().fc_forward_parts(l, T, x.ctypes.data, n, ids.ctypes.data, skip.ctypes.data, parts.ctypes.data)
            if r < 0:
                raise ValueError("fncpu: layer %d call failed (%d)" % (l, r))
            return r
        r = lib().qx_forward_parts(self.layer[l], T, x.ctypes.data, n, ids.ctypes.data, skip.ctypes.data,
                                   parts.ctypes.data)
        if r < 0:
            raise ValueError("qx_cpu: layer %d call failed (%d)" % (l, r))
        return r

    # ---- 4A: the tiers (kindi/expert_tier.py)
    def picks(self, l, reset=False):
        """layer l's decode-pick counts since the start or the last reset (int64 [E]; the card's picks included)"""
        E = self.E_of(l)
        out = np.zeros(E, np.int64)
        lib().qx_layer_picks(self.layer[l], out.ctypes.data, 1 if reset else 0)
        return out

    def E_of(self, l):
        return int(self.tensors["blk.%d.ffn_gate_exps.weight" % l][1][2])

    def observe(self, l, x, ids):
        """a decode call that the CPU does not run (every pick on the card): its counts and read-ahead"""
        x = np.ascontiguousarray(x, np.float32)
        ids = np.ascontiguousarray(ids, np.int32)
        lib().qx_observe(self.layer[l], ids.shape[0], x.ctypes.data, ids.shape[1], ids.ctypes.data)

    def set_read_ahead(self, routers):
        """routers: {layer: fp32 [E, K] router}; layer l reads ahead the experts that layer l + 1's router picks on l's
        input (only with the store). The arrays are kept here."""
        if not self.xs:
            return 0
        self._routers = {}
        n = 0
        for l in sorted(self.layer):
            r = routers.get(l + 1)
            if r is None or (l + 1) not in self.xs_layer:
                continue
            r = np.ascontiguousarray(r, np.float32)
            if r.shape[1] != self.K:
                continue
            self._routers[l + 1] = r
            lib().qx_layer_set_next(self.layer[l], r.ctypes.data, r.shape[0], self.xs_layer[l + 1])
            n += 1
        return n

    def place(self, on_card, counts, pin=True):
        """the store's view of the placement: on_card {layer: experts a card holds} (never cached in RAM), counts
        {layer: counts} (the aged use counts start from them, scaled to at most 64 a layer) and, with pin, the most used
        other experts pinned (most used first over all layers, up to the store's pin share). -> experts pinned"""
        if not self.xs:
            return 0
        L = lib()
        for l, es in on_card.items():
            if l in self.xs_layer:
                for e in es:
                    L.xs_mark_oncard(self.xs_layer[l], int(e))
        order = []
        for l, c in counts.items():
            if l not in self.xs_layer:
                continue
            c = np.asarray(c, np.float64)
            s = 64.0 / max(float(c.max()), 1e-9)
            oc = set(int(e) for e in on_card.get(l, ()))
            for e in range(len(c)):
                L.xs_seed(self.xs_layer[l], e, float(c[e] * s))
                if e not in oc and c[e] > 0:
                    order.append((c[e] / max(float(c.sum()), 1e-9), l, e))
        n = 0
        if pin:
            order.sort(key=lambda t: -t[0])
            for _, l, e in order:
                if not L.xs_pin(self.xs_layer[l], e):
                    break
                n += 1
        return n

    def tier_stats(self):
        """the store's counters and the read-ahead's (calls, reads started)"""
        out = {}
        if self.xs:
            v = np.zeros(16, np.int64)
            sec = np.zeros(2, np.float64)
            lib().xs_stats(v.ctypes.data, sec.ctypes.data)
            keys = ["acquires", "hits", "pf_hits", "misses", "waits_pf", "fallbacks", "pf_issued", "pf_wasted",
                    "evictions", "reads", "read_fail", "bytes", "chunks", "slots", "pinned", "resident"]
            out.update(dict(zip(keys, v.tolist())))
            out["wait_s"], out["read_s"] = round(float(sec[0]), 3), round(float(sec[1]), 3)
        a = np.zeros(2, np.int64)
        lib().qx_pf_stats(a.ctypes.data)
        out["ahead_calls"], out["ahead_reads"] = int(a[0]), int(a[1])
        return out

    def pool_profile(self, reset=True):
        """the pool's phase timers since the last call: per call (ms) the host's wall time and its wait for the last
        thread, and over the threads the mean / max of wake latency, work and barrier time"""
        L = lib()
        out = (ctypes.c_double * (4 * 128))()
        host = (ctypes.c_double * 3)()
        n = L.moe_pool_prof(out, host)
        if reset:
            L.moe_pool_prof_reset()
        calls = host[2]
        if not calls:
            return {}
        a = np.array(out[:4 * n]).reshape(n, 4)
        per = a[:, :3] / np.maximum(a[:, 3:4], 1)
        r = lambda v: round(float(v), 3)                 # noqa: E731
        return {"calls": int(calls), "wall_ms": r(host[0] / calls), "tail_ms": r(host[1] / calls),
                "wake_ms": r(per[1:, 0].mean()) if n > 1 else 0.0, "wake_max_ms": r(per[1:, 0].max()) if n > 1 else 0.0,
                "work_ms": r(per[:, 1].mean()), "work_max_ms": r(per[:, 1].max()),
                "barrier_ms": r(per[:, 2].mean()), "barrier_max_ms": r(per[:, 2].max()), "threads": n}

    def stats(self):
        a, s = (ctypes.c_longlong * 4)(), ctypes.c_double()
        lib().qx_stats(a, ctypes.byref(s))
        return {"calls": a[0], "experts": a[1], "pairs": a[2], "bytes": a[3], "seconds": s.value}
