"""LoRA adapters on the qwen4exp / qwen35moe card engine (Qwen3.6-35B-A3B, Flash-Next, and the dense Qwen3.8 family
on the same engine): y = W x + s B (A x) for every adapted matrix, beside the unchanged quantized W (never merged).

Every matrix-vector product of that engine goes through four calls: Model.mv (one matrix; the prompt's GEMMs too),
Model.mv_multi (several matrices, one token: the decode graphs), GraphDecoder.mvT and mv_multiT (the drafted windows).
attach() wraps those four on the instances, so a model without an adapter runs exactly the code it ran before (and
`kindi verify` never loads one). With an adapter, each wrapped call adds t = x A^T, y += t B^T for its adapted
outputs, on the same stream: the CUDA graphs capture the extra GEMMs like any other launch.

Several adapters per process, one active at a time. Each adapted matrix has one card slot: A [R][in] and B [out][R]
(R = the largest rank of the loaded adapters for it). activate(name, scale) copies that adapter into the slots, scale
folded into B, zeros where the adapter has no tensor or a smaller rank; activate(None) zeros every B, which is the
"base" request of a server with adapters (the adapted path with s = 0: y + 0 = y, the same tokens as the base; the
tools check that). The slots keep their addresses, so captured graphs stay valid across switches. A one-row matrix
(the shared expert's gate vector, read by a dot kernel, not mv) takes its adapter merged: vec = base + s B A, and the
base copy is restored on a switch.

File format: GGUF LoRA (kindi.lora.read_gguf_lora), or anything kindi.lora.read_adapter reads. The GGUF names are
the engine's names (blk.N.attn_q.weight ...), rows and columns in GGUF order. Slots are float32 by default
(KINDI_LORA_DTYPE=f16 halves their memory; the GEMMs then run in fp16 with fp32 accumulation)."""
import ctypes
import os
import time

import numpy as np
import torch

from kindi import lora as _lora

DTYPE = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[os.environ.get("KINDI_LORA_DTYPE", "f32")]


# the fused side path (kindi/lora_qx.cu, two launches per call) for calls of up to LMAXT tokens and fp32 slots;
# KINDI_LORA_FUSED=0: PyTorch GEMMs (two per output)
FUSED = os.environ.get("KINDI_LORA_FUSED", "1") != "0"
LMAXT = 8


class _Call(ctypes.Structure):
    _fields_ = [("a", ctypes.c_void_p * 4), ("b", ctypes.c_void_p * 4), ("y", ctypes.c_void_p * 4),
                ("r", ctypes.c_int * 4), ("rows", ctypes.c_int * 4), ("ldy", ctypes.c_int * 4), ("n", ctypes.c_int)]


_kern = None


def kernels():
    """k_lora_down / k_lora_up through the engine's NVRTC + driver-API loader (kindi.qx_gpu.Kernels), own module"""
    global _kern
    if _kern is None:
        from kindi import qx_gpu

        class LoraKernels(qx_gpu.Kernels):
            NAMES = ("k_lora_down", "k_lora_up")

            def _compile(self, arch):
                if arch in self.ptx:
                    return self.ptx[arch]
                N = self.nvrtc
                src = open(os.path.join(qx_gpu.HERE, "lora_qx.cu"), encoding="utf-8").read().encode()
                prog = ctypes.c_void_p()
                if N.nvrtcCreateProgram(ctypes.byref(prog), src, b"lora_qx.cu", 0, None, None):
                    raise RuntimeError("nvrtcCreateProgram failed")
                opts = [("--gpu-architecture=" + arch).encode(), b"-default-device", b"--std=c++14"]
                r = N.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
                n = ctypes.c_size_t()
                if r:
                    N.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
                    log = ctypes.create_string_buffer(n.value)
                    N.nvrtcGetProgramLog(prog, log)
                    raise RuntimeError("NVRTC: lora_qx.cu did not compile: " + log.value.decode(errors="replace"))
                cub = arch.startswith("sm_")
                (N.nvrtcGetCUBINSize if cub else N.nvrtcGetPTXSize)(prog, ctypes.byref(n))
                out = ctypes.create_string_buffer(n.value)
                (N.nvrtcGetCUBIN if cub else N.nvrtcGetPTX)(prog, out)
                N.nvrtcDestroyProgram(ctypes.byref(prog))
                self.ptx[arch] = out.raw
                return out.raw

            def fns(self, dev):
                saved = qx_gpu.KERNELS
                qx_gpu.KERNELS = self.NAMES               # _ctx looks up the module's kernel names
                try:
                    return self._ctx(dev)
                finally:
                    qx_gpu.KERNELS = saved

            def call(self, dev, stream, name, grid, block, args):
                f = self.fns(dev)[name]
                ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in args])
                self._chk(self.cu.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream), ptrs, None),
                          "launch " + name)

        _kern = LoraKernels(os.environ.get("KINDI_QXG_ARCH") or None)
    return _kern


def parse_specs(spec):
    """'name=path[:scale],path2[:scale]' (or a list of such) -> [(name, path, scale)]. The name defaults to the file
    name without .gguf / -lora-f16; the scale (default 1.0) is a trailing ':number'."""
    if not spec:
        return []
    items = spec if isinstance(spec, (list, tuple)) else [spec]
    out = []
    for it in items:
        for part in str(it).split(","):
            part = part.strip()
            if not part:
                continue
            name = None
            if "=" in part.split(os.sep)[0].split("/")[0]:
                name, part = part.split("=", 1)
            scale = 1.0
            head, _, tail = part.rpartition(":")
            if head and tail.replace(".", "", 1).replace("-", "", 1).isdigit():
                part, scale = head, float(tail)
            if name is None:
                name = os.path.basename(part.rstrip("/\\"))
                for suf in (".gguf", ".safetensors", ".npz"):
                    if name.endswith(suf):
                        name = name[:-len(suf)]
                for suf in ("-lora-f16", "-lora-F16", "-lora"):
                    if name.endswith(suf):
                        name = name[:-len(suf)]
            out.append((name, part, scale))
    return out


class LoraBank(object):
    def __init__(self, model, log=print):
        self.g = model
        self.log = log
        self.adapters = {}          # name -> {"pairs": {tensor: (A, B) float32 numpy, scale folded}, "vec": {...}, ...}
        self.slots = {}             # tensor name -> [A slot, B slot] on its card
        self.vec_base = {}          # one-row tensor name -> its base vector (a copy)
        self.active, self.active_scale = None, 0.0
        self.built = False

    # ---- loading
    def load(self, name, path, scale=1.0):
        if self.built:
            raise RuntimeError("kindi lora: adapters are loaded before the first activation")
        t0 = time.time()
        pairs, cfg, files = _lora.read_adapter(path)
        g = self.g
        mats, vecs, nbytes = {}, {}, 0
        for (il, t), (A, B) in sorted(pairs.items()):
            n = "blk.%d.%s.weight" % (il, t)
            r = A.shape[0]
            s = _lora._scale(cfg, t, r)
            if n in g.mat:
                _, _, rows, cols = g.mat[n]
                if A.shape != (r, cols) or B.shape != (rows, r):
                    raise SystemExit("kindi lora: %s: A %s / B %s do not fit the %d x %d matrix" % (
                        n, A.shape, B.shape, rows, cols))
                mats[n] = (A.astype(np.float32), (B * s).astype(np.float32))
                nbytes += A.size + B.size
            elif n in g.vec and B.shape[0] == 1 and g.vec[n].numel() == A.shape[1]:
                vecs[n] = (B.astype(np.float64) @ A.astype(np.float64) * s).reshape(-1).astype(np.float32)
            else:
                raise SystemExit("kindi lora: the model has no matrix %s for adapter %s" % (n, name))
        self.adapters[name] = {"mats": mats, "vecs": vecs, "path": os.path.abspath(path), "scale": float(scale),
                               "alpha": cfg.get("lora_alpha"), "ranks": sorted({a.shape[0] for a, _ in mats.values()}),
                               "arch": cfg.get("architecture")}
        self.log("LoRA %s: %d matrices + %d merged vectors, rank %s, %.1f MiB (fp32), scale %g, %.1f s" % (
            name, len(mats), len(vecs), self.adapters[name]["ranks"], 4 * nbytes / 2 ** 20, scale, time.time() - t0))

    def build(self):
        """the card slots for the union of the loaded adapters' matrices"""
        if self.built:
            return
        g = self.g
        need = {}
        for ad in self.adapters.values():
            for n, (A, _) in ad["mats"].items():
                need[n] = max(need.get(n, 0), A.shape[0])
            for n in ad["vecs"]:
                if n not in self.vec_base:
                    self.vec_base[n] = g.vec[n].detach().clone()
        nb = 0
        for n, R in need.items():
            w, _, rows, cols = g.mat[n]
            self.slots[n] = [torch.zeros((R, cols), dtype=DTYPE, device=w.device),
                             torch.zeros((rows, R), dtype=DTYPE, device=w.device)]
            nb += (R * cols + rows * R) * self.slots[n][0].element_size()
        self.built = True
        self.log("LoRA slots: %d matrices, %.1f MiB on the card (%s)" % (len(need), nb / 2 ** 20, str(DTYPE)[6:]))

    def names(self):
        return sorted(self.adapters)

    # ---- switching
    def activate(self, name=None, scale=None):
        """name None: the base (every B zero, merged vectors restored). Returns True when the slots changed."""
        self.build()
        s = None if name is None else float(self.adapters[name]["scale"] if scale is None else scale)
        if (name, s) == (self.active, self.active_scale if name is not None else None):
            return False
        ad = self.adapters.get(name) if name is not None else None
        if name is not None and ad is None:
            raise KeyError("kindi lora: no adapter %r (loaded: %s)" % (name, ", ".join(self.names()) or "none"))
        with torch.no_grad():
            for n, (sa, sb) in self.slots.items():
                m = ad["mats"].get(n) if ad else None
                if m is None:
                    sb.zero_()
                    continue
                A, B = m                                # B carries alpha / r; s is the user's scale
                r = A.shape[0]
                sa.zero_()
                sa[:r].copy_(torch.from_numpy(A))
                sb.zero_()
                sb[:, :r].copy_(torch.from_numpy(B * np.float32(s)))
            for n, base in self.vec_base.items():
                d = ad["vecs"].get(n) if ad else None
                v = base if d is None else base + s * torch.from_numpy(d).to(base.device)
                self.g.vec[n].copy_(v)
        torch.cuda.synchronize()
        self.active, self.active_scale = name, (s if name is not None else 0.0)
        return True

    # ---- the added products
    def add(self, names, x, outs):
        if FUSED and DTYPE == torch.float32 and x.dtype == torch.float32:
            T = x.numel() // x.shape[-1]
            if T <= LMAXT:
                return self._add_fused(names, x, outs, T)
        xs = None
        for n, y in zip(names, outs):
            sl = self.slots.get(n)
            if sl is None:
                continue
            if xs is None:
                xs = x.reshape(-1, x.shape[-1])
                if xs.dtype != DTYPE:
                    xs = xs.to(DTYPE)
            t = xs @ sl[0].T
            y.view(-1, y.shape[-1]).add_(t @ sl[1].T)

    def _add_fused(self, names, x, outs, T):
        """k_lora_down + k_lora_up for the adapted outputs of one call (groups of four)"""
        sel = [(self.slots[n], y) for n, y in zip(names, outs) if n in self.slots]
        if not sel:
            return
        x = x.contiguous()
        dev = x.device.index
        stream = torch.cuda.current_stream(x.device).cuda_stream
        K = kernels()
        for g0 in range(0, len(sel), 4):
            grp = sel[g0:g0 + 4]
            c = _Call()
            rtot = rows = 0
            for i, ((sa, sb), y) in enumerate(grp):
                if not y.is_contiguous():
                    raise RuntimeError("kindi lora: a non-contiguous output")
                c.a[i], c.b[i], c.y[i] = sa.data_ptr(), sb.data_ptr(), y.data_ptr()
                c.r[i], c.rows[i], c.ldy[i] = sa.shape[0], sb.shape[0], y.shape[-1]
                rtot += sa.shape[0]
                rows += sb.shape[0]
            c.n = len(grp)
            t = torch.empty((T, rtot), dtype=torch.float32, device=x.device)
            K.call(dev, stream, "k_lora_down", rtot, 256,
                   [c, ctypes.c_void_p(x.data_ptr()), ctypes.c_int(T), ctypes.c_int(x.shape[-1]),
                    ctypes.c_void_p(t.data_ptr()), ctypes.c_int(rtot)])
            K.call(dev, stream, "k_lora_up", (rows * 32 + 255) // 256, 256,
                   [c, ctypes.c_void_p(t.data_ptr()), ctypes.c_int(T), ctypes.c_int(rtot)])


def attach(model, specs, log=print):
    """load the adapters (parse_specs) and wrap the engine's matrix calls. Returns the bank (also model.lora)."""
    bank = LoraBank(model, log=log)
    for name, path, scale in parse_specs(specs):
        bank.load(name, path, scale)
    if not bank.adapters:
        return None
    bank.build()
    mv, mv_multi = model.mv, model.mv_multi

    def mv_l(name, x):
        y = mv(name, x)
        bank.add((name,), x, (y,))
        return y

    def mv_multi_l(names, x):
        outs = mv_multi(names, x)
        bank.add(names, x, outs)
        return outs

    model.mv, model.mv_multi = mv_l, mv_multi_l
    dec_f = model.decoder

    def decoder_l(lmax=None):
        d = dec_f(lmax)
        if not getattr(d, "_lora_wrapped", False):
            mvT, mv_multiT = d.mvT, d.mv_multiT

            def mvT_l(name, X):
                Y = mvT(name, X)
                bank.add((name,), X, (Y,))
                return Y

            def mv_multiT_l(names, X):
                outs = mv_multiT(names, X)
                bank.add(names, X, outs)
                return outs

            d.mvT, d.mv_multiT, d._lora_wrapped = mvT_l, mv_multiT_l, True
        return d

    model.decoder = decoder_l
    model.lora = bank
    return bank


def activate_default(model):
    """the adapter a process starts with: KINDI_LORA_ACTIVE (a name, or "base"), else the first one given; its scale
    from the spec, or KINDI_LORA_SCALE"""
    bank = getattr(model, "lora", None)
    if bank is None:
        return None
    name = os.environ.get("KINDI_LORA_ACTIVE") or next(iter(bank.adapters))
    if name in ("base", "none", ""):
        name = None
    sc = os.environ.get("KINDI_LORA_SCALE")
    bank.activate(name, float(sc) if sc not in (None, "") else None)
    bank.log("LoRA active: %s (scale %s)" % (name or "base", bank.active_scale))
    return name
