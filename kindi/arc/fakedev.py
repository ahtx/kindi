"""A stand-in for kindi.arc.ze.Device without a card (a test aid): it keeps no memory, and it checks every kernel
launch the engine records against the kernel's OpenCL C signature (argument count, pointer / int / long / float
kinds) and every buffer offset against the buffer's size. With it a model loads (the weights are read and repacked,
then dropped) and records its command lists on any host:

  python -m kindi.arc.fakedev MODEL.gguf      (qwen35moe: records T = 1 .. TMAX, a prompt chunk, the MTP lists)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def signatures(path, seen=None):
    """{kernel name: [kind, ...]} of a .cl file and the files it includes (kind: ptr, int, long, float)"""
    seen = seen if seen is not None else set()
    if path in seen:
        return {}
    seen.add(path)
    src = open(path).read()
    out = {}
    for inc in re.findall(r'#include\s+"([^"]+)"', src):
        out.update(signatures(os.path.join(os.path.dirname(path), inc), seen))
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"\\\n", " ", src)
    # kernels made by macros (#define Q4K(NC) ... kernel void gemv_q4k_##NC(...)) and plain ones
    macros = {}
    for m in re.finditer(r"#define\s+(\w+)\((\w+)\)\s+(.*)", src):
        if "kernel void" in m.group(3):
            macros[m.group(1)] = (m.group(2), m.group(3))
    plain = re.sub(r"#define[^\n]*", " ", src)
    for name, args in re.findall(r"kernel\s+void\s+(\w+)\s*\(([^)]*)\)", plain):
        out[name] = _kinds(args)
    for mac, (par, body) in macros.items():
        for val in re.findall(r"\b%s\((\w+)\)" % mac, plain):
            b = body.replace("##" + par, val)
            m = re.search(r"kernel\s+void\s+(\w+)\s*\(([^)]*)\)", b)
            out[m.group(1)] = _kinds(m.group(2))
    return out


def _kinds(args):
    ks = []
    for a in args.split(","):
        a = a.strip()
        if "*" in a:
            ks.append("ptr")
        elif re.match(r"(const\s+)?(int|uint)\s", a):
            ks.append("int")
        elif re.match(r"(const\s+)?(long|ulong)\s", a):
            ks.append("long")
        elif re.match(r"(const\s+)?float\s", a):
            ks.append("float")
        else:
            raise ValueError("argument %r" % a)
    return ks


class Buf(object):
    def __init__(self, nbytes, base=None, off=0):
        self.nbytes, self.base, self.off = nbytes, base or self, off

    def at(self, off):
        assert 0 <= off < self.nbytes, "offset %d outside a buffer of %d bytes" % (off, self.nbytes)
        return Buf(self.nbytes - off, self.base, self.off + off)

    def __int__(self):
        return 0


class Kernel(object):
    def __init__(self, mod, name, kinds):
        self.mod, self.name, self.kinds = mod, name, kinds

    def append(self, cl, groups, local, args):
        assert len(args) == len(self.kinds), "%s: %d arguments, the kernel takes %d" % (
            self.name, len(args), len(self.kinds))
        for i, (a, k) in enumerate(zip(args, self.kinds)):
            ok = {"ptr": a is None or isinstance(a, Buf),
                  "int": isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.int64)),
                  "long": isinstance(a, np.int64),
                  "float": isinstance(a, (float, np.floating))}[k]
            assert ok, "%s: argument %d is %r, the kernel takes %s" % (self.name, i, type(a).__name__, k)
            if k == "int":
                assert -2 ** 31 <= int(a) < 2 ** 31, "%s: argument %d = %d overflows int" % (self.name, i, a)
        g = tuple(groups) if isinstance(groups, (tuple, list)) else (groups,)
        assert all(int(x) >= 1 for x in g), "%s: groups %r" % (self.name, g)
        if cl is not None:
            cl.append((self.name, g, local))

    def __call__(self, groups, local, *args):
        self.append(None, groups, local, list(args))


class Module(object):
    def __init__(self, path):
        self.sig = signatures(path)

    def __getattr__(self, name):
        if name == "sig":
            raise AttributeError(name)
        if name not in self.sig:
            raise AttributeError("no kernel %s" % name)
        return Kernel(self, name, self.sig[name])


class Graph(object):
    def __init__(self):
        self.cl = []

    def end(self):
        pass

    def run(self, sync=True):
        pass


class Device(object):
    device_id = 0xe223

    def __init__(self):
        self.allocated = 0
        self.mods = {}

    def alloc(self, nbytes, align=256):
        assert nbytes > 0, nbytes
        self.allocated += nbytes
        return Buf(int(nbytes))

    def to_dev(self, arr):
        return self.alloc(np.asarray(arr).nbytes)

    def free(self, b):
        self.allocated -= b.nbytes

    def upload(self, buf, arr, off=0):
        assert off + np.asarray(arr).nbytes <= buf.nbytes, "upload past the end"

    def download(self, buf, dtype=np.float32, count=None, off=0):
        n = count if count is not None else buf.nbytes // np.dtype(dtype).itemsize
        assert off + n * np.dtype(dtype).itemsize <= buf.nbytes, "download past the end"
        return np.zeros(n, dtype)

    def copy(self, dst, src, nbytes, dst_off=0, src_off=0, cl=None):
        assert dst_off + nbytes <= dst.nbytes and src_off + nbytes <= src.nbytes, "copy past the end"

    def fill(self, buf, value=0, nbytes=None, cl=None):
        pass

    def sync(self):
        pass

    def build(self, path, options=""):
        if path not in self.mods:
            self.mods[path] = Module(path)
        return self.mods[path]

    def graph(self):
        return Graph()


def main(argv):
    from kindi.arc import qwen35 as Q
    from kindi.arc import qwen35moe as M
    dev = Device()
    m = M.Model(argv[0], ctx=4096, dev=dev, mtp=True)
    n = 0
    for T in list(range(1, Q.TMAX + 1)) + [Q.TP]:
        for hist in ((False, True) if m.mtp else (False,)):
            n += len(m.record(T, hist).cl)
    if m.mtp:
        for T in (1, 3, Q.TP):
            for kd in (0, 2):
                n += len(m.record_mtp(T, kd, "host").cl)
        n += len(m.record_mtp(2, 2, "dev").cl) + len(m.record_roll(1).cl)
    print("fakedev: %d launches recorded and checked, %.2f GB would be on the card" % (n, dev.allocated / 1e9))
    # a whole call path through the Python side (uploads, downloads, prefill chunks, drafting)
    m.reset()
    m.prefill(list(range(1, 2 * Q.TP + 3)), logits_last=True, kd=2 if m.mtp else 0)
    if m.mtp:
        m.spec_step(2)
    m.forward([1, 2, 3], logits=True)
    print("fakedev: OK")


if __name__ == "__main__":
    main(sys.argv[1:])
