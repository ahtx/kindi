"""Explicit HIP graphs for the plan engine's decode/feed steps.

Why this exists: on Windows/ROCm 10 a hipRTC module lives in the driver context,
while torch's streams live in the ROCclr runtime context. `hipModuleLaunchKernel`
on a torch non-default stream returns 709, and stream capture cannot record it
at all. Explicit node graphs on a driver-created stream do work (verified:
create/addNode/instantiate/launch rc 0 and the kernel executes on replay).

A plan segment is already a pure list of (fn, grid, block, args) kernel launches
with stable argument addresses (the Dyn holders are rewritten per token), which
is exactly what hipGraphAddKernelNode wants. So one graph per plan, replayed per
token, replaces hundreds of launches with one.

Environment: KINDI_HIP_GRAPH=1 turns it on (off by default until measured).
"""
import ctypes
import os

import numpy as np


class _Dim3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class _KNP(ctypes.Structure):
    # field order from hip_runtime_api.h, NOT CUDA's: block, extra, func, grid, params, shared
    _fields_ = [("block", _Dim3), ("extra", ctypes.POINTER(ctypes.c_void_p)), ("func", ctypes.c_void_p),
                ("grid", _Dim3), ("params", ctypes.POINTER(ctypes.c_void_p)), ("shared", ctypes.c_uint)]


class PlanGraph(object):
    """One HIP graph for one card's plan: every kernel of every segment, chained in order."""

    def __init__(self, drv, segs, dyn_ids=()):
        from kindi_hip.rocm import get_runtime
        h = get_runtime().hip
        self.h = h
        import cupy as cp
        self._cs = cp.cuda.Stream()          # a runtime-context stream (same context as the eager launches)
        self.stream = ctypes.c_void_p(int(self._cs.ptr))
        self.graph = ctypes.c_void_p()
        if h.hipGraphCreate(ctypes.byref(self.graph), 0) != 0:
            raise RuntimeError("hipGraphCreate failed")
        prev = ctypes.c_void_p(0)
        self.n = 0
        self.nodes, self.knps, self.dynamic = [], [], []
        for seg in segs:
            for e in seg:
                if len(e) == 2 and e[0] == "call":
                    raise RuntimeError("plan contains a host call; not graphable")
                fn, g, b, arr, hs = e
                p = _KNP()
                p.block = _Dim3(int(b[0]), int(b[1]), int(b[2]))
                p.extra = None
                p.func = fn
                p.grid = _Dim3(int(g[0]), int(g[1]), int(g[2]))
                p.params = ctypes.cast(arr, ctypes.POINTER(ctypes.c_void_p))
                p.shared = 0
                node = ctypes.c_void_p()
                dep = ctypes.byref(prev) if self.n else None
                rc = h.hipGraphAddKernelNode(ctypes.byref(node), self.graph,
                                             dep, 1 if self.n else 0, ctypes.byref(p))
                if rc != 0:
                    raise RuntimeError("hipGraphAddKernelNode %d failed (%d)" % (self.n, rc))
                prev = node
                self.nodes.append(node)
                self.knps.append(p)
                self.dynamic.append(bool(dyn_ids) and any(id(h) in dyn_ids for h in hs))
                self.n += 1
        self.exec = ctypes.c_void_p()
        rc = h.hipGraphInstantiate(ctypes.byref(self.exec), self.graph, None, None, 0)
        if rc != 0:
            raise RuntimeError("hipGraphInstantiate failed (%d)" % rc)
        # the first launch of a fresh exec is not retired until it is uploaded
        if hasattr(h, "hipGraphUpload"):
            h.hipGraphUpload(self.exec, self.stream)
        h.hipStreamSynchronize(self.stream)

    def replay(self):
        # hipGraphAddKernelNode COPIES the argument values: refresh the nodes whose params are
        # per-token (the Dyn holders) before every replay, or the graph repeats the first token.
        skip_set = os.environ.get("KINDI_GRAPH_SKIP_SET", "0") == "1"
        for node, p, dyn in zip(self.nodes, self.knps, self.dynamic):
            if dyn and not skip_set:
                rc = self.h.hipGraphExecKernelNodeSetParams(self.exec, node, ctypes.byref(p))
                if rc != 0:
                    raise RuntimeError("hipGraphExecKernelNodeSetParams failed (%d)" % rc)
        rc = self.h.hipGraphLaunch(self.exec, self.stream)
        if rc != 0:
            raise RuntimeError("hipGraphLaunch failed (%d)" % rc)


def enabled():
    return os.environ.get("KINDI_HIP_GRAPH", "0") == "1"
