"""The context that fits the card (the Intel Arc engine): a model's buffers that grow with the context (the attention
key/value caches, rope tables, split-attention partials) are sized by the model's own _buffers(), so the cost of a
context is measured by running _buffers() on the fake device (kindi/arc/fakedev.py: sizes only, no memory) at two
lengths: bytes = fixed + per_token * ctx, exactly as the real allocation will be. The card's memory comes from Level
Zero (zeDeviceGetMemoryProperties); the weights already on the card are dev.allocated. The context is the requested
one when it fits, else the largest multiple of 1,024 that does, with a log line ("context reduced"), like the CUDA
engines; below MIN_CTX the load stops with a clear message instead of failing in an allocation.

  KINDI_ARC_RESERVE_MB   card memory left for the driver, kernels and command lists (default: 640 MB + 2 %; on the
                         B70 the xe driver held 0.38-0.51 GB more than the engine's own buffers after serving)
  KINDI_ARC_MEM_MB       the card's memory, when Level Zero reports none (or for a test)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import ctypes
import os

MIN_CTX = 4096
STEP = 1024
ST_DEVICE_MEMORY_PROPERTIES = 0x5


class _MemProps(ctypes.Structure):          # ze_device_memory_properties_t
    _fields_ = [("stype", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("maxClockRate", ctypes.c_uint32), ("maxBusWidth", ctypes.c_uint32),
                ("totalSize", ctypes.c_uint64), ("name", ctypes.c_char * 256)]


def card_bytes(dev):
    """the card's memory in bytes (the largest memory Level Zero reports for the device), None when unknown"""
    env = os.environ.get("KINDI_ARC_MEM_MB")
    if env:
        return int(float(env) * 1048576)
    h = getattr(dev, "dev", None)
    if h is None:                           # the fake device
        return None
    from . import ze
    L, n = ze.lib(), ctypes.c_uint32(0)
    try:
        if L.zeDeviceGetMemoryProperties(h, ctypes.byref(n), None) != 0 or n.value == 0:
            return None
        props = (_MemProps * n.value)()
        for p in props:
            p.stype = ST_DEVICE_MEMORY_PROPERTIES
        if L.zeDeviceGetMemoryProperties(h, ctypes.byref(n), props) != 0:
            return None
    except (AttributeError, OSError):
        return None
    return max(int(p.totalSize) for p in props) or None


def reserve_bytes(total):
    env = os.environ.get("KINDI_ARC_RESERVE_MB")
    if env:
        return int(float(env) * 1048576)
    return 640 * 1048576 + int(0.02 * total)


def buffer_cost(model, ctx):
    """the bytes model._buffers() allocates at context ctx (run on the fake device; the model's own sizes)"""
    from .fakedev import Device as Fake
    real, old = model.dev, model.ctx
    fake = Fake()
    try:
        model.dev, model.ctx = fake, ctx
        model._buffers()
    finally:
        model.dev, model.ctx = real, old
    return fake.allocated


def fit_prompt_chunk(model, preferred, extra_bytes=0):
    """Try a larger prompt workspace at the context that already fits."""
    if preferred <= model.prompt_chunk:
        return model.prompt_chunk
    old = model.prompt_chunk
    try:
        model.prompt_chunk = preferred
        fits = fits_buffers(model, extra_bytes)
    finally:
        model.prompt_chunk = old
    return preferred if fits else old


def fits_buffers(model, extra_bytes=0):
    """Whether the model's current context and prompt workspace fit the card."""
    total = card_bytes(model.dev)
    return total is not None and (model.dev.allocated + buffer_cost(model, model.ctx)
                                  + extra_bytes + reserve_bytes(total) <= total)


def has_memory_headroom(dev, extra):
    """Whether extra device allocations fit alongside the live model and driver reserve."""
    total = card_bytes(dev)
    return total is not None and dev.allocated + extra + reserve_bytes(total) <= total


def fit(model, want, log=print, name="the model"):
    """the context to allocate: want when it fits the card, else the largest multiple of STEP that does. Call it
    after the weights are on the card and before model._buffers()."""
    total = card_bytes(model.dev)
    if not total:
        return want
    c1, c2 = MIN_CTX, MIN_CTX + 8 * STEP
    b1, b2 = buffer_cost(model, c1), buffer_cost(model, c2)
    per = max(1.0, (b2 - b1) / float(c2 - c1))
    fixed = b1 - per * c1
    room = total - reserve_bytes(total) - model.dev.allocated - fixed
    best = int(room // per) // STEP * STEP
    gb = total / 1e9
    if want <= best:
        return want
    if best < MIN_CTX:
        raise SystemExit("%s does not fit this card (%.1f GB): the weights take %.1f GB, and %d tokens of context need "
                         "%.1f GB more (the Intel Arc engine)" % (name, gb, model.dev.allocated / 1e9, MIN_CTX,
                                                                   (fixed + per * MIN_CTX) / 1e9))
    if log:
        log("arc: context reduced from %d to %d to fit the card (%.1f GB; weights %.2f GB, %.0f KB per token of "
            "context; KINDI_CTX sets it)" % (want, best, gb, model.dev.allocated / 1e9, per / 1024))
    return best
