"""Opening the Gemma 4 / Nemotron engine for kindi verify and kindi bench, with a plain message when the card is short
of memory (issue #135: a bare MemoryError while the user's own Kindi server held the card), and the Gemma 4 bench.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import os
import time

SERVER_NOTE = ("a Kindi server answers at %s. It holds GPU memory, and this command loads its own engine: on a card "
               "that the server uses, stop the server first (docker stop NAME, or stop kindi serve), then start it "
               "after")


def short_message(what, free_mib, total_mib, detail, server_url=None):
    """the plain message when Gemma 4 does not fit: free and total MiB, the engine's own detail, and the server hint"""
    msg = ("kindi %s: Gemma 4 does not fit on this card now: %d MiB free of %d MiB (%s)."
           % (what, free_mib, total_mib, detail))
    if server_url:
        msg += " Note: " + SERVER_NOTE % server_url + "."
    else:
        msg += " Close other programs that use the card, or set KINDI_CTX lower."
    return msg


def open_engine(man, pack, ctx, what, log=print, server_url=None):
    """the Gemma 4 engine (two cards: tensor parallel), or None after logging the plain message when it does not fit"""
    import cupy as cp
    man = dict(man, pack_path=pack)
    from .server import _two_cards
    if _two_cards():
        from .gemma4_tp import TPEngine as E
    else:
        from .gemma4 import Engine as E
    try:
        return E(man, ctx=ctx, log=log)
    except MemoryError as e:
        cp.get_default_memory_pool().free_all_blocks()     # the blocks of the weights that were loaded: give them back
        free, total = cp.cuda.runtime.memGetInfo()
        log(short_message(what, free // 2 ** 20, total // 2 ** 20, str(e).replace("kindi: ", ""), server_url))
        return None


def bench(cfg, man, log=print, server_url=None):
    """kindi bench for Gemma 4 / Nemotron: prompt reading (batched, as the server reads prompts) and generation at the
    curve positions that fit the context, in the format of the other benches"""
    import cupy as cp
    from .bench import curve_positions
    eng = open_engine(man, cfg["pack"], int(cfg.get("ctx") or 8192), "bench", log=log, server_url=server_url)
    if eng is None:
        return 2
    free, total = cp.cuda.runtime.memGetInfo()
    log("GPU memory: %.0f MiB free of %.0f with a %d-token context" % (free / 2 ** 20, total / 2 ** 20, eng.ctx))
    sync = cp.cuda.Device().synchronize
    n = min(512, eng.ctx - 1)
    toks = [1000 + (i % 5000) for i in range(n)]
    eng.forward_batch(toks[:16], 0)                        # warm-up: the first launches load the kernels
    sync()
    t0 = time.perf_counter()
    eng.forward_batch(toks, 0)
    sync()
    log("prompt reading:       %5.1f tokens/s (%d tokens)" % (n / (time.perf_counter() - t0), n))
    pos, skip = curve_positions(eng.ctx)
    log("generation curve: positions %s (context %d)" % (", ".join(str(p) for p in pos), eng.ctx))
    if skip:
        log("generation curve: positions %s are past the %d-token context and are not measured" % (
            ", ".join(str(p) for p in skip), eng.ctx))
    for p in pos:
        eng.forward(2000, p)
        sync()
        t0 = time.perf_counter()
        for i in range(10):
            eng.forward(2000 + i, p + i)
        sync()
        log("generation at position %5d: %5.1f tokens/s" % (p, 10 / (time.perf_counter() - t0)))
    return 0
