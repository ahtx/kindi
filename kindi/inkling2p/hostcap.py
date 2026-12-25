"""INK2_HOST_RAM_MB: a capped host expert tier, the rest read from NVMe.

Uncapped, every host-tier (non-card) expert lives in one pinned host arena and the GPU reads it
over PCIe. With a cap, only the hottest experts (by routing profile) stay in that arena
("resident"); every other host-tier expert ("SSD") is read from the GGUF with O_DIRECT (page
cache bypassed, so RAM really stays capped) into a small fixed pinned ring that the same
kernels read like the arena. The decode graph is unchanged except for one small host-function
node per MoE visit (see ``visit``): it runs in stream order right after routing, finds the
picks that are neither resident nor on the card nor already in the ring, reads them in parallel
(thread pool of preadv), points the pristine offset table at the ring entry, and prefetches the
experts the next few visits are predicted to need (the same block's picks on the previous loop
pass, else the previous token's).

The kernels, tables and slot logic are the uncapped ones, and the bytes are the GGUF's own, so
the output is bitwise the uncapped output.
"""
import collections
import ctypes
import mmap
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ALIGN = 4096
SENT = -1                       # pristine-table value of an SSD expert with no ring copy: arena offset 0 (a zero page)


def _up(x, a=ALIGN):
    return (x + a - 1) // a * a


class HostCap:
    def __init__(self, eng, cap_mb):
        self.eng, self.cap_mb = eng, int(cap_mb)
        self.ok = False
        self.lock = threading.RLock()
        self.err = None
        self.stats_ = collections.Counter()

    # ------------------------------------------------------------------ build
    def install(self, tg, td):
        """tg/td: (ns,128) int64 pristine tables from _init_tables (host tier < 0, card >= 0). Picks the resident set,
        allocates and registers the one buffer, copies the residents, and rewrites the tables in place."""
        eng, xp = self.eng, self.eng.xp
        ns = eng.s.loop.n_stored
        if set(eng.nat) != set(range(ns)):
            raise RuntimeError("INK2_HOST_RAM_MB needs native (verbatim ggml) experts in every block")
        self.ns = ns
        self.pg = np.array([eng.nat[ib]["per_g"] for ib in range(ns)], np.int64)
        self.pd = np.array([eng.nat[ib]["per_d"] for ib in range(ns)], np.int64)
        g = eng.g
        self.ds = int(g.data_start)
        self.src_g = np.zeros((ns, 128), np.int64)
        self.src_d = np.zeros((ns, 128), np.int64)
        for ib in range(ns):
            ng, nd = "blk.%d.ffn_gate_up_exps.weight" % ib, "blk.%d.ffn_down_exps.weight" % ib
            self.src_g[ib] = self.ds + eng.L.where[ng][3] + np.arange(128) * self.pg[ib]
            self.src_d[ib] = self.ds + eng.L.where[nd][3] + np.arange(128) * self.pd[ib]
        host = tg < 0
        self.host_mask = host
        # ring entry = [gu region | dn region], each large enough for the largest expert plus alignment slack
        self.cap_g = _up(int(self.pg.max())) + ALIGN
        self.cap_d = _up(int(self.pd.max())) + ALIGN
        self.ent_bytes = self.cap_g + self.cap_d
        self.n_ring = int(os.environ.get("INK2_HOST_RING", "96"))
        self.n_pf = int(os.environ.get("INK2_HOST_PF_SLOTS", "24"))       # prefill staging chunk slots
        self.pf_bytes = _up(max(self.cap_g, self.cap_d))
        ring_bytes = self.n_ring * self.ent_bytes + self.n_pf * self.pf_bytes
        budget = max(0, (self.cap_mb << 20) - ring_bytes)
        # hottest first: routing profile counts (the same profile that places the card tier)
        counts = np.zeros((ns, 128))
        from .moe import profile_path
        pf = profile_path()
        if os.path.exists(pf):
            c = np.load(pf)["counts"]
            counts[:min(ns, c.shape[0]), :min(128, c.shape[1])] = c[:ns, :128]
        order = sorted(((-counts[ib, e], ib, e) for ib in range(ns) for e in range(128) if host[ib, e]))
        self.resident = np.zeros((ns, 128), bool)
        pos = ALIGN                                       # page 0 is the zero page SENT points at
        res_pos = {}
        spent = 0
        for _, ib, e in order:
            sz = int(self.pg[ib] + self.pd[ib])
            if spent + sz > budget:
                continue
            res_pos[(ib, e)] = pos
            self.resident[ib, e] = True
            pos += int(self.pg[ib])
            res_pos[(ib, e, "d")] = pos
            pos += int(self.pd[ib])
            spent += sz
        self.res_bytes = spent
        self.ring_off = _up(pos)
        self.pf_off = self.ring_off + self.n_ring * self.ent_bytes
        total = self.pf_off + self.n_pf * self.pf_bytes
        self.total = total
        self.mm = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        xp.cuda.runtime.hostRegister(self.base, total, 0)
        xp.cuda.runtime.deviceSynchronize()
        self.buf = np.frombuffer(self.mm, np.uint8)
        src = np.frombuffer(eng.L.mm, np.uint8)
        from concurrent.futures import ThreadPoolExecutor as _TP
        jobs = []
        for (key, p) in res_pos.items():
            if len(key) == 3:
                continue
            ib, e = key
            pd_pos = res_pos[(ib, e, "d")]
            jobs.append((p, int(self.src_g[ib, e]), int(self.pg[ib])))
            jobs.append((pd_pos, int(self.src_d[ib, e]), int(self.pd[ib])))
        def cp(j):
            p, o, n = j
            self.buf[p:p + n] = src[o:o + n]
        with _TP(int(os.environ.get("INK2_REPACK_THREADS", "12"))) as ex:
            for i in range(0, len(jobs), 256):                     # drop the mapped GGUF pages every 256 copies (peak RSS)
                list(ex.map(cp, jobs[i:i + 256]))
                self.eng.L.mm.madvise(mmap.MADV_DONTNEED)
        # the GGUF pages the copy touched are not needed again by this process
        self.drop_gguf_pages()
        for ib in range(ns):
            for e in range(128):
                if not host[ib, e]:
                    continue
                if self.resident[ib, e]:
                    tg[ib, e] = -res_pos[(ib, e)] - 1
                    td[ib, e] = -res_pos[(ib, e, "d")] - 1
                else:
                    tg[ib, e] = SENT
                    td[ib, e] = SENT
        self.t0g_np, self.t0d_np = tg.copy(), td.copy()    # initial values (resident offsets; SENT for SSD)
        eng.host_arena = self.base
        eng.host_arena_bytes = total
        # ring bookkeeping
        self.ent_key = [None] * self.n_ring
        self.ent_touch = np.full(self.n_ring, -1, np.int64)
        self.ent_fut = [None] * self.n_ring
        self.key_ent = {}
        self.visit_no = 0
        self.fd = os.open(g.path, os.O_RDONLY | os.O_DIRECT)
        self.chunk = _up(int(os.environ.get("INK2_HOST_CHUNK_KB", "512")) << 10)
        self.pool = ThreadPoolExecutor(int(os.environ.get("INK2_HOST_IO_THREADS", "32")))
        self.lookahead = int(os.environ.get("INK2_HOST_LOOKAHEAD", "3"))
        self.union = os.environ.get("INK2_HOST_PRED", "") == "union"
        self.cur = {}                                      # visit il -> this token's picks (np int64)
        self.prev = {}                                     # visit il -> previous token's picks
        self.ctxs = []
        self._cfn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self._callback)
        self._cu = ctypes.CDLL("libcuda.so.1")
        self.t0 = None
        self.ok = True
        print("hostcap: cap %d MiB; resident %d experts (%d MiB), ring %d x %.1f MiB, prefill slots %d; %d experts on SSD"
              % (self.cap_mb, int(self.resident.sum()), spent >> 20, self.n_ring, self.ent_bytes / 2**20, self.n_pf,
                 int((host & ~self.resident).sum())))

    def drop_gguf_pages(self):
        """release the GGUF mapping's resident pages and the file's page cache (nothing here reads them again)"""
        eng = self.eng
        try:
            eng.L.mm.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError):
            pass
        try:
            fd = os.open(eng.g.path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass

    def mapped_tables(self):
        """pristine tables as pinned, device-readable memory the host function patches in place: (t0_gu, t0_dn) cupy arrays"""
        import cupy as cp
        n = self.ns * 128 * 8
        self._tm = [cp.cuda.alloc_pinned_memory(n), cp.cuda.alloc_pinned_memory(n)]
        self.hg = np.frombuffer(self._tm[0], np.int64, self.ns * 128).reshape(self.ns, 128)
        self.hd = np.frombuffer(self._tm[1], np.int64, self.ns * 128).reshape(self.ns, 128)
        self.hg[...] = self.t0g_np
        self.hd[...] = self.t0d_np
        out = []
        for mem, h in ((self._tm[0], self.hg), (self._tm[1], self.hd)):
            um = cp.cuda.UnownedMemory(h.ctypes.data, n, self)
            out.append(cp.ndarray((self.ns, 128), cp.int64, cp.cuda.MemoryPointer(um, 0)))
        self.t0 = tuple(out)
        return self.t0

    # ------------------------------------------------------------------ ring
    def _read_part(self, a, dst, ln, need):
        """one aligned preadv of ln bytes at file offset a into buffer offset dst; at least `need` of them must arrive"""
        mv = memoryview(self.mm)[dst: dst + ln]
        got = os.preadv(self.fd, [mv], a)
        if got < need:
            raise IOError("short O_DIRECT read: %d of %d at %d" % (got, need, a))

    def _read_futs(self, fd_off, n, dst_off):
        """O_DIRECT read of file bytes [fd_off, fd_off+n) so that byte fd_off lands at buffer offset dst_off (same page phase),
        split into CHUNK-sized parallel preadv calls (a deeper queue for the NVMe); returns the futures"""
        a = fd_off - fd_off % ALIGN
        ph = fd_off - a
        ln = _up(ph + n)
        d0 = dst_off - ph
        futs = []
        for o in range(0, ln, self.chunk):
            l = min(self.chunk, ln - o)
            need = max(0, min(l, ph + n - o))
            futs.append(self.pool.submit(self._read_part, a + o, d0 + o, l, need))
        return futs

    def _read(self, fd_off, n, dst_off):
        for f in self._read_futs(fd_off, n, dst_off):
            f.result()

    def _submit(self, ib, e, ent):
        base = self.ring_off + ent * self.ent_bytes
        og = base + int(self.src_g[ib, e]) % ALIGN
        od = base + self.cap_g + int(self.src_d[ib, e]) % ALIGN
        futs = self._read_futs(int(self.src_g[ib, e]), int(self.pg[ib]), og) + self._read_futs(int(self.src_d[ib, e]), int(self.pd[ib]), od)
        return futs, og, od

    def _evict_slot(self, protect_after):
        """a ring entry safe to overwrite: empty first, else the least recently touched one older than `protect_after`"""
        best, bt = -1, None
        for i in range(self.n_ring):
            t = self.ent_touch[i]
            if self.ent_key[i] is None:
                return i
            if t < protect_after and (bt is None or t < bt):
                best, bt = i, t
        return best

    def _fetch(self, ib, e, touch):
        key = (ib, e)
        ent = self._evict_slot(self.visit_no)
        if ent < 0:
            raise RuntimeError("hostcap ring exhausted (%d entries; raise INK2_HOST_RING)" % self.n_ring)
        old = self.ent_key[ent]
        if old is not None:
            if self.ent_fut[ent] is not None:
                for f in self.ent_fut[ent]:
                    f.result()
            self.hg[old[0], old[1]] = SENT
            self.hd[old[0], old[1]] = SENT
            del self.key_ent[old]
        futs, og, od = self._submit(ib, e, ent)
        self.ent_key[ent], self.ent_touch[ent], self.ent_fut[ent] = key, touch, futs
        self.key_ent[key] = ent
        self.hg[ib, e] = -og - 1
        self.hd[ib, e] = -od - 1
        return ent

    # ---------------------------------------------------------------- decode hook
    def enqueue(self, ib, il, ids_dev, live_gu_dev_ptr):
        """capture (or launch) the visit hook on the current stream: D2H of the picks and of the whole live gu table (which
        experts are on the card), then the host function"""
        import cupy as cp
        U = int(ids_dev.shape[0])
        tb = self.ns * 128
        mem = cp.cuda.alloc_pinned_memory(U * 8 + tb * 8)
        host = np.frombuffer(mem, np.int64, U + tb)
        ctx = (ib, il, U, host, mem)
        self.ctxs.append(ctx)
        idx = len(self.ctxs)
        st = cp.cuda.get_current_stream()
        cp.cuda.runtime.memcpyAsync(host.ctypes.data, ids_dev.data.ptr, U * 8, 2, st.ptr)
        cp.cuda.runtime.memcpyAsync(host.ctypes.data + U * 8, live_gu_dev_ptr, tb * 8, 2, st.ptr)
        rc = self._cu.cuLaunchHostFunc(ctypes.c_void_p(st.ptr), ctypes.cast(self._cfn, ctypes.c_void_p), ctypes.c_void_p(idx))
        if rc != 0:
            raise RuntimeError("cuLaunchHostFunc failed: %d" % rc)

    def _callback(self, arg):
        try:
            self.visit(*self.ctxs[int(arg) - 1][:4])
        except Exception:
            self.err = traceback.format_exc()
            traceback.print_exc()

    def recover(self):
        """forget the error and every expert whose read failed: the next pick reads it again"""
        with self.lock:
            self.err = None
            for key, ent in list(self.key_ent.items()):
                if any(f.done() and f.exception() is not None for f in self.ent_fut[ent] or ()):
                    self.hg[key[0], key[1]] = self.hd[key[0], key[1]] = SENT
                    del self.key_ent[key]
                    self.ent_key[ent] = self.ent_fut[ent] = None

    def visit(self, ib, il, U, host):
        t_in = time.perf_counter()
        with self.lock:
            self.visit_no += 1
            V = self.visit_no
            ids = host[:U].copy()
            if os.environ.get('HC_DEBUG'):
                print('hostcap visit', V, ib, il, U, ids[:16].tolist(), flush=True)
            live_all = host[U:U + self.ns * 128].reshape(self.ns, 128)
            live = live_all[ib]
            if il == 0 or il is None:
                self.prev, self.cur = (self.cur if self.cur else self.prev), {}
            uniq = np.unique(ids[ids >= 0])
            waits = []
            for e in uniq:
                e = int(e)
                if self.resident[ib, e] or not self.host_mask[ib, e]:
                    continue
                ent = self.key_ent.get((ib, e))
                if ent is not None:                     # a ring copy exists (maybe still being read)
                    self.ent_touch[ent] = max(self.ent_touch[ent], V)
                    self.stats_["ring_hits"] += 1
                elif live[e] >= 0:                      # on the card: slot_lookup keeps it there (no host copy to fall back on)
                    self.stats_["card_hits"] += 1
                    continue
                else:
                    ent = self._fetch(ib, e, V)
                    self.stats_["sync_reads"] += 1
                waits.append(ent)
            t_w = time.perf_counter()
            for ent in waits:
                for f in self.ent_fut[ent] or ():
                    f.result()
            self.stats_["wait_us"] += int((time.perf_counter() - t_w) * 1e6)
            if os.environ.get("HC_VERIFY"):
                src = np.frombuffer(self.eng.L.mm, np.uint8)
                for e in uniq:
                    e = int(e)
                    if not self.host_mask[ib, e] or (live[e] >= 0 and self.hg[ib, e] == SENT):
                        continue
                    for tab, sr, n in ((self.hg, self.src_g, self.pg), (self.hd, self.src_d, self.pd)):
                        o = -int(tab[ib, e]) - 1
                        ok = np.array_equal(self.buf[o:o + int(n[ib])], src[int(sr[ib, e]):int(sr[ib, e]) + int(n[ib])])
                        if not ok:
                            print("hostcap VERIFY FAIL", V, ib, il, e, "res", bool(self.resident[ib, e]), "off", o, "live", int(live[e]), flush=True)
            if il is not None:
                self.cur[il] = uniq
                self._prefetch(il, V, live_all)
            self.stats_["visit_us"] += int((time.perf_counter() - t_in) * 1e6)
            self.stats_["visits"] += 1

    def _predict(self, il2):
        """experts visit il2 will likely pick: the same block's picks on the previous loop pass (this token) and the previous
        token's picks at this visit"""
        lp = self.eng.s.loop
        core_n = lp.core_end - lp.core_start
        out = []
        if lp.core_start + core_n <= il2 < lp.core_start + core_n * lp.n_loops:      # second pass or later of the core
            c = self.cur.get(il2 - core_n)
            if c is not None:
                out.append(c)
        p = self.prev.get(il2)
        if p is not None and (not out or self.union):
            out.append(p)
        return np.unique(np.concatenate(out)) if out else None

    def _prefetch(self, il, V, live_all):
        eng = self.eng
        for d in range(1, self.lookahead + 1):
            il2 = il + d
            if il2 >= eng.s.n_logical:
                break
            pred = self._predict(il2)
            if pred is None:
                continue
            ib2 = eng.s.loop.logical_to_stored(il2)
            for e in pred:
                e = int(e)
                if self.resident[ib2, e] or not self.host_mask[ib2, e] or live_all[ib2, e] >= 0:
                    continue
                if (ib2, e) in self.key_ent:
                    ent = self.key_ent[(ib2, e)]
                    self.ent_touch[ent] = max(self.ent_touch[ent], V + d)
                    continue
                if self._evict_slot(V) < 0:
                    return
                self._fetch(ib2, e, V + d)
                self.stats_["prefetch_reads"] += 1

    def stats(self):
        return dict(self.stats_, resident=int(self.resident.sum()), ring=self.n_ring, total_mib=self.total >> 20)

    # --------------------------------------------------------------- prefill staging
    def stage_copy(self, ib, miss, which, dst_ptr, per, stream_ptr, memcpy):
        """copy every expert in `miss` (block ib, gu or dn) into the card at dst_ptr + i*per, resident ones straight from the
        arena, SSD ones through the chunk slots (read ahead of the copies). `memcpy(dst, src, n)` enqueues an H2D copy."""
        src = self.src_g if which == 0 else self.src_d
        t0 = self.t0g_np if which == 0 else self.t0d_np
        cap = self.cap_g if which == 0 else self.cap_d
        ssd = [(i, e) for i, e in enumerate(miss) if not self.resident[ib, e]]
        for i, e in enumerate(miss):
            if self.resident[ib, e]:
                memcpy(dst_ptr + i * per, self.base + (-int(t0[ib, e]) - 1), per)
        import cupy as cp
        K = self.n_pf
        if not hasattr(self, "pf_ev"):
            self.pf_ev, self.pf_next = [None] * K, 0
        futs = {}
        def submit(j):
            i, e = ssd[j]
            slot = (self.pf_next + j) % K
            if self.pf_ev[slot] is not None:              # the slot's previous copy (this call's or the last one's) is done
                self.pf_ev[slot].synchronize()
                self.pf_ev[slot] = None
            so = self.pf_off + slot * self.pf_bytes
            off = int(src[ib, e])
            futs[j] = (self._read_futs(off, per, so + off % ALIGN), so + off % ALIGN, slot)
        for j in range(min(K, len(ssd))):
            submit(j)
        for j in range(len(ssd)):
            fl, p, slot = futs.pop(j)
            for f in fl:
                f.result()
            memcpy(dst_ptr + ssd[j][0] * per, self.base + p, per)
            ev = cp.cuda.Event()
            cp.cuda.runtime.eventRecord(ev.ptr, stream_ptr)
            self.pf_ev[slot] = ev
            if j + K < len(ssd):
                submit(j + K)
        self.pf_next = (self.pf_next + len(ssd)) % K
        self.stats_["stage_ssd_experts"] += len(ssd)
