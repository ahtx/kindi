"""Tiered block prefix cache for the Inkling-2 backend.

A prompt is cut into blocks of B tokens (default 1024, kindi/cache.py ``Turns`` convention). Each block is
keyed by the sha1 chain of every token up to the block's end (``Turns._block_keys``): a K/V row depends on all
the tokens before it, so two conversations that share a prefix share the keys of its blocks.

A block holds, for the boundary N = end of the block:
  * the global layers' K/V rows [N-B, N) in the engine's native format (f16 or k8v4);
  * a checkpoint of the state that is NOT a prefix: every sliding-window layer's whole ring (swa+VERIFY_ROWS-1
    rows, physical order, position N % cap) and the four short-conv histories (kconv/vconv/pconv/mconv).
The checkpoint is captured from the live engine right after the prefill window that ends at N (windows are cut
at block boundaries, so no extra forward pass is needed).

Tiers: GPU active state (the engine) > host RAM (``ram_mb``) > NVMe (one .npz per block, ``disk_mb``, written by a
background thread, survives restarts). A lookup returns the longest chain of stored blocks of ANY earlier
conversation. Every directory is named by a fingerprint of everything that changes the stored bytes (model file,
KV format, numerics flags, CONV_CACHE_NUMERICS_VERSION, format version); engine source text is NOT hashed, so
unrelated code changes keep the cache; a different fingerprint is never read.

Policy (deterministic; tiers never change what a restore returns, only how fast):
  * A CONVERSATION is the chain of block keys of a token sequence (keys are prefix hashes, so conversations share
    prefix blocks). It is named by its last key and carries blocks, bytes, hits (exponentially decayed, half-life
    1 h), last_used and the restore time it saved. longest() adopts the chain it restores as the active
    conversation; put(key, arr, parent=) extends the conversation that ends at `parent` (the key of the block before it;
    None for block 0), making it the active one, so the chain is exact however the request got its engine state (a
    parked or active state never calls longest()). A put without `parent` extends whatever longest() adopted last. The active conversation is never
    evicted from either tier. Blocks in two conversations are ref-counted: a block leaves RAM / disk only when no
    resident / tracked conversation needs it.
  * RAM is managed per conversation, all-or-nothing, and is scan-resistant. A chain longer than the RAM budget is
    restored read-through from disk and NOT promoted (it would only flush the hot small conversations). A chain
    that fits is promoted whole after a restore, evicting the lowest-value resident conversations, value =
    (decayed hits x blocks x (disk_ms - ram_ms)) / bytes, but only ones worth no more than the candidate. put()
    uses the same contest, so a new conversation earns RAM by being hit; one that outgrows RAM drops to disk-only.
  * Disk is bounded by ``disk_mb`` (and the volume's free space minus min_free). Sibling fingerprint dirs under the
    cache root can never be read again: they count against the budget and are deleted oldest-first, only when
    space is needed (never at startup, never the current dir, only plain 16-hex dirs holding nothing but
    .npz/.tmp). Then whole cold conversations go (least recently used first); shared prefixes survive while any
    other conversation holds them, so no chain is left with a hole (longest() stops at the first missing block).
    Blocks of a pre-existing disk dir start as one-block conversations (their chain is not on disk) ordered by
    file mtime, and are regrouped into their chain by the first request that restores it.
  * Sizes: resolve_limits(): explicit env/config win, else RAM = min(4 GiB, 25% of MemAvailable) (0 = off if <256
    MiB), disk = min(64 GiB, 50% of the volume's free space).
"""
import atexit
import collections
import hashlib
import json
import os
import re
import shutil
import threading
import time

import numpy as np

FORMAT_VERSION = 1
# Bump this whenever a code change alters the NUMERICS of cached state (K/V rows, ring or conv histories):
# kernel math in attention/K-V projection/norm/rope/conv/quantize paths or the dense/MoE layers feeding them,
# KV quantization, or prefill order/precision. Do NOT bump for refactors, scheduling, caching, MoE expert
# placement, serving or tooling changes. A bump orphans every stored block (they are rebuilt on demand).
CONV_CACHE_NUMERICS_VERSION = 1
CONVS = ("kconv", "vconv", "pconv", "mconv")
_INFER = object()      # put(): no parent given


def chain_keys(tokens, B):
    """sha1 chain over the tokens, one key per full block (same scheme as cache.Turns._block_keys)."""
    T = np.asarray(tokens, dtype=np.int32)
    h, out = hashlib.sha1(), []
    for i in range(len(T) // B):
        h.update(T[i * B:(i + 1) * B].tobytes())
        out.append(h.copy().hexdigest()[:24])
    return out


def _file_sig(path):
    """size + sha256 of the first and last MiB: identifies a model file without reading it all."""
    st = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        if st.st_size > 2 << 20:
            f.seek(st.st_size - (1 << 20))
            h.update(f.read(1 << 20))
    return "%d-%s" % (st.st_size, h.hexdigest()[:16])


def fingerprint(eng, model_path, B, extra=None):
    """16 hex digits over everything that decides the bytes (and their meaning) of a stored block: model file
    identity (the GGUF carries rope/position settings), KV format and caps, block size, numerics env/flags and
    CONV_CACHE_NUMERICS_VERSION. The engine source text is deliberately not part of it."""
    import sys
    mod = sys.modules[type(eng).__module__]
    env = os.environ.get
    d = {"format": FORMAT_VERSION, "numerics": CONV_CACHE_NUMERICS_VERSION, "block": int(B),
         "model": os.path.basename(model_path or "") + ":" + (_file_sig(model_path) if model_path and os.path.exists(model_path) else "none"),
         "kv_format": str(eng.kv_format), "kv_caps": [int(c) for c in eng.kv_caps],
         "nat": bool(getattr(eng, "nat", None)), "native_dense": bool(getattr(getattr(eng, "L", None), "native_dense", None)),
         "prefill_gemm": bool(getattr(eng, "prefill_gemm", None)), "prefill_attn": bool(getattr(eng, "prefill_attn", None)),
         "dp4a": env("INK2_DP4A", ""), "dp4a_x2": env("INK2_DP4A_X2", ""), "dp4a_parts": env("INK2_DP4A_PARTS", ""),
         "req4_dense": env("INK2_REQ4_DENSE", ""), "req4_head": env("INK2_REQ4_HEAD", ""), "req4_experts": env("INK2_REQ4_EXPERTS", ""),
         "route_exp": env("INK2_ROUTE_EXP", ""), "prefill_attn_kv": env("INK2_PREFILL_ATTN_KV", ""),
         "verify_rows": int(getattr(mod, "VERIFY_ROWS", 0))}
    if getattr(mod, "PREFILL_DENSE_GEMM", False):      # fp32-sgemm dense projections change prefill-window numerics; absent when off, so older caches stay valid
        d["dense_gemm_min"] = int(getattr(mod, "PREFILL_DENSE_GEMM_MIN", 2))
        d["dense_gemm_chunk"] = int(getattr(mod, "PREFILL_DENSE_GEMM_CHUNK", 128))
    if getattr(mod, "PREFILL_ATTN_DP4A", False):          # int8 dp4a QK + split-K prefill window attention (k8v4 only) changes prefill K/V numerics; absent when off
        d["prefill_attn_dp4a"] = [int(getattr(mod, "PREFILL_ATTN_TILES", 256)), int(getattr(mod, "PREFILL_ATTN_SPLITS", 0))]
    elif getattr(mod, "PREFILL_ATTN_SPLIT", False):
        d["prefill_attn_split"] = [int(getattr(mod, "PREFILL_ATTN_TILES", 256)), int(getattr(mod, "PREFILL_ATTN_SPLITS", 0))]
    if getattr(eng, "decode_splitkv", False):         # split-KV decode attention changes the summation order of decode-written KV; absent when off
        d["decode_splitkv"] = True
    if getattr(eng, "route_mode", "off") != "off":     # decode-only routing trim changes decode-written KV; absent when off
        d["route_mode"] = str(eng.route_mode)
    # where prompt windows start and end changes what they write; absent at the defaults, so existing blocks stay valid
    for name, default in (("INK2_PREFILL_ROWS", ""), ("INK2_STAGE_MIN", "48"), ("INK2_PREFILL_CHUNK", "1"),
                          ("INK2_PREFILL_TILED", "1"), ("INK2_BLOCK_UNSPLIT", "1")):
        if env(name, default) not in (default, ""):
            d[name] = env(name)
    from . import exact as inkling2_exact
    if inkling2_exact.STATE["exact"]:                  # exact mode never shares blocks with another mode, whatever else is hashed; absent when off, so the default fingerprint is unchanged
        d["exact"] = True
    d.update(extra or {})
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _layers(eng):
    """(global layer ids, ring layer ids)"""
    ring = [il for il in range(len(eng.kv_caps)) if eng.s.swa_pattern[il]]
    return [il for il in range(len(eng.kv_caps)) if il not in ring], ring


def _kv_views(eng, slot=0):
    ks = [a[slot] for a in eng.bk] if hasattr(eng, "bk") else eng.k
    vs = [a[slot] for a in eng.bv] if hasattr(eng, "bv") else eng.v
    return ks, vs


def _conv_views(eng, key, slot=0):
    return ([a[slot] for a in getattr(eng, "b" + key)] if hasattr(eng, "b" + key) else getattr(eng, key))


def _host(eng, a):
    return np.array(eng.xp.asnumpy(a) if eng.xp is not np else a, copy=True)


def capture_block(eng, b, B):
    """Host copy of block b (rows [b*B, (b+1)*B)) plus the boundary checkpoint. The engine must be at
    position (b+1)*B."""
    glob, ring = _layers(eng)
    ks, vs = _kv_views(eng)
    lo, hi = b * B, (b + 1) * B
    arr = {}
    for il in glob:
        arr["gk%d" % il] = _host(eng, ks[il][lo:hi])
        arr["gv%d" % il] = _host(eng, vs[il][lo:hi])
    for il in ring:
        arr["rk%d" % il] = _host(eng, ks[il])
        arr["rv%d" % il] = _host(eng, vs[il])
    for key in CONVS:
        for i, a in enumerate(_conv_views(eng, key)):
            arr["%s%d" % (key, i)] = _host(eng, a)
    return arr


def capture_tail(eng):
    """Host copy of the state that is NOT a prefix (every ring + the four conv histories) at the engine's
    current position, plus that position. Global-layer rows need no copy: decode only appends past it."""
    glob, ring = _layers(eng)
    ks, vs = _kv_views(eng)
    arr = {}
    for il in ring:
        arr["rk%d" % il] = _host(eng, ks[il])
        arr["rv%d" % il] = _host(eng, vs[il])
    for key in CONVS:
        for i, a in enumerate(_conv_views(eng, key)):
            arr["%s%d" % (key, i)] = _host(eng, a)
    return {"pos": eng._position(0), "arr": arr}


def rewind_tail(eng, ck):
    """Put the engine back at ck's position: rings and convs come from the copy; the global rows [0, pos) are
    still the ones written then (a later decode only appended rows at positions >= pos)."""
    glob, ring = _layers(eng)
    ks, vs = _kv_views(eng)
    arr, p = ck["arr"], int(ck["pos"])
    for il in ring:
        eng._put(ks[il], arr["rk%d" % il], eng.xp)
        eng._put(vs[il], arr["rv%d" % il], eng.xp)
    for key in CONVS:
        for i, a in enumerate(_conv_views(eng, key)):
            eng._put(a, arr["%s%d" % (key, i)], eng.xp)
    if hasattr(eng, "bpos_dev"):
        eng.bpos_dev[0] = p
    eng.pos = p
    if hasattr(eng, "gpos"):
        eng.gpos = p
    if hasattr(eng, "pos_dev"):
        eng.pos_dev[0] = p
    return p


def checkpoint_bytes(arr):
    return sum(a.nbytes for k, a in arr.items() if not k.startswith(("gk", "gv")))


def restore_blocks(eng, blocks, B):
    """Reset the engine and install the chain of blocks: global rows 0..N, rings/convs from the last block."""
    glob, ring = _layers(eng)
    N = len(blocks) * B
    st = {"pos": N, "slot": 0, "kv_format": eng.kv_format, "logits": None, "k": [None] * len(eng.kv_caps),
          "v": [None] * len(eng.kv_caps)}
    for il in glob:
        st["k"][il] = np.concatenate([b["gk%d" % il] for b in blocks])
        st["v"][il] = np.concatenate([b["gv%d" % il] for b in blocks])
    last = blocks[-1]
    for il in ring:
        st["k"][il], st["v"][il] = last["rk%d" % il], last["rv%d" % il]
    for key in CONVS:
        st[key] = [last["%s%d" % (key, i)] for i in range(len(_conv_views(eng, key)))]
    eng.reset()
    eng.restore(st)
    return N




# ---- sizing -----------------------------------------------------------------------------------------------------
RAM_SUGGEST_CAP_MB = 4096        # RAM tier suggestion: min(this, 25% of MemAvailable) ...
RAM_SUGGEST_MIN_MB = 256         # ... and 0 (tier off) when that is below this (fewer than ~3 blocks)
DISK_SUGGEST_CAP_MB = 65536      # disk tier suggestion: min(this, 50% of the cache volume's free space)
DISK_MS, RAM_MS = 73.0, 6.0      # measured per-block (~80 MB) restore cost, disk vs RAM; used by the value policy
HALF_LIFE_S = 3600.0             # hit weight halves every hour


def mem_available_mb(path="/proc/meminfo"):
    try:
        with open(path) as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def suggest_ram_mb(avail_mb):
    mb = int(min(RAM_SUGGEST_CAP_MB, avail_mb * 0.25))
    return mb if mb >= RAM_SUGGEST_MIN_MB else 0


def suggest_disk_mb(free_mb):
    return int(min(DISK_SUGGEST_CAP_MB, free_mb * 0.5))


def _free_mb(root, usage=shutil.disk_usage):
    p = os.path.expanduser(root or ".")
    while p and not os.path.exists(p):
        q = os.path.dirname(p)
        if q == p:
            break
        p = q
    try:
        return usage(p or ".").free >> 20
    except OSError:
        return 0


def _pick(*vals):
    for src, v in vals:
        if v is not None and str(v).strip() != "":
            try:
                return int(str(v).strip()), src
            except ValueError:
                continue
    return None, "default"


def resolve_limits(root, env_ram=None, cfg_ram=None, env_disk=None, cfg_disk=None,
                   meminfo="/proc/meminfo", usage=shutil.disk_usage):
    """Tier budgets: explicit env, then config, else a suggestion (RAM: min(4096 MB, 25% of MemAvailable now),
    0 = RAM tier off when low; disk: min(65536 MB, 50% of the cache volume's free space)). Returns
    {"ram"|"disk": {"mb", "suggested_mb", "source": default|config|env}}."""
    sug = {"ram": suggest_ram_mb(mem_available_mb(meminfo)), "disk": suggest_disk_mb(_free_mb(root, usage))}
    out = {}
    for name, e, c in (("ram", env_ram, cfg_ram), ("disk", env_disk, cfg_disk)):
        v, src = _pick(("env", e), ("config", c))
        out[name] = {"mb": sug[name] if v is None else max(0, v), "suggested_mb": sug[name], "source": src}
    return out


class _Conv(object):
    """One conversation: the chain of block keys of a token sequence (keys[-1] identifies it)."""
    __slots__ = ("keys", "hits", "w", "t_w", "last_used", "saved_s", "in_ram", "closed", "legacy")

    def __init__(self, keys, now, legacy=False):
        self.keys, self.hits, self.w, self.t_w, self.last_used = list(keys), 0, 0.0, now, now
        self.saved_s, self.in_ram, self.closed, self.legacy = 0.0, False, False, legacy


_HEX16 = re.compile(r"^[0-9a-f]{16}$")


class BlockStore(object):
    """Conversation-aware RAM + disk tiers of blocks under ``root/<fingerprint>/``. Thread-safe; disk writes are
    asynchronous. See the module docstring for the policy."""

    def __init__(self, root, fp, B, ram_bytes, disk_bytes, log=print, min_free=1 << 30, sizing=None, clock=None,
                 half_life=HALF_LIFE_S, ms=(DISK_MS, RAM_MS)):
        self.B, self.fp, self.log = int(B), fp, log
        self.ram_limit, self.disk_limit0, self.min_free = int(ram_bytes), int(disk_bytes), int(min_free)
        self.sizing = sizing or {"ram": {"suggested_mb": self.ram_limit >> 20, "source": "config"},
                                 "disk": {"suggested_mb": self.disk_limit0 >> 20, "source": "config"}}
        self.clock, self.half_life, self.disk_ms, self.ram_ms = clock or time.time, float(half_life), ms[0], ms[1]
        self.root = os.path.expanduser(root) if root else None
        self.dir = os.path.join(self.root, fp) if root else None
        self.lock = threading.RLock()
        self.ram = {}                              # key -> {name: ndarray}, only blocks held by a resident conversation
        self.ram_bytes = 0
        self.inflight = {}                         # key -> arrays queued for the disk writer (still readable)
        self.disk = collections.OrderedDict()      # key -> bytes on disk
        self.disk_bytes = 0
        self.size = {}                             # key -> bytes (RAM size, else file size)
        self.convs = {}                            # tip key -> _Conv
        self.refs_ram, self.refs_disk = {}, {}     # key -> number of (RAM-resident | all) conversations holding it
        self.active = None                         # the conversation of the current request: never evicted
        self.stale, self.stale_bytes = [], 0       # [(mtime, name, path, bytes)] oldest first
        self.queue = collections.deque()
        self.pending = 0
        self.cv = threading.Condition(self.lock)
        self.stats = {"hits": 0, "tokens_reused": 0, "blocks_saved": 0, "ram_hits": 0, "disk_hits": 0,
                      "rejected": 0, "restore_s_ram": 0.0, "restore_s_disk": 0.0, "blocks_restored": 0,
                      "blocks_restored_disk": 0, "blocks_restored_ram": 0, "read_through": 0,
                      "blocks_read_through": 0, "ram_evictions": 0, "disk_evictions": 0,
                      "stale_reclaimed_bytes": 0, "restore_s_saved_est": 0.0}
        if self.dir:
            try:
                os.makedirs(self.dir, exist_ok=True)
                files = []
                for n in os.listdir(self.dir):
                    p = os.path.join(self.dir, n)
                    if n.endswith(".npz"):
                        files.append((os.path.getmtime(p), n[:-4], os.path.getsize(p)))
                    elif n.endswith(".tmp"):
                        os.unlink(p)
                for mt, k, sz in sorted(files):
                    # chains are not recorded in the files: every block starts as a one-block conversation (coldest
                    # first by mtime) and is regrouped into its chain by the first request that restores it
                    self.disk[k] = sz
                    self.disk_bytes += sz
                    self.size[k] = sz
                    c = _Conv([k], mt, legacy=True)
                    self.convs[k] = c
                    self.refs_disk[k] = 1
            except OSError as e:
                log("conversation block cache: disk tier off (%s)" % e)
                self.dir = None
        if self.dir:
            try:
                self._scan_stale()
            except OSError as e:
                log("conversation block cache: stale-dir scan failed (%s)" % e)
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name="kindi-block-writer")
        self._writer.start()
        if self.dir:
            atexit.register(self.flush, 15)         # a restart keeps what the last turn stored

    # ---- stale fingerprint directories
    def _scan_stale(self):
        """Sibling fingerprint dirs hold blocks that can never be read again. Only plain 16-hex dirs holding
        nothing but .npz/.tmp files are candidates; anything else under the root is not ours and is ignored."""
        self.stale, self.stale_bytes = [], 0
        for n in os.listdir(self.root):
            p = os.path.join(self.root, n)
            if n == self.fp or not _HEX16.match(n) or os.path.islink(p) or not os.path.isdir(p):
                continue
            try:
                ents = list(os.scandir(p))
                if any(not (e.is_file(follow_symlinks=False) and e.name.endswith((".npz", ".tmp"))) for e in ents):
                    continue
                sz = sum(e.stat().st_size for e in ents)
                if sz > 0:
                    self.stale.append((os.stat(p).st_mtime, n, p, sz))
                    self.stale_bytes += sz
            except OSError:
                continue
        self.stale.sort()

    def _reclaim_stale_one(self):
        """Delete the oldest stale dir (outside the lock for the unlink). False when none is left."""
        with self.lock:
            if not self.stale:
                return False
            mt, n, p, sz = self.stale.pop(0)
            self.stale_bytes -= sz
        ok = (n != self.fp and _HEX16.match(n) and not os.path.islink(p)
              and os.path.realpath(os.path.dirname(p)) == os.path.realpath(self.root))
        if ok:
            try:
                shutil.rmtree(p)
                with self.lock:
                    self.stats["stale_reclaimed_bytes"] += sz
                self.log("conversation block cache: reclaimed stale fingerprint dir %s (%.1f MiB)" % (n, sz / 1048576.0))
            except OSError as e:
                self.log("conversation block cache: could not reclaim %s: %s" % (n, e))
        return True

    # ---- budgets
    def _free(self):
        try:
            return shutil.disk_usage(self.dir).free
        except OSError:
            return None

    def disk_limit(self):
        """the configured budget, held below what the filesystem can give (this volume is often nearly full)"""
        if not self.dir:
            return 0
        free = self._free()
        if free is None:
            return 0
        return max(0, min(self.disk_limit0, self.disk_bytes + free - self.min_free))

    def _fits(self, sz):
        """room for sz more bytes: our files + stale dirs within the budget, and the volume keeps min_free"""
        free = self._free()
        if free is None:
            return False
        return (self.disk_bytes + self.stale_bytes + sz <= self.disk_limit0) and sz <= free - self.min_free

    def has(self, key):
        with self.lock:
            return self._present(key)

    def _present(self, key):
        return key in self.ram or key in self.inflight or key in self.disk

    # ---- value policy
    def _decayed(self, c, now):
        return c.w * 0.5 ** (max(0.0, now - c.t_w) / self.half_life)

    def _cbytes(self, c):
        return sum(self.size.get(k, 0) for k in c.keys)

    def _value(self, c, now):
        """(decayed hits x blocks x (disk_ms - ram_ms)) / bytes : restore time RAM residency saves per byte"""
        return self._decayed(c, now) * len(c.keys) * (self.disk_ms - self.ram_ms) / max(1, self._cbytes(c))

    def _hit(self, c, now):
        c.w, c.t_w, c.last_used = self._decayed(c, now) + 1.0, now, now
        c.hits += 1

    def _victim(self, exclude, now):
        best = None
        for c in self.convs.values():
            if c.in_ram and c is not exclude and c is not self.active:
                key = (self._value(c, now), c.last_used, c.keys[-1])
                if best is None or key < best[0]:
                    best = (key, c)
        return best[1] if best else None

    # ---- conversation bookkeeping (lock held)
    def _unhold_keys(self, keys, free=True):
        for k in keys:
            r = self.refs_ram.get(k, 0) - 1
            if r > 0:
                self.refs_ram[k] = r
                continue
            self.refs_ram.pop(k, None)
            a = self.ram.get(k) if free else None
            if a is not None:
                del self.ram[k]
                self.ram_bytes -= sum(x.nbytes for x in a.values())

    def _unhold_ram(self, c, free=True):
        self._unhold_keys(c.keys, free)
        c.in_ram = False

    def _sweep(self, keys):
        for k in keys:
            if k in self.ram and self.refs_ram.get(k, 0) <= 0:
                self.ram_bytes -= sum(x.nbytes for x in self.ram.pop(k).values())

    def _delete_block(self, k):
        a = self.ram.pop(k, None)
        if a is not None:
            self.ram_bytes -= sum(x.nbytes for x in a.values())
        self.inflight.pop(k, None)
        self.size.pop(k, None)
        s = self.disk.pop(k, None)
        if s is not None:
            self.disk_bytes -= s
            try:
                os.unlink(self._path(k))
            except OSError:
                pass

    def _unref_disk(self, keys):
        for k in keys:
            r = self.refs_disk.get(k, 0) - 1
            if r > 0:
                self.refs_disk[k] = r
            else:
                self.refs_disk.pop(k, None)
                self._delete_block(k)

    def _drop_conv(self, c):
        if self.convs.get(c.keys[-1]) is c:
            del self.convs[c.keys[-1]]
        if c.in_ram:
            self._unhold_ram(c)
        self._unref_disk(c.keys)
        c.keys = []

    def _absorb(self, c, o):
        """c covers every block of o: inherit o's record, release o without deleting any block"""
        now = self.clock()
        if self.convs.get(o.keys[-1]) is o:
            del self.convs[o.keys[-1]]
        c.w, c.t_w = self._decayed(c, now) + self._decayed(o, now), now
        c.hits, c.saved_s, c.last_used = c.hits + o.hits, c.saved_s + o.saved_s, max(c.last_used, o.last_used)
        if o.in_ram:
            self._unhold_ram(o, free=False)
        for k in o.keys:                       # c holds them too, so no count reaches 0
            self.refs_disk[k] = self.refs_disk.get(k, 1) - 1
        self._sweep(o.keys)

    def _adopt(self, chain):
        """The conversation record for a restored chain (chain is a prefix chain: its tip names it)."""
        c = self.convs.get(chain[-1])
        if c is not None and c.keys == chain:
            return c
        c = _Conv(chain, self.clock())
        for k in chain:
            self.refs_disk[k] = self.refs_disk.get(k, 0) + 1
        inchain = set(chain)
        olds = [o for k in chain for o in (self.convs.get(k),) if o is not None and all(x in inchain for x in o.keys)]
        for o in olds:
            self._absorb(c, o)
        self.convs[chain[-1]] = c
        return c

    def _extend(self, c, key):
        if c.keys and self.convs.get(c.keys[-1]) is c:
            del self.convs[c.keys[-1]]
        c.keys.append(key)
        self.refs_disk[key] = self.refs_disk.get(key, 0) + 1
        o = self.convs.get(key)
        if o is not None and o is not c:
            self._absorb(c, o)
        self.convs[key] = c

    def _truncate(self, c, idx):
        """cut conversation c before block idx (those blocks lost): no hole is ever left behind"""
        gone = c.keys[idx:]
        if self.convs.get(c.keys[-1]) is c:
            del self.convs[c.keys[-1]]
        if c.in_ram:
            self._unhold_keys(gone)
        c.keys = c.keys[:idx]
        self._unref_disk(gone)
        if c.keys:
            self.convs[c.keys[-1]] = c
        else:
            c.in_ram = False

    def _forget_key(self, key):
        """a damaged block: every conversation containing it ends just before it"""
        for c in list(self.convs.values()):
            if key in c.keys:
                self._truncate(c, c.keys.index(key))
                c.closed = c.closed or c is self.active

    def _evict_ram(self, v):
        self.stats["ram_evictions"] += 1
        if self.dir:
            self._unhold_ram(v)
        else:                                   # no disk behind it: the conversation is gone
            self._drop_conv(v)

    def _plan(self, c, need, cv, compare, now, refs):
        """Victims (cheapest first) whose eviction frees ``need`` bytes of RAM; None if impossible or if one is
        worth more than the candidate (value cv). Nothing is evicted by a plan that fails."""
        cands = sorted(((self._value(v, now), v.last_used, v.keys[-1], v) for v in self.convs.values()
                        if v.in_ram and v is not c and v is not self.active), key=lambda t: t[:3])
        free, plan = self.ram_limit - self.ram_bytes, []
        for val, _, _, v in cands:
            if free >= need:
                break
            if compare and val > cv:
                return None
            for k in v.keys:
                refs[k] = refs.get(k, 0) - 1
                if refs[k] <= 0 and k in self.ram:
                    free += sum(x.nbytes for x in self.ram[k].values())
            plan.append(v)
        return plan if free >= need else None

    def _promote(self, c, arrs, compare, now):
        """Make conversation c RAM-resident as a whole (arrs holds the arrays of its blocks not in RAM). Evicts the
        lowest-value other conversations, but only ones worth no more than c. False: c stays disk-only."""
        if c.in_ram:
            return True
        if self._cbytes(c) > self.ram_limit:
            return False
        missing = [k for k in c.keys if k not in self.ram]
        if any(k not in arrs for k in missing):
            return False
        need = sum(x.nbytes for k in missing for x in arrs[k].values())
        refs = dict(self.refs_ram)
        for k in c.keys:                        # c itself holds what it needs: victims cannot free those blocks
            refs[k] = refs.get(k, 0) + 1
        plan = self._plan(c, need, self._value(c, now), compare, now, refs)
        if plan is None:
            return False
        for v in plan:
            self._evict_ram(v)
        for k in c.keys:
            self.refs_ram[k] = self.refs_ram.get(k, 0) + 1
        for k in missing:
            self.ram[k] = arrs[k]
            self.ram_bytes += sum(x.nbytes for x in arrs[k].values())
        c.in_ram = True
        return True

    def _ram_extend(self, c, key, arr, now):
        """a resident conversation grows by one block (key not yet appended); False: it left the RAM tier"""
        n = sum(x.nbytes for x in arr.values())
        if self._cbytes(c) + n <= self.ram_limit:
            if key in self.ram:
                self.refs_ram[key] = self.refs_ram.get(key, 0) + 1
                return True
            plan = self._plan(c, n, self._value(c, now), True, now, dict(self.refs_ram))
            if plan is not None:
                for v in plan:
                    self._evict_ram(v)
                self.ram[key] = arr
                self.ram_bytes += n
                self.refs_ram[key] = self.refs_ram.get(key, 0) + 1
                return True
        self._unhold_ram(c)                      # outgrew the tier (or lost the value contest): disk only from here
        return False

    # ---- writes
    def _conv_ending_at(self, parent, now):
        """The conversation whose chain ends at block `parent` (None: a chain that starts here), made the active one.
        The caller knows the chain exactly (it is the key before the block it stores), so no inference from the order
        of longest()/put() calls is needed: a request that continued a parked or active engine state never called
        longest(), and the store's active conversation may then be another one."""
        c = self.active
        if c is not None and (c.keys[-1] if c.keys else None) == parent:
            return c
        if parent is None or not self._present(parent):
            c = _Conv([], now)                      # a chain that starts at this block (or whose parent was never stored)
        else:
            c = self.convs.get(parent)              # a conversation that ends exactly there
            if c is None:
                for o in self.convs.values():       # inside a longer one: fork, the new conversation shares the prefix
                    if parent in o.keys:
                        c = self._adopt(o.keys[:o.keys.index(parent) + 1])
                        break
                else:
                    c = self._adopt([parent])       # a block of a conversation this process never saw whole
        self.active = c
        return c

    def put(self, key, arr, parent=_INFER):
        """A block of the active conversation (a checkpoint the engine just produced). `parent` is the key of the
        block before it (None for block 0): the block extends the conversation that ends at `parent`. Without it
        (the legacy call) the block extends whatever conversation the last longest() adopted."""
        n = sum(a.nbytes for a in arr.values())
        with self.cv:
            now = self.clock()
            if parent is not _INFER:
                c = self._conv_ending_at(parent, now)
            else:
                c = self.active
                if c is None:
                    c = self.active = _Conv([], now)
            if c.closed:
                return
            known = self._present(key)
            if key in c.keys:
                return
            if not known:
                self.size[key] = n
                self.stats["blocks_saved"] += 1
            if c.in_ram:
                self._ram_extend(c, key, arr, now)
            self._extend(c, key)
            if not c.in_ram and len(c.keys) == 1:
                self._promote(c, {key: arr}, True, now)
            if not known and self.dir:
                self.inflight[key] = arr
                self.queue.append((key, arr))
                self.pending += 1
                self.cv.notify()
            elif not known and key not in self.ram:        # RAM-only store and it did not fit
                self._truncate(c, len(c.keys) - 1)
                c.closed = True
                self.size.pop(key, None)

    def _path(self, key):
        return os.path.join(self.dir, key + ".npz")

    def _write_loop(self):
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                key, arr = self.queue.popleft()
            self._write(key, arr)
            with self.cv:
                if self.inflight.get(key) is arr:
                    del self.inflight[key]
                self.pending -= 1
                self.cv.notify_all()

    def _write(self, key, arr):
        try:
            hdr = np.frombuffer(json.dumps({"fp": self.fp, "format": FORMAT_VERSION, "key": key, "B": self.B}).encode(), np.uint8)
            tmp = os.path.join(self.dir, key + ".tmp")
            with open(tmp, "wb") as f:
                np.savez(f, __hdr=hdr, **arr)
            sz = os.path.getsize(tmp)
            free = self._free()
            if free is None or sz > self.disk_limit0 or sz > free + self.disk_bytes + self.stale_bytes - self.min_free:
                os.unlink(tmp)
                self._reject(key)
                return
            while True:                                   # stale fingerprint dirs go first, oldest first
                with self.lock:
                    if self._fits(sz) or not self.stale:
                        break
                self._reclaim_stale_one()
            with self.lock:
                if self.refs_disk.get(key, 0) <= 0:       # its conversation was dropped meanwhile
                    os.unlink(tmp)
                    return
                while not self._fits(sz):                 # then whole cold conversations, never one holding this block
                    cold = [c for c in self.convs.values() if c is not self.active and key not in c.keys]
                    if not cold:
                        break
                    v = min(cold, key=lambda c: (c.last_used, c.keys[-1]))
                    self.stats["disk_evictions"] += 1
                    self._drop_conv(v)
                if not self._fits(sz):
                    os.unlink(tmp)
                    self._reject(key)
                    return
                os.replace(tmp, self._path(key))
                self.disk[key] = sz
                self.disk_bytes += sz
        except Exception as e:  # noqa: BLE001 - the cache is an optimisation
            self.log("conversation block cache: write failed: %s" % e)
            try:
                os.unlink(os.path.join(self.dir, key + ".tmp"))
            except OSError:
                pass

    def _reject(self, key):
        """a block that cannot be stored: its conversation(s) end before it (later blocks would be unreachable)"""
        with self.lock:
            for c in list(self.convs.values()):
                if key in c.keys:
                    self._truncate(c, c.keys.index(key))
                    c.closed = True

    def flush(self, timeout=60):
        """wait until the writer has drained (tests, shutdown)"""
        t0 = time.time()
        with self.cv:
            while self.pending and time.time() - t0 < timeout:
                self.cv.wait(0.05)

    # ---- reads
    def _load(self, key):
        p = self._path(key)
        try:
            with np.load(p) as z:
                hdr = json.loads(bytes(z["__hdr"]))
                if hdr.get("fp") != self.fp or hdr.get("format") != FORMAT_VERSION or hdr.get("key") != key:
                    raise ValueError("stale block")
                return {k: z[k] for k in z.files if k != "__hdr"}
        except Exception as e:  # noqa: BLE001 - a damaged, half-written or stale file is dropped
            self.log("conversation block cache: dropping %s (%s)" % (key, e))
            with self.lock:
                self.stats["rejected"] += 1
                self._forget_key(key)
                s = self.disk.pop(key, None)
                if s is not None:
                    self.disk_bytes -= s
                self.refs_disk.pop(key, None)
                self.size.pop(key, None)
            try:
                os.unlink(p)
            except OSError:
                pass
            return None

    def longest(self, tokens, max_tokens):
        """The longest stored chain for ``tokens`` using at most ``max_tokens`` tokens: a list of blocks."""
        keys = chain_keys(tokens[:max_tokens], self.B)
        n = 0
        with self.lock:
            while n < len(keys) and self._present(keys[n]):
                n += 1
        out, done, t_ram, t_disk, n_disk = [], [], 0.0, 0.0, 0
        loaded = {}
        for k in keys[:n]:
            t0 = time.time()
            with self.lock:
                a = self.ram.get(k)
                if a is None:
                    a = self.inflight.get(k)
            if a is None:
                a = self._load(k)
                if a is None:
                    break
                n_disk += 1
                loaded[k] = a
                t_disk += time.time() - t0
            else:
                t_ram += time.time() - t0
            out.append(a)
            done.append(k)
        with self.lock:
            now = self.clock()
            if done:
                c = self._adopt(done)
                self._hit(c, now)
                saved = (len(done) - n_disk) * self._saving_per_block()
                c.saved_s += saved
                self.stats["restore_s_saved_est"] += saved
                if not c.in_ram:
                    self.active = c                 # the old active conversation becomes evictable now
                    arrs = dict(zip(done, out))
                    if not self._promote(c, arrs, True, now):
                        self.stats["read_through"] += 1
                        self.stats["blocks_read_through"] += n_disk
                for k in done:
                    if k in self.disk:
                        self.disk.move_to_end(k)
                self.active = c
            else:
                self.active = _Conv([], now)
            s = self.stats
            if done:
                s["hits"] += 1
                s["tokens_reused"] += len(out) * self.B
                s["blocks_restored"] += len(out)
                s["blocks_restored_disk"] += n_disk
                s["blocks_restored_ram"] += len(out) - n_disk
                s["disk_hits" if n_disk else "ram_hits"] += 1
                s["restore_s_ram"] += t_ram
                s["restore_s_disk"] += t_disk
        if self.dir:
            for k in done:
                try:
                    os.utime(self._path(k))
                except OSError:
                    pass
        return out

    def _saving_per_block(self):
        s = self.stats
        d = s["restore_s_disk"] / s["blocks_restored_disk"] if s["blocks_restored_disk"] else self.disk_ms / 1000.0
        r = s["restore_s_ram"] / s["blocks_restored_ram"] if s["blocks_restored_ram"] else self.ram_ms / 1000.0
        return max(0.0, d - r)

    def health(self):
        with self.lock:
            sz, mb = self.sizing, 1048576.0
            return dict(self.stats, block_tokens=self.B, blocks_ram=len(self.ram), blocks_disk=len(self.disk),
                        ram_mb=round(self.ram_bytes / mb, 1), disk_mb=round(self.disk_bytes / mb, 1),
                        ram_limit_mb=self.ram_limit >> 20, disk_limit_mb=self.disk_limit() >> 20,
                        ram_suggested_mb=sz["ram"]["suggested_mb"], ram_source=sz["ram"]["source"],
                        ram_effective_mb=self.ram_limit >> 20,
                        disk_suggested_mb=sz["disk"]["suggested_mb"], disk_source=sz["disk"]["source"],
                        disk_effective_mb=self.disk_limit() >> 20,
                        conversations=len(self.convs), conversations_ram=sum(1 for c in self.convs.values() if c.in_ram),
                        conversations_disk=len(self.convs) if self.dir else 0,
                        conversations_legacy=sum(1 for c in self.convs.values() if c.legacy),
                        stale_dirs=len(self.stale), stale_dirs_mb=round(self.stale_bytes / mb, 1),
                        stale_reclaimed_mb=round(self.stats["stale_reclaimed_bytes"] / mb, 1),
                        fingerprint=self.fp, dir=self.dir)
