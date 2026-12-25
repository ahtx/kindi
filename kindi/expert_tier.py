"""4A: the expert tiers of a MoE model (card slots / host RAM / NVMe) and the planner that sizes them.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

Tiers: the card's hot slots (the card plan, unchanged), a RAM cache of experts (kindi/xstore.c: anonymous memory
with a byte budget, filled by direct reads of the model file), and the model file on the drive. Only placement
changes between them: the RAM slots hold the file's bytes, so every result is the same bits as the all-in-RAM run.

Settings:
  KINDI_EXPERT_DISK     auto (default: as before while the experts fit in the RAM this process can hold, the page
                        cache keeps them; else the store with the budget the planner computes), 1 (the store),
                        page (in place, never the store, the learned counts still place the card), 0 (off: as 1.1)
  KINDI_EXPERT_RAM_GB   the store's RAM budget (GB), in place of the planner's
  KINDI_EXPERT_LEARN    1 (default): routing counts learned across runs, per model, in the state dir (KINDI_STATE_DIR,
                        default ~/.kindi/state, sub-directory experts/), joined to the shipped profile; they place the
                        card's experts and the store's; 0: the shipped profile only
  KINDI_XS_PREDICT      1: read the next layer's likely experts ahead (its router on this layer's input); default 0
                        (3090, 12-12: most of its reads went unused and pushed out used experts).
                        KINDI_XS_PREDICT_EXTRA (2): experts beyond the router's n_used picks per token
The measured bandwidths are kept per host, drive and model in <state dir>/experts/bandwidth.json (KINDI_TIER_MEASURE=new
measures again)."""
import json
import mmap
import os
import socket
import sys
import threading
import time

import numpy as np

# RAM the plan leaves free besides the engine's own (the allocator's slack, file pages of the dense weights and tables)
# and what the engine's own RAM still grows by after the decision (work buffers, the context). 3090 12-12, 10 GiB cap:
# the plan saw 8.1 GB and engine 0.5 GB at the decision; a 7.0 GB store ran with the cap held (49.0 tok/s), the 5.1 GB
# the old margins (1.5 + 1.0) gave wrote 43.4
HEADROOM = 0.6e9
GROWTH = 0.5e9
# with swap on, RAM the plan leaves to the engine's whole working set beside the store (anonymous and file pages: the
# dense weights' mapping, buffers, tables), so the store does not push other memory out to swap: learned per model
# (engine_ws; the peak resident set less the store), else this. Qwen4-35B-A3B Q4_K_M with 4 GB of card experts, 3090
# 12-12/13: 4.6 / 4.7 GB at 10 / 8 GiB. A SATA host with swap at 10 GiB: the old plan (10.0 GB store of 11.6 GB seen)
# pushed 2.1 GB of other memory to swap.
ENGINE_WS = 4.7e9
LEARN_HALF = 2.0e6        # learned counts: weight halves every LEARN_HALF picks per layer


def mode():
    v = os.environ.get("KINDI_EXPERT_DISK", "auto").strip().lower()
    return v if v in ("0", "auto", "1", "page") else "auto"


def state_dir():
    d = os.path.join(os.path.expanduser(os.environ.get("KINDI_STATE_DIR", "~/.kindi/state")), "experts")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def model_key(path):
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    return "%s-%d" % (os.path.basename(path), size)


# ---------------------------------------------------------------- learned usage
def usage_path(path):
    return os.path.join(state_dir(), model_key(path) + ".usage.json")


def load_learned(path, n_layers, n_exp):
    """{layer: float array [n_exp]} of the learned decode picks, or None"""
    p = usage_path(path)
    try:
        d = json.load(open(p))
        out = {}
        for k, v in d["counts"].items():
            l = int(k)
            if 0 <= l < n_layers and len(v) == n_exp:
                out[l] = np.asarray(v, np.float64)
        return out or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def merge_learned(path, new, n_exp):
    """add new {layer: int array} to the stored counts (the old ones decayed by the new picks: half weight every
    LEARN_HALF picks) and write them back atomically; returns the merged counts"""
    old = load_learned(path, 1 << 16, n_exp) or {}
    out = {}
    for l in set(old) | set(new):
        a = old.get(l, np.zeros(n_exp))
        b = np.asarray(new.get(l, np.zeros(n_exp)), np.float64)
        n = float(b.sum())
        out[l] = a * (0.5 ** (n / LEARN_HALF)) + b
    p = usage_path(path)
    tmp = p + ".tmp%d" % os.getpid()
    try:
        with open(tmp, "w") as f:
            json.dump({"model": os.path.basename(path), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "counts": {str(l): [round(float(c), 2) for c in out[l]] for l in sorted(out)}}, f,
                      separators=(",", ":"))
        os.replace(tmp, p)
    except OSError:
        pass
    return out


def blend(shipped, learned, n_exp):
    """the counts the placement uses: the shipped profile as a prior worth min(learned picks, 20,000) picks of the
    layer, plus the learned counts; layers without learned counts keep the shipped ones"""
    out = {}
    learned = learned or {}
    for l in set(shipped) | set(learned):
        if l not in shipped:
            out[l] = list(np.asarray(learned[l], np.float64))
            continue
        c = np.asarray(shipped[l], np.float64)
        lc = learned.get(l)
        if lc is None or lc.sum() <= 0:
            out[l] = list(c)
            continue
        prior = max(1.0, min(float(lc.sum()), 20000.0))
        out[l] = list(c / max(c.sum(), 1.0) * prior + lc)
    return out


class Learner(object):
    """collects the CPU library's decode-pick counts (qx_cpu.c counts every decode pick, the card's included) and
    merges them into the state dir every KINDI_EXPERT_LEARN_S seconds (default 120) and at exit"""

    def __init__(self, experts, path, n_exp, log=print, store_bytes=0):
        self.x, self.path, self.n_exp, self.log = experts, path, n_exp, log
        self.store_bytes = store_bytes             # > 0 with the store: its working set beside it is recorded too
        self.lock = threading.Lock()
        self.every = float(os.environ.get("KINDI_EXPERT_LEARN_S", "120"))
        self.saved = 0
        import atexit
        atexit.register(self.flush)
        if self.every > 0:
            t = threading.Thread(target=self._loop, daemon=True, name="kindi-expert-learn")
            t.start()

    def _loop(self):
        while True:
            time.sleep(self.every)
            self.flush()

    def flush(self):
        with self.lock:
            new = {l: self.x.picks(l, reset=True) for l in self.x.layer}
            n = int(sum(int(v.sum()) for v in new.values()))
            if n:
                merge_learned(self.path, new, self.n_exp)
                self.saved += n
            if self.store_bytes:
                record_engine_ws(self.path, self.store_bytes)
            return n


# ---------------------------------------------------------------- measurements
def _drive_of(path):
    try:
        st = os.stat(path)
        return "%d:%d" % (os.major(st.st_dev), os.minor(st.st_dev))
    except (OSError, AttributeError):
        return "?"


def disk_read(path, block, n, qd, direct=True, seed=0):
    """GB/s of n random block-sized reads of path (4K-aligned offsets) with qd reads in flight (threads), direct I/O
    when the file system allows it; -> (GB/s, direct used). Without os.preadv (native Windows) each thread reads
    through its own buffered file handle (seek + readinto). Any failed read gives (0.0, False), never a rate (1.2.1:
    on Windows the threads died on the missing os.preadv, uncaught, and the rate of reads that never ran was kept
    in bandwidth.json)"""
    size = os.path.getsize(path)
    block = max(4096, block // 4096 * 4096)
    if size < 2 * block:
        return 0.0, False
    flags = os.O_RDONLY
    used = False
    fd = -1
    pread = hasattr(os, "preadv")                             # else buffered per-thread handles, no O_DIRECT
    if pread and direct and hasattr(os, "O_DIRECT"):
        try:
            fd = os.open(path, flags | os.O_DIRECT)
            used = True
        except OSError:
            fd = -1
    if pread and fd < 0:
        fd = os.open(path, flags)
    rng = np.random.default_rng(seed)
    offs = (rng.integers(0, (size - block) // 4096, n) * 4096).tolist()
    bufs = [mmap.mmap(-1, block) for _ in range(qd)]           # page-aligned (O_DIRECT needs aligned buffers)
    nxt = [0]
    lk = threading.Lock()
    err = []

    def work(i):
        buf = bufs[i]
        fh = None
        try:
            if not pread:
                fh = open(path, "rb")                         # this thread's own handle: seek + read stay paired
            while True:
                with lk:
                    k = nxt[0]
                    nxt[0] += 1
                if k >= n:
                    return
                if pread:
                    got = os.preadv(fd, [buf], offs[k])
                else:
                    fh.seek(offs[k])
                    got = fh.readinto(buf)
                if got != block:
                    raise OSError("short read: %s of %d bytes at %d" % (got, block, offs[k]))
        except Exception as e:  # noqa: BLE001 - any failure is a failed measurement, never a rate
            err.append(e)
        finally:
            if fh is not None:
                fh.close()
    t0 = time.perf_counter()
    ths = [threading.Thread(target=work, args=(i,)) for i in range(qd)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    dt = time.perf_counter() - t0
    if fd >= 0:
        os.close(fd)
    for b in bufs:
        b.close()
    if err:
        if used:
            return disk_read(path, block, n, qd, direct=False, seed=seed)
        return 0.0, False
    return n * block / dt / 1e9, used


def fs_type(path):
    """the file system type of the mount that holds path (from /proc/mounts), or '' """
    try:
        real = os.path.realpath(path)
        best, typ = "", ""
        for line in open("/proc/mounts"):
            f = line.split()
            if len(f) >= 3:
                mnt = f[1].replace("\\040", " ")
                if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                    best, typ = mnt, f[2]
        return typ
    except OSError:
        return ""


def windows_drive_warning(path, bw):
    """a model on a Windows drive seen from WSL (a /mnt/<letter> mount: 9p / drvfs) reads slowly and without direct I/O: the text
    of the warning, or None"""
    if fs_type(path) not in ("9p", "drvfs", "v9fs"):
        return None
    return ("the model is on a Windows drive (%s, read through WSL at %.2f GB/s, no direct I/O). Experts that do not "
            "fit in RAM are read from it at every token. Move it into the Kindi WSL disk (ext4), for example: "
            "mkdir -p ~/models && cp '%s' ~/models/ (all shards), then point Kindi at the copy." % (
                path.split("/")[2] if path.startswith("/mnt/") else "?", max(bw.get("disk_qd8", 0),
                                                                             bw.get("disk_qd32", 0)), path))


def ram_copy(mb=256, reps=4):
    a = np.ones(mb << 18, np.float32)
    b = np.empty_like(a)
    np.copyto(b, a)
    t0 = time.perf_counter()
    for _ in range(reps):
        np.copyto(b, a)
    return reps * a.nbytes / (time.perf_counter() - t0) / 1e9


def measure(path, expert_bytes, log=print):
    """the drive's random-read rate at expert-sized reads (QD 1, 8, 32), the RAM copy rate; cached per host, drive
    and model file in the state dir"""
    store = os.path.join(state_dir(), "bandwidth.json")
    key = "%s|%s|%s" % (socket.gethostname(), _drive_of(path), model_key(path))
    try:
        known = json.load(open(store))
    except (OSError, ValueError):
        known = {}
    if key in known and os.environ.get("KINDI_TIER_MEASURE", "") != "new":
        w = windows_drive_warning(path, known[key])
        if w:
            log("expert tier: WARNING " + w)
        return known[key]
    t0 = time.time()
    blk = int(min(max(expert_bytes // 3, 1 << 20), 8 << 20))     # one matrix of an expert, or 1-8 MB
    out = {"block": blk}
    for qd, n in ((1, 24), (8, 96), (32, 192)):
        gbs, direct = disk_read(path, blk, n, qd, seed=qd)
        out["disk_qd%d" % qd] = round(gbs, 3)
        out["direct"] = direct
    out["ram"] = round(ram_copy(), 2)
    out["seconds"] = round(time.time() - t0, 2)
    out["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out["fs"] = fs_type(path)
    known[key] = out
    try:
        with open(store + ".tmp", "w") as f:
            json.dump(known, f, indent=1)
        os.replace(store + ".tmp", store)
    except OSError:
        pass
    log("expert tier: measured %s: drive %.2f / %.2f / %.2f GB/s at QD 1 / 8 / 32 (%s I/O, %.1f MB reads), RAM %.1f GB/s "
        "(%.1f s)" % (os.path.basename(path), out["disk_qd1"], out["disk_qd8"], out["disk_qd32"],
                      "direct" if out["direct"] else "buffered", blk / 1e6, out["ram"], out["seconds"]))
    w = windows_drive_warning(path, out)
    if w:
        log("expert tier: WARNING " + w)
    return out


def own_ram():
    """bytes of RAM this process holds that the page cache cannot give back (anonymous + shared), from /proc"""
    rss = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("RssAnon:", "RssShmem:")):
                    rss += int(line.split()[1]) * 1024
    except OSError:
        pass
    return rss


def usable_ram():
    """RAM this process can hold: what it holds now (own_ram) plus what is free for it (kindi.hostram.available: the
    host's MemAvailable, capped by the cgroup's limit less the cgroup's unreclaimable use), never above the RAM total
    (cgroup-capped). Other programs' memory is not counted as the engine's, so a host where they hold most of the RAM
    plans like the smaller machine it is."""
    from . import hostram
    total = hostram.total() or 0
    avail = hostram.available()
    if avail is None:
        return total
    return min(total, own_ram() + avail) if total else own_ram() + avail


def swap_on():
    """swap can take this process's (or its neighbours') pages: swap configured on the host and not set to 0 for the
    cgroup (memory.swap.max, cgroup v2)"""
    try:
        with open("/proc/meminfo") as f:
            total = next((int(l.split()[1]) for l in f if l.startswith("SwapTotal:")), 0)
    except OSError:
        return False
    if total <= 0:
        return False
    try:
        with open("/sys/fs/cgroup/memory.swap.max") as f:
            return f.read().strip() != "0"
    except OSError:
        return True


def engine_path(path):
    return os.path.join(state_dir(), model_key(path) + ".engine.json")


def engine_ws(path):
    """the engine's learned working set beside the store (bytes), or None"""
    try:
        with open(engine_path(path)) as f:
            return float(json.load(f)["ws_bytes"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def record_engine_ws(path, store_bytes):
    """keep the largest peak resident set less the store seen for this model (VmHWM; the store's arena is resident
    once filled): what the next plan leaves free when swap is on"""
    hwm = 0
    try:
        with open("/proc/self/status") as f:
            hwm = next((int(l.split()[1]) * 1024 for l in f if l.startswith("VmHWM:")), 0)
    except OSError:
        return None
    ws = hwm - store_bytes
    if ws <= 0:
        return None
    old = engine_ws(path) or 0.0
    if ws <= old:
        return old
    tmp = engine_path(path) + ".tmp%d" % os.getpid()
    try:
        with open(tmp, "w") as f:
            json.dump({"ws_bytes": int(ws), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        os.replace(tmp, engine_path(path))
    except OSError:
        pass
    return ws


# ---------------------------------------------------------------- the plan
def fits(model_bytes, ram_total, ram_own):
    """every expert (no card share counted) fits in the RAM this process can hold, with the plan's margins"""
    return ram_total - ram_own - HEADROOM - GROWTH >= model_bytes
def hit_rates(counts, on_card, ram_slots):
    """from per-layer counts: the share of decode picks served by the card, by RAM (the next ram_slots experts over all
    layers, most used first, as xstore pins and keeps them) and by the drive"""
    tot = sum(float(np.sum(c)) for c in counts.values()) or 1.0
    card = 0.0
    rest = []
    for l, c in counts.items():
        c = np.asarray(c, np.float64)
        oc = on_card.get(l, ())
        mask = np.zeros(len(c), bool)
        mask[list(oc)] = True
        card += float(c[mask].sum())
        rest.append(c[~mask])
    rest = np.sort(np.concatenate(rest))[::-1] if rest else np.zeros(0)
    ram = float(rest[:max(0, int(ram_slots))].sum())
    return card / tot, ram / tot, max(0.0, 1.0 - (card + ram) / tot)


def plan(model_bytes, expert_bytes, n_layers, n_used, counts, on_card, bw, ram_total, ram_own, card_gbs=None,
         cpu_gbs=None, prompt_tokens=4096, lm_tok=8192, chunk=1024, swap=False, ws=None):
    """the RAM tier's size and what it buys. model_bytes: all routed experts' bytes; expert_bytes: one expert;
    counts: {layer: counts}; on_card: {layer: experts on the card}; bw: measure(); ram_total: RAM the process may use
    (cgroup-capped); ram_own: RAM the engine holds besides the experts; swap: swap is on (swap_on()), so the store
    leaves the engine's whole working set free (ws: engine_ws(), else ENGINE_WS) instead of its anonymous RAM and
    growth only (without swap the kernel takes file pages back first, and the smaller margin measured faster: 3090
    12-12, 10 GiB, 7.0 GB store 49.0 tok/s). Returns a dict (mode, ram_gb, predictions)."""
    disk = max(bw.get("disk_qd32", 0.0), bw.get("disk_qd8", 0.0), 1e-3) * 1e9
    disk1 = max(bw.get("disk_qd1", 0.0), 1e-3) * 1e9
    cpu = (cpu_gbs or 10.0) * 1e9
    card_link = (card_gbs or 10.0) * 1e9
    n_card = sum(len(v) for v in on_card.values())
    cold_bytes = model_bytes - n_card * expert_bytes          # experts the card does not hold
    keep = ram_own + GROWTH
    if swap:
        keep = max(keep, ws or ENGINE_WS)
    room = ram_total - keep - HEADROOM
    out = {"ram_total_gb": round(ram_total / 1e9, 2), "ram_engine_gb": round(ram_own / 1e9, 2), "swap": bool(swap),
           "ram_kept_gb": round(keep / 1e9, 2),
           "experts_gb": round(model_bytes / 1e9, 2), "card_experts": n_card,
           "cold_gb": round(cold_bytes / 1e9, 2), "disk_gbs": round(disk / 1e9, 2), "disk_qd1_gbs": round(disk1 / 1e9, 2)}
    picks_tok = n_layers * n_used

    def predict(ram_bytes, in_place):
        slots = int(ram_bytes // expert_bytes)
        hc, hr, hd = hit_rates(counts, on_card, slots)
        cold_picks = picks_tok * (1 - hc)
        t_cpu = cold_picks * expert_bytes / cpu                       # the CPU's expert work per token
        # misses: read at a low queue depth on the token's critical path (a decode token's 8 picks of a layer are the
        # in-flight reads); the next-layer read-ahead hides part of it (assumed half, measured later)
        qd_rate = min(disk, disk1 * n_used)
        t_disk = picks_tok * hd * expert_bytes / qd_rate * (1.0 if in_place else 0.5)
        tok_s = 1.0 / max(1e-4, t_cpu + t_disk)
        # first answer: every cold expert is read once per layer-major pass (lm_tok tokens) from RAM or the drive
        passes = max(1, -(-prompt_tokens // lm_tok))
        from_disk = max(0.0, cold_bytes - ram_bytes)
        t_prompt_io = passes * (from_disk / disk + min(ram_bytes, cold_bytes) / card_link)
        return {"hit_card": round(hc, 3), "hit_ram": round(hr, 3), "hit_disk": round(hd, 3),
                "write_tok_s": round(tok_s, 1), "first_answer_io_s": round(t_prompt_io, 2)}

    fits = room >= cold_bytes
    out["file_fits_ram"] = bool(fits)
    out["ram_room_gb"] = round(max(0.0, room) / 1e9, 2)
    if fits:
        out["mode"] = "page"
        out["ram_gb"] = 0.0
        out["predicted"] = predict(cold_bytes, True)
        out["why"] = "every expert the card does not hold fits in RAM: read in place (the page cache)"
        return out
    # candidates: the whole room, and smaller budgets (a smaller store leaves page cache to the dense weights' and
    # embeddings' pages); pick the largest decode rate, ties (within 5%) to the faster first answer
    cands = []
    for f in (1.0, 0.85, 0.7, 0.5):
        rb = max(0.0, room * f)
        p = predict(rb, False)
        p["ram_gb"] = round(rb / 1e9, 2)
        cands.append(p)
    best = max(c["write_tok_s"] for c in cands)
    ok = [c for c in cands if c["write_tok_s"] >= 0.95 * best]
    pick = min(ok, key=lambda c: (c["first_answer_io_s"], -c["ram_gb"]))
    out["mode"] = "nvme" if pick["ram_gb"] * 1e9 >= expert_bytes * n_used * 4 else "page"
    out["ram_gb"] = pick["ram_gb"] if out["mode"] == "nvme" else 0.0
    out["predicted"] = pick
    out["candidates"] = cands
    out["page_cache_predicted"] = predict(max(0.0, room), True)
    out["why"] = ("%.1f GB of experts off the card, %.1f GB of RAM room: the store with %.1f GB, the rest read from "
                  "the drive" % (cold_bytes / 1e9, max(0.0, room) / 1e9, out["ram_gb"]))
    return out


def report(p, out=sys.stdout):
    pr = p.get("predicted", {})
    print("expert tiers: mode %s, RAM store %.1f GB (RAM %.1f GB, engine %.1f GB, room %.1f GB)" % (
        p["mode"], p.get("ram_gb", 0), p["ram_total_gb"], p["ram_engine_gb"], p["ram_room_gb"]), file=out)
    print("  experts %.1f GB, %d on the card, %.1f GB off it; drive %.2f GB/s (QD 1: %.2f)" % (
        p["experts_gb"], p["card_experts"], p["cold_gb"], p["disk_gbs"], p["disk_qd1_gbs"]), file=out)
    print("  decode picks served: card %.0f%%, RAM %.0f%%, drive %.0f%%; predicted write %.1f tok/s, first-answer "
          "expert I/O %.1f s (4K prompt)" % (100 * pr.get("hit_card", 0), 100 * pr.get("hit_ram", 0),
                                             100 * pr.get("hit_disk", 0), pr.get("write_tok_s", 0),
                                             pr.get("first_answer_io_s", 0)), file=out)
    print("  why: %s" % p["why"], file=out)


# ---------------------------------------------------------------- kindi plan --tiers MODEL.gguf
def _header(path):
    """(experts' bytes, one expert's bytes, MoE layers, n_used, n_exp) from the GGUF header (all shards)"""
    from .gguf import GGUF
    from .qwen4exp_quant import nbytes
    from .qwen4exp_ref import shards
    tot, per, layers, n_exp, n_used = 0, {}, set(), 0, 0
    for p in shards(path):
        g = GGUF(p)
        for k, v in g.kv.items():
            if k.endswith(".expert_used_count"):
                n_used = int(v)
            if k.endswith(".expert_count"):
                n_exp = int(v)
        for name, ne, ty, off in g.tensors:
            if "_exps.weight" in name and name.startswith("blk."):
                n = 1
                for d in ne:
                    n *= int(d)
                b = nbytes(ty, n)
                tot += b
                l = int(name.split(".")[1])
                layers.add(l)
                per[l] = per.get(l, 0) + b // int(ne[2])
    return tot, max(per.values()) if per else 0, len(layers), n_used, n_exp


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="kindi plan --tiers", description="the expert tiers (card / RAM / NVMe) Kindi "
                                 "would plan for a MoE model on this machine: measured drive and RAM rates, hit rates "
                                 "from the learned (or shipped) routing counts, predicted write tok/s and first-answer "
                                 "expert I/O")
    ap.add_argument("model")
    ap.add_argument("--card-gb", type=float, default=None, help="card memory for experts (default: none counted)")
    ap.add_argument("--ram-gb", type=float, default=None, help="RAM the server may use (default: this machine's, "
                    "cgroup-capped)")
    ap.add_argument("--engine-gb", type=float, default=3.0, help="RAM the engine holds besides the experts (default 3)")
    ap.add_argument("--prompt", type=int, default=4096, help="prompt tokens for the first-answer estimate")
    ap.add_argument("--swap", choices=("on", "off"), default=None, help="plan as with swap on/off (default: this machine)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--measure", action="store_true", help="measure the drive again")
    a = ap.parse_args(argv)
    if a.measure:
        os.environ["KINDI_TIER_MEASURE"] = "new"
    tot, eb, nl, n_used, n_exp = _header(a.model)
    if not tot:
        print("kindi plan --tiers: %s has no routed experts" % a.model, file=sys.stderr)
        return 2
    learned = load_learned(a.model, 1 << 16, n_exp)
    src = "learned (%s)" % usage_path(a.model) if learned else "uniform (no learned counts yet)"
    counts = {l: (learned[l] if learned and l in learned else np.ones(n_exp)) for l in range(nl)}
    on_card = {}
    if a.card_gb:
        slots = int(a.card_gb * 1e9 // eb)
        flat = sorted(((float(c[e]) / max(float(np.sum(c)), 1e-9), l, e) for l, c in counts.items()
                       for e in range(n_exp)), reverse=True)[:slots]
        for _, l, e in flat:
            on_card.setdefault(l, []).append(e)
    bw = measure(a.model, eb, log=lambda s: print(s, file=sys.stderr))
    ram = a.ram_gb * 1e9 if a.ram_gb else usable_ram()
    p = plan(tot, eb, nl, n_used, counts, on_card, bw, ram, a.engine_gb * 1e9, prompt_tokens=a.prompt,
             swap=swap_on() if a.swap is None else a.swap == "on", ws=engine_ws(a.model))
    p["counts"] = src
    p["bandwidth"] = bw
    if n_exp == 256:
        # Qwen4-35B-A3B on a card that cannot hold every expert: the engine's KINDI_QXG_PIN=auto rule
        # (qwen4exp_gpu.Model._auto_pin), from the same RAM figure
        from . import hostram, memfit
        avail = a.ram_gb * 1e9 if a.ram_gb else (hostram.available() or 0)
        fp = memfit.plan_pin(avail, tot, swap=p["swap"], ws=engine_ws(a.model))
        env = os.environ.get("KINDI_QXG_PIN", "auto")
        p["card_fast_path"] = dict(fp, setting=env)
    if a.json:
        print(json.dumps(p, indent=1))
    else:
        report(p)
        print("  routing counts: %s" % src)
        if "card_fast_path" in p:
            fp = p["card_fast_path"]
            print("  card fast path (one sm_80+ card that cannot hold every expert; KINDI_QXG_PIN=%s): %s - %s" % (
                fp["setting"], ("on" if fp["pin"] else "staged" if fp["stage"] and os.environ.get("KINDI_QXG_STAGE_AUTO", "1") != "0"
                                  else "off") if fp["setting"] == "auto"
                else ("on (set)" if fp["setting"] == "1" else "off (set)"), fp["note"]))
    return 0
