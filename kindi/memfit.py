"""C1a/U1: what fits in this machine's RAM, before anything is downloaded or locked.

Flash-Next keeps its routed experts (about 50 GB) in host RAM and reads most of them for every token. Its embedding
tables (29 GB, about 17 random rows a token) can be locked in RAM too (KINDI_QXG_PLE_LOCK). On a 92 GB host the
lock took 29 GB of the 77.9 GB that the experts and tables need to stay cached together, and the machine thrashed
for 77 minutes (C3). plan_flashnext() decides the lock from the RAM it finds, the experts always counted, and says
what that gives. `python -m kindi.memfit flashnext [--ram-gb N]` prints the same plan (the installer shows it before
it downloads).

qx_copies() is the same budget for the CPU experts' anonymous copies (kindi.qx_cpu: the nibble gate/up, about 45 GB,
and the down matrices, about 20.5 GB): on a 125 GB host they came on top of the 50.3 GB of page-locked experts and
the 29.1 GB table lock, and the engine stalled after the lock (rc3). The copies are counted beside every lock."""
import sys

GB = 1e9
STAGE_KEEP = 1.1 * GB              # the staged stream: kindi.expert_tier HEADROOM + GROWTH
STAGE_FLOOR = 34 * GB              # ... and never below the lowest RAM measured clean (RTX 3060, 32 GB cap: 34-35 GB
                                   # available, 12-13); lowered only by a clean row in between
HEADROOM = 16 * GB                 # the OS, the server, the dense mmaps and the page cache of other files
FILE_GB, EXPERTS_GB, TABLES_GB = 83.6, 50.0, 29.0           # the IQ3_S release file, docs/FLASHNEXT.md
NIB_GB, DOWN_GB = 45.0, 20.5       # its qx_cpu copies: the nibble gate/up and the down matrices (coverage09, rc3)
# what the system and the server take beside the experts and their copies, for the "read from the drive" warning:
# Qwen4-35B-A3B-TableFree Q3_K_XL (12.92 GB of experts, a 4.46 GB down copy) on a 32.9 GB host with 28 GB available
# and 6 expert cores (#138, reality 12-28): the server's peak charge was 20.6-20.8 GB with the down copy and 15.3-15.4
# GB without (2.5-3.4 GB beside the experts and the copy), 0 major faults and 0 bytes read from the drive while it
# wrote. 6 GB covers that with room for the page cache of other files. HEADROOM above stays for the locks and copies.
SYSTEM_MARGIN = 6 * GB


def qx_copies(total, locked, nib, down):
    """-> (keep_nib, keep_down, room): the CPU experts' copies that fit in total bytes of RAM beside locked bytes (the
    page-locked experts and the table lock, taken or planned) and HEADROOM, each copy costed as qx_cpu always did
    (1.5 x its bytes + 8 GB). The nibble copy goes first: it is the larger, and the down copy is the bigger gain per GB
    (mapped down rows read at a fifth of the copies' speed, kindi/qx_cpu.c). total None: no limit."""
    if total is None:
        return True, True, float("inf")
    room = total - locked - HEADROOM
    cost = lambda n: 1.5 * n + 8 * GB if n else 0        # noqa: E731
    if cost(nib + down) <= room:
        return True, True, room
    if cost(down) <= room:
        return False, True, room
    return False, False, room


def copy_plan(total, avail, locked, nib, down, nib_env="auto", dnc_env="auto"):
    """-> (nibble copy, down copy, keep_nib, keep_down, room): the CPU experts' anonymous copies (kindi.qx_cpu) that the
    engine makes. nib, down: their bytes; nib_env, dnc_env: KINDI_QX_NIB / KINDI_QX_DNCOPY ("1", "0", "auto"); locked:
    the bytes the engine page-locks. auto: the available RAM holds the copy (1.5 x its bytes + 8 GB) and so does the
    one budget of qx_copies"""
    forced = (nib if nib_env == "1" else 0) + (down if dnc_env == "1" else 0)    # forced copies take their RAM too
    kn, kd, room = qx_copies(total, locked + forced, nib if nib_env == "auto" else 0, down if dnc_env == "auto" else 0)
    on = nib_env == "1" or nib_env == "auto" and avail > 1.5 * nib + 8e9 and kn
    dn = dnc_env == "1" or dnc_env == "auto" and avail > 1.5 * down + 8e9 + (nib if on else 0) and kd
    return on, dn, kn, kd, room


def plan_flashnext(avail, experts=EXPERTS_GB * GB, tables=TABLES_GB * GB, pinned=0, copies=0):
    """-> dict(mode, lock_tables, note). avail: bytes of RAM available (hostram.available()); experts, tables: bytes of
    the routed experts and of the embedding tables; pinned: bytes of experts the engine locks itself (KINDI_QXG_PIN);
    copies: bytes of the CPU experts' copies the engine makes (copy_plan). The experts count whether they are locked
    or stay in the page cache: the lock only fits next to them. The drive warning ("disk") counts the experts, the
    copies and SYSTEM_MARGIN; the table lock keeps HEADROOM."""
    need_lock = max(experts, pinned) + tables * 1.25 + HEADROOM
    need_ram = experts + copies + SYSTEM_MARGIN
    if avail >= need_lock:
        return {"mode": "all-ram", "lock_tables": True, "need_gb": need_lock / GB,
                "note": "the experts stay in RAM and the embedding tables are locked in RAM (needs %.0f GB available)"
                        % (need_lock / GB)}
    if avail >= need_ram:
        return {"mode": "experts-ram", "lock_tables": False, "need_gb": need_ram / GB,
                "note": "the experts stay in RAM; the embedding tables are read from the file for each token (about 17 "
                        "random rows; the page cache keeps what fits, so a fast drive is best); no RAM lock. Locking "
                        "needs %.0f GB available (KINDI_QXG_PLE_LOCK=1 forces it)" % (need_lock / GB)}
    return {"mode": "disk", "lock_tables": False, "need_gb": need_ram / GB,
            "note": "%.0f GB available is less than the %.0f GB that the experts and the system need: part of the "
                    "experts is read from the drive for each token, much slower. Use an NVMe drive, or a host with %.0f "
                    "GB of RAM or more" % (avail / GB, need_ram / GB, need_ram / GB)}


def plan_pin(avail, experts, swap=False, ws=0.0):
    """1.2: the 12 GB-card fast path of Qwen4-35B-A3B (its experts do not all fit on the card): page-lock every routed
    expert (KINDI_QXG_PIN=1) with the mailbox pass and the adaptive card cache, or leave them in the page cache
    (1.1: "streamed off", 25-31 tok/s on an RTX 3060 against 57 with the fast path). -> dict(pin, need_gb, note).
    avail: bytes of RAM available (hostram.available()); experts: the routed experts' bytes. The lock needs the
    experts plus HEADROOM; with swap on (kindi.expert_tier.swap_on) also the engine's working set (ws: learned, else
    expert_tier.ENGINE_WS), since locked pages push the engine's own pages to swap instead of being evicted."""
    keep = HEADROOM + (max(ws or 0.0, 4.7 * GB) if swap else 0.0)
    need = experts + keep
    if avail >= need:
        return {"pin": True, "stage": True, "need_gb": need / GB,
                "note": "%.0f GB available covers the %.1f GB of experts page-locked plus %.0f GB kept%s: the "
                        "experts page-locked, mailbox pass, adaptive card cache" % (
                            avail / GB, experts / GB, keep / GB, " (swap on)" if swap else "")}
    # without the lock: the staged stream (bounded anonymous page-locked stages) reads the experts through the page
    # cache, so it needs them all to stay there (the expert tier's page mode: experts + its 1.1 GB margins, plus the
    # working set with swap on). Below that the tier's RAM store and the stream's reads evict each other: RTX 3060,
    # 16 GB, read 75 / 296 and write 27-45 tok/s with heavy swap, against 126 / 136 and 45-52 without (12-13);
    # STAGE_FLOOR keeps it to RAM measured clean
    skeep = STAGE_KEEP + (max(ws or 0.0, 4.7 * GB) if swap else 0.0)
    sneed = max(experts + skeep, STAGE_FLOOR)
    stage = avail >= sneed
    return {"pin": False, "stage": stage, "need_gb": need / GB, "stage_need_gb": sneed / GB,
            "note": "%.0f GB available is less than the %.0f GB the page lock needs (%.1f GB of experts + %.0f GB "
                    "kept%s): the experts stay in the page cache (slower; KINDI_QXG_PIN=1 forces the lock)%s" % (
                        avail / GB, need / GB, experts / GB, keep / GB, " with swap on" if swap else "",
                        "" if stage else "; less than the %.0f GB the staged stream needs: the 1.1.0 settings" % (
                            sneed / GB))}


def _arg(argv, name, kind=float):
    return kind(argv[argv.index(name) + 1]) if name in argv else None


def main_moe(argv):
    """qwen4 / qwen4tf: the class of setup on one card (kindi.place menu_offer, the installer menu's rule)."""
    from . import place
    vram, sm = _arg(argv, "--vram-mib", int), _arg(argv, "--sm", int)
    ram, avail = _arg(argv, "--ram-mib", int), _arg(argv, "--avail-mib", int)
    if vram is None or sm is None:
        print("usage: python -m kindi.memfit qwen4|qwen4tf --vram-mib N --sm NN [--ram-mib N] [--avail-mib N]")
        return 2
    if ram is None:
        from . import hostram
        total, free = hostram.total(), hostram.available()
        if total is None:
            print("kindi.memfit: the RAM size is unknown on this system")
            return 0
        ram = place.menu_mib(total)
        avail = place.menu_mib(free) if avail is None and free is not None else avail
    title = {"qwen4": "Qwen4-35B-A3B", "qwen4tf": "Qwen4-35B-A3B-TableFree"}[argv[0]]
    ok, cls = place.menu_offer(argv[0], vram, sm, ram, avail)
    print("%s, %.0f GB of RAM%s, a card of %d MiB (sm_%d): %s" % (
        title, ram / 1024.0, "" if avail is None else " (%.0f GB available)" % (avail / 1024.0), vram, sm,
        cls if ok else "does not run here: " + cls))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("qwen4", "qwen4tf"):
        return main_moe(argv)
    if not argv or argv[0] != "flashnext":
        print("usage: python -m kindi.memfit flashnext [--ram-gb N] | qwen4|qwen4tf --vram-mib N --sm NN "
              "[--ram-mib N] [--avail-mib N]")
        return 2
    avail = None
    if "--ram-gb" in argv:
        avail = float(argv[argv.index("--ram-gb") + 1]) * GB
    else:
        from . import hostram
        avail = hostram.total()
        avail = None if avail is None else avail - 4 * GB          # MemTotal, less what the system keeps
    if avail is None:
        print("kindi.memfit: the RAM size is unknown on this system")
        return 0
    on, dn = copy_plan(avail + 4 * GB, avail, 0, NIB_GB * GB, DOWN_GB * GB)[:2]   # the copies the engine makes
    p = plan_flashnext(avail, copies=(NIB_GB * GB if on else 0) + (DOWN_GB * GB if dn else 0))
    pin = EXPERTS_GB * GB if p["mode"] == "all-ram" else 0          # the cards' fast path page-locks the experts
    kn, kd, _ = qx_copies(avail + 4 * GB, pin + (TABLES_GB * GB if p["lock_tables"] else 0), NIB_GB * GB, DOWN_GB * GB)
    print("Flash-Next, %.0f GB of RAM: %s: %s; CPU expert copies: nibble %s, down %s" % (
        avail / GB, p["mode"], p["note"], "kept" if kn else "off", "kept" if kd else "off"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
