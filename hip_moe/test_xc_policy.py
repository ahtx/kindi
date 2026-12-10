"""CPU test of the expert-cache eviction policy (no GPU work).

`KINDI_XC_EVICT` selects the victim: lru (default) or lfu. `_xc_victim` is the
engine's own method, tested here on plain dicts; the trace replay mirrors the
admission/eviction loop of the expert cache and reports hit rates for both
policies on a stationary-skew trace and on a phase-changing one (the literature
is split on which wins - these two cases are why it must be measured).

Run: python hip_moe/test_xc_policy.py
"""
import os
import sys
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

from kindi_hip import install  # noqa: E402
install()

import numpy as np  # noqa: E402

from hip_moe.dsv4_gpu_resident import ResidentEngine  # noqa: E402


def engine(lfu):
    e = ResidentEngine.__new__(ResidentEngine)   # bypass the GPU init
    e._xclfu = lfu
    e._xcm = OrderedDict()
    e._xccnt = {}
    return e


def unit():
    ok = True
    e = engine(False)
    for k in [(0, 5), (0, 7), (0, 9)]:
        e._xcm[k] = len(e._xcm)
    ok &= e._xc_victim() == (0, 5)          # LRU: the oldest
    e = engine(True)
    e._xccnt = {(0, 5): 10, (0, 7): 2, (0, 9): 7}
    for k in [(0, 5), (0, 7), (0, 9)]:
        e._xcm[k] = 0
    ok &= e._xc_victim() == (0, 7)          # LFU: the least used
    e._xccnt[(0, 5)] = 2
    ok &= e._xc_victim() == (0, 5)          # tie -> oldest
    print("unit: %s" % ("PASS" if ok else "FAIL"))
    return ok


def replay(trace, slots, lfu):
    """Mirror of the admission/eviction loop (second-touch admission, then
    LRU or LFU victim) using the engine's real `_xc_victim`."""
    e = engine(lfu)
    hit = 0
    for key in trace:
        if key in e._xcm:
            e._xcm.move_to_end(key)
            e._xccnt[key] = e._xccnt.get(key, 0) + 1
            hit += 1
            continue
        c = e._xccnt.get(key, 0) + 1
        e._xccnt[key] = c
        if c < 2:
            continue
        if len(e._xcm) >= slots:
            e._xcm.pop(e._xc_victim())
        e._xcm[key] = 0
    return hit


def main():
    ok = unit()
    rng = np.random.default_rng(7)
    p = 1.0 / np.arange(1, 501) ** 1.1
    p /= p.sum()
    trace = rng.choice(500, size=20000, p=p)
    lru, lfu = replay(trace, 50, False), replay(trace, 50, True)
    print("stationary skew: LRU %5d  LFU %5d  -> %s" % (lru, lfu, "lfu wins" if lfu > lru else "lru wins"))
    hot = np.r_[[.5], np.full(199, .5 / 199)]
    tr = np.concatenate([rng.choice(200, 10000, p=hot),
                        rng.choice(np.arange(200, 400), 10000, p=hot)])
    lru, lfu = replay(tr, 50, False), replay(tr, 50, True)
    print("phase change:    LRU %5d  LFU %5d  -> %s" % (lru, lfu, "lfu wins" if lfu > lru else "lru wins"))
    print("ALL PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
