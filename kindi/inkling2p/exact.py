"""Exact mode for the Inkling-2-Mini engine: one switch that forces every default that changes the computed function off.

Asked for with ``--exact``, the config key ``exact``, ``KINDI_EXACT=1``, ``KINDI_FAST=0`` (upstream's convention) or
``INK2_EXACT=1``; precedence config file < environment < command-line flag (kindi.config). Unset, nothing here runs and
every default stays as it was (production: k8v4, p95, dp4a).

"Exact" means the function computed is the reference's: same KV precision, every routed expert, no activation or weight
requantisation. Order-only reorders (tiled kernels, fusions, split-K) are kept: they do not change the function. Where the
code reading was unsure (EXACT_SET below, "unsure" rows) the switch is forced off, and exact mode may be slower for it.

apply() runs before the engine modules are imported (they read the environment at import), so nothing applied later can
undo it. A value the user set in the environment is overwritten (logged), except
the keys named in INK2_EXACT_KEEP (comma list, for bisecting which flag breaks exactness; the mode then reports
exact false).
"""
import os

# env var -> forced value. The comment says why; "unsure" = not proven to be order-only, so forced off.
EXACT_SET = {
    "INK2_DP4A": "0",                  # int8 activations (two terms): changes the function
    "INK2_DECODE_SHAREQ": "0",         # memoised int8 quantisation: inert without DP4A; off so no variant of dp4a runs
    "INK2_KV": "f16",                  # k8v4 is a lossy KV format
    "INK2_ROUTE_MODE": "off",          # p95 / loops886 drop experts at decode
    "INK2_ROUTE_EXP": "0",             # the experimental route config is a routing trim too
    "INK2_REQ4_EXPERTS": "0",          # Q8_0 experts requantised to NVFP4 (Q4_K_XL blocks 20-23)
    "INK2_REQ4_DENSE": "0",            # dense weights requantised
    "INK2_REQ4_HEAD": "0",             # output head requantised
    "INK2_PREFILL_ATTN_DP4A": "0",     # int8 QK in prefill attention (k8v4 only)
    "INK2_PREFILL_ATTN_SPLIT": "0",    # order only, off by default; pinned
    "INK2_PREFILL_DENSE_GEMM": "0",    # unsure: fp32 sgemm of dequantised weights vs the fp16 kernels; forced off
    "INK2_DECODE_SPLITKV": "0",        # order only (k8v4 only); unsure for fp32 partial merge, forced off
    "INK2_DECODE_SWA": "0",            # bitwise-equal claim is comment-level (k8v4 only); forced off
    "INK2_BLOCK_UNSPLIT": "0",         # window boundaries: cached prefix == uncached prefill
    "INK2_PREFILL_ROWS": "512",        # fixed prefill windows (window boundaries change the order of sums)
}
KEEP_VAR = "INK2_EXACT_KEEP"
STATE = {"exact": False, "requested": False, "forced": {}, "kept": []}


def parse_bool(v):
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError("expected 0/1, not %r" % (v,))


def from_env(environ):
    """The exact request the environment makes (None: it says nothing). KINDI_EXACT, then KINDI_FAST (0 = exact), then
    INK2_EXACT; the last one set wins."""
    out = None
    if environ.get("KINDI_EXACT") not in (None, ""):
        out = parse_bool(environ["KINDI_EXACT"])
    if environ.get("KINDI_FAST") not in (None, ""):
        out = not parse_bool(environ["KINDI_FAST"])
    if environ.get("INK2_EXACT") not in (None, ""):
        out = parse_bool(environ["INK2_EXACT"])
    return out


def apply(requested, environ=None, log=None):
    """Force EXACT_SET into the environment when `requested`. Returns (and stores in STATE) {"requested", "exact",
    "forced": {var: [old, new]}, "kept": [vars the user kept]}. `exact` is True only when nothing was kept."""
    environ = os.environ if environ is None else environ
    forced, kept = {}, []
    if requested:
        keep = set(k.strip() for k in (environ.get(KEEP_VAR) or "").split(",") if k.strip())
        for k, v in EXACT_SET.items():
            if k in keep:
                kept.append(k)
                continue
            old = environ.get(k)
            if old != v:
                forced[k] = [old, v]
            environ[k] = v
    STATE.update(requested=bool(requested), exact=bool(requested) and not kept, forced=forced, kept=sorted(kept))
    if log and requested:
        log("exact mode: %s%s" % ("forced " + ", ".join("%s=%s%s" % (k, v[1], "" if v[0] is None else " (was %s)" % v[0])
                                                          for k, v in sorted(forced.items())) if forced else "nothing to force",
                                  "; kept by %s: %s (NOT exact)" % (KEEP_VAR, ", ".join(kept)) if kept else ""))
    return dict(STATE)


def effective(environ=None):
    """True when the environment now holds exactly the exact set (what the engine will read)."""
    environ = os.environ if environ is None else environ
    return all(environ.get(k) == v for k, v in EXACT_SET.items())
