"""The x86 instruction-set tier of the CPU expert libraries (qx_cpu.c, moe_cpu.c), chosen from the CPU's flags before
they are compiled:

  avx2  AVX2 + FMA (Haswell / Zen and newer): the original kernels, built with -march=native
  avx1  AVX + F16C, no AVX2/FMA (Ivy Bridge Xeons such as the E5-2651 v2): the same kernels, the 256-bit integer
        operations on two 128-bit halves and the fused multiply-add emulated bit for bit (avx2_compat.h)
  avx1-nof16c  AVX without F16C (Sandy Bridge): as avx1 with the fp16 conversions in integer code (the same bits)
  sse   SSE4.2 (SSSE3, SSE4.1), no AVX (Nehalem / Westmere such as the Xeon W3503): the same kernels on 128-bit halves
        (sse_compat.h)

Every tier gives the same bits as avx2 in exact mode (tests/test_cpu_tiers.py). KINDI_CPUX_ISA=avx2|avx1|sse forces a
tier the CPU can run (a lower tier on a faster CPU: tests and benchmarks). A CPU with less than SSE4.2 gets a clear error
before gcc runs; before this the AVX2/FMA check raised on every CPU without AVX2."""
import os
import platform

TIERS = ("avx2", "avx1", "avx1-nof16c", "sse")
NEED = {"avx2": ("avx2", "fma"), "avx1": ("avx", "f16c", "sse4_2"), "avx1-nof16c": ("avx", "sse4_2"),
        "sse": ("ssse3", "sse4_1", "sse4_2")}
# the compiler flags of each tier; avx2 keeps -march=native, the others are explicit so an AVX2 host can build them
FLAGS = {"avx2": ["-march=native"],
         "avx1": ["-mavx", "-mf16c", "-mno-avx2", "-mno-fma", "-mno-bmi2"],
         "avx1-nof16c": ["-mavx", "-mno-f16c", "-mno-avx2", "-mno-fma", "-mno-bmi2"],
         "sse": ["-msse4.2", "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c"]}


def cpu_flags(path="/proc/cpuinfo"):
    """the first processor's flags (a set), or None when they cannot be read (not Linux, no such file)"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        return None
    return None


def cpu_model(path="/proc/cpuinfo"):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or "this CPU"


def _supports(flags, tier):
    return all(f in flags for f in NEED[tier])


def tier(what="the CPU experts", path="/proc/cpuinfo", machine=None, forced=None):
    """The tier to build: the best one the CPU runs, or `forced` / KINDI_CPUX_ISA when the CPU can run it. Not x86 or no
    readable flags (Windows): "avx2", the unchecked original behaviour. RuntimeError for a CPU below SSE4.2 or a forced
    tier it lacks."""
    machine = (machine or platform.machine() or "").lower()
    want = (forced if forced is not None else os.environ.get("KINDI_CPUX_ISA", "")).strip().lower()
    if want and want not in TIERS:
        raise RuntimeError("KINDI_CPUX_ISA must be one of %s (got %r)" % (", ".join(TIERS), want))
    if machine not in ("x86_64", "amd64", "i686", "i386"):
        return "avx2"
    flags = cpu_flags(path)
    if flags is None:
        return want or "avx2"
    if want:
        if not _supports(flags, want):
            raise RuntimeError("%s lacks %s, which KINDI_CPUX_ISA=%s needs for %s"
                               % (cpu_model(path), "/".join(m.upper() for m in NEED[want] if m not in flags), want, what))
        return want
    for t in TIERS:
        if _supports(flags, t):
            return t
    raise RuntimeError("%s lacks %s, needed for %s (Kindi's CPU expert code runs on AVX2/FMA, AVX/F16C or SSE4.2 CPUs); "
                       "run this model on a host with an SSE4.2 CPU (Intel Nehalem / AMD Bulldozer or newer)"
                       % (cpu_model(path), "/".join(m.upper() for m in NEED["sse"] if m not in flags), what))


def require(what="the CPU experts", path="/proc/cpuinfo", machine=None, forced=None):
    """kept for the callers that only check: the tier (or RuntimeError, see tier())"""
    return tier(what, path, machine, forced)


def cc_flags(t):
    return list(FLAGS[t])


def cache_tag(t):
    """"" for avx2 (the cache names of the original build stay valid), "_avx1" / "_sse" for the others"""
    return "" if t == "avx2" else "_" + t.replace("-", "_")
