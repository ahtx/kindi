"""kindi_hip.transpiler — In-memory CUDA -> HIP source transpiler & persistent HSACO disk cache.

Zero edits to any file inside `kindi/`. Transforms kernel sources at JIT time:
  1. Injects `kindi_hip/compat.h` (standalone __fp16, sdot4/sudot4/scalar dp4a, exact u8*s8 bias
     trick, v_perm_b32 byte_perm, v_alignbit_b32 funnelshift_r, wave64-safe width=32 shuffles,
     nontemporal ldcv, s_sleep, wall_clock64/s_memrealtime).
  2. Strips `#include <cuda_fp16.h>`, `<cuda_bf16.h>`, `<cuda_runtime.h>` when hipRTC has no CUDA
     headers (optional ROCm `<hip/hip_fp16.h>` via KINDI_HIP_USE_SYSTEM_FP16=1).
  3. Fixes upstream bug `kindi/kindi.cu:2110` where `#if __CUDA_ARCH__ >= 610` evaluates false
     under HIP and forces `k_attn_sq8d` onto a 16-iter scalar loop instead of `kdp4a` (`sdot4`).
  4. Fixes unconditional `__builtin_amdgcn_sudot4(...)` fallbacks in `kindi.cu:2065`,
     `gemma4.cu:274`, and `tc_hip.cu:30` so non-dot4 targets (`gfx803` RX 580, `gfx900`, `gfx1010`)
     compile cleanly via `__kindi_dp4a_scalar`.
  5. Rewrites `KSHFLX`/`KSHFL` and bare `__shfl*` calls in Kindi's HIP preambles to pass explicit
     width `32` so wave64 targets (`gfx803`) do not corrupt lanes 32..63.
  6. Rewrites inline PTX (`dp4a.s32.s32`, `dp4a.u32.s32`, `cvt.f32.f16`, `cvt.rn.f16.f32`,
     `mov.u64 ..., %globaltimer`, `prefetch.global.L2`, `ld.global.cv`), `__funnelshift_r`,
     `__nanosleep`, `__ldcv`, and optional `__byte_perm` wrapping.
  7. Caches compiled `.hsaco` binaries atomically on disk keyed by SHA-256 of
     `(schema_version, gcn_arch, hiprtc_version, filtered_options, transpiled_source)`.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .rocm import HipRuntime, classify_arch

CACHE_SCHEMA = "kindi-hip-hsaco-v1"
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPAT_PATH = os.path.join(_HERE, "compat.h")
_COMPAT_TEXT_CACHE: Optional[str] = None


def load_compat_header() -> str:
    global _COMPAT_TEXT_CACHE
    if _COMPAT_TEXT_CACHE is None:
        with open(_COMPAT_PATH, "r", encoding="utf-8") as fh:
            _COMPAT_TEXT_CACHE = fh.read()
    return _COMPAT_TEXT_CACHE


def default_cache_dir() -> str:
    override = os.environ.get("KINDI_HIP_CACHE_DIR", "").strip()
    if override:
        return override
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "kindi-hip", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "kindi-hip")


@dataclass
class TranspileReport:
    source: str
    arch: str
    patches: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# Compiled regex patterns for deterministic, low-overhead source rewrites
_RE_CUDA_HDR = re.compile(
    r'^\s*#\s*include\s*<\s*(?:cuda_fp16|cuda_bf16|cuda_runtime|cuda_runtime_api|device_launch_parameters|sm_61_intrinsics)\.h\s*>\s*$',
    re.MULTILINE,
)
_RE_FUNNELSHIFT_R = re.compile(r'\b__funnelshift_r\s*\(')
_RE_FUNNELSHIFT_L = re.compile(r'\b__funnelshift_l\s*\(')
_RE_BYTE_PERM = re.compile(r'\b__byte_perm\s*\(')
_RE_NANOSLEEP = re.compile(r'\b__nanosleep\s*\(')
_RE_LDCV_CALL = re.compile(r'\b__ldcv\s*\(')
_RE_DP4A_CALL = re.compile(r'(?<!int\s)\b__dp4a\s*\(')
_RE_VSUB4_CALL = re.compile(r'\b__vsub4\s*\(')
_RE_LOCAL_DP4A_GUARD = re.compile(
    r'(#if\s+__CUDA_ARCH__\s*>=\s*610\s*\r?\n)(\s*int\s+p\s*=\s*part\[j\]\s*;\s*\r?\n\s*p\s*=\s*kdp4a\()'
)
_RE_SUDOT4_SS = re.compile(
    r'__builtin_amdgcn_sudot4\s*\(\s*true\s*,\s*([^,]+?)\s*,\s*true\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*false\s*\)'
)
_RE_SUDOT4_US = re.compile(
    r'__builtin_amdgcn_sudot4\s*\(\s*false\s*,\s*\(int\)\s*([^,]+?)\s*,\s*true\s*,\s*\(int\)\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*false\s*\)'
)
_RE_UNSUPPORTED_PTX = re.compile(r'\b(mma\.sync|ldmatrix\.sync|cp\.async)\b')

# PTX inline asm patterns
_RE_PTX_CVT_F16X2_F32 = re.compile(r'\basm\s*\(\s*"cvt\.rn\.f16x2\.f32\s+%0,\s*%1,\s*%2;"\s*:\s*"=r"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*(\w+)\s*\)\s*,\s*"f"\s*\(\s*(\w+)\s*\)')
# cvta.to.shared.u64: matches "uint64_t a; asm(...) : "=l"(a) : "l"(p));" -> replace with "uint32_t a = (uint32_t)(size_t)(p);"
_RE_PTX_CVTA_SHARED = re.compile(r'(\w+\s+\w+\s*;\s*)?asm\s*\(\s*"cvta\.to\.shared\.u64\s+%0,\s*%1;"\s*:\s*"=l"\s*\(\s*(\w+)\s*\)\s*:\s*"l"\s*\(\s*(\w+)\s*\)\s*\)\s*;')
# cp.async.cg/shared.global: dst is uint32_t (shared mem offset), src is const void*, n is int
_RE_PTX_CP_ASYNC_CG = re.compile(r'\basm\s+volatile\s*\(\s*"cp\.async\.cg\.shared\.global\s+\[%0\],\s*\[%1\],\s*(\d+),\s*%2;"\s*::\s*"r"\s*\(\s*(\w+)\s*\)\s*,\s*"l"\s*\(\s*(\w+)\s*\)\s*,\s*"r"\s*\(\s*(\w+)\s*\)\s*\)\s*;')
_RE_PTX_CP_ASYNC_CA = re.compile(r'\basm\s+volatile\s*\(\s*"cp\.async\.ca\.shared\.global\s+\[%0\],\s*\[%1\],\s*(\d+),\s*%2;"\s*::\s*"r"\s*\(\s*(\w+)\s*\)\s*,\s*"l"\s*\(\s*(\w+)\s*\)\s*,\s*"r"\s*\(\s*(\w+)\s*\)\s*\)\s*;')
_RE_PTX_CP_COMMIT = re.compile(r'\basm\s+volatile\s*\(\s*"cp\.async\.commit_group\s*;"\s*:::\s*"memory"\s*\)\s*;')
_RE_PTX_CP_WAIT = re.compile(r'\basm\s+volatile\s*\(\s*"cp\.async\.wait_group\s+(\d+)\s*;"\s*:::\s*"memory"\s*\)\s*;')


_RE_ASM_HEAD = re.compile(r'\basm(?:\s+volatile)?\s*\(')


def _extract_balanced_paren(s: str, open_idx: int) -> int:
    """Return index of matching `)` for `s[open_idx] == '('`, respecting strings, or -1."""
    depth = 0
    in_str = False
    esc = False
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _extract_asm_operands(inner_after_template: str) -> List[str]:
    """Parse GCC/PTX operand expressions `"constraint"(expr)` with arbitrary nested parens."""
    ops: List[str] = []
    i = 0
    n = len(inner_after_template)
    while i < n:
        q = inner_after_template.find('"', i)
        if q < 0:
            break
        q2 = inner_after_template.find('"', q + 1)
        if q2 < 0:
            break
        op = inner_after_template.find("(", q2 + 1)
        if op < 0:
            break
        cl = _extract_balanced_paren(inner_after_template, op)
        if cl < 0:
            break
        ops.append(inner_after_template[op + 1 : cl].strip())
        i = cl + 1
    return ops


def _rewrite_inline_ptx(src: str, patches: List[str]) -> str:
    """Balanced-paren rewriter for single-instruction PTX inline `asm(...)` statements."""
    counts: Dict[str, int] = {}
    out: List[str] = []
    pos = 0
    n = len(src)

    while pos < n:
        m = _RE_ASM_HEAD.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        open_p = m.end() - 1
        close_p = _extract_balanced_paren(src, open_p)
        if close_p < 0:
            out.append(src[pos:])
            break
        semi = close_p + 1
        while semi < n and src[semi] in " \t\r\n":
            semi += 1
        if semi >= n or src[semi] != ";":
            out.append(src[pos : close_p + 1])
            pos = close_p + 1
            continue

        inner = src[open_p + 1 : close_p].strip()
        if not inner.startswith('"'):
            out.append(src[pos : semi + 1])
            pos = semi + 1
            continue
        tq_end = inner.find('"', 1)
        if tq_end < 0:
            out.append(src[pos : semi + 1])
            pos = semi + 1
            continue
        tpl = " ".join(inner[1:tq_end].split())
        ops = _extract_asm_operands(inner[tq_end + 1 :])

        repl = None
        tag = None
        if tpl.startswith("dp4a.s32.s32 ") and len(ops) == 4:
            repl = f"{ops[0]} = __kindi_dp4a_ss({ops[1]}, {ops[2]}, {ops[3]});"
            tag = "ptx-dp4a-ss"
        elif tpl.startswith("dp4a.u32.s32 ") and len(ops) == 4:
            repl = f"{ops[0]} = __kindi_dp4a_us((unsigned int)({ops[1]}), {ops[2]}, {ops[3]});"
            tag = "ptx-dp4a-us"
        elif tpl.startswith("cvt.f32.f16 ") and len(ops) == 2:
            repl = f"{ops[0]} = __kindi_h2f_u16((unsigned short)({ops[1]}));"
            tag = "ptx-cvt-f32-f16"
        elif tpl.startswith("cvt.rn.f16.f32 ") and len(ops) == 2:
            repl = f"{ops[0]} = __kindi_f2h_u16({ops[1]});"
            tag = "ptx-cvt-f16-f32"
        elif tpl.startswith("cvt.rn.f16x2.f32 ") and len(ops) == 3:
            repl = f"{ops[0]} = __kindi_f2h2_u32({ops[1]}, {ops[2]});"
            tag = "ptx-cvt-f16x2-f32"
        elif tpl == "mov.u64 %0, %%globaltimer;" and len(ops) == 1:
            repl = f"{ops[0]} = __kindi_globaltimer();"
            tag = "ptx-globaltimer"
        elif tpl.startswith("prefetch.global.L2 ") and len(ops) == 1:
            repl = f"/* [kindi_hip] prefetch L2 */ (void)({ops[0]});"
            tag = "ptx-prefetch-l2"
        elif tpl.startswith("ld.global.cv.u32 ") and len(ops) == 2:
            repl = f"{ops[0]} = __kindi_ldcv((const unsigned int*)({ops[1]}));"
            tag = "ptx-ldcv-u32"
        elif tpl.startswith("ld.global.cv.s32 ") and len(ops) == 2:
            repl = f"{ops[0]} = __kindi_ldcv((const int*)({ops[1]}));"
            tag = "ptx-ldcv-s32"

        if repl is not None and tag is not None:
            out.append(src[pos : m.start()])
            out.append(repl)
            counts[tag] = counts.get(tag, 0) + 1
            pos = semi + 1
        else:
            out.append(src[pos : semi + 1])
            pos = semi + 1

    for tag, cnt in counts.items():
        patches.append(f"{tag} ({cnt}x)")
    return "".join(out)


def _apply_sub(src: str, pattern: re.Pattern, repl, label: str, patches: List[str]) -> str:
    new_src, count = pattern.subn(repl, src)
    if count:
        patches.append(f"{label} ({count}x)")
    return new_src


def transpile_cuda_to_hip(
    source: str,
    arch: str = "gfx1031",
    use_system_fp16: Optional[bool] = None,
    wrap_byte_perm: bool = True,
    include_dir: Optional[str] = None,
) -> TranspileReport:
    """Rewrite CUDA/mixed Kindi kernel source in memory for hipRTC on `arch`."""
    prof = classify_arch(arch)
    patches: List[str] = []
    warnings: List[str] = []
    s = source

    if use_system_fp16 is None:
        # Auto-detect: use system ROCm FP16 headers when include_dir is provided and contains hip_fp16.h
        use_system_fp16 = os.environ.get("KINDI_HIP_USE_SYSTEM_FP16", "0") == "1"
        if not use_system_fp16 and include_dir:
            hip_fp16 = os.path.join(include_dir, "hip", "hip_fp16.h")
            if os.path.isfile(hip_fp16):
                use_system_fp16 = True
                patches.append("auto-detect-system-fp16")

    # 1. Strip CUDA-only headers
    def _hdr_repl(m: re.Match) -> str:
        return f"/* [kindi_hip stripped] {m.group(0).strip()} */"

    s = _apply_sub(s, _RE_CUDA_HDR, _hdr_repl, "strip-cuda-header", patches)

    # 2. Fix upstream bug kindi.cu:2110 (`k_attn_sq8d` uses `#if __CUDA_ARCH__ >= 610` which is 0 under HIP)
    if _RE_LOCAL_DP4A_GUARD.search(s):
        s = _RE_LOCAL_DP4A_GUARD.sub(
            r'#if (KHIP && (KINDI_HAS_SDOT4 || KINDI_HAS_SUDOT4)) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)\n\2',
            s,
        )
        patches.append("fix-kindi-cu-2110-k_attn_sq8d-dp4a")

    # 3. Replace unconditional __builtin_amdgcn_sudot4 on GPUs lacking sudot4 (gfx803, gfx900, gfx101x, gfx103x)
    if not prof.has_sudot4:
        s = _apply_sub(s, _RE_SUDOT4_SS, r"__kindi_dp4a_ss(\1, \2, \3)", "guard-sudot4-ss", patches)
        s = _apply_sub(s, _RE_SUDOT4_US, r"__kindi_dp4a_u7s(\1, (int)(\2), \3)", "guard-sudot4-us", patches)

    # 3b. Disable tensor core PTX (mma.sync, ldmatrix.sync) for architectures without tensor cores (gfx1031, gfx803, etc.)
    # These are guarded by #if __CUDA_ARCH__ >= 800 in the source. Under HIP, __CUDA_ARCH__ is undefined.
    # Replace with #if KINDI_ARCH_RDNA3_PLUS (which has WMMA) or #if 0 for RDNA2/Polaris.
    if not prof.has_wmma:
        # Match #if __CUDA_ARCH__ >= 800 ... #endif blocks and disable them
        # Simple approach: replace the condition with 0
        s = re.sub(r'#if\s+__CUDA_ARCH__\s*>=\s*800\b', '#if 0  /* [kindi_hip] no WMMA on this arch */', s)
        s = re.sub(r'#if\s+defined\(__CUDA_ARCH__\)\s*&&\s*__CUDA_ARCH__\s*>=\s*800\b', '#if 0  /* [kindi_hip] no WMMA on this arch */', s)
        
        # Also guard tensor core helper functions (fq_pack, fq_mma, xg_ldm4, xg_mma) that aren't inside #if blocks
        # These are used only by guarded kernels but defined at file scope
        tc_helpers = [
            r'static __device__ __forceinline__ uint32_t fq_pack\s*\(',
            r'static __device__ __forceinline__ void fq_mma\s*\(',
            r'static __device__ __forceinline__ void xg_ldm4\s*\(',
            r'static __device__ __forceinline__ void xg_mma\s*\(',
        ]
        for helper in tc_helpers:
            # Find the function and wrap it in #if KINDI_ARCH_RDNA3_PLUS ... #endif
            # This is a simple line-based approach
            lines = s.split('\n')
            in_tc_func = False
            brace_count = 0
            func_start = -1
            new_lines = []
            i = 0
            while i < len(lines):
                line = lines[i]
                if not in_tc_func and re.search(helper, line):
                    # Found start of tensor core helper function
                    in_tc_func = True
                    func_start = i
                    new_lines.append('#if KINDI_ARCH_RDNA3_PLUS')
                    new_lines.append(line)
                    # Count braces in this line
                    brace_count += line.count('{') - line.count('}')
                elif in_tc_func:
                    new_lines.append(line)
                    brace_count += line.count('{') - line.count('}')
                    if brace_count <= 0:
                        # End of function
                        new_lines.append('#endif  /* KINDI_ARCH_RDNA3_PLUS */')
                        in_tc_func = False
                        brace_count = 0
                else:
                    new_lines.append(line)
                i += 1
            s = '\n'.join(new_lines)
        
        patches.append("disable-tensor-core-ptx")

    # 4. Enforce explicit width=32 in Kindi's HIP shuffle macros (critical on wave64 gfx803, no-op on wave32)
    repl_pairs = [
        ("#define KSHFLX(v, o) __shfl_xor((v), (o))", "#define KSHFLX(v, o) __shfl_xor((v), (o), 32)"),
        ("#define KSHFL(v, l) __shfl((v), (l))", "#define KSHFL(v, l) __shfl((v), (l), 32)"),
        ("#define __shfl_xor_sync(m, v, o) __shfl_xor(v, o)", "#define __shfl_xor_sync(m, v, o) __shfl_xor((v), (o), 32)"),
        ("#define __shfl_up_sync(m, v, o) __shfl_up(v, o)", "#define __shfl_up_sync(m, v, o) __shfl_up((v), (o), 32)"),
        ("#define __shfl_down_sync(m, v, o) __shfl_down(v, o)", "#define __shfl_down_sync(m, v, o) __shfl_down((v), (o), 32)"),
        ("#define __shfl_sync(m, v, l) __shfl(v, l)", "#define __shfl_sync(m, v, l) __shfl((v), (l), 32)"),
    ]
    shfl_fixed = 0
    for old, new in repl_pairs:
        if old in s:
            s = s.replace(old, new)
            shfl_fixed += 1
    if shfl_fixed:
        patches.append(f"wave32-explicit-shfl-width ({shfl_fixed}x)")

    # 5. Inline PTX replacements (balanced-paren parser handles nested expressions & f16x2)
    s = _rewrite_inline_ptx(s, patches)

    # 6. CUDA intrinsic calls missing/unsupported on RDNA2/Polaris
    s = _apply_sub(s, _RE_FUNNELSHIFT_R, "__kindi_fshr(", "intrinsic-funnelshift-r", patches)
    s = _apply_sub(s, _RE_FUNNELSHIFT_L, "__kindi_fshl(", "intrinsic-funnelshift-l", patches)
    if wrap_byte_perm:
        s = _apply_sub(s, _RE_BYTE_PERM, "__kindi_byte_perm(", "intrinsic-byte-perm", patches)
    s = _apply_sub(s, _RE_NANOSLEEP, "__kindi_nanosleep(", "intrinsic-nanosleep", patches)
    s = _apply_sub(s, _RE_LDCV_CALL, "__kindi_ldcv(", "intrinsic-ldcv", patches)
    s = _apply_sub(s, _RE_DP4A_CALL, "__kindi_dp4a_ss(", "intrinsic-dp4a", patches)
    s = _apply_sub(s, _RE_VSUB4_CALL, "__kindi_vsub4(", "intrinsic-vsub4", patches)

    # 7. Inline PTX replacements for specific patterns not handled by balanced parser
    # cvt.rn.f16x2.f32 -> __kindi_f2h2_u32
    def _repl_cvt_f16x2(m):
        return f"{m.group(1)} = __kindi_f2h2_u32({m.group(2)}, {m.group(3)});"
    s, cnt = _RE_PTX_CVT_F16X2_F32.subn(_repl_cvt_f16x2, s)
    if cnt:
        patches.append(f"ptx-cvt-f16x2-f32 ({cnt}x)")

    # cvta.to.shared.u64 -> on AMD shared memory is 32-bit, just cast
    # Groups: 1=optional prefix (type + var), 2=output var, 3=input ptr
    def _repl_cvta_shared(m):
        prefix = m.group(1) or ""
        return f"{prefix}{m.group(2)} = (uint32_t)(size_t)({m.group(3)});"
    s, cnt = _RE_PTX_CVTA_SHARED.subn(_repl_cvta_shared, s)
    if cnt:
        patches.append(f"ptx-cvta-shared ({cnt}x)")

    # cp.async.cg.shared.global -> synchronous memcpy (no async copy on gfx1031)
    # Groups: 1=size, 2=dst (uint32_t shared offset), 3=src (const void*), 4=n
    def _repl_cp_async_cg(m):
        return f"__kindi_cp_async_cg((void*)(size_t){m.group(2)}, {m.group(3)}, {m.group(1)});"
    s, cnt = _RE_PTX_CP_ASYNC_CG.subn(_repl_cp_async_cg, s)
    if cnt:
        patches.append(f"ptx-cp-async-cg ({cnt}x)")

    # cp.async.ca.shared.global -> synchronous memcpy
    def _repl_cp_async_ca(m):
        return f"__kindi_cp_async_ca((void*)(size_t){m.group(2)}, {m.group(3)}, {m.group(1)});"
    s, cnt = _RE_PTX_CP_ASYNC_CA.subn(_repl_cp_async_ca, s)
    if cnt:
        patches.append(f"ptx-cp-async-ca ({cnt}x)")

    # cp.async.commit_group -> no-op (synchronous)
    s, cnt = _RE_PTX_CP_COMMIT.subn("/* cp.async.commit_group */;", s)
    if cnt:
        patches.append(f"ptx-cp-commit ({cnt}x)")

    # cp.async.wait_group -> no-op (synchronous)
    def _repl_cp_wait(m):
        return f"/* cp.async.wait_group {m.group(1)} */;"
    s, cnt = _RE_PTX_CP_WAIT.subn(_repl_cp_wait, s)
    if cnt:
        patches.append(f"ptx-cp-wait ({cnt}x)")

    # 8. Flag NVIDIA tensor-core/async-copy PTX if present (caller should choose tc_hip / NBQ_SIMT / scalar)
    found_tc = sorted(set(_RE_UNSUPPORTED_PTX.findall(s)))
    if found_tc:
        warnings.append(
            f"Contains NVIDIA-only PTX ({', '.join(found_tc)}) — compile only if guarded out by #if __CUDA_ARCH__"
        )

    # 8. Prepend compat header
    prefix_lines = [
        f"/* Transpiled in-memory by kindi_hip for {prof.gcn_arch} ({prof.family}, wave{prof.wave_size}) */",
    ]
    if use_system_fp16:
        prefix_lines.append("#define KINDI_HIP_HAS_FP16_HEADER 1")
    preamble = "\n".join(prefix_lines) + "\n" + load_compat_header() + "\n#line 1\n"
    return TranspileReport(source=preamble + s, arch=prof.gcn_arch, patches=patches, warnings=warnings)


def filter_nvrtc_options(
    options: Tuple[str, ...],
    arch: str,
    include_dir: Optional[str] = None,
) -> Tuple[str, ...]:
    """Translate NVRTC/CuPy compile flags to valid hipRTC flags."""
    out: List[str] = []
    has_arch = False
    has_std = False
    skip_next = False

    for opt in options:
        if skip_next:
            skip_next = False
            continue
        o = str(opt).strip()
        if not o:
            continue
        if o in ("-arch", "--gpu-architecture"):
            skip_next = True
            continue
        if o.startswith(("-arch=", "--gpu-architecture=", "-gencode", "--generate-code", "-default-device", "--device-as-default-execution-space", "-maxrregcount", "--maxrregcount", "-ftz=", "--ftz=", "-prec-div=", "-prec-sqrt=")):
            continue
        if o in ("--use_fast_math", "-use_fast_math"):
            out.append("-ffast-math")
            continue
        if o in ("-fmad=false", "--fmad=false"):
            out.append("-ffp-contract=off")
            continue
        if o.startswith("--offload-arch="):
            has_arch = True
            out.append(o)
            continue
        if o.startswith(("-std=", "--std=")):
            has_std = True
            out.append(o.replace("--std=", "-std=", 1))
            continue
        out.append(o)

    if not has_std:
        out.append("-std=c++14")
    if not has_arch and arch and arch != "unknown":
        out.append(f"--offload-arch={arch}")
    if "-D__HIP_PLATFORM_AMD__" not in out:
        out.append("-D__HIP_PLATFORM_AMD__")
    if include_dir and os.path.isdir(include_dir):
        inc_flag = f"-I{include_dir}"
        if inc_flag not in out:
            out.append(inc_flag)

    return tuple(out)


def cache_key(arch: str, rtc_ver: Tuple[int, int], options: Tuple[str, ...], transpiled_src: str) -> str:
    h = hashlib.sha256()
    h.update(CACHE_SCHEMA.encode("ascii"))
    h.update(b"\0")
    h.update(arch.encode("ascii"))
    h.update(b"\0")
    h.update(f"{rtc_ver[0]}.{rtc_ver[1]}".encode("ascii"))
    h.update(b"\0")
    h.update("\n".join(options).encode("utf-8"))
    h.update(b"\0")
    h.update(transpiled_src.encode("utf-8"))
    return h.hexdigest()


def compile_cached(
    rt: HipRuntime,
    source: str,
    arch: str,
    name: str = "kindi_module.hip",
    options: Tuple[str, ...] = (),
    headers: Optional[Dict[str, str]] = None,
    use_cache: Optional[bool] = None,
    include_dir: Optional[str] = None,
) -> Tuple[bytes, bool, TranspileReport]:
    """Transpile and compile CUDA/HIP source to HSACO with persistent atomic disk cache.

    Returns `(hsaco_bytes, cache_hit, report)`.
    """
    if use_cache is None:
        use_cache = os.environ.get("KINDI_HIP_CACHE", "1") != "0"

    report = transpile_cuda_to_hip(source, arch=arch, include_dir=include_dir or rt.paths.include_dir)
    
    # Also transpile headers
    transpiled_headers: Optional[Dict[str, str]] = None
    if headers:
        transpiled_headers = {}
        for hdr_name, hdr_source in headers.items():
            hdr_report = transpile_cuda_to_hip(hdr_source, arch=arch, include_dir=include_dir or rt.paths.include_dir)
            transpiled_headers[hdr_name] = hdr_report.source
            # Merge patches and warnings from headers
            report.patches.extend(hdr_report.patches)
            report.warnings.extend(hdr_report.warnings)

    hip_opts = filter_nvrtc_options(
        options,
        arch=report.arch,
        include_dir=rt.paths.include_dir if report.source.find("#define KINDI_HIP_HAS_FP16_HEADER 1") >= 0 else None,
    )
    rtc_ver = rt.hiprtc_version()
    # Cache key includes transpiled headers
    key_src = report.source + "".join(sorted(transpiled_headers.values())) if transpiled_headers else report.source
    key = cache_key(report.arch, rtc_ver, hip_opts, key_src)
    cdir = default_cache_dir()
    cpath = os.path.join(cdir, report.arch, f"{key}.hsaco")

    if use_cache and os.path.isfile(cpath):
        try:
            with open(cpath, "rb") as fh:
                data = fh.read()
            if data:
                return data, True, report
        except OSError:
            pass

    hsaco = rt.compile_hsaco(report.source, name=name, options=hip_opts, headers=transpiled_headers)

    if use_cache and hsaco:
        try:
            target_dir = os.path.dirname(cpath)
            os.makedirs(target_dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".hsaco", dir=target_dir)
            try:
                os.write(fd, hsaco)
            finally:
                os.close(fd)
            os.replace(tmp, cpath)
        except OSError:
            pass

    return hsaco, False, report
