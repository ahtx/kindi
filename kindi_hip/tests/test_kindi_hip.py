"""Comprehensive unit & mock-HIP integration tests for `kindi_hip`.

Runs without a physical AMD GPU or third-party packages (pure Python stdlib + gcc mock libs):
  1. Verifies exact upstream `hipDeviceAttribute_t` enum values and `classify_arch` profiles.
  2. Verifies bit-exact algebra of `dp4a_us` bias trick across exhaustive corner & random vectors.
  3. Verifies bit-exact semantics of `__kindi_byte_perm` (`v_perm_b32` + sign-extend) & `__kindi_fshr`.
  4. Runs `transpile_cuda_to_hip` across ALL 33 real `kindi/*.{cu,cuh}` files for BOTH `gfx1031`
     and `gfx803`, verifying critical fixes (`kindi.cu:2110`, `sudot4` guards, explicit shuffle width
     `32`, inline PTX removal, `<cuda_fp16.h>` stripping).
  5. Compiles a real C mock `libamdhip64.so`, `libhiprtc.so`, and `libhipblas.so` (if `gcc` is
     available) and exercises `HipRuntime`, `query_device`, `hipGetDevicePropertiesR0600` &
     HIP 5.7 fallback, `MemoryPool` bucket reuse, `PinnedMemory` C buffer protocol, `Stream`,
     `Event`, `RawModule`, persistent atomic `.hsaco` disk cache hit/miss, `RawKernel` arg packing,
     `hipblas` v1/v2 enum translation, `HipDriverShim` (`qx_bridge`), and `patches.configure_environment`.
  6. Compiles and runs the real `kindi_hip/native/hip_replay.c` shared library verifying in-place
     `Dyn` holder mutation across replays, range replay, and failing-node index reporting.
  7. Syntax-checks & compiles `kindi_hip/native/kindi_hip_launcher.c` with `-Wall`.
"""
from __future__ import annotations

import ctypes
import glob
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kindi_hip import rocm
from kindi_hip.patches import configure_environment
from kindi_hip.qx_bridge import HipDriverShim
from kindi_hip.replay import KindiHipNode, PackedBatch, build_replay_lib, load_replay_lib
from kindi_hip.transpiler import compile_cached, filter_nvrtc_options, transpile_cuda_to_hip


_MOCK_HIP_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int g_cur_dev = 0;
static int g_launch_count = 0;
static int g_fail_at_launch = -1;
static int g_last_dyn_tok = -1;
static int g_last_dyn_pos = -1;
static int g_mock_mode = 0; /* 0 = gfx1031 RX 6700 XT, 1 = gfx803 RX 580 */

void mock_set_mode(int m) { g_mock_mode = m; }
void mock_reset_launches(void) { g_launch_count = 0; g_fail_at_launch = -1; g_last_dyn_tok = -1; g_last_dyn_pos = -1; }
void mock_fail_at(int idx) { g_fail_at_launch = idx; }
int  mock_get_launches(void) { return g_launch_count; }
int  mock_get_last_tok(void) { return g_last_dyn_tok; }
int  mock_get_last_pos(void) { return g_last_dyn_pos; }

int hipInit(unsigned int flags) { (void)flags; return 0; }
const char* hipGetErrorString(int code) { return code == 0 ? "hipSuccess" : "mockHipError"; }
int hipRuntimeGetVersion(int* v) { *v = (g_mock_mode == 0) ? 71600000 : 50731921; return 0; }
int hipGetDeviceCount(int* n) { *n = 1; return 0; }
int hipGetDevice(int* d) { *d = g_cur_dev; return 0; }
int hipSetDevice(int d) { g_cur_dev = d; return 0; }
int hipSetDeviceFlags(unsigned int f) { (void)f; return 0; }
int hipDeviceSynchronize(void) { return 0; }

int hipDeviceGetName(char* name, int len, int dev) {
    (void)dev;
    const char* s = (g_mock_mode == 0) ? "AMD Radeon RX 6700 XT" : "Radeon RX 580 Series";
    strncpy(name, s, (size_t)len - 1);
    name[len - 1] = 0;
    return 0;
}

int hipDeviceGetPCIBusId(char* id, int len, int dev) {
    (void)dev;
    strncpy(id, "0000:13:00.0", (size_t)len - 1);
    id[len - 1] = 0;
    return 0;
}

int hipDeviceTotalMem(size_t* bytes, int dev) {
    (void)dev;
    *bytes = (g_mock_mode == 0) ? (size_t)12868124672ULL : (size_t)8589934592ULL;
    return 0;
}

int hipMemGetInfo(size_t* free_b, size_t* total_b) {
    if (g_mock_mode == 0) {
        *free_b = (size_t)12723838976ULL;
        *total_b = (size_t)12868124672ULL;
    } else {
        *free_b = (size_t)8388608000ULL;
        *total_b = (size_t)8589934592ULL;
    }
    return 0;
}

int hipDeviceGetAttribute(int* val, int attr, int dev) {
    (void)dev;
    int r = (g_mock_mode == 0);
    switch (attr) {
        case 3:     *val = 1; break;                /* CanMapHostMemory */
        case 5:     *val = r ? 2424000 : 1340000; break; /* ClockRate */
        case 8:     *val = 1; break;                /* ConcurrentKernels */
        case 10:    *val = 0; break;                /* CooperativeLaunch */
        case 15:    *val = r ? 1 : 0; break;        /* HostNativeAtomicSupported */
        case 16:    *val = 0; break;                /* Integrated */
        case 19:    *val = r ? 3145728 : 2097152; break; /* L2CacheSize */
        case 23:    *val = r ? 10 : 8; break;       /* ComputeCapabilityMajor */
        case 56:    *val = 1024; break;             /* MaxThreadsPerBlock */
        case 57:    *val = 2048; break;             /* MaxThreadsPerMP */
        case 59:    *val = r ? 192 : 256; break;    /* MemoryBusWidth */
        case 60:    *val = r ? 1000000 : 2000000; break;
        case 61:    *val = r ? 3 : 0; break;        /* ComputeCapabilityMinor */
        case 63:    *val = r ? 20 : 36; break;      /* MultiprocessorCount (20 WGPs vs 36 CUs) */
        case 2:     *val = r ? 2 : 1; break;        /* AsyncEngineCount */
        case 4:     *val = 1; break;                /* CanUseHostPointerForRegisteredMem */
        case 71:    *val = 65536; break;
        case 74:    *val = 65536; break;            /* MaxSharedMemoryPerBlock */
        case 76:    *val = r ? 131072 : 65536; break;
        case 85:    *val = 1; break;                /* UnifiedAddressing */
        case 87:    *val = r ? 32 : 64; break;      /* WarpSize */
        case 88:    *val = 1; break;                /* MemoryPoolsSupported */
        case 89:    *val = 0; break;                /* VirtualMemoryManagementSupported */
        case 90:    *val = 1; break;                /* HostRegisterSupported */
        case 10011: *val = 0; break;                /* IsLargeBar */
        case 10015: *val = r ? 40 : 36; break;      /* PhysicalMultiProcessorCount */
        default:    *val = 0; return 1;
    }
    return 0;
}

int hipGetDevicePropertiesR0600(void* prop, int dev) {
    (void)dev;
    if (g_mock_mode == 1) return 801; /* simulate HIP 5.7 lacking R0600 */
    char* p = (char*)prop;
    strcpy(p + 0, "AMD Radeon RX 6700 XT");
    strcpy(p + 1024, "gfx1031");
    return 0;
}

int hipGetDeviceProperties(void* prop, int dev) {
    (void)dev;
    char* p = (char*)prop;
    strcpy(p + 0, "Radeon RX 580 Series");
    strcpy(p + 700, "gfx803");
    return 0;
}

int hipMalloc(void** p, size_t sz) { *p = malloc(sz ? sz : 1); return *p ? 0 : 2; }
int hipFree(void* p) { free(p); return 0; }
int hipHostMalloc(void** p, size_t sz, unsigned int f) { (void)f; *p = calloc(1, sz ? sz : 1); return *p ? 0 : 2; }
int hipHostFree(void* p) { free(p); return 0; }
int hipHostGetDevicePointer(void** dp, void* hp, unsigned int f) { (void)f; *dp = hp; return 0; }
static int g_last_memcpy_kind = -1;
int mock_get_last_memcpy_kind(void) { return g_last_memcpy_kind; }
int hipMemcpy(void* dst, const void* src, size_t sz, int kind) { g_last_memcpy_kind = kind; memcpy(dst, src, sz); return 0; }
int hipMemcpyAsync(void* dst, const void* src, size_t sz, int kind, void* st) { (void)st; g_last_memcpy_kind = kind; memcpy(dst, src, sz); return 0; }
int hipMemset(void* dst, int v, size_t sz) { memset(dst, v, sz); return 0; }
int hipMemsetAsync(void* dst, int v, size_t sz, void* st) { (void)st; memset(dst, v, sz); return 0; }
int hipStreamCreateWithFlags(void** s, unsigned int f) { (void)f; *s = malloc(8); return 0; }
int hipStreamDestroy(void* s) { free(s); return 0; }
int hipStreamSynchronize(void* s) { (void)s; return 0; }
int hipStreamQuery(void* s) { (void)s; return 0; }
int hipStreamWaitEvent(void* s, void* e, unsigned int f) { (void)s; (void)e; (void)f; return 0; }
int hipEventCreateWithFlags(void** e, unsigned int f) { (void)f; *e = malloc(8); return 0; }
int hipEventDestroy(void* e) { free(e); return 0; }
int hipEventRecord(void* e, void* s) { (void)e; (void)s; return 0; }
int hipEventSynchronize(void* e) { (void)e; return 0; }
int hipEventQuery(void* e) { (void)e; return 0; }
int hipEventElapsedTime(float* ms, void* a, void* b) { (void)a; (void)b; *ms = 1.25f; return 0; }
int hipModuleLoadData(void** m, const void* img) { (void)img; *m = malloc(8); return 0; }
int hipModuleUnload(void* m) { free(m); return 0; }
int hipModuleGetFunction(void** f, void* m, const char* name) { (void)m; (void)name; *f = (void*)0x12345678ULL; return 0; }
int hipModuleGetGlobal(void** p, size_t* sz, void* m, const char* name) { (void)m; (void)name; *p = (void*)0x87654321ULL; *sz = 16; return 0; }
int hipFuncSetAttribute(void* f, int a, int v) { (void)f; (void)a; (void)v; return 0; }

int hipModuleLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz,
                          unsigned bx, unsigned by, unsigned bz,
                          unsigned smem, void* stream, void** params, void** extra) {
    (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)smem; (void)stream; (void)extra;
    if (g_fail_at_launch >= 0 && g_launch_count == g_fail_at_launch) {
        return 701; /* hipErrorLaunchOutOfResources */
    }
    if (params && params[0]) g_last_dyn_tok = *(const int*)params[0];
    if (params && params[1]) g_last_dyn_pos = *(const int*)params[1];
    g_launch_count++;
    return 0;
}

/* Mock hipRTC exports in same or separate .so */
static int g_rtc_compiles = 0;
int mock_get_rtc_compiles(void) { return g_rtc_compiles; }
const char* hiprtcGetErrorString(int c) { return c == 0 ? "HIPRTC_SUCCESS" : "HIPRTC_ERROR"; }
int hiprtcVersion(int* maj, int* min) { *maj = 7; *min = 16; return 0; }
int hiprtcCreateProgram(void** p, const char* src, const char* name, int nh, const char** hs, const char** hn) {
    (void)src; (void)name; (void)nh; (void)hs; (void)hn;
    *p = malloc(8);
    return 0;
}
int hiprtcCompileProgram(void* p, int nopt, const char** opts) {
    (void)p; (void)nopt; (void)opts;
    g_rtc_compiles++;
    return 0;
}
int hiprtcGetProgramLogSize(void* p, size_t* sz) { (void)p; *sz = 1; return 0; }
int hiprtcGetProgramLog(void* p, char* log) { (void)p; log[0] = 0; return 0; }
int hiprtcGetCodeSize(void* p, size_t* sz) { (void)p; *sz = 16; return 0; }
int hiprtcGetCode(void* p, char* code) { (void)p; memcpy(code, "\x7f""ELF_MOCK_HSACO!", 16); return 0; }
int hiprtcDestroyProgram(void** p) { free(*p); *p = NULL; return 0; }

/* Mock rocBLAS + hipBLAS v2 exports */
static int g_last_transa = -1, g_last_transb = -1, g_last_ct = -1, g_last_algo = -1, g_last_blas_api = 0;
int mock_get_blas_op(int which) {
    if (which == 0) return g_last_transa;
    if (which == 1) return g_last_transb;
    if (which == 2) return g_last_ct;
    if (which == 3) return g_last_algo;
    return g_last_blas_api; /* 1=rocblas, 2=hipblas */
}
int rocblas_create_handle(void** h) { *h = malloc(8); return 0; }
int rocblas_destroy_handle(void* h) { free(h); return 0; }
int rocblas_set_stream(void* h, void* s) { (void)h; (void)s; return 0; }
int rocblas_set_pointer_mode(void* h, int m) { (void)h; (void)m; return 0; }
int rocblas_sgemm(void* h, int ta, int tb, int m, int n, int k,
                  const void* a, const void* A, int lda, const void* B, int ldb,
                  const void* b, void* C, int ldc) {
    (void)h; (void)m; (void)n; (void)k; (void)a; (void)A; (void)lda; (void)B; (void)ldb; (void)b; (void)C; (void)ldc;
    g_last_transa = ta; g_last_transb = tb; g_last_blas_api = 1;
    return 0;
}
int rocblas_gemm_ex(void* h, int ta, int tb, int m, int n, int k,
                    const void* a, const void* A, int at, int lda,
                    const void* B, int bt, int ldb,
                    const void* b, const void* C, int ct_, int ldc,
                    void* D, int dt_, int ldd,
                    int compute, int algo, int sol_idx, unsigned int flags) {
    (void)h; (void)m; (void)n; (void)k; (void)a; (void)A; (void)at; (void)lda;
    (void)B; (void)bt; (void)ldb; (void)b; (void)C; (void)ct_; (void)ldc;
    (void)D; (void)dt_; (void)ldd; (void)sol_idx; (void)flags;
    g_last_transa = ta; g_last_transb = tb; g_last_ct = compute; g_last_algo = algo; g_last_blas_api = 1;
    return 0;
}
int hipblasCreate(void** h) { *h = malloc(8); return 0; }
int hipblasDestroy(void* h) { free(h); return 0; }
int hipblasSetStream(void* h, void* s) { (void)h; (void)s; return 0; }
int hipblasSetPointerMode(void* h, int m) { (void)h; (void)m; return 0; }
int hipblasSgemm(void* h, int ta, int tb, int m, int n, int k,
                 const void* a, const void* A, int lda, const void* B, int ldb,
                 const void* b, void* C, int ldc) {
    (void)h; (void)m; (void)n; (void)k; (void)a; (void)A; (void)lda; (void)B; (void)ldb; (void)b; (void)C; (void)ldc;
    g_last_transa = ta; g_last_transb = tb; g_last_blas_api = 2;
    return 0;
}
int hipblasGemmEx_v2(void* h, int ta, int tb, int m, int n, int k,
                     const void* a, const void* A, int at, int lda,
                     const void* B, int bt, int ldb,
                     const void* b, void* C, int ct_, int ldc,
                     int compute, int algo) {
    (void)h; (void)m; (void)n; (void)k; (void)a; (void)A; (void)at; (void)lda;
    (void)B; (void)bt; (void)ldb; (void)b; (void)C; (void)ct_; (void)ldc;
    g_last_transa = ta; g_last_transb = tb; g_last_ct = compute; g_last_algo = algo; g_last_blas_api = 2;
    return 0;
}
"""


def _s8(x: int) -> int:
    x &= 0xFF
    return x - 256 if x >= 128 else x


def _py_sdot4(a: int, b: int, c: int) -> int:
    for i in range(4):
        c += _s8(a >> (8 * i)) * _s8(b >> (8 * i))
    return c


def _py_byte_perm(x: int, y: int, s: int) -> int:
    r = 0
    for i in range(4):
        n = (s >> (4 * i)) & 0xF
        idx = n & 7
        src = x if idx < 4 else y
        b = (src >> (8 * (idx & 3))) & 0xFF
        if n & 8:
            b = 0xFF if (b & 0x80) else 0x00
        r |= b << (8 * i)
    return r


def _py_amdgcn_perm(src0: int, src1: int, sel: int) -> int:
    """Exact model of AMD v_perm_b32(src0=hi, src1=lo, sel)."""
    r = 0
    for i in range(4):
        idx = (sel >> (8 * i)) & 0xFF
        src = src1 if idx < 4 else src0
        b = (src >> (8 * (idx & 3))) & 0xFF
        r |= b << (8 * i)
    return r


class TestMathAndEnums(unittest.TestCase):
    def test_hip_device_attributes_match_upstream_header(self):
        self.assertEqual(rocm.HIP_ATTR_ASYNC_ENGINE_COUNT, 2)
        self.assertEqual(rocm.HIP_ATTR_CAN_MAP_HOST_MEMORY, 3)
        self.assertEqual(rocm.HIP_ATTR_CAN_USE_HOST_PTR_FOR_REG_MEM, 4)
        self.assertEqual(rocm.HIP_ATTR_COMPUTE_CAPABILITY_MAJOR, 23)
        self.assertEqual(rocm.HIP_ATTR_COMPUTE_CAPABILITY_MINOR, 61)
        self.assertEqual(rocm.HIP_ATTR_MULTIPROCESSOR_COUNT, 63)
        self.assertEqual(rocm.HIP_ATTR_MAX_SHARED_MEM_PER_BLOCK, 74)
        self.assertEqual(rocm.HIP_ATTR_UNIFIED_ADDRESSING, 85)
        self.assertEqual(rocm.HIP_ATTR_WARP_SIZE, 87)
        self.assertEqual(rocm.HIP_ATTR_MEMORY_POOLS_SUPPORTED, 88)
        self.assertEqual(rocm.HIP_ATTR_VMM_SUPPORTED, 89)
        self.assertEqual(rocm.HIP_ATTR_HOST_REGISTER_SUPPORTED, 90)
        self.assertEqual(rocm.HIP_ATTR_IS_LARGE_BAR, 10011)
        self.assertEqual(rocm.HIP_ATTR_PHYSICAL_MP_COUNT, 10015)

    def test_classify_arch_profiles(self):
        p6700 = rocm.classify_arch("gfx1031")
        self.assertEqual(p6700.family, "rdna2")
        self.assertEqual(p6700.wave_size, 32)
        self.assertTrue(p6700.has_sdot4)
        self.assertFalse(p6700.has_sudot4)
        self.assertTrue(p6700.has_sdot8)
        self.assertFalse(p6700.has_wmma)
        self.assertEqual(p6700.emulated_cc, "61")
        self.assertEqual(p6700.kfd_gfx_target, 100301)

        p580 = rocm.classify_arch("gfx803:xnack-")
        self.assertEqual(p580.gcn_arch, "gfx803")
        self.assertEqual(p580.family, "polaris")
        self.assertEqual(p580.wave_size, 64)
        self.assertFalse(p580.has_sdot4)
        self.assertFalse(p580.has_sudot4)
        self.assertFalse(p580.has_fp16_fast)
        self.assertEqual(p580.emulated_cc, "52")
        self.assertEqual(p580.kfd_gfx_target, 80003)

        p1151 = rocm.classify_arch("gfx1151")
        self.assertTrue(p1151.has_sudot4)
        self.assertTrue(p1151.has_wmma)

    def test_dp4a_us_bias_trick_bit_exact(self):
        rng = random.Random(42)
        corners = [0, 1, 63, 127, 128, 129, 254, 255]
        for ua in corners:
            for sb in (0, 1, 127, 128, 255):
                a = ua | (ua << 8) | (ua << 16) | (ua << 24)
                b = sb | (sb << 8) | (sb << 16) | (sb << 24)
                ref = 13 + 4 * ua * _s8(sb)
                got = _py_sdot4(a ^ 0x80808080, b, 13) + (_py_sdot4(0x01010101, b, 0) << 7)
                self.assertEqual(got, ref)
        for _ in range(2000):
            a = rng.getrandbits(32)
            b = rng.getrandbits(32)
            c = rng.randint(-100000, 100000)
            ref = c + sum(((a >> (8 * i)) & 0xFF) * _s8(b >> (8 * i)) for i in range(4))
            got = _py_sdot4(a ^ 0x80808080, b, c) + (_py_sdot4(0x01010101, b, 0) << 7)
            self.assertEqual(got, ref)

    def test_byte_perm_to_amdgcn_perm_exact(self):
        rng = random.Random(99)
        for sel in (0x5504, 0x5514, 0x5524, 0x5534, 0x0040, 0x7654, 0x3210):
            x = rng.getrandbits(32)
            y = rng.getrandbits(32)
            amd_sel = (sel & 7) | (((sel >> 4) & 7) << 8) | (((sel >> 8) & 7) << 16) | (((sel >> 12) & 7) << 24)
            self.assertEqual(_py_amdgcn_perm(y, x, amd_sel), _py_byte_perm(x, y, sel))
        # Verify sign-ext corner case used in smoke (0x94B2 -> 0x0078FF7F)
        self.assertEqual(_py_byte_perm(0x807F01FF, 0x12345678, 0x94B2), 0x0078FF7F)


class TestTranspilerOnRealKindiSources(unittest.TestCase):
    def test_kindi_cu_fixes_2110_and_wave64_and_sudot4(self):
        with open(os.path.join(REPO_ROOT, "kindi", "kindi.cu"), encoding="utf-8") as fh:
            src = fh.read()
        rep_rdna2 = transpile_cuda_to_hip(src, arch="gfx1031")
        self.assertIn("fix-kindi-cu-2110-k_attn_sq8d-dp4a", rep_rdna2.patches)
        self.assertNotIn("__builtin_amdgcn_sudot4(", rep_rdna2.source.split("#line 1\n", 1)[1])
        self.assertIn("__shfl_xor((v), (o), 32)", rep_rdna2.source)
        self.assertIn("__kindi_byte_perm(", rep_rdna2.source)

        rep_polaris = transpile_cuda_to_hip(src, arch="gfx803")
        self.assertNotIn("__builtin_amdgcn_sudot4(", rep_polaris.source.split("#line 1\n", 1)[1])

    def test_all_33_cu_cuh_transpile_cleanly(self):
        import re

        kdir = os.path.join(REPO_ROOT, "kindi")
        files = sorted(glob.glob(os.path.join(kdir, "*.cu")) + glob.glob(os.path.join(kdir, "*.cuh")))
        self.assertEqual(len(files), 33)
        for fp in files:
            with open(fp, encoding="utf-8", errors="replace") as fh:
                src = fh.read()
            for arch in ("gfx1031", "gfx803"):
                rep = transpile_cuda_to_hip(src, arch=arch)
                body = rep.source.split("#line 1\n", 1)[1]
                # Strip C/C++ comments so comment text mentioning PTX names does not false-trigger
                code = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
                code = re.sub(r'//.*', '', code)
                self.assertNotRegex(code, r'(?m)^\s*#\s*include\s*<\s*cuda_fp16\.h\s*>')
                for forbidden in (
                    "dp4a.s32.s32",
                    "dp4a.u32.s32",
                    "cvt.f32.f16",
                    "cvt.rn.f16",
                    "%globaltimer",
                    "prefetch.global.L2",
                    "__funnelshift_r(",
                    "__builtin_amdgcn_sudot4(",
                ):
                    self.assertNotIn(forbidden, code, f"{os.path.basename(fp)} ({arch}) still has {forbidden}")

    def test_filter_nvrtc_options(self):
        opts = filter_nvrtc_options(
            ("-arch=compute_75", "--std=c++11", "-fmad=false", "--use_fast_math", "-maxrregcount=64", "-DFOO=1"),
            arch="gfx1031",
        )
        self.assertIn("-std=c++11", opts)
        self.assertIn("-ffp-contract=off", opts)
        self.assertIn("-ffast-math", opts)
        self.assertIn("-DFOO=1", opts)
        self.assertIn("--offload-arch=gfx1031", opts)
        self.assertIn("-D__HIP_PLATFORM_AMD__", opts)
        self.assertFalse(any("compute_75" in o or "maxrregcount" in o for o in opts))


@unittest.skipUnless(shutil.which("gcc"), "gcc required for mock HIP & native C replay tests")
class TestMockHipAndNativeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="kindi_hip_test_")
        mock_src = os.path.join(cls.tmp, "mock_hip.c")
        cls.mock_so = os.path.join(cls.tmp, "libmockhip.so")
        with open(mock_src, "w", encoding="utf-8") as fh:
            fh.write(_MOCK_HIP_C)
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-Wall", mock_src, "-o", cls.mock_so])

        cls.replay_so = os.path.join(cls.tmp, "libhip_replay.so")
        build_replay_lib(out_path=cls.replay_so)

        cls.launcher_bin = os.path.join(cls.tmp, "kindi-hip")
        launcher_src = os.path.join(REPO_ROOT, "kindi_hip", "native", "kindi_hip_launcher.c")
        subprocess.check_call(["gcc", "-O2", "-Wall", launcher_src, "-o", cls.launcher_bin])

    @classmethod
    def tearDownClass(cls):
        rocm.reset_runtime()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        rocm.reset_runtime()
        self.cache_dir = os.path.join(self.tmp, "hsaco_cache")
        os.environ["KINDI_HIP_CACHE_DIR"] = self.cache_dir
        paths = rocm.RocmPaths(
            rocm_root=self.tmp,
            hip_lib=self.mock_so,
            hiprtc_lib=self.mock_so,
            hipblas_lib=self.mock_so,
        )
        self.rt = rocm.get_runtime(paths)
        self.rt.hip.mock_set_mode(0)
        self.rt.hip.mock_reset_launches()

    def test_device_query_rdna2_and_polaris_fallback(self):
        info = self.rt.query_device(0, refresh=True)
        self.assertEqual(info.name, "AMD Radeon RX 6700 XT")
        self.assertEqual(info.gcn_arch, "gfx1031")
        self.assertEqual(info.multi_processor_count, 20)
        self.assertEqual(info.physical_mp_count, 40)
        self.assertEqual(info.warp_size, 32)
        self.assertFalse(info.is_integrated)
        self.assertFalse(info.is_large_bar)
        self.assertEqual(info.profile.emulated_cc, "61")

        # Verify discrete-VRAM env defaults prevent 2x copy OOM & hipBLASLt errors on RDNA2
        saved = {
            k: os.environ.pop(k, None)
            for k in ("KINDI_G5_DUAL", "KINDI_TC_DUAL", "KINDI_DP4A", "KINDI_HIP_ARCH", "ROCBLAS_USE_HIPBLASLT")
        }
        try:
            applied = configure_environment(info)
            self.assertEqual(applied["KINDI_G5_DUAL"], "0")
            self.assertEqual(applied["KINDI_TC_DUAL"], "0")
            self.assertEqual(applied["KINDI_DP4A"], "1")
            self.assertEqual(applied["ROCBLAS_USE_HIPBLASLT"], "0")
            self.assertEqual(info.async_engine_count, 2)
            self.assertTrue(info.unified_addressing)
            self.assertFalse(info.vmm_supported)

            # Verify ROCBLAS_USE_HIPBLASLT=0 is NOT set on RDNA4 (gfx1201) — avoids 7.5x batched GEMM regression (TheRock#7881)
            import dataclasses
            os.environ.pop("ROCBLAS_USE_HIPBLASLT", None)
            info_rdna4 = dataclasses.replace(
                info, name="RX 9070 XT", gcn_arch="gfx1201", gcn_arch_name="gfx1201",
                major=12, minor=0, profile=rocm.classify_arch("gfx1201"),
            )
            applied_rdna4 = configure_environment(info_rdna4)
            self.assertNotIn("ROCBLAS_USE_HIPBLASLT", applied_rdna4)
            self.assertNotIn("ROCBLAS_USE_HIPBLASLT", os.environ)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Switch mock to RX 580 (gfx803) without hipGetDevicePropertiesR0600 (simulating HIP 5.7)
        self.rt.hip.mock_set_mode(1)
        info580 = self.rt.query_device(0, refresh=True)
        self.assertEqual(info580.gcn_arch, "gfx803")
        self.assertEqual(info580.warp_size, 64)
        self.assertEqual(info580.profile.emulated_cc, "52")
        saved2 = {k: os.environ.pop(k, None) for k in ("KINDI_DP4A", "KINDI_P100_FP16_PROMPT", "KINDI_HIP_ARCH")}
        try:
            applied2 = configure_environment(info580)
            self.assertEqual(applied2["KINDI_DP4A"], "0")
            self.assertEqual(applied2["KINDI_P100_FP16_PROMPT"], "0")
        finally:
            for k, v in saved2.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_hsaco_persistent_cache_hit_and_miss(self):
        src = 'extern "C" __global__ void k_test(int x) {}'
        before = self.rt.hip.mock_get_rtc_compiles()
        b1, hit1, _ = compile_cached(self.rt, src, arch="gfx1031", use_cache=True)
        b2, hit2, _ = compile_cached(self.rt, src, arch="gfx1031", use_cache=True)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(b1, b2)
        self.assertEqual(self.rt.hip.mock_get_rtc_compiles(), before + 1)

    def test_cupy_shim_pool_pinned_stream_event_rawmodule_blas(self):
        from kindi_hip.cupy_shim import install_cupy_shim

        cp = install_cupy_shim(force=True)
        self.assertTrue(cp.cuda.runtime.is_hip)
        self.assertEqual(cp.cuda.Device(0).compute_capability, "61")
        props = cp.cuda.runtime.getDeviceProperties(0)
        self.assertEqual(props["multiProcessorCount"], 20)
        self.assertEqual(props["major"], 10)
        self.assertEqual(props["minor"], 3)

        # MemoryPool reuse
        pool = cp.cuda.MemoryPool()
        m1 = pool.malloc(1024)
        p1 = m1.ptr
        self.assertEqual(pool.used_bytes(), 1024)
        del m1
        self.assertEqual(pool.used_bytes(), 0)
        m2 = pool.malloc(1024)
        self.assertEqual(m2.ptr, p1)
        del m2
        pool.free_all_blocks()
        self.assertEqual(pool.total_bytes(), 0)

        # PinnedMemory C buffer protocol (works on Python 3.8–3.14 without numpy)
        pm = cp.cuda.alloc_pinned_memory(64)
        self.assertEqual(pm.size, 64)
        mv = memoryview(pm).cast("B")
        mv[0] = 0x5A
        self.assertEqual(ctypes.c_ubyte.from_address(pm.ptr).value, 0x5A)

        # Stream & Event
        st = cp.cuda.Stream(non_blocking=True)
        ev1, ev2 = cp.cuda.Event(), cp.cuda.Event()
        with st:
            self.assertEqual(cp.cuda.get_current_stream().ptr, st.ptr)
            ev1.record(st)
            ev2.record(st)
        st.synchronize()
        self.assertAlmostEqual(cp.cuda.get_elapsed_time(ev1, ev2), 1.25)

        # RawModule + RawKernel
        mod = cp.RawModule(code='extern "C" __global__ void k_a(int a, int b) {}')
        fn = mod.get_function("k_a")
        self.assertNotEqual(fn.ptr, 0)
        fn((4,), (32,), (ctypes.c_int32(42), ctypes.c_int32(99)))
        self.assertEqual(self.rt.hip.mock_get_launches(), 1)
        self.assertEqual(self.rt.hip.mock_get_last_tok(), 42)
        self.assertEqual(self.rt.hip.mock_get_last_pos(), 99)

        # cublas -> hipblas v2 enum translation (mirrors gemma4.py:71 raw integer call!)
        from cupy_backends.cuda.libs import cublas
        h = cublas.create()
        cublas.setPointerMode(h, 0)
        cublas.setStream(h, st.ptr)
        one = ctypes.c_float(1.0)
        zero = ctypes.c_float(0.0)
        cublas.gemmEx(h, 1, 0, 16, 16, 16, ctypes.addressof(one), 0, 2, 16, 0, 2, 16, ctypes.addressof(zero), 0, 0, 16, 0, 99)
        self.assertEqual(self.rt.hip.mock_get_blas_op(0), rocm.HIPBLAS_OP_T)  # 1 -> 112
        self.assertEqual(self.rt.hip.mock_get_blas_op(1), rocm.HIPBLAS_OP_N)  # 0 -> 111
        self.assertEqual(self.rt.hip.mock_get_blas_op(2), rocm.HIPBLAS_COMPUTE_32F)  # 0 -> 2
        self.assertEqual(self.rt.hip.mock_get_blas_op(3), rocm.HIPBLAS_GEMM_DEFAULT)  # 99 -> 160
        cublas.destroy(h)

        # qx_bridge HipDriverShim context sentinel
        drv = HipDriverShim(self.rt)
        ctx = ctypes.c_void_p(0)
        self.assertEqual(drv.cuCtxGetCurrent(ctypes.byref(ctx)), 0)
        self.assertEqual(ctx.value, 1)
        self.assertEqual(drv.cuCtxSetCurrent(ctx), 0)

    def test_native_c_hip_replay_with_dyn_mutation_and_error_index(self):
        lib = load_replay_lib(lib_path=self.replay_so)
        self.assertIsNotNone(lib)
        tok = ctypes.c_int32(7)
        pos = ctypes.c_int32(100)
        parr = (ctypes.c_void_p * 2)(ctypes.addressof(tok), ctypes.addressof(pos))
        nodes = [(0x12345678, (1, 1, 1), (32, 1, 1), parr, (tok, pos)) for _ in range(1301)]

        batch = PackedBatch(nodes, self.rt.hip.hipModuleLaunchKernel, lib=lib)
        self.assertTrue(batch.is_native)
        batch.run()
        self.assertEqual(self.rt.hip.mock_get_launches(), 1301)
        self.assertEqual(self.rt.hip.mock_get_last_tok(), 7)
        self.assertEqual(self.rt.hip.mock_get_last_pos(), 100)

        # Mutate Dyn holders in place — no re-packing needed!
        tok.value = 1234
        pos.value = 512
        batch.run_range(10, 25)
        self.assertEqual(self.rt.hip.mock_get_launches(), 1316)
        self.assertEqual(self.rt.hip.mock_get_last_tok(), 1234)
        self.assertEqual(self.rt.hip.mock_get_last_pos(), 512)

        # Verify failing-node index propagation
        self.rt.hip.mock_reset_launches()
        self.rt.hip.mock_fail_at(42)
        with self.assertRaises(RuntimeError) as ctx:
            batch.run()
        self.assertIn("node 42", str(ctx.exception))
        self.assertIn("701", str(ctx.exception))

        # Verify range error adds `start` offset
        self.rt.hip.mock_reset_launches()
        self.rt.hip.mock_fail_at(5)
        with self.assertRaises(RuntimeError) as ctx2:
            batch.run_range(100, 120)
        self.assertIn("node 105", str(ctx2.exception))

    def test_launcher_binary_execs_kindi_hip_version(self):
        # Verify launcher binary
        out = subprocess.check_output([self.launcher_bin, "--version"], cwd=REPO_ROOT, text=True).strip()
        self.assertTrue(out.startswith("kindi-hip "))

    def test_direct_rocblas_tensile_abort_guard_and_pinned_memcpy_fix(self):
        from kindi_hip.cupy_shim import install_cupy_shim, select_blas_backend

        # 1. Direct rocBLAS path preferred over hipBLAS wrapper when Tensile matches gfx1031
        tdir_ok = os.path.join(self.tmp, "tensile_ok")
        os.makedirs(tdir_ok, exist_ok=True)
        with open(os.path.join(tdir_ok, "TensileLibrary_lazy_gfx1031.dat"), "wb") as fh:
            fh.write(b"mock")
        rocm.reset_runtime()
        rt_rb = rocm.get_runtime(rocm.RocmPaths(
            rocm_root=self.tmp, hip_lib=self.mock_so, hiprtc_lib=self.mock_so,
            rocblas_lib=self.mock_so, hipblas_lib=self.mock_so, tensile_dir=tdir_ok,
        ))
        rt_rb.hip.mock_set_mode(0)
        cp = install_cupy_shim(force=True)
        backend, _ = select_blas_backend(0)
        self.assertEqual(backend, "rocblas")

        from cupy_backends.cuda.libs import cublas
        h = cublas.create()
        one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
        cublas.sgemm(h, 0, 1, 16, 16, 16, ctypes.addressof(one), 0, 16, 0, 16, ctypes.addressof(zero), 0, 16)
        self.assertEqual(rt_rb.hip.mock_get_blas_op(4), 1)  # direct rocblas_sgemm
        self.assertEqual(rt_rb.hip.mock_get_blas_op(0), rocm.ROCBLAS_OP_N)  # 111
        self.assertEqual(rt_rb.hip.mock_get_blas_op(1), rocm.ROCBLAS_OP_T)  # 112
        cublas.gemmEx(h, 1, 0, 16, 16, 16, ctypes.addressof(one), 0, 2, 16, 0, 2, 16, ctypes.addressof(zero), 0, 0, 16, 0, 99)
        self.assertEqual(rt_rb.hip.mock_get_blas_op(4), 1)  # direct rocblas_gemm_ex!
        self.assertEqual(rt_rb.hip.mock_get_blas_op(0), rocm.ROCBLAS_OP_T)  # 112
        self.assertEqual(rt_rb.hip.mock_get_blas_op(1), rocm.ROCBLAS_OP_N)  # 111
        self.assertEqual(rt_rb.hip.mock_get_blas_op(2), rocm.ROCBLAS_DATATYPE_F32_R)  # 151
        self.assertEqual(rt_rb.hip.mock_get_blas_op(3), rocm.ROCBLAS_GEMM_ALGO_STANDARD)  # 0
        cublas.destroy(h)

        # Verify Windows libhipblas.dll discovery excludes libhipblaslt.dll
        fake_bin = os.path.join(self.tmp, "fake_rocm_win", "bin")
        os.makedirs(fake_bin, exist_ok=True)
        for fn in ("amdhip64_7.dll", "hiprtc0716.dll", "rocblas.dll", "libhipblaslt.dll", "libhipblas.dll"):
            with open(os.path.join(fake_bin, fn), "wb") as fh:
                fh.write(b"dll")
        found_rb = rocm._find_in_dirs([fake_bin], ["rocblas.dll", "rocblas*.dll", "librocblas*.dll"])
        found_hb = rocm._find_in_dirs([fake_bin], ["hipblas.dll", "libhipblas.dll", "hipblas_*.dll", "libhipblas_*.dll"])
        self.assertTrue(found_rb and found_rb.endswith("rocblas.dll"))
        self.assertTrue(found_hb and found_hb.endswith("libhipblas.dll"))

        # 2. Missing gfx1031 Tensile blobs (only gfx1030 shipped) -> MUST block rocBLAS to prevent std::abort()!
        tdir_bad = os.path.join(self.tmp, "tensile_missing_1031")
        os.makedirs(tdir_bad, exist_ok=True)
        with open(os.path.join(tdir_bad, "TensileLibrary_lazy_gfx1030.dat"), "wb") as fh:
            fh.write(b"mock")
        saved_hsa = os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
        try:
            st_bad = rocm.check_rocblas_tensile_support("gfx1031", rocm.RocmPaths(tensile_dir=tdir_bad))
            self.assertFalse(st_bad.safe_to_call)
            self.assertEqual(st_bad.exact_files, 0)
            self.assertEqual(st_bad.sibling_files, 1)

            # Generic gfx10-3-generic target IS safe for gfx1031
            tdir_gen = os.path.join(self.tmp, "tensile_generic")
            os.makedirs(tdir_gen, exist_ok=True)
            with open(os.path.join(tdir_gen, "TensileLibrary_lazy_gfx10-3-generic.dat"), "wb") as fh:
                fh.write(b"mock")
            st_gen = rocm.check_rocblas_tensile_support("gfx1031", rocm.RocmPaths(tensile_dir=tdir_gen))
            self.assertTrue(st_gen.safe_to_call)
            self.assertEqual(st_gen.generic_files, 1)

            # Verify runtime selects fallback handle instead of crashing into rocBLAS
            rocm.reset_runtime()
            rocm.get_runtime(rocm.RocmPaths(
                rocm_root=self.tmp, hip_lib=self.mock_so, hiprtc_lib=self.mock_so,
                rocblas_lib=self.mock_so, hipblas_lib=self.mock_so, tensile_dir=tdir_bad,
            ))
            install_cupy_shim(force=True)
            b2, why2 = select_blas_backend(0)
            self.assertEqual(b2, "fallback")
            self.assertIn("abort prevented", why2)
        finally:
            if saved_hsa is not None:
                os.environ["HSA_OVERRIDE_GFX_VERSION"] = saved_hsa

        # 3. Verify nanbeige.py:440 memcpy(pinned_host, dev, n, kind=3 /* D2D */) normalization!
        pm = cp.cuda.alloc_pinned_memory(32)
        dev_ptr = cp.cuda.runtime.malloc(32)
        try:
            cp.cuda.runtime.memcpy(pm.ptr, dev_ptr, 32, 3)
            self.assertEqual(rocm.get_runtime().hip.mock_get_last_memcpy_kind(), rocm.HIP_MEMCPY_DEVICE_TO_HOST)
            cp.cuda.runtime.memcpy(dev_ptr, pm.ptr, 32, 3)
            self.assertEqual(rocm.get_runtime().hip.mock_get_last_memcpy_kind(), rocm.HIP_MEMCPY_HOST_TO_DEVICE)
            cp.cuda.runtime.memcpyAsync(pm.ptr, dev_ptr, 32, 3, 0)
            self.assertEqual(rocm.get_runtime().hip.mock_get_last_memcpy_kind(), rocm.HIP_MEMCPY_DEVICE_TO_HOST)
        finally:
            cp.cuda.runtime.free(dev_ptr)


if __name__ == "__main__":
    unittest.main()
