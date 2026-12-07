/* kindi_hip/native/hip_replay.c — Zero-overhead C batch kernel replay for Kindi HIP plans.
 *
 * Replaces Python's per-kernel ctypes loop in kindi/spec.py (Replay.launch) and kindi/tp.py:
 *   ~1,301 hipModuleLaunchKernel calls/token in Python ctypes ≈ 20.8 ms/token
 *   Single C call to kindi_hip_replay(...)                    ≈  2–3 ms/token (~7–10x faster dispatch)
 *
 * Because Kindi's plan.set(tok, pos, toks, vals) mutates the ctypes Dyn holders in place,
 * each node's `params` (void**) pointer stays valid across every token without rebuilding.
 *
 * Build:
 *   Linux:   gcc -O3 -shared -fPIC -o libhip_replay.so hip_replay.c
 *   Windows: cl /O2 /LD /Fe:hip_replay.dll hip_replay.c
 *        or: clang -O3 -shared -o hip_replay.dll hip_replay.c
 *
 * Copyright (c) 2026 — Standalone add-on for Kindi (AGPL-3.0-only).
 */
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
  #define KINDI_EXPORT __declspec(dllexport)
#else
  #define KINDI_EXPORT __attribute__((visibility("default")))
#endif

typedef int (*hipModuleLaunchKernel_fn)(
    void*        f,
    unsigned int gridDimX,
    unsigned int gridDimY,
    unsigned int gridDimZ,
    unsigned int blockDimX,
    unsigned int blockDimY,
    unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void*        stream,
    void**       kernelParams,
    void**       extra
);

typedef struct KindiHipNode {
    void*        func;
    unsigned int gx, gy, gz;
    unsigned int bx, by, bz;
    unsigned int shared_mem;
    unsigned int _pad;
    void**       params;
} KindiHipNode;

/* Replay `count` pre-packed kernel nodes sequentially on `stream`.
 * Returns:
 *    0 on success (all launches returned hipSuccess == 0)
 *   hipError code (> 0 or != 0) on failure, and writes failing node index to *failed_index (if non-NULL).
 */
KINDI_EXPORT int kindi_hip_replay(
    uintptr_t           launch_fn_addr,
    const KindiHipNode* nodes,
    int                 count,
    void*               stream,
    int*                failed_index
) {
    if (count <= 0) {
        return 0;
    }
    if (!launch_fn_addr || !nodes) {
        if (failed_index) *failed_index = -1;
        return 1; /* hipErrorInvalidValue */
    }
    hipModuleLaunchKernel_fn launch = (hipModuleLaunchKernel_fn)launch_fn_addr;
    for (int i = 0; i < count; ++i) {
        const KindiHipNode* n = &nodes[i];
        int rc = launch(
            n->func,
            n->gx, n->gy, n->gz,
            n->bx, n->by, n->bz,
            n->shared_mem,
            stream,
            n->params,
            NULL
        );
        if (rc != 0) {
            if (failed_index) *failed_index = i;
            return rc;
        }
    }
    return 0;
}

/* Replay a range [start, end) of nodes (useful for segmented TP plans with event sync). */
KINDI_EXPORT int kindi_hip_replay_range(
    uintptr_t           launch_fn_addr,
    const KindiHipNode* nodes,
    int                 start,
    int                 end,
    void*               stream,
    int*                failed_index
) {
    if (end <= start) {
        return 0;
    }
    int local_fail = -1;
    int rc = kindi_hip_replay(launch_fn_addr, nodes + start, end - start, stream, &local_fail);
    if (rc != 0 && failed_index) {
        *failed_index = (local_fail >= 0) ? (start + local_fail) : local_fail;
    }
    return rc;
}

/* ABI handshake helper: returns sizeof(KindiHipNode) so Python validates struct packing. */
KINDI_EXPORT int kindi_hip_replay_abi_version(void) {
    return (1 << 16) | (int)sizeof(KindiHipNode);
}
