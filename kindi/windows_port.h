/* kindi/windows_port.h - Windows compatibility for kindi CPU expert code (MinGW-w64).
 * Provides POSIX APIs that MinGW lacks. Used only on _WIN32. */
#ifndef KINDI_WINDOWS_PORT_H
#define KINDI_WINDOWS_PORT_H
#if defined(_WIN32) || defined(__CYGWIN__)

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
/* 64-bit file offsets for >4GB GGUF files. Must be before sys/stat.h. */
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#ifndef _LARGEFILE_SOURCE
#define _LARGEFILE_SOURCE 1
#endif

#include <windows.h>
#include <malloc.h>    /* _aligned_malloc for posix_memalign */
#include <pthread.h>   /* MinGW-w64 winpthreads */
#include <sched.h>
#include <io.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stdatomic.h>
#include <intrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- sleep helpers (nanosleep/clock_gettime provided by MinGW winpthreads) ---- */
#ifndef sleep
#define sleep(s) Sleep((DWORD)((s) * 1000))
#endif
#ifndef usleep
#define usleep(us) Sleep((DWORD)(((us) + 999) / 1000))
#endif
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif

/* ---- cpu_set_t (MinGW sched.h may not provide it) ---- */
#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
#endif
#ifndef __KINDI_CPUSET_DEFINED
#define __KINDI_CPUSET_DEFINED
#define __KINDI_NFDBITS (8 * (int)sizeof(unsigned long))
typedef struct { unsigned long __bits[CPU_SETSIZE / (8 * sizeof(unsigned long))]; } cpu_set_t;
static inline void CPU_ZERO(cpu_set_t *s) { memset(s, 0, sizeof(*s)); }
static inline void CPU_SET(int cpu, cpu_set_t *s) { s->__bits[cpu / __KINDI_NFDBITS] |= 1UL << (cpu % __KINDI_NFDBITS); }
static inline void CPU_CLR(int cpu, cpu_set_t *s) { s->__bits[cpu / __KINDI_NFDBITS] &= ~(1UL << (cpu % __KINDI_NFDBITS)); }
static inline int  CPU_ISSET(int cpu, const cpu_set_t *s) { return (s->__bits[cpu / __KINDI_NFDBITS] >> (cpu % __KINDI_NFDBITS)) & 1UL; }
static inline int CPU_COUNT(const cpu_set_t *s) { int n=0; for(int i=0;i<CPU_SETSIZE;i++) if(CPU_ISSET(i,s)) n++; return n; }
#endif

/* ---- affinity ---- */
static inline int pthread_setaffinity_np(pthread_t thread, size_t cpusetsize, const cpu_set_t *cpuset) {
    (void)thread; (void)cpusetsize;
    DWORD_PTR mask = 0;
    for (int i = 0; i < 64 && i < CPU_SETSIZE; i++) {
        if (CPU_ISSET(i, cpuset)) mask |= ((DWORD_PTR)1ULL << i);
    }
    /* kindi calls this from within the thread itself */
    return SetThreadAffinityMask(GetCurrentThread(), mask) ? 0 : -1;
}
static inline int pthread_attr_setaffinity_np(pthread_attr_t *attr, size_t cpusetsize, const cpu_set_t *cpuset) {
    (void)attr; (void)cpusetsize; (void)cpuset;
    return 0; /* no-op; thread pins itself after start */
}

/* ---- futex via Windows WaitOnAddress / WakeByAddressAll ----
 *
 * The original port busy-spun in the wait and made the wake a no-op: with a 12-thread
 * expert pool on a 6-core host the worker threads burned ~11 cores of CPU while the
 * main thread tried to drive the GPU (measured cpu/wall = 11.3x), which starved the
 * decode loop. WaitOnAddress/WakeByAddress* give real block/wake semantics and are
 * resolved at runtime so any MinGW import set works (they are Windows 8+ kernel32). */
#define FUTEX_WAIT_PRIVATE 0
#define FUTEX_WAKE_PRIVATE 1
#define SYS_futex 202
#define SYS_mbind 237
#define SYS_getcpu 309
#define SYS_set_mempolicy 238
/* Linux-only names the engine references but that have no Windows meaning:
   SCHED_IDLE is accepted and treated as the normal policy, and move_pages
   reports "unsupported" so the NUMA code takes its documented fallback. */
#ifndef SCHED_IDLE
#define SCHED_IDLE 5
#endif
#ifndef SYS_move_pages
#define SYS_move_pages 279
#endif

typedef BOOL (WINAPI *kindi_wait_on_address_fn)(volatile VOID*, PVOID, SIZE_T, DWORD);
typedef VOID (WINAPI *kindi_wake_by_address_fn)(PVOID);

static inline kindi_wait_on_address_fn _kindi_wait_on_address(void) {
    static kindi_wait_on_address_fn fn = NULL;
    static LONG state = 0;
    LONG s = InterlockedCompareExchange(&state, 1, 0);
    if (s == 2) return fn;                    /* resolved (or unavailable) */
    if (s == 0) {                             /* we resolve it */
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        fn = k32 ? (kindi_wait_on_address_fn)(void*)GetProcAddress(k32, "WaitOnAddress") : NULL;
        InterlockedExchange(&state, 2);
    } else {
        while (InterlockedCompareExchange(&state, 1, 1) != 2) YieldProcessor();
    }
    return fn;
}
static inline kindi_wake_by_address_fn _kindi_wake_by_address_all(void) {
    static kindi_wake_by_address_fn fn = NULL;
    static LONG state = 0;
    LONG s = InterlockedCompareExchange(&state, 1, 0);
    if (s == 2) return fn;
    if (s == 0) {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        fn = k32 ? (kindi_wake_by_address_fn)(void*)GetProcAddress(k32, "WakeByAddressAll") : NULL;
        InterlockedExchange(&state, 2);
    } else {
        while (InterlockedCompareExchange(&state, 1, 1) != 2) YieldProcessor();
    }
    return fn;
}

static inline long _kindi_futex_wait(volatile void *addr, unsigned val, DWORD timeout) {
    kindi_wait_on_address_fn wait = _kindi_wait_on_address();
    if (wait) {
        /* WaitOnAddress compares *addr against expected and blocks until it differs
         * (or the timeout). It does the compare atomically, so no lost wakeup. */
        unsigned expected = val;
        DWORD ms = (timeout == INFINITE) ? INFINITE : timeout;
        wait((volatile VOID*)addr, (PVOID)&expected, sizeof(unsigned), ms);
        return 0;
    }
    /* fallback: bounded spin (older Windows without the API) */
    volatile unsigned *p = (volatile unsigned *)addr;
    for (DWORD i = 0; i < 200000; i++) {
        if (*p != val) return 0;
        if ((i & 15) == 15) SwitchToThread(); else YieldProcessor();
    }
    if (*p == val) Sleep(1);
    return 0;
}
static inline long _kindi_futex_wake(volatile void *addr, int count) {
    (void)count;
    kindi_wake_by_address_fn wake = _kindi_wake_by_address_all();
    if (wake) wake((PVOID)addr);
    return 0;
}

static inline long syscall(long num, ...) {
    if (num == SYS_futex) {
        va_list ap; va_start(ap, num);
        volatile void *addr = va_arg(ap, volatile void *);
        int op = va_arg(ap, int);
        unsigned val = va_arg(ap, unsigned);
        va_end(ap);
        if (op == FUTEX_WAIT_PRIVATE) return _kindi_futex_wait(addr, val, INFINITE);
        if (op == FUTEX_WAKE_PRIVATE) return _kindi_futex_wake(addr, (int)val);
        return 0;
    }
    if (num == SYS_getcpu) {
        va_list ap; va_start(ap, num);
        unsigned *cpu = va_arg(ap, unsigned *);
        unsigned *node = va_arg(ap, unsigned *);
        va_end(ap);
        if (cpu) *cpu = 0;
        if (node) *node = 0;
        return 0;
    }
    if (num == SYS_move_pages) return -1;   /* no NUMA page migration here: unsupported */
    return 0; /* set_mempolicy/mbind: no-op */
}

/* ---- mincore: only used to pick pages for NUMA page migration, which this
        platform has no equivalent for (SYS_move_pages returns -1 above), so
        report "not supported" and let the caller skip that block. ---- */
static inline int mincore(void *addr, size_t len, unsigned char *vec) {
    (void)addr; (void)len; (void)vec;
    return -1;
}

/* ---- mmap/munmap/madvise ---- */
#ifndef PROT_READ
#define PROT_READ  1
#define PROT_WRITE 2
#define PROT_EXEC  4
#define PROT_NONE  0
#endif
#ifndef MAP_SHARED
#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_FAILED    ((void*)-1)
#define MAP_FIXED     0x10
#define MAP_NORESERVE 0x40
#endif
#ifndef MADV_NORMAL
#define MADV_NORMAL     0
#define MADV_RANDOM     1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED   3
#define MADV_DONTNEED   4
#define MADV_HUGEPAGE   14
#define MADV_NOHUGEPAGE 15
#define MADV_COLLAPSE   25
#endif

static inline void *mmap(void *addr, size_t length, int prot, int flags, int fd, long long offset) {
    (void)addr;
    DWORD protect = PAGE_READONLY;
    if ((prot & PROT_WRITE)) protect = PAGE_READWRITE;
    if ((prot & PROT_EXEC))  protect = (prot & PROT_WRITE) ? PAGE_EXECUTE_READWRITE : PAGE_EXECUTE_READ;
    if (flags & MAP_ANONYMOUS) {
        void *p = VirtualAlloc(NULL, length, MEM_RESERVE | MEM_COMMIT, protect);
        return p ? p : MAP_FAILED;
    }
    if (fd >= 0) {
        HANDLE hFile = (HANDLE)_get_osfhandle(fd);
        if (hFile == INVALID_HANDLE_VALUE) return MAP_FAILED;
        HANDLE hMap = CreateFileMappingA(hFile, NULL, protect, 0, 0, NULL);
        if (!hMap) return MAP_FAILED;
        DWORD access = (prot & PROT_WRITE) ? FILE_MAP_ALL_ACCESS : FILE_MAP_READ;
        void *p = MapViewOfFile(hMap, access, (DWORD)((unsigned long long)offset >> 32),
                                (DWORD)((unsigned long long)offset & 0xffffffffULL), length);
        CloseHandle(hMap);
        return p ? p : MAP_FAILED;
    }
    return MAP_FAILED;
}
static inline int munmap(void *addr, size_t length) {
    (void)length;
    if (UnmapViewOfFile(addr)) return 0;
    if (VirtualFree(addr, 0, MEM_RELEASE)) return 0;
    return -1;
}
static inline int madvise(void *addr, size_t length, int advice) { (void)addr; (void)length; (void)advice; return 0; }

/* ---- posix_memalign (MinGW's msvcrt has no export). The buffers allocated through this are the
 * persistent weight/pool blocks (never freed); anything freed must use _aligned_free. ---- */
static inline int posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    void *p = _aligned_malloc(size, alignment);
    if (!p) return 12; /* ENOMEM */
    *memptr = p;
    return 0;
}

/* ---- overlapped expert-file handles ----
 * MinGW's open() makes a SYNCHRONOUS handle; ReadFile then ignores the OVERLAPPED offset and
 * the store would read every expert from the file pointer. CreateFile with FILE_FLAG_OVERLAPPED
 * makes the pread below use the 64-bit offset for real. */
static inline int kindi_open_overlapped(const char *path) {
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    int fd = _open_osfhandle((intptr_t)h, _O_RDONLY | _O_BINARY);
    if (fd < 0) CloseHandle(h);
    return fd;
}

/* ---- pread ---- */
static inline long long pread(int fd, void *buf, size_t count, long long offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)((unsigned long long)offset & 0xffffffffULL);
    ov.OffsetHigh = (DWORD)((unsigned long long)offset >> 32);
    DWORD nread = 0;
    errno = 0;
    if (!ReadFile(h, buf, (DWORD)count, &nread, &ov)) {
        DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) { errno = (int)err; return -1; }
        if (!GetOverlappedResult(h, &ov, &nread, TRUE)) { errno = (int)GetLastError(); return -1; }
    }
    return (long long)nread;
}

/* ---- misc ---- */
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#define POSIX_FADV_DONTNEED 4
static inline int posix_fadvise(int fd, long long offset, long long len, int advice) {
    (void)fd; (void)offset; (void)len; (void)advice; return 0;
}
#ifndef _SC_NPROCESSORS_ONLN
#define _SC_NPROCESSORS_ONLN 84
#endif
#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 29
#endif
static inline long sysconf(int name) {
    SYSTEM_INFO si; GetSystemInfo(&si);
    if (name == _SC_NPROCESSORS_ONLN) return (long)si.dwNumberOfProcessors;
    if (name == _SC_PAGESIZE) return (long)si.dwPageSize;
    return -1;
}

/* aligned_alloc: route free() to _aligned_free for tracked pointers.
 * Thread-local tracking is safe because kindi allocates/frees scratch per thread. */
static __thread void **_kindi_aligned_ptrs = NULL;
static __thread int _kindi_aligned_n = 0;
static __thread int _kindi_aligned_cap = 0;
static inline void *_kindi_aligned_alloc(size_t align, size_t size) {
    void *p = _aligned_malloc(size ? size : 1, align);
    if (!p) return NULL;
    if (_kindi_aligned_n >= _kindi_aligned_cap) {
        int ncap = _kindi_aligned_cap ? _kindi_aligned_cap * 2 : 64;
        void **np = (void**)realloc(_kindi_aligned_ptrs, ncap * sizeof(void*));
        if (!np) { _aligned_free(p); return NULL; }
        _kindi_aligned_ptrs = np; _kindi_aligned_cap = ncap;
    }
    _kindi_aligned_ptrs[_kindi_aligned_n++] = p;
    return p;
}
static inline void _kindi_free(void *p) {
    if (!p) return;
    for (int i = 0; i < _kindi_aligned_n; i++) {
        if (_kindi_aligned_ptrs[i] == p) {
            _kindi_aligned_ptrs[i] = _kindi_aligned_ptrs[--_kindi_aligned_n];
            _aligned_free(p);
            return;
        }
    }
    free(p);
}
#define aligned_alloc(align, size) _kindi_aligned_alloc(align, size)
#define free(p) _kindi_free(p)

/* MinGW supports __thread natively (emutls). Do NOT redefine to __declspec(thread)
 * because __declspec(thread) is broken in LoadLibrary-loaded DLLs and MinGW may ignore it. */

/* ---- dlfcn: only the optional GPU library (KINDI_DSV_GPU_LIB) loads through it ---- */
#ifndef RTLD_NOW
#define RTLD_NOW 2
#endif
#ifndef RTLD_LOCAL
#define RTLD_LOCAL 0
#endif
static inline void *dlopen(const char *path, int flags) { (void)flags; return (void *)LoadLibraryA(path); }
static inline void *dlsym(void *h, const char *sym) { return (void *)GetProcAddress((HMODULE)h, sym); }
static inline int dlclose(void *h) { return FreeLibrary((HMODULE)h) ? 0 : -1; }
static inline char *dlerror(void) {
    static char msg[128];
    _snprintf(msg, sizeof msg, "win32 error %lu", (unsigned long)GetLastError());
    return msg;
}

/* ---- dirent: the engine walks /proc/self/task, absent here. An empty listing
        is the path the caller already handles (it returns 0 tasks). ---- */
#ifndef KIND_WINDOWS_DIRENT
#define KIND_WINDOWS_DIRENT
typedef struct _kindi_DIR DIR;
struct dirent { char d_name[260]; };
static inline DIR *opendir(const char *p) { (void)p; return NULL; }
static inline struct dirent *readdir(DIR *d) { (void)d; return NULL; }
static inline int closedir(DIR *d) { (void)d; return 0; }
#endif

#endif /* _WIN32 */
#endif /* KINDI_WINDOWS_PORT_H */
