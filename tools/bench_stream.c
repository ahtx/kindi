/* Stream the model file from the page cache with N threads and report GB/s.
 * Tells us whether the Inkling MoE stages (12.5-16 GB/s effective) are at the
 * machine's memory ceiling or whether the kernels still have headroom.
 *
 * Build: gcc -O2 -o bench_stream.exe tools/bench_stream.c
 * Run:   bench_stream.exe E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf [threads]
 */
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

static const unsigned char* g_base;
static size_t g_sz;
static int g_nth;
static volatile LONG64 g_sink;

static DWORD WINAPI worker(LPVOID p) {
    int id = (int)(intptr_t)p;
    size_t per = g_sz / (size_t)g_nth;
    size_t b = (size_t)id * per;
    size_t e = (id == g_nth - 1) ? g_sz : b + per;
    unsigned long long s = 0;
    for (size_t i = b; i < e; i += 64) s += g_base[i];
    InterlockedAdd64(&g_sink, (LONG64)s);
    return 0;
}

static double now(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s file [threads]\n", argv[0]); return 2; }
    int nth = argc > 2 ? atoi(argv[2]) : 12;
    HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed\n"); return 2; }
    LARGE_INTEGER fs;
    GetFileSizeEx(h, &fs);
    g_sz = (size_t)fs.QuadPart;
    HANDLE m = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
    g_base = (const unsigned char*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!g_base) { fprintf(stderr, "map failed\n"); return 2; }
    g_nth = nth;

    HANDLE th[64];
    for (int pass = 0; pass < 3; pass++) {
        g_sink = 0;
        double t0 = now();
        for (int i = 0; i < nth; i++) th[i] = CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)i, 0, NULL);
        WaitForMultipleObjects((DWORD)nth, th, TRUE, INFINITE);
        for (int i = 0; i < nth; i++) CloseHandle(th[i]);
        double dt = now() - t0;
        printf("pass %d: %.4f s  %.1f GB/s  (%d threads, %.2f GB, sink %lld)\n",
               pass, dt, (double)g_sz / dt / 1e9, nth, (double)g_sz / 1e9, (long long)g_sink);
    }
    return 0;
}
