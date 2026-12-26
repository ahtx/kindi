/* Kindi Monitor: a tray app for the Kindi servers on this PC (and on the LAN), in the style of Amir's Fluid monitor.

   The UI thread only paints. One worker thread polls: /health of each Kindi server, NVML for each NVIDIA card, PDH
   and Win32 for the host. A second, short-lived thread runs a control (start, stop, restart, model) when the user
   asks for one. The tray popup is tiny and closes when it loses focus; the dashboard is a normal resizable window.
   docs/dev/F8-WINDOWS.md has the design: the telemetry list and its sources, discovery, controls, update rates.

   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md. */

#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#define _CRT_SECURE_NO_WARNINGS
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <winhttp.h>
#include <pdh.h>
#include <ws2ipdef.h>
#include <iphlpapi.h>
#include <psapi.h>
#include <dwmapi.h>
#include <commctrl.h>
#include <stdarg.h>
#include <wctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <math.h>
#include "json.h"

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "iphlpapi.lib")
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "comctl32.lib")

#define APP_VERSION L"1.3.2"

/* ------------------------------------------------------------------ GDI+ flat API (C has no gdiplus.h) */
typedef struct { UINT32 version; ULONG_PTR callback; BOOL suppress_bg, suppress_codecs; } GdiStartup;
typedef struct { float x, y; } GPointF;
__declspec(dllimport) int __stdcall GdiplusStartup(ULONG_PTR *, const GdiStartup *, void *);
__declspec(dllimport) void __stdcall GdiplusShutdown(ULONG_PTR);
__declspec(dllimport) int __stdcall GdipCreateFromHDC(HDC, void **);
__declspec(dllimport) int __stdcall GdipDeleteGraphics(void *);
__declspec(dllimport) int __stdcall GdipSetSmoothingMode(void *, int);
__declspec(dllimport) int __stdcall GdipSetPixelOffsetMode(void *, int);
__declspec(dllimport) int __stdcall GdipCreatePen1(unsigned int, float, int, void **);
__declspec(dllimport) int __stdcall GdipDeletePen(void *);
__declspec(dllimport) int __stdcall GdipDrawEllipse(void *, void *, float, float, float, float);
__declspec(dllimport) int __stdcall GdipDrawArc(void *, void *, float, float, float, float, float, float);
__declspec(dllimport) int __stdcall GdipDrawLines(void *, void *, const GPointF *, int);
__declspec(dllimport) int __stdcall GdipCreateSolidFill(unsigned int, void **);
__declspec(dllimport) int __stdcall GdipDeleteBrush(void *);
__declspec(dllimport) int __stdcall GdipFillPolygon(void *, void *, const GPointF *, int, int);
__declspec(dllimport) int __stdcall GdipFillEllipse(void *, void *, float, float, float, float);

/* ------------------------------------------------------------------ look (Fluid's palette) */
#define INK   RGB(8, 8, 8)
#define PANEL RGB(17, 17, 17)
#define LIME  RGB(202, 243, 28)
#define EDGE  RGB(35, 35, 35)
#define GREY  RGB(154, 154, 154)
#define DIM   RGB(96, 96, 96)
#define PAPER RGB(255, 255, 255)
#define CYAN  RGB(64, 200, 224)
#define RED   RGB(255, 84, 84)
#define AMBER RGB(255, 180, 40)
#define ARGB_OF(c, a) (((unsigned)(a) << 24) | ((unsigned)GetRValue(c) << 16) | ((unsigned)GetGValue(c) << 8) | GetBValue(c))

/* ------------------------------------------------------------------ limits and rates */
#define MAX_SRV 32
#define MAX_CARD 8
#define MAX_SLOT 8
#define HIST 300                 /* points in each graph: 2.5 min at 500 ms, 25 min at 5 s */
#define FAST_MS 500              /* a window is open */
#define SLOW_MS 5000             /* tray only */
#define DISCOVER_OPEN_MS 30000
#define DISCOVER_TRAY_MS 60000
#define WM_TRAY (WM_APP + 2)
#define WM_DATA (WM_APP + 1)
#define LOG_CAP 40

enum { K_UNKNOWN, K_NATIVE, K_WSL_DOCKER, K_WSL_UNIT, K_DOCKER, K_LAN };
static const wchar_t *KIND_NAME[] = { L"local", L"native", L"WSL docker", L"WSL service", L"Docker Desktop", L"LAN" };
enum { SRC_PORT, SRC_PLAN, SRC_INSTALL, SRC_MANUAL, SRC_ROUTE };
static const wchar_t *SRC_NAME[] = { L"port", L"plan", L"installer", L"added", L"front door" };

typedef struct { float v[HIST]; int n, head; } Ring;
#define RATE_N 64                /* polls kept for the rate (10 s at 0.5 s, and more) */
#define RATE_WINDOW_S 10.0       /* the rate is tokens over the last 10 s of polls */

typedef struct {
    char phase[24];
    double read, to_read, reused, generated, elapsed;
} SlotInfo;

typedef struct {
    /* identity */
    wchar_t host[64];
    int port, source, kind;
    wchar_t name[64];            /* container, unit or plan server name */
    wchar_t distro[64];          /* WSL distro */
    DWORD pid;                   /* native: the process that owns the port */
    ULONGLONG born;              /* its creation time (PID reuse check) */
    wchar_t image[MAX_PATH];
    int started_here;            /* started by this monitor */
    /* state */
    int online, kindi, front, models_401, offline_polls;
    long long next_poll;
    char err[96];
    char model[64], version[32], commit[16], head[16], phase[24], device[8], gpu_uuid[48], gpu_pci[24];
    char draft_method[24], drafter[48];
    int draft_on, dspark;
    double ctx, uptime, gpu_free, gpu_total;
    double prompt_tokens, reused, read, to_read, generated, elapsed;
    double requests, prompt_total, completion_total, cached_total;
    double q_chat, q_bg, yields, accept;
    int slots_n, slots_busy;
    SlotInfo slot[MAX_SLOT];
    double last_ptps, last_wtps, last_tokens;
    double write_tps, read_tps;   /* observed between polls */
    Ring wtps, rtps;
    double prev_gen, prev_read, prev_ptok;
    long long prev_t;
    double proc_cpu, proc_mb;     /* native: the server process */
    ULONGLONG prev_cpu_100ns;
    int card;                     /* index into the card list, or -1 */
    int gone;                     /* removed by the user (an added server) */
    int has_stats, has_uptime, has_head, has_device, has_gpu;
    char experts[96], calib[96];  /* the DeepSeek server's experts field, in words */
    /* the server's own card (1.0 /health: gpu_name, gpu_util_pct, ...): what a remote server reports; a field the
       server leaves out stays unknown (its bit in rgpu is 0), never 0 */
    char rgpu_name[64], inst[40];  /* inst: /health instance.id (Kindi 1.0) */
    int rgpu;                     /* RG_* bits: which of the fields below the server sent */
    double r_util, r_used, r_total, r_temp, r_power, r_limit;
    Ring r_util_h, r_power_h;
    /* MAX write and MAX read: the highest rates seen, held until the user clears them (and kept in monitor.ini) */
    double max_w, max_r, saved_w, saved_r;
    double last_sig, peak_sig;    /* the server's "last request" record: counted once per new request */
    long long win_t;              /* the observed-rate window: its start, and the counters then */
    double win_gen, win_read, win_ptok, win_reused;
    int dsv;                      /* the DeepSeek server (its /health "state"): see read_health */
    float sw_dt[RATE_N], sw_w[RATE_N], sw_r[RATE_N];   /* the last polls: seconds, tokens written, tokens read */
    int sw_n, sw_head;
    /* a server whose prompt counter does not move while it reads (it jumps to the end when reading is done):
       the card says "reading prompt, N s"; at the jump the read rate of the whole interval is back-filled (estimated:
       the views mark it with "≈") */
    int reading_nolive, req_nolive, req_polls, nolive_seen, max_r_est;
    double req_id, req_read0, reading_s;
    int bf_pending;               /* a back-fill for the history (hist_update takes it) */
    double bf_tokens, bf_dur;
    long long bf_end_ms;
    double best_ptps;             /* the highest prompt speed it reported for a request */
    double jump_tok;              /* prompt tokens that arrived as a jump (a cached prefix restored): reused, not read */
    int clear_peaks;              /* set by the UI; the worker clears the peaks at its next merge */
    int peaks_loaded;
    char unit_state[24];          /* a WSL unit that does not answer: systemctl is-active (activating, inactive, failed) */
    wchar_t wsl_user[32];         /* the Linux user of a WSL systemd unit */
    char life[32];                /* "starting (warming model)", "stopping": what the monitor is doing to it */
    char fields[96][96];          /* every scalar of /health, flattened: "state.phase = reading prompt" */
    int nfields;
    char model_ids[16][48];       /* `kindi models --json`: ids for the selector */
    wchar_t model_label[16][96];  /* "id  5.9 GB, one card, downloaded" */
    int model_n;
} Server;

typedef struct {
    char name[64], uuid[48], pci[24];
    double used_mib, total_mib, util, mem_util, temp, power_w, limit_w, fan, sm_mhz, mem_mhz;
    int gen, width, max_gen, max_width;
    unsigned long long throttle;
    double rx_kbs, tx_kbs;
    Ring util_h, power_h, temp_h;
} Card;

typedef struct {
    wchar_t name[64];
    double cpu, ram_used_gb, ram_total_gb, ram_pct, commit_gb, commit_limit_gb, commit_pct, disk_pct, disk_free_gb,
           net_in_kbs, net_out_kbs;
    Ring cpu_h, ram_h;
} Host;

enum { RG_UTIL = 1, RG_MEM = 2, RG_TEMP = 4, RG_POWER = 8, RG_LIMIT = 16, RG_NAME = 32 };
enum { CK_OK, CK_WARN, CK_FAIL, CK_INFO };
enum { WS_NONE, WS_CHECKING, WS_CHECKED, WS_INSTALLING, WS_STARTING, WS_ATTACHED };
typedef struct { int state; wchar_t name[48]; wchar_t why[240]; } WslCheck;
typedef struct {
    int stage, ncheck, wsl_off, need_install, gpu_ok, disk_ok, installed, can_install, can_start;
    WslCheck check[12];
    wchar_t model[48], distro[64], user[32], status[160], install_step[160], install_last[160];
    DWORD install_pid;
    HANDLE install_proc;
} WslFlow;

typedef struct {
    Server srv[MAX_SRV];
    int nsrv;
    Card card[MAX_CARD];
    int ncard;
    int nvml;
    Host host;
    wchar_t log[LOG_CAP][120];
    int nlog;
    int busy_control;            /* a control is running */
    double self_cpu, self_mb;    /* this monitor */
    WslFlow wsl;                 /* a model that runs in WSL: its checks, install and start */
} State;

static CRITICAL_SECTION g_lock;
#define DSV_PORT 8101         /* the DeepSeek server (tools/install_dsv41.sh) */
static void wsl_install_progress(void);
static void wsl_check(void);
static void open_dash(void);
static void draw_wsl_panel(HDC mem, int x, int y, int w, int H, const State *st);
static State g_state;            /* written by the worker under g_lock, copied by the UI */
static HINSTANCE g_inst;
static HWND g_main;              /* hidden owner of the tray icon */
static HWND g_popup, g_dash;
static HANDLE g_stop, g_wake;
static int g_dpi = 96, g_dash_dpi = 96;
static int g_poll_ms_fast = FAST_MS;
static wchar_t g_dir[MAX_PATH];  /* the monitor's own folder: %LOCALAPPDATA%\Kindi (history, test output) */
static wchar_t g_logdir[MAX_PATH]; /* the log folder of every Kindi program: %LOCALAPPDATA%\Kindi\logs (kindi logs) */
static wchar_t g_kdir[MAX_PATH]; /* %LOCALAPPDATA%\Kindi, where install.ps1 keeps state.json and install.log */
static wchar_t g_exe_dir[MAX_PATH];
static ULONG_PTR g_gdi;
static HICON g_icon_idle, g_icon_busy, g_icon_off;
static int g_icon_state = -1;
static int g_selected;           /* the server shown in the dashboard */
static long long g_tray_toggle;  /* when a tray activation last toggled the popup */
static long long g_popup_hid;    /* when the popup last hid (a tray click right after must not reopen it) */
static HINTERNET g_http;

#define S(v) MulDiv((v), g_dpi, 96)

/* ------------------------------------------------------------------ tiny helpers */
static long long now_ms(void) { return (long long)GetTickCount64(); }

static void ring_push(Ring *r, double v) {
    r->v[r->head] = (float)v;
    r->head = (r->head + 1) % HIST;
    if (r->n < HIST) r->n++;
}

static double ring_at(const Ring *r, int i) {  /* i = 0 is the oldest */
    int start = (r->head - r->n + HIST) % HIST;
    return r->v[(start + i) % HIST];
}

static double ring_max(const Ring *r) {
    double m = 0;
    int i;
    for (i = 0; i < r->n; i++) if (ring_at(r, i) > m) m = ring_at(r, i);
    return m;
}

static void utf8_to_w(const char *s, wchar_t *out, int cap) {
    if (!s) s = "";
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, out, cap) <= 0) out[0] = 0;
    out[cap - 1] = 0;
}

static void copy_a(char *dst, int cap, const char *src) {
    if (!src) src = "";
    strncpy(dst, src, (size_t)cap - 1);
    dst[cap - 1] = 0;
}

static void log_file(const wchar_t *text) {
    wchar_t path[MAX_PATH];
    char buf[600];
    SYSTEMTIME st;
    DWORD done;
    HANDLE f;
    int n;
    swprintf(path, MAX_PATH, L"%s\\monitor.log", g_logdir);
    f = CreateFileW(path, FILE_APPEND_DATA, FILE_SHARE_READ, NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return;
    GetLocalTime(&st);
    n = snprintf(buf, sizeof buf, "%04u-%02u-%02u %02u:%02u:%02u %ls\n", st.wYear, st.wMonth, st.wDay, st.wHour,
                 st.wMinute, st.wSecond, text);
    if (n > 0) WriteFile(f, buf, (DWORD)min(n, (int)sizeof buf - 1), &done, NULL);
    CloseHandle(f);
}

/* an action line: kept for the dashboard's log and written to %LOCALAPPDATA%\Kindi\logs\monitor.log */
static void remember(const wchar_t *fmt, ...) {
    wchar_t body[100], line[120];
    SYSTEMTIME st;
    va_list ap;
    va_start(ap, fmt);
    _vsnwprintf(body, 99, fmt, ap);
    va_end(ap);
    body[99] = 0;
    GetLocalTime(&st);
    swprintf(line, 120, L"%02u:%02u:%02u  %s", st.wHour, st.wMinute, st.wSecond, body);
    EnterCriticalSection(&g_lock);
    if (g_state.nlog == LOG_CAP) {
        MoveMemory(g_state.log[0], g_state.log[1], sizeof g_state.log[0] * (LOG_CAP - 1));
        g_state.nlog--;
    }
    wcscpy(g_state.log[g_state.nlog++], line);
    LeaveCriticalSection(&g_lock);
    log_file(body);
    if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
}

/* ------------------------------------------------------------------ settings (%APPDATA%\Kindi\monitor.ini) */
static wchar_t g_ini[MAX_PATH];

static int ini_int(const wchar_t *key, int dflt) { return (int)GetPrivateProfileIntW(L"monitor", key, dflt, g_ini); }
static void ini_set_int(const wchar_t *key, int v) {
    wchar_t b[24];
    swprintf(b, 24, L"%d", v);
    WritePrivateProfileStringW(L"monitor", key, b, g_ini);
}

/* ------------------------------------------------------------------ HTTP (WinHTTP, no proxy) */
static int http_get(const wchar_t *host, int port, const wchar_t *path, int timeout_ms, char **out, int *status) {
    HINTERNET c = NULL, r = NULL;
    DWORD code = 0, len = sizeof code, avail = 0, got = 0;
    char *buf = NULL;
    int size = 0, cap = 0, ok = 0;
    *out = NULL;
    *status = 0;
    if (!g_http) return 0;
    c = WinHttpConnect(g_http, host, (INTERNET_PORT)port, 0);
    if (!c) return 0;
    r = WinHttpOpenRequest(c, L"GET", path, NULL, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!r) goto done;
    WinHttpSetTimeouts(r, timeout_ms, timeout_ms, timeout_ms, timeout_ms);
    if (!WinHttpSendRequest(r, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) goto done;
    if (!WinHttpReceiveResponse(r, NULL)) goto done;
    WinHttpQueryHeaders(r, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, NULL, &code, &len, NULL);
    *status = (int)code;
    for (;;) {
        if (!WinHttpQueryDataAvailable(r, &avail) || !avail) break;
        if (size + (int)avail + 1 > cap) {
            char *nb;
            cap = (size + (int)avail + 1) * 2;
            if (cap > (4 << 20)) break;              /* a /health is a few KB */
            nb = (char *)realloc(buf, (size_t)cap);
            if (!nb) break;
            buf = nb;
        }
        if (!WinHttpReadData(r, buf + size, avail, &got) || !got) break;
        size += (int)got;
    }
    if (buf) buf[size] = 0;
    *out = buf;
    buf = NULL;
    ok = size > 0;
done:
    free(buf);
    if (r) WinHttpCloseHandle(r);
    if (c) WinHttpCloseHandle(c);
    return ok;
}

static JNode *get_json(const wchar_t *host, int port, const wchar_t *path, int timeout_ms, int *status, char *err, int errcap) {
    char *body = NULL;
    JNode *j = NULL;
    if (http_get(host, port, path, timeout_ms, &body, status)) j = json_parse(body, (int)strlen(body));
    else if (err) snprintf(err, (size_t)errcap, *status ? "HTTP %d" : "no answer", *status);
    free(body);
    return j;
}

/* ------------------------------------------------------------------ run a command (hidden), capture its output */
static int run_capture(const wchar_t *cmd, char *out, int cap, DWORD timeout_ms, DWORD *exit_code) {
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE rd = NULL, wr = NULL;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    wchar_t *line;
    int n = 0;
    DWORD got, start = GetTickCount();
    if (out && cap) out[0] = 0;
    if (exit_code) *exit_code = (DWORD)-1;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return 0;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = NULL;
    line = _wcsdup(cmd);
    if (!line || !CreateProcessW(NULL, line, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        free(line);
        CloseHandle(rd);
        CloseHandle(wr);
        return 0;
    }
    free(line);
    CloseHandle(wr);
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL) && avail) {
            char tmp[4096];
            if (!ReadFile(rd, tmp, min(avail, (DWORD)sizeof tmp), &got, NULL) || !got) break;
            if (out && n + (int)got < cap) { memcpy(out + n, tmp, got); n += (int)got; out[n] = 0; }
            continue;
        }
        if (WaitForSingleObject(pi.hProcess, 50) == WAIT_OBJECT_0) {
            while (PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL) && avail) {
                char tmp[4096];
                if (!ReadFile(rd, tmp, min(avail, (DWORD)sizeof tmp), &got, NULL) || !got) break;
                if (out && n + (int)got < cap) { memcpy(out + n, tmp, got); n += (int)got; out[n] = 0; }
            }
            break;
        }
        if (GetTickCount() - start > timeout_ms) { TerminateProcess(pi.hProcess, 1); break; }
    }
    if (exit_code) GetExitCodeProcess(pi.hProcess, exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(rd);
    return 1;
}

/* ------------------------------------------------------------------ NVML (nvml.dll from the driver, loaded at run time) */
typedef struct { unsigned long long total, free, used; } NvmlMemory;
typedef struct { unsigned int gpu, memory; } NvmlUtil;
typedef struct { char busIdLegacy[16]; unsigned int domain, bus, device, pciDeviceId, pciSubSystemId; char busId[32]; } NvmlPci;
typedef int (*Fn0)(void);
typedef int (*FnCount)(unsigned int *);
typedef int (*FnHandle)(unsigned int, void **);
typedef int (*FnMem)(void *, NvmlMemory *);
typedef int (*FnUtil)(void *, NvmlUtil *);
typedef int (*FnStr)(void *, char *, unsigned int);
typedef int (*FnPci)(void *, NvmlPci *);
typedef int (*FnU1)(void *, unsigned int *);
typedef int (*FnU2)(void *, int, unsigned int *);
typedef int (*FnU64)(void *, unsigned long long *);
static struct {
    HMODULE dll;
    Fn0 shutdown;
    FnCount count;
    FnHandle handle;
    FnMem mem;
    FnUtil util;
    FnStr name, uuid;
    FnPci pci;
    FnU2 temp, clock, pcie_thru;
    FnU1 power, limit, fan, gen, width, max_gen, max_width;
    FnU64 throttle;
    unsigned int n;
    void *dev[MAX_CARD];
} nv;

static int nvml_open(void) {
    Fn0 init;
    unsigned int i;
    wchar_t path[MAX_PATH];
    nv.dll = LoadLibraryW(L"nvml.dll");
    if (!nv.dll && GetEnvironmentVariableW(L"ProgramW6432", path, MAX_PATH)) {
        wcscat(path, L"\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        nv.dll = LoadLibraryW(path);
    }
    if (!nv.dll) return 0;
#define NV(field, type, name) nv.field = (type)GetProcAddress(nv.dll, name)
    init = (Fn0)GetProcAddress(nv.dll, "nvmlInit_v2");
    NV(shutdown, Fn0, "nvmlShutdown");
    NV(count, FnCount, "nvmlDeviceGetCount_v2");
    NV(handle, FnHandle, "nvmlDeviceGetHandleByIndex_v2");
    NV(mem, FnMem, "nvmlDeviceGetMemoryInfo");
    NV(util, FnUtil, "nvmlDeviceGetUtilizationRates");
    NV(name, FnStr, "nvmlDeviceGetName");
    NV(uuid, FnStr, "nvmlDeviceGetUUID");
    NV(pci, FnPci, "nvmlDeviceGetPciInfo_v3");
    NV(temp, FnU2, "nvmlDeviceGetTemperature");
    NV(clock, FnU2, "nvmlDeviceGetClockInfo");
    NV(pcie_thru, FnU2, "nvmlDeviceGetPcieThroughput");
    NV(power, FnU1, "nvmlDeviceGetPowerUsage");
    NV(limit, FnU1, "nvmlDeviceGetEnforcedPowerLimit");
    NV(fan, FnU1, "nvmlDeviceGetFanSpeed");
    NV(gen, FnU1, "nvmlDeviceGetCurrPcieLinkGeneration");
    NV(width, FnU1, "nvmlDeviceGetCurrPcieLinkWidth");
    NV(max_gen, FnU1, "nvmlDeviceGetMaxPcieLinkGeneration");
    NV(max_width, FnU1, "nvmlDeviceGetMaxPcieLinkWidth");
    NV(throttle, FnU64, "nvmlDeviceGetCurrentClocksThrottleReasons");
#undef NV
    if (!init || !nv.count || !nv.handle || init() != 0) { FreeLibrary(nv.dll); nv.dll = NULL; return 0; }
    if (nv.count(&nv.n) != 0) nv.n = 0;
    if (nv.n > MAX_CARD) nv.n = MAX_CARD;
    for (i = 0; i < nv.n; i++) if (nv.handle(i, &nv.dev[i]) != 0) nv.dev[i] = NULL;
    return 1;
}

static void nvml_sample(Card *cards, int *ncard, int detail) {
    unsigned int i;
    for (i = 0; i < nv.n; i++) {
        Card *c = &cards[i];
        void *d = nv.dev[i];
        NvmlMemory m;
        NvmlUtil u;
        NvmlPci p;
        unsigned int v;
        if (!d) continue;
        if (!c->name[0] && nv.name) nv.name(d, c->name, sizeof c->name);
        if (!c->uuid[0] && nv.uuid) nv.uuid(d, c->uuid, sizeof c->uuid);
        if (!c->pci[0] && nv.pci && nv.pci(d, &p) == 0) {
            /* "00000000:02:00.0" -> "02:00.0", the form Kindi's /health and nvidia-smi -L use */
            const char *s = strchr(p.busId, ':');
            copy_a(c->pci, sizeof c->pci, s ? s + 1 : p.busId);
        }
        if (nv.mem && nv.mem(d, &m) == 0) { c->used_mib = m.used / 1048576.0; c->total_mib = m.total / 1048576.0; }
        if (nv.util && nv.util(d, &u) == 0) { c->util = u.gpu; c->mem_util = u.memory; }
        if (nv.temp && nv.temp(d, 0, &v) == 0) c->temp = v;
        if (nv.power && nv.power(d, &v) == 0) c->power_w = v / 1000.0;
        if (nv.limit && nv.limit(d, &v) == 0) c->limit_w = v / 1000.0;
        if (nv.fan && nv.fan(d, &v) == 0) c->fan = v;
        if (nv.clock && nv.clock(d, 1, &v) == 0) c->sm_mhz = v;   /* NVML_CLOCK_SM */
        if (nv.clock && nv.clock(d, 2, &v) == 0) c->mem_mhz = v;  /* NVML_CLOCK_MEM */
        if (nv.gen && nv.gen(d, &v) == 0) c->gen = (int)v;
        if (nv.width && nv.width(d, &v) == 0) c->width = (int)v;
        if (nv.max_gen && nv.max_gen(d, &v) == 0) c->max_gen = (int)v;
        if (nv.max_width && nv.max_width(d, &v) == 0) c->max_width = (int)v;
        if (nv.throttle) nv.throttle(d, &c->throttle);
        if (detail && nv.pcie_thru) {   /* each call samples for about 20 ms: the dashboard only */
            if (nv.pcie_thru(d, 1, &v) == 0) c->rx_kbs = v;  /* NVML_PCIE_UTIL_RX_BYTES, KB/s */
            if (nv.pcie_thru(d, 0, &v) == 0) c->tx_kbs = v;
        }
        ring_push(&c->util_h, c->util);
        ring_push(&c->power_h, c->power_w);
        ring_push(&c->temp_h, c->temp);
    }
    *ncard = (int)nv.n;
}

/* ------------------------------------------------------------------ host: CPU (PDH), RAM, disk, network */
static PDH_HQUERY g_pdh;
static PDH_HCOUNTER g_pdh_cpu;
static ULONG64 g_net_in, g_net_out;
static long long g_net_t;

static void host_open(Host *h) {
    DWORD n = 64;
    GetComputerNameW(h->name, &n);
    if (PdhOpenQueryW(NULL, 0, &g_pdh) == ERROR_SUCCESS) {
        /* "% Processor Utility" is what Task Manager shows; older systems have only "% Processor Time" */
        if (PdhAddEnglishCounterW(g_pdh, L"\\Processor Information(_Total)\\% Processor Utility", 0, &g_pdh_cpu) != ERROR_SUCCESS)
            PdhAddEnglishCounterW(g_pdh, L"\\Processor(_Total)\\% Processor Time", 0, &g_pdh_cpu);
        PdhCollectQueryData(g_pdh);
    }
}

static void host_sample(Host *h) {
    MEMORYSTATUSEX ms;
    ULARGE_INTEGER avail, total, freeb;
    wchar_t home[MAX_PATH];
    PMIB_IF_TABLE2 t = NULL;
    PDH_FMT_COUNTERVALUE v;
    if (g_pdh && PdhCollectQueryData(g_pdh) == ERROR_SUCCESS &&
        PdhGetFormattedCounterValue(g_pdh_cpu, PDH_FMT_DOUBLE, NULL, &v) == ERROR_SUCCESS)
        h->cpu = v.doubleValue > 100 ? 100 : v.doubleValue;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        h->ram_total_gb = ms.ullTotalPhys / 1073741824.0;
        h->ram_used_gb = (ms.ullTotalPhys - ms.ullAvailPhys) / 1073741824.0;
        h->ram_pct = ms.dwMemoryLoad;
        /* commit charge, as Task Manager and Fluid show it: the page-file-backed limit and what is committed */
        h->commit_limit_gb = ms.ullTotalPageFile / 1073741824.0;
        h->commit_gb = (ms.ullTotalPageFile - ms.ullAvailPageFile) / 1073741824.0;
        h->commit_pct = ms.ullTotalPageFile ? 100.0 * (double)(ms.ullTotalPageFile - ms.ullAvailPageFile) / (double)ms.ullTotalPageFile : 0;
    }
    if (GetEnvironmentVariableW(L"USERPROFILE", home, MAX_PATH) && GetDiskFreeSpaceExW(home, &avail, &total, &freeb) && total.QuadPart)
    {
        h->disk_pct = 100.0 * (double)(total.QuadPart - freeb.QuadPart) / (double)total.QuadPart;
        h->disk_free_gb = freeb.QuadPart / 1073741824.0;
    }
    if (GetIfTable2(&t) == NO_ERROR) {
        ULONG64 in = 0, out = 0;
        ULONG i;
        long long now = now_ms();
        for (i = 0; i < t->NumEntries; i++) {
            MIB_IF_ROW2 *r = &t->Table[i];
            if (r->Type == IF_TYPE_SOFTWARE_LOOPBACK || r->OperStatus != IfOperStatusUp || !r->InterfaceAndOperStatusFlags.HardwareInterface)
                continue;
            in += r->InOctets;
            out += r->OutOctets;
        }
        if (g_net_t && now > g_net_t) {
            double s = (now - g_net_t) / 1000.0;
            h->net_in_kbs = (in >= g_net_in ? (double)(in - g_net_in) : 0) / 1024.0 / s;
            h->net_out_kbs = (out >= g_net_out ? (double)(out - g_net_out) : 0) / 1024.0 / s;
        }
        g_net_in = in;
        g_net_out = out;
        g_net_t = now;
        FreeMibTable(t);
    }
    ring_push(&h->cpu_h, h->cpu);
    ring_push(&h->ram_h, h->ram_pct);
}

/* ------------------------------------------------------------------ processes: who owns a port */
static ULONGLONG process_born(HANDLE p) {
    FILETIME c, e, k, u;
    if (!GetProcessTimes(p, &c, &e, &k, &u)) return 0;
    return ((ULONGLONG)c.dwHighDateTime << 32) | c.dwLowDateTime;
}

static DWORD port_owner(int port) {
    DWORD size = 0, pid = 0, i;
    MIB_TCPTABLE_OWNER_PID *t;
    GetExtendedTcpTable(NULL, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0);
    t = (MIB_TCPTABLE_OWNER_PID *)malloc(size);
    if (!t) return 0;
    if (GetExtendedTcpTable(t, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) == NO_ERROR) {
        for (i = 0; i < t->dwNumEntries; i++) {
            if (ntohs((u_short)t->table[i].dwLocalPort) == port) {
                DWORD a = t->table[i].dwLocalAddr;
                pid = t->table[i].dwOwningPid;
                if (a == htonl(INADDR_LOOPBACK) || a == 0) break;   /* prefer the loopback or wildcard listener */
            }
        }
    }
    free(t);
    return pid;
}

static void process_image(DWORD pid, wchar_t *out, int cap, ULONGLONG *born) {
    HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    DWORD n = (DWORD)cap;
    out[0] = 0;
    if (born) *born = 0;
    if (!p) return;
    if (!QueryFullProcessImageNameW(p, 0, out, &n)) out[0] = 0;
    if (born) *born = process_born(p);
    CloseHandle(p);
}

static const wchar_t *base_name(const wchar_t *path) {
    const wchar_t *s = wcsrchr(path, L'\\');
    return s ? s + 1 : path;
}

/* the kind of a local server, from the process that owns its port */
static void classify_local(Server *s) {
    DWORD pid = port_owner(s->port);
    wchar_t img[MAX_PATH];
    ULONGLONG born = 0;
    const wchar_t *b;
    if (!pid) return;
    process_image(pid, img, MAX_PATH, &born);
    b = base_name(img);
    if (!_wcsicmp(b, L"wslrelay.exe")) {
        if (s->kind != K_WSL_DOCKER && s->kind != K_WSL_UNIT) s->kind = K_WSL_DOCKER;   /* refined by wsl_scan */
    } else if (!_wcsicmp(b, L"com.docker.backend.exe") || !_wcsicmp(b, L"vpnkit.exe") || !_wcsicmp(b, L"com.docker.proxy.exe")) {
        s->kind = K_DOCKER;
    } else if (!_wcsicmp(b, L"python.exe") || !_wcsicmp(b, L"pythonw.exe") || !_wcsicmp(b, L"kindi.exe")) {
        s->kind = K_NATIVE;
        s->pid = pid;
        s->born = born;
        wcsncpy(s->image, img, MAX_PATH - 1);
    }
}

/* ------------------------------------------------------------------ servers: the list, polls, telemetry */
static Server *find_server(State *st, const wchar_t *host, int port) {
    int i;
    for (i = 0; i < st->nsrv; i++)
        if (st->srv[i].port == port && !_wcsicmp(st->srv[i].host, host)) return &st->srv[i];
    return NULL;
}

static Server *add_server(State *st, const wchar_t *host, int port, int source) {
    Server *s = find_server(st, host, port);
    if (s) {
        if (source < s->source || s->source == SRC_PORT) s->source = source;
        return s;
    }
    if (st->nsrv >= MAX_SRV) return NULL;
    s = &st->srv[st->nsrv++];
    ZeroMemory(s, sizeof *s);
    wcsncpy(s->host, host, 63);
    s->port = port;
    s->source = source;
    s->card = -1;
    if (_wcsicmp(host, L"127.0.0.1") && _wcsicmp(host, L"localhost")) s->kind = K_LAN;
    return s;
}

/* /health -> the server's fields. A server is Kindi only when it says so: a "kindi" version in /health (the
   plain server) or owned_by "kindi" in /v1/models (the DeepSeek server). {"status":"ok"} alone is llama.cpp. */
static void read_health(Server *s, JNode *h, long long now) {
    JNode *busy = json_get(h, "busy"), *slots, *each, *e;
    double gen, rd;
    int i;
    s->front = json_get(h, "servers") != NULL && json_get(h, "model") == NULL;
    if (s->front) s->kindi = 1;   /* kindi route, the front door: listed, no telemetry of its own */
    if (json_is(h, "kindi", J_STR)) {
        s->kindi = 1;
        copy_a(s->version, sizeof s->version, json_str(h, "kindi", ""));
    }
    s->has_stats = json_get(h, "stats") != NULL;
    s->has_uptime = json_get(h, "uptime_s") != NULL;
    s->has_head = json_is(h, "head", J_STR);
    s->has_device = json_is(h, "device", J_STR);
    s->has_gpu = json_get(h, "gpu_total_mib") != NULL;
    s->experts[0] = s->calib[0] = 0;
    if (json_is(h, "experts", J_OBJ)) {   /* the DeepSeek server (0.7): where the experts are, and the calibration */
        JNode *ex = json_get(h, "experts"), *cards = json_get(ex, "cards"), *c;
        char list[48] = "";
        for (c = cards ? cards->child : NULL; c; c = c->next)
            snprintf(list + strlen(list), sizeof list - strlen(list), "%s%d", list[0] ? "," : "", (int)c->num);
        snprintf(s->experts, sizeof s->experts, "%s%s%s%s%s", json_str(ex, "mode", "?"),
                 json_num(ex, "cache_gb", 0) > 0 ? ", RAM cache" : "", json_num(ex, "main_card", 0) ? ", main card" : "",
                 list[0] ? " + expert cards " : ", no expert card", list);
        if (json_is(ex, "calibration", J_OBJ)) {
            JNode *cal = json_get(ex, "calibration");
            double mp = json_num(cal, "max_pairs", -1);
            char cap[32];
            if (mp < 0) copy_a(cap, sizeof cap, "default pair cap");
            else if (mp == 0) copy_a(cap, sizeof cap, "no pair cap");
            else snprintf(cap, sizeof cap, "at most %d pair%s", (int)mp, mp == 1 ? "" : "s");
            snprintf(s->calib, sizeof s->calib, "%s, %s (%s)", cap, json_num(cal, "adaptive", 0) ? "adaptive cache" : "static",
                     json_str(cal, "source", "?"));
        } else if (json_is(ex, "calibration", J_NULL)) copy_a(s->calib, sizeof s->calib, "none (no expert card)");
    }
    copy_a(s->commit, sizeof s->commit, json_str(h, "commit", ""));
    copy_a(s->model, sizeof s->model, json_str(h, "model", s->model));
    copy_a(s->head, sizeof s->head, json_str(h, "head", ""));
    copy_a(s->device, sizeof s->device, json_str(h, "device", ""));
    copy_a(s->gpu_uuid, sizeof s->gpu_uuid, json_str(h, "gpu_uuid", ""));
    copy_a(s->gpu_pci, sizeof s->gpu_pci, json_str(h, "gpu_pci", ""));
    copy_a(s->inst, sizeof s->inst, json_str(h, "instance.id", ""));
    s->ctx = json_num(h, "ctx", s->ctx);
    s->uptime = json_num(h, "uptime_s", 0);
    s->gpu_free = json_num(h, "gpu_free_mib", 0);
    s->gpu_total = json_num(h, "gpu_total_mib", 0);
    s->rgpu = 0;
    s->rgpu_name[0] = 0;
    if (json_is(h, "gpu_name", J_STR)) { copy_a(s->rgpu_name, sizeof s->rgpu_name, json_str(h, "gpu_name", "")); s->rgpu |= RG_NAME; }
    if (json_is(h, "gpu_util_pct", J_NUM)) { s->r_util = json_num(h, "gpu_util_pct", 0); s->rgpu |= RG_UTIL; }
    if (json_is(h, "gpu_mem_used_mib", J_NUM) && json_num(h, "gpu_mem_total_mib", 0) > 0) {
        s->r_used = json_num(h, "gpu_mem_used_mib", 0);
        s->r_total = json_num(h, "gpu_mem_total_mib", 0);
        s->rgpu |= RG_MEM;
    }
    if (json_is(h, "gpu_temp_c", J_NUM)) { s->r_temp = json_num(h, "gpu_temp_c", 0); s->rgpu |= RG_TEMP; }
    if (json_is(h, "gpu_power_w", J_NUM)) { s->r_power = json_num(h, "gpu_power_w", 0); s->rgpu |= RG_POWER; }
    if (json_is(h, "gpu_power_limit_w", J_NUM)) { s->r_limit = json_num(h, "gpu_power_limit_w", 0); s->rgpu |= RG_LIMIT; }
    if (s->rgpu & RG_UTIL) ring_push(&s->r_util_h, s->r_util);
    if (s->rgpu & RG_POWER) ring_push(&s->r_power_h, s->r_power);
    s->requests = json_num(h, "stats.requests", 0);
    s->prompt_total = json_num(h, "stats.prompt_tokens", 0);
    s->completion_total = json_num(h, "stats.completion_tokens", 0);
    s->cached_total = json_num(h, "stats.cached_tokens", 0);
    s->q_chat = json_num(h, "queue.chat", 0);
    s->q_bg = json_num(h, "queue.background", 0);
    s->yields = json_num(h, "queue.yields", 0);
    s->draft_on = (int)json_num(h, "drafting.enabled", 0);
    copy_a(s->draft_method, sizeof s->draft_method, json_str(h, "drafting.method", ""));
    copy_a(s->drafter, sizeof s->drafter, json_str(h, "drafting.drafter", ""));
    s->accept = json_num(h, "drafting.last.acceptance", -1);
    s->dspark = (int)json_num(h, "dspark", 0);
    if (s->dspark) s->draft_on = 1;
    /* the last request: the plain server's last {prompt_tps, write_tps, tokens}; DeepSeek's last {prefill_tok_s,
       decode_tok_s, generated} */
    s->last_ptps = json_num(h, "last.prompt_tps", json_num(h, "last.prefill_tok_s", 0));
    s->last_wtps = json_num(h, "last.write_tps", json_num(h, "last.decode_tok_s", 0));
    s->last_tokens = json_num(h, "last.tokens", json_num(h, "last.generated", 0));
    /* progress: the plain server's "busy", or the DeepSeek server's "state" */
    if (busy && busy->type == J_OBJ) {
        const char *pr = json_str(busy, "prompt_read", "");
        copy_a(s->phase, sizeof s->phase, json_str(busy, "phase", "busy"));
        s->prompt_tokens = json_num(busy, "prompt_tokens", 0);
        s->reused = json_num(busy, "reused", 0);
        s->generated = json_num(busy, "generated", 0);
        s->elapsed = json_num(busy, "elapsed_s", 0);
        s->read = s->to_read = 0;
        if (pr[0]) sscanf(pr, "%lf/%lf", &s->read, &s->to_read);
    } else if (json_is(h, "state", J_OBJ)) {
        s->dsv = 1;
        /* DeepSeek: state {busy, phase, prompt, computed, generated, start_pos, prefill_s} */
        JNode *st = json_get(h, "state");
        int on = (int)json_num(st, "busy", 0);
        copy_a(s->phase, sizeof s->phase, on ? json_str(st, "phase", "busy") : "idle");
        s->prompt_tokens = json_num(st, "prompt", 0);
        s->reused = json_num(st, "start_pos", 0);
        s->read = json_num(st, "computed", 0);
        s->to_read = s->prompt_tokens > s->reused ? s->prompt_tokens - s->reused : s->prompt_tokens;
        s->generated = json_num(st, "generated", 0);
        s->elapsed = json_num(st, "prefill_s", 0);
        if (!on) s->prompt_tokens = s->reused = s->read = s->to_read = s->generated = s->elapsed = 0;
    } else {
        const char *state = json_str(h, "state", "");
        copy_a(s->phase, sizeof s->phase, state[0] && strcmp(state, "idle") ? state : "idle");
        s->prompt_tokens = s->reused = s->generated = s->elapsed = s->read = s->to_read = 0;
    }
    /* reading without a live counter: two polls or more in the prompt phase with the read counter where it began */
    {
        int prompt_phase = strstr(s->phase, "prompt") || strstr(s->phase, "read") || strstr(s->phase, "prefill");
        if (prompt_phase && s->to_read > 0 && !s->dsv) {
            if (s->prompt_tokens != s->req_id) { s->req_id = s->prompt_tokens; s->req_polls = 0; s->req_read0 = s->read; s->req_nolive = 0; }
            s->req_polls++;
            if (s->read != s->req_read0) s->req_nolive = 0;
            else if (s->req_polls >= 2 && s->elapsed >= 1) { s->req_nolive = 1; s->nolive_seen = 1; }
        }
        s->reading_nolive = prompt_phase && s->req_nolive;
        s->reading_s = s->elapsed;
    }
    /* decode slots (F7): {"n", "busy", "each": [...]}, or a count (the DeepSeek server) */
    slots = json_get(h, "slots");
    s->slots_n = 1;
    s->slots_busy = busy && busy->type == J_OBJ ? 1 : 0;
    if (slots && slots->type == J_NUM && slots->num >= 1) s->slots_n = (int)slots->num;
    if (slots && slots->type == J_OBJ) {
        s->slots_n = (int)json_num(slots, "n", 1);
        s->slots_busy = (int)json_num(slots, "busy", 0);
        each = json_get(slots, "each");
        for (i = 0, e = each ? each->child : NULL; e && i < MAX_SLOT; e = e->next, i++) {
            const char *pr = json_str(e, "prompt_read", "");
            copy_a(s->slot[i].phase, sizeof s->slot[i].phase, json_str(e, "phase", "idle"));
            s->slot[i].reused = json_num(e, "reused", 0);
            s->slot[i].generated = json_num(e, "generated", 0);
            s->slot[i].elapsed = json_num(e, "elapsed_s", 0);
            s->slot[i].read = s->slot[i].to_read = 0;
            if (pr[0]) sscanf(pr, "%lf/%lf", &s->slot[i].read, &s->slot[i].to_read);
        }
    }
    if (s->slots_n > MAX_SLOT) s->slots_n = MAX_SLOT;
    if (s->slots_n < 1) s->slots_n = 1;
    /* observed rates, as Bridge computes them: the change between two polls of the same request (raw: one poll) */
    gen = s->generated;
    rd = s->read;
    {
        double dt = s->prev_t && now > s->prev_t ? (now - s->prev_t) / 1000.0 : 0, tw = 0, tr = 0;
        if (dt > 0 && s->prompt_tokens == s->prev_ptok && strcmp(s->phase, "idle")) {
            if (gen >= s->prev_gen) tw = gen - s->prev_gen;
            if (rd >= s->prev_read) tr = rd - s->prev_read;
            /* the DeepSeek server's "computed" also counts a cached prefix it restores: thousands of tokens in one
               poll. A jump far above the speed it reports for its own prompts is that: reused, not read. */
            if (s->req_nolive && s->prompt_tokens == s->req_id && tr > 0) {
                double dur = s->elapsed > 0.5 ? s->elapsed : dt;   /* the request's time so far: its reading */
                s->bf_pending = 1;
                s->bf_tokens = tr;
                s->bf_dur = dur;
                s->bf_end_ms = now;
                if (tr / dur > s->max_r) { s->max_r = tr / dur; s->max_r_est = 1; }
                s->req_nolive = 0;
                tr = 0;
            } else if ((s->dsv || s->best_ptps > 0) && tr / dt > 10 * (s->best_ptps > 20 ? s->best_ptps : 20)) {
                s->jump_tok += tr;
                tr = 0;
            }
        }
        /* THE rate: tokens over the last 10 s of polls (written, read), the one definition every view uses: the
           numbers "now", the graphs, the fleet sums and the peaks */
        if (dt > 0) {
            int i = (s->sw_head + s->sw_n) % RATE_N;
            if (s->sw_n == RATE_N) { s->sw_head = (s->sw_head + 1) % RATE_N; s->sw_n--; }
            s->sw_dt[i] = (float)dt;
            s->sw_w[i] = (float)tw;
            s->sw_r[i] = (float)tr;
            s->sw_n++;
        }
        s->write_tps = s->read_tps = 0;
        {
            double sdt = 0, sw = 0, sr = 0;
            int k;
            for (k = s->sw_n - 1; k >= 0 && sdt < RATE_WINDOW_S; k--) {
                int i = (s->sw_head + k) % RATE_N;
                sdt += s->sw_dt[i];
                sw += s->sw_w[i];
                sr += s->sw_r[i];
            }
            if (sdt > 0) { s->write_tps = sw / (sdt > RATE_WINDOW_S ? sdt : RATE_WINDOW_S); s->read_tps = sr / (sdt > RATE_WINDOW_S ? sdt : RATE_WINDOW_S); }
        }
    }
    s->prev_gen = gen;
    s->prev_read = rd;
    s->prev_ptok = s->prompt_tokens;
    s->prev_t = now;
    ring_push(&s->wtps, s->write_tps);
    ring_push(&s->rtps, s->read_tps);
    /* the peaks: the highest value of the same rate; so a peak is never below the rate now */
    if (s->write_tps > s->max_w) s->max_w = s->write_tps;
    if (s->read_tps > s->max_r) s->max_r = s->read_tps;
    /* the server's own prompt speed per request: only the guard against cached-prefix jumps above */
    s->last_sig = json_num(h, "last.finished", 0) + s->last_wtps * 1e-3 + s->last_ptps * 1e-6 + s->last_tokens * 1e-9;
    if (s->last_sig != s->peak_sig) {
        double pn = json_num(h, "last.prompt_new", json_num(h, "last.computed", json_num(h, "last.prompt_tokens", 0)));
        if (pn >= 32 && s->last_ptps > s->best_ptps) s->best_ptps = s->last_ptps;
        if (s->nolive_seen && pn >= 32 && s->last_ptps > s->max_r) { s->max_r = s->last_ptps; s->max_r_est = 1; }
        s->peak_sig = s->last_sig;
    }
}

static void flatten(Server *s, JNode *n, const char *prefix) {
    JNode *c;
    char key[64];
    int idx = 0;
    for (c = n ? n->child : NULL; c && s->nfields < 96; c = c->next, idx++) {
        if (n->type == J_OBJ) snprintf(key, sizeof key, "%s%s%s", prefix, prefix[0] ? "." : "", c->key ? c->key : "?");
        else snprintf(key, sizeof key, "%s[%d]", prefix, idx);
        if (c->type == J_OBJ || c->type == J_ARR) {
            if (!c->count) snprintf(s->fields[s->nfields++], 96, "%s = %s", key, c->type == J_OBJ ? "{}" : "[]");
            else flatten(s, c, key);
            continue;
        }
        switch (c->type) {
        case J_NULL: snprintf(s->fields[s->nfields++], 96, "%s = null", key); break;
        case J_BOOL: snprintf(s->fields[s->nfields++], 96, "%s = %s", key, c->num ? "true" : "false"); break;
        case J_NUM: snprintf(s->fields[s->nfields++], 96, "%s = %.10g", key, c->num); break;
        default: snprintf(s->fields[s->nfields++], 96, "%s = %s", key, c->str ? c->str : ""); break;
        }
    }
}

static void read_models(Server *s, JNode *m) {
    JNode *d = json_get(m, "data"), *first = json_at(d, 0);
    if (!first) return;
    if (!strcmp(json_str(first, "owned_by", ""), "kindi")) s->kindi = 1;
    if (!s->model[0]) copy_a(s->model, sizeof s->model, json_str(first, "id", ""));
    if (!s->ctx) s->ctx = json_num(first, "context_length", 0);
}

static void process_usage(Server *s, long long dt_ms) {
    HANDLE p;
    FILETIME c, e, k, u;
    PROCESS_MEMORY_COUNTERS pm;
    if (s->kind != K_NATIVE || !s->pid) return;
    p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, s->pid);
    if (!p) return;
    if (process_born(p) == s->born && GetProcessTimes(p, &c, &e, &k, &u)) {
        ULONGLONG t = (((ULONGLONG)k.dwHighDateTime << 32) | k.dwLowDateTime) + (((ULONGLONG)u.dwHighDateTime << 32) | u.dwLowDateTime);
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        if (s->prev_cpu_100ns && dt_ms > 0)
            s->proc_cpu = (double)(t - s->prev_cpu_100ns) / (dt_ms * 10000.0) / si.dwNumberOfProcessors * 100.0;
        s->prev_cpu_100ns = t;
        pm.cb = sizeof pm;
        if (GetProcessMemoryInfo(p, &pm, sizeof pm)) s->proc_mb = pm.WorkingSetSize / 1048576.0;
    }
    CloseHandle(p);
}

/* poll one server (outside the lock: the network call can take up to the timeout) */
static void poll_server(Server *s, int with_models, long long dt_ms) {
    int status = 0;
    char err[96] = "";
    long long now = now_ms();
    JNode *h = get_json(s->host, s->port, L"/health", s->kind == K_LAN ? 1500 : 800, &status, err, sizeof err);
    if (!h || status != 200) {
        s->online = 0;
        s->offline_polls++;
        copy_a(s->err, sizeof s->err, h ? "/health is not 200" : err);
        copy_a(s->phase, sizeof s->phase, "offline");
        s->unit_state[0] = 0;
        if (s->kind == K_WSL_UNIT && s->distro[0] && s->name[0]) {   /* why it does not answer: the unit's state */
            wchar_t cmd[300];
            char out[64] = "";
            DWORD code;
            swprintf(cmd, 300, L"wsl.exe -d %s%s%s -e systemctl --user is-active %s", s->distro, s->wsl_user[0] ? L" -u " : L"", s->wsl_user, s->name);
            if (run_capture(cmd, out, sizeof out, 8000, &code)) {
                char *nl = strpbrk(out, "\r\n");
                if (nl) *nl = 0;
                copy_a(s->unit_state, sizeof s->unit_state, out);
            }
        }
        s->write_tps = s->read_tps = 0;
        s->sw_n = s->sw_head = 0;
        ring_push(&s->wtps, 0);
        ring_push(&s->rtps, 0);
        json_free(h);
        return;
    }
    s->online = 1;
    s->offline_polls = 0;
    s->err[0] = 0;
    read_health(s, h, now);
    s->nfields = 0;
    flatten(s, h, "");
    json_free(h);
    if (with_models || !s->model[0]) {
        JNode *m = get_json(s->host, s->port, L"/v1/models", 800, &status, NULL, 0);
        s->models_401 = status == 401;
        if (m && status == 200) read_models(s, m);
        json_free(m);
    }
    process_usage(s, dt_ms);
}

/* ------------------------------------------------------------------ discovery */
static void home_path(wchar_t *out, const wchar_t *tail) {
    wchar_t home[MAX_PATH];
    if (!GetEnvironmentVariableW(L"USERPROFILE", home, MAX_PATH)) home[0] = 0;
    swprintf(out, MAX_PATH, L"%s\\.kindi\\%s", home, tail);
}

static char *read_file(const wchar_t *path, int *len) {
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    DWORD size, got = 0;
    char *buf;
    *len = 0;
    if (f == INVALID_HANDLE_VALUE) return NULL;
    size = GetFileSize(f, NULL);
    if (size == INVALID_FILE_SIZE || size > (1 << 20)) { CloseHandle(f); return NULL; }
    buf = (char *)malloc(size + 1);
    if (buf && ReadFile(f, buf, size, &got, NULL)) { buf[got] = 0; *len = (int)got; }
    CloseHandle(f);
    return buf;
}

/* the plan file (F6) and the installer state, on Windows: their servers and ports */
static void discover_files(State *st) {
    wchar_t path[MAX_PATH];
    const wchar_t *files[2] = { L"plan.json", L"install.json" };
    int f;
    for (f = 0; f < 2; f++) {
        int len;
        char *text;
        JNode *j, *list, *e;
        home_path(path, files[f]);
        text = read_file(path, &len);
        if (!text) continue;
        j = json_parse(text, len);
        list = json_get(j, "servers");
        for (e = list ? list->child : NULL; e; e = e->next) {
            int port = (int)json_num(e, "port", 0);
            Server *s;
            if (port <= 0) continue;
            s = add_server(st, L"127.0.0.1", port, f == 0 ? SRC_PLAN : SRC_INSTALL);
            if (s && !s->name[0]) utf8_to_w(json_str(e, "name", json_str(e, "container", "")), s->name, 64);
        }
        if (f == 0 && json_num(j, "front.port", 0) > 0) add_server(st, L"127.0.0.1", (int)json_num(j, "front.port", 0), SRC_ROUTE);
        json_free(j);
        free(text);
    }
}

/* servers added by hand: [servers] in monitor.ini, lines "name=host:port" */
static void discover_manual(State *st) {
    wchar_t buf[2048], *p;
    GetPrivateProfileSectionW(L"servers", buf, 2048, g_ini);
    for (p = buf; *p; p += wcslen(p) + 1) {
        wchar_t *eq = wcschr(p, L'='), *colon, host[64];
        int port;
        Server *s;
        if (!eq) continue;
        colon = wcsrchr(eq + 1, L':');
        if (!colon) continue;
        port = _wtoi(colon + 1);
        wcsncpy(host, eq + 1, min(63, (int)(colon - eq - 1)));
        host[min(63, (int)(colon - eq - 1))] = 0;
        if (port <= 0 || !host[0]) continue;
        s = add_server(st, host, port, SRC_MANUAL);
        if (s && !s->name[0]) { wcsncpy(s->name, p, min(63, (int)(eq - p))); s->name[min(63, (int)(eq - p))] = 0; }
    }
}

/* the usual Kindi ports on this PC: a listener that answers /health is listed (Kindi or not). Every port the 1.0
   installers assign (tests/test_monitor_ports.py): the front door 8090, the containers from 8093, the DeepSeek server
   8101, the native Flash-Next engine installs 8102-8106, Intel Arc 8113-8117, AMD native 8123-8126 */
static const int PORTS[] = { 8090, 8091, 8093, 8094, 8095, 8096, 8097, 8098, 8099, 8101, 8102, 8103, 8104, 8105, 8106,
                             8113, 8114, 8115, 8116, 8117, 8123, 8124, 8125, 8126 };

static void discover_ports(State *st) {
    int i;
    for (i = 0; i < (int)(sizeof PORTS / sizeof PORTS[0]); i++) {
        int status = 0;
        JNode *h;
        Server *s = NULL;
        EnterCriticalSection(&g_lock);
        if (find_server(st, L"127.0.0.1", PORTS[i])) { LeaveCriticalSection(&g_lock); continue; }
        LeaveCriticalSection(&g_lock);
        if (!port_owner(PORTS[i])) continue;      /* nothing listens: no HTTP call at all */
        h = get_json(L"127.0.0.1", PORTS[i], L"/health", 600, &status, NULL, 0);
        if (h && status == 200) {
            EnterCriticalSection(&g_lock);
            s = add_server(st, L"127.0.0.1", PORTS[i], SRC_PORT);
            LeaveCriticalSection(&g_lock);
        }
        json_free(h);
    }
}

/* the running WSL distributions (wsl.exe writes UTF-8: WSL_UTF8=1 is set at start) */
static int wsl_running(wchar_t names[][64], int cap) {
    char out[2048], *line;
    DWORD code = 1;
    int n = 0;
    if (!run_capture(L"wsl.exe -l -q --running", out, sizeof out, 8000, &code) || code) return 0;
    for (line = strtok(out, "\r\n"); line && n < cap; line = strtok(NULL, "\r\n")) {
        if (!line[0] || !_strnicmp(line, "docker-desktop", 14)) continue;
        utf8_to_w(line, names[n], 64);
        n++;
    }
    return n;
}

/* WSL: for each running distro, the Kindi containers and units and their ports (only while a server is in WSL) */
static void wsl_scan(State *st) {
    char out[8192];
    wchar_t distros[8][64], cmd[1024];
    int nd, i;
    DWORD code;
    nd = wsl_running(distros, 8);
    for (i = 0; i < nd; i++) {
        char *line;
        /* as root: Docker, and the Kindi units of every user (~/.config/systemd/user/kindi*.service) with their port */
        swprintf(cmd, 1024,
                 L"wsl.exe -d %s -u root -e sh -c \"docker ps --format '{{.Names}} {{.Ports}}' 2>/dev/null | sed 's/^/DOCKER /';"
                 L" for f in /root/.config/systemd/user/kindi*.service /home/*/.config/systemd/user/kindi*.service; do"
                 L" [ -f $f ] || continue; u=$(echo $f | cut -d/ -f3); [ $u = .config ] && u=root;"
                 L" echo UNIT $u $(basename $f) $(grep -o -- '--port [0-9]*' $f | head -1); done\"",
                 distros[i]);
        if (!run_capture(cmd, out, sizeof out, 15000, &code)) continue;
        for (line = strtok(out, "\n"); line; line = strtok(NULL, "\n")) {
            char name[64] = "", user[32] = "";
            int port = 0, kind = 0;
            if (!strncmp(line, "DOCKER ", 7)) {
                const char *arrow = strstr(line, "->"), *colon;
                if (!arrow) continue;
                for (colon = arrow; colon > line && *colon != ':'; colon--) {}
                port = atoi(colon + 1);
                sscanf(line + 7, "%63s", name);
                kind = K_WSL_DOCKER;
            } else if (!strncmp(line, "UNIT ", 5)) {
                const char *p = strstr(line, "--port ");
                port = p ? atoi(p + 7) : 0;
                if (!p && strstr(line, "kindi-dsv41")) port = DSV_PORT;   /* the DeepSeek server's default port */
                sscanf(line + 5, "%31s %63s", user, name);
                kind = K_WSL_UNIT;
            }
            if (port > 0) {
                Server *s;
                EnterCriticalSection(&g_lock);
                s = find_server(st, L"127.0.0.1", port);
                if (!s && kind == K_WSL_UNIT) {   /* a kindi*.service unit is Kindi's, running or not */
                    s = add_server(st, L"127.0.0.1", port, SRC_INSTALL);
                    if (s) s->kindi = 1;
                }
                if (s && (s->kind == K_UNKNOWN || s->kind == K_WSL_DOCKER || s->kind == K_WSL_UNIT)) {
                    s->kind = kind;
                    utf8_to_w(name, s->name, 64);
                    utf8_to_w(user, s->wsl_user, 32);
                    wcscpy(s->distro, distros[i]);
                }
                LeaveCriticalSection(&g_lock);
            }
        }
    }
}

/* Docker Desktop: container names for the ports it publishes */
static void docker_scan(State *st) {
    char out[8192], *line;
    DWORD code;
    if (!run_capture(L"docker.exe ps --format \"{{.Names}} {{.Ports}}\"", out, sizeof out, 5000, &code) || code) return;
    for (line = strtok(out, "\n"); line; line = strtok(NULL, "\n")) {
        const char *arrow = strstr(line, "->"), *colon;
        char name[64] = "";
        Server *s;
        if (!arrow) continue;
        for (colon = arrow; colon > line && *colon != ':'; colon--) {}
        sscanf(line, "%63s", name);
        EnterCriticalSection(&g_lock);
        s = find_server(st, L"127.0.0.1", atoi(colon + 1));
        if (s && s->kind == K_DOCKER) utf8_to_w(name, s->name, 64);
        LeaveCriticalSection(&g_lock);
    }
}

static void discover(State *st, int full) {
    /* full: at start and when asked (a window opens, "Find servers again", after a control): also the WSL scan,
       which finds the Kindi units in WSL that are stopped (no port answers for them) */
    int i, need_wsl = full, need_docker = 0;
    EnterCriticalSection(&g_lock);
    discover_files(st);
    discover_manual(st);
    LeaveCriticalSection(&g_lock);
    discover_ports(st);
    EnterCriticalSection(&g_lock);
    for (i = 0; i < st->nsrv; i++) {
        Server *s = &st->srv[i];
        if (s->kind != K_LAN) classify_local(s);
        if ((s->kind == K_WSL_DOCKER || s->kind == K_WSL_UNIT) && s->kindi && !s->distro[0]) need_wsl = 1;
        if (s->kind == K_DOCKER && s->kindi && !s->name[0]) need_docker = 1;
    }
    LeaveCriticalSection(&g_lock);
    if (need_wsl) wsl_scan(st);
    if (need_docker) docker_scan(st);
}

/* ------------------------------------------------------------------ the worker */
static volatile LONG g_ui_open;      /* a window is visible: poll fast */
static volatile LONG g_want_discover;

static void self_usage(State *st, long long dt_ms) {
    static ULONGLONG prev;
    FILETIME c, e, k, u;
    PROCESS_MEMORY_COUNTERS pm;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) {
        ULONGLONG t = (((ULONGLONG)k.dwHighDateTime << 32) | k.dwLowDateTime) + (((ULONGLONG)u.dwHighDateTime << 32) | u.dwLowDateTime);
        if (prev && dt_ms > 0) st->self_cpu = (double)(t - prev) / (dt_ms * 10000.0) * 100.0;   /* % of one core */
        prev = t;
    }
    pm.cb = sizeof pm;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm)) st->self_mb = pm.WorkingSetSize / 1048576.0;
}

/* MAX write / MAX read survive a restart of the monitor: [peaks] in monitor.ini, "host_port=write read" */
static void peaks_key(const Server *s, wchar_t *key, int cap) { swprintf(key, cap, L"%s_%d", s->host, s->port); }

static void peaks_load(Server *s) {
    wchar_t key[96], val[64];
    double w = 0, r = 0;
    peaks_key(s, key, 96);
    GetPrivateProfileStringW(L"peaks", key, L"", val, 64, g_ini);
    if (val[0] && swscanf(val, L"%lf %lf", &w, &r) == 2) {
        if (w > s->max_w) s->max_w = w;
        if (r > s->max_r) s->max_r = r;
    }
    s->saved_w = w;
    s->saved_r = r;
    s->peaks_loaded = 1;
}

static void peaks_save(Server *s) {
    wchar_t key[96], val[64];
    peaks_key(s, key, 96);
    swprintf(val, 64, L"%.1f %.1f", s->max_w, s->max_r);
    WritePrivateProfileStringW(L"peaks", key, s->max_w > 0 || s->max_r > 0 ? val : NULL, g_ini);
    s->saved_w = s->max_w;
    s->saved_r = s->max_r;
}

/* ------------------------------------------------------------------ fleet history (the fleet charts)
   Per server (by host:port, so a server keeps its history when the list changes): write and read tok/s averaged in
   time buckets of three tiers, 300 buckets each: 1 s (5 min), 12 s (1 h), 288 s (24 h). Buckets are aligned to the
   clock (epoch seconds), so the file written every minute (%LOCALAPPDATA%\Kindi\monitor-history.bin) continues after
   a restart; the time the monitor was not running reads as 0. Also the tokens of the day (written, read). */
#define HB 300
#define HMAX 48
static const int HT_SEC[3] = { 1, 12, 288 };
typedef struct {
    float w[HB], r[HB];
    unsigned short n[HB];
    long long head;              /* the bucket number (epoch / bucket seconds) of the newest bucket */
} Tier;
typedef struct {
    wchar_t key[80];
    Tier t[3];
    double tok_w, tok_r;         /* tokens written and read today */
    double prev_comp, prev_prompt;
    int day;                     /* yyyymmdd of tok_w, tok_r */
    long long last;              /* the last update (epoch s) */
    double tok_u, prev_cached;   /* prompt tokens reused today (the cache, a restored prefix); KMH2 */
    double prev_jump;
    long long backfilled;        /* the end of the newest estimated (back-filled) read span */
} Hist;
#define HIST_MAGIC 0x4B4D4833u   /* "KMH3"; "KMH2" (without backfilled) and "KMH1" (without tok_u too) still load */
#define HIST_V2 (sizeof(Hist) - sizeof(long long))
#define HIST_V1 (sizeof(Hist) - 3 * sizeof(double) - sizeof(long long))
static Hist *g_hist;             /* HMAX entries; under g_lock */
static int g_nhist;
static double g_fleet_max_w, g_fleet_max_r;   /* the highest fleet totals (3 s averages), held until cleared */
static long long g_hist_saved;

static int today_ymd(void) {
    SYSTEMTIME t;
    GetLocalTime(&t);
    return t.wYear * 10000 + t.wMonth * 100 + t.wDay;
}

static Hist *hist_get(const wchar_t *key, int make) {
    int k;
    for (k = 0; k < g_nhist; k++) if (!wcscmp(g_hist[k].key, key)) return &g_hist[k];
    if (!make || g_nhist >= HMAX) return NULL;
    ZeroMemory(&g_hist[g_nhist], sizeof(Hist));
    wcsncpy(g_hist[g_nhist].key, key, 79);
    g_hist[g_nhist].day = today_ymd();
    g_hist[g_nhist].prev_comp = g_hist[g_nhist].prev_prompt = g_hist[g_nhist].prev_cached = g_hist[g_nhist].prev_jump = -1;
    return &g_hist[g_nhist++];
}

/* the bucket of time now: move the head, zero the buckets that were skipped, then average the sample in */
static void tier_add(Tier *t, int sec, long long now, double w, double r) {
    long long b = now / sec;
    if (b > t->head) {
        long long gap = b - t->head, k;
        if (gap > HB || !t->head) gap = HB;
        for (k = 1; k <= gap; k++) {
            int i = (int)((t->head + k) % HB);
            t->w[i] = t->r[i] = 0;
            t->n[i] = 0;
        }
        t->head = b;
    }
    if (b == t->head) {
        int i = (int)(b % HB);
        unsigned short n = t->n[i];
        t->w[i] = (float)((t->w[i] * n + w) / (n + 1));
        t->r[i] = (float)((t->r[i] * n + r) / (n + 1));
        if (n < 65535) t->n[i] = n + 1;
    }
}

/* the value of bucket age a (0 = the newest) of a tier at time now (0 for a bucket never written) */
static double tier_at(const Tier *t, int sec, long long now, int age, int read) {
    long long b = now / sec - age;
    int i;
    if (b > t->head || b <= t->head - HB || !t->head) return 0;
    i = (int)(b % HB);
    return read ? t->r[i] : t->w[i];
}

static void hist_save(void) {
    wchar_t path[MAX_PATH], tmp[MAX_PATH];
    HANDLE f;
    DWORD done;
    unsigned hdr[2];
    swprintf(path, MAX_PATH, L"%s\\monitor-history.bin", g_dir);
    swprintf(tmp, MAX_PATH, L"%s\\monitor-history.tmp", g_dir);
    f = CreateFileW(tmp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) return;
    hdr[0] = HIST_MAGIC;
    hdr[1] = (unsigned)g_nhist;
    WriteFile(f, hdr, sizeof hdr, &done, NULL);
    WriteFile(f, g_hist, (DWORD)(sizeof(Hist) * (size_t)g_nhist), &done, NULL);
    CloseHandle(f);
    MoveFileExW(tmp, path, MOVEFILE_REPLACE_EXISTING);
}

static void hist_load(void) {
    wchar_t path[MAX_PATH], v[64];
    HANDLE f;
    DWORD got = 0;
    unsigned hdr[2] = { 0, 0 };
    g_hist = (Hist *)calloc(HMAX, sizeof(Hist));
    if (!g_hist) return;
    swprintf(path, MAX_PATH, L"%s\\monitor-history.bin", g_dir);
    f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (f != INVALID_HANDLE_VALUE) {
        if (ReadFile(f, hdr, sizeof hdr, &got, NULL) && got == sizeof hdr && hdr[1] <= HMAX) {
            size_t rec = hdr[0] == HIST_MAGIC ? sizeof(Hist) : hdr[0] == 0x4B4D4832u ? HIST_V2 : hdr[0] == 0x4B4D4831u ? HIST_V1 : 0;
            unsigned k;
            for (k = 0; rec && k < hdr[1]; k++) {
                ZeroMemory(&g_hist[k], sizeof(Hist));
                if (!ReadFile(f, &g_hist[k], (DWORD)rec, &got, NULL) || got != rec) break;
                if (rec == HIST_V1) g_hist[k].prev_cached = g_hist[k].prev_jump = -1;
            }
            if (rec) g_nhist = (int)k;
        }
        CloseHandle(f);
    }
    GetPrivateProfileStringW(L"peaks", L"fleet", L"", v, 64, g_ini);
    swscanf(v, L"%lf %lf", &g_fleet_max_w, &g_fleet_max_r);
}

static int g_hist_io = 1;        /* 0 in --trace-test: no file, no monitor.ini */

/* the fleet's rate now: the sum of the servers' rates (the same rate every view shows) */
static double fleet_now(const State *st, int read) {
    double v = 0;
    int k;
    for (k = 0; k < st->nsrv; k++) {
        const Server *s = &st->srv[k];
        if (!s->gone && s->kindi && s->online) v += read ? s->read_tps : s->write_tps;
    }
    return v;
}

/* add rate (tok/s) over [t0, t1) (epoch seconds) to the read history of a server: each bucket gets its share */
static void hist_backfill(Hist *h, double t0, double t1, double rate) {
    int t;
    for (t = 0; t < 3; t++) {
        Tier *tr = &h->t[t];
        int sec = HT_SEC[t];
        long long b;
        for (b = (long long)(t0 / sec); b <= (long long)((t1 - 1e-6) / sec); b++) {
            double lo = b * (double)sec > t0 ? b * (double)sec : t0, hi = (b + 1) * (double)sec < t1 ? (b + 1) * (double)sec : t1;
            int i = (int)(b % HB);
            if (hi <= lo || b > tr->head || b <= tr->head - HB) continue;
            tr->r[i] += (float)(rate * (hi - lo) / sec);
        }
    }
    h->backfilled = (long long)t1;
}

/* called by the worker after each poll, under g_lock (now: epoch seconds) */
static void hist_update(State *st, long long now) {
    int k, today = today_ymd();
    if (!g_hist) return;
    for (k = 0; k < st->nsrv; k++) {
        Server *s = &st->srv[k];
        wchar_t key[80];
        Hist *h;
        double dt;
        if (s->gone) continue;
        swprintf(key, 80, L"%s:%d", s->host, s->port);
        h = hist_get(key, s->kindi);
        if (!h) continue;
        if (h->day != today) { h->day = today; h->tok_w = h->tok_r = h->tok_u = 0; }
        dt = h->last ? (double)(now - h->last) : 0;
        if (s->online && s->has_stats) {   /* the server's own counters: exact; a restart starts them again at 0 */
            if (h->prev_comp >= 0) h->tok_w += s->completion_total >= h->prev_comp ? s->completion_total - h->prev_comp : s->completion_total;
            if (h->prev_prompt >= 0) {
                double pnew = s->prompt_total - s->cached_total;
                h->tok_r += pnew >= h->prev_prompt ? pnew - h->prev_prompt : pnew;
            }
            if (h->prev_cached >= 0) h->tok_u += s->cached_total >= h->prev_cached ? s->cached_total - h->prev_cached : s->cached_total;
            h->prev_comp = s->completion_total;
            h->prev_prompt = s->prompt_total - s->cached_total;
            h->prev_cached = s->cached_total;
        } else if (s->online && dt > 0 && dt < 30) {   /* the DeepSeek server has no counters: the observed rates */
            h->tok_w += s->write_tps * dt;
            h->tok_r += s->read_tps * dt;
        }
        if (s->online && h->prev_jump >= 0 && s->jump_tok >= h->prev_jump) h->tok_u += s->jump_tok - h->prev_jump;
        h->prev_jump = s->jump_tok;
        h->last = now;
        if (s->bf_pending) {   /* the reading interval of a server without a live counter */
            double end = s->bf_end_ms / 1000.0;
            hist_backfill(h, end - s->bf_dur, end, s->bf_tokens / s->bf_dur);
            s->bf_pending = 0;
        }
        for (int t = 0; t < 3; t++) tier_add(&h->t[t], HT_SEC[t], now, s->online ? s->write_tps : 0, s->online ? s->read_tps : 0);
    }
    {   /* the fleet peaks: the highest fleet sum of the same rates; never below the sum now */
        double w = fleet_now(st, 0), r = fleet_now(st, 1);
        int grew = w > g_fleet_max_w * 1.002 + 0.05 || r > g_fleet_max_r * 1.002 + 0.05;
        if (w > g_fleet_max_w) g_fleet_max_w = w;
        if (r > g_fleet_max_r) g_fleet_max_r = r;
        if (grew && g_hist_io) {
            wchar_t v[64];
            swprintf(v, 64, L"%.1f %.1f", g_fleet_max_w, g_fleet_max_r);
            WritePrivateProfileStringW(L"peaks", L"fleet", v, g_ini);
        }
    }
    if (g_hist_io && now - g_hist_saved >= 60) { hist_save(); g_hist_saved = now; }
}

static DWORD WINAPI worker(void *arg) {
    long long last = now_ms(), last_discover = 0, last_models = 0;
    (void)arg;
    int use_nvml = ini_int(L"nvml", 1);   /* nvml=0 in monitor.ini: no card telemetry */
    int nvml_seen = 0, nvml_failed = 0;
    host_open(&g_state.host);
    EnterCriticalSection(&g_lock);
    hist_load();
    LeaveCriticalSection(&g_lock);
    for (;;) {
        long long now = now_ms(), dt = now - last;
        int open = g_ui_open != 0, i, n, interval = open ? g_poll_ms_fast : SLOW_MS;
        int with_models = now - last_models > 30000;
        static Server copy[MAX_SRV];   /* large: not on the stack */
        Card cards[MAX_CARD];
        int ncard = 0;
        Host host;
        last = now;
        {
            int asked = InterlockedExchange(&g_want_discover, 0) != 0;
            if (asked || !last_discover || now - last_discover > (open ? DISCOVER_OPEN_MS : DISCOVER_TRAY_MS)) {
                discover(&g_state, asked || !last_discover);
                last_discover = now;
            }
        }
        EnterCriticalSection(&g_lock);
        n = g_state.nsrv;
        memcpy(copy, g_state.srv, sizeof(Server) * (size_t)n);
        memcpy(cards, g_state.card, sizeof cards);
        host = g_state.host;
        LeaveCriticalSection(&g_lock);
        for (i = 0; i < n; i++) {
            /* an offline server is asked every 5 s, not at every poll */
            if (copy[i].gone || (copy[i].offline_polls > 2 && now < copy[i].next_poll)) continue;
            poll_server(&copy[i], with_models, dt);
            copy[i].next_poll = now + 5000;
        }
        if (with_models) last_models = now;
        wsl_install_progress();
        for (i = 0; i < n; i++)
            if (copy[i].kindi && copy[i].online && (copy[i].kind == K_WSL_DOCKER || copy[i].kind == K_WSL_UNIT) && !copy[i].distro[0]) {
                EnterCriticalSection(&g_lock);
                if (i < g_state.nsrv && !g_state.srv[i].distro[0]) InterlockedExchange(&g_want_discover, 1);
                LeaveCriticalSection(&g_lock);
                break;
            }
        /* NVML from the start, so the card graphs have their history when a window opens (its driver DLLs take
           about 19 MB; nvml=0 in monitor.ini leaves it out) */
        if (use_nvml && !nv.dll && !nvml_failed) {
            if (nvml_open()) nvml_seen = 1; else nvml_failed = 1;
        }
        if (nv.dll) nvml_sample(cards, &ncard, g_dash && IsWindowVisible(g_dash));
        else ncard = g_state.ncard;
        host_sample(&host);
        EnterCriticalSection(&g_lock);
        /* keep what discovery added meanwhile; the polled fields replace the old ones */
        for (i = 0; i < n && i < g_state.nsrv; i++) {
            int clear = g_state.srv[i].clear_peaks;
            if (!copy[i].peaks_loaded) peaks_load(&copy[i]);
            if (clear) {   /* Clear peaks: from now on; the last request the server reports does not count again */
                copy[i].max_w = copy[i].max_r = 0;
                copy[i].max_r_est = 0;
                copy[i].peak_sig = copy[i].last_sig;
                copy[i].win_t = 0;
            }
            if (clear || copy[i].max_w > copy[i].saved_w * 1.005 + 0.05 || copy[i].max_r > copy[i].saved_r * 1.005 + 0.05)
                peaks_save(&copy[i]);
        }
        for (i = 0; i < n && i < g_state.nsrv; i++) {
            int kind = g_state.srv[i].kind, started = g_state.srv[i].started_here, model_n = g_state.srv[i].model_n;
            int gone = g_state.srv[i].gone;
            char model_ids[16][48];
            wchar_t model_label[16][96];
            DWORD pid = g_state.srv[i].pid;
            ULONGLONG born = g_state.srv[i].born;
            wchar_t name[64], distro[64], wsl_user[32];
            char life[32];
            wcscpy(name, g_state.srv[i].name);
            wcscpy(distro, g_state.srv[i].distro);
            wcscpy(wsl_user, g_state.srv[i].wsl_user);
            memcpy(life, g_state.srv[i].life, sizeof life);
            memcpy(model_ids, g_state.srv[i].model_ids, sizeof model_ids);
            memcpy(model_label, g_state.srv[i].model_label, sizeof model_label);
            g_state.srv[i] = copy[i];
            g_state.srv[i].clear_peaks = 0;   /* handled above, under the same lock */
            g_state.srv[i].model_n = model_n;
            memcpy(g_state.srv[i].model_ids, model_ids, sizeof model_ids);
            memcpy(g_state.srv[i].model_label, model_label, sizeof model_label);
            g_state.srv[i].kind = kind;
            g_state.srv[i].gone = gone;
            g_state.srv[i].started_here = started;
            g_state.srv[i].pid = pid ? pid : copy[i].pid;
            g_state.srv[i].born = pid ? born : copy[i].born;
            wcscpy(g_state.srv[i].name, name);
            wcscpy(g_state.srv[i].distro, distro);
            wcscpy(g_state.srv[i].wsl_user, wsl_user);
            memcpy(g_state.srv[i].life, life, sizeof life);
            if (g_state.srv[i].online && strcmp(life, "stopping")) g_state.srv[i].life[0] = 0;
        }
        memcpy(g_state.card, cards, sizeof cards);
        g_state.ncard = ncard;
        g_state.nvml = nvml_seen;
        g_state.host = host;
        /* each server's card: by the PCI bus id or UUID from /health */
        for (i = 0; i < g_state.nsrv; i++) {
            Server *s = &g_state.srv[i];
            int c;
            s->card = -1;
            if (s->kind == K_LAN) continue;
            for (c = 0; c < ncard; c++) {
                size_t a = strlen(s->gpu_pci), b = strlen(cards[c].pci);
                if ((s->gpu_uuid[0] && !_stricmp(s->gpu_uuid, cards[c].uuid)) ||
                    (a >= 7 && b >= 7 && !_stricmp(s->gpu_pci + a - 7, cards[c].pci + b - 7)))
                    s->card = c;
            }
        }
        self_usage(&g_state, dt);
        hist_update(&g_state, (long long)time(NULL));
        LeaveCriticalSection(&g_lock);
        PostMessageW(g_main, WM_DATA, 0, 0);
        {
            HANDLE w[2] = { g_stop, g_wake };
            long long spent = now_ms() - now;
            DWORD wait = spent >= interval ? 1 : (DWORD)(interval - spent);
            if (WaitForMultipleObjects(2, w, FALSE, wait) == WAIT_OBJECT_0) break;
        }
    }
    EnterCriticalSection(&g_lock);
    if (g_hist) hist_save();
    LeaveCriticalSection(&g_lock);
    if (nv.dll) { if (nv.shutdown) nv.shutdown(); FreeLibrary(nv.dll); }
    if (g_pdh) PdhCloseQuery(g_pdh);
    return 0;
}

/* ------------------------------------------------------------------ controls (a short-lived thread each) */
enum { C_START, C_STOP, C_RESTART, C_MODEL, C_MODELS, C_LOGS };
static char g_logs_text[32768];   /* the last C_LOGS output, for the logs window */
static wchar_t g_logs_title[96];
typedef struct { int index, op; char model[48]; } Control;

static void kindi_exe(wchar_t *out) { swprintf(out, MAX_PATH, L"%s\\kindi.exe", g_exe_dir); }

static int wait_health(Server *s, int want_online, int seconds) {
    int i;
    for (i = 0; i < seconds * 2; i++) {
        int status = 0;
        char *body = NULL;
        int up = http_get(s->host, s->port, L"/health", 500, &body, &status) && status == 200;
        free(body);
        if (up == want_online) return 1;
        if (WaitForSingleObject(g_stop, 500) == WAIT_OBJECT_0) return 0;
    }
    return 0;
}

static int native_stop(Server *s) {
    HANDLE p;
    wchar_t img[MAX_PATH];
    ULONGLONG born = 0;
    int ok = 0;
    if (!s->pid) { remember(L"stop: no process recorded for :%d", s->port); return 0; }
    process_image(s->pid, img, MAX_PATH, &born);
    /* only the recorded process: the same PID, the same creation time, the same image */
    if (born != s->born || _wcsicmp(img, s->image)) { remember(L"stop: PID %lu changed; not stopped", s->pid); return 0; }
    p = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, s->pid);
    if (p) {
        ok = TerminateProcess(p, 0) && WaitForSingleObject(p, 10000) == WAIT_OBJECT_0;
        CloseHandle(p);
    }
    remember(ok ? L"stopped PID %lu (:%d)" : L"could not stop PID %lu (:%d)", s->pid, s->port);
    return ok;
}

static int native_start(Server *s) {
    wchar_t exe[MAX_PATH], cmd[MAX_PATH * 2], logp[MAX_PATH];
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE logf;
    kindi_exe(exe);
    if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) { remember(L"start: %s is missing", exe); return 0; }
    swprintf(logp, MAX_PATH, L"%s\\serve-%d.log", g_logdir, s->port);
    logf = CreateFileW(logp, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS, 0, NULL);
    swprintf(cmd, MAX_PATH * 2, L"\"%s\" serve --port %d", exe, s->port);
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = si.hStdError = logf;
    remember(L"start: kindi.exe serve --port %d", s->port);
    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        if (logf != INVALID_HANDLE_VALUE) CloseHandle(logf);
        remember(L"start failed (error %lu)", GetLastError());
        return 0;
    }
    if (logf != INVALID_HANDLE_VALUE) CloseHandle(logf);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    /* the port's owner is python.exe (kindi.exe runs it): classify once /health answers */
    s->started_here = 1;
    return 1;
}

static int run_logged(const wchar_t *cmd, const wchar_t *what, DWORD timeout_ms) {
    char out[2048];
    DWORD code = 1;
    remember(L"%s", what);
    if (!run_capture(cmd, out, sizeof out, timeout_ms, &code)) { remember(L"could not run the command"); return 0; }
    if (code) {
        wchar_t w[100];
        char *nl = strchr(out, '\n');
        if (nl) *nl = 0;
        utf8_to_w(out, w, 100);
        remember(L"failed (exit %lu): %s", code, w);
    }
    return code == 0;
}

/* the command of one control for a WSL or Docker server; NULL when the kind has none */
static int kind_command(const Server *s, const wchar_t *verb, wchar_t *cmd, int cap) {
    if (s->kind == K_WSL_DOCKER && s->name[0])
        return swprintf(cmd, cap, L"wsl.exe -d %s -e docker %s %s", s->distro, verb, s->name) > 0;
    if (s->kind == K_WSL_UNIT && s->name[0])
        return swprintf(cmd, cap, L"wsl.exe -d %s%s%s -e systemctl --user %s %s", s->distro, s->wsl_user[0] ? L" -u " : L"",
                        s->wsl_user, verb, s->name) > 0;
    if (s->kind == K_DOCKER && s->name[0])
        return swprintf(cmd, cap, L"docker.exe %s %s", verb, s->name) > 0;
    return 0;
}

static void set_life(int index, const char *what) {
    EnterCriticalSection(&g_lock);
    if (index >= 0 && index < g_state.nsrv) copy_a(g_state.srv[index].life, sizeof g_state.srv[index].life, what);
    LeaveCriticalSection(&g_lock);
    PostMessageW(g_main, WM_DATA, 0, 0);
}

static DWORD WINAPI control_thread(void *arg) {
    Control c = *(Control *)arg;
    Server s;
    wchar_t cmd[512], what[160];
    int ok = 0, started_here = 0;
    free(arg);
    EnterCriticalSection(&g_lock);
    s = g_state.srv[c.index];
    LeaveCriticalSection(&g_lock);
    if (s.kind == K_LAN || !s.kindi) { remember(L"no controls for this server"); goto done; }
    if (c.op == C_LOGS) {
        static char out[32768];
        DWORD code = 1;
        wchar_t logp[MAX_PATH];
        int n;
        if (s.kind == K_WSL_UNIT)
            swprintf(cmd, 512, L"wsl.exe -d %s%s%s -e journalctl --user -u %s -n 80 --no-pager", s.distro, s.wsl_user[0] ? L" -u " : L"", s.wsl_user, s.name);
        else if (s.kind == K_WSL_DOCKER) swprintf(cmd, 512, L"wsl.exe -d %s -e docker logs --tail 80 %s", s.distro, s.name);
        else if (s.kind == K_DOCKER) swprintf(cmd, 512, L"docker.exe logs --tail 80 %s", s.name);
        else if (s.kind == K_NATIVE) {
            char *text;
            swprintf(logp, MAX_PATH, L"%s\\serve-%d.log", g_logdir, s.port);
            text = read_file(logp, &n);
            copy_a(out, sizeof out, text ? (n > 30000 ? text + n - 30000 : text) : "(no log: the monitor did not start this server)");
            free(text);
            cmd[0] = 0;
        } else goto done;
        if (cmd[0] && !run_capture(cmd, out, sizeof out, 30000, &code)) copy_a(out, sizeof out, "(the log command did not run)");
        EnterCriticalSection(&g_lock);
        memcpy(g_logs_text, out, sizeof g_logs_text);
        swprintf(g_logs_title, 96, L"Log of :%d (%s)", s.port, KIND_NAME[s.kind]);
        LeaveCriticalSection(&g_lock);
        PostMessageW(g_main, WM_APP + 20, 0, 0);
        goto done;
    }
    if (c.op == C_MODELS) {   /* the selector's list: `kindi models --json` where the server runs */
        char out[8192];
        DWORD code = 1;
        wchar_t exe[MAX_PATH];
        JNode *j, *e;
        if (s.kind == K_NATIVE) { kindi_exe(exe); swprintf(cmd, 512, L"\"%s\" models --json", exe); }
        else if (s.kind == K_WSL_DOCKER) swprintf(cmd, 512, L"wsl.exe -d %s -e docker exec %s kindi models --json", s.distro, s.name);
        else if (s.kind == K_DOCKER) swprintf(cmd, 512, L"docker.exe exec %s kindi models --json", s.name);
        else goto done;
        if (!run_capture(cmd, out, sizeof out, 60000, &code) || code) { remember(L"kindi models failed"); goto done; }
        j = json_parse(strchr(out, '[') ? strchr(out, '[') : out, (int)strlen(strchr(out, '[') ? strchr(out, '[') : out));
        EnterCriticalSection(&g_lock);
        g_state.srv[c.index].model_n = 0;
        for (e = j ? j->child : NULL; e && g_state.srv[c.index].model_n < 16; e = e->next) {
            Server *v = &g_state.srv[c.index];
            wchar_t id[48], fit[32];
            const char *f = json_str(e, "fits", "");
            copy_a(v->model_ids[v->model_n], 48, json_str(e, "id", "?"));
            utf8_to_w(v->model_ids[v->model_n], id, 48);
            utf8_to_w(f[0] ? f : "too large", fit, 32);
            swprintf(v->model_label[v->model_n], 96, L"%s\t%.1f GB, %s%s", id, json_num(e, "size_gb", 0), fit,
                     json_num(e, "downloaded", 0) ? L", downloaded" : L"");
            v->model_n++;
        }
        LeaveCriticalSection(&g_lock);
        json_free(j);
        goto done;
    }
    if (c.op == C_STOP || c.op == C_RESTART) {
        set_life(c.index, "stopping");
        if (s.kind == K_NATIVE) ok = native_stop(&s);
        else if (kind_command(&s, c.op == C_STOP ? L"stop" : L"restart", cmd, 512)) {
            swprintf(what, 160, L"%s %s (:%d)", c.op == C_STOP ? L"stop" : L"restart", s.name, s.port);
            ok = run_logged(cmd, what, 120000);
        } else remember(L"the monitor does not know how to control :%d", s.port);
        if (ok && c.op == C_STOP) wait_health(&s, 0, 30);
    }
    if (c.op == C_MODEL) {
        wchar_t model[48], exe[MAX_PATH];
        utf8_to_w(c.model, model, 48);
        if (s.kind == K_NATIVE) { kindi_exe(exe); swprintf(cmd, 512, L"\"%s\" use %s", exe, model); }
        else if (s.kind == K_WSL_DOCKER) swprintf(cmd, 512, L"wsl.exe -d %s -e docker exec %s kindi use %s", s.distro, s.name, model);
        else if (s.kind == K_DOCKER) swprintf(cmd, 512, L"docker.exe exec %s kindi use %s", s.name, model);
        else { remember(L"no model selector for this server"); goto done; }
        swprintf(what, 160, L"kindi use %s (:%d); a download can take a while", model, s.port);
        if (!run_logged(cmd, what, 6 * 3600 * 1000)) goto done;
        if (s.kind == K_NATIVE) ok = native_stop(&s);
        else if (kind_command(&s, L"restart", cmd, 512)) ok = run_logged(cmd, L"restart", 120000);
        c.op = C_RESTART;
    }
    if ((c.op == C_START || c.op == C_RESTART) && s.kind == K_NATIVE) {
        wait_health(&s, 0, 30);
        ok = native_start(&s);
        started_here = ok;
    } else if (c.op == C_START && kind_command(&s, L"start", cmd, 512)) {
        swprintf(what, 160, L"start %s (:%d)", s.name, s.port);
        ok = run_logged(cmd, what, 120000);
    }
    if (ok && (c.op == C_START || c.op == C_RESTART)) {
        long long t0 = now_ms();
        /* the DeepSeek server reads its model into memory first: minutes, longer from a hard disk */
        set_life(c.index, strstr(s.model, "deepseek") || wcsstr(s.name, L"dsv41") ? "starting (warming model)" : "starting");
        if (wait_health(&s, 1, 1800)) remember(L":%d answers again after %.0f s", s.port, (now_ms() - t0) / 1000.0);
        else remember(L":%d did not answer within 30 minutes", s.port);
    }
done:
    set_life(c.index, "");
    EnterCriticalSection(&g_lock);
    g_state.busy_control = 0;
    if (started_here) {
        g_state.srv[c.index].started_here = 1;
        g_state.srv[c.index].pid = 0;      /* the new process: classify_local records it */
    }
    LeaveCriticalSection(&g_lock);
    InterlockedExchange(&g_want_discover, 1);
    SetEvent(g_wake);
    return 0;
}

static void control(int index, int op, const char *model) {
    Control *c;
    HANDLE t;
    EnterCriticalSection(&g_lock);
    if (g_state.busy_control || index < 0 || index >= g_state.nsrv) { LeaveCriticalSection(&g_lock); return; }
    g_state.busy_control = 1;
    LeaveCriticalSection(&g_lock);
    c = (Control *)calloc(1, sizeof *c);
    if (!c) return;
    c->index = index;
    c->op = op;
    if (model) copy_a(c->model, sizeof c->model, model);
    t = CreateThread(NULL, 0, control_thread, c, 0, NULL);
    if (t) CloseHandle(t);
    else { free(c); EnterCriticalSection(&g_lock); g_state.busy_control = 0; LeaveCriticalSection(&g_lock); }
}

/* ------------------------------------------------------------------ painting helpers */
static int g_wsl_view;   /* the dashboard shows the WSL panel */
typedef struct { HFONT light, mid, label, num, big, body, bold, tiny; } Fonts;
static Fonts g_fp, g_fd;   /* popup fonts (g_dpi), dashboard fonts (g_dash_dpi) */
static const Fonts *F;     /* the set the current paint uses */
static int g_sdpi = 96;    /* the DPI the current paint uses */
#define D(v) MulDiv((v), g_sdpi, 96)

static HFONT make_font(const wchar_t *face, int at96, int weight, int dpi) {
    return CreateFontW(-MulDiv(at96, dpi, 96), 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                       CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
}

static void free_fonts(Fonts *f) {
    HFONT *all = (HFONT *)f;
    int i;
    for (i = 0; i < (int)(sizeof *f / sizeof(HFONT)); i++) if (all[i]) { DeleteObject(all[i]); all[i] = NULL; }
}

/* Segoe UI ships with Windows 10 and 11; no font file is shipped (Fluid's DIN OT is licensed) */
static void build_fonts(Fonts *f, int dpi) {
    free_fonts(f);
    f->light = make_font(L"Segoe UI Light", 20, FW_LIGHT, dpi);
    f->mid = make_font(L"Segoe UI Semibold", 13, FW_SEMIBOLD, dpi);
    f->label = make_font(L"Segoe UI Semibold", 10, FW_SEMIBOLD, dpi);
    f->num = make_font(L"Segoe UI Light", 26, FW_LIGHT, dpi);
    f->big = make_font(L"Segoe UI Light", 34, FW_LIGHT, dpi);
    f->body = make_font(L"Segoe UI", 12, FW_NORMAL, dpi);
    f->bold = make_font(L"Segoe UI", 12, FW_BOLD, dpi);
    f->tiny = make_font(L"Segoe UI", 10, FW_NORMAL, dpi);
}

static void fill(HDC dc, int l, int t, int r, int b, COLORREF c) {
    RECT rc = { l, t, r, b };
    HBRUSH br = CreateSolidBrush(c);
    FillRect(dc, &rc, br);
    DeleteObject(br);
}

/* ---- the layout check (--snapshot): every piece of text and every button a paint draws, as a box; two boxes that
   overlap, or a box that leaves its area, are a layout bug. layout-*.txt lists them; an empty list is the pass. */
typedef struct { RECT r; wchar_t what[48]; int area; } Box;
#define MAX_BOX 1024
static Box g_box[MAX_BOX];
static int g_nbox, g_area;            /* g_area: the area the paint is in now (its index in g_area_r) */
static RECT g_area_r[8];
static int g_clip_top, g_clip_bottom = 1 << 30;   /* the visible band of a scrolled area: boxes and hits outside it do not count */

static void area_begin(int index, int l, int t, int r, int b) {
    RECT rc = { l, t, r, b };
    g_area = index;
    g_area_r[index] = rc;
}

static void box_add(int l, int t, int r, int b, const wchar_t *what) {
    if (t < g_clip_top) t = g_clip_top;   /* a scrolled area shows only its band: the rest is clipped away */
    if (b > g_clip_bottom) b = g_clip_bottom;
    if (g_nbox >= MAX_BOX || r <= l || b <= t) return;
    SetRect(&g_box[g_nbox].r, l, t, r, b);
    wcsncpy(g_box[g_nbox].what, what, 47);
    g_box[g_nbox].what[47] = 0;
    g_box[g_nbox].area = g_area;
    g_nbox++;
}

static int text_at(HDC dc, HFONT f, COLORREF c, int x, int y, const wchar_t *s) {
    SIZE sz;
    SelectObject(dc, f);
    SetTextColor(dc, c);
    TextOutW(dc, x, y, s, (int)wcslen(s));
    GetTextExtentPoint32W(dc, s, (int)wcslen(s), &sz);
    if (s[0]) box_add(x, y, x + sz.cx, y + sz.cy, s);
    return sz.cx;
}

/* text in at most w pixels: cut with an ellipsis when it is longer; returns the width drawn */
static int text_fit(HDC dc, HFONT f, COLORREF c, int x, int y, int w, const wchar_t *s) {
    RECT r;
    SIZE sz;
    wchar_t buf[400];
    if (w <= 0 || !s[0]) return 0;
    SelectObject(dc, f);
    GetTextExtentPoint32W(dc, s, (int)wcslen(s), &sz);
    if (sz.cx <= w) return text_at(dc, f, c, x, y, s);
    wcsncpy(buf, s, 399);
    buf[399] = 0;
    SetRect(&r, x, y, x + w, y + sz.cy);
    SetTextColor(dc, c);
    DrawTextW(dc, buf, -1, &r, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS | DT_MODIFYSTRING);
    DrawTextW(dc, buf, -1, &r, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX | DT_CALCRECT);
    box_add(x, y, min(x + w, (int)r.right), y + sz.cy, s);
    return min(w, (int)(r.right - x));
}

static int text_fit_right(HDC dc, HFONT f, COLORREF c, int right, int y, int w, const wchar_t *s) {
    SIZE sz;
    SelectObject(dc, f);
    GetTextExtentPoint32W(dc, s, (int)wcslen(s), &sz);
    if (sz.cx <= w) { text_at(dc, f, c, right - sz.cx, y, s); return sz.cx; }
    return text_fit(dc, f, c, right - w, y, w, s);
}

static int text_w(HDC dc, HFONT f, const wchar_t *s) {
    SIZE sz;
    SelectObject(dc, f);
    GetTextExtentPoint32W(dc, s, (int)wcslen(s), &sz);
    return sz.cx;
}

static void text_right(HDC dc, HFONT f, COLORREF c, int right, int y, const wchar_t *s) {
    text_at(dc, f, c, right - text_w(dc, f, s), y, s);
}

/* an uppercase label with letter spacing, as Fluid draws its captions */
static int label_at(HDC dc, int x, int y, COLORREF c, const wchar_t *s) {
    wchar_t up[96];
    int w, old;
    wcsncpy(up, s, 95);
    up[95] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    w = text_at(dc, F->label, c, x, y, up) + (int)wcslen(up) * D(1);
    SetTextCharacterExtra(dc, old);
    return w;
}

static void hline(HDC dc, int x0, int x1, int y, COLORREF c) { fill(dc, x0, y, x1, y + 1, c); }

static void bar(HDC dc, int x, int y, int w, int h, double frac, COLORREF c) {
    fill(dc, x, y, x + w, y + h, EDGE);
    if (frac > 0) fill(dc, x, y, x + (int)(w * (frac > 1 ? 1 : frac)), y + h, c);
}

/* a graph of the last n points: a line and a faint fill, scaled to top (or the largest value) */
static void spark(HDC dc, int x, int y, int w, int h, const Ring *r, double top, COLORREF c) {
    void *g = NULL, *pen = NULL, *brush = NULL;
    GPointF pts[HIST + 2];
    int i, n = r->n, np = 0, show = w / D(2);
    double m = top > 0 ? top : ring_max(r);
    fill(dc, x, y, x + w, y + h, PANEL);
    if (n < 2 || m <= 0) { hline(dc, x, x + w, y + h - 1, EDGE); return; }
    if (show > n) show = n;
    if (show > HIST) show = HIST;
    if (show < 2) show = 2;
    for (i = 0; i < show; i++) {
        double v = ring_at(r, n - show + i) / m;
        if (v > 1) v = 1;
        if (v < 0) v = 0;
        pts[np].x = (float)x + (float)w * (float)i / (float)(show - 1);
        pts[np].y = (float)(y + h - 1) - (float)(h - 2) * (float)v;
        np++;
    }
    if (GdipCreateFromHDC(dc, &g) != 0) return;
    GdipSetSmoothingMode(g, 4);
    GdipSetPixelOffsetMode(g, 4);
    if (GdipCreateSolidFill(ARGB_OF(c, 40), &brush) == 0) {
        pts[np].x = (float)(x + w); pts[np].y = (float)(y + h);
        pts[np + 1].x = (float)x; pts[np + 1].y = (float)(y + h);
        GdipFillPolygon(g, brush, pts, np + 2, 0);
        GdipDeleteBrush(brush);
    }
    if (GdipCreatePen1(ARGB_OF(c, 255), (float)D(1) + 0.5f, 2, &pen) == 0) {
        GdipDrawLines(g, pen, pts, np);
        GdipDeletePen(pen);
    }
    GdipDeleteGraphics(g);
}

/* Fluid's ring: a dark track and a lime arc for a percentage */
static void ring(HDC dc, int cx, int cy, int outer, int inner, double pct, COLORREF c) {
    void *g = NULL, *track = NULL, *val = NULL;
    float mid = (outer + inner) / 2.f, wid = (float)(outer - inner);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    if (GdipCreateFromHDC(dc, &g) != 0) return;
    GdipSetSmoothingMode(g, 4);
    GdipSetPixelOffsetMode(g, 4);
    if (GdipCreatePen1(0xFF232323u, wid, 2, &track) == 0) {
        GdipDrawEllipse(g, track, cx - mid, cy - mid, mid * 2, mid * 2);
        GdipDeletePen(track);
    }
    if (pct > 0.3 && GdipCreatePen1(ARGB_OF(c, 255), wid, 2, &val) == 0) {
        GdipDrawArc(g, val, cx - mid, cy - mid, mid * 2, mid * 2, -90.f, (float)(pct * 3.6));
        GdipDeletePen(val);
    }
    GdipDeleteGraphics(g);
}

static void dot(HDC dc, int cx, int cy, int r, COLORREF c) {
    void *g = NULL, *b = NULL;
    if (GdipCreateFromHDC(dc, &g) != 0) return;
    GdipSetSmoothingMode(g, 4);
    if (GdipCreateSolidFill(ARGB_OF(c, 255), &b) == 0) {
        GdipFillEllipse(g, b, (float)(cx - r), (float)(cy - r), (float)(2 * r), (float)(2 * r));
        GdipDeleteBrush(b);
    }
    GdipDeleteGraphics(g);
}

static void fmt_int(wchar_t *out, int cap, double v) {   /* 12,345 */
    wchar_t raw[32], *o = out;
    int len, i, lead;
    swprintf(raw, 32, L"%.0f", v < 0 ? 0 : v);
    len = (int)wcslen(raw);
    lead = len % 3 ? len % 3 : 3;
    for (i = 0; i < len && o - out < cap - 2; i++) {
        if (i && (i - lead) % 3 == 0 && i >= lead) *o++ = L',';
        *o++ = raw[i];
    }
    *o = 0;
}

static COLORREF phase_color(const Server *s) {
    if (!s->online) return RED;
    if (strstr(s->phase, "generat") || !strcmp(s->phase, "decode")) return LIME;
    if (strcmp(s->phase, "idle")) return CYAN;
    return GREY;
}

static void phase_text(const Server *s, wchar_t *out, int cap) {
    if (s->life[0] && (!s->online || !strcmp(s->life, "stopping"))) { utf8_to_w(s->life, out, cap); CharUpperBuffW(out, (DWORD)wcslen(out)); return; }
    if (!s->online && s->unit_state[0]) {
        if (!strcmp(s->unit_state, "active") || !strcmp(s->unit_state, "activating") || !strcmp(s->unit_state, "reloading"))
            wcsncpy(out, strstr(s->model, "deepseek") || wcsstr(s->name, L"dsv41") ? L"STARTING (WARMING MODEL)" : L"STARTING", cap);
        else if (!strcmp(s->unit_state, "failed")) wcsncpy(out, L"FAILED (SEE LOGS)", cap);
        else wcsncpy(out, L"STOPPED", cap);
        return;
    }
    if (!s->online) { wcsncpy(out, L"UNREACHABLE", cap); return; }
    if (!s->kindi) { wcsncpy(out, L"NOT KINDI", cap); return; }
    if (strstr(s->phase, "generat")) wcsncpy(out, L"GENERATING", cap);
    else if (!strcmp(s->phase, "prompt")) wcsncpy(out, L"READING PROMPT", cap);
    else if (!strcmp(s->phase, "idle")) wcsncpy(out, L"IDLE", cap);
    else { utf8_to_w(s->phase, out, cap); CharUpperBuffW(out, (DWORD)wcslen(out)); }
}

static void server_title(const Server *s, wchar_t *out, int cap) {
    wchar_t m[64];
    utf8_to_w(s->model, m, 64);
    if (s->front) swprintf(out, cap, L"front door :%d", s->port);
    else if (!m[0]) swprintf(out, cap, L"%s:%d", s->host, s->port);   /* not answered yet: its address */
    else swprintf(out, cap, L"%s", m);
}

/* the "speed now" of a server: the observed rate while it writes, else the last request's */
static double speed_now(const Server *s) {
    if (s->write_tps > 0) return s->write_tps;
    if (s->read_tps > 0) return s->read_tps;
    return 0;
}

/* the card a server runs on: this PC's card (NVML) when the monitor matched it, else what the server reports in
   /health; returns the RG_* bits that are known */
typedef struct { double util, used, total, temp, power, limit; wchar_t name[64]; const Ring *util_h, *power_h; } GpuView;
static int server_gpu(const State *st, const Server *s, GpuView *g) {
    int bits = 0;
    ZeroMemory(g, sizeof *g);
    if (s->card >= 0 && s->card < st->ncard) {
        const Card *c = &st->card[s->card];
        g->util = c->util; g->used = c->used_mib; g->total = c->total_mib; g->temp = c->temp; g->power = c->power_w;
        g->limit = c->limit_w; g->util_h = &c->util_h; g->power_h = &c->power_h;
        utf8_to_w(strncmp(c->name, "NVIDIA ", 7) ? c->name : c->name + 7, g->name, 64);
        return RG_UTIL | RG_MEM | RG_TEMP | RG_POWER | RG_NAME | (c->limit_w > 0 ? RG_LIMIT : 0);
    }
    if (s->rgpu & RG_NAME) utf8_to_w(strncmp(s->rgpu_name, "NVIDIA ", 7) ? s->rgpu_name : s->rgpu_name + 7, g->name, 64);
    if (s->rgpu & RG_UTIL) { g->util = s->r_util; g->util_h = &s->r_util_h; }
    if (s->rgpu & RG_MEM) { g->used = s->r_used; g->total = s->r_total; }
    else if (s->gpu_total > 0) { g->used = s->gpu_total - s->gpu_free; g->total = s->gpu_total; bits |= RG_MEM; }
    if (s->rgpu & RG_TEMP) g->temp = s->r_temp;
    if (s->rgpu & RG_POWER) { g->power = s->r_power; g->power_h = &s->r_power_h; }
    if (s->rgpu & RG_LIMIT) g->limit = s->r_limit;
    return bits | s->rgpu;
}

/* ------------------------------------------------------------------ the tray popup */
#define POPUP_W 380
typedef struct { RECT r; int what, index; } Hit;
static Hit g_hits[64];
static int g_nhits;
static void add_hit(int l, int t, int r, int b, int what, int index) {
    if (g_nhits < 64) { RECT rc = { l, t, r, b }; g_hits[g_nhits].r = rc; g_hits[g_nhits].what = what; g_hits[g_nhits].index = index; g_nhits++; }
}
enum { H_DASH = 1, H_RESTART, H_MODEL, H_SERVER, H_START, H_STOP, H_CLOSE, H_ADD, H_REMOVE, H_LOGS,
       H_WSL_CHECK, H_WSL_INSTALL, H_WSL_START, H_WSL_CLOSE, H_WSL_OPEN, H_FLEET, H_FIND, H_SORT, H_ROW, H_CLEAR_ALL,
       H_PEAKS, H_SCAN_LAN, H_SCAN_TS, H_SCAN_GO, H_SCAN_STOP, H_SCAN_ROW, H_SCAN_ADD, H_SCAN_ALL, H_SCAN_CLOSE, H_SCAN_EXPAND,
       H_NET_TOGGLE, H_NET_RENAME, H_NET_REMOVE, H_NET_ADD, H_SCAN_EVERY, H_SCAN_MARK, H_FLEET_MODE, H_RANGE, H_OFFLINE };

static int popup_height(const State *st) {
    int h = 64, i;
    for (i = 0; i < st->nsrv; i++) if (!st->srv[i].gone) h += st->srv[i].kindi && st->srv[i].online ? 128 : 30;
    if (!st->nsrv) h += 48;
    h += st->ncard * 46 + (st->nvml ? 0 : 26) + 136;
    return h;
}

static void button(HDC dc, int x, int y, int w, int h, const wchar_t *t, int on, int what, int index) {
    RECT rc = { x, y, x + w, y + h };
    box_add(x, y, x + w, y + h, t);
    fill(dc, x, y, x + w, y + h, on ? EDGE : PANEL);
    SelectObject(dc, F->bold);
    SetTextColor(dc, on ? LIME : DIM);
    DrawTextW(dc, t, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    if (on) add_hit(x, y, x + w, y + h, what, index);
}

static void draw_popup(HDC mem, int W, int H, const State *st) {
    RECT rc = { 0, 0, W, H };
    int y, i, pad, cur = -1;
    wchar_t t[160], t2[64];
    F = &g_fp;
    g_sdpi = g_dpi;
    g_nhits = 0;
    g_nbox = 0;
    g_clip_top = 0;
    g_clip_bottom = 1 << 30;
    area_begin(0, 0, 0, W, H);
    pad = D(18);
    fill(mem, 0, 0, rc.right, rc.bottom, INK);
    SetBkMode(mem, TRANSPARENT);
    /* masthead: KINDI and a lime kicker, as Fluid's "AMIR HUSAIN  FLUID" */
    SetTextCharacterExtra(mem, D(3));
    i = text_at(mem, F->light, PAPER, pad, D(14), L"KINDI");
    SetTextCharacterExtra(mem, D(3));
    text_at(mem, F->mid, LIME, pad + i + D(26), D(20), L"MONITOR");
    SetTextCharacterExtra(mem, 0);
    {
        int busy = 0, online = 0;
        for (i = 0; i < st->nsrv; i++) if (st->srv[i].kindi) { online += st->srv[i].online; busy += st->srv[i].online && strcmp(st->srv[i].phase, "idle"); }
        swprintf(t, 160, L"%d ONLINE", online);
        text_right(mem, F->label, GREY, W - pad, D(24), t);
    }
    y = D(52);
    hline(mem, 0, W, y, EDGE);
    y += D(10);
    if (!st->nsrv) {
        text_at(mem, F->body, GREY, pad, y + D(8), L"No server found on this PC.");
        y += D(48);
    }
    for (i = 0; i < st->nsrv; i++) {
        const Server *s = &st->srv[i];
        COLORREF pc = phase_color(s);
        if (s->gone) continue;
        server_title(s, t, 160);
        if (!s->kindi || !s->online) {
            int rw;
            {
                wchar_t ph[48];
                phase_text(s, ph, 48);
                swprintf(t2, 64, L":%d  %s", s->port, ph);
            }
            rw = text_w(mem, F->label, t2);
            text_right(mem, F->label, DIM, W - pad, y + D(6), t2);
            text_fit(mem, F->body, DIM, pad, y + D(4), W - 2 * pad - rw - D(10), t);
            y += D(30);
            continue;
        }
        if (cur < 0) cur = i;
        dot(mem, pad + D(4), y + D(11), D(4), pc);
        phase_text(s, t2, 64);
        {
            int pw = text_w(mem, F->label, t2) + (int)wcslen(t2) * D(1);
            label_at(mem, W - pad - pw, y + D(5), pc, t2);
            text_fit(mem, F->mid, PAPER, pad + D(16), y + D(2), W - 2 * pad - D(16) - pw - D(10), t);
        }
        add_hit(0, y, W, y + D(24), H_SERVER, i);
        y += D(26);
        /* the big number: tok/s now, and the graph of the last minutes */
        swprintf(t, 160, L"%.1f", speed_now(s));
        text_at(mem, F->num, s->write_tps > 0 ? PAPER : GREY, pad, y, t);
        label_at(mem, pad, y + D(36), GREY, s->read_tps > 0 && s->write_tps <= 0 ? L"read tok/s" : L"write tok/s");
        spark(mem, pad + D(110), y + D(2), W - 2 * pad - D(110), D(44), &s->wtps, 0, LIME);
        y += D(54);
        {
            GpuView g;
            int bits = server_gpu(st, s, &g);
            if (!strcmp(s->phase, "prompt") && s->to_read > 0) bar(mem, pad, y, W - 2 * pad, D(4), s->read / s->to_read, CYAN);
            else if ((bits & RG_MEM) && g.total > 0) bar(mem, pad, y, W - 2 * pad, D(4), g.used / g.total, g.used > g.total * 0.95 ? RED : DIM);
            y += D(8);
            {
                wchar_t ctx[32];
                fmt_int(ctx, 32, s->ctx);
                swprintf(t, 160, L"ctx %s   slots %d/%d   :%d   %s", ctx, s->slots_busy, s->slots_n, s->port, KIND_NAME[s->kind]);
                text_fit(mem, F->tiny, GREY, pad, y, W - 2 * pad, t);
            }
            y += D(16);
            {   /* MAX write / read (held until cleared), and the server's card when it is not one of this PC's */
                int mw;
                if (s->max_w > 0 || s->max_r > 0) swprintf(t, 160, L"MAX write %.1f   read %.0f tok/s", s->max_w, s->max_r);
                else wcscpy(t, L"MAX write --   read --");
                mw = text_at(mem, F->tiny, LIME, pad, y, t);
                if (s->card < 0 && (bits & RG_UTIL)) {
                    if (bits & RG_TEMP) swprintf(t, 160, L"GPU %.0f%%  %.0f\u00B0C", g.util, g.temp); else swprintf(t, 160, L"GPU %.0f%%", g.util);
                    text_fit_right(mem, F->tiny, GREY, W - pad, y, W - 2 * pad - mw - D(12), t);
                }
            }
            y += D(24);
        }
    }
    hline(mem, 0, W, y, EDGE);
    y += D(8);
    if (!st->nvml) { text_fit(mem, F->tiny, DIM, pad, y + D(4), W - 2 * pad, L"No NVIDIA driver (NVML) on this PC"); y += D(26); }
    for (i = 0; i < st->ncard; i++) {
        const Card *c = &st->card[i];
        wchar_t nm[64];
        utf8_to_w(strncmp(c->name, "NVIDIA ", 7) ? c->name : c->name + 7, nm, 64);
        swprintf(t, 160, L"GPU %d  %s", i, nm);
        text_fit(mem, F->bold, PAPER, pad, y, W - 2 * pad - D(158), t);
        swprintf(t, 160, L"%.0f%%", c->util);
        text_right(mem, F->bold, LIME, W - pad, y, t);
        spark(mem, W - pad - D(150), y + D(2), D(110), D(14), &c->util_h, 100, LIME);
        swprintf(t, 160, L"%.1f / %.0f GiB   %.0f\u00B0C   %.0f W   %.0f MHz   PCIe %d x%d",
                 c->used_mib / 1024, c->total_mib / 1024, c->temp, c->power_w, c->sm_mhz, c->gen, c->width);
        text_fit(mem, F->tiny, GREY, pad, y + D(20), W - 2 * pad, t);
        y += D(46);
    }
    hline(mem, 0, W, y, EDGE);
    y += D(10);
    swprintf(t, 160, L"CPU %.0f%%", st->host.cpu);
    text_at(mem, F->tiny, GREY, pad, y, t);
    spark(mem, pad + D(64), y + D(1), W / 2 - pad - D(76), D(14), &st->host.cpu_h, 100, CYAN);
    swprintf(t, 160, L"RAM %.0f / %.0f GiB", st->host.ram_used_gb, st->host.ram_total_gb);
    text_at(mem, F->tiny, GREY, W / 2 + D(4), y, t);
    bar(mem, W / 2 + D(4), y + D(17), W / 2 - pad - D(4), D(3), st->host.ram_pct / 100, CYAN);
    y += D(26);
    swprintf(t, 160, L"COMMIT %.0f / %.0f GiB", st->host.commit_gb, st->host.commit_limit_gb);
    text_at(mem, F->tiny, GREY, pad, y, t);
    bar(mem, pad, y + D(17), W / 2 - pad - D(12), D(3), st->host.commit_pct / 100, st->host.commit_pct >= 90 ? RED : CYAN);
    swprintf(t, 160, L"DISK %.0f%%   %.0f GiB free", st->host.disk_pct, st->host.disk_free_gb);
    text_at(mem, F->tiny, GREY, W / 2 + D(4), y, t);
    bar(mem, W / 2 + D(4), y + D(17), W / 2 - pad - D(4), D(3), st->host.disk_pct / 100, DIM);
    y += D(34);
    {
        int bw = (W - 2 * pad - 2 * D(8)) / 3;
        button(mem, pad, y, bw, D(30), L"DASHBOARD", 1, H_DASH, 0);
        button(mem, pad + bw + D(8), y, bw, D(30), L"RESTART", cur >= 0 && st->srv[cur].kind != K_LAN && !st->busy_control, H_RESTART, cur);
        button(mem, pad + 2 * (bw + D(8)), y, bw, D(30), L"MODEL", cur >= 0 && st->srv[cur].kind != K_LAN && st->srv[cur].kind != K_WSL_UNIT && !st->busy_control, H_MODEL, cur);
    }
    hline(mem, 0, W, 0, EDGE);
    {
        HPEN pen = CreatePen(PS_SOLID, 1, EDGE);
        HGDIOBJ op = SelectObject(mem, pen), ob = SelectObject(mem, GetStockObject(NULL_BRUSH));
        Rectangle(mem, 0, 0, rc.right, rc.bottom);
        SelectObject(mem, op);
        SelectObject(mem, ob);
        DeleteObject(pen);
    }
}

/* paint a window through a back buffer: draw(mem, width, height, state) */
typedef void (*DrawFn)(HDC, int, int, const State *);
static void paint_with(HWND hwnd, DrawFn draw, const State *st) {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(hwnd, &ps), mem;
    HBITMAP bmp, oldb;
    RECT rc;
    GetClientRect(hwnd, &rc);
    if (rc.right > 1 && rc.bottom > 1) {
        mem = CreateCompatibleDC(dc);
        bmp = CreateCompatibleBitmap(dc, rc.right, rc.bottom);
        oldb = (HBITMAP)SelectObject(mem, bmp);
        draw(mem, rc.right, rc.bottom, st);
        BitBlt(dc, 0, 0, rc.right, rc.bottom, mem, 0, 0, SRCCOPY);
        SelectObject(mem, oldb);
        DeleteObject(bmp);
        DeleteDC(mem);
    }
    EndPaint(hwnd, &ps);
}

/* ------------------------------------------------------------------ the dashboard */
static Hit g_dhits[256];
static int g_ndhits;
static void add_dhit(int l, int t, int r, int b, int what, int index) {
    if (t < g_clip_top) t = g_clip_top;          /* a scrolled area: only the visible part of a control is clickable */
    if (b > g_clip_bottom) b = g_clip_bottom;
    if (b <= t) return;
    if (g_ndhits < 256) { RECT rc = { l, t, r, b }; g_dhits[g_ndhits].r = rc; g_dhits[g_ndhits].what = what; g_dhits[g_ndhits].index = index; g_ndhits++; }
}

static void dbutton(HDC dc, int x, int y, int w, int h, const wchar_t *t, int on, int what, int index) {
    RECT rc = { x, y, x + w, y + h };
    box_add(x, y, x + w, y + h, t);
    fill(dc, x, y, x + w, y + h, on ? EDGE : PANEL);
    SelectObject(dc, F->bold);
    SetTextColor(dc, on ? LIME : DIM);
    DrawTextW(dc, t, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    if (on) add_dhit(x, y, x + w, y + h, what, index);
}

/* one labelled graph with its current and peak value */
static void graph_box(HDC dc, int x, int y, int w, int h, const wchar_t *name, const Ring *r, double top, COLORREF c,
                      const wchar_t *now_text) {
    wchar_t t[48], up[96];
    int nw = text_w(dc, F->bold, now_text), old;
    wcsncpy(up, name, 95);
    up[95] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    text_fit(dc, F->label, GREY, x, y, w - nw - D(12), up);   /* the name gives way to the value */
    SetTextCharacterExtra(dc, old);
    if (now_text[0]) text_right(dc, F->bold, c, x + w, y - D(2), now_text);
    spark(dc, x, y + D(18), w, h - D(18), r, top, c);
    swprintf(t, 48, L"peak %.1f", ring_max(r));
    text_right(dc, F->tiny, DIM, x + w - D(4), y + D(20), t);
}

/* a key on the left, its value on the right; the value gives way (with an ellipsis) before it covers the key */
static void kv(HDC dc, int x, int y, int w, const wchar_t *k, const wchar_t *v) {
    int kw = text_at(dc, F->tiny, GREY, x, y, k);
    text_fit_right(dc, F->tiny, PAPER, x + w, y, w - kw - D(12), v);
}

/* ---- the fleet view: every server in one sortable table, with a total row */
enum { FC_SERVER, FC_HOST, FC_STATE, FC_WRITE, FC_MAXW, FC_READ, FC_MAXR, FC_QUEUE, FC_GPU, FC_VRAM, FC_UPTIME, FC_N };
static const wchar_t *FC_NAME[FC_N] = { L"Server", L"Address", L"State", L"Write", L"Max W", L"Read", L"Max R", L"Queue",
                                        L"GPU", L"VRAM", L"Uptime" };
static const int FC_W[FC_N] = { 150, 150, 112, 58, 58, 58, 58, 52, 46, 92, 70 };   /* at 96 DPI; Server takes the rest */
static const int FC_DROP[FC_N] = { 99, 1, 98, 97, 97, 96, 96, 4, 3, 5, 2 };         /* the narrow window drops the lowest first */
static int g_sort_col = -1, g_sort_desc = 1;   /* -1: the monitor's own order */
static const State *g_sort_st;

static double fleet_value(const State *st, const Server *s, int col) {
    GpuView g;
    int bits;
    switch (col) {
    case FC_WRITE: return s->online ? s->write_tps : -1;
    case FC_MAXW: return s->max_w;
    case FC_READ: return s->online ? s->read_tps : -1;
    case FC_MAXR: return s->max_r;
    case FC_QUEUE: return s->online ? s->q_chat + s->q_bg : -1;
    case FC_UPTIME: return s->online && s->has_uptime ? s->uptime : -1;
    case FC_STATE: return !s->online ? 0 : !strcmp(s->phase, "idle") ? 1 : 2;
    }
    bits = server_gpu(st, s, &g);
    if (col == FC_GPU) return s->online && (bits & RG_UTIL) ? g.util : -1;
    if (col == FC_VRAM) return s->online && (bits & RG_MEM) && g.total > 0 ? g.used / g.total : -1;
    return 0;
}

static int fleet_cmp(const void *a, const void *b) {
    const Server *x = &g_sort_st->srv[*(const int *)a], *y = &g_sort_st->srv[*(const int *)b];
    int r = 0;
    if (g_sort_col == FC_SERVER || g_sort_col == FC_HOST) {
        wchar_t p[160], q[160];
        if (g_sort_col == FC_SERVER) { server_title(x, p, 160); server_title(y, q, 160); }
        else { swprintf(p, 160, L"%s:%05d", x->host, x->port); swprintf(q, 160, L"%s:%05d", y->host, y->port); }
        r = _wcsicmp(p, q);
        return g_sort_desc ? -r : r;
    }
    {
        double u = fleet_value(g_sort_st, x, g_sort_col), v = fleet_value(g_sort_st, y, g_sort_col);
        r = u < v ? -1 : u > v ? 1 : 0;
    }
    if (!r) return *(const int *)a - *(const int *)b;
    return g_sort_desc ? -r : r;
}

static void fmt_rate(wchar_t *out, int cap, double v, int decimals) {
    if (v < 0) wcsncpy(out, L"--", cap);
    else if (v >= 1000) { wchar_t a[32]; fmt_int(a, 32, v); wcsncpy(out, a, cap); }
    else swprintf(out, cap, decimals ? L"%.1f" : L"%.0f", v);
}

static int draw_fleet(HDC mem, int x, int y, int w, const State *st) {
    int col_x[FC_N + 1], show[FC_N], order[MAX_SRV], n = 0, i, c, used, rowh = D(30), y0 = y;
    int online = 0, nk = 0, gpu_n = 0;
    double sw = 0, smw = 0, sr = 0, smr = 0, sq = 0, gsum = 0, vu = 0, vt = 0;
    wchar_t t[200];
    /* the columns that fit, dropping the least important first */
    for (c = 0; c < FC_N; c++) show[c] = 1;
    for (;;) {
        int need = 0, low = -1;
        for (c = 0; c < FC_N; c++) if (show[c]) need += D(c == FC_SERVER ? 120 : FC_W[c]);
        if (need <= w) break;
        for (c = 0; c < FC_N; c++) if (show[c] && FC_DROP[c] < 90 && (low < 0 || FC_DROP[c] < FC_DROP[low])) low = c;
        if (low < 0) break;
        show[low] = 0;
    }
    used = 0;
    for (c = 1; c < FC_N; c++) if (show[c]) used += D(FC_W[c]);
    col_x[0] = x;
    for (c = 0, i = x; c < FC_N; c++) {
        col_x[c] = i;
        if (show[c]) i += c == FC_SERVER ? max(D(120), w - used) : D(FC_W[c]);
    }
    col_x[FC_N] = x + w;
    /* the header: the names; the sorted column has an arrow */
    for (c = 0; c < FC_N; c++) {
        int cw, nx, right = c >= FC_WRITE;
        if (!show[c]) continue;
        for (nx = c + 1; nx < FC_N && !show[nx]; nx++) {}
        cw = col_x[nx < FC_N ? nx : FC_N] - col_x[c];
        swprintf(t, 200, L"%s%s", FC_NAME[c], g_sort_col == c ? (g_sort_desc ? L" \x25BE" : L" \x25B4") : L"");
        CharUpperBuffW(t, (DWORD)wcslen(t));
        if (right) text_fit_right(mem, F->label, g_sort_col == c ? LIME : GREY, col_x[c] + cw - D(8), y, cw - D(8), t);
        else text_fit(mem, F->label, g_sort_col == c ? LIME : GREY, col_x[c], y, cw - D(8), t);
        add_dhit(col_x[c], y - D(4), col_x[c] + cw, y + D(16), H_SORT, c);
    }
    y += D(20);
    hline(mem, x, x + w, y, EDGE);
    y += D(4);
    for (i = 0; i < st->nsrv; i++) if (!st->srv[i].gone) order[n++] = i;
    if (g_sort_col >= 0) { g_sort_st = st; qsort(order, n, sizeof order[0], fleet_cmp); }
    for (i = 0; i < n; i++) {
        const Server *s = &st->srv[order[i]];
        GpuView g;
        int bits = server_gpu(st, s, &g);
        if (s->kindi) nk++;
        if (s->kindi && s->online) {
            online++;
            sw += s->write_tps; sr += s->read_tps; sq += s->q_chat + s->q_bg;
            if (bits & RG_UTIL) { gsum += g.util; gpu_n++; }
            if ((bits & RG_MEM) && g.total > 0) { vu += g.used; vt += g.total; }
        }
        smw += s->max_w; smr += s->max_r;
        if (i % 2) fill(mem, x, y, x + w, y + rowh, RGB(13, 13, 13));
        for (c = 0; c < FC_N; c++) {
            int cw, nx, right = c >= FC_WRITE, ty = y + D(7);
            COLORREF col = s->online && s->kindi ? PAPER : DIM;
            if (!show[c]) continue;
            for (nx = c + 1; nx < FC_N && !show[nx]; nx++) {}
            cw = col_x[nx < FC_N ? nx : FC_N] - col_x[c] - D(8);
            t[0] = 0;
            switch (c) {
            case FC_SERVER: dot(mem, col_x[c] + D(4), y + D(15), D(4), s->kindi ? phase_color(s) : DIM); server_title(s, t, 200);
                text_fit(mem, F->body, col, col_x[c] + D(14), y + D(5), cw - D(14), t); t[0] = 0; break;
            case FC_HOST: swprintf(t, 200, L"%s:%d", s->host, s->port); col = GREY; break;
            case FC_STATE: phase_text(s, t, 200); col = phase_color(s); break;
            case FC_WRITE: fmt_rate(t, 200, fleet_value(st, s, c), 1); break;
            case FC_MAXW: fmt_rate(t, 200, s->max_w > 0 ? s->max_w : -1, 1); col = LIME; break;
            case FC_READ:
                if (s->online && s->reading_nolive) { swprintf(t, 200, L"reading %.0f s", s->reading_s); col = CYAN; }
                else fmt_rate(t, 200, fleet_value(st, s, c), 0);
                break;
            case FC_MAXR: fmt_rate(t, 200, s->max_r > 0 ? s->max_r : -1, 0);
                if (s->max_r > 0 && s->max_r_est) { wchar_t e[200]; swprintf(e, 200, L"\x2248%s", t); wcscpy(t, e); }
                col = CYAN; break;
            case FC_QUEUE: fmt_rate(t, 200, fleet_value(st, s, c), 0); break;
            case FC_GPU: if (s->online && (bits & RG_UTIL)) swprintf(t, 200, L"%.0f%%", g.util); else wcscpy(t, L"--"); break;
            case FC_VRAM: if (s->online && (bits & RG_MEM) && g.total > 0) swprintf(t, 200, L"%.1f/%.0f G", g.used / 1024, g.total / 1024);
                else wcscpy(t, L"--"); break;
            case FC_UPTIME: if (s->online && s->has_uptime) swprintf(t, 200, L"%.0fh %02.0fm", floor(s->uptime / 3600), fmod(floor(s->uptime / 60), 60));
                else wcscpy(t, L"--"); break;
            }
            if (!t[0]) continue;
            if (c == FC_STATE) {   /* the state as a label, as in the server view */
                int old = SetTextCharacterExtra(mem, D(1));
                text_fit(mem, F->label, col, col_x[c], y + D(9), cw, t);
                SetTextCharacterExtra(mem, old);
            } else if (right) text_fit_right(mem, F->tiny, col, col_x[c] + cw, ty, cw, t);
            else text_fit(mem, F->tiny, col, col_x[c], ty, cw, t);
        }
        add_dhit(x, y, x + w, y + rowh, H_ROW, order[i]);
        y += rowh;
    }
    if (!n) { text_at(mem, F->body, GREY, x, y + D(8), L"No server yet: FIND ON NETWORK scans the LAN and Tailscale."); y += rowh; }
    hline(mem, x, x + w, y + D(2), EDGE);
    y += D(8);
    /* the fleet total */
    for (c = 0; c < FC_N; c++) {
        int cw, nx, right = c >= FC_WRITE;
        if (!show[c]) continue;
        for (nx = c + 1; nx < FC_N && !show[nx]; nx++) {}
        cw = col_x[nx < FC_N ? nx : FC_N] - col_x[c] - D(8);
        t[0] = 0;
        switch (c) {
        case FC_SERVER: swprintf(t, 200, L"Fleet total, %d of %d online", online, nk); break;
        case FC_WRITE: fmt_rate(t, 200, sw, 1); break;
        case FC_MAXW: fmt_rate(t, 200, smw, 1); break;
        case FC_READ: fmt_rate(t, 200, sr, 0); break;
        case FC_MAXR: fmt_rate(t, 200, smr, 0); break;
        case FC_QUEUE: fmt_rate(t, 200, sq, 0); break;
        case FC_GPU: if (gpu_n) swprintf(t, 200, L"%.0f%%", gsum / gpu_n); break;
        case FC_VRAM: if (vt > 0) swprintf(t, 200, L"%.0f/%.0f G", vu / 1024, vt / 1024); break;
        }
        if (!t[0]) continue;
        if (right) text_fit_right(mem, F->bold, c == FC_MAXW ? LIME : c == FC_MAXR ? CYAN : PAPER, col_x[c] + cw, y, cw, t);
        else text_fit(mem, F->bold, PAPER, col_x[c], y, c == FC_SERVER ? col_x[FC_WRITE] - col_x[c] - D(8) : cw, t);
    }
    y += D(24);
    text_fit(mem, F->tiny, DIM, x, y, w, L"Max W / Max R: the highest write and read tok/s seen (10 s windows and each finished request); they hold until cleared.");
    y += D(18);
    if (n && !show[FC_GPU]) { text_fit(mem, F->tiny, DIM, x, y, w, L"A wider window shows more columns."); y += D(18); }
    return y - y0;
}

static void check_box(HDC dc, int x, int y, int on, int enabled);
/* ---- the fleet charts (the default fleet view; TABLE shows the table) */
/* each server keeps its colour: its place in the server list picks one of seven hues (checked for colour-blind
   separation and 3:1 contrast on the dark surface); the eighth server and on repeat them with a dashed line */
static const COLORREF SRV_COL[7] = { RGB(0x39, 0x87, 0xe5), RGB(0xd9, 0x59, 0x26), RGB(0x19, 0x9e, 0x70), RGB(0xc9, 0x85, 0x00),
                                     RGB(0xd5, 0x51, 0x81), RGB(0x90, 0x85, 0xe9), RGB(0xe6, 0x67, 0x67) };
static int g_fleet_table;         /* the fleet view shows the table */
static int g_range;               /* the charts' time range: 0 = 5 min, 1 = 1 h, 2 = 24 h */
static int g_show_offline;        /* the bars, donuts and rings include offline servers */
static double g_ease[8 + 4 * MAX_SRV];   /* the numbers on screen, easing towards their values */
static char g_ease_on[8 + 4 * MAX_SRV];
static int g_no_ease;            /* pictures (--snapshot): the values themselves */
static int g_easing;              /* a number has not reached its value yet: the dashboard repaints soon */

static COLORREF srv_color(int index) { return SRV_COL[index % 7]; }

static double ease(int slot, double target) {
    double v = g_ease[slot];
    if (g_no_ease || !g_ease_on[slot] || fabs(target - v) < 0.05) { v = target; g_ease_on[slot] = 1; }   /* first show: no slide from 0 */
    else { v += (target - v) * 0.35; g_easing = 1; }
    g_ease[slot] = v;
    return v;
}

static void fmt_short(wchar_t *out, int cap, double v) {   /* 12.3, 845, 12.4k, 3.1M */
    if (v >= 1e6) swprintf(out, cap, L"%.1fM", v / 1e6);
    else if (v >= 1e4) swprintf(out, cap, L"%.1fk", v / 1e3);
    else if (v >= 100) swprintf(out, cap, L"%.0f", v);
    else swprintf(out, cap, L"%.1f", v);
}

/* a hero number: a label, the number, and a small line under it */
static void hero(HDC dc, int x, int y, int w, const wchar_t *label, const wchar_t *num, COLORREF c, const wchar_t *sub) {
    wchar_t up[64];
    int old;
    fill(dc, x, y, x + w, y + D(84), PANEL);
    wcsncpy(up, label, 63);
    up[63] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    text_fit(dc, F->label, GREY, x + D(12), y + D(10), w - D(24), up);
    SetTextCharacterExtra(dc, old);
    text_fit(dc, F->num, c, x + D(12), y + D(26), w - D(24), num);
    if (sub && sub[0]) text_fit(dc, F->tiny, DIM, x + D(12), y + D(62), w - D(24), sub);
}

static double nice_top(double m) {
    double p = 1, f;
    if (m <= 0) return 10;
    while (p * 10 <= m) p *= 10;
    while (p > m) p /= 10;
    f = m / p;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

/* stacked areas: one layer per server, in its colour, over the chosen range; a light grid with three labels */
static void stacked(HDC dc, int x, int y, int w, int h, const State *st, int read, const wchar_t *title) {
    int sec = HT_SEC[g_range], k, i, n = HB, order[MAX_SRV], no = 0;
    long long now = (long long)time(NULL);
    double *cum, top = 0;
    void *g = NULL;
    wchar_t t[64], up[64];
    int px = x + D(36), pw = w - D(36), py = y + D(22), ph = h - D(22) - D(18), old;
    static const wchar_t *span[3] = { L"5 min ago", L"1 h ago", L"24 h ago" };
    const Hist *hs[MAX_SRV];
    cum = (double *)calloc((size_t)(MAX_SRV + 1) * HB, sizeof(double));
    if (!cum) return;
    for (k = 0; k < st->nsrv; k++) {   /* the servers with a history, in list order */
        wchar_t key[80];
        const Hist *h;
        if (st->srv[k].gone) continue;
        swprintf(key, 80, L"%s:%d", st->srv[k].host, st->srv[k].port);
        h = hist_get(key, 0);
        if (!h) continue;
        {   /* a server with nothing in this range is no layer (its line would lie on the one under it) */
            double any = 0;
            for (i = 0; i < n && any <= 0; i++) any += tier_at(&h->t[g_range], sec, now, i, read);
            if (any <= 0) continue;
        }
        hs[no] = h;
        order[no++] = k;
    }
    for (i = 0; i < n; i++) {
        double c = 0;
        for (k = 0; k < no; k++) {
            /* 5 min: a 5 s average (a server writes in bursts between polls); 1 h and 24 h buckets are averages already */
            double v = 0;
            int a, na = 0;
            for (a = g_range ? 0 : -2; a <= (g_range ? 0 : 2); a++) {
                int age = n - 1 - i + a;
                if (age >= 0 && age < HB) { v += tier_at(&hs[k]->t[g_range], sec, now, age, read); na++; }
            }
            c += na ? v / na : 0;
            cum[(size_t)(k + 1) * HB + i] = c;
        }
        if (c > top) top = c;
    }
    top = nice_top(top * 1.1);
    wcsncpy(up, title, 63);
    up[63] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    fmt_short(t, 64, fleet_now(st, read));   /* the same number as the tile "now" */
    wcscat(t, L" tok/s now");
    text_fit(dc, F->label, GREY, x, y, w - text_w(dc, F->bold, t) - D(16), up);
    SetTextCharacterExtra(dc, old);
    text_right(dc, F->bold, read ? CYAN : LIME, x + w, y - D(2), t);
    fill(dc, px, py, px + pw, py + ph, PANEL);
    for (i = 0; i <= 2; i++) {   /* the grid: 0, half, top */
        int gy = py + ph - (ph - 1) * i / 2;
        hline(dc, px, px + pw, gy, i ? RGB(28, 28, 28) : EDGE);
        fmt_short(t, 64, top * i / 2);
        text_right(dc, F->tiny, DIM, px - D(6), gy - D(7), t);
    }
    if (GdipCreateFromHDC(dc, &g) == 0) {
        GPointF *pts = (GPointF *)malloc(sizeof(GPointF) * (2 * HB + 2));
        GdipSetSmoothingMode(g, 4);
        GdipSetPixelOffsetMode(g, 4);
        for (k = no - 1; k >= 0 && pts; k--) {   /* top layer first is hidden by the lower ones: draw bottom up */
            int idx = no - 1 - k, m = 0;
            void *brush = NULL, *pen = NULL;
            COLORREF c = srv_color(order[idx]);
            for (i = 0; i < n; i++) {
                pts[m].x = (float)px + (float)pw * i / (n - 1);
                pts[m].y = (float)(py + ph - 1) - (float)(ph - 2) * (float)(cum[(size_t)(idx + 1) * HB + i] / top);
                m++;
            }
            for (i = n - 1; i >= 0; i--) {
                pts[m].x = (float)px + (float)pw * i / (n - 1);
                pts[m].y = (float)(py + ph - 1) - (float)(ph - 2) * (float)(cum[(size_t)idx * HB + i] / top);
                m++;
            }
            if (GdipCreateSolidFill(ARGB_OF(c, 70), &brush) == 0) { GdipFillPolygon(g, brush, pts, m, 0); GdipDeleteBrush(brush); }
            if (GdipCreatePen1(ARGB_OF(c, 255), (float)D(2) * 0.75f, 2, &pen) == 0) { GdipDrawLines(g, pen, pts, n); GdipDeletePen(pen); }
        }
        free(pts);
        GdipDeleteGraphics(g);
    }
    text_at(dc, F->tiny, DIM, px, py + ph + D(3), span[g_range]);
    if (read) {   /* estimated spans in range: say so (servers without a live prompt counter) */
        int est = 0;
        for (k = 0; k < no; k++) if (hs[k]->backfilled > now - (long long)sec * HB) est = 1;
        if (est) text_at(dc, F->tiny, CYAN, px + text_w(dc, F->tiny, span[g_range]) + D(16), py + ph + D(3), L"\x2248 includes estimated reading (servers without a live prompt counter)");
    }
    text_right(dc, F->tiny, DIM, px + pw, py + ph + D(3), L"now");
    free(cum);
}

/* a donut of shares, its legend beside it (name, percent), and a title */
static void donut(HDC dc, int x, int y, int w, const wchar_t *title, const double *v, const COLORREF *c, wchar_t (*names)[64], int n, const wchar_t *empty) {
    int r = D(46), cx = x + r + D(2), cy = y + D(22) + r, k, ly = y + D(24), old;
    double sum = 0, a = -90;
    void *g = NULL;
    wchar_t up[64], t[96];
    wcsncpy(up, title, 63);
    up[63] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    text_fit(dc, F->label, GREY, x, y, w, up);
    SetTextCharacterExtra(dc, old);
    for (k = 0; k < n; k++) sum += v[k] > 0 ? v[k] : 0;
    if (GdipCreateFromHDC(dc, &g) == 0) {
        void *pen = NULL;
        float mid = (float)(r - D(8)), wid = (float)D(14);
        GdipSetSmoothingMode(g, 4);
        if (GdipCreatePen1(0xFF232323u, wid, 2, &pen) == 0) { GdipDrawEllipse(g, pen, cx - mid, cy - mid, mid * 2, mid * 2); GdipDeletePen(pen); }
        for (k = 0; k < n && sum > 0; k++) {
            float sweep = (float)(360.0 * (v[k] > 0 ? v[k] : 0) / sum);
            if (sweep < 0.5f) continue;
            if (GdipCreatePen1(ARGB_OF(c[k], 255), wid, 2, &pen) == 0) {
                GdipDrawArc(g, pen, cx - mid, cy - mid, mid * 2, mid * 2, (float)a + (n > 1 ? 1.f : 0), sweep - (n > 1 ? 2.f : 0));   /* a 2-degree gap */
                GdipDeletePen(pen);
            }
            a += sweep;
        }
        GdipDeleteGraphics(g);
    }
    if (sum <= 0) { text_fit(dc, F->tiny, DIM, cx + r + D(14), ly, x + w - cx - r - D(14), empty); return; }
    for (k = 0; k < n && ly < y + D(22) + 2 * r; k++) {
        fill(dc, cx + r + D(14), ly + D(4), cx + r + D(22), ly + D(12), c[k]);
        swprintf(t, 96, L"%.0f%%  %s", 100.0 * (v[k] > 0 ? v[k] : 0) / sum, names[k]);
        text_fit(dc, F->tiny, GREY, cx + r + D(28), ly, x + w - cx - r - D(28), t);
        ly += D(17);
    }
}

/* horizontal bars, one per server: the value now (its colour) against the peak (a lime tick), the scale shared */
static int bars(HDC dc, int x, int y, int w, const State *st, const wchar_t *title, int what) {
    int k, y0 = y, lw = min(D(150), w / 3), bw, old;
    double top = 0;
    wchar_t up[64], t[64], nm[160];
    wcsncpy(up, title, 63);
    up[63] = 0;
    CharUpperBuffW(up, (DWORD)wcslen(up));
    old = SetTextCharacterExtra(dc, D(1));
    text_fit(dc, F->label, GREY, x, y, w, up);
    SetTextCharacterExtra(dc, old);
    y += D(22);
    for (k = 0; k < st->nsrv; k++) {
        const Server *s = &st->srv[k];
        double now = what == 0 ? s->write_tps : what == 1 ? s->read_tps : 0, peak = what == 0 ? s->max_w : what == 1 ? s->max_r : 0;
        if (s->gone || !s->kindi || (!s->online && !g_show_offline)) continue;   /* offline: only with SHOW OFFLINE */
        if (what == 2) { wchar_t key[80]; const Hist *h; swprintf(key, 80, L"%s:%d", s->host, s->port); h = hist_get(key, 0); now = h ? h->tok_w : 0; }
        if (now > top) top = now;
        if (peak > top) top = peak;
    }
    top = top > 0 ? top : 1;
    for (k = 0; k < st->nsrv; k++) {
        const Server *s = &st->srv[k];
        double now, peak;
        int fw, vw;
        if (s->gone || !s->kindi || (!s->online && !g_show_offline)) continue;   /* offline: only with SHOW OFFLINE */
        now = what == 0 ? s->write_tps : what == 1 ? s->read_tps : 0;
        peak = what == 0 ? s->max_w : what == 1 ? s->max_r : 0;
        if (what == 2) { wchar_t key[80]; const Hist *h; swprintf(key, 80, L"%s:%d", s->host, s->port); h = hist_get(key, 0); now = h ? h->tok_w : 0; }
        if (what == 2) now = ease(8 + MAX_SRV * what + k, now);   /* counts ease; rates are shown as they are */
        server_title(s, nm, 160);
        text_fit(dc, F->tiny, s->online ? PAPER : DIM, x, y, lw - D(8), nm);
        if (what == 2) fmt_short(t, 64, now);
        else if (what == 1 && s->online && s->reading_nolive) { wchar_t b[24]; fmt_short(b, 24, peak); swprintf(t, 64, L"reading %.0fs/%s%s", s->reading_s, s->max_r_est ? L"\x2248" : L"", b); }
        else { wchar_t a[24], b[24]; fmt_short(a, 24, now); fmt_short(b, 24, peak); swprintf(t, 64, L"%s / %s%s", a, what == 1 && s->max_r_est ? L"\x2248" : L"", b); }
        vw = text_w(dc, F->tiny, L"0000.0 / 0000.0") + D(8);
        bw = w - lw - vw;
        fill(dc, x + lw, y + D(4), x + lw + bw, y + D(12), RGB(28, 28, 28));
        fw = (int)(bw * now / top);
        if (fw > 0) fill(dc, x + lw, y + D(4), x + lw + max(fw, D(2)), y + D(12), srv_color(k));
        if (what < 2 && peak > 0) { int px = x + lw + (int)(bw * peak / top); fill(dc, px - 1, y + D(1), px + 1, y + D(15), LIME); }
        text_fit_right(dc, F->tiny, GREY, x + w, y, vw - D(4), t);
        y += D(20);
    }
    return y - y0;
}

/* one card per server: its colour, name, state, model, card, tok/s now and peak, GPU use and VRAM, and its last
   5 minutes of write tok/s; a click opens its dashboard */
static void card(HDC dc, int x, int y, int w, int h, const State *st, int k) {
    const Server *s = &st->srv[k];
    GpuView gv;
    int bits = server_gpu(st, s, &gv), i, pw, old;
    wchar_t t[160], ph[48];
    long long now = (long long)time(NULL);
    COLORREF c = srv_color(k);
    fill(dc, x, y, x + w, y + h, PANEL);
    fill(dc, x, y, x + D(3), y + h, c);
    phase_text(s, ph, 48);
    old = SetTextCharacterExtra(dc, D(1));
    pw = text_w(dc, F->label, ph) + (int)wcslen(ph) * D(1);
    text_at(dc, F->label, phase_color(s), x + w - D(10) - pw, y + D(10), ph);
    SetTextCharacterExtra(dc, old);
    server_title(s, t, 160);
    text_fit(dc, F->bold, s->online ? PAPER : DIM, x + D(12), y + D(8), w - D(34) - pw, t);
    if (bits & RG_NAME) swprintf(t, 160, L"%s:%d   %s", s->host, s->port, gv.name); else swprintf(t, 160, L"%s:%d", s->host, s->port);
    text_fit(dc, F->tiny, GREY, x + D(12), y + D(28), w - D(24), t);
    fmt_short(t, 160, s->write_tps);
    text_at(dc, F->mid, s->write_tps > 0 ? PAPER : GREY, x + D(12), y + D(46), t);
    if (s->online && s->reading_nolive) {   /* no live counter: how long it has been reading, not "0 tok/s" */
        swprintf(t, 160, L"reading prompt, %.0f s", s->reading_s);
        text_fit(dc, F->tiny, CYAN, x + D(12), y + D(70), w / 2 - D(16), t);
    } else {
        if (s->max_w > 0) swprintf(t, 160, L"tok/s   max %.1f", s->max_w); else wcscpy(t, L"tok/s");
        text_fit(dc, F->tiny, GREY, x + D(12), y + D(70), w / 2 - D(16), t);
    }
    if (bits & RG_UTIL) swprintf(t, 160, L"GPU %.0f%%", gv.util); else wcscpy(t, L"GPU --");
    text_fit_right(dc, F->tiny, GREY, x + w - D(10), y + D(50), w / 2 - D(16), t);
    if ((bits & RG_MEM) && gv.total > 0) swprintf(t, 160, L"VRAM %.1f / %.0f G", gv.used / 1024, gv.total / 1024); else wcscpy(t, L"VRAM --");
    text_fit_right(dc, F->tiny, GREY, x + w - D(10), y + D(68), w / 2 - D(16), t);
    {   /* the sparkline: the last 5 minutes from the history */
        wchar_t key[80];
        const Hist *hh;
        Ring r;
        ZeroMemory(&r, sizeof r);
        swprintf(key, 80, L"%s:%d", s->host, s->port);
        hh = hist_get(key, 0);
        for (i = HB - 1; i >= 0 && hh; i--) ring_push(&r, tier_at(&hh->t[0], 1, now, i, 0));
        spark(dc, x + D(12), y + h - D(26), w - D(24), D(18), &r, 0, c);
    }
    add_dhit(x, y, x + w, y + h, H_ROW, k);
}

/* the fleet charts; returns the height used */
static int draw_fleet_charts(HDC mem, int x, int y, int w, const State *st) {
    int y0 = y, k, cols, tw, online = 0, offline = 0, inflight = 0, queued = 0, nk = 0;
    double sw = 0, sr = 0, tw_today = 0, tr_today = 0, tu_today = 0;
    wchar_t t[96], sub[96];
    g_easing = 0;
    for (k = 0; k < st->nsrv; k++) {
        const Server *s = &st->srv[k];
        wchar_t key[80];
        const Hist *h;
        if (s->gone || !s->kindi) continue;
        nk++;
        if (s->online) { online++; inflight += s->slots_busy; queued += (int)(s->q_chat + s->q_bg); }
        else offline++;
        swprintf(key, 80, L"%s:%d", s->host, s->port);
        h = hist_get(key, 0);
        if (h && h->day == today_ymd()) { tw_today += h->tok_w; tr_today += h->tok_r; tu_today += h->tok_u; }
    }
    sw = fleet_now(st, 0);
    sr = fleet_now(st, 1);
    /* hero numbers */
    cols = w / D(150) >= 6 ? 6 : w / D(150) >= 3 ? 3 : 2;   /* 6, 3 or 2 a row: full rows */
    tw = (w - (cols - 1) * D(8)) / cols;
    for (k = 0; k < 6; k++) {
        int cx = x + (k % cols) * (tw + D(8)), cy = y + (k / cols) * D(92);
        switch (k) {
        case 0: fmt_short(t, 96, sw); hero(mem, cx, cy, tw, L"Write tok/s now", t, sw > 0 ? LIME : GREY, L"the whole fleet, last 10 s"); break;
        case 1: {
            int nr = 0, q;
            for (q = 0; q < st->nsrv; q++) nr += !st->srv[q].gone && st->srv[q].online && st->srv[q].reading_nolive;
            if (nr) swprintf(sub, 96, L"last 10 s; +%d reading (\x2248 when done)", nr); else wcscpy(sub, L"prompt tokens, last 10 s");
            fmt_short(t, 96, sr);
            hero(mem, cx, cy, tw, L"Read tok/s now", t, sr > 0 || nr ? CYAN : GREY, sub);
            break;
        }
        case 2: {
            wchar_t a[24];
            fmt_short(t, 96, g_fleet_max_w > sw ? g_fleet_max_w : sw);   /* never below the number now */
            fmt_short(a, 24, g_fleet_max_r > sr ? g_fleet_max_r : sr);
            swprintf(sub, 96, L"read max %s tok/s; held until cleared", a);
            hero(mem, cx, cy, tw, L"Fleet max write tok/s", t, LIME, sub);
            break;
        }
        case 3: swprintf(t, 96, L"%d / %d", online, nk); swprintf(sub, 96, L"%d offline", offline);
            hero(mem, cx, cy, tw, L"Servers online", t, offline ? AMBER : PAPER, sub); break;
        case 4: swprintf(t, 96, L"%d", inflight); swprintf(sub, 96, L"%d queued", queued); hero(mem, cx, cy, tw, L"Requests in flight", t, PAPER, sub); break;
        case 5: {
            wchar_t a[24], b[24];
            fmt_short(t, 96, ease(2, tw_today));
            fmt_short(a, 24, tr_today);
            fmt_short(b, 24, tu_today);
            swprintf(sub, 96, L"written; %s read, %s reused", a, b);   /* reused: from the cache, never counted as read */
            hero(mem, cx, cy, tw, L"Tokens today", t, PAPER, sub);
            break;
        }
        }
    }
    y += ((6 + cols - 1) / cols) * D(92) + D(10);
    /* the two stacked charts and the legend */
    if (w >= D(820)) {
        int cw = (w - D(20)) / 2;
        stacked(mem, x, y, cw, D(180), st, 0, L"Write tok/s by server");
        stacked(mem, x + cw + D(20), y, cw, D(180), st, 1, L"Read tok/s by server");
        y += D(190);
    } else {
        stacked(mem, x, y, w, D(160), st, 0, L"Write tok/s by server");
        y += D(170);
        stacked(mem, x, y, w, D(160), st, 1, L"Read tok/s by server");
        y += D(170);
    }
    {   /* the legend: every server's colour and name (identity never by colour alone) */
        int lx = x;
        for (k = 0; k < st->nsrv; k++) {
            wchar_t nm[160];
            int nw;
            if (st->srv[k].gone || !st->srv[k].kindi || (!st->srv[k].online && !g_show_offline)) continue;
            server_title(&st->srv[k], nm, 160);
            nw = min(text_w(mem, F->tiny, nm), D(180));
            if (lx + D(14) + nw > x + w && lx > x) { lx = x; y += D(18); }
            fill(mem, lx, y + D(4), lx + D(8), y + D(12), srv_color(k));
            text_fit(mem, F->tiny, GREY, lx + D(12), y, nw, nm);
            lx += D(12) + nw + D(18);
        }
        y += D(28);
    }
    /* bars: write and read now against their peaks; tokens written today */
    {
        int cw = w >= D(820) ? (w - D(40)) / 3 : w, h1, h2, h3;
        if (w >= D(820)) {
            h1 = bars(mem, x, y, cw, st, L"Write now / max", 0);
            h2 = bars(mem, x + cw + D(20), y, cw, st, L"Read now / max", 1);
            h3 = bars(mem, x + 2 * (cw + D(20)), y, cw, st, L"Tokens written today", 2);
            y += max(h1, max(h2, h3)) + D(14);
        } else {
            y += bars(mem, x, y, cw, st, L"Write now / max", 0) + D(10);
            y += bars(mem, x, y, cw, st, L"Read now / max", 1) + D(10);
            y += bars(mem, x, y, cw, st, L"Tokens written today", 2) + D(14);
        }
    }
    /* donuts: tokens by server, tokens by model, fleet VRAM used and free */
    {
        double vs[MAX_SRV], vm[MAX_SRV], vv[2] = { 0, 0 };
        COLORREF cs[MAX_SRV], cm[MAX_SRV], cv[2] = { CYAN, RGB(48, 48, 48) };
        wchar_t (*ns)[64] = (wchar_t (*)[64])calloc(MAX_SRV, sizeof *ns), (*nm)[64] = (wchar_t (*)[64])calloc(MAX_SRV, sizeof *nm);
        wchar_t nv[2][64] = { L"used", L"free" };
        int n1 = 0, n2 = 0, cw = w >= D(820) ? (w - D(40)) / 3 : (w >= D(540) ? (w - D(20)) / 2 : w), i, dx = x;
        for (k = 0; k < st->nsrv && ns && nm; k++) {
            const Server *s = &st->srv[k];
            wchar_t key[80], md[64];
            const Hist *h;
            GpuView gv;
            int bits;
            if (s->gone || !s->kindi || (!s->online && !g_show_offline)) continue;   /* offline: only with SHOW OFFLINE */
            swprintf(key, 80, L"%s:%d", s->host, s->port);
            h = hist_get(key, 0);
            server_title(s, ns[n1], 64);
            vs[n1] = h ? h->tok_w : 0;
            cs[n1++] = srv_color(k);
            utf8_to_w(s->model[0] ? s->model : "unknown", md, 64);
            for (i = 0; i < n2 && wcscmp(nm[i], md); i++) {}
            if (i == n2) { wcscpy(nm[n2], md); vm[n2] = 0; cm[n2] = srv_color(k); n2++; }   /* a model: the colour of its first server */
            vm[i] += h ? h->tok_w : 0;
            bits = server_gpu(st, s, &gv);
            if (s->online && (bits & RG_MEM) && gv.total > 0) { vv[0] += gv.used; vv[1] += gv.total - gv.used; }
        }
        if (ns && nm) {
            donut(mem, dx, y, cw, L"Tokens today by server", vs, cs, ns, n1, L"no tokens yet today");
            dx += cw + D(20);
            if (dx + cw > x + w) { dx = x; y += D(130); }
            donut(mem, dx, y, cw, L"Tokens today by model", vm, cm, nm, n2, L"no tokens yet today");
            dx += cw + D(20);
            if (dx + cw > x + w) { dx = x; y += D(130); }
            swprintf(nv[0], 64, L"used %.0f GiB", vv[0] / 1024);
            swprintf(nv[1], 64, L"free %.0f GiB", vv[1] / 1024);
            donut(mem, dx, y, cw, L"Fleet VRAM", vv, cv, nv, 2, L"no server reports its card memory");
            y += D(130);
        }
        free(ns);
        free(nm);
    }
    /* a ring per server: its card's utilisation */
    {
        int rx = x, rw = D(96), any = 0;
        wchar_t none[400] = L"";
        label_at(mem, x, y, GREY, L"GPU utilisation by server");
        y += D(24);
        for (k = 0; k < st->nsrv; k++) {   /* no server reports it: say so once, not a row of empty rings */
            GpuView gv;
            const Server *s = &st->srv[k];
            if (!s->gone && s->kindi && s->online && (server_gpu(st, s, &gv) & RG_UTIL)) any = 1;
        }
        if (!any) {
            text_fit(mem, F->tiny, DIM, x, y, w, L"Not reported: no online server sends its GPU use (Kindi 1.0 servers do; this PC's cards show at the left).");
            y += D(30);
        }
        for (k = 0; k < st->nsrv && any; k++) {
            const Server *s = &st->srv[k];
            GpuView gv;
            int bits;
            wchar_t nm[160], a[16];
            if (s->gone || !s->kindi || (!s->online && !g_show_offline)) continue;   /* offline: only with SHOW OFFLINE */
            bits = server_gpu(st, s, &gv);
            if (!(bits & RG_UTIL) || !s->online) {   /* no ring: named in the line under the rings */
                wchar_t one[80];
                server_title(s, one, 80);
                if (wcslen(none) + wcslen(one) < 380) { if (none[0]) wcscat(none, L", "); wcscat(none, one); }
                continue;
            }
            if (rx + rw > x + w) { rx = x; y += D(104); }
            ring(mem, rx + rw / 2, y + D(34), D(32), D(24), (bits & RG_UTIL) && s->online ? gv.util : 0, srv_color(k));
            if ((bits & RG_UTIL) && s->online) swprintf(a, 16, L"%.0f", gv.util); else wcscpy(a, L"--");
            text_at(mem, F->bold, (bits & RG_UTIL) && s->online ? PAPER : GREY, rx + rw / 2 - text_w(mem, F->bold, a) / 2, y + D(26), a);
            server_title(s, nm, 160);
            {
                int nw = min(text_w(mem, F->tiny, nm), rw - D(6));
                text_fit(mem, F->tiny, GREY, rx + rw / 2 - nw / 2, y + D(72), rw - D(6), nm);
            }
            rx += rw + D(8);
        }
        if (any) y += D(100);
        if (any && none[0]) {
            wchar_t line[480];
            swprintf(line, 480, L"Not reported (older than Kindi 1.0, or a CPU server): %s", none);
            text_fit(mem, F->tiny, DIM, x, y, w, line);
            y += D(26);
        }
    }
    /* small multiples: a card per server */
    {
        int ccols = max(1, min(4, w / D(260))), cw = (w - (ccols - 1) * D(10)) / ccols, ch = D(124), i = 0;
        label_at(mem, x, y, GREY, L"Servers");
        y += D(22);
        for (k = 0; k < st->nsrv; k++) {
            if (st->srv[k].gone || !st->srv[k].kindi) continue;
            card(mem, x + (i % ccols) * (cw + D(10)), y + (i / ccols) * (ch + D(10)), cw, ch, st, k);
            i++;
        }
        y += ((i + ccols - 1) / ccols) * (ch + D(10));
    }
    return y - y0;
}

/* the fleet view: its header (CHARTS / TABLE, the time range, the peaks, the scan), then the charts or the table */
static int draw_fleet(HDC mem, int x, int y, int w, const State *st);
static int draw_fleet_view(HDC mem, int x, int y, int w, const State *st) {
    int y0 = y, bx, k;
    static const wchar_t *rn[3] = { L"5 MIN", L"1 H", L"24 H" };
    text_at(mem, F->light, PAPER, x, y, L"Fleet");
    y += D(32);
    text_fit(mem, F->tiny, GREY, x, y, w, g_fleet_table ? L"Every server the monitor lists. Click a column to sort it, a row to open it; right-click a row to clear its peaks."
                                                        : L"The whole fleet now, and over time. Click a server card to open it; right-click it to clear its peaks.");
    y += D(22);
    dbutton(mem, x, y, D(90), D(26), L"CHARTS", g_fleet_table, H_FLEET_MODE, 0);
    if (!g_fleet_table) fill(mem, x, y + D(24), x + D(90), y + D(26), LIME);
    dbutton(mem, x + D(94), y, D(90), D(26), L"TABLE", !g_fleet_table, H_FLEET_MODE, 1);
    if (g_fleet_table) fill(mem, x + D(94), y + D(24), x + D(184), y + D(26), LIME);
    bx = x + D(204);
    if (!g_fleet_table)
        for (k = 0; k < 3; k++) {
            dbutton(mem, bx, y, D(64), D(26), rn[k], g_range != k, H_RANGE, k);
            if (g_range == k) fill(mem, bx, y + D(24), bx + D(64), y + D(26), CYAN);
            bx += D(68);
        }
    if (!g_fleet_table) {
        bx += D(12);
        check_box(mem, bx, y + D(5), g_show_offline, 1);
        k = label_at(mem, bx + D(22), y + D(7), GREY, L"Offline");
        add_dhit(bx - D(2), y, bx + D(22) + k + D(4), y + D(26), H_OFFLINE, 0);
        bx += D(22) + k + D(8);
    }
    if (bx + D(20) + D(150) + D(8) + D(170) <= x + w) {
        dbutton(mem, x + w - D(170) - D(8) - D(150), y, D(150), D(26), L"CLEAR ALL PEAKS", 1, H_CLEAR_ALL, 0);
        dbutton(mem, x + w - D(170), y, D(170), D(26), L"FIND ON NETWORK", 1, H_FIND, 0);
        y += D(40);
    } else {
        y += D(34);
        dbutton(mem, x, y, D(150), D(26), L"CLEAR ALL PEAKS", 1, H_CLEAR_ALL, 0);
        dbutton(mem, x + D(158), y, D(170), D(26), L"FIND ON NETWORK", 1, H_FIND, 0);
        y += D(40);
    }
    y += g_fleet_table ? draw_fleet(mem, x, y, w, st) : draw_fleet_charts(mem, x, y, w, st);
    return y - y0;
}

/* the controls under a server: buttons flow left to right and wrap; REMOVE keeps to the right edge; the note goes
   where there is room for all of it (after the buttons, else on its own line) */
static int controls_row(HDC mem, int x, int y, int w, const State *st, const Server *s, int sel) {
    int can = s->kindi && s->kind != K_LAN && s->kind != K_UNKNOWN && !st->busy_control;
    struct { const wchar_t *t; int w, on, what; } b[5] = {
        { L"START", 96, can && !s->online, H_START }, { L"STOP", 96, can && s->online, H_STOP },
        { L"RESTART", 96, can && s->online, H_RESTART }, { L"MODEL \x25BE", 120, can, H_MODEL }, { L"LOGS", 80, can, H_LOGS } };
    const wchar_t *note = NULL;
    COLORREF nc = DIM;
    int bx = x, by = y, k, remove = s->source == SRC_MANUAL, rw = remove ? D(96) : 0, right = x + w - (remove ? rw + D(16) : 0);
    int nw;
    if (!s->kindi) note = s->online ? L"not Kindi: no controls" : L"no controls until it answers as Kindi";
    else if (s->kind == K_LAN) note = L"LAN server: telemetry only";
    else if (st->busy_control) { note = L"working..."; nc = LIME; }
    for (k = 0; k < 5; k++) {
        int bw = D(b[k].w);
        if (bx > x && bx + bw > (by == y ? right : x + w)) { bx = x; by += D(38); }
        dbutton(mem, bx, by, bw, D(30), b[k].t, b[k].on, b[k].what, sel);
        bx += bw + D(8);
    }
    if (remove) {
        if (by == y) dbutton(mem, x + w - rw, y, rw, D(30), L"REMOVE", 1, H_REMOVE, sel);
        else { /* the buttons wrapped: REMOVE ends the last line, or starts its own */
            if (bx + rw > x + w) { bx = x; by += D(38); }
            dbutton(mem, x + w - rw, by, rw, D(30), L"REMOVE", 1, H_REMOVE, sel);
            right = x + w - rw - D(16);
        }
    }
    if (note) {
        nw = text_w(mem, F->tiny, note);
        if (bx + D(8) + nw <= (by == y ? right : (remove ? x + w - rw - D(16) : x + w))) text_at(mem, F->tiny, nc, bx + D(8), by + D(8), note);
        else { by += D(38); text_fit(mem, F->tiny, nc, x, by, w, note); by -= D(14); }
    }
    return by + D(42) - y;
}

/* ---- the network scan's results (drawn by draw_scan in the dashboard; the scan itself is further down).
   One Found per address that answered as Kindi; addresses of one server (its id in /health "instance", or, for a
   server older than 1.0, its card and start time or its fingerprint) form one Group, shown as one row. Groups are
   remembered in monitor.ini [found] and checked again (GET /health) when the panel opens. */
#define SCAN_SOCKETS 128
#define SCAN_HOSTS 4096
#define SCAN_PORTS 256
#define MAX_FOUND 160
#define MAX_GROUP 64
#define MAX_MEMBER 16
#define MAX_NET 24
enum { ROLE_ALIAS, ROLE_DIRECT, ROLE_RELAY };
enum { GS_REMEMBERED, GS_CHECKING, GS_ONLINE, GS_OFFLINE, GS_CHANGED };
enum { NK_LAN, NK_VIRTUAL, NK_TAILSCALE, NK_OVERLAY, NK_USER };
typedef struct {
    wchar_t host[64], name[96], net[48];   /* net: the label of the network it was found on */
    int port, tailscale, role, group;
    char model[64], version[32], uuid[48], sig[256], inst[40], ihost[64];
    double uptime;               /* when it started (now - uptime_s, in s), or -1 */
} Found;
typedef struct {
    int member[MAX_MEMBER], n, pref, checked, added, listed, likely, expanded;
    int state, seen_scan;        /* GS_*; found by the scan that runs now */
    long long seen;              /* when it last answered (time(NULL)) */
    wchar_t key[96];             /* its key in [found]: its first address */
    wchar_t added_as[96];        /* "listed as host:port" when the monitor lists it at another address */
    wchar_t note[96];            /* CHANGED: "restarted", "now <model>" */
} Group;
typedef struct {
    wchar_t key[64], label[48], spec[200];   /* spec: CIDR, a.b.c.d-e ranges or names; "peers" for Tailscale */
    int kind, on, present, peers;            /* present: an adapter has it now (user networks: always) */
} Net;
static Found g_found[MAX_FOUND];
static int g_nfound;
static Group g_group[MAX_GROUP];
static int g_ngroup;
static Net g_net[MAX_NET];
static int g_nnet;
static volatile LONG g_scan_running, g_scan_stop, g_scan_done, g_validating;
static wchar_t g_scan_status[240];
static CRITICAL_SECTION g_flock;
static int g_view_scan;                       /* the dashboard shows the scan panel */
static int g_scan_loaded;                     /* networks, settings and remembered servers read from monitor.ini */
static int g_scan_every_h;                    /* scheduled scan: every N hours, 0 = off */
static long long g_scan_last;                 /* when the last full scan ended (time(NULL)), 0 = never */
static int g_rename = -1;                     /* the network whose label is being edited */
enum { ED_PORTS, ED_RENAME, ED_NLABEL, ED_NSPEC, ED_N };
static wchar_t g_ed_text[ED_N][200];          /* the fields' text (pictures draw it; the live window has edits) */
static HWND g_ed[ED_N];                       /* the text fields: child windows of the dashboard */
static RECT g_ed_rect[ED_N];                  /* where the last paint put them; empty: hidden */
static const wchar_t *g_ed_hint[ED_N];        /* the grey hint of an empty field (the edit's cue banner) */
static HBRUSH g_ed_brush;
static int draw_scan(HDC mem, int x, int y, int w, const State *st);
static void scan_settings_load(void);
static void scan_start(void);

static int g_view_fleet = -1;         /* the dashboard shows the fleet table (-1: not chosen yet: the fleet once there are two servers) */
static int g_left_scroll, g_main_scroll, g_left_w;   /* the two columns scroll (mouse wheel) when they do not fit */
static int g_left_content, g_main_content;           /* their content heights at the last paint */

static void draw_dash(HDC mem, int W, int H, const State *st) {
    int pad, left_w, x, y, i, sel, top, strip;
    wchar_t t[200], t2[64];
    const Server *s = NULL;
    F = &g_fd;
    g_sdpi = g_dash_dpi;
    g_ndhits = 0;
    g_nbox = 0;
    g_clip_top = 0;
    g_clip_bottom = 1 << 30;
    for (i = 0; i < ED_N; i++) SetRectEmpty(&g_ed_rect[i]);
    pad = D(18);
    fill(mem, 0, 0, W, H, INK);
    SetBkMode(mem, TRANSPARENT);
    area_begin(0, 0, 0, W, D(52));
    SetTextCharacterExtra(mem, D(3));
    i = text_at(mem, F->light, PAPER, pad, D(14), L"KINDI");
    i = pad + i + D(26) + text_at(mem, F->mid, LIME, pad + i + D(26), D(20), L"MONITOR");
    SetTextCharacterExtra(mem, 0);
    swprintf(t, 200, L"%s   monitor %.1f MB, %.2f%% of a core", st->host.name, st->self_mb, st->self_cpu);
    text_fit_right(mem, F->tiny, DIM, W - pad, D(22), W - pad - i - D(24), t);
    top = D(52);
    hline(mem, 0, W, top, EDGE);
    strip = H - D(48);   /* the host strip at the bottom */
    /* the left column: the fleet, the servers, then this PC's cards; it scrolls when it does not fit */
    left_w = D(250);
    g_left_w = left_w;
    fill(mem, 0, top + 1, left_w, H, PANEL);
    fill(mem, left_w, top + 1, left_w + 1, H, EDGE);
    sel = g_selected < st->nsrv ? g_selected : 0;
    if (g_view_fleet < 0) {
        int n = 0;
        for (i = 0; i < st->nsrv; i++) n += !st->srv[i].gone;
        if (n > 1) g_view_fleet = 1;
    }
    x = D(14);
    area_begin(1, 0, top + 1, left_w, H);
    {
        HRGN rg = CreateRectRgn(0, top + 1, left_w, H);
        int max_scroll;
        SelectClipRgn(mem, rg);
        g_clip_top = top + 1;
        g_clip_bottom = H;
        y = top + D(12) - g_left_scroll;
        label_at(mem, x, y, GREY, L"Servers");
        dbutton(mem, left_w - D(70) - D(68), y - D(4), D(60), D(20), L"FIND", 1, H_FIND, 0);
        dbutton(mem, left_w - D(70), y - D(4), D(58), D(20), L"+ ADD", 1, H_ADD, 0);
        y += D(22);
        {   /* the fleet row */
            int nk = 0, on = 0;
            double sw = 0;
            for (i = 0; i < st->nsrv; i++) if (!st->srv[i].gone && st->srv[i].kindi) { nk++; if (st->srv[i].online) { on++; sw += st->srv[i].write_tps; } }
            if (g_view_fleet > 0 && !g_wsl_view && !g_view_scan) fill(mem, 0, y - D(2), left_w, y + D(38), EDGE);
            text_at(mem, F->body, PAPER, x + D(16), y, L"Fleet");
            swprintf(t, 200, L"%d of %d online, %.1f tok/s now", on, nk, sw);
            text_fit(mem, F->tiny, GREY, x + D(16), y + D(18), left_w - x - D(28), t);
            add_dhit(0, y - D(2), left_w, y + D(38), H_FLEET, 0);
            y += D(42);
        }
        for (i = 0; i < st->nsrv; i++) {
            const Server *v = &st->srv[i];
            COLORREF col = v->kindi && v->online ? PAPER : DIM;
            int tagw = 0;
            if (v->gone) continue;
            if (i == sel && g_view_fleet <= 0 && !g_wsl_view && !g_view_scan) fill(mem, 0, y - D(2), left_w, y + D(38), EDGE);
            dot(mem, x + D(4), y + D(9), D(4), v->kindi ? phase_color(v) : DIM);
            if (v->online && !v->kindi) {
                int old = SetTextCharacterExtra(mem, D(1));
                tagw = text_w(mem, F->label, L"NOT KINDI") + D(9);
                text_right(mem, F->label, DIM, left_w - D(10), y + D(3), L"NOT KINDI");
                SetTextCharacterExtra(mem, old);
            }
            server_title(v, t, 200);
            text_fit(mem, F->body, col, x + D(16), y, left_w - x - D(26) - tagw - (tagw ? D(8) : 0), t);
            if (v->kind == K_LAN) swprintf(t, 200, L"%s:%d  LAN%s%s", v->host, v->port, v->name[0] ? L"  " : L"", v->name);
            else swprintf(t, 200, L":%d  %s%s%s", v->port, KIND_NAME[v->kind], v->name[0] ? L"  " : L"", v->name);
            text_fit(mem, F->tiny, GREY, x + D(16), y + D(18), left_w - x - D(26), t);
            add_dhit(0, y - D(2), left_w, y + D(38), H_SERVER, i);
            y += D(42);
        }
        y += D(8);
        label_at(mem, x, y, GREY, L"This PC's cards");
        y += D(20);
        if (!st->nvml) { text_fit(mem, F->tiny, DIM, x, y, left_w - x - D(12), L"No NVIDIA driver (NVML)"); y += D(20); }
        for (i = 0; i < st->ncard; i++) {
            const Card *c = &st->card[i];
            wchar_t nm[64];
            int pw;
            utf8_to_w(strncmp(c->name, "NVIDIA ", 7) ? c->name : c->name + 7, nm, 64);
            swprintf(t, 200, L"%.0f%%", c->util);
            pw = text_w(mem, F->bold, t);
            text_right(mem, F->bold, LIME, left_w - D(12), y, t);
            swprintf(t, 200, L"GPU %d  %s", i, nm);
            text_fit(mem, F->bold, PAPER, x, y, left_w - x - D(12) - pw - D(8), t);
            spark(mem, x, y + D(20), left_w - x - D(12), D(22), &c->util_h, 100, LIME);
            swprintf(t, 200, L"%.1f/%.0f GiB  %.0f\u00B0C  %.0f/%.0f W", c->used_mib / 1024, c->total_mib / 1024, c->temp, c->power_w, c->limit_w);
            text_fit(mem, F->tiny, GREY, x, y + D(46), left_w - x - D(12), t);
            swprintf(t, 200, L"SM %.0f  MEM %.0f MHz  PCIe %d x%d (max %d x%d)", c->sm_mhz, c->mem_mhz, c->gen, c->width, c->max_gen, c->max_width);
            text_fit(mem, F->tiny, GREY, x, y + D(62), left_w - x - D(12), t);
            utf8_to_w(c->pci, nm, 64);
            swprintf(t, 200, L"bus %s  fan %.0f%%%s", nm, c->fan, c->throttle & 0x6C ? L"  throttled" : L"");
            text_fit(mem, F->tiny, c->throttle & 0x6C ? AMBER : DIM, x, y + D(78), left_w - x - D(12), t);
            y += D(102);
        }
        g_left_content = y + g_left_scroll - top;
        max_scroll = g_left_content - (H - top);
        if (max_scroll < 0) max_scroll = 0;
        if (g_left_scroll > max_scroll) g_left_scroll = max_scroll;
        SelectClipRgn(mem, NULL);
        DeleteObject(rg);
    }
    /* the main area: the fleet, the WSL panel or the selected server; it scrolls above the host strip */
    x = left_w + pad;
    area_begin(2, left_w + 1, top + 1, W, strip - D(8));
    {
        int w = W - x - pad, ytop;
        HRGN rg = CreateRectRgn(left_w + 1, top + 1, W, strip - D(8));
        SelectClipRgn(mem, rg);
        g_clip_top = top + 1;
        g_clip_bottom = strip - D(8);
        y = ytop = top + D(14) - g_main_scroll;
        if (st->nsrv) s = &st->srv[sel];
        if (s && s->gone) s = NULL;
        if (g_wsl_view) {
            draw_wsl_panel(mem, x, y, w, H, st);
        } else if (g_view_scan) {
            y += draw_scan(mem, x, y, w, st);
        } else if (g_view_fleet > 0 && st->nsrv) {
            y += draw_fleet_view(mem, x, y, w, st);
        } else if (!s) {   /* no server: the machine itself, as Fluid shows it */
            int cy = y + D(46), gw = (w - D(16)) / 2, k, tx = x + D(320);
            wchar_t a[16];
            ring(mem, x + D(46), cy, D(42), D(32), st->host.cpu, CYAN);
            ring(mem, x + D(146), cy, D(42), D(32), st->host.ram_pct, CYAN);
            ring(mem, x + D(246), cy, D(42), D(32), st->host.commit_pct, st->host.commit_pct >= 90 ? RED : CYAN);
            swprintf(a, 16, L"%.0f", st->host.cpu); text_at(mem, F->mid, PAPER, x + D(46) - text_w(mem, F->mid, a) / 2, cy - D(10), a);
            swprintf(a, 16, L"%.0f", st->host.ram_pct); text_at(mem, F->mid, PAPER, x + D(146) - text_w(mem, F->mid, a) / 2, cy - D(10), a);
            swprintf(a, 16, L"%.0f", st->host.commit_pct); text_at(mem, F->mid, PAPER, x + D(246) - text_w(mem, F->mid, a) / 2, cy - D(10), a);
            label_at(mem, x + D(46) - D(22), cy + D(48), GREY, L"CPU");
            label_at(mem, x + D(146) - D(22), cy + D(48), GREY, L"RAM");
            label_at(mem, x + D(246) - D(36), cy + D(48), GREY, L"COMMIT");
            if (w - D(320) < D(260)) { tx = x; y += D(130); }   /* narrow: the words go under the rings */
            text_fit(mem, F->body, GREY, tx, y + D(10), x + w - tx, L"No Kindi server is running or added.");
            text_fit(mem, F->tiny, GREY, tx, y + D(34), x + w - tx, L"Servers on this PC are found from ~/.kindi/plan.json, the installer");
            text_fit(mem, F->tiny, GREY, tx, y + D(50), x + w - tx, L"state and the usual Kindi ports. FIND scans the LAN and Tailscale; + ADD adds a URL.");
            y += tx == x ? D(76) : D(130);
            for (k = 0; k < st->ncard; k++) {
                const Card *c = &st->card[k];
                wchar_t nm[64], name[96];
                utf8_to_w(strncmp(c->name, "NVIDIA ", 7) ? c->name : c->name + 7, nm, 64);
                swprintf(name, 96, L"GPU %d %s utilization", k, nm);
                swprintf(t, 200, L"%.0f%%   %.1f / %.0f GiB", c->util, c->used_mib / 1024, c->total_mib / 1024);
                graph_box(mem, x, y, gw, D(80), name, &c->util_h, 100, LIME, t);
                swprintf(name, 96, L"GPU %d power", k);
                swprintf(t, 200, L"%.0f W   %.0f\u00B0C", c->power_w, c->temp);
                graph_box(mem, x + gw + D(16), y, gw, D(80), name, &c->power_h, c->limit_w > 0 ? c->limit_w : 0, AMBER, t);
                y += D(96);
            }
            graph_box(mem, x, y, w, D(70), L"Host CPU", &st->host.cpu_h, 100, CYAN, L"");
            y += D(86);
            dbutton(mem, x, y, min(w, D(240)), D(30), L"DEEPSEEK-V4.1-FLASH (WSL)", 1, H_WSL_OPEN, 0);
            y += D(40);
        } else {
            GpuView g;
            int bits = server_gpu(st, s, &g), gw, gh, cy, pw, remote = s->card < 0;
            wchar_t a[32], b[32], d[32];
            phase_text(s, t2, 64);
            pw = text_w(mem, F->label, t2) + (int)wcslen(t2) * D(1);
            label_at(mem, x + w - pw, y + D(8), phase_color(s), t2);
            server_title(s, t, 200);
            text_fit(mem, F->light, PAPER, x, y, w - pw - D(16), t);
            y += D(32);
            {
                wchar_t v[40], m[48];
                utf8_to_w(s->version, v, 40);
                utf8_to_w(s->commit, m, 48);
                swprintf(t, 200, L"%s:%d   %s%s   found by %s", s->host, s->port, s->kindi ? L"Kindi " : L"",
                         s->kindi ? (v[0] ? v : L"(the DeepSeek server reports no version)") : s->online ? L"not Kindi" : L"not known yet",
                         SRC_NAME[s->source]);
                if (s->commit[0]) { wcscat(t, L"   commit "); wcscat(t, m); }
                if (s->err[0]) { wchar_t e[96]; utf8_to_w(s->err, e, 96); wcscat(t, L"   "); wcsncat(t, e, 200 - wcslen(t) - 1); }
            }
            text_fit(mem, F->tiny, GREY, x, y, w, t);
            y += D(26);
            if (!s->online) {
                wchar_t e[96];
                utf8_to_w(s->err[0] ? s->err : "no answer", e, 96);
                if (s->unit_state[0]) {   /* a Kindi service in WSL: say what systemd says */
                    wchar_t us[24];
                    utf8_to_w(s->unit_state, us, 24);
                    swprintf(t, 200, L"The service %s in '%s' is %s; /health gives %s.", s->name, s->distro, us, e);
                    text_fit(mem, F->body, GREY, x, y, w, t);
                    text_fit(mem, F->body, GREY, x, y + D(20), w, !strcmp(s->unit_state, "active") || !strcmp(s->unit_state, "activating")
                                ? L"It is starting: the DeepSeek server reads its model into memory first (minutes from an SSD)."
                                : L"START starts it; LOGS shows its journal.");
                } else {
                    swprintf(t, 200, L"Unreachable: /health gives %s. The monitor asks again every 5 seconds.", e);
                    text_fit(mem, F->body, GREY, x, y, w, t);
                    text_fit(mem, F->body, GREY, x, y + D(20), w, s->kindi ? L"It is a Kindi server; its values come back when it answers."
                                                                          : L"It has not answered yet, so the monitor does not know whether it is Kindi.");
                }
                y += D(56);
                goto controls;
            }
            if (!s->kindi && s->online) {
                text_fit(mem, F->body, GREY, x, y, w, L"This server answers /health, but it is not Kindi: its /health has no \"kindi\" version, and");
                text_fit(mem, F->body, GREY, x, y + D(20), w, L"/v1/models does not say owned_by \"kindi\". The monitor shows no telemetry and no controls for it.");
                y += D(56);
                goto action_log;
            }
            /* rings: card utilization, card memory, and host RAM (this PC) or card power (a server elsewhere) */
            cy = y + D(46);
            ring(mem, x + D(46), cy, D(42), D(32), bits & RG_UTIL ? g.util : 0, LIME);
            ring(mem, x + D(146), cy, D(42), D(32), (bits & RG_MEM) && g.total > 0 ? 100.0 * g.used / g.total : 0, LIME);
            if (s->kind == K_LAN) ring(mem, x + D(246), cy, D(42), D(32), (bits & RG_POWER) && (bits & RG_LIMIT) && g.limit > 0 ? 100.0 * g.power / g.limit : 0, AMBER);
            else ring(mem, x + D(246), cy, D(42), D(32), st->host.ram_pct, CYAN);
            if (bits & RG_UTIL) swprintf(a, 32, L"%.0f", g.util); else wcscpy(a, L"--");
            if ((bits & RG_MEM) && g.total > 0) swprintf(b, 32, L"%.0f", 100.0 * g.used / g.total); else wcscpy(b, L"--");
            if (s->kind != K_LAN) swprintf(d, 32, L"%.0f", st->host.ram_pct);
            else if (bits & RG_POWER) swprintf(d, 32, L"%.0f", g.power);
            else wcscpy(d, L"--");
            text_at(mem, F->mid, bits & RG_UTIL ? PAPER : GREY, x + D(46) - text_w(mem, F->mid, a) / 2, cy - D(10), a);
            text_at(mem, F->mid, bits & RG_MEM ? PAPER : GREY, x + D(146) - text_w(mem, F->mid, b) / 2, cy - D(10), b);
            text_at(mem, F->mid, d[0] != L'-' ? PAPER : GREY, x + D(246) - text_w(mem, F->mid, d) / 2, cy - D(10), d);
            label_at(mem, x + D(46) - D(24), cy + D(48), GREY, L"GPU");
            label_at(mem, x + D(146) - D(26), cy + D(48), GREY, L"VRAM");
            if (s->kind == K_LAN) label_at(mem, x + D(246) - D(22), cy + D(48), GREY, L"WATT");
            else label_at(mem, x + D(246) - D(22), cy + D(48), GREY, L"RAM");
            {   /* the speeds now and their MAX: right of the rings, or under them in a narrow window */
                int sx = x + D(320), sy = y, rx;
                if (w < D(320) + D(330)) { sx = x; sy = y + D(118); }
                rx = sx + max(D(160), text_w(mem, F->big, L"000.0") + D(24));
                swprintf(t, 200, L"%.1f", s->write_tps);
                text_at(mem, F->big, s->write_tps > 0 ? PAPER : GREY, sx, sy + D(4), t);
                label_at(mem, sx, sy + D(52), GREY, L"write tok/s now");
                if (s->online && s->reading_nolive) {   /* the server has no live prompt counter */
                    swprintf(t, 200, L"%.0f s", s->reading_s);
                    text_at(mem, F->big, CYAN, rx, sy + D(4), t);
                    label_at(mem, rx, sy + D(52), GREY, L"reading prompt");
                } else {
                    swprintf(t, 200, L"%.0f", s->read_tps);
                    text_at(mem, F->big, s->read_tps > 0 ? PAPER : GREY, rx, sy + D(4), t);
                    label_at(mem, rx, sy + D(52), GREY, L"read tok/s now");
                }
                if (s->max_w > 0) swprintf(t, 200, L"MAX %.1f", s->max_w); else wcscpy(t, L"MAX --");
                text_at(mem, F->bold, LIME, sx, sy + D(70), t);
                if (s->max_r > 0) swprintf(t, 200, s->max_r_est ? L"MAX \x2248%.0f" : L"MAX %.0f", s->max_r); else wcscpy(t, L"MAX --");
                text_at(mem, F->bold, CYAN, rx, sy + D(70), t);
                add_dhit(sx, sy, x + w, sy + D(90), H_PEAKS, sel);
                if (s->last_wtps > 0 || s->last_ptps > 0) {
                    swprintf(t, 200, L"last request: write %.1f tok/s, read %.0f tok/s", s->last_wtps, s->last_ptps);
                    text_fit(mem, F->tiny, GREY, sx, sy + D(92), x + w - sx, t);
                }
                y = sy == y ? y + D(118) : sy + D(114);
            }
            /* graphs: write, read; card utilization, power (this PC's NVML, or what the server reports) */
            gw = (w - D(16)) / 2;
            gh = D(86);
            swprintf(t, 200, L"%.1f", s->write_tps);
            graph_box(mem, x, y, gw, gh, L"Write tok/s", &s->wtps, 0, LIME, t);
            swprintf(t, 200, L"%.0f", s->read_tps);
            graph_box(mem, x + gw + D(16), y, gw, gh, L"Read tok/s (prompt)", &s->rtps, 0, CYAN, t);
            y += gh + D(14);
            if ((bits & RG_UTIL) || (bits & RG_POWER)) {
                swprintf(a, 32, L"GPU utilization%s", remote ? L" (server)" : L"");
                if (bits & RG_UTIL) { swprintf(t, 200, L"%.0f%%", g.util); graph_box(mem, x, y, gw, gh, a, g.util_h, 100, LIME, t); }
                if (bits & RG_POWER) {
                    if (bits & RG_TEMP) swprintf(t, 200, L"%.0f W  %.0f\u00B0C", g.power, g.temp); else swprintf(t, 200, L"%.0f W", g.power);
                    graph_box(mem, x + gw + D(16), y, gw, gh, L"Power", g.power_h, bits & RG_LIMIT ? g.limit : 0, AMBER, t);
                }
                y += gh + D(16);
            } else {
                text_fit(mem, F->tiny, DIM, x, y + D(4), w, s->kind == K_LAN
                             ? (s->has_gpu ? L"Card: the server reports its GPU memory only (it is older than Kindi 1.0, or its card has no NVML/amdgpu telemetry)."
                                           : L"Card: this server reports no GPU fields in /health (a CPU server, or older than Kindi 1.0).")
                             : L"Card: the server does not say which card it uses (gpu_pci in /health).");
                y += D(30);
            }
            /* details: two columns; each column adds its rows one under the other, so no two rows share a line */
            {
                int cw = (w - D(24)) / 2, x2 = x + cw + D(24), ya, yb, rh = D(17);
                wchar_t m[64];
                label_at(mem, x, y, GREY, L"Request");
                label_at(mem, x2, y, GREY, L"Server");
                ya = yb = y + D(20);
                fmt_int(a, 32, s->read); fmt_int(b, 32, s->to_read);
                swprintf(t, 200, L"%s / %s", a, b);
                kv(mem, x, ya, cw, L"prompt read", t); ya += rh;
                fmt_int(a, 32, s->reused);
                kv(mem, x, ya, cw, L"reused from the cache", a); ya += rh;
                fmt_int(a, 32, s->generated);
                kv(mem, x, ya, cw, L"tokens written", a); ya += rh;
                swprintf(t, 200, L"%.0f s", s->elapsed);
                kv(mem, x, ya, cw, L"elapsed", t); ya += rh;
                swprintf(t, 200, L"%.0f chat, %.0f background, %.0f yields", s->q_chat, s->q_bg, s->yields);
                kv(mem, x, ya, cw, L"queue", t); ya += rh;
                if (s->draft_on) {
                    utf8_to_w(s->draft_method[0] ? s->draft_method : (s->dspark ? "dspark" : "on"), m, 64);
                    if (s->accept >= 0) swprintf(t, 200, L"%s, %.0f%% accepted", m, s->accept * 100);
                    else swprintf(t, 200, L"%s", m);
                } else wcscpy(t, L"off");
                kv(mem, x, ya, cw, L"drafting", t); ya += rh;
                if (s->kind == K_NATIVE && s->pid) {
                    swprintf(t, 200, L"PID %lu, %.0f MB, %.0f%% CPU", s->pid, s->proc_mb, s->proc_cpu);
                    kv(mem, x, ya, cw, L"process", t); ya += rh;
                }
                if (s->models_401) { kv(mem, x, ya, cw, L"/v1/models", L"needs an API key"); ya += rh; }
                fmt_int(a, 32, s->ctx);
                kv(mem, x2, yb, cw, L"context", a); yb += rh;
                utf8_to_w(s->head, m, 64);
                kv(mem, x2, yb, cw, L"output head", s->has_head ? m : L"not reported"); yb += rh;
                utf8_to_w(s->device, m, 64);
                kv(mem, x2, yb, cw, L"device", s->has_device ? m : L"not reported"); yb += rh;
                swprintf(t, 200, L"%.0f h %02.0f min", floor(s->uptime / 3600), fmod(floor(s->uptime / 60), 60));
                kv(mem, x2, yb, cw, L"uptime", s->has_uptime ? t : L"not reported"); yb += rh;
                fmt_int(a, 32, s->requests);
                fmt_int(b, 32, s->completion_total);
                swprintf(t, 200, L"%s requests, %s tokens written", a, b);
                kv(mem, x2, yb, cw, L"since start", s->has_stats ? t : L"not reported"); yb += rh;
                fmt_int(a, 32, s->cached_total);
                fmt_int(b, 32, s->prompt_total);
                swprintf(t, 200, L"%s of %s prompt tokens", a, b);
                kv(mem, x2, yb, cw, L"from the cache", s->has_stats ? t : L"not reported"); yb += rh;
                if (bits & RG_NAME) {
                    swprintf(t, 200, L"%s%s", g.name, remote ? L" (reported)" : L" (this PC)");
                    kv(mem, x2, yb, cw, L"card", t); yb += rh;
                }
                if ((bits & RG_MEM) && g.total > 0) {
                    swprintf(t, 200, L"%.0f / %.0f MiB", g.used, g.total);
                    kv(mem, x2, yb, cw, L"GPU memory", t); yb += rh;
                }
                if (remote && (bits & (RG_TEMP | RG_LIMIT))) {
                    if ((bits & RG_TEMP) && (bits & RG_LIMIT)) swprintf(t, 200, L"%.0f\u00B0C, limit %.0f W", g.temp, g.limit);
                    else if (bits & RG_TEMP) swprintf(t, 200, L"%.0f\u00B0C", g.temp);
                    else swprintf(t, 200, L"limit %.0f W", g.limit);
                    kv(mem, x2, yb, cw, L"temperature, power", t); yb += rh;
                }
                if (s->experts[0]) {
                    utf8_to_w(s->experts, m, 64);
                    kv(mem, x2, yb, cw, L"experts", m); yb += rh;
                    utf8_to_w(s->calib[0] ? s->calib : "not reported", m, 64);
                    kv(mem, x2, yb, cw, L"expert-card calibration", m); yb += rh;
                }
                y = max(ya, yb) + D(12);
            }
            /* slots */
            if (s->slots_n > 1) {
                int k;
                swprintf(t, 200, L"Slots  %d of %d busy", s->slots_busy, s->slots_n);
                label_at(mem, x, y, GREY, t);
                y += D(20);
                for (k = 0; k < s->slots_n && k < MAX_SLOT; k++) {
                    const SlotInfo *q = &s->slot[k];
                    wchar_t ph[24];
                    utf8_to_w(q->phase[0] ? q->phase : "idle", ph, 24);
                    swprintf(t, 200, L"slot %d   %s   read %.0f/%.0f   written %.0f   %.0f s", k, ph, q->read, q->to_read, q->generated, q->elapsed);
                    text_fit(mem, F->tiny, strcmp(q->phase, "idle") && q->phase[0] ? PAPER : DIM, x, y, w, t);
                    y += D(17);
                }
                y += D(8);
            }
        controls:
            y += controls_row(mem, x, y, w, st, s, sel);
            /* every field of /health, as the server sends it (DeepSeek's state, last and drafting fields too) */
            if (s->online && s->nfields) {
                int cols = w >= D(760) ? 3 : w >= D(420) ? 2 : 1, cw = (w - (cols - 1) * D(16)) / cols, rows = (s->nfields + cols - 1) / cols, k;
                label_at(mem, x, y, GREY, L"/health, every field");
                y += D(18);
                for (k = 0; k < s->nfields; k++) {
                    wchar_t f[96];
                    utf8_to_w(s->fields[k], f, 96);
                    text_fit(mem, F->tiny, GREY, x + (k / rows) * (cw + D(16)), y + (k % rows) * D(15), cw, f);
                }
                y += rows * D(15) + D(10);
            }
        action_log:
            {
                int k;
                for (k = 0; k < st->nlog; k++) { text_fit(mem, F->tiny, GREY, x, y, w, st->log[k]); y += D(16); }
            }
        }
        g_main_content = y + g_main_scroll - ytop + D(14);
        {
            int max_scroll = g_main_content - (strip - D(8) - top);
            if (max_scroll < 0) max_scroll = 0;
            if (g_main_scroll > max_scroll) g_main_scroll = max_scroll;
            if (max_scroll > 0) {   /* a thin scroll bar: where the view is in the content */
                int vh = strip - D(8) - top - 1, th = max(D(24), vh * vh / g_main_content);
                int ty = top + 1 + (vh - th) * g_main_scroll / max_scroll;
                fill(mem, W - D(6), ty, W - D(2), ty + th, DIM);
            }
        }
        SelectClipRgn(mem, NULL);
        DeleteObject(rg);
    }
    g_clip_top = 0;
    g_clip_bottom = 1 << 30;
    /* the bottom strip: the host; as many columns as fit (CPU, RAM, disk, commit, network) */
    area_begin(3, left_w + 1, strip - D(8), W, H);
    {
        int by = strip, bx = left_w + pad, w = W - bx - pad, ncol = w >= D(800) ? 5 : w >= D(620) ? 4 : 3, cw = w / ncol, k;
        int order[5] = { 0, 1, 3, 2, 4 };   /* CPU, RAM, DISK, COMMIT, NET: the last ones go first when narrow */
        fill(mem, left_w + 1, by - D(8), W, H, PANEL);
        hline(mem, left_w + 1, W, by - D(8), EDGE);
        for (k = 0; k < ncol; k++) {
            int cx = bx + k * cw, f = order[k];
            if (ncol == 5) f = k;   /* all five: the usual order */
            switch (f) {
            case 0:
                swprintf(t, 200, L"CPU %.0f%%", st->host.cpu);
                text_fit(mem, F->tiny, GREY, cx, by, D(60), t);
                spark(mem, cx + D(64), by + D(1), cw - D(76), D(16), &st->host.cpu_h, 100, CYAN);
                break;
            case 1:
                swprintf(t, 200, L"RAM %.1f / %.0f GiB", st->host.ram_used_gb, st->host.ram_total_gb);
                text_fit(mem, F->tiny, GREY, cx, by, cw - D(16), t);
                bar(mem, cx, by + D(19), cw - D(16), D(3), st->host.ram_pct / 100, CYAN);
                break;
            case 2:
                swprintf(t, 200, L"COMMIT %.0f / %.0f GiB", st->host.commit_gb, st->host.commit_limit_gb);
                text_fit(mem, F->tiny, GREY, cx, by, cw - D(16), t);
                bar(mem, cx, by + D(19), cw - D(16), D(3), st->host.commit_pct / 100, st->host.commit_pct >= 90 ? RED : CYAN);
                break;
            case 3:
                swprintf(t, 200, L"DISK %.0f%%  %.0f GiB free", st->host.disk_pct, st->host.disk_free_gb);
                text_fit(mem, F->tiny, GREY, cx, by, cw - D(16), t);
                bar(mem, cx, by + D(19), cw - D(16), D(3), st->host.disk_pct / 100, DIM);
                break;
            case 4:
                swprintf(t, 200, L"NET \x2193 %.0f  \x2191 %.0f KiB/s", st->host.net_in_kbs, st->host.net_out_kbs);
                text_fit(mem, F->tiny, GREY, cx, by, cw - D(4), t);
                break;
            }
        }
    }
}

/* ------------------------------------------------------------------ windows */
static void snapshot(State *out) {
    EnterCriticalSection(&g_lock);
    memcpy(out, &g_state, sizeof *out);
    LeaveCriticalSection(&g_lock);
}

static State *g_snap;   /* the UI thread's copy (heap: State is large) */

static int monitor_dpi(HWND hwnd) {
    UINT d = GetDpiForWindow(hwnd);
    return d >= 96 ? (int)d : 96;
}

static void update_ui_open(void) {
    LONG open = (g_popup && IsWindowVisible(g_popup)) || (g_dash && IsWindowVisible(g_dash) && !IsIconic(g_dash));
    if (InterlockedExchange(&g_ui_open, open) != open && open) SetEvent(g_wake);
}

static void wsl_open(const wchar_t *model) {
    EnterCriticalSection(&g_lock);
    if (g_state.wsl.stage != WS_INSTALLING && g_state.wsl.stage != WS_STARTING) {
        ZeroMemory(&g_state.wsl, sizeof g_state.wsl);
        wcsncpy(g_state.wsl.model, model, 47);
    }
    LeaveCriticalSection(&g_lock);
    g_wsl_view = 1;
    open_dash();
    wsl_check();
}

static void model_menu(HWND hwnd, int index) {
    HMENU m;
    POINT pt;
    int k, cmd, n = 0;
    char chosen[48] = "";
    snapshot(g_snap);
    if (index >= g_snap->nsrv) return;
    if (index >= 0 && !g_snap->srv[index].model_n && g_snap->srv[index].kind != K_WSL_UNIT) {   /* not read yet: ask for it */
        control(index, C_MODELS, NULL);
        remember(L"reading the model list; click MODEL again in a few seconds");
        return;
    }
    m = CreatePopupMenu();
    if (index >= 0) {
        n = g_snap->srv[index].model_n;
        for (k = 0; k < n; k++)
            AppendMenuW(m, MF_STRING | (strstr(g_snap->srv[index].model, g_snap->srv[index].model_ids[k]) ? MF_CHECKED : 0), 100 + k,
                        g_snap->srv[index].model_label[k]);
        if (n) AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    }
    /* Kindi 0.7 runs these only in WSL2: the monitor installs or starts them there and attaches */
    AppendMenuW(m, MF_STRING | (index >= 0 && strstr(g_snap->srv[index].model, "deepseek") ? MF_CHECKED : 0), 300,
                L"deepseek-v4.1-flash\t552B MoE, runs in WSL");
    AppendMenuW(m, MF_STRING | MF_GRAYED, 301, L"flash-next\truns in WSL (later in 0.7)");
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd);
    cmd = (int)TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
    DestroyMenu(m);
    if (cmd == 300) { wsl_open(L"DeepSeek-V4.1-Flash"); return; }
    if (cmd >= 100 && cmd < 100 + n) {
        wchar_t q[160], w[48];
        copy_a(chosen, 48, g_snap->srv[index].model_ids[cmd - 100]);
        utf8_to_w(chosen, w, 48);
        swprintf(q, 160, L"Switch :%d to %s? The server restarts; a model that is not on this PC is downloaded first.",
                 g_snap->srv[index].port, w);
        if (MessageBoxW(hwnd, q, L"Kindi Monitor", MB_OKCANCEL | MB_ICONQUESTION) == IDOK) control(index, C_MODEL, chosen);
    }
}

static void confirm_control(HWND hwnd, int index, int op) {
    wchar_t q[200], title[64];
    const wchar_t *verb = op == C_STOP ? L"Stop" : op == C_START ? L"Start" : L"Restart";
    snapshot(g_snap);
    if (index < 0 || index >= g_snap->nsrv) return;
    server_title(&g_snap->srv[index], title, 64);
    swprintf(q, 200, L"%s %s on :%d (%s)?", verb, title, g_snap->srv[index].port, KIND_NAME[g_snap->srv[index].kind]);
    if (MessageBoxW(hwnd, q, L"Kindi Monitor", MB_OKCANCEL | MB_ICONQUESTION) == IDOK) control(index, op, NULL);
}

/* ------------------------------------------------------------------ WSL models (DeepSeek-V4.1-Flash; Flash-Next later)
   These models do not run natively on Windows in 0.7. The monitor checks what WSL needs, offers the Windows installer
   (install.ps1, which turns on WSL2 and runs the Linux installer with the DeepSeek plan), starts the server in WSL with
   its systemd user unit, and attaches to it on 127.0.0.1 (WSL2 forwards localhost). docs/dev/F8-WINDOWS.md, section 11. */
#define DSV_RAM_GIB 496      /* tools/install_dsv41.sh: the ram profile needs this much MemTotal */
#define DSV_DISK_GB 530      /* tools/install_dsv41.sh NEED_GB: the download and the converted drafter */
#define DSV_UNIT L"kindi-dsv41.service"

static void wsl_cmd(wchar_t *out, int cap, const wchar_t *distro, const wchar_t *user, const wchar_t *script) {
    /* wsl.exe -d D -u U -e sh -c "script" (the script must not contain double quotes) */
    swprintf(out, cap, L"wsl.exe -d %s%s%s -e sh -c \"%s\"", distro, user && user[0] ? L" -u " : L"", user && user[0] ? user : L"", script);
}

static int wsl_distros(wchar_t names[][64], int cap, int running_only) {
    char out[4096], *line;
    DWORD code = 1;
    int n = 0;
    if (!run_capture(running_only ? L"wsl.exe -l -q --running" : L"wsl.exe -l -q", out, sizeof out, 8000, &code) || code) return -1;
    for (line = strtok(out, "\r\n"); line && n < cap; line = strtok(NULL, "\r\n")) {
        if (!line[0] || !_strnicmp(line, "docker-desktop", 14)) continue;
        utf8_to_w(line, names[n], 64);
        n++;
    }
    return n;
}

/* the Kindi installer's choice: %LOCALAPPDATA%\Kindi\state.json {distro, user} */
static void installer_state(wchar_t *distro, wchar_t *user) {
    wchar_t path[MAX_PATH];
    char *text;
    int len;
    JNode *j;
    distro[0] = user[0] = 0;
    swprintf(path, MAX_PATH, L"%s\\state.json", g_kdir);
    text = read_file(path, &len);
    if (!text) return;
    /* PowerShell writes UTF-8 with a byte-order mark */
    j = json_parse(len >= 3 && (unsigned char)text[0] == 0xEF ? text + 3 : text, len >= 3 && (unsigned char)text[0] == 0xEF ? len - 3 : len);
    utf8_to_w(json_str(j, "distro", ""), distro, 64);
    utf8_to_w(json_str(j, "user", ""), user, 32);
    json_free(j);
    free(text);
}

static void add_check(WslFlow *w, int state, const wchar_t *name, const wchar_t *fmt, ...) {
    va_list ap;
    if (w->ncheck >= 12) return;
    w->check[w->ncheck].state = state;
    wcsncpy(w->check[w->ncheck].name, name, 47);
    va_start(ap, fmt);
    _vsnwprintf(w->check[w->ncheck].why, 239, fmt, ap);
    va_end(ap);
    w->check[w->ncheck].why[239] = 0;
    w->ncheck++;
}

static DWORD WINAPI wsl_check_thread(void *arg) {
    WslFlow w;
    wchar_t distros[16][64], probe[64] = L"", cmd[1024], user[32] = L"";
    char out[4096];
    DWORD code = 1;
    int nd, i, have_target = 0, gpu_ok = 0, disk_ok = 1, installed = 0;
    MEMORYSTATUSEX ms;
    (void)arg;
    ZeroMemory(&w, sizeof w);
    w.stage = WS_CHECKING;
    EnterCriticalSection(&g_lock);
    wcscpy(w.model, g_state.wsl.model);
    g_state.wsl.stage = WS_CHECKING;
    g_state.wsl.ncheck = 0;
    LeaveCriticalSection(&g_lock);
    /* 1. WSL2 */
    if (!run_capture(L"wsl.exe --status", out, sizeof out, 10000, &code) || code) {
        add_check(&w, CK_FAIL, L"WSL2", L"WSL is off or missing. The installer turns it on: Windows asks for administrator approval, then a restart.");
        w.wsl_off = 1;
    } else add_check(&w, CK_OK, L"WSL2", L"WSL is on.");
    /* 2. the distribution: the installer's (state.json), else 'Kindi' */
    installer_state(w.distro, w.user);
    nd = w.wsl_off ? 0 : wsl_distros(distros, 16, 0);
    if (!w.distro[0]) wcscpy(w.distro, L"Kindi");
    for (i = 0; i < nd; i++) if (!_wcsicmp(distros[i], w.distro)) have_target = 1;
    if (have_target) {
        add_check(&w, CK_OK, L"Distribution", L"'%s' (the Kindi installer's)%s%s.", w.distro, w.user[0] ? L", user " : L"", w.user);
        wcscpy(probe, w.distro);
        wcscpy(user, w.user);
    } else {
        w.need_install = 1;
        add_check(&w, CK_FAIL, L"Distribution", L"No '%s' distribution yet: the installer makes it (Ubuntu 24.04 from Canonical, sha256-checked)%s%s.",
                  w.distro, nd > 0 ? L". Your " : L"", nd > 0 ? L"other distributions stay as they are" : L"");
        if (nd > 0) wcscpy(probe, distros[0]);   /* the checks below look through an existing one */
    }
    /* 3. the GPU in WSL, 4. RAM, 5. disk, 6. installed: one call into the distribution (it starts it if stopped) */
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    if (probe[0]) {
        wsl_cmd(cmd, 1024, probe, user, L"echo GPU; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -8;"
                                        L" echo MEM $(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo);"
                                        L" echo DISK $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9);"
                                        L" echo UNIT $(test -f ~/.config/systemd/user/kindi-dsv41.service && echo yes || echo no)");
        if (run_capture(cmd, out, sizeof out, 60000, &code)) {
            char *gpu = strstr(out, "GPU\n"), *mem = strstr(out, "MEM "), *disk = strstr(out, "DISK "), *unit = strstr(out, "UNIT ");
            int wsl_ram = mem ? atoi(mem + 4) : 0, wsl_disk = disk ? atoi(disk + 5) : 0;
            double win_ram = ms.ullTotalPhys / 1073741824.0;
            wchar_t g[200] = L"";
            if (gpu && mem && mem > gpu + 4) {
                int n = (int)(mem - gpu - 4);
                char tmp[200];
                if (n > 199) n = 199;
                memcpy(tmp, gpu + 4, n);
                tmp[n] = 0;
                while (n > 0 && (tmp[n - 1] == '\n' || tmp[n - 1] == '\r')) tmp[--n] = 0;
                for (i = 0; tmp[i]; i++) if (tmp[i] == '\n') tmp[i] = ';';
                utf8_to_w(tmp, g, 200);
                gpu_ok = strstr(tmp, "NVIDIA") != NULL || strstr(tmp, "MiB") != NULL;
            }
            if (gpu_ok) add_check(&w, CK_OK, L"GPU in WSL", L"nvidia-smi in '%s': %s", probe, g);
            else add_check(&w, CK_FAIL, L"GPU in WSL", L"nvidia-smi in '%s' sees no NVIDIA card (%s). Update the Windows NVIDIA driver; WSL2 GPU needs Windows 10 21H2 or 11.", probe, g[0] ? g : L"no output");
            if (wsl_ram >= DSV_RAM_GIB)
                add_check(&w, CK_OK, L"RAM", L"WSL has %d GiB: the ram profile (the whole model in the page cache, about 18 tok/s) needs %d.", wsl_ram, DSV_RAM_GIB);
            else
                add_check(&w, CK_WARN, L"RAM", L"Not enough RAM for the ram profile: WSL has %d GiB (Windows %.0f GiB), the ram profile needs %d. "
                          L"Only the nvme profile fits: the experts are streamed from an NVMe SSD, much slower.", wsl_ram, win_ram, DSV_RAM_GIB);
            disk_ok = wsl_disk >= DSV_DISK_GB;
            if (have_target || !w.need_install)
                add_check(&w, disk_ok ? CK_OK : CK_FAIL, L"Disk", L"%d GB free in the WSL home folder; the download and the drafter need about %d GB.%s",
                          wsl_disk, DSV_DISK_GB, disk_ok ? L"" : L" Not enough disk.");
            installed = unit && !strncmp(unit + 5, "yes", 3) && have_target;
        } else add_check(&w, CK_FAIL, L"GPU in WSL", L"could not run a command in '%s'", probe);
    } else {
        add_check(&w, CK_INFO, L"GPU in WSL", L"checked after the installer made the distribution");
        add_check(&w, (ms.ullTotalPhys / 1073741824.0) >= DSV_RAM_GIB ? CK_OK : CK_WARN, L"RAM",
                  L"Windows has %.0f GiB; the ram profile needs %d GiB in WSL, else the nvme profile (slower).", ms.ullTotalPhys / 1073741824.0, DSV_RAM_GIB);
    }
    {   /* the Windows drive that holds the distributions' disks (the installer's default: %LOCALAPPDATA%\Kindi\wsl) */
        ULARGE_INTEGER avail, total, freeb;
        if (GetDiskFreeSpaceExW(g_kdir, &avail, &total, &freeb)) {
            double gb = avail.QuadPart / 1e9;
            int ok = gb >= DSV_DISK_GB;
            if (!ok) disk_ok = 0;
            add_check(&w, ok ? CK_OK : CK_FAIL, L"Windows disk", L"%.0f GB free on the drive of %s; the WSL disk grows by about %d GB.%s",
                      gb, g_kdir, DSV_DISK_GB, ok ? L"" : L" Not enough disk: free space or install with -DistroDir on another drive.");
        }
    }
    if (installed) add_check(&w, CK_OK, L"DeepSeek", L"installed in '%s' (kindi-dsv41.service).", w.distro);
    else { w.need_install = 1; add_check(&w, CK_INFO, L"DeepSeek", L"not installed: the installer downloads about 494 GB (the model) and the drafter."); }
    {   /* native Kindi servers on this PC hold cards that the DeepSeek plan wants */
        int k, nat = 0;
        EnterCriticalSection(&g_lock);
        for (k = 0; k < g_state.nsrv; k++) if (g_state.srv[k].kind == K_NATIVE && g_state.srv[k].online && !g_state.srv[k].gone) nat++;
        LeaveCriticalSection(&g_lock);
        if (nat) add_check(&w, CK_WARN, L"Native servers", L"%d native Kindi server(s) run on the cards; they are stopped first (the monitor asks).", nat);
    }
    w.gpu_ok = gpu_ok;
    w.disk_ok = disk_ok;
    w.installed = installed;
    w.can_install = disk_ok && !installed;
    w.can_start = installed && gpu_ok;
    w.stage = WS_CHECKED;
    swprintf(w.status, 160, installed ? L"Ready to start in WSL." : disk_ok ? L"Not installed: INSTALL runs the Windows installer." : L"Cannot install here: not enough disk.");
    EnterCriticalSection(&g_lock);
    w.install_pid = g_state.wsl.install_pid;
    g_state.wsl = w;
    LeaveCriticalSection(&g_lock);
    PostMessageW(g_main, WM_DATA, 0, 0);
    return 0;
}

static void wsl_check(void) {
    HANDLE t;
    EnterCriticalSection(&g_lock);
    if (g_state.wsl.stage == WS_CHECKING || g_state.wsl.stage == WS_STARTING) { LeaveCriticalSection(&g_lock); return; }
    g_state.wsl.stage = WS_CHECKING;
    LeaveCriticalSection(&g_lock);
    t = CreateThread(NULL, 0, wsl_check_thread, NULL, 0, NULL);
    if (t) CloseHandle(t);
}

/* the installer, in its own console window (it asks questions, and Windows asks for approval when WSL is off) */
static void wsl_install(HWND hwnd) {
    wchar_t ps1[MAX_PATH], cmd[1024], q[900];
    WslFlow w;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    snapshot(g_snap);
    w = g_snap->wsl;
    swprintf(ps1, MAX_PATH, L"%s\\install.ps1", g_exe_dir);
    if (hwnd && GetFileAttributesW(ps1) == INVALID_FILE_ATTRIBUTES) { remember(L"install.ps1 is missing next to the monitor"); return; }
    if (hwnd && !w.disk_ok) {
        MessageBoxW(hwnd, L"There is not enough disk for DeepSeek-V4.1-Flash: it needs about 530 GB free, in WSL and on the "
                          L"Windows drive that holds the WSL disk. Nothing was changed.", L"Kindi Monitor", MB_OK | MB_ICONWARNING);
        return;
    }
    swprintf(q, 900, L"Install DeepSeek-V4.1-Flash in WSL?\n\nThe Kindi Windows installer (install.ps1) runs in a new window:\n"
                     L"%s- it makes or reuses the '%s' WSL distribution, with Docker and the NVIDIA toolkit;\n"
                     L"- then the Linux installer with the DeepSeek plan (install.sh --place dsv41:0+) downloads about 530 GB "
                     L"and installs kindi-dsv41.service.\n\nIt asks before each change. Its log: %s\\install.log",
                 w.wsl_off ? L"- WSL is off: it turns WSL2 on. Windows asks for ADMINISTRATOR approval, and the PC restarts;\n" : L"",
                 w.distro, g_kdir);
    if (hwnd && MessageBoxW(hwnd, q, L"Kindi Monitor", MB_OKCANCEL | MB_ICONQUESTION) != IDOK) return;
    swprintf(cmd, 1024, L"powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%s\" -Distro %s -LinuxArgs \"--place dsv41:0+\"", ps1, w.distro);
    if (!hwnd) GetEnvironmentVariableW(L"KINDI_TEST_INSTALL_CMD", cmd, 1024);   /* tests: a stand-in for install.ps1 */
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_NEW_CONSOLE, NULL, g_exe_dir, &si, &pi)) {
        remember(L"could not start the installer (error %lu)", GetLastError());
        return;
    }
    CloseHandle(pi.hThread);
    EnterCriticalSection(&g_lock);
    g_state.wsl.stage = WS_INSTALLING;
    g_state.wsl.install_pid = pi.dwProcessId;
    g_state.wsl.install_proc = pi.hProcess;
    wcscpy(g_state.wsl.status, L"Installing: the installer runs in its own window.");
    LeaveCriticalSection(&g_lock);
    remember(L"installer started (PID %lu): install.ps1 -LinuxArgs '--place dsv41:0+'", pi.dwProcessId);
}

/* the installer's progress: its last step ("[n] ...") and last line, from install.log; the end of its process */
static void wsl_install_progress(void) {
    wchar_t path[MAX_PATH];
    char *text, *p, *step = NULL, *last = NULL;
    int len;
    HANDLE proc;
    EnterCriticalSection(&g_lock);
    proc = g_state.wsl.stage == WS_INSTALLING ? g_state.wsl.install_proc : NULL;
    LeaveCriticalSection(&g_lock);
    if (!proc) return;
    swprintf(path, MAX_PATH, L"%s\\install.log", g_kdir);
    text = read_file(path, &len);
    if (text) {
        for (p = strtok(text, "\r\n"); p; p = strtok(NULL, "\r\n")) {
            while (*p == ' ') p++;
            if (!*p || !strncmp(p, "****", 4)) continue;
            if (p[0] == '[' && p[1] >= '0' && p[1] <= '9') step = p;
            last = p;
        }
    }
    EnterCriticalSection(&g_lock);
    if (step) utf8_to_w(step, g_state.wsl.install_step, 160);
    if (last) utf8_to_w(last, g_state.wsl.install_last, 160);
    if (WaitForSingleObject(proc, 0) == WAIT_OBJECT_0) {
        DWORD code = 1;
        GetExitCodeProcess(proc, &code);
        CloseHandle(proc);
        g_state.wsl.install_proc = NULL;
        g_state.wsl.stage = WS_CHECKED;
        swprintf(g_state.wsl.status, 160, code ? L"The installer stopped (exit code %lu); its log is %s\\install.log." : L"The installer finished.", code, g_kdir);
        LeaveCriticalSection(&g_lock);
        remember(code ? L"installer ended with exit code %lu" : L"installer finished", code);
        wsl_check();
    } else LeaveCriticalSection(&g_lock);
    free(text);
}

static DWORD WINAPI wsl_start_thread(void *arg) {
    wchar_t cmd[512], distro[64], user[32];
    char out[2048];
    DWORD code = 1;
    Server *s;
    int idx = -1, k;
    (void)arg;
    EnterCriticalSection(&g_lock);
    wcscpy(distro, g_state.wsl.distro);
    wcscpy(user, g_state.wsl.user);
    s = add_server(&g_state, L"127.0.0.1", DSV_PORT, SRC_PLAN);
    if (s) {
        idx = (int)(s - g_state.srv);
        s->kind = K_WSL_UNIT;
        s->kindi = 1;
        s->gone = 0;
        wcscpy(s->name, DSV_UNIT);
        wcscpy(s->distro, distro);
        wcscpy(s->wsl_user, user);
        copy_a(s->life, sizeof s->life, "starting (warming model)");
    }
    LeaveCriticalSection(&g_lock);
    swprintf(cmd, 512, L"wsl.exe -d %s%s%s -e systemctl --user start %s", distro, user[0] ? L" -u " : L"", user, DSV_UNIT);
    remember(L"start %s in '%s'", DSV_UNIT, distro);
    if (!run_capture(cmd, out, sizeof out, 120000, &code) || code) {
        wchar_t e[100];
        utf8_to_w(out, e, 100);
        remember(L"start failed (exit %lu): %s", code, e);
        EnterCriticalSection(&g_lock);
        if (idx >= 0) g_state.srv[idx].life[0] = 0;
        g_state.wsl.stage = WS_CHECKED;
        wcscpy(g_state.wsl.status, L"The start failed; see the action log.");
        LeaveCriticalSection(&g_lock);
        return 0;
    }
    /* the warm-up reads the model into the page cache: minutes on an SSD, much longer from a hard disk */
    for (k = 0; k < 3600; k++) {
        int status = 0;
        char *body = NULL;
        int up = http_get(L"127.0.0.1", DSV_PORT, L"/health", 800, &body, &status) && status == 200;
        free(body);
        if (up) break;
        if (WaitForSingleObject(g_stop, 1000) == WAIT_OBJECT_0) return 0;
    }
    EnterCriticalSection(&g_lock);
    if (idx >= 0) g_state.srv[idx].life[0] = 0;
    g_state.wsl.stage = WS_ATTACHED;
    swprintf(g_state.wsl.status, 160, k < 3600 ? L"Running in WSL; attached on 127.0.0.1:%d." : L"It did not answer within an hour.", DSV_PORT);
    g_selected = idx >= 0 ? idx : g_selected;
    LeaveCriticalSection(&g_lock);
    remember(k < 3600 ? L"DeepSeek answers on :%d after %d s" : L"DeepSeek did not answer on :%d", DSV_PORT, k);
    InterlockedExchange(&g_want_discover, 1);
    SetEvent(g_wake);
    return 0;
}

static void wsl_start(HWND hwnd) {
    int k;
    HANDLE t;
    snapshot(g_snap);
    if (!g_snap->wsl.can_start) return;
    /* native servers first: they hold cards that the DeepSeek plan uses (one question each) */
    for (k = 0; k < g_snap->nsrv; k++) {
        const Server *v = &g_snap->srv[k];
        wchar_t q[200], title[64];
        if (v->kind != K_NATIVE || !v->online || v->gone) continue;
        server_title(v, title, 64);
        swprintf(q, 200, L"Stop the native server %s on :%d first? It uses a card that DeepSeek in WSL needs.", title, v->port);
        if (MessageBoxW(hwnd, q, L"Kindi Monitor", MB_YESNO | MB_ICONQUESTION) != IDYES) { remember(L"DeepSeek not started: the native server on :%d stays", v->port); return; }
        native_stop((Server *)v);
    }
    EnterCriticalSection(&g_lock);
    g_state.wsl.stage = WS_STARTING;
    wcscpy(g_state.wsl.status, L"Starting in WSL (warming the model: it reads the model into memory).");
    LeaveCriticalSection(&g_lock);
    t = CreateThread(NULL, 0, wsl_start_thread, NULL, 0, NULL);
    if (t) CloseHandle(t);
}

/* the dashboard panel: the checks, then INSTALL / START */
static void draw_wsl_panel(HDC mem, int x, int y, int w, int H, const State *st) {
    const WslFlow *f = &st->wsl;
    wchar_t t[300];
    int k, bw = D(120);
    static const COLORREF col[] = { LIME, AMBER, RED, CYAN };
    static const wchar_t *mark[] = { L"OK", L"WARN", L"NO", L"INFO" };
    swprintf(t, 300, L"%s in WSL", f->model[0] ? f->model : L"DeepSeek-V4.1-Flash");
    text_at(mem, F->light, PAPER, x, y, t);
    label_at(mem, x + w - D(120), y + D(8), f->stage == WS_INSTALLING ? AMBER : f->stage == WS_ATTACHED ? LIME : CYAN,
             f->stage == WS_CHECKING ? L"checking" : f->stage == WS_INSTALLING ? L"installing" : f->stage == WS_STARTING ? L"starting" :
             f->stage == WS_ATTACHED ? L"running" : L"checked");
    y += D(34);
    text_at(mem, F->tiny, GREY, x, y, L"This model does not run natively on Windows in Kindi 0.7: it runs in WSL2, and the monitor attaches to it.");
    y += D(26);
    if (f->stage == WS_CHECKING && !f->ncheck) { text_at(mem, F->body, GREY, x, y, L"Checking WSL, the GPU, RAM and disk..."); y += D(24); }
    for (k = 0; k < f->ncheck; k++) {
        const WslCheck *c = &f->check[k];
        RECT r = { x + D(170), y, x + w, y + D(36) };
        label_at(mem, x, y + D(2), col[c->state & 3], mark[c->state & 3]);
        text_at(mem, F->bold, PAPER, x + D(56), y, c->name);
        SelectObject(mem, F->tiny);
        SetTextColor(mem, GREY);
        DrawTextW(mem, c->why, -1, &r, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
        y += D(38);
    }
    y += D(6);
    text_at(mem, F->body, PAPER, x, y, f->status);
    y += D(28);
    if (f->stage == WS_INSTALLING) {
        text_at(mem, F->tiny, GREY, x, y, f->install_step[0] ? f->install_step : L"(waiting for the installer's first step)");
        text_at(mem, F->tiny, DIM, x, y + D(16), f->install_last);
        y += D(40);
    }
    dbutton(mem, x, y, bw, D(30), L"CHECK AGAIN", f->stage == WS_CHECKED || f->stage == WS_ATTACHED, H_WSL_CHECK, 0);
    dbutton(mem, x + bw + D(8), y, bw, D(30), L"INSTALL", f->stage == WS_CHECKED && f->can_install, H_WSL_INSTALL, 0);
    dbutton(mem, x + 2 * (bw + D(8)), y, bw, D(30), L"START", f->stage == WS_CHECKED && f->can_start, H_WSL_START, 0);
    dbutton(mem, x + 3 * (bw + D(8)), y, bw, D(30), L"CLOSE", 1, H_WSL_CLOSE, 0);
    (void)H;
}

static void open_dash(void);

/* ---- add a server by its URL: a small dialog; the server goes to [servers] in monitor.ini */
static HWND g_add, g_add_edit;
static HFONT g_add_font;

static int parse_url(const wchar_t *in, wchar_t *host, int cap, int *port) {
    wchar_t buf[256], *p = buf, *colon, *slash;
    wcsncpy(buf, in, 255);
    buf[255] = 0;
    while (*p == L' ') p++;
    if (!_wcsnicmp(p, L"http://", 7)) p += 7;
    else if (!_wcsnicmp(p, L"https://", 8)) return 0;   /* the monitor speaks plain HTTP, as Kindi serves it */
    slash = wcschr(p, L'/');
    if (slash) *slash = 0;
    colon = wcsrchr(p, L':');
    *port = 8093;
    if (colon) { *port = _wtoi(colon + 1); *colon = 0; }
    if (!*p || *port <= 0 || *port > 65535 || wcslen(p) >= (size_t)cap) return 0;
    wcscpy(host, p);
    return 1;
}

static void add_commit(void) {
    wchar_t text[256], host[64], key[96], val[96];
    int port;
    GetWindowTextW(g_add_edit, text, 256);
    if (!parse_url(text, host, 64, &port)) {
        MessageBoxW(g_add, L"Type the URL of the server, for example http://myserver:8101 (plain HTTP).", L"Kindi Monitor",
                    MB_OK | MB_ICONINFORMATION);
        return;
    }
    swprintf(key, 96, L"%s_%d", host, port);
    swprintf(val, 96, L"%s:%d", host, port);
    WritePrivateProfileStringW(L"servers", key, val, g_ini);
    remember(L"added %s:%d", host, port);
    DestroyWindow(g_add);
    InterlockedExchange(&g_want_discover, 1);
    SetEvent(g_wake);
}

static LRESULT CALLBACK add_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_COMMAND:
        if (LOWORD(wp) == IDOK) add_commit();
        else if (LOWORD(wp) == IDCANCEL) DestroyWindow(hwnd);
        return 0;
    case WM_CTLCOLORSTATIC:
        SetTextColor((HDC)wp, GREY);
        SetBkColor((HDC)wp, RGB(0, 0, 0));
        return (LRESULT)GetStockObject(BLACK_BRUSH);
    case WM_DESTROY:
        g_add = NULL;
        if (g_add_font) { DeleteObject(g_add_font); g_add_font = NULL; }
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void add_dialog(HWND owner) {
    int dpi = monitor_dpi(owner), w = MulDiv(440, dpi, 96), h = MulDiv(170, dpi, 96);
    RECT r;
    HWND label, ok, cancel;
    BOOL dark = TRUE;
    if (g_add) { SetForegroundWindow(g_add); return; }
    GetWindowRect(owner, &r);
    g_add = CreateWindowExW(WS_EX_DLGMODALFRAME, L"KindiMonitorAdd", L"Add a Kindi server", WS_POPUP | WS_CAPTION | WS_SYSMENU,
                            r.left + MulDiv(60, dpi, 96), r.top + MulDiv(60, dpi, 96), w, h, owner, NULL, g_inst, NULL);
    if (!g_add) return;
    DwmSetWindowAttribute(g_add, 20, &dark, sizeof dark);
    g_add_font = make_font(L"Segoe UI", 12, FW_NORMAL, dpi);
    label = CreateWindowExW(0, L"STATIC", L"Server URL (for example http://myserver:8101):", WS_CHILD | WS_VISIBLE,
                            MulDiv(16, dpi, 96), MulDiv(14, dpi, 96), w - MulDiv(32, dpi, 96), MulDiv(20, dpi, 96), g_add, NULL, g_inst, NULL);
    g_add_edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"http://", WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
                                 MulDiv(16, dpi, 96), MulDiv(40, dpi, 96), w - MulDiv(40, dpi, 96), MulDiv(26, dpi, 96), g_add, NULL, g_inst, NULL);
    ok = CreateWindowExW(0, L"BUTTON", L"Add", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                         w - MulDiv(204, dpi, 96), MulDiv(82, dpi, 96), MulDiv(88, dpi, 96), MulDiv(28, dpi, 96), g_add, (HMENU)IDOK, g_inst, NULL);
    cancel = CreateWindowExW(0, L"BUTTON", L"Cancel", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                             w - MulDiv(108, dpi, 96), MulDiv(82, dpi, 96), MulDiv(88, dpi, 96), MulDiv(28, dpi, 96), g_add, (HMENU)IDCANCEL, g_inst, NULL);
    SendMessageW(label, WM_SETFONT, (WPARAM)g_add_font, TRUE);
    SendMessageW(g_add_edit, WM_SETFONT, (WPARAM)g_add_font, TRUE);
    SendMessageW(ok, WM_SETFONT, (WPARAM)g_add_font, TRUE);
    SendMessageW(cancel, WM_SETFONT, (WPARAM)g_add_font, TRUE);
    SendMessageW(g_add_edit, EM_SETSEL, 7, 7);
    ShowWindow(g_add, SW_SHOW);
    SetFocus(g_add_edit);
}

/* ---- find Kindi servers on the network: this PC's LAN subnets and its Tailscale peers, like an IP scanner.
   Gentle on purpose: at most SCAN_SOCKETS connection attempts at a time with a short timeout, then one GET /health
   (and /v1/models when /health does not say "kindi") per open port, one at a time. Nothing is ever POSTed. */
typedef struct { ULONG ip; int ts, net; wchar_t name[96]; } Target;   /* ip in host byte order; net: index in g_net */

static int parse_ports(const wchar_t *s, int *out, int cap) {
    int n = 0;
    while (*s && n < cap) {
        int a, b;
        wchar_t *end;
        while (*s && !iswdigit(*s)) s++;
        if (!*s) break;
        a = (int)wcstol(s, &end, 10);
        s = end;
        b = a;
        while (*s == L' ') s++;
        if (*s == L'-') { s++; while (*s == L' ') s++; b = (int)wcstol(s, &end, 10); s = end; }
        for (; a <= b && n < cap; a++) if (a > 0 && a < 65536) out[n++] = a;
    }
    return n;
}

static ULONG ip_of(const wchar_t *s, int *ok) {
    unsigned a, b, c, d;
    *ok = swscanf(s, L"%u.%u.%u.%u", &a, &b, &c, &d) == 4 && a < 256 && b < 256 && c < 256 && d < 256;
    return *ok ? (a << 24) | (b << 16) | (c << 8) | d : 0;
}

static int add_target(Target *t, int n, ULONG ip, int ts, int net, const wchar_t *name, const ULONG *own, int nown) {
    int k;
    for (k = 0; k < nown; k++) if (own[k] == ip) return n;   /* this PC: its servers are listed as 127.0.0.1 */
    for (k = 0; k < n; k++) if (t[k].ip == ip) return n;
    if (n >= SCAN_HOSTS) return n;
    t[n].ip = ip;
    t[n].ts = ts;
    t[n].net = net;
    wcsncpy(t[n].name, name ? name : L"", 95);
    t[n].name[95] = 0;
    return n + 1;
}

/* one item of a network: a.b.c.d, a.b.c.d/nn (nn >= 20), a.b.c.d-e, or a host name */
static int add_range(Target *t, int n, const wchar_t *tok, int ts, int net, const ULONG *own, int nown) {
    wchar_t buf[128], *slash, *dash;
    int ok;
    ULONG ip;
    wcsncpy(buf, tok, 127);
    buf[127] = 0;
    slash = wcschr(buf, L'/');
    dash = wcschr(buf, L'-');
    if (slash) *slash = 0;
    if (dash && !slash) *dash = 0;
    ip = ip_of(buf, &ok);
    if (!ok) {   /* a name: its IPv4 address */
        ADDRINFOW hints, *res = NULL;
        ZeroMemory(&hints, sizeof hints);
        hints.ai_family = AF_INET;
        if (GetAddrInfoW(buf, NULL, &hints, &res) == 0 && res) {
            ip = ntohl(((struct sockaddr_in *)res->ai_addr)->sin_addr.s_addr);
            n = add_target(t, n, ip, ts, net, buf, own, nown);
            FreeAddrInfoW(res);
        }
        return n;
    }
    if (slash) {
        int bits = _wtoi(slash + 1);
        ULONG mask, h;
        if (bits < 20) bits = 20;   /* at most 4096 addresses from one range */
        if (bits > 32) bits = 32;
        if (bits >= 31) return add_target(t, n, ip, ts, net, NULL, own, nown);
        mask = ~((1u << (32 - bits)) - 1);
        for (h = (ip & mask) + 1; h < ((ip & mask) | ~mask) && n < SCAN_HOSTS; h++) n = add_target(t, n, h, ts, net, NULL, own, nown);
        return n;
    }
    if (dash) {
        int last = _wtoi(dash + 1), k;
        for (k = (int)(ip & 0xFF); k <= last && k < 256; k++) n = add_target(t, n, (ip & 0xFFFFFF00u) | (ULONG)k, ts, net, NULL, own, nown);
        return n;
    }
    return add_target(t, n, ip, ts, net, NULL, own, nown);
}

/* this PC's addresses (none of them is scanned) */
static int own_addresses(ULONG *own, int cap) {
    ULONG size = 32768;
    int n = 0;
    IP_ADAPTER_ADDRESSES *aa = (IP_ADAPTER_ADDRESSES *)malloc(size), *a;
    if (!aa) return 0;
    if (GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, NULL, aa, &size) == NO_ERROR)
        for (a = aa; a; a = a->Next) {
            IP_ADAPTER_UNICAST_ADDRESS *u;
            for (u = a->FirstUnicastAddress; u && n < cap; u = u->Next) own[n++] = ntohl(((struct sockaddr_in *)u->Address.lpSockaddr)->sin_addr.s_addr);
        }
    free(aa);
    return n;
}

/* ---- networks: every active IPv4 subnet of this PC (WSL/Hyper-V/VM switches start unchecked), overlays (Tailscale:
   its CGNAT address (the shared 100.64/10 block) or its adapter; its peers come from `tailscale status --json` when the CLI is there;
   ZeroTier and others: their subnet), and the user's own (label + CIDR, ranges or names). [networks] in monitor.ini:
   key=on|label|spec|kind; auto networks have the key auto:<cidr> (auto:tailscale). */
static Net *net_find(const wchar_t *key) {
    int k;
    for (k = 0; k < g_nnet; k++) if (!_wcsicmp(g_net[k].key, key)) return &g_net[k];
    return NULL;
}

static void nets_save(void) {
    int k;
    WritePrivateProfileSectionW(L"networks", L"", g_ini);
    for (k = 0; k < g_nnet; k++) {
        wchar_t v[300];
        swprintf(v, 300, L"%d|%s|%s|%d", g_net[k].on, g_net[k].label, g_net[k].spec, g_net[k].kind);
        WritePrivateProfileStringW(L"networks", g_net[k].key, v, g_ini);
    }
}

static void nets_detect(void) {
    ULONG size = 32768;
    IP_ADAPTER_ADDRESSES *aa = (IP_ADAPTER_ADDRESSES *)malloc(size), *a;
    wchar_t buf[8192], *p;
    int k;
    g_nnet = 0;
    /* first what monitor.ini remembers (labels, on/off, the user's networks) */
    GetPrivateProfileSectionW(L"networks", buf, 8192, g_ini);
    for (p = buf; *p && g_nnet < MAX_NET; p += wcslen(p) + 1) {
        wchar_t *eq = wcschr(p, L'='), *f[4] = { 0 }, *ctx = NULL, line[400];
        Net *n = &g_net[g_nnet];
        int i = 0;
        if (!eq) continue;
        ZeroMemory(n, sizeof *n);
        wcsncpy(n->key, p, min(63, (int)(eq - p)));
        wcsncpy(line, eq + 1, 399);
        line[399] = 0;
        for (f[0] = wcstok(line, L"|", &ctx); f[i] && i < 3; ) f[++i] = wcstok(NULL, L"|", &ctx);
        if (!f[0] || !f[1]) continue;
        n->on = _wtoi(f[0]);
        wcsncpy(n->label, f[1], 47);
        if (f[2]) wcsncpy(n->spec, f[2], 199);
        n->kind = f[3] ? _wtoi(f[3]) : NK_USER;
        n->present = n->kind == NK_USER;
        g_nnet++;
    }
    /* then the adapters: what is there now */
    if (aa && GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, NULL, aa, &size) == NO_ERROR)
        for (a = aa; a; a = a->Next) {
            IP_ADAPTER_UNICAST_ADDRESS *u;
            if (a->OperStatus != IfOperStatusUp || a->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;
            for (u = a->FirstUnicastAddress; u; u = u->Next) {
                ULONG ip = ntohl(((struct sockaddr_in *)u->Address.lpSockaddr)->sin_addr.s_addr), mask, net;
                int bits = u->OnLinkPrefixLength, kind = NK_LAN;
                wchar_t key[64], spec[64];
                Net *n;
                if ((ip >> 24) == 169 || (ip >> 24) == 127) continue;   /* link-local, loopback */
                if ((ip & 0xFFC00000u) == 0x64400000u || wcsstr(a->Description, L"Tailscale")) kind = NK_TAILSCALE;
                else if (wcsstr(a->Description, L"ZeroTier") || wcsstr(a->Description, L"WireGuard") || wcsstr(a->Description, L"Wintun")) kind = NK_OVERLAY;
                else if (!_wcsnicmp(a->FriendlyName, L"vEthernet", 9) || wcsstr(a->Description, L"Hyper-V") || wcsstr(a->Description, L"VirtualBox") ||
                         wcsstr(a->Description, L"VMware") || wcsstr(a->FriendlyName, L"WSL")) kind = NK_VIRTUAL;
                if (kind == NK_TAILSCALE) { wcscpy(key, L"auto:tailscale"); wcscpy(spec, L"peers"); }
                else {
                    if (bits < 1 || bits > 30) continue;
                    if (bits < 24) bits = 24;   /* a wider network: the /24 this PC is in */
                    mask = ~((1u << (32 - bits)) - 1);
                    net = ip & mask;
                    swprintf(spec, 64, L"%lu.%lu.%lu.%lu/%d", net >> 24, (net >> 16) & 255, (net >> 8) & 255, net & 255, bits);
                    swprintf(key, 64, L"auto:%s", spec);
                }
                n = net_find(key);
                if (!n && g_nnet < MAX_NET) {
                    n = &g_net[g_nnet++];
                    ZeroMemory(n, sizeof *n);
                    wcscpy(n->key, key);
                    wcsncpy(n->label, a->FriendlyName, 47);
                    n->on = kind != NK_VIRTUAL;   /* WSL, Hyper-V and VM switches: off until the user turns them on */
                }
                if (n) { n->present = 1; n->kind = kind; wcscpy(n->spec, spec); }
            }
        }
    free(aa);
    for (k = 0; k < g_nnet; k++) if (g_net[k].kind == NK_TAILSCALE) g_net[k].peers = -1;
    nets_save();
}

/* the online Tailscale peers: `tailscale status --json` (optional: without the CLI the overlay has no targets) */
static int tailscale_targets(Target *t, int n, int net, const ULONG *own, int nown, int *npeers) {
    wchar_t exe[MAX_PATH], cmd[MAX_PATH + 32], pf[MAX_PATH];
    char *out;
    DWORD code = 1;
    JNode *j, *peers, *p;
    *npeers = -1;
    if (!SearchPathW(NULL, L"tailscale.exe", NULL, MAX_PATH, exe, NULL)) {
        if (!GetEnvironmentVariableW(L"ProgramFiles", pf, MAX_PATH)) wcscpy(pf, L"C:\\Program Files");
        swprintf(exe, MAX_PATH, L"%s\\Tailscale\\tailscale.exe", pf);
        if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) return n;
    }
    out = (char *)malloc(1 << 20);
    if (!out) return n;
    swprintf(cmd, MAX_PATH + 32, L"\"%s\" status --json", exe);
    if (!run_capture(cmd, out, 1 << 20, 10000, &code) || code) { free(out); return n; }
    j = json_parse(out, (int)strlen(out));
    peers = json_get(j, "Peer");
    *npeers = 0;
    for (p = peers ? peers->child : NULL; p; p = p->next) {
        JNode *ips = json_get(p, "TailscaleIPs"), *ip;
        wchar_t name[96];
        if (!json_num(p, "Online", 0)) continue;
        utf8_to_w(json_str(p, "HostName", ""), name, 96);
        for (ip = ips ? ips->child : NULL; ip; ip = ip->next) {
            wchar_t w[64];
            int ok;
            ULONG v;
            if (ip->type != J_STR || !strchr(ip->str, '.')) continue;   /* the IPv4 one */
            utf8_to_w(ip->str, w, 64);
            v = ip_of(w, &ok);
            if (ok) { n = add_target(t, n, v, 1, net, name, own, nown); (*npeers)++; }
            break;
        }
    }
    json_free(j);
    free(out);
    return n;
}

static void scan_status(const wchar_t *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    EnterCriticalSection(&g_flock);
    vswprintf(g_scan_status, 240, fmt, ap);
    LeaveCriticalSection(&g_flock);
    va_end(ap);
    if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
}

typedef struct { wchar_t ports[128]; Net net[MAX_NET]; int nnet; } ScanJob;

/* the host part of a name, compared without case: "box.lan" and "BOX" are the same host */
static int same_host(const wchar_t *name, const char *host) {
    wchar_t a[96], b[64], *d;
    if (!name[0] || !host[0]) return 0;
    wcsncpy(a, name, 95);
    a[95] = 0;
    utf8_to_w(host, b, 64);
    if ((d = wcschr(a, L'.')) != NULL) *d = 0;
    if ((d = wcschr(b, L'.')) != NULL) *d = 0;
    return !_wcsicmp(a, b);
}

static int same_host_w(const wchar_t *a, const wchar_t *b) {
    char b8[96];
    WideCharToMultiByte(CP_UTF8, 0, b, -1, b8, sizeof b8, NULL, NULL);
    return same_host(a, b8);
}

/* addresses the user named as a server's own ("this is the server's own address"): [direct] host:port=1 */
static int is_marked(const Found *f) {
    wchar_t key[96];
    swprintf(key, 96, L"%s:%d", f->host, f->port);
    return GetPrivateProfileIntW(L"direct", key, 0, g_ini) != 0;
}

/* the address of a group to show and to add: a direct address before an alias before a relay; then a LAN name
   before a LAN address before an overlay. Direct: the user marked it, or its name is the host name the server reports
   (Kindi 1.0); then the addresses with another name, or another port, are relays. Without either: the addresses
   with another port than the chosen one are relays (a guess; the user can mark the right one). */
static void group_roles(Group *g) {
    int k, best = -1, bests = -1, named = 0, marked = 0;
    const char *ihost = "";
    for (k = 0; k < g->n; k++) if (g_found[g->member[k]].ihost[0]) ihost = g_found[g->member[k]].ihost;
    for (k = 0; k < g->n; k++) {
        if (is_marked(&g_found[g->member[k]])) marked = 1;
        if (same_host(g_found[g->member[k]].name, ihost)) named = 1;
    }
    for (k = 0; k < g->n; k++) {
        Found *f = &g_found[g->member[k]];
        int sc;
        f->role = ROLE_ALIAS;
        if (marked) f->role = is_marked(f) ? ROLE_DIRECT : ROLE_ALIAS;
        else if (named && f->name[0]) f->role = same_host(f->name, ihost) ? ROLE_DIRECT : ROLE_RELAY;
        sc = (f->role == ROLE_DIRECT ? 100 : f->role == ROLE_ALIAS ? 50 : 0) + (f->tailscale ? 1 : f->name[0] ? 3 : 2);
        if (sc > bests) { bests = sc; best = k; }
    }
    g->pref = best < 0 ? 0 : best;
    for (k = 0; k < g->n; k++) {   /* another port than the chosen address: a forward, so a relay */
        Found *f = &g_found[g->member[k]];
        if (k != g->pref && f->role == ROLE_ALIAS && f->port != g_found[g->member[g->pref]].port) f->role = ROLE_RELAY;
    }
}

/* listed already: one of its addresses, or a listed server with the same id (or card and start time) */
static void group_listed(Group *g) {
    int k, a;
    g->listed = 0;
    EnterCriticalSection(&g_lock);
    for (k = 0; k < g_state.nsrv && !g->listed; k++) {
        const Server *o = &g_state.srv[k];
        if (o->gone) continue;
        for (a = 0; a < g->n && !g->listed; a++) {
            const Found *m = &g_found[g->member[a]];
            if ((o->port == m->port && (!_wcsicmp(o->host, m->host) || same_host_w(m->name, o->host))) || (m->inst[0] && !strcmp(o->inst, m->inst)) ||
                (!m->inst[0] && m->uuid[0] && !_stricmp(o->gpu_uuid, m->uuid) && o->has_uptime && m->uptime >= 0 &&
                 fabs(now_ms() / 1000.0 - o->uptime - m->uptime) < 10)) {
                g->listed = 1;
                swprintf(g->added_as, 96, L"%s:%d", o->host, o->port);
            }
        }
    }
    LeaveCriticalSection(&g_lock);
    if (g->listed) { g->added = 1; g->checked = 0; }
}

/* ---- remembered servers: [found] key=model|version|inst|uuid|likely|seen|addr;addr;... with each addr
   host,port,tailscale,name,network (separators taken out of the names) */
static void clean_sep(wchar_t *s) { for (; *s; s++) if (*s == L'|' || *s == L';' || *s == L',' || *s == L'=') *s = L' '; }

static void store_save(void) {
    int k, a;
    wchar_t *buf = (wchar_t *)calloc(65536, sizeof(wchar_t)), *o = buf;
    if (!buf) return;
    EnterCriticalSection(&g_flock);
    for (k = 0; k < g_ngroup; k++) {
        const Group *g = &g_group[k];
        const Found *f = &g_found[g->member[g->pref]];
        wchar_t line[1600], m[64], v[32], in[40], u[48];
        if (!g->n) continue;
        utf8_to_w(f->model, m, 64); utf8_to_w(f->version, v, 32); utf8_to_w(f->inst, in, 40); utf8_to_w(f->uuid, u, 48);
        swprintf(line, 1600, L"%s=%s|%s|%s|%s|%d|%lld|", g->key, m, v, in, u, g->likely, g->seen);
        for (a = 0; a < g->n; a++) {
            const Found *x = &g_found[g->member[a]];
            wchar_t one[220], nm[96], nt[48];
            wcscpy(nm, x->name); clean_sep(nm);
            wcscpy(nt, x->net); clean_sep(nt);
            swprintf(one, 220, L"%s%s,%d,%d,%s,%s", a ? L";" : L"", x->host, x->port, x->tailscale, nm, nt);
            if (wcslen(line) + wcslen(one) < 1590) wcscat(line, one);
        }
        if ((o - buf) + (int)wcslen(line) + 2 < 65530) { wcscpy(o, line); o += wcslen(line) + 1; }
    }
    LeaveCriticalSection(&g_flock);
    *o = 0;
    WritePrivateProfileSectionW(L"found", buf, g_ini);
    free(buf);
}

static void store_load(void) {
    wchar_t *buf = (wchar_t *)calloc(65536, sizeof(wchar_t)), *p;
    if (!buf) return;
    GetPrivateProfileSectionW(L"found", buf, 65536, g_ini);
    EnterCriticalSection(&g_flock);
    g_nfound = g_ngroup = 0;
    for (p = buf; *p && g_ngroup < MAX_GROUP; p += wcslen(p) + 1) {
        wchar_t *eq = wcschr(p, L'='), line[1600], *f[7] = { 0 }, *ctx = NULL, *addr, *c2 = NULL;
        Group *g;
        int i;
        if (!eq) continue;
        wcsncpy(line, eq + 1, 1599);
        line[1599] = 0;
        /* fields may be empty: split by hand */
        f[0] = line;
        for (i = 1; i < 7; i++) { wchar_t *bar = wcschr(f[i - 1], L'|'); if (!bar) break; *bar = 0; f[i] = bar + 1; }
        if (i < 7) continue;
        g = &g_group[g_ngroup];
        ZeroMemory(g, sizeof *g);
        wcsncpy(g->key, p, min(95, (int)(eq - p)));
        g->likely = _wtoi(f[4]);
        g->seen = _wtoi64(f[5]);
        g->state = GS_REMEMBERED;
        for (addr = wcstok(f[6], L";", &ctx); addr && g->n < MAX_MEMBER && g_nfound < MAX_FOUND; addr = wcstok(NULL, L";", &ctx)) {
            Found *x = &g_found[g_nfound];
            wchar_t *h[5] = { 0 };
            int j = 0;
            h[0] = addr;
            for (j = 1; j < 5; j++) { wchar_t *cm = wcschr(h[j - 1], L','); if (!cm) break; *cm = 0; h[j] = cm + 1; }
            if (j < 5) continue;
            ZeroMemory(x, sizeof *x);
            wcsncpy(x->host, h[0], 63);
            x->port = _wtoi(h[1]);
            x->tailscale = _wtoi(h[2]);
            wcsncpy(x->name, h[3], 95);
            wcsncpy(x->net, h[4], 47);
            WideCharToMultiByte(CP_UTF8, 0, f[0], -1, x->model, 64, NULL, NULL);
            WideCharToMultiByte(CP_UTF8, 0, f[1], -1, x->version, 32, NULL, NULL);
            WideCharToMultiByte(CP_UTF8, 0, f[2], -1, x->inst, 40, NULL, NULL);
            WideCharToMultiByte(CP_UTF8, 0, f[3], -1, x->uuid, 48, NULL, NULL);
            x->uptime = -1;
            x->group = g_ngroup;
            g->member[g->n++] = g_nfound++;
        }
        (void)c2;
        if (!g->n) continue;
        group_roles(g);
        g_ngroup++;
    }
    LeaveCriticalSection(&g_flock);
    free(buf);
}

/* is this (host, port) a Kindi server? /health first; /v1/models when /health does not say */
static void fingerprint(const wchar_t *host, int port, int ts, const wchar_t *tsname, const wchar_t *netlabel) {
    int status = 0, kindi = 0, k, gi = -1, likely = 0, known = -1;
    JNode *h = get_json(host, port, L"/health", ts ? 2500 : 1000, &status, NULL, 0);
    Found f;
    if (!h || status != 200 || h->type != J_OBJ) { json_free(h); return; }
    ZeroMemory(&f, sizeof f);
    if (json_is(h, "kindi", J_STR)) { kindi = 1; copy_a(f.version, sizeof f.version, json_str(h, "kindi", "")); }
    if (json_get(h, "servers") && !json_get(h, "model")) { kindi = 1; copy_a(f.model, sizeof f.model, "front door"); }
    if (!f.model[0]) copy_a(f.model, sizeof f.model, json_str(h, "model", ""));
    copy_a(f.uuid, sizeof f.uuid, json_str(h, "gpu_uuid", ""));
    copy_a(f.inst, sizeof f.inst, json_str(h, "instance.id", ""));
    copy_a(f.ihost, sizeof f.ihost, json_str(h, "instance.host", ""));
    f.uptime = json_num(h, "uptime_s", -1);
    if (f.uptime >= 0) f.uptime = now_ms() / 1000.0 - f.uptime;   /* kept as its start time: probes are seconds apart */
    {   /* what one server says the same way at every address: its model, context, commit, state time and the last
           request's numbers (the DeepSeek server before 1.0 has no id, no card id and no uptime) */
        JNode *last = json_get(h, "last"), *c;
        snprintf(f.sig, sizeof f.sig, "%s|%g|%s|%s", f.model, json_num(h, "ctx", 0), json_str(h, "commit", ""), json_str(h, "state.since", ""));
        for (c = last && last->type == J_OBJ ? last->child : NULL; c; c = c->next)
            if (c->type == J_NUM && strlen(f.sig) < sizeof f.sig - 24) snprintf(f.sig + strlen(f.sig), sizeof f.sig - strlen(f.sig), "|%g", c->num);
    }
    json_free(h);
    if (!kindi) {
        JNode *m = get_json(host, port, L"/v1/models", ts ? 2500 : 1500, &status, NULL, 0), *first = json_at(json_get(m, "data"), 0);
        if (m && status == 200 && first && !strcmp(json_str(first, "owned_by", ""), "kindi")) {
            kindi = 1;
            if (!f.model[0]) copy_a(f.model, sizeof f.model, json_str(first, "id", ""));
        }
        json_free(m);
    }
    if (!kindi) return;   /* llama.cpp, vLLM and the rest: not listed */
    wcsncpy(f.host, host, 63);
    f.port = port;
    f.tailscale = ts;
    wcsncpy(f.net, netlabel ? netlabel : L"", 47);
    if (tsname && tsname[0]) wcsncpy(f.name, tsname, 95);
    /* its group: an address we know already (a remembered server too); the same instance id; else (a server older
       than 1.0) the same card and start time, the same fingerprint, or the same host name, port and version */
    EnterCriticalSection(&g_flock);
    for (k = 0; k < g_nfound && known < 0; k++) if (g_found[k].port == port && !_wcsicmp(g_found[k].host, host)) known = k;
    for (k = 0; k < g_nfound && gi < 0 && known < 0; k++) {
        const Found *o = &g_found[k];
        if (f.inst[0] || o->inst[0]) { if (!strcmp(o->inst, f.inst)) gi = o->group; continue; }
        if (strcmp(o->model, f.model)) continue;
        if ((f.uuid[0] && !strcmp(o->uuid, f.uuid) && (o->port == port || (f.uptime >= 0 && o->uptime >= 0 && fabs(o->uptime - f.uptime) < 5))) ||
            (!f.uuid[0] && !o->uuid[0] && o->sig[0] && !strcmp(o->sig, f.sig)) ||
            (o->port == port && f.name[0] && o->name[0] && !strcmp(o->version, f.version) && same_host_w(o->name, f.name))) {
            gi = o->group;
            likely = 1;
        }
    }
    if (known >= 0) {   /* the same address again: the same server, or this address now serves another (CHANGED) */
        Found *o = &g_found[known];
        Group *g = &g_group[o->group];
        if (strcmp(o->model, f.model)) { wchar_t m[64]; utf8_to_w(f.model, m, 64); swprintf(g->note, 96, L"now %s", m); g->state = GS_CHANGED; }
        else if (o->inst[0] && f.inst[0] && strcmp(o->inst, f.inst)) { wcscpy(g->note, L"restarted"); g->state = GS_CHANGED; }
        else if (g->state != GS_CHANGED || !g->seen_scan) g->state = GS_ONLINE;
        if (!f.name[0]) wcscpy(f.name, o->name);
        f.group = o->group;
        f.role = o->role;
        *o = f;
        g->seen_scan = 1;
        g->seen = (long long)time(NULL);
        group_roles(g);
        LeaveCriticalSection(&g_flock);
        group_listed(g);
        if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
        return;
    }
    LeaveCriticalSection(&g_flock);
    /* a name: the overlay's, or the LAN's when DNS knows it (once per server: a lookup that fails can take seconds) */
    if (!f.name[0] && gi < 0) {
        struct sockaddr_in sa;
        wchar_t node[NI_MAXHOST];
        int ok;
        ZeroMemory(&sa, sizeof sa);
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = htonl(ip_of(host, &ok));
        if (ok && GetNameInfoW((struct sockaddr *)&sa, sizeof sa, node, NI_MAXHOST, NULL, 0, NI_NAMEREQD) == 0) wcsncpy(f.name, node, 95);
    }
    EnterCriticalSection(&g_flock);
    if (g_nfound < MAX_FOUND && (gi >= 0 || g_ngroup < MAX_GROUP)) {
        Group *g;
        if (gi < 0) {
            gi = g_ngroup++;
            ZeroMemory(&g_group[gi], sizeof(Group));
            g_group[gi].checked = 1;
            swprintf(g_group[gi].key, 96, L"%s:%d", host, port);
        }
        g = &g_group[gi];
        f.group = gi;
        g_found[g_nfound] = f;
        if (g->n < MAX_MEMBER) g->member[g->n++] = g_nfound;
        g_nfound++;
        g->likely |= likely;
        g->seen_scan = 1;
        g->seen = (long long)time(NULL);
        if (g->state != GS_CHANGED) g->state = GS_ONLINE;
        group_roles(g);
        LeaveCriticalSection(&g_flock);
        group_listed(g);
    } else LeaveCriticalSection(&g_flock);
    if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
}

/* the remembered servers, checked again when the panel opens: GET /health on each address in turn (the chosen one
   first) until one answers, one request at a time. ONLINE; CHANGED (another instance id: restarted; another model);
   OFFLINE (no address answers). */
static DWORD WINAPI validate_thread(void *arg) {
    int k;
    (void)arg;
    for (k = 0; k < MAX_GROUP; k++) {
        Found mem[MAX_MEMBER];
        int n = 0, a, order[MAX_MEMBER], state = GS_OFFLINE, nn = 0;
        wchar_t note[96] = L"";
        char inst[40] = "", model[64] = "";
        EnterCriticalSection(&g_flock);
        if (k >= g_ngroup || g_scan_running) { LeaveCriticalSection(&g_flock); break; }
        n = g_group[k].n;
        for (a = 0; a < n; a++) mem[a] = g_found[g_group[k].member[a]];
        order[nn++] = g_group[k].pref;
        for (a = 0; a < n; a++) if (a != g_group[k].pref) order[nn++] = a;
        g_group[k].state = GS_CHECKING;
        LeaveCriticalSection(&g_flock);
        if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
        for (a = 0; a < nn && state == GS_OFFLINE; a++) {
            const Found *x = &mem[order[a]];
            int status = 0;
            JNode *h = get_json(x->host, x->port, L"/health", x->tailscale ? 2500 : 1000, &status, NULL, 0);
            if (h && status == 200 && h->type == J_OBJ) {
                copy_a(inst, sizeof inst, json_str(h, "instance.id", ""));
                copy_a(model, sizeof model, json_str(h, "model", x->model));
                if (json_get(h, "servers") && !json_get(h, "model")) copy_a(model, sizeof model, "front door");
                state = GS_ONLINE;
                if (strcmp(model, x->model)) { wchar_t m[64]; utf8_to_w(model, m, 64); swprintf(note, 96, L"now %s", m); state = GS_CHANGED; }
                else if (x->inst[0] && inst[0] && strcmp(inst, x->inst)) { wcscpy(note, L"restarted"); state = GS_CHANGED; }
            }
            json_free(h);
        }
        EnterCriticalSection(&g_flock);
        if (k < g_ngroup) {
            Group *g = &g_group[k];
            g->state = state;
            wcscpy(g->note, note);
            if (state != GS_OFFLINE) {
                g->seen = (long long)time(NULL);
                for (a = 0; a < g->n; a++) { copy_a(g_found[g->member[a]].model, 64, model); if (inst[0]) copy_a(g_found[g->member[a]].inst, 40, inst); }
            }
        }
        LeaveCriticalSection(&g_flock);
        if (k < g_ngroup) group_listed(&g_group[k]);
        if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
    }
    store_save();
    InterlockedExchange(&g_validating, 0);
    if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
    return 0;
}

static void validate_start(void) {
    HANDLE th;
    if (g_scan_running || InterlockedExchange(&g_validating, 1)) return;
    th = CreateThread(NULL, 0, validate_thread, NULL, 0, NULL);
    if (th) CloseHandle(th); else InterlockedExchange(&g_validating, 0);
}

static DWORD WINAPI scan_thread(void *arg) {
    ScanJob *job = (ScanJob *)arg;
    Target *t = (Target *)calloc(SCAN_HOSTS, sizeof(Target));
    int ports[SCAN_PORTS], np, n = 0, nnt, npeers = 0, k, found_open = 0, grp, nl, nlan = 0;
    long long t_http = 0;
    ULONG own[32];
    int nown = 0;
    long long t0 = now_ms();
    np = parse_ports(job->ports, ports, SCAN_PORTS);
    if (!t || !np) { scan_status(L"Type the ports to scan, for example 8080-8120."); goto done; }
    nown = own_addresses(own, 32);
    /* the networks that are on: LAN-like first (a short wait), then the overlays (a longer wait) */
    for (nl = 0; nl < job->nnet; nl++) {
        const Net *nt = &job->net[nl];
        wchar_t spec[200], *tok, *ctx = NULL;
        if (!nt->on || !nt->present || nt->kind == NK_TAILSCALE || nt->kind == NK_OVERLAY) continue;
        wcscpy(spec, nt->spec);
        for (tok = wcstok(spec, L", ;", &ctx); tok; tok = wcstok(NULL, L", ;", &ctx)) n = add_range(t, n, tok, 0, nl, own, nown);
    }
    nlan = nnt = n;
    for (nl = 0; nl < job->nnet; nl++) {
        const Net *nt = &job->net[nl];
        wchar_t spec[200], *tok, *ctx = NULL;
        if (!nt->on || !nt->present) continue;
        if (nt->kind == NK_TAILSCALE) n = tailscale_targets(t, n, nl, own, nown, &npeers);
        else if (nt->kind == NK_OVERLAY) {
            wcscpy(spec, nt->spec);
            for (tok = wcstok(spec, L", ;", &ctx); tok; tok = wcstok(NULL, L", ;", &ctx)) n = add_range(t, n, tok, 1, nl, own, nown);
        }
    }
    if (!n) { scan_status(L"Nothing to scan: turn on a network or add one."); goto done; }
    /* connect to every (host, port) pair, SCAN_SOCKETS at a time; LAN hosts answer in a few ms, overlay peers slower */
    {
      for (grp = 0; grp < 2 && !g_scan_stop; grp++) {   /* the LAN first, then the overlays: one wait each */
        int base = grp ? nnt : 0, cnt = grp ? n - nnt : nnt, total = cnt * np, done_pairs = 0;
        int idx = 0;
        while (idx < total && !g_scan_stop) {
            SOCKET sk[SCAN_SOCKETS];
            WSAPOLLFD pf[SCAN_SOCKETS];
            int pair[SCAN_SOCKETS], m = 0, ts = 0;
            while (m < SCAN_SOCKETS && idx < total) {
                const Target *h = &t[base + idx % cnt];   /* port by port: each host gets one attempt at a time */
                struct sockaddr_in sa;
                u_long nb = 1;
                SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
                if (s == INVALID_SOCKET) break;
                ioctlsocket(s, FIONBIO, &nb);
                ZeroMemory(&sa, sizeof sa);
                sa.sin_family = AF_INET;
                sa.sin_port = htons((u_short)ports[idx / cnt]);
                sa.sin_addr.s_addr = htonl(h->ip);
                connect(s, (struct sockaddr *)&sa, sizeof sa);
                ts |= h->ts;
                sk[m] = s;
                pf[m].fd = s;
                pf[m].events = POLLWRNORM;
                pf[m].revents = 0;
                pair[m] = (base + idx % cnt) * SCAN_PORTS + idx / cnt;
                m++;
                idx++;
            }
            if (!m) break;
            {   /* wait until every socket is done or the timeout passes */
                long long until = now_ms() + (ts ? 900 : 200);
                int left = m;
                while (left > 0 && now_ms() < until) {
                    int r = WSAPoll(pf, (ULONG)m, (INT)(until - now_ms()));
                    int q;
                    if (r <= 0) break;
                    for (q = 0, left = 0; q < m; q++) {
                        if (pf[q].fd == INVALID_SOCKET) continue;
                        if (pf[q].revents & (POLLERR | POLLHUP)) { pf[q].fd = INVALID_SOCKET; continue; }   /* refused */
                        if (pf[q].revents & POLLWRNORM) {
                            int err = 0, len = sizeof err;
                            getsockopt(sk[q], SOL_SOCKET, SO_ERROR, (char *)&err, &len);
                            if (!err) pair[q] = -1 - pair[q];   /* open: closed now, asked over HTTP after this batch */
                            pf[q].fd = INVALID_SOCKET;
                            continue;
                        }
                        left++;
                    }
                }
            }
            for (k = 0; k < m; k++) closesocket(sk[k]);
            for (k = 0; k < m && !g_scan_stop; k++) {
                if (pair[k] >= 0) continue;
                {
                    int p = -1 - pair[k];
                    const Target *h = &t[p / SCAN_PORTS];
                    long long t1 = now_ms();
                    wchar_t host[64];
                    swprintf(host, 64, L"%lu.%lu.%lu.%lu", h->ip >> 24, (h->ip >> 16) & 255, (h->ip >> 8) & 255, h->ip & 255);
                    found_open++;
                    fingerprint(host, ports[p % SCAN_PORTS], h->ts, h->name, job->net[h->net].label);
                    t_http += now_ms() - t1;
                }
            }
            done_pairs = idx;
            EnterCriticalSection(&g_flock);
            k = g_ngroup;
            LeaveCriticalSection(&g_flock);
            scan_status(L"Scanning port %d of %d on %d %s hosts: %d open, %d Kindi server%s listed below",
                        min(np, done_pairs / max(cnt, 1) + 1), np, cnt, grp ? L"overlay" : L"LAN", found_open, k, k == 1 ? L"" : L"s");
        }
      }
        EnterCriticalSection(&g_flock);
        for (k = 0; k < g_ngroup; k++) if (!g_group[k].seen_scan && !g_scan_stop) g_group[k].state = GS_OFFLINE;   /* not found again */
        k = 0;
        for (grp = 0; grp < g_ngroup; grp++) k += g_group[grp].seen_scan;
        LeaveCriticalSection(&g_flock);
        if (!g_scan_stop) {
            wchar_t v[32];
            g_scan_last = (long long)time(NULL);
            swprintf(v, 32, L"%lld", g_scan_last);
            WritePrivateProfileStringW(L"monitor", L"scan_last", v, g_ini);
        }
        scan_status(L"%s: %d Kindi server%s answered. %d host%s (%d LAN, %d overlay%s), %d open port%s, %.0f s.",
                    g_scan_stop ? L"Stopped" : L"Done", k, k == 1 ? L"" : L"s", n, n == 1 ? L"" : L"s", nlan, n - nlan,
                    npeers < 0 && n == nlan ? L"" : L"", found_open, found_open == 1 ? L"" : L"s", (now_ms() - t0) / 1000.0);
        remember(L"network scan: %.0f s (%.0f s of it HTTP), %d hosts, %d Kindi servers", (now_ms() - t0) / 1000.0, t_http / 1000.0, n, k);
    }
done:
    free(t);
    free(job);
    store_save();
    InterlockedExchange(&g_scan_done, 1);
    InterlockedExchange(&g_scan_running, 0);
    if (g_main) PostMessageW(g_main, WM_DATA, 0, 0);
    return 0;
}

/* networks, ports, schedule and the remembered servers: read once from monitor.ini */
static void scan_settings_load(void) {
    wchar_t v[32];
    if (g_scan_loaded) return;
    g_scan_loaded = 1;
    GetPrivateProfileStringW(L"monitor", L"scan_ports", L"8080-8120", g_ed_text[ED_PORTS], 128, g_ini);
    g_scan_every_h = ini_int(L"scan_every_h", 0);
    GetPrivateProfileStringW(L"monitor", L"scan_last", L"0", v, 32, g_ini);
    g_scan_last = _wtoi64(v);
    nets_detect();
    store_load();
}

static void ed_sync(void) {   /* the live edit controls' text into g_ed_text */
    int k;
    for (k = 0; k < ED_N; k++) if (g_ed[k]) GetWindowTextW(g_ed[k], g_ed_text[k], 200);
}

static void scan_start(void) {
    ScanJob *job;
    HANDLE th;
    int k;
    if (g_scan_running) return;
    scan_settings_load();
    ed_sync();
    job = (ScanJob *)calloc(1, sizeof *job);
    if (!job) return;
    wcsncpy(job->ports, g_ed_text[ED_PORTS], 127);
    memcpy(job->net, g_net, sizeof g_net);
    job->nnet = g_nnet;
    WritePrivateProfileStringW(L"monitor", L"scan_ports", job->ports, g_ini);
    EnterCriticalSection(&g_flock);
    for (k = 0; k < g_ngroup; k++) g_group[k].seen_scan = 0;
    LeaveCriticalSection(&g_flock);
    g_scan_stop = 0;
    g_scan_done = 0;
    InterlockedExchange(&g_scan_running, 1);
    scan_status(L"Starting the scan...");
    th = CreateThread(NULL, 0, scan_thread, job, 0, NULL);
    if (th) CloseHandle(th); else { InterlockedExchange(&g_scan_running, 0); free(job); }
}

/* the schedule (off by default): called on every poll */
static void scan_schedule(void) {
    if (!g_scan_loaded) {
        if (ini_int(L"scan_every_h", 0) <= 0) return;   /* nothing scheduled: nothing read */
        scan_settings_load();
    }
    if (g_scan_every_h > 0 && !g_scan_running && !g_validating && (long long)time(NULL) - g_scan_last >= (long long)g_scan_every_h * 3600) scan_start();
}

/* ADD SELECTED: the chosen address of each checked server goes to [servers] in monitor.ini */
static void scan_add(void) {
    int k, added = 0;
    EnterCriticalSection(&g_flock);
    for (k = 0; k < g_ngroup; k++) {
        Group *g = &g_group[k];
        Found *f = &g_found[g->member[g->pref]];
        wchar_t key[128], val[96], base[96], *p;
        if (g->added || !g->checked) continue;
        wcsncpy(base, f->name[0] ? f->name : f->host, 95);
        base[95] = 0;
        if (f->name[0] && (p = wcschr(base, L'.')) != NULL) *p = 0;   /* name.lan -> name */
        for (p = base; *p; p++) if (*p == L'=' || *p == L'[' || *p == L']' || *p == L' ' || *p == L';') *p = L'-';
        swprintf(key, 128, L"%s_%d", base, f->port);
        swprintf(val, 96, L"%s:%d", f->host, f->port);
        WritePrivateProfileStringW(L"servers", key, val, g_ini);
        g->added = 1;
        g->checked = 0;
        swprintf(g->added_as, 96, L"%s:%d", f->host, f->port);
        added++;
    }
    LeaveCriticalSection(&g_flock);
    if (added) {
        remember(L"added %d server%s from the network scan", added, added == 1 ? L"" : L"s");
        InterlockedExchange(&g_want_discover, 1);
        SetEvent(g_wake);
    }
}

/* networks: add, rename, remove */
static void net_add(void) {
    Net *n;
    ed_sync();
    if (!g_ed_text[ED_NSPEC][0] || g_nnet >= MAX_NET) return;
    n = &g_net[g_nnet];
    ZeroMemory(n, sizeof *n);
    swprintf(n->key, 64, L"user:%lld", (long long)time(NULL) * 100 + g_nnet);
    wcsncpy(n->label, g_ed_text[ED_NLABEL][0] ? g_ed_text[ED_NLABEL] : g_ed_text[ED_NSPEC], 47);
    wcsncpy(n->spec, g_ed_text[ED_NSPEC], 199);
    clean_sep(n->label);
    for (wchar_t *p = n->spec; *p; p++) if (*p == L'|') *p = L' ';
    n->kind = NK_USER;
    n->on = n->present = 1;
    g_nnet++;
    nets_save();
    g_ed_text[ED_NLABEL][0] = g_ed_text[ED_NSPEC][0] = 0;
    if (g_ed[ED_NLABEL]) SetWindowTextW(g_ed[ED_NLABEL], L"");
    if (g_ed[ED_NSPEC]) SetWindowTextW(g_ed[ED_NSPEC], L"");
}

static void net_rename_commit(void) {
    ed_sync();
    if (g_rename >= 0 && g_rename < g_nnet && g_ed_text[ED_RENAME][0]) {
        wcsncpy(g_net[g_rename].label, g_ed_text[ED_RENAME], 47);
        g_net[g_rename].label[47] = 0;
        clean_sep(g_net[g_rename].label);
        nets_save();
    }
    g_rename = -1;
}

/* a small rounded label: NEW, ADDED, LISTED, CHANGED */
static int pill(HDC dc, int right, int y, COLORREF c, const wchar_t *t) {
    int w = text_w(dc, F->label, t) + (int)wcslen(t) * D(1) + D(16), h = D(18), old;
    HBRUSH br = CreateSolidBrush(RGB(GetRValue(c) / 5, GetGValue(c) / 5, GetBValue(c) / 5));
    HPEN pen = CreatePen(PS_SOLID, 1, c);
    HGDIOBJ ob = SelectObject(dc, br), op = SelectObject(dc, pen);
    RoundRect(dc, right - w, y, right, y + h, h, h);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(br);
    DeleteObject(pen);
    old = SetTextCharacterExtra(dc, D(1));
    text_at(dc, F->label, c, right - w + D(8), y + (h - D(13)) / 2, t);
    SetTextCharacterExtra(dc, old);
    return w;
}

/* a check box in the Monitor's look: a lime square with a tick when on, an outline when off, dim when disabled */
static void check_box(HDC dc, int x, int y, int on, int enabled) {
    int s = D(16);
    if (on) {
        HPEN pen = CreatePen(PS_SOLID, max(2, D(2)), INK);
        HGDIOBJ op;
        POINT p[3];
        fill(dc, x, y, x + s, y + s, enabled ? LIME : DIM);
        op = SelectObject(dc, pen);
        p[0].x = x + D(3); p[0].y = y + D(8);
        p[1].x = x + D(7); p[1].y = y + D(12);
        p[2].x = x + D(13); p[2].y = y + D(4);
        Polyline(dc, p, 3);
        SelectObject(dc, op);
        DeleteObject(pen);
    } else {
        fill(dc, x, y, x + s, y + s, enabled ? GREY : EDGE);
        fill(dc, x + 1, y + 1, x + s - 1, y + s - 1, INK);
    }
}

/* a text field drawn in the Monitor's look; the real edit control sits on its inner rectangle (live window) */
static void field(HDC dc, int x, int y, int w, int which, const wchar_t *hint) {
    RECT r;
    const wchar_t *text = g_ed_text[which];
    fill(dc, x, y, x + w, y + D(26), EDGE);
    fill(dc, x + 1, y + 1, x + w - 1, y + D(26) - 1, PANEL);
    SetRect(&r, x + D(8), y + D(5), x + w - D(6), y + D(5) + D(17));
    if (r.top >= g_clip_top && r.bottom <= g_clip_bottom) g_ed_rect[which] = r; else SetRectEmpty(&g_ed_rect[which]);
    box_add(x, y, x + w, y + D(26), hint);
    g_ed_hint[which] = hint;
    {   /* the text itself (in a picture the edit control is not there) */
        int keep = g_nbox;
        text_fit(dc, F->body, text[0] ? PAPER : DIM, r.left, r.top - D(1), r.right - r.left, text[0] ? text : hint);
        g_nbox = keep;   /* inside its own field box: not a second box */
    }
}

/* a word that acts as a button (RENAME, REMOVE, OWN ADDRESS): tiny, cyan, right-aligned at right */
static int link_right(HDC dc, int right, int y, const wchar_t *t, int what, int index) {
    int old = SetTextCharacterExtra(dc, D(1)), w = text_w(dc, F->label, t) + (int)wcslen(t) * D(1);
    text_at(dc, F->label, CYAN, right - w, y, t);
    SetTextCharacterExtra(dc, old);
    add_dhit(right - w - D(4), y - D(3), right + D(4), y + D(16), what, index);
    return w;
}

static void ago(wchar_t *out, int cap, long long when) {
    long long d = (long long)time(NULL) - when;
    if (when <= 0) wcsncpy(out, L"never", cap);
    else if (d < 90) wcsncpy(out, L"just now", cap);
    else if (d < 5400) swprintf(out, cap, L"%lld min ago", d / 60);
    else if (d < 172800) swprintf(out, cap, L"%lld h ago", d / 3600);
    else swprintf(out, cap, L"%lld days ago", d / 86400);
}

static int draw_scan(HDC mem, int x, int y, int w, const State *st) {
    int y0 = y, k, nsel = 0, nnew = 0;
    wchar_t t[240], a1[48];
    (void)st;
    scan_settings_load();
    ed_sync();
    text_at(mem, F->light, PAPER, x, y, L"Find servers on the network");
    y += D(34);
    text_fit(mem, F->tiny, GREY, x, y, w, L"Kindi servers on the networks below. Gentle: a few connections at a time, then GET /health on each open port.");
    y += D(26);
    /* NETWORKS: every subnet of this PC, the overlays, and the user's own; check, rename, remove, add */
    label_at(mem, x, y, GREY, L"Networks");
    y += D(22);
    for (k = 0; k < g_nnet; k++) {
        const Net *n = &g_net[k];
        int lw, rw = 0;
        const wchar_t *kind = n->kind == NK_LAN ? L"this PC's network" : n->kind == NK_VIRTUAL ? L"WSL / Hyper-V / VM switch" :
                              n->kind == NK_TAILSCALE ? L"Tailscale overlay (peers from tailscale.exe)" : n->kind == NK_OVERLAY ? L"overlay" : L"added";
        if (!n->present) continue;   /* an adapter that is not up now */
        check_box(mem, x, y + D(2), n->on, 1);
        add_dhit(x - D(2), y, x + D(20), y + D(20), H_NET_TOGGLE, k);
        if (n->kind == NK_USER) rw += link_right(mem, x + w, y + D(3), L"remove", H_NET_REMOVE, k) + D(14);
        if (g_rename != k) rw += link_right(mem, x + w - rw, y + D(3), L"rename", H_NET_RENAME, k) + D(14);
        if (g_rename == k) {
            field(mem, x + D(24), y - D(3), min(D(220), w - D(24) - rw), ED_RENAME, L"name");
            lw = min(D(220), w - D(24) - rw) + D(10);
        } else {
            lw = text_fit(mem, F->body, n->on ? PAPER : GREY, x + D(24), y, min(D(220), w - D(24) - rw), n->label) + D(12);
            add_dhit(x + D(24), y, x + D(24) + lw, y + D(20), H_NET_TOGGLE, k);
        }
        swprintf(t, 240, L"%s   %s", n->kind == NK_TAILSCALE ? L"" : n->spec, kind);
        text_fit(mem, F->tiny, n->on ? GREY : DIM, x + D(24) + lw, y + D(3), w - D(24) - lw - rw, n->kind == NK_TAILSCALE ? kind : t);
        y += D(26);
    }
    {   /* add a network: a label and its addresses */
        int lw = min(D(170), w / 3), bw = D(130), sw = w - lw - bw - D(16);
        field(mem, x, y, lw, ED_NLABEL, L"label, e.g. Office");
        field(mem, x + lw + D(8), y, sw, ED_NSPEC, L"10.0.5.0/24, 10.0.6.10-40, host names");
        dbutton(mem, x + w - bw, y - D(2), bw, D(30), L"ADD NETWORK", 1, H_NET_ADD, 0);
        y += D(40);
    }
    /* ports and the schedule */
    {
        int lw = label_at(mem, x, y + D(6), GREY, L"Ports") + D(10), bw = D(170);
        field(mem, x + lw, y, min(D(160), w - lw - bw - D(16)), ED_PORTS, L"8080-8120");
        swprintf(t, 240, L"AUTO SCAN: %s", g_scan_every_h ? (g_scan_every_h == 1 ? L"1 H" : g_scan_every_h == 6 ? L"6 H" : L"24 H") : L"OFF");
        dbutton(mem, x + w - bw, y - D(2), bw, D(30), t, 1, H_SCAN_EVERY, 0);
        y += D(40);
    }
    /* scan / stop, and what the scan is doing */
    dbutton(mem, x, y, D(110), D(30), g_scan_running ? L"SCANNING" : L"SCAN", !g_scan_running, H_SCAN_GO, 0);
    dbutton(mem, x + D(118), y, D(80), D(30), L"STOP", g_scan_running != 0, H_SCAN_STOP, 0);
    ago(a1, 48, g_scan_last);
    EnterCriticalSection(&g_flock);
    if (g_scan_running || g_scan_done) wcscpy(t, g_scan_status);
    else if (g_validating) swprintf(t, 240, L"Checking the remembered servers...   Last scanned %s.", a1);
    else swprintf(t, 240, L"Last scanned %s. SCAN looks for new servers; the remembered ones were checked when this opened.", a1);
    LeaveCriticalSection(&g_flock);
    text_fit(mem, F->tiny, g_scan_running ? LIME : GREY, x + D(212), y + D(8), w - D(212), t);
    y += D(44);
    hline(mem, x, x + w, y, EDGE);
    y += D(6);
    /* the servers: one row each, however many addresses answered for it; "+N addresses" opens the list */
    EnterCriticalSection(&g_flock);
    for (k = 0; k < g_ngroup; k++) {
        const Group *g = &g_group[k];
        const Found *f = &g_found[g->member[g->pref]];
        wchar_t name[96], model[64], ver[40], addr[160], when[48];
        int rx = x + w, c2 = x + D(34) + (w - D(34)) * 42 / 100, rh = D(46), a, pw, aw;
        COLORREF sc = g->state == GS_OFFLINE ? RED : g->state == GS_CHANGED ? AMBER : g->state == GS_ONLINE ? LIME : GREY;
        if (g->expanded && g->n > 1) rh += D(8) + (g->n - 1 + (g->likely ? 1 : 0)) * D(18);
        if (k % 2) fill(mem, x, y, x + w, y + rh, RGB(13, 13, 13));
        check_box(mem, x + D(8), y + D(8), g->checked || g->added, !g->added);
        /* the pills: NEW, ADDED (by this scan) or LISTED (listed before); CHANGED before them */
        pw = pill(mem, rx, y + D(6), g->listed ? GREY : g->added ? CYAN : LIME, g->listed ? L"LISTED" : g->added ? L"ADDED" : L"NEW");
        if (g->state == GS_CHANGED) pw += D(6) + pill(mem, rx - pw - D(6), y + D(6), AMBER, L"CHANGED");
        /* under the pills: online / offline / checking, and when it last answered */
        ago(when, 48, g->seen);
        if (g->state == GS_ONLINE) wcscpy(t, L"online");
        else if (g->state == GS_OFFLINE) swprintf(t, 240, L"offline, seen %s", when);
        else if (g->state == GS_CHANGED) swprintf(t, 240, L"%s", g->note);
        else if (g->state == GS_CHECKING) wcscpy(t, L"checking...");
        else swprintf(t, 240, L"seen %s", when);
        dot(mem, rx - text_w(mem, F->tiny, t) - D(10), y + D(33), D(3), sc);
        text_right(mem, F->tiny, sc == GREY ? GREY : sc, rx, y + D(26), t);
        pw = max(pw, text_w(mem, F->tiny, t) + D(16));
        /* the host, its address and its network, and how many more addresses answered for the same server */
        wcsncpy(name, f->name[0] ? f->name : f->host, 95);
        name[95] = 0;
        if (f->name[0] && wcschr(name, L'.')) *wcschr(name, L'.') = 0;
        text_fit(mem, F->body, g->added ? GREY : PAPER, x + D(34), y + D(4), c2 - x - D(34) - D(12), name);
        swprintf(addr, 160, L"%s:%d  on %s", f->host, f->port, f->net[0] ? f->net : (f->tailscale ? L"Tailscale" : L"LAN"));
        aw = text_fit(mem, F->tiny, GREY, x + D(34), y + D(24), c2 - x - D(34) - D(12) - D(90), addr);
        if (g->n > 1) {
            int cx = x + D(34) + aw + D(10), cw;
            swprintf(t, 240, L"+%d address%s %s", g->n - 1, g->n == 2 ? L"" : L"es", g->expanded ? L"\x25B4" : L"\x25BE");
            cw = text_fit(mem, F->tiny, CYAN, cx, y + D(24), max(0, c2 - cx - D(8)), t);
            if (cw) add_dhit(cx - D(4), y + D(20), cx + cw + D(4), y + D(40), H_SCAN_EXPAND, k);   /* before the row: it wins */
        }
        /* the model and the Kindi version */
        utf8_to_w(f->model, model, 64);
        text_fit(mem, F->body, g->added ? GREY : PAPER, c2, y + D(4), rx - pw - D(12) - c2, model);
        if (f->version[0]) { utf8_to_w(f->version, ver, 40); swprintf(t, 240, L"Kindi %s", ver); text_fit(mem, F->tiny, GREY, c2, y + D(24), rx - pw - D(12) - c2, t); }
        else text_fit(mem, F->tiny, DIM, c2, y + D(24), rx - pw - D(12) - c2, L"Kindi version not reported");
        /* opened: every other address, what it is, and "own address" to correct the guess */
        if (g->expanded && g->n > 1) {
            int ly = y + D(46);
            if (g->likely) {
                text_fit(mem, F->tiny, AMBER, x + D(46), ly, w - D(46), L"likely the same server (a server before Kindi 1.0 sends no id; matched by its card, start time and numbers)");
                ly += D(18);
            }
            for (a = 0; a < g->n; a++) {
                const Found *o = &g_found[g->member[a]];
                int lw = 0;
                if (a == g->pref) continue;
                if (!o->inst[0]) lw = link_right(mem, x + w, ly, L"own address", H_SCAN_MARK, k * MAX_MEMBER + a) + D(12);
                swprintf(t, 240, L"%s:%d   on %s%s%s   %s", o->host, o->port, o->net[0] ? o->net : (o->tailscale ? L"Tailscale" : L"LAN"),
                         o->name[0] ? L"   " : L"", o->name, o->role == ROLE_RELAY ? L"relay (forwards to the address above)" : L"another address of the same machine");
                text_fit(mem, F->tiny, o->role == ROLE_RELAY ? CYAN : GREY, x + D(46), ly, w - D(46) - lw, t);
                ly += D(18);
            }
        }
        if (!g->added) { add_dhit(x, y, x + w, y + D(46), H_SCAN_ROW, k); nnew++; nsel += g->checked; }
        y += rh;
    }
    LeaveCriticalSection(&g_flock);
    if (!g_ngroup) { text_fit(mem, F->body, GREY, x, y + D(10), w, g_scan_done ? L"No Kindi server answered on these networks and ports." : L"No server remembered yet: press SCAN."); y += D(40); }
    hline(mem, x, x + w, y + D(4), EDGE);
    y += D(16);
    swprintf(t, 240, L"ADD SELECTED (%d)", nsel);
    dbutton(mem, x, y, D(170), D(30), t, nsel > 0, H_SCAN_ADD, 0);
    swprintf(t, 240, L"ADD ALL NEW (%d)", nnew);
    dbutton(mem, x + D(178), y, D(160), D(30), t, nnew > 0, H_SCAN_ALL, 0);
    if (x + D(346) + D(90) <= x + w) dbutton(mem, x + w - D(90), y, D(90), D(30), L"CLOSE", 1, H_SCAN_CLOSE, 0);
    else { y += D(38); dbutton(mem, x, y, D(90), D(30), L"CLOSE", 1, H_SCAN_CLOSE, 0); }
    y += D(42);
    return y - y0;
}

/* the edit controls follow the fields of the last paint; Enter acts (scan, rename, add the network), Esc cancels */
static LRESULT CALLBACK scan_edit_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR ref) {
    (void)ref;
    if (msg == WM_KEYDOWN && (wp == VK_RETURN || wp == VK_ESCAPE)) {
        if (hwnd == g_ed[ED_RENAME]) { if (wp == VK_RETURN) net_rename_commit(); else g_rename = -1; }
        else if (wp == VK_RETURN && (hwnd == g_ed[ED_NLABEL] || hwnd == g_ed[ED_NSPEC])) net_add();
        else if (wp == VK_RETURN) scan_start();
        SetFocus(GetParent(hwnd));
        InvalidateRect(GetParent(hwnd), NULL, FALSE);
        return 0;
    }
    if (msg == WM_CHAR && (wp == L'\r' || wp == L'\n' || wp == 27)) return 0;
    if (msg == WM_KILLFOCUS && hwnd == g_ed[ED_RENAME] && g_rename >= 0) { net_rename_commit(); InvalidateRect(GetParent(hwnd), NULL, FALSE); }
    if (msg == WM_NCDESTROY) RemoveWindowSubclass(hwnd, scan_edit_proc, id);
    return DefSubclassProc(hwnd, msg, wp, lp);
}

static int g_ed_focus = -1;   /* the field that takes the focus at the next paint (rename) */

static void scan_edits_place(HWND dash) {
    int k;
    for (k = 0; k < ED_N; k++) {
        RECT r = g_ed_rect[k];
        int show = g_view_scan && !g_wsl_view && !IsRectEmpty(&r);
        if (!g_ed[k] && show) {
            g_ed[k] = CreateWindowExW(0, L"EDIT", g_ed_text[k], WS_CHILD | ES_AUTOHSCROLL | WS_TABSTOP, 0, 0, 10, 10, dash, NULL, g_inst, NULL);
            SetWindowSubclass(g_ed[k], scan_edit_proc, 1, 0);
            if (g_ed_hint[k]) SendMessageW(g_ed[k], EM_SETCUEBANNER, TRUE, (LPARAM)g_ed_hint[k]);
        }
        if (!g_ed[k]) continue;
        if (show) {
            SendMessageW(g_ed[k], WM_SETFONT, (WPARAM)g_fd.body, FALSE);
            SetWindowPos(g_ed[k], NULL, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW);
            if (g_ed_focus == k) { SetFocus(g_ed[k]); SendMessageW(g_ed[k], EM_SETSEL, 0, -1); g_ed_focus = -1; }
        } else ShowWindow(g_ed[k], SW_HIDE);
    }
}

static void scan_open(void) {
    g_view_scan = 1;
    g_wsl_view = 0;
    g_main_scroll = 0;
    open_dash();
    scan_settings_load();
    validate_start();   /* the remembered servers: online, offline or changed */
    InvalidateRect(g_dash, NULL, FALSE);
}

static void remove_server(HWND hwnd, int index) {
    wchar_t q[160], buf[2048], *p, want[96], key[96];
    snapshot(g_snap);
    if (index < 0 || index >= g_snap->nsrv || g_snap->srv[index].source != SRC_MANUAL) return;
    swprintf(q, 160, L"Remove %s:%d from the monitor?", g_snap->srv[index].host, g_snap->srv[index].port);
    if (MessageBoxW(hwnd, q, L"Kindi Monitor", MB_OKCANCEL | MB_ICONQUESTION) != IDOK) return;
    /* the [servers] entry with this host:port, whatever its name */
    swprintf(want, 96, L"%s:%d", g_snap->srv[index].host, g_snap->srv[index].port);
    GetPrivateProfileSectionW(L"servers", buf, 2048, g_ini);
    for (p = buf; *p; p += wcslen(p) + 1) {
        wchar_t *eq = wcschr(p, L'=');
        if (eq && !_wcsicmp(eq + 1, want)) {
            int n = min(95, (int)(eq - p));
            wcsncpy(key, p, n);
            key[n] = 0;
            WritePrivateProfileStringW(L"servers", key, NULL, g_ini);
        }
    }
    EnterCriticalSection(&g_lock);
    g_state.srv[index].gone = 1;
    LeaveCriticalSection(&g_lock);
    remember(L"removed %s:%d", g_snap->srv[index].host, g_snap->srv[index].port);
    g_selected = 0;
}

/* Clear peaks: one server (index) or all (-1); the worker zeroes them at its next merge, the paint at once */
static void clear_peaks(HWND hwnd, int index) {
    int i;
    wchar_t host[64] = L"";
    int port = 0;
    EnterCriticalSection(&g_lock);
    for (i = 0; i < g_state.nsrv; i++)
        if (index < 0 || i == index) { g_state.srv[i].clear_peaks = 1; g_state.srv[i].max_w = g_state.srv[i].max_r = 0; }
    if (index >= 0 && index < g_state.nsrv) { wcscpy(host, g_state.srv[index].host); port = g_state.srv[index].port; }
    LeaveCriticalSection(&g_lock);
    if (index >= 0) remember(L"cleared the peaks of %s:%d", host, port);
    else {
        EnterCriticalSection(&g_lock);
        g_fleet_max_w = g_fleet_max_r = 0;   /* and the fleet's */
        WritePrivateProfileStringW(L"peaks", L"fleet", NULL, g_ini);
        LeaveCriticalSection(&g_lock);
        remember(L"cleared the peaks of every server");
    }
    SetEvent(g_wake);
    InvalidateRect(hwnd, NULL, FALSE);
}

/* right-click on a server (the list, a fleet row, the speeds): Clear peaks */
static void context_menu(HWND hwnd, const Hit *hits, int n, int x, int y) {
    int i, index = -1, what = 0;
    HMENU m;
    POINT pt;
    UINT cmd;
    wchar_t t[160];
    for (i = 0; i < n; i++) {
        POINT p = { x, y };
        if (PtInRect(&hits[i].r, p) && (hits[i].what == H_SERVER || hits[i].what == H_ROW || hits[i].what == H_PEAKS)) {
            index = hits[i].index;
            what = hits[i].what;
        }
    }
    if (index < 0 && g_view_fleet <= 0) return;
    snapshot(g_snap);
    m = CreatePopupMenu();
    if (index >= 0 && index < g_snap->nsrv) {
        server_title(&g_snap->srv[index], t, 140);
        wcscat(t, L": clear peaks");
        AppendMenuW(m, MF_STRING, 1, t);
    }
    AppendMenuW(m, MF_STRING, 2, L"Clear peaks of every server");
    if (what == H_ROW) { AppendMenuW(m, MF_SEPARATOR, 0, NULL); AppendMenuW(m, MF_STRING, 3, L"Open"); }
    GetCursorPos(&pt);
    cmd = (UINT)TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
    DestroyMenu(m);
    if (cmd == 1) clear_peaks(hwnd, index);
    else if (cmd == 2) clear_peaks(hwnd, -1);
    else if (cmd == 3) { g_selected = index; g_view_fleet = 0; g_main_scroll = 0; InvalidateRect(hwnd, NULL, FALSE); }
}

static void click(HWND hwnd, const Hit *hits, int n, int x, int y) {
    int i;
    for (i = 0; i < n; i++) {
        POINT p = { x, y };
        if (!PtInRect(&hits[i].r, p)) continue;
        switch (hits[i].what) {
        case H_DASH: ShowWindow(g_popup, SW_HIDE); open_dash(); break;
        case H_SERVER: g_selected = hits[i].index; g_wsl_view = 0; g_view_fleet = 0; g_view_scan = 0; g_main_scroll = 0;
            if (hwnd == g_popup) { ShowWindow(g_popup, SW_HIDE); open_dash(); } break;
        case H_ROW: g_selected = hits[i].index; g_wsl_view = 0; g_view_fleet = 0; g_view_scan = 0; g_main_scroll = 0; break;
        case H_FLEET: g_view_fleet = 1; g_wsl_view = 0; g_view_scan = 0; g_main_scroll = 0; break;
        case H_FIND: scan_open(); break;
        case H_NET_TOGGLE: if (hits[i].index < g_nnet) { g_net[hits[i].index].on ^= 1; nets_save(); } break;
        case H_NET_RENAME:
            if (hits[i].index < g_nnet) {
                g_rename = hits[i].index;
                wcscpy(g_ed_text[ED_RENAME], g_net[g_rename].label);
                if (g_ed[ED_RENAME]) SetWindowTextW(g_ed[ED_RENAME], g_ed_text[ED_RENAME]);
                g_ed_focus = ED_RENAME;
            }
            break;
        case H_NET_REMOVE:
            if (hits[i].index < g_nnet && g_net[hits[i].index].kind == NK_USER) {
                memmove(&g_net[hits[i].index], &g_net[hits[i].index + 1], sizeof(Net) * (size_t)(g_nnet - hits[i].index - 1));
                g_nnet--;
                g_rename = -1;
                nets_save();
            }
            break;
        case H_NET_ADD: net_add(); break;
        case H_SCAN_EVERY:
            g_scan_every_h = g_scan_every_h == 0 ? 1 : g_scan_every_h == 1 ? 6 : g_scan_every_h == 6 ? 24 : 0;
            ini_set_int(L"scan_every_h", g_scan_every_h);
            break;
        case H_SCAN_MARK: {   /* "own address": this address is the server's own; the others of its row are relays or aliases */
            int gk = hits[i].index / MAX_MEMBER, a = hits[i].index % MAX_MEMBER, m;
            EnterCriticalSection(&g_flock);
            if (gk < g_ngroup && a < g_group[gk].n) {
                Group *g = &g_group[gk];
                for (m = 0; m < g->n; m++) {
                    wchar_t key[96];
                    swprintf(key, 96, L"%s:%d", g_found[g->member[m]].host, g_found[g->member[m]].port);
                    WritePrivateProfileStringW(L"direct", key, m == a ? L"1" : NULL, g_ini);
                }
                group_roles(g);
            }
            LeaveCriticalSection(&g_flock);
            store_save();
            break;
        }
        case H_SCAN_GO: scan_start(); break;
        case H_SCAN_STOP: g_scan_stop = 1; break;
        case H_SCAN_ROW:
            EnterCriticalSection(&g_flock);
            if (hits[i].index < g_ngroup && !g_group[hits[i].index].added) g_group[hits[i].index].checked ^= 1;
            LeaveCriticalSection(&g_flock);
            break;
        case H_SCAN_ALL: {
            int k;
            EnterCriticalSection(&g_flock);
            for (k = 0; k < g_ngroup; k++) if (!g_group[k].added) g_group[k].checked = 1;
            LeaveCriticalSection(&g_flock);
            scan_add();   /* ADD ALL NEW */
            break;
        }
        case H_SCAN_EXPAND:
            EnterCriticalSection(&g_flock);
            if (hits[i].index < g_ngroup) g_group[hits[i].index].expanded ^= 1;
            LeaveCriticalSection(&g_flock);
            break;
        case H_SCAN_ADD: scan_add(); break;
        case H_SCAN_CLOSE: g_view_scan = 0; g_main_scroll = 0; break;
        case H_SORT:
            if (g_sort_col == hits[i].index) g_sort_desc = !g_sort_desc;
            else { g_sort_col = hits[i].index; g_sort_desc = hits[i].index != FC_SERVER && hits[i].index != FC_HOST; }
            break;
        case H_CLEAR_ALL: clear_peaks(hwnd, -1); break;
        case H_FLEET_MODE: g_fleet_table = hits[i].index; ini_set_int(L"fleet_table", g_fleet_table); g_main_scroll = 0; break;
        case H_RANGE: g_range = hits[i].index; ini_set_int(L"fleet_range", g_range); break;
        case H_OFFLINE: g_show_offline = !g_show_offline; ini_set_int(L"fleet_offline", g_show_offline); break;
        case H_RESTART: confirm_control(hwnd, hits[i].index, C_RESTART); break;
        case H_START: confirm_control(hwnd, hits[i].index, C_START); break;
        case H_STOP: confirm_control(hwnd, hits[i].index, C_STOP); break;
        case H_MODEL: model_menu(hwnd, hits[i].index); break;
        case H_ADD: {
            HMENU m = CreatePopupMenu();
            POINT pt;
            UINT cmd;
            AppendMenuW(m, MF_STRING, 1, L"Find on network");
            AppendMenuW(m, MF_STRING, 2, L"Add a server by URL...");
            GetCursorPos(&pt);
            cmd = (UINT)TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
            DestroyMenu(m);
            if (cmd == 1) scan_open();
            else if (cmd == 2) add_dialog(hwnd);
            break;
        }
        case H_REMOVE: remove_server(hwnd, hits[i].index); break;
        case H_LOGS: control(hits[i].index, C_LOGS, NULL); break;
        case H_WSL_OPEN: wsl_open(L"DeepSeek-V4.1-Flash"); break;
        case H_WSL_CHECK: wsl_check(); break;
        case H_WSL_INSTALL: wsl_install(hwnd); break;
        case H_WSL_START: wsl_start(hwnd); break;
        case H_WSL_CLOSE: g_wsl_view = 0; break;
        }
        InvalidateRect(hwnd, NULL, FALSE);
        return;
    }
}

static void place_popup(void) {
    NOTIFYICONIDENTIFIER id;
    RECT icon, work;
    MONITORINFO mi;
    HMONITOR mon;
    POINT pt;
    int w, h, x, y;
    ZeroMemory(&id, sizeof id);
    id.cbSize = sizeof id;
    id.hWnd = g_main;
    id.uID = 1;
    if (Shell_NotifyIconGetRect(&id, &icon) != S_OK) { GetCursorPos(&pt); SetRect(&icon, pt.x, pt.y, pt.x, pt.y); }
    pt.x = (icon.left + icon.right) / 2;
    pt.y = (icon.top + icon.bottom) / 2;
    mon = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
    mi.cbSize = sizeof mi;
    GetMonitorInfoW(mon, &mi);
    work = mi.rcWork;
    {
        UINT dx = 96, dy = 96;
        HMODULE sh = LoadLibraryW(L"Shcore.dll");
        typedef HRESULT(WINAPI * Fn)(HMONITOR, int, UINT *, UINT *);
        Fn f = sh ? (Fn)GetProcAddress(sh, "GetDpiForMonitor") : NULL;
        if (f) f(mon, 0, &dx, &dy);
        if (sh) FreeLibrary(sh);
        if ((int)dx != g_dpi) { g_dpi = dx >= 96 ? (int)dx : 96; build_fonts(&g_fp, g_dpi); }
    }
    snapshot(g_snap);
    w = S(POPUP_W);
    h = S(popup_height(g_snap));
    if (h > work.bottom - work.top - S(16)) h = work.bottom - work.top - S(16);
    /* above the tray icon when the taskbar is at the bottom; otherwise next to it, inside the work area */
    x = pt.x - w / 2;
    y = icon.top >= work.bottom - S(4) ? work.bottom - h - S(8) : (icon.bottom <= work.top + S(4) ? work.top + S(8) : pt.y - h / 2);
    if (x + w > work.right - S(8)) x = work.right - w - S(8);
    if (x < work.left + S(8)) x = work.left + S(8);
    if (y < work.top + S(8)) y = work.top + S(8);
    SetWindowPos(g_popup, HWND_TOPMOST, x, y, w, h, SWP_SHOWWINDOW);
    SetForegroundWindow(g_popup);
    update_ui_open();
}

static LRESULT CALLBACK popup_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_PAINT: snapshot(g_snap); paint_with(hwnd, draw_popup, g_snap); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_ACTIVATE:
        if (LOWORD(wp) == WA_INACTIVE && IsWindowVisible(hwnd)) { ShowWindow(hwnd, SW_HIDE); g_popup_hid = now_ms(); update_ui_open(); }
        return 0;
    case WM_LBUTTONUP: click(hwnd, g_hits, g_nhits, (short)LOWORD(lp), (short)HIWORD(lp)); return 0;
    case WM_KEYDOWN: if (wp == VK_ESCAPE) { ShowWindow(hwnd, SW_HIDE); update_ui_open(); } return 0;
    case WM_DPICHANGED: g_dpi = HIWORD(wp); build_fonts(&g_fp, g_dpi); InvalidateRect(hwnd, NULL, FALSE); return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static LRESULT CALLBACK dash_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_PAINT:
        snapshot(g_snap);
        paint_with(hwnd, draw_dash, g_snap);
        scan_edits_place(hwnd);
        if (g_easing) SetTimer(hwnd, 7, 50, NULL);   /* the numbers still slide: one more frame */
        return 0;
    case WM_TIMER:
        if (wp == 7) { KillTimer(hwnd, 7); InvalidateRect(hwnd, NULL, FALSE); return 0; }
        break;
    case WM_CTLCOLOREDIT:
        if (!g_ed_brush) g_ed_brush = CreateSolidBrush(PANEL);
        SetTextColor((HDC)wp, PAPER);
        SetBkColor((HDC)wp, PANEL);
        return (LRESULT)g_ed_brush;
    case WM_ERASEBKGND: return 1;
    case WM_SIZE: update_ui_open(); InvalidateRect(hwnd, NULL, FALSE); return 0;
    case WM_SHOWWINDOW: PostMessageW(hwnd, WM_APP + 9, 0, 0); break;
    case WM_APP + 9: update_ui_open(); return 0;
    case WM_GETMINMAXINFO: {
        MINMAXINFO *mm = (MINMAXINFO *)lp;
        mm->ptMinTrackSize.x = MulDiv(760, g_dash_dpi, 96);
        mm->ptMinTrackSize.y = MulDiv(560, g_dash_dpi, 96);
        return 0;
    }
    case WM_DPICHANGED: {
        RECT *r = (RECT *)lp;
        g_dash_dpi = HIWORD(wp);
        build_fonts(&g_fd, g_dash_dpi);
        SetWindowPos(hwnd, NULL, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    case WM_LBUTTONUP: click(hwnd, g_dhits, g_ndhits, (short)LOWORD(lp), (short)HIWORD(lp)); return 0;
    case WM_RBUTTONUP: context_menu(hwnd, g_dhits, g_ndhits, (short)LOWORD(lp), (short)HIWORD(lp)); return 0;
    case WM_MOUSEWHEEL: {   /* each column scrolls on its own */
        POINT p = { (short)LOWORD(lp), (short)HIWORD(lp) };
        int step = MulDiv(48, g_dash_dpi, 96) * GET_WHEEL_DELTA_WPARAM(wp) / WHEEL_DELTA;
        ScreenToClient(hwnd, &p);
        if (p.x < g_left_w) { g_left_scroll -= step; if (g_left_scroll < 0) g_left_scroll = 0; }
        else { g_main_scroll -= step; if (g_main_scroll < 0) g_main_scroll = 0; }
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    case WM_CLOSE: {   /* closing the dashboard hides it; the tray icon stays */
        WINDOWPLACEMENT wpl;
        wpl.length = sizeof wpl;
        if (GetWindowPlacement(hwnd, &wpl)) {
            ini_set_int(L"dash_x", wpl.rcNormalPosition.left);
            ini_set_int(L"dash_y", wpl.rcNormalPosition.top);
            ini_set_int(L"dash_w", wpl.rcNormalPosition.right - wpl.rcNormalPosition.left);
            ini_set_int(L"dash_h", wpl.rcNormalPosition.bottom - wpl.rcNormalPosition.top);
        }
        ShowWindow(hwnd, SW_HIDE);
        update_ui_open();
        return 0;
    }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void open_dash(void) {
    if (!g_dash) {
        int w = ini_int(L"dash_w", 0), h = ini_int(L"dash_h", 0), x = ini_int(L"dash_x", CW_USEDEFAULT), y = ini_int(L"dash_y", CW_USEDEFAULT);
        BOOL dark = TRUE;
        if (w <= 0 || h <= 0) { w = S(1100); h = S(780); }
        g_dash = CreateWindowExW(0, L"KindiMonitorDash", L"Kindi Monitor", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, x, y, w, h, NULL, NULL, g_inst, NULL);
        if (!g_dash) return;
        DwmSetWindowAttribute(g_dash, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark);
        g_dash_dpi = monitor_dpi(g_dash);
        build_fonts(&g_fd, g_dash_dpi);
    }
    if (IsIconic(g_dash)) ShowWindow(g_dash, SW_RESTORE);
    ShowWindow(g_dash, SW_SHOW);
    SetForegroundWindow(g_dash);
    InterlockedExchange(&g_want_discover, 1);
    update_ui_open();
}

/* the tray icon: a lime K on ink, a lime dot while a server works, a red dot when one is offline */
static HICON make_icon(COLORREF state) {
    int size = GetSystemMetrics(SM_CXSMICON), i;
    HDC screen = GetDC(NULL), dc = CreateCompatibleDC(screen);
    BITMAPINFO bi;
    void *bits = NULL;
    HBITMAP color, mask, old;
    ICONINFO ii;
    HICON icon;
    HFONT f, of;
    RECT rc = { 0, 0, size, size };
    ZeroMemory(&bi, sizeof bi);
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = size;
    bi.bmiHeader.biHeight = -size;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    color = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
    mask = CreateBitmap(size, size, 1, 1, NULL);
    old = (HBITMAP)SelectObject(dc, color);
    ZeroMemory(bits, (size_t)size * size * 4);   /* transparent: the mark's rounded corners keep their alpha */
    {   /* the Kindi mark (kindi.ico, resource 1) at the tray size; a K in Segoe UI if the resource is missing */
        HICON mark = (HICON)LoadImageW(g_inst, MAKEINTRESOURCEW(1), IMAGE_ICON, size, size, 0);
        if (mark) {
            DrawIconEx(dc, 0, 0, mark, size, size, 0, NULL, DI_NORMAL);
            DestroyIcon(mark);
        } else {
            f = CreateFontW(-size * 15 / 16, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                            CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
            of = (HFONT)SelectObject(dc, f);
            SetBkMode(dc, TRANSPARENT);
            SetTextColor(dc, LIME);
            DrawTextW(dc, L"K", 1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            SelectObject(dc, of);
            DeleteObject(f);
            GdiFlush();
            for (i = 0; i < size * size; i++) ((DWORD *)bits)[i] |= 0xFF000000u;
        }
    }
    GdiFlush();
    if (state != INK) {   /* the state dot, bottom right, with an ink ring; written as pixels with their alpha */
        double r = size * 0.22, cx = size - r - 0.5, cy = size - r - 0.5;
        int x, y;
        for (y = 0; y < size; y++)
            for (x = 0; x < size; x++) {
                double d = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
                DWORD *px = (DWORD *)bits + y * size + x;
                if (d <= r - 1.0) *px = 0xFF000000u | ((DWORD)GetRValue(state) << 16) | ((DWORD)GetGValue(state) << 8) | GetBValue(state);
                else if (d <= r + 0.5) *px = 0xFF080808u;
            }
    }
    SelectObject(dc, old);
    ii.fIcon = TRUE;
    ii.xHotspot = ii.yHotspot = 0;
    ii.hbmMask = mask;
    ii.hbmColor = color;
    icon = CreateIconIndirect(&ii);
    DeleteObject(color);
    DeleteObject(mask);
    DeleteDC(dc);
    ReleaseDC(NULL, screen);
    return icon;
}

static void tray(int op, HICON icon, const wchar_t *tip) {
    NOTIFYICONDATAW n;
    ZeroMemory(&n, sizeof n);
    n.cbSize = sizeof n;
    n.hWnd = g_main;
    n.uID = 1;
    n.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
    n.uCallbackMessage = WM_TRAY;
    n.hIcon = icon;
    wcsncpy(n.szTip, tip ? tip : L"Kindi Monitor", 127);
    Shell_NotifyIconW(op, &n);
    if (op == NIM_ADD) { n.uVersion = NOTIFYICON_VERSION_4; Shell_NotifyIconW(NIM_SETVERSION, &n); }
}

static void tray_update(void) {
    int i, busy = 0, off = 0, online = 0, state;
    wchar_t tip[128] = L"Kindi Monitor";
    snapshot(g_snap);
    for (i = 0; i < g_snap->nsrv; i++) {
        const Server *s = &g_snap->srv[i];
        if (!s->kindi && s->online) continue;
        if (!s->online) { if (s->kindi || s->source != SRC_PORT) off++; continue; }
        online++;
        if (strcmp(s->phase, "idle")) busy++;
    }
    state = busy ? 1 : off ? 2 : 0;
    for (i = 0; i < g_snap->nsrv; i++) {
        const Server *s = &g_snap->srv[i];
        if (s->kindi && s->online) {
            wchar_t m[48];
            utf8_to_w(s->model, m, 48);
            swprintf(tip, 128, L"Kindi  %s  %.1f tok/s%s", m, speed_now(s), online > 1 ? L"  (+ more)" : L"");
            break;
        }
    }
    if (!online) swprintf(tip, 128, L"Kindi Monitor  no server online");
    if (state != g_icon_state) {
        g_icon_state = state;
        tray(NIM_MODIFY, state == 1 ? g_icon_busy : state == 2 ? g_icon_off : g_icon_idle, tip);
    } else {
        NOTIFYICONDATAW n;
        ZeroMemory(&n, sizeof n);
        n.cbSize = sizeof n;
        n.hWnd = g_main;
        n.uID = 1;
        n.uFlags = NIF_TIP | NIF_SHOWTIP;
        wcsncpy(n.szTip, tip, 127);
        Shell_NotifyIconW(NIM_MODIFY, &n);
    }
}

static UINT g_taskbar_created;
static HWND g_logs;
static HFONT g_logs_font;

static LRESULT CALLBACK logs_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_SIZE: { HWND e = GetWindow(hwnd, GW_CHILD); if (e) MoveWindow(e, 0, 0, LOWORD(lp), HIWORD(lp), TRUE); return 0; }
    case WM_CTLCOLORSTATIC: SetTextColor((HDC)wp, RGB(210, 210, 210)); SetBkColor((HDC)wp, INK); return (LRESULT)GetStockObject(BLACK_BRUSH);
    case WM_DESTROY: g_logs = NULL; if (g_logs_font) { DeleteObject(g_logs_font); g_logs_font = NULL; } return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void show_logs(void) {
    static wchar_t w[32768];
    char *src;
    int i = 0, o = 0, dpi = g_dash ? monitor_dpi(g_dash) : g_dpi;
    HWND e;
    EnterCriticalSection(&g_lock);
    src = g_logs_text;
    /* LF -> CRLF for the text box */
    {
        static wchar_t tmp[32768];
        MultiByteToWideChar(CP_UTF8, 0, src, -1, tmp, 32768);
        tmp[32767] = 0;
        for (i = 0; tmp[i] && o < 32760; i++) {
            if (tmp[i] == L'\n' && (i == 0 || tmp[i - 1] != L'\r')) w[o++] = L'\r';
            w[o++] = tmp[i];
        }
        w[o] = 0;
    }
    LeaveCriticalSection(&g_lock);
    if (!g_logs) {
        BOOL dark = TRUE;
        g_logs = CreateWindowExW(0, L"KindiMonitorLogs", g_logs_title, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                 MulDiv(900, dpi, 96), MulDiv(560, dpi, 96), NULL, NULL, g_inst, NULL);
        if (!g_logs) return;
        DwmSetWindowAttribute(g_logs, 20, &dark, sizeof dark);
        g_logs_font = CreateFontW(-MulDiv(12, dpi, 96), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, FIXED_PITCH, L"Consolas");
        e = CreateWindowExW(0, L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL,
                            0, 0, 10, 10, g_logs, NULL, g_inst, NULL);
        SendMessageW(e, WM_SETFONT, (WPARAM)g_logs_font, TRUE);
        {   RECT r; GetClientRect(g_logs, &r); MoveWindow(e, 0, 0, r.right, r.bottom, TRUE); }
    }
    SetWindowTextW(g_logs, g_logs_title);
    e = GetWindow(g_logs, GW_CHILD);
    SetWindowTextW(e, w);
    SendMessageW(e, EM_SETSEL, (WPARAM)o, (LPARAM)o);
    SendMessageW(e, EM_SCROLLCARET, 0, 0);
    ShowWindow(g_logs, SW_SHOW);
    SetForegroundWindow(g_logs);
}

/* --snapshot DIR: draw the popup and the dashboard into 24-bit BMP files (for tests on machines without a desktop) */
static int save_bmp(const wchar_t *path, DrawFn draw, int w, int h, const State *st) {
    HDC screen = GetDC(NULL), mem = CreateCompatibleDC(screen);
    BITMAPINFO bi;
    BITMAPFILEHEADER fh;
    void *bits = NULL;
    HBITMAP bmp;
    HGDIOBJ old;
    HANDLE f;
    DWORD done, size = (DWORD)(w * h * 4);
    ZeroMemory(&bi, sizeof bi);
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bmp = CreateDIBSection(mem, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
    old = SelectObject(mem, bmp);
    draw(mem, w, h, st);
    GdiFlush();
    ZeroMemory(&fh, sizeof fh);
    fh.bfType = 0x4D42;
    fh.bfOffBits = sizeof fh + sizeof bi.bmiHeader;
    fh.bfSize = fh.bfOffBits + size;
    f = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    if (f != INVALID_HANDLE_VALUE) {
        WriteFile(f, &fh, sizeof fh, &done, NULL);
        WriteFile(f, &bi.bmiHeader, sizeof bi.bmiHeader, &done, NULL);
        WriteFile(f, bits, size, &done, NULL);
        CloseHandle(f);
    }
    SelectObject(mem, old);
    DeleteObject(bmp);
    DeleteDC(mem);
    ReleaseDC(NULL, screen);
    return f != INVALID_HANDLE_VALUE;
}

static void draw_icons(HDC dc, int w, int h, const State *st) {   /* the three tray icons, on dark and light */
    int s = GetSystemMetrics(SM_CXSMICON);
    (void)st;
    fill(dc, 0, 0, w, h / 2, RGB(32, 32, 32));
    fill(dc, 0, h / 2, w, h, RGB(243, 243, 243));
    DrawIconEx(dc, 8, 8, g_icon_idle, s, s, 0, NULL, DI_NORMAL);
    DrawIconEx(dc, 16 + s, 8, g_icon_busy, s, s, 0, NULL, DI_NORMAL);
    DrawIconEx(dc, 24 + 2 * s, 8, g_icon_off, s, s, 0, NULL, DI_NORMAL);
    DrawIconEx(dc, 8, h / 2 + 8, g_icon_idle, s, s, 0, NULL, DI_NORMAL);
    DrawIconEx(dc, 16 + s, h / 2 + 8, g_icon_busy, s, s, 0, NULL, DI_NORMAL);
    DrawIconEx(dc, 24 + 2 * s, h / 2 + 8, g_icon_off, s, s, 0, NULL, DI_NORMAL);
}

/* the layout check of the last paint: overlapping boxes, and boxes that leave their area sideways; returns the count
   and appends the findings to report (UTF-8) */
static int layout_check(HANDLE report, const wchar_t *name) {
    int i, j, bad = 0;
    wchar_t line[400];
    char u8[1200];
    DWORD done;
    for (i = 0; i < g_nbox; i++) {
        const Box *a = &g_box[i];
        const RECT *ar = &g_area_r[a->area];
        if (a->r.left < ar->left - 1 || a->r.right > ar->right + 1) {
            swprintf(line, 400, L"%s: '%s' leaves its area (x %ld..%ld, area %ld..%ld)\r\n", name, a->what, a->r.left, a->r.right, ar->left, ar->right);
            WideCharToMultiByte(CP_UTF8, 0, line, -1, u8, sizeof u8, NULL, NULL);
            WriteFile(report, u8, (DWORD)strlen(u8), &done, NULL);
            bad++;
        }
        for (j = i + 1; j < g_nbox; j++) {
            const Box *b = &g_box[j];
            RECT x;
            int minh = min(a->r.bottom - a->r.top, b->r.bottom - b->r.top);
            if (!IntersectRect(&x, &a->r, &b->r)) continue;
            /* text boxes include the font's leading: a sliver of 30% of a line height or less is not an overlap */
            if (x.right - x.left <= 2 || x.bottom - x.top <= max(2, minh * 3 / 10)) continue;
            swprintf(line, 400, L"%s: '%s' overlaps '%s' (%ld x %ld px)\r\n", name, a->what, b->what, x.right - x.left, x.bottom - x.top);
            WideCharToMultiByte(CP_UTF8, 0, line, -1, u8, sizeof u8, NULL, NULL);
            WriteFile(report, u8, (DWORD)strlen(u8), &done, NULL);
            bad++;
        }
    }
    swprintf(line, 400, L"%s: %d boxes, %d problem%s\r\n", name, g_nbox, bad, bad == 1 ? L"" : L"s");
    WideCharToMultiByte(CP_UTF8, 0, line, -1, u8, sizeof u8, NULL, NULL);
    WriteFile(report, u8, (DWORD)strlen(u8), &done, NULL);
    return bad;
}

static wchar_t g_snap_dpis[64] = L"", g_snap_sizes[128] = L"";
static int g_snap_scan;   /* --scan: the scan panel too (scan-DPI-WxH.bmp), and its results in scan-result.txt */

/* --snapshot DIR SECONDS [--dpis 96,120,144] [--sizes 1100x900,760x560,760x1700]: the popup, the fleet and each
   server's dashboard at each DPI and window size (sizes at 96 DPI), with layout-report.txt from the layout check */
static void snapshot_files(const wchar_t *dir) {
    g_no_ease = 1;
    wchar_t path[MAX_PATH], dl[64], sl[128], *dp, *sp, *c1 = NULL, *c2 = NULL;
    HANDLE report;
    int total = 0, nimg = 0;
    swprintf(path, MAX_PATH, L"%s\\tray-icons.bmp", dir);
    save_bmp(path, draw_icons, 32 + 3 * GetSystemMetrics(SM_CXSMICON), 2 * (16 + GetSystemMetrics(SM_CYSMICON)), g_snap);
    snapshot(g_snap);
    swprintf(path, MAX_PATH, L"%s\\layout-report.txt", dir);
    report = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    wcscpy(dl, g_snap_dpis[0] ? g_snap_dpis : L"0");
    wcscpy(sl, g_snap_sizes[0] ? g_snap_sizes : L"1100x900");
    for (dp = wcstok(dl, L",", &c1); dp; dp = wcstok(NULL, L",", &c1)) {
        int dpi = _wtoi(dp);
        wchar_t tag[16];
        if (dpi >= 96) { g_dpi = g_dash_dpi = dpi; }
        swprintf(tag, 16, L"%d", g_dash_dpi);
        build_fonts(&g_fp, g_dpi);
        build_fonts(&g_fd, g_dash_dpi);
        swprintf(path, MAX_PATH, L"%s\\popup-%s.bmp", dir, tag);
        save_bmp(path, draw_popup, S(POPUP_W), S(popup_height(g_snap)), g_snap);
        swprintf(path, MAX_PATH, L"popup-%s", tag);
        total += layout_check(report, path);
        nimg++;
        wcscpy(sl, g_snap_sizes[0] ? g_snap_sizes : L"1100x900");
        for (sp = wcstok(sl, L",", &c2); sp; sp = wcstok(NULL, L",", &c2)) {
            int w = 1100, h = 900, v;
            swscanf(sp, L"%dx%d", &w, &h);
            w = MulDiv(w, g_dash_dpi, 96);
            h = MulDiv(h, g_dash_dpi, 96);
            if (g_snap_scan) {
                g_view_scan = 1;
                g_main_scroll = g_left_scroll = 0;
                swprintf(path, MAX_PATH, L"%s\\scan-%s-%dx%d.bmp", dir, tag, w, h);
                save_bmp(path, draw_dash, w, h, g_snap);
                swprintf(path, MAX_PATH, L"scan-%s-%dx%d", tag, w, h);
                total += layout_check(report, path);
                nimg++;
                {   /* and with every "+N addresses" open */
                    int k;
                    for (k = 0; k < g_ngroup; k++) g_group[k].expanded = 1;
                    swprintf(path, MAX_PATH, L"%s\\scan-open-%s-%dx%d.bmp", dir, tag, w, h);
                    save_bmp(path, draw_dash, w, h, g_snap);
                    swprintf(path, MAX_PATH, L"scan-open-%s-%dx%d", tag, w, h);
                    total += layout_check(report, path);
                    nimg++;
                    for (k = 0; k < g_ngroup; k++) g_group[k].expanded = 0;
                }
                g_view_scan = 0;
            }
            for (v = -1; v < g_snap->nsrv; v++) {   /* -1: the fleet */
                if (v >= 0 && g_snap->srv[v].gone) continue;
                g_view_fleet = v < 0;
                g_selected = v < 0 ? 0 : v;
                g_main_scroll = g_left_scroll = 0;
                if (v < 0) swprintf(path, MAX_PATH, L"%s\\fleet-%s-%dx%d.bmp", dir, tag, w, h);
                else swprintf(path, MAX_PATH, L"%s\\dashboard-%d-%s-%dx%d.bmp", dir, v, tag, w, h);
                save_bmp(path, draw_dash, w, h, g_snap);
                if (v < 0) swprintf(path, MAX_PATH, L"fleet-%s-%dx%d", tag, w, h);
                else swprintf(path, MAX_PATH, L"dashboard-%d-%s-%dx%d", v, tag, w, h);
                total += layout_check(report, path);
                nimg++;
                if (v < 0) {   /* the fleet's other view, and the charts over 1 h and 24 h */
                    int keep_t = g_fleet_table, keep_r = g_range, m;
                    static const wchar_t *vn[3] = { L"table", L"1h", L"24h" };
                    for (m = 0; m < 3; m++) {   /* the table, then the charts over 1 h and 24 h */
                        g_fleet_table = m == 0;
                        g_range = m;
                        swprintf(path, MAX_PATH, L"%s%cfleet-%s-%s-%dx%d.bmp", dir, 92, vn[m], tag, w, h);
                        save_bmp(path, draw_dash, w, h, g_snap);
                        swprintf(path, MAX_PATH, L"fleet-%s-%s-%dx%d", vn[m], tag, w, h);
                        total += layout_check(report, path);
                        nimg++;
                    }
                    g_fleet_table = keep_t;
                    g_range = keep_r;
                }
            }
        }
    }
    {   /* no server at all: the machine view */
        int keep = g_snap->nsrv;
        g_snap->nsrv = 0;
        g_view_fleet = 0;
        swprintf(path, MAX_PATH, L"%s\\dashboard-none.bmp", dir);
        save_bmp(path, draw_dash, S(1100), S(900), g_snap);
        total += layout_check(report, L"dashboard-none");
        nimg++;
        g_snap->nsrv = keep;
    }
    {
        char u8[160];
        DWORD done;
        snprintf(u8, sizeof u8, "TOTAL: %d images, %d layout problems\r\n", nimg, total);
        WriteFile(report, u8, (DWORD)strlen(u8), &done, NULL);
    }
    CloseHandle(report);
    if (g_snap_scan) {   /* what the scan found, one line per server and address */
        HANDLE f;
        DWORD done;
        char line[600], st8[480];
        int k, a;
        swprintf(path, MAX_PATH, L"%s\\scan-result.txt", dir);
        f = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
        if (f != INVALID_HANDLE_VALUE) {
            WideCharToMultiByte(CP_UTF8, 0, g_scan_status, -1, st8, sizeof st8, NULL, NULL);
            snprintf(line, sizeof line, "%s\r\n", st8);
            WriteFile(f, line, (DWORD)strlen(line), &done, NULL);
            for (k = 0; k < g_ngroup; k++) {
                const Group *g = &g_group[k];
                char as[96];
                WideCharToMultiByte(CP_UTF8, 0, g->added_as, -1, as, 96, NULL, NULL);
                snprintf(line, sizeof line, "server %d: %s%s%s%s\r\n", k, g->added ? "ADDED as " : "NEW", g->added ? as : "",
                         g->likely && g->n > 1 ? ", LIKELY SAME" : "", g_found[g->member[g->pref]].role == ROLE_RELAY ? ", shown address is a RELAY" : "");
                WriteFile(f, line, (DWORD)strlen(line), &done, NULL);
                for (a = 0; a < g->n; a++) {
                    const Found *o = &g_found[g->member[a]];
                    char host[64], name[96];
                    WideCharToMultiByte(CP_UTF8, 0, o->host, -1, host, 64, NULL, NULL);
                    WideCharToMultiByte(CP_UTF8, 0, o->name, -1, name, 96, NULL, NULL);
                    snprintf(line, sizeof line, "  %s %s:%d  name=%s  model=%s  kindi=%s  via=%s  role=%s  instance=%s@%s\r\n",
                             a == g->pref ? "*" : " ", host, o->port, name, o->model, o->version[0] ? o->version : "-",
                             o->tailscale ? "tailscale" : "lan", o->role == ROLE_DIRECT ? "direct" : o->role == ROLE_RELAY ? "relay" : "alias",
                             o->inst[0] ? o->inst : "-", o->ihost[0] ? o->ihost : "-");
                    WriteFile(f, line, (DWORD)strlen(line), &done, NULL);
                }
            }
            CloseHandle(f);
        }
    }
}

static LRESULT CALLBACK main_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == g_taskbar_created && msg) { tray(NIM_ADD, g_icon_idle, NULL); g_icon_state = -1; return 0; }
    switch (msg) {
    case WM_APP + 20: show_logs(); return 0;
    case WM_DATA:
        tray_update();
        scan_schedule();
        if (g_popup && IsWindowVisible(g_popup)) InvalidateRect(g_popup, NULL, FALSE);
        if (g_dash && IsWindowVisible(g_dash)) InvalidateRect(g_dash, NULL, FALSE);
        return 0;
    case WM_TRAY:
        switch (LOWORD(lp)) {
        case NIN_SELECT: case NIN_KEYSELECT:
            /* NOTIFYICON_VERSION_4: a mouse click sends WM_LBUTTONUP and then NIN_SELECT, Enter sends NIN_SELECT and
               NIN_KEYSELECT; only the NIN_* messages count, and one activation toggles the popup once (400 ms guard) */
            {
                long long t = now_ms();
                if (t - g_tray_toggle < 400) return 0;
                g_tray_toggle = t;
                if (IsWindowVisible(g_popup)) { ShowWindow(g_popup, SW_HIDE); update_ui_open(); }
                else if (t - g_popup_hid > 400) place_popup();
            }
            return 0;
        case WM_LBUTTONDBLCLK: open_dash(); return 0;
        case WM_CONTEXTMENU: case WM_RBUTTONUP: {
            HMENU m = CreatePopupMenu();
            POINT pt;
            UINT cmd;
            AppendMenuW(m, MF_STRING, 1, L"Open dashboard");
            AppendMenuW(m, MF_STRING, 2, L"Find servers again");
            AppendMenuW(m, MF_STRING, 5, L"Add a server by URL...");
            AppendMenuW(m, MF_STRING, 7, L"Find on network");
            AppendMenuW(m, MF_STRING, 6, L"Run DeepSeek-V4.1-Flash in WSL...");
            AppendMenuW(m, MF_STRING, 3, L"Open the log folder");
            AppendMenuW(m, MF_SEPARATOR, 0, NULL);
            AppendMenuW(m, MF_STRING, 4, L"Exit");
            GetCursorPos(&pt);
            SetForegroundWindow(hwnd);
            cmd = (UINT)TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
            DestroyMenu(m);
            PostMessageW(hwnd, WM_NULL, 0, 0);
            if (cmd == 1) open_dash();
            else if (cmd == 2) { InterlockedExchange(&g_want_discover, 1); SetEvent(g_wake); }
            else if (cmd == 5) { open_dash(); add_dialog(g_dash); }
            else if (cmd == 7) scan_open();
            else if (cmd == 6) wsl_open(L"DeepSeek-V4.1-Flash");
            else if (cmd == 3) ShellExecuteW(NULL, L"open", g_logdir, NULL, NULL, SW_SHOWNORMAL);
            else if (cmd == 4) DestroyWindow(hwnd);
            return 0;
        }
        }
        return 0;
    case WM_DESTROY:
        tray(NIM_DELETE, NULL, NULL);
        SetEvent(g_stop);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

/* --trace-test FILE: replay a recorded /health trace (JSON lines {"t": ms, "key": "host:port", "health": {...} or
   null}) through the same code the monitor polls with, and check after every poll that no peak is below its number
   "now": each server's write and read, and the fleet's. Writes FILE.result; exit code 0 = pass, 1 = fail. */
static int trace_test(const wchar_t *path) {
    int len = 0, polls = 0, bad = 0, k;
    char *text = read_file(path, &len), *line, *next, msg[2048];
    State *st = (State *)calloc(1, sizeof(State));
    wchar_t out[MAX_PATH];
    HANDLE f;
    DWORD done;
    double top_w = 0, top_now = 0;
    long long last_t = 0;
    if (!text || !st) return 2;
    g_hist_io = 0;
    if (!g_hist) g_hist = (Hist *)calloc(HMAX, sizeof(Hist));
    swprintf(out, MAX_PATH, L"%s.result", path);
    f = CreateFileW(out, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    for (line = text; line && *line; line = next) {
        JNode *j, *h;
        wchar_t key[96], host[64];
        Server *s;
        long long t;
        char *colon;
        next = strchr(line, '\n');
        if (next) *next++ = 0;
        j = json_parse(line, (int)strlen(line));
        if (!j) continue;
        t = (long long)json_num(j, "t", 0);
        last_t = t;
        utf8_to_w(json_str(j, "key", ""), key, 96);
        colon = strrchr(json_str(j, "key", ""), ':');
        wcsncpy(host, key, 63);
        host[63] = 0;
        if (wcsrchr(host, L':')) *wcsrchr(host, L':') = 0;
        s = add_server(st, host, colon ? atoi(colon + 1) : 0, SRC_MANUAL);
        h = json_get(j, "health");
        if (s && h && h->type == J_OBJ) {
            s->online = 1;
            read_health(s, h, t);
            if (s->dsv) s->kindi = 1;
        } else if (s) {
            s->online = 0;
            s->write_tps = s->read_tps = 0;
            s->sw_n = s->sw_head = 0;
        }
        json_free(j);
        if (!s) continue;
        hist_update(st, t / 1000);
        polls++;
        /* the checks: what the widgets show comes from these values */
        for (k = 0; k < st->nsrv; k++) {
            const Server *v = &st->srv[k];
            if (v->max_w + 1e-9 < v->write_tps || v->max_r + 1e-9 < v->read_tps) {
                snprintf(msg, sizeof msg, "FAIL t=%lld server %d: write %.3f > max %.3f or read %.3f > max %.3f\r\n", t, k, v->write_tps, v->max_w, v->read_tps, v->max_r);
                WriteFile(f, msg, (DWORD)strlen(msg), &done, NULL);
                bad++;
            }
        }
        if (g_fleet_max_w + 1e-9 < fleet_now(st, 0) || g_fleet_max_r + 1e-9 < fleet_now(st, 1)) {
            snprintf(msg, sizeof msg, "FAIL t=%lld fleet: write %.3f > max %.3f or read %.3f > max %.3f\r\n", t, fleet_now(st, 0), g_fleet_max_w, fleet_now(st, 1), g_fleet_max_r);
            WriteFile(f, msg, (DWORD)strlen(msg), &done, NULL);
            bad++;
        }
        if (fleet_now(st, 0) > top_now) top_now = fleet_now(st, 0);
        for (k = 0; k < st->nsrv; k++) if (st->srv[k].max_w > top_w) top_w = st->srv[k].max_w;
    }
    snprintf(msg, sizeof msg, "%s: %d polls, %d servers, %d violations; fleet max write %.2f (highest fleet now %.2f), read %.2f; "
             "highest server max write %.2f\r\n", bad ? "FAIL" : "PASS", polls, st->nsrv, bad, g_fleet_max_w, top_now, g_fleet_max_r, top_w);
    for (k = 0; k < st->nsrv && g_hist; k++) {   /* per server: its peaks, and the read tokens in the 5 min history */
        const Server *v = &st->srv[k];
        wchar_t key[80];
        const Hist *hh;
        double rt = 0;
        int a;
        swprintf(key, 80, L"%s:%d", v->host, v->port);
        hh = hist_get(key, 0);
        for (a = 0; hh && a < HB; a++) rt += tier_at(&hh->t[0], 1, last_t / 1000, a, 1);
        snprintf(msg + strlen(msg), sizeof msg - strlen(msg), "server %d: max write %.2f, max read %.2f%s, read tokens in history %.0f\r\n",
                 k, v->max_w, v->max_r, v->max_r_est ? " (estimated)" : "", rt);
    }
    if (polls && fabs(g_fleet_max_w - top_now) > 1e-6) {   /* the fleet max is the highest fleet sum, exactly */
        snprintf(msg + strlen(msg), sizeof msg - strlen(msg), "FAIL: fleet max %.3f is not the highest fleet sum %.3f\r\n", g_fleet_max_w, top_now);
        bad++;
    }
    WriteFile(f, msg, (DWORD)strlen(msg), &done, NULL);
    CloseHandle(f);
    free(text);
    free(st);
    return bad ? 1 : 0;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmdline, int show) {
    WNDCLASSEXW wc;
    HANDLE single, thread;
    MSG msg;
    GdiStartup gs;
    int argc = 0, i, open_dash_now = 0, snap_s = 0, test_port = 0, wsl_panel_test = 0, scan_test = 0;
    wchar_t test_op[16] = L"";
    char test_model[48] = "";
    wchar_t snap_dir[MAX_PATH] = L"";
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc), appdata[MAX_PATH];
    (void)prev; (void)cmdline; (void)show;
    g_inst = inst;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    SetEnvironmentVariableW(L"WSL_UTF8", L"1");   /* wsl.exe writes UTF-8, not UTF-16, to the monitor's pipes */
    if (!GetEnvironmentVariableW(L"LOCALAPPDATA", g_kdir, MAX_PATH)) wcscpy(g_kdir, L".");
    wcscat(g_kdir, L"\\Kindi");                  /* the Kindi folder: install.ps1's state.json and install.log */
    GetEnvironmentVariableW(L"KINDI_INSTALLER_HOME", g_kdir, MAX_PATH);   /* tests: a stand-in installer's folder */
    wcscpy(g_dir, g_kdir);
    CreateDirectoryW(g_dir, NULL);
    if (!GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH)) wcscpy(appdata, g_dir);
    swprintf(g_ini, MAX_PATH, L"%s\\Kindi", appdata);
    CreateDirectoryW(g_ini, NULL);
    wcscat(g_ini, L"\\monitor.ini");
    /* KINDI_MONITOR_HOME: the monitor's own log and settings somewhere else (tests next to a running monitor) */
    if (GetEnvironmentVariableW(L"KINDI_MONITOR_HOME", appdata, MAX_PATH)) {
        wcscpy(g_dir, appdata);
        CreateDirectoryW(g_dir, NULL);
        swprintf(g_ini, MAX_PATH, L"%s\\monitor.ini", g_dir);
    }
    /* the logs: KINDI_LOG_DIR, else the logs folder under the monitor's own folder (kindi/errlog.py, setup.ps1) */
    if (!GetEnvironmentVariableW(L"KINDI_LOG_DIR", g_logdir, MAX_PATH)) swprintf(g_logdir, MAX_PATH, L"%s\\logs", g_dir);
    SHCreateDirectoryExW(NULL, g_logdir, NULL);
    GetModuleFileNameW(NULL, g_exe_dir, MAX_PATH);
    if (wcsrchr(g_exe_dir, L'\\')) *wcsrchr(g_exe_dir, L'\\') = 0;
    g_poll_ms_fast = ini_int(L"poll_ms", FAST_MS);
    g_fleet_table = ini_int(L"fleet_table", 0);
    g_range = ini_int(L"fleet_range", 0);
    g_show_offline = ini_int(L"fleet_offline", 0);
    if (g_range < 0 || g_range > 2) g_range = 0;
    for (i = 1; argv && i < argc; i++) {
        if (!wcscmp(argv[i], L"--poll-ms") && i + 1 < argc) g_poll_ms_fast = _wtoi(argv[++i]);
        else if (!wcscmp(argv[i], L"--dashboard")) open_dash_now = 1;
        else if (!wcscmp(argv[i], L"--test-control") && i + 2 < argc) {
            test_port = _wtoi(argv[++i]);
            wcsncpy(test_op, argv[++i], 15);
            if (i + 1 < argc && argv[i + 1][0] != L'-') WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, test_model, 48, NULL, NULL);
        }
        else if (!wcscmp(argv[i], L"--snapshot") && i + 2 < argc) { wcsncpy(snap_dir, argv[++i], MAX_PATH - 1); snap_s = _wtoi(argv[++i]); }
        else if (!wcscmp(argv[i], L"--dpis") && i + 1 < argc) wcsncpy(g_snap_dpis, argv[++i], 63);
        else if (!wcscmp(argv[i], L"--sizes") && i + 1 < argc) wcsncpy(g_snap_sizes, argv[++i], 127);
        else if (!wcscmp(argv[i], L"--scan")) scan_test = 1;
        else if (!wcscmp(argv[i], L"--remembered")) scan_test = 3;
        else if (!wcscmp(argv[i], L"--trace-test") && i + 1 < argc) {   /* the peak >= now test over a recorded trace */
            InitializeCriticalSection(&g_lock);
            return trace_test(argv[++i]);
        }
        else if (!wcscmp(argv[i], L"--wsl-panel")) wsl_panel_test = 1;
        else if (!wcscmp(argv[i], L"--wsl-install-test")) wsl_panel_test = 2;
        else if (!wcscmp(argv[i], L"--version")) { MessageBoxW(NULL, L"Kindi Monitor " APP_VERSION, L"Kindi Monitor", MB_OK); return 0; }
    }
    if (argv) LocalFree(argv);
    /* one monitor per user session; the test modes (--snapshot, --test-control) run next to it */
    single = NULL;
    if (!snap_dir[0] && !test_port) {
        single = CreateMutexW(NULL, FALSE, L"Local\\KindiMonitor");
        if (!single || GetLastError() == ERROR_ALREADY_EXISTS) {
            /* a second start opens the running monitor's dashboard */
            HWND other = FindWindowW(L"KindiMonitorMain", NULL);
            if (other) PostMessageW(other, WM_TRAY, 1, WM_LBUTTONDBLCLK);
            return 0;
        }
    }
    if (g_poll_ms_fast < 100) g_poll_ms_fast = 100;
    InitializeCriticalSection(&g_lock);
    InitializeCriticalSection(&g_flock);
    {
        WSADATA wsa;
        INITCOMMONCONTROLSEX icc = { sizeof icc, ICC_STANDARD_CLASSES };
        WSAStartup(MAKEWORD(2, 2), &wsa);
        InitCommonControlsEx(&icc);
    }
    g_snap = (State *)calloc(1, sizeof(State));
    g_stop = CreateEventW(NULL, TRUE, FALSE, NULL);
    g_wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    g_http = WinHttpOpen(L"KindiMonitor/" APP_VERSION, WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    ZeroMemory(&gs, sizeof gs);
    gs.version = 1;
    GdiplusStartup(&g_gdi, &gs, NULL);
    ZeroMemory(&wc, sizeof wc);
    wc.cbSize = sizeof wc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hIcon = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), 0);
    wc.hIconSm = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0);
    wc.lpfnWndProc = main_proc;
    wc.lpszClassName = L"KindiMonitorMain";
    RegisterClassExW(&wc);
    wc.lpfnWndProc = popup_proc;
    wc.lpszClassName = L"KindiMonitorPopup";
    wc.style = CS_DROPSHADOW;
    RegisterClassExW(&wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = dash_proc;
    wc.lpszClassName = L"KindiMonitorDash";
    RegisterClassExW(&wc);
    wc.style = 0;
    wc.lpfnWndProc = logs_proc;
    wc.lpszClassName = L"KindiMonitorLogs";
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClassExW(&wc);
    wc.lpfnWndProc = add_proc;
    wc.lpszClassName = L"KindiMonitorAdd";
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClassExW(&wc);

    g_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");
    g_main = CreateWindowExW(0, L"KindiMonitorMain", L"Kindi Monitor", 0, 0, 0, 0, 0, NULL, NULL, inst, NULL);
    g_popup = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_TOPMOST, L"KindiMonitorPopup", L"Kindi", WS_POPUP, 0, 0, 10, 10, NULL, NULL, inst, NULL);
    if (!g_main || !g_popup) return 1;
    g_dpi = monitor_dpi(g_popup);
    build_fonts(&g_fp, g_dpi);
    g_icon_idle = make_icon(INK);
    g_icon_busy = make_icon(LIME);
    g_icon_off = make_icon(RED);
    tray(NIM_ADD, g_icon_idle, NULL);
    thread = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    log_file(L"started");
    if (open_dash_now) open_dash();
    if (test_port) {   /* a control from the command line (tests): the same code the buttons run */
        int k, idx = -1, op = !wcscmp(test_op, L"start") ? C_START : !wcscmp(test_op, L"stop") ? C_STOP :
                                 !wcscmp(test_op, L"model") ? C_MODEL : !wcscmp(test_op, L"models") ? C_MODELS :
                                 !wcscmp(test_op, L"logs") ? C_LOGS : C_RESTART;
        g_ui_open = 1;
        if (op == C_START) {   /* a server that is not running is not found by the port scan: list it */
            Sleep(2000);
            EnterCriticalSection(&g_lock);
            add_server(&g_state, L"127.0.0.1", test_port, SRC_MANUAL);
            LeaveCriticalSection(&g_lock);
        }
        for (k = 0; k < 600 && idx < 0; k++) {
            int j;
            Sleep(100);
            EnterCriticalSection(&g_lock);
            for (j = 0; j < g_state.nsrv; j++) {
                const Server *v = &g_state.srv[j];
                int known = v->kind == K_NATIVE || v->kind == K_DOCKER ||
                            ((v->kind == K_WSL_DOCKER || v->kind == K_WSL_UNIT) && v->distro[0]) || (op == C_START && k > 300);
                if (v->port == test_port && v->kind != K_LAN && (v->kindi || op == C_START) && known) idx = j;
            }
            LeaveCriticalSection(&g_lock);
        }
        if (idx < 0) { log_file(L"test-control: no such server"); return 2; }
        if (op == C_START && g_state.srv[idx].kind == K_UNKNOWN) {   /* nothing known about it: a native server */
            EnterCriticalSection(&g_lock); g_state.srv[idx].kind = K_NATIVE; g_state.srv[idx].kindi = 1; LeaveCriticalSection(&g_lock);
        }
        control(idx, op, test_model[0] ? test_model : NULL);
        do { Sleep(500); } while (g_state.busy_control);
        if (op == C_LOGS) {
            wchar_t lp[MAX_PATH];
            HANDLE f;
            DWORD done;
            swprintf(lp, MAX_PATH, L"%s\\test-logs.txt", g_dir);
            f = CreateFileW(lp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
            if (f != INVALID_HANDLE_VALUE) { WriteFile(f, g_logs_text, (DWORD)strlen(g_logs_text), &done, NULL); CloseHandle(f); }
        }
        EnterCriticalSection(&g_lock);
        for (k = 0; k < g_state.nlog; k++) log_file(g_state.log[k]);
        LeaveCriticalSection(&g_lock);
        DestroyWindow(g_main);
    }
    if (snap_dir[0]) {   /* poll with a window "open" for snap_s seconds, write the two pictures, quit */
        int k;
        g_ui_open = 1;
        SetEvent(g_wake);
        if (wsl_panel_test) {   /* the WSL checks, then dashboard-wsl.bmp */
            wchar_t path[MAX_PATH];
            EnterCriticalSection(&g_lock);
            wcscpy(g_state.wsl.model, L"DeepSeek-V4.1-Flash");
            LeaveCriticalSection(&g_lock);
            wsl_check();
            for (k = 0; k < 1200 && g_state.wsl.stage == WS_CHECKING; k++) Sleep(100);
            if (wsl_panel_test == 2) {   /* the stand-in installer (KINDI_TEST_INSTALL_CMD) runs; draw it halfway */
                wsl_install(NULL);
                for (k = 0; k < snap_s * 10; k++) {
                    if (k % 5 == 0) wsl_install_progress();
                    Sleep(100);
                }
                wsl_install_progress();
            }
            snapshot(g_snap);
            build_fonts(&g_fd, g_dash_dpi);
            g_wsl_view = 1;
            swprintf(path, MAX_PATH, L"%s\\dashboard-wsl.bmp", snap_dir);
            save_bmp(path, draw_dash, S(1100), S(900), g_snap);
            g_wsl_view = 0;
        }
        for (k = 0; k < snap_s * 10; k++) {
            while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
            Sleep(100);
            if (scan_test == 1 && k == 30) { g_view_scan = 1; scan_start(); scan_test = 2; }   /* --scan: after 3 s of discovery; no window */
            if (scan_test == 3 && k == 30) { g_view_scan = 1; scan_settings_load(); validate_start(); scan_test = 4; }   /* --remembered */
        }
        while (scan_test && (g_scan_running || g_validating)) {   /* --scan: the pictures show the finished scan */
            while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
            Sleep(100);
        }
        if (scan_test && GetEnvironmentVariableW(L"KINDI_FIND_TEST_ADD", NULL, 0)) {
            scan_add();   /* tests: ADD SELECTED, then 3 s for the server list to take it in */
            for (k = 0; k < 30; k++) {
                while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
                Sleep(100);
            }
        }
        g_snap_scan = scan_test != 0;
        snapshot_files(snap_dir);
        DestroyWindow(g_main);
    }
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        if (g_add && IsDialogMessageW(g_add, &msg)) continue;

        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (thread) { WaitForSingleObject(thread, 5000); CloseHandle(thread); }
    free_fonts(&g_fp);
    free_fonts(&g_fd);
    DestroyIcon(g_icon_idle);
    DestroyIcon(g_icon_busy);
    DestroyIcon(g_icon_off);
    if (g_http) WinHttpCloseHandle(g_http);
    GdiplusShutdown(g_gdi);
    log_file(L"stopped");
    CloseHandle(g_stop);
    CloseHandle(g_wake);
    if (single) CloseHandle(single);
    return 0;
}
