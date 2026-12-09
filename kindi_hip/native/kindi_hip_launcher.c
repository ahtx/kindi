/* kindi_hip/native/kindi_hip_launcher.c — Thin native launcher for Kindi AMD HIP (Windows + Linux).
 *
 * Mirrors windows/launcher/kindi.c without modifying core kindi/:
 *   1. Locates ROCm/HIP installation (KINDI_ROCM_PATH -> ROCM_PATH -> HIP_PATH ->
 *      C:\Rocm10 / C:\Program Files\AMD\ROCm\* on Windows, /opt/rocm on Linux).
 *   2. Prepends ROCm bin/ (Windows) or lib/ (Linux) to PATH / LD_LIBRARY_PATH.
 *   3. Sets safe discrete-VRAM defaults (KINDI_G5_DUAL=0, KINDI_TC_DUAL=0) if unset.
 *   4. Execs bundled/system Python with `-m kindi_hip <args...>`.
 *
 * Build:
 *   Windows (MSVC):  cl /O2 /MT /W3 /Fe:kindi-hip.exe kindi_hip_launcher.c
 *   Windows (Clang): clang -O2 -Wall -o kindi-hip.exe kindi_hip_launcher.c
 *   Linux:           gcc -O2 -Wall -o kindi-hip kindi_hip_launcher.c
 *
 * Copyright (c) 2026 — Standalone add-on for Kindi (AGPL-3.0-only).
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

static int dir_exists_w(const wchar_t* path) {
    DWORD a = GetFileAttributesW(path);
    return (a != INVALID_FILE_ATTRIBUTES) && (a & FILE_ATTRIBUTE_DIRECTORY);
}

static int file_exists_w(const wchar_t* path) {
    DWORD a = GetFileAttributesW(path);
    return (a != INVALID_FILE_ATTRIBUTES) && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static void set_env_default_w(const wchar_t* name, const wchar_t* val) {
    if (GetEnvironmentVariableW(name, NULL, 0) == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        SetEnvironmentVariableW(name, val);
    }
}

static int find_rocm_root_w(wchar_t* out, size_t cap) {
    const wchar_t* env_vars[] = { L"KINDI_ROCM_PATH", L"ROCM_PATH", L"HIP_PATH" };
    for (int i = 0; i < 3; ++i) {
        DWORD n = GetEnvironmentVariableW(env_vars[i], out, (DWORD)cap);
        if (n > 0 && n < cap && dir_exists_w(out)) return 1;
    }
    const wchar_t* fixed[] = { L"C:\\Rocm10", L"C:\\ROCm", L"C:\\opt\\rocm" };
    for (int i = 0; i < 3; ++i) {
        if (dir_exists_w(fixed[i])) {
            wcsncpy(out, fixed[i], cap - 1);
            out[cap - 1] = 0;
            return 1;
        }
    }
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(L"C:\\Program Files\\AMD\\ROCm\\*", &fd);
    if (h != INVALID_HANDLE_VALUE) {
        wchar_t best[MAX_PATH] = {0};
        do {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                fd.cFileName[0] != L'.') {
                if (wcscmp(fd.cFileName, best) > 0) {
                    wcsncpy(best, fd.cFileName, MAX_PATH - 1);
                }
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        if (best[0]) {
            _snwprintf(out, cap, L"C:\\Program Files\\AMD\\ROCm\\%ls", best);
            out[cap - 1] = 0;
            return 1;
        }
    }
    return 0;
}

static void prepend_path_w(const wchar_t* dir) {
    DWORD cur_len = GetEnvironmentVariableW(L"PATH", NULL, 0);
    size_t dlen = wcslen(dir);
    wchar_t* buf = (wchar_t*)malloc((dlen + cur_len + 4) * sizeof(wchar_t));
    if (!buf) return;
    wcscpy(buf, dir);
    if (cur_len > 1) {
        wcscat(buf, L";");
        GetEnvironmentVariableW(L"PATH", buf + dlen + 1, cur_len);
    }
    SetEnvironmentVariableW(L"PATH", buf);
    free(buf);
}

static void append_quoted_w(wchar_t** buf, size_t* len, size_t* cap, const wchar_t* arg) {
    size_t alen = wcslen(arg);
    size_t need = *len + alen * 2 + 8;
    if (need > *cap) {
        size_t ncap = (*cap ? *cap * 2 : 512);
        while (ncap < need) ncap *= 2;
        *buf = (wchar_t*)realloc(*buf, ncap * sizeof(wchar_t));
        *cap = ncap;
    }
    wchar_t* p = *buf + *len;
    if (*len > 0) *p++ = L' ';
    *p++ = L'"';
    size_t bs = 0;
    for (size_t i = 0; i < alen; ++i) {
        if (arg[i] == L'\\') {
            bs++;
        } else if (arg[i] == L'"') {
            for (size_t k = 0; k < bs * 2 + 1; ++k) *p++ = L'\\';
            *p++ = L'"';
            bs = 0;
        } else {
            for (size_t k = 0; k < bs; ++k) *p++ = L'\\';
            *p++ = arg[i];
            bs = 0;
        }
    }
    for (size_t k = 0; k < bs * 2; ++k) *p++ = L'\\';
    *p++ = L'"';
    *p = 0;
    *len = (size_t)(p - *buf);
}

int wmain(int argc, wchar_t** argv) {
    wchar_t exe_dir[MAX_PATH];
    GetModuleFileNameW(NULL, exe_dir, MAX_PATH);
    wchar_t* slash = wcsrchr(exe_dir, L'\\');
    if (slash) *slash = 0;

    wchar_t rocm[MAX_PATH];
    if (find_rocm_root_w(rocm, MAX_PATH)) {
        set_env_default_w(L"KINDI_ROCM_PATH", rocm);
        set_env_default_w(L"ROCM_PATH", rocm);
        wchar_t rocm_bin[MAX_PATH];
        _snwprintf(rocm_bin, MAX_PATH, L"%ls\\bin", rocm);
        rocm_bin[MAX_PATH - 1] = 0;
        if (dir_exists_w(rocm_bin)) prepend_path_w(rocm_bin);
        else prepend_path_w(rocm);
    }

    /* Discrete-VRAM safe defaults (prevents 2x weight copy OOM on 12 GB RX 6700 XT / 8 GB RX 580) */
    set_env_default_w(L"KINDI_G5_DUAL", L"0");
    set_env_default_w(L"KINDI_TC_DUAL", L"0");
    set_env_default_w(L"KINDI_BLOCKING_SYNC", L"0");
    set_env_default_w(L"PYTHONUTF8", L"1");

    /* Locate python: KINDI_PYTHON -> <exe_dir>\python\python.exe -> <exe_dir>\.venv\Scripts\python.exe -> python.exe */
    wchar_t py[MAX_PATH];
    DWORD pn = GetEnvironmentVariableW(L"KINDI_PYTHON", py, MAX_PATH);
    if (pn == 0 || pn >= MAX_PATH) {
        wchar_t cand[MAX_PATH];
        _snwprintf(cand, MAX_PATH, L"%ls\\python\\python.exe", exe_dir);
        if (file_exists_w(cand)) {
            wcscpy(py, cand);
        } else {
            _snwprintf(cand, MAX_PATH, L"%ls\\.venv\\Scripts\\python.exe", exe_dir);
            if (file_exists_w(cand)) wcscpy(py, cand);
            else wcscpy(py, L"python.exe");
        }
    }

    wchar_t* cmd = NULL;
    size_t clen = 0, ccap = 0;
    append_quoted_w(&cmd, &clen, &ccap, py);
    append_quoted_w(&cmd, &clen, &ccap, L"-m");
    append_quoted_w(&cmd, &clen, &ccap, L"kindi_hip");
    for (int i = 1; i < argc; ++i) {
        append_quoted_w(&cmd, &clen, &ccap, argv[i]);
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessW(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        fwprintf(stderr, L"kindi-hip: failed to launch %ls (error %lu)\n", py, GetLastError());
        free(cmd);
        return 127;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    free(cmd);
    return (int)code;
}
#else
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int dir_exists(const char* p) {
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static void set_env_default(const char* k, const char* v) {
    if (!getenv(k)) setenv(k, v, 0);
}

static void prepend_ld_path(const char* dir) {
    const char* cur = getenv("LD_LIBRARY_PATH");
    size_t need = strlen(dir) + (cur ? strlen(cur) + 2 : 1);
    char* buf = (char*)malloc(need);
    if (!buf) return;
    if (cur && cur[0]) snprintf(buf, need, "%s:%s", dir, cur);
    else snprintf(buf, need, "%s", dir);
    setenv("LD_LIBRARY_PATH", buf, 1);
    free(buf);
}

int main(int argc, char** argv) {
    const char* rocm = getenv("KINDI_ROCM_PATH");
    if (!rocm || !dir_exists(rocm)) rocm = getenv("ROCM_PATH");
    if (!rocm || !dir_exists(rocm)) rocm = getenv("HIP_PATH");
    if (!rocm || !dir_exists(rocm)) rocm = dir_exists("/opt/rocm") ? "/opt/rocm" : NULL;
    if (rocm) {
        set_env_default("KINDI_ROCM_PATH", rocm);
        set_env_default("ROCM_PATH", rocm);
        char libdir[1024];
        snprintf(libdir, sizeof(libdir), "%s/lib", rocm);
        if (dir_exists(libdir)) prepend_ld_path(libdir);
    }

    set_env_default("KINDI_G5_DUAL", "0");
    set_env_default("KINDI_TC_DUAL", "0");
    set_env_default("KINDI_BLOCKING_SYNC", "0");

    const char* py = getenv("KINDI_PYTHON");
    if (!py || !py[0]) py = "python3";

    char** nargv = (char**)calloc((size_t)argc + 4, sizeof(char*));
    if (!nargv) return 1;
    nargv[0] = (char*)py;
    nargv[1] = "-m";
    nargv[2] = "kindi_hip";
    for (int i = 1; i < argc; ++i) nargv[i + 2] = argv[i];
    nargv[argc + 2] = NULL;

    execvp(py, nargv);
    perror("kindi-hip: execvp failed");
    free(nargv);
    return 127;
}
#endif
