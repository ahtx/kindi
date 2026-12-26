"""Housekeeping commands (1.4): kindi check, kindi logs, kindi reset, kindi uninstall.

    kindi check [--json]                 the first-run checks: folders, disk, NVIDIA driver, runtime libraries
    kindi logs [--path|--open|--tail N]  the log folder and the last error (kindi/errlog.py)
    kindi reset [--models] [--sessions] [--logs] [--config] [--dry-run] [--yes]
                                         delete Kindi's caches, saved state and downloaded runtimes (a fresh start)
    kindi uninstall [--purge] [--yes]    Windows: remove the installed Kindi (setup.ps1 -Uninstall)

reset deletes only folders and files that Kindi made, each one inside a Kindi folder, and lists them with their sizes
before it asks. It never follows a link or junction out of those folders.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from . import errlog

DISK_WARN_GB = 20              # the larger catalog models are 10-15 GB, plus the pack
DISK_FAIL_GB = 2


# ------------------------------------------------------------------------------------------------------ helpers
def _say(*a):
    print(*a, flush=True)


def _human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return ("%d %s" if unit == "B" else "%.1f %s") % (n, unit)
        n /= 1024.0


def _is_link(p):
    """a symbolic link or (Windows) a junction: removed as a link, never followed"""
    if os.path.islink(p):
        return True
    isj = getattr(os.path, "isjunction", None)          # Python 3.12
    if isj is not None:
        return isj(p)
    if os.name == "nt":
        try:
            return bool(os.lstat(p).st_file_attributes & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
        except (OSError, AttributeError):
            return False
    return False


def _size(p):
    if _is_link(p):
        return 0
    if os.path.isfile(p):
        return os.path.getsize(p)
    total = 0
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if not _is_link(os.path.join(root, d))]
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _nearest(p):
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def _norm(p):
    return os.path.normcase(os.path.realpath(os.path.expanduser(p)))


def _inside(p, root):
    """p is strictly inside root (not root itself), after resolving links in the parents"""
    p, root = _norm(p), _norm(root)
    return p != root and p.startswith(root.rstrip("\\/") + os.sep)


def _protected(p):
    """paths reset never deletes, whatever the configuration says"""
    n = _norm(p)
    bad = {_norm(os.path.expanduser("~")), _norm(os.path.dirname(os.path.expanduser("~")))}
    for v in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "ProgramFiles", "SystemRoot", "TEMP", "TMP"):
        if os.environ.get(v):
            bad.add(_norm(os.environ[v]))
    return n in bad or os.path.dirname(n) == n         # a drive or file-system root


# ------------------------------------------------------------------------------------------------------ check
def _writable(d):
    try:
        os.makedirs(d, exist_ok=True)
        fd, p = tempfile.mkstemp(prefix=".kindi-check-", dir=d)
        os.close(fd)
        os.remove(p)
        return True, ""
    except OSError as e:
        return False, str(e)


def _nvml_driver():
    """(driver version string, [card names]) from NVML, or None without an NVIDIA driver"""
    try:
        from .gputel import Nvml
        nv = Nvml()
    except Exception:  # noqa: BLE001
        return None
    lib = nv.lib
    buf = ctypes.create_string_buffer(96)
    ver = buf.value.decode() if lib.nvmlSystemGetDriverVersion(buf, 96) == 0 else "?"
    n, names = ctypes.c_uint(0), []
    if lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) == 0:
        for i in range(n.value):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0:
                nb = ctypes.create_string_buffer(96)
                names.append(nb.value.decode() if lib.nvmlDeviceGetName(h, nb, 96) == 0 else "?")
    return ver, names


def _cuda_driver():
    """cuDriverGetVersion (12090 = CUDA 12.9), or None"""
    for n in (["nvcuda.dll"] if os.name == "nt" else ["libcuda.so.1", "libcuda.so"]):
        try:
            cu = ctypes.CDLL(n)
        except OSError:
            continue
        v = ctypes.c_int(0)
        try:
            if cu.cuDriverGetVersion(ctypes.byref(v)) == 0:
                return v.value
        except AttributeError:
            pass
    return None


def checks(cfg):
    """[(status, name, detail)]; status is ok, warn or FAIL"""
    out = []
    add = lambda s, n, d: out.append((s, n, d))
    add("ok", "kindi", "%s, Python %s, %s %s" % (_version(), platform.python_version(), platform.platform(terse=True),
                                                  platform.machine()))
    state = os.path.normpath(os.path.expanduser(cfg.get("state_dir") or "~/.kindi/state"))
    for name, d in (("home", errlog.home()), ("state", state), ("logs", errlog.log_dir()),
                    ("cpu cache", errlog.cache_dir())):
        ok, why = _writable(d)
        add("ok" if ok else "FAIL", "folder " + name, d if ok else "%s: cannot write (%s)" % (d, why))
    try:
        free = shutil.disk_usage(_nearest(errlog.home())).free
        gb = free / 1e9
        add("ok" if gb >= DISK_WARN_GB else "warn" if gb >= DISK_FAIL_GB else "FAIL", "disk",
            "%.1f GB free for %s%s" % (gb, errlog.home(), "" if gb >= DISK_WARN_GB else
                                       " (the models need 0.5 to 15 GB each, and their packs about as much again)"))
    except OSError as e:
        add("warn", "disk", str(e))
    nv = _nvml_driver()
    if nv is None:
        add("warn", "NVIDIA driver", "not found: Kindi uses the CPU engine (Bonsai models). For an NVIDIA card, "
                                     "install the current driver from nvidia.com")
    else:
        drv = _cuda_driver()
        cuda = "CUDA %d.%d" % (drv // 1000, drv % 1000 // 10) if drv else "CUDA ?"
        add("ok" if nv[1] else "warn", "NVIDIA driver", "%s (%s), %s" % (nv[0], cuda, ", ".join(nv[1]) or "no card"))
    if os.name == "nt":
        for dll in ("vcruntime140.dll", "msvcp140.dll"):
            try:
                ctypes.WinDLL(dll)
                add("ok", dll, "loads")
            except OSError:
                add("FAIL", dll, "missing: the Microsoft Visual C++ runtime. Unpack the whole Kindi folder again, or "
                                 "install the Visual C++ 2015-2022 Redistributable (x64) from microsoft.com")
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
                lp = winreg.QueryValueEx(k, "LongPathsEnabled")[0]
        except OSError:
            lp = 0
        long_home = len(errlog.home()) > 120
        add("warn" if long_home and not lp else "ok", "long paths",
            "on" if lp else "off (Kindi's own paths are short%s)" % (": but KINDI_HOME is long" if long_home else ""))
    try:
        import numpy
        add("ok", "numpy", numpy.__version__)
    except Exception as e:  # noqa: BLE001
        add("FAIL", "numpy", "cannot import: %s" % e)
    if nv is not None and nv[1]:
        try:
            import cupy
            n = cupy.cuda.runtime.getDeviceCount()
            add("ok", "cupy", "%s, %d card(s)" % (cupy.__version__, n))
        except Exception as e:  # noqa: BLE001
            add("FAIL", "cupy", "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
    return out


def _version():
    from . import __version__
    return __version__


def cmd_check(cfg, a):
    rows = checks(cfg)
    if a.json:
        print(json.dumps([{"status": s, "name": n, "detail": d} for s, n, d in rows]))
    else:
        for s, n, d in rows:
            _say("  %-4s  %-16s %s" % (s, n, d))
        bad = sum(s == "FAIL" for s, _, _ in rows)
        _say("kindi check: %s" % ("all checks pass" if not bad else "%d check(s) failed (see above)" % bad))
    return 1 if any(s == "FAIL" for s, _, _ in rows) else 0


# ------------------------------------------------------------------------------------------------------ logs
def cmd_logs(cfg, a):
    d = errlog.log_dir()
    if a.path:
        print(d)
        return 0
    if a.open:
        os.makedirs(d, exist_ok=True)
        if os.name == "nt":
            os.startfile(d)                                 # noqa: S606 - opens Explorer on Kindi's own folder
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            print(d)
        return 0
    try:
        files = sorted((os.path.join(d, n) for n in os.listdir(d)), key=os.path.getmtime, reverse=True)
        files = [f for f in files if os.path.isfile(f) and not (os.path.basename(f).startswith("crash-")
                                                                and os.path.getsize(f) == 0)]
    except OSError:
        files = []
    _say("Kindi logs: %s" % d)
    if not files:
        _say("  (no logs yet)")
        return 0
    if a.tail:
        f = files[0]
        _say("the last %d lines of %s:" % (a.tail, os.path.basename(f)))
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh.readlines()[-a.tail:]:
                sys.stdout.write(line)
        sys.stdout.flush()
        return 0
    for f in files[:10]:
        _say("  %s  %9s  %s" % (time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f))),
                                _human(os.path.getsize(f)), os.path.basename(f)))
    crashes = [f for f in files if os.path.basename(f).startswith("crash-")]
    if crashes:
        _say("native crash: %s (send this file with a bug report)" % crashes[0])
    p, rec = errlog.last_error(d)
    if rec:
        _say("the last error (%s):" % os.path.basename(p))
        for line in rec.splitlines():
            _say("  " + line)
    else:
        _say("no errors recorded")
    return 0


# ------------------------------------------------------------------------------------------------------ reset
def _server_running(cfg):
    """the configured server answers /health (reset must not pull the caches from under it)"""
    host = cfg.get("host") or "127.0.0.1"
    host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with urllib.request.urlopen("http://%s:%s/health" % (host, cfg.get("port") or 8093), timeout=1) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def reset_items(cfg, models=False, sessions=False, logs=False, config=False):
    """[(what, path)] that exist and may be deleted: each one inside a Kindi folder, none of them protected"""
    home = errlog.home()
    state = os.path.normpath(os.path.expanduser(cfg.get("state_dir") or os.path.join(home, "state")))
    cache = errlog.cache_dir()
    roots = [home, state, cache, errlog.log_dir()]
    want = [("GPU kernel caches", os.path.join(state, "kernels")),
            ("saved prompt openings", os.path.join(state, "openings")),
            ("saved agent turns", os.path.join(state, "turns")),
            ("output head choice", os.path.join(state, "head_mode")),
            ("downloaded runtimes (cuBLAS and others)", os.path.join(home, "runtime"))]
    # the CPU library cache: the default folder, or a configured one whose name says it is Kindi's
    if not os.environ.get("KINDI_CPU_CACHE") or "kindi" in os.path.basename(cache).lower():
        want.append(("CPU library cache", cache))
        roots.append(os.path.dirname(cache))
    if sessions:
        want.append(("chat sessions", os.path.join(state, "sessions")))
    if models:
        from .catalog import model_dir
        want.append(("downloaded models", model_dir(cfg)))
        want.append(("model packs made by kindi use", os.path.join(home, "packs")))
        roots.append(os.path.dirname(model_dir(cfg)))
    if logs:
        want.append(("logs", errlog.log_dir()))
        roots.append(os.path.dirname(errlog.log_dir()))
    if config:
        want.append(("settings (kindi.conf)", os.path.join(home, "kindi.conf")))
    roots = [r for r in roots if not _protected(r)]   # a state_dir or pack set to a drive root or the profile
    out = []
    for what, p in want:
        if not os.path.lexists(p) or _protected(p):
            continue
        if not any(_inside(p, r) for r in roots):
            continue
        out.append((what, p))
    return out


def _remove(p):
    if _is_link(p):
        if os.name == "nt" and os.path.isdir(p):
            os.rmdir(p)                          # a junction or directory link: the link only
        else:
            os.unlink(p)
    elif os.path.isdir(p):
        errors = []
        shutil.rmtree(p, onerror=lambda fn, path, exc: errors.append("%s: %s" % (path, exc[1])))
        if errors:
            raise OSError("%d file(s) could not be deleted, e.g. %s" % (len(errors), errors[0]))
    else:
        os.remove(p)


def _confirm(question, yes):
    if yes:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        _say("kindi: not deleting without a terminal to confirm; run again with --yes")
        return False
    try:
        return input(question + " [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def cmd_reset(cfg, a):
    items = reset_items(cfg, a.models, a.sessions, a.logs, a.config)
    if not items:
        _say("kindi reset: nothing to delete")
        return 0
    if not a.dry_run and not a.force and _server_running(cfg):
        _say("kindi reset: a Kindi server answers on port %s; stop it first (or --force)" % cfg.get("port"))
        return 1
    total = 0
    _say("kindi reset %s:" % ("would delete" if a.dry_run else "deletes"))
    for what, p in items:
        n = _size(p)
        total += n
        _say("  %9s  %-40s %s" % (_human(n), what, p))
    kept = [w for w, flag in (("the models (--models)", a.models), ("chat sessions (--sessions)", a.sessions),
                              ("logs (--logs)", a.logs), ("kindi.conf (--config)", a.config)) if not flag]
    if kept:
        _say("kept: %s" % ", ".join(kept))
    if a.dry_run:
        _say("%s in total; nothing deleted (--dry-run)" % _human(total))
        return 0
    if not _confirm("Delete %s?" % _human(total), a.yes):
        return 1
    failed = 0
    for what, p in items:
        try:
            _remove(p)
        except OSError as e:
            failed += 1
            _say("  could not delete %s: %s" % (p, e))
    _say("kindi reset: %s" % ("done" if not failed else "%d item(s) not deleted (files in use? stop Kindi and run "
                                                         "it again)" % failed))
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------------------ uninstall
APP_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Kindi"


def _installed_dir():
    """the InstallLocation that setup.ps1 recorded (HKCU), or None"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, APP_KEY) as k:
            return winreg.QueryValueEx(k, "InstallLocation")[0] or None
    except OSError:
        return None


def _processes_in(d):
    """[(pid, image path)] of the processes whose program is inside folder d (Windows; this process excluded)"""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath } | "
          "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.ExecutablePath }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    mine = {os.getpid(), os.getppid()}
    out = []
    for line in r.stdout.splitlines():
        pid, _, path = line.partition("|")
        if pid.strip().isdigit() and path and _inside(path.strip(), d) and int(pid) not in mine:
            out.append((int(pid), path.strip()))
    return out


def cmd_uninstall(cfg, a):
    if os.name != "nt":
        _say("kindi uninstall removes the Windows package. On Linux, the installer removes what it set up:")
        _say("  bash install.sh --uninstall           (the servers and the image; the models stay)")
        _say("  bash install.sh --uninstall --purge   (also %s)" % errlog.home())
        _say("kindi reset deletes the caches and saved state (kindi reset --help).")
        return 0
    d = _installed_dir()
    if not d or not os.path.isfile(os.path.join(d, "setup.ps1")):
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _say("kindi uninstall: Kindi is not installed with its setup (this copy runs from %s)." % here)
        _say("  Delete that folder to remove it; kindi reset --models deletes the downloads and caches first.")
        return 1
    others = _processes_in(d)
    _say("kindi uninstall removes Kindi from %s: the program, the Start menu items, the sign-in start of Kindi "
         "Monitor, the PATH entry and the Settings > Apps entry." % d)
    _say("  " + ("It also deletes the models, packs, settings, caches and logs (--purge)." if a.purge else
                 "The models and settings stay (%s, %%APPDATA%%\\Kindi); --purge deletes them too." % errlog.home()))
    if others:
        _say("These Kindi programs are running and are stopped first:")
        for pid, path in others:
            _say("  PID %d  %s" % (pid, path))
    if not _confirm("Uninstall Kindi?", a.yes):
        return 1
    # setup.ps1 deletes the folder that this process runs from: a copy of it runs in its own window, after this
    # process and its launcher (kindi.exe) have exited
    tmp = os.path.join(tempfile.gettempdir(), "kindi-uninstall-%d.ps1" % os.getpid())
    shutil.copyfile(os.path.join(d, "setup.ps1"), tmp)
    args = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tmp, "-Uninstall", "-Dir", d,
            "-WaitPid", "%d,%d" % (os.getpid(), os.getppid()), "-Pause"]
    if a.purge:
        args.append("-Purge")
    subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10), close_fds=True)
    _say("kindi uninstall: continues in a new window (log: %s)" % os.path.join(errlog.log_dir(), "setup.log"))
    return 0


# ------------------------------------------------------------------------------------------------------ main
def main(args, cfg_loader):
    p = argparse.ArgumentParser(prog="kindi")
    p.add_argument("--config", dest="config_file")
    sub = p.add_subparsers(dest="cmd")
    sub.required = True                       # the keyword is Python 3.7+; the CUDA 10.2 images run 3.6
    s = sub.add_parser("check", help="first-run checks: folders, disk, NVIDIA driver, runtime libraries")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("logs", help="the log folder and the last error")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--path", action="store_true", help="print the folder only")
    g.add_argument("--open", action="store_true", help="open the folder")
    g.add_argument("--tail", type=int, metavar="N", help="the last N lines of the newest log")
    s = sub.add_parser("reset", help="delete Kindi's caches, saved state and downloaded runtimes")
    s.add_argument("--models", action="store_true", help="also the downloaded models and kindi use packs")
    s.add_argument("--sessions", action="store_true", help="also the saved chat sessions")
    s.add_argument("--logs", action="store_true", help="also the logs")
    s.add_argument("--config", action="store_true", help="also KINDI_HOME/kindi.conf")
    s.add_argument("--dry-run", action="store_true", help="list only")
    s.add_argument("--yes", action="store_true", help="do not ask")
    s.add_argument("--force", action="store_true", help="even when a Kindi server answers")
    s = sub.add_parser("uninstall", help="remove the installed Kindi for Windows")
    s.add_argument("--purge", action="store_true", help="also the models, settings, caches and logs")
    s.add_argument("--yes", action="store_true", help="do not ask")
    a = p.parse_args(args)
    try:
        cfg = cfg_loader(a.config_file)
    except (SystemExit, Exception):  # noqa: BLE001 - these commands also work with a broken kindi.conf
        cfg = {}
    return {"check": cmd_check, "logs": cmd_logs, "reset": cmd_reset, "uninstall": cmd_uninstall}[a.cmd](cfg, a)
