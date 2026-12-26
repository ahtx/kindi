"""One place for Kindi's error logs, on every OS (1.4).

    Windows   %LOCALAPPDATA%\\Kindi\\logs   (Kindi Monitor's monitor.log and serve-PORT.log are there too)
    Linux     KINDI_HOME/logs (default ~/.kindi/logs)
    KINDI_LOG_DIR replaces both.

`python -m kindi` runs its command through run(): an error that stops a command (a "kindi: ..." message or an
unexpected traceback) is appended to kindi-YYYY-MM-DD.log with the time, the process id, the Kindi version and the
command line. A native crash (a fault in a CUDA or CPU library) is written by faulthandler to crash-*-PID.log; the file
is deleted again when the process ends normally, so only crashes stay. `kindi logs` shows the folder and the last
error. Logging never changes what a command does: every failure to write a log is ignored.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import atexit
import os
import platform
import sys
import time
import traceback

KEEP_DAYS = 30                 # kindi-*.log and crash-*.log older than this are deleted when a command starts
MARK = "---- "                 # the first line of each record in kindi-*.log


def home():
    """KINDI_HOME (default ~/.kindi): models, packs, downloaded runtimes, the default config"""
    return os.path.normpath(os.path.expanduser(os.environ.get("KINDI_HOME") or "~/.kindi"))


def cache_dir():
    """the folder of the CPU libraries and other build caches (KINDI_CPU_CACHE, default ~/.cache/kindi)"""
    return os.path.normpath(os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache",
                                                                              "kindi"))


def log_dir():
    d = os.environ.get("KINDI_LOG_DIR")
    if d:
        return os.path.normpath(os.path.expanduser(d))
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return os.path.join(os.environ["LOCALAPPDATA"], "Kindi", "logs")
    return os.path.join(home(), "logs")


def _version():
    try:
        from . import __version__
        return __version__
    except Exception:  # noqa: BLE001 - a log line must not fail on a broken import
        return "?"


def _open_dir():
    d = log_dir()
    os.makedirs(d, exist_ok=True)
    return d


def record(argv, text):
    """append one record to today's kindi-YYYY-MM-DD.log; return the file, or None when it cannot be written"""
    try:
        path = os.path.join(_open_dir(), time.strftime("kindi-%Y-%m-%d.log"))
        head = "%s%s pid %d kindi %s %s python %s\n" % (MARK, time.strftime("%Y-%m-%d %H:%M:%S"), os.getpid(),
                                                        _version(), platform.platform(terse=True),
                                                        platform.python_version())
        body = "kindi %s\n%s\n" % (" ".join(argv), text.rstrip("\n"))
        with open(path, "a", encoding="utf-8", errors="replace") as f:     # one write: records do not interleave
            f.write(head + body)
        return path
    except Exception:  # noqa: BLE001
        return None


def prune(now=None):
    """delete this folder's kindi-*.log and crash-*.log older than KEEP_DAYS, and empty crash files older than a
    day (a process that was killed leaves its empty crash file). Other files (the monitor's) are not touched."""
    now = now or time.time()
    try:
        d = log_dir()
        for name in os.listdir(d):
            if not (name.endswith(".log") and name.startswith(("kindi-", "crash-"))):
                continue
            p = os.path.join(d, name)
            try:
                st = os.stat(p)
                if now - st.st_mtime > KEEP_DAYS * 86400 or (name.startswith("crash-") and st.st_size == 0
                                                             and now - st.st_mtime > 86400):
                    os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


class _Crash:
    """faulthandler's file for this process; deleted at a normal exit"""
    f = None
    path = None


def _crash_start():
    try:
        import faulthandler
        if faulthandler.is_enabled():        # python -X faulthandler or PYTHONFAULTHANDLER: the user's choice stays
            return
        _Crash.path = os.path.join(_open_dir(), time.strftime("crash-%Y-%m-%d-%H%M%S") + "-%d.log" % os.getpid())
        _Crash.f = open(_Crash.path, "w", encoding="utf-8")
        faulthandler.enable(file=_Crash.f, all_threads=True)
        atexit.register(_crash_end)
    except Exception:  # noqa: BLE001
        _Crash.f = _Crash.path = None


def _crash_end():
    try:
        import faulthandler
        faulthandler.disable()
        _Crash.f.close()
        os.remove(_Crash.path)
    except Exception:  # noqa: BLE001
        pass


def run(main, argv=None):
    """run main() with the error log; return its exit code. KINDI_ERROR_LOG=0 turns the log off."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.environ.get("KINDI_ERROR_LOG", "1") == "0":
        return main()
    prune()
    _crash_start()
    try:
        return main()
    except KeyboardInterrupt:
        raise
    except SystemExit as e:
        if isinstance(e.code, str) and e.code.strip():     # a "kindi: ..." stop; numbers (argparse, rc) are not errors
            record(argv, e.code)
        raise
    except BaseException:  # noqa: BLE001 - an unexpected error: printed as Python would, and recorded
        text = traceback.format_exc()
        sys.stderr.write(text)
        path = record(argv, text)
        if path:
            sys.stderr.write("kindi: this error is also in %s (kindi logs shows the last one)\n" % path)
        sys.stderr.flush()
        return 1


def last_error(d=None):
    """(file, record text) of the newest record in the newest kindi-*.log that has one, else (None, None)"""
    d = d or log_dir()
    try:
        names = sorted((n for n in os.listdir(d) if n.startswith("kindi-") and n.endswith(".log")), reverse=True)
    except OSError:
        return None, None
    for n in names:
        p = os.path.join(d, n)
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        i = 0 if text.startswith(MARK) else -1
        j = text.rfind("\n" + MARK)
        if j >= 0:
            i = j + 1
        if i >= 0:
            return p, text[i:].rstrip("\n")
    return None, None
