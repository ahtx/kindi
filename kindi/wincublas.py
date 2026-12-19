# SPDX-License-Identifier: AGPL-3.0-only
"""NVIDIA cuBLAS for Nemotron E4B (the Gemma 4 engine) in the Windows package, downloaded when E4B is chosen.

The engine's prompt products run on cuBLAS through CuPy. The Windows package has CuPy, NVRTC and the CUDA runtime, but
not cuBLAS: its two DLLs (cublas64_12.dll and cublasLt64_12.dll) take 771 MB, about four times the rest of the package.
So `kindi use nemotron-e4b`, or the first start of an E4B pack, gets them once: the pinned nvidia-cublas-cu12 wheel from
PyPI (553 MB, sha256 checked), of which only the two DLLs are kept, in KINDI_HOME/runtime/cublas-VERSION/bin
(~/.kindi). kindi.cudainc.win_dll_dirs adds that folder to the DLL search path. Users who do not choose E4B download
nothing. Without internet: `kindi runtime cublas --from FILE` with the wheel copied from another computer.

Elsewhere (Linux, a CUDA toolkit, a venv with nvidia-cublas-cu12) cuBLAS already loads and nothing happens."""
import hashlib
import os
import shutil
import zipfile

VERSION = "12.9.1.4"          # the CUDA 12.9 set of the package's NVRTC 12.9.86 and CUDA runtime 12.9.79
WHEEL = "nvidia_cublas_cu12-%s-py3-none-win_amd64.whl" % VERSION
URL = ("https://files.pythonhosted.org/packages/45/a1/a17fade6567c57452cfc8f967a40d1035bb9301db52f27808167fbb2be2f/"
       + WHEEL)
SHA = "1e5fee10662e6e52bd71dec533fbbd4971bb70a5f24f3bc3793e5c2e9dc640bf"
SIZE = 553153899
DLLS = ("cublas64_12.dll", "cublasLt64_12.dll")
MEMBER = "nvidia/cublas/bin/"
UNPACKED = 771 * 10 ** 6       # the two DLLs on disk


def home():
    return os.path.normpath(os.path.expanduser(os.environ.get("KINDI_HOME") or "~/.kindi"))


def bin_dir():
    """the folder of the downloaded DLLs (it may not exist)"""
    return os.path.join(home(), "runtime", "cublas-" + VERSION, "bin")


def installed():
    d = bin_dir()
    return os.path.isfile(os.path.join(d, ".sha256-ok")) and all(os.path.isfile(os.path.join(d, n)) for n in DLLS)


def cublas_loads():
    """CuPy's cuBLAS module loads (a failed extension import is not cached: this can be asked again)"""
    try:
        from cupy_backends.cuda.libs import cublas  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def _offline(err):
    return ("kindi: Nemotron E4B needs NVIDIA cuBLAS on Windows, and the download failed (%s).\n"
            "  Without internet: on another computer download\n    %s\n  (%d bytes, sha256 %s), copy it here and run\n"
            "    kindi runtime cublas --from FILE\n"
            "  Behind a proxy: Kindi uses the Windows proxy setting and HTTPS_PROXY; a proxy that needs a login or a\n"
            "  PAC script is not supported. KINDI_CUBLAS_URL can name a copy of the file on your own server."
            % (err, URL, SIZE, SHA))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def install(log=print, wheel=None):
    """put the two DLLs into bin_dir(): from WHEEL (a local file) or downloaded (resumed, sha256 checked)"""
    d = bin_dir(); rt = os.path.dirname(d)
    os.makedirs(rt, exist_ok=True)
    free = shutil.disk_usage(rt).free
    need = UNPACKED + (0 if wheel else SIZE)
    if free < need:
        raise SystemExit("kindi: NVIDIA cuBLAS for Nemotron E4B needs %.1f GB free in %s; %.1f GB are free"
                         % (need / 1e9, rt, free / 1e9))
    if wheel:
        wheel = os.path.abspath(os.path.expanduser(wheel))
        if not os.path.isfile(wheel):
            raise SystemExit("kindi: %s does not exist" % wheel)
        log("checking %s" % wheel)
        if _sha256(wheel) != SHA:
            raise SystemExit("kindi: %s is not %s (its sha256 differs from %s)" % (wheel, WHEEL, SHA))
        src = wheel
    else:
        import urllib.error
        from .catalog import _download
        src = os.path.join(rt, WHEEL)
        url = os.environ.get("KINDI_CUBLAS_URL") or URL
        log("Nemotron E4B needs NVIDIA cuBLAS on Windows: downloading %s (%.0f MB, once) from %s"
            % (WHEEL, SIZE / 1e6, url))
        try:
            _download(url, src, SIZE, SHA, log)
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise SystemExit(_offline(getattr(e, "reason", None) or e))
    tmp = d + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with zipfile.ZipFile(src) as z:
        for n in DLLS:
            with z.open(MEMBER + n) as r, open(os.path.join(tmp, n), "wb") as w:
                shutil.copyfileobj(r, w, 1 << 22)
    with open(os.path.join(tmp, ".sha256-ok"), "w") as f:
        f.write("%s  %s\n" % (SHA, WHEEL))
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    if src != wheel:
        os.remove(src)                 # the wheel itself is not needed any more
    log("NVIDIA cuBLAS %s is in %s" % (VERSION, d))
    return d


def ensure(log=print, wheel=None):
    """on Windows, make CuPy's cuBLAS load: nothing when it already does; else the downloaded DLLs (getting them
    first if needed). Returns the folder used, or None. Raises SystemExit with what to do when that is not possible."""
    if os.name != "nt":
        return None
    if wheel is None and cublas_loads():
        return None
    if wheel is not None or not installed():
        install(log, wheel)
    from .cudainc import add_dll_dir
    d = bin_dir()
    add_dll_dir(d)
    if not cublas_loads():
        raise SystemExit("kindi: NVIDIA cuBLAS in %s does not load; delete that folder and run kindi runtime cublas "
                         "again" % d)
    return d
