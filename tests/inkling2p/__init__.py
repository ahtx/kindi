"""Hermetic environment for the Inkling-2 tests: no host ~/.kindi/kindi.conf is read (KINDI_CONFIG points at an empty file).
GPU classes need INK2_GPU_TESTS=1 and a pack (INK2_TEST_PACK); tests that need model files read their paths from INK2_TEST_GSQ,
INK2_TEST_Q4XL, INK2_TEST_DSPARK, INK2_TEST_TEMPLATE, INK2_TEST_PROFILE and skip with a reason when a path is unset."""
import atexit
import os
import shutil
import tempfile

if os.environ.get("KINDI_TEST_HOST_CONFIG") != "1":
    _d = tempfile.mkdtemp(prefix="kindi-test-")
    atexit.register(shutil.rmtree, _d, True)
    _conf = os.path.join(_d, "kindi.conf")
    open(_conf, "w").close()
    os.environ["KINDI_CONFIG"] = _conf


def long_text():
    """A long English text from the repository itself (README + CHANGELOG), for GPU tests that need thousands of tokens."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return "".join(open(os.path.join(root, n), encoding="utf-8").read() for n in ("README.md", "CHANGELOG.md"))


def have_cuda():
    """True when CuPy can see a CUDA device (tests that build device arrays skip otherwise)."""
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False
