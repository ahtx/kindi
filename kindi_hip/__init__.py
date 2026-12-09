"""kindi_hip — Standalone, zero-CuPy, zero-Docker AMD ROCm HIP add-on backend for Kindi 0.9.6.

Primary target:   AMD Radeon RX 6700 XT (gfx1031, RDNA2, 12 GB) on native Windows (C:\\Rocm10\\bin) & Linux.
Secondary target: AMD Radeon RX 580     (gfx803, Polaris, 8 GB) via HIP SDK 5.7.1 / Linux ROCm.

Zero edits to core `kindi/` files. Quick start:
    python -m kindi_hip probe
    python -m kindi_hip smoke
    python -m kindi_hip bench
    python -m kindi_hip serve --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

from typing import Dict, Optional

__version__ = "0.1.0"


def install(device: int = 0, apply_patches: bool = True, force: bool = False) -> Dict[str, object]:
    """Initialize ROCm HIP runtime, install drop-in `cupy` shim, and configure Kindi patches."""
    from .cupy_shim import install_cupy_shim
    from .patches import configure_environment, install_runtime_patches
    from .rocm import get_runtime

    rt = get_runtime()
    info = rt.query_device(device)
    env_applied = configure_environment(info) if apply_patches else {}
    install_cupy_shim(force=force)
    if apply_patches:
        install_runtime_patches()
    return {
        "device": info,
        "paths": rt.paths,
        "env_applied": env_applied,
        "hip_runtime_version": rt.runtime_version(),
        "hiprtc_version": rt.hiprtc_version(),
        "rocblas_loaded": rt.rocblas is not None,
        "hipblas_loaded": rt.hipblas is not None,
        "tensile": rt.check_tensile(device),
    }


def probe(device: Optional[int] = None) -> Dict[str, object]:
    """Discover ROCm libraries and query all (or one) AMD GPU without modifying `sys.modules`."""
    from .replay import replay_status
    from .rocm import discover_rocm, get_runtime

    paths = discover_rocm()
    result: Dict[str, object] = {
        "paths": paths,
        "replay": replay_status(),
        "devices": [],
        "tensile": {},
        "error": None,
    }
    if not paths.hip_lib:
        result["error"] = "No AMD HIP runtime library (amdhip64*.dll / libamdhip64.so) discovered"
        return result
    try:
        rt = get_runtime(paths)
        result["hip_runtime_version"] = rt.runtime_version()
        result["hiprtc_version"] = rt.hiprtc_version()
        result["rocblas_loaded"] = rt.rocblas is not None
        result["hipblas_loaded"] = rt.hipblas is not None
        result["hipblas_v2"] = rt.hipblas_v2
        count = rt.device_count()
        indices = [device] if device is not None else list(range(count))
        devs = [rt.query_device(i, refresh=True) for i in indices]
        result["devices"] = devs
        result["tensile"] = {d.index: rt.check_tensile(d.index, refresh=True) for d in devs}
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
    return result
