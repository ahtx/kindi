"""U3: stop with a clear message when another process holds the GPU memory the model needs.

Without it a card held by an old Kindi, a notebook or a browser shows up as a CuPy traceback, or (Flash-Next) as a
silent move to fewer hot experts or to plain decoding. check() names the holders (nvidia-smi's compute apps) and the
numbers, and the caller exits with code 3. Only NVIDIA cards are checked; any failure to ask the driver passes."""
import os
import subprocess

EXIT_CODE = 3
MARGIN_MIB = 256


def _run(args):
    try:
        p = subprocess.run(["nvidia-smi"] + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           universal_newlines=True, timeout=20)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def holders(bus_id, runner=None, own_pid=None):
    """[(pid, process name, MiB)] of the other processes on the card with PCI bus id bus_id (the 'xx:yy.z' tail)"""
    out = (runner or _run)(["--query-compute-apps=pid,process_name,used_memory,gpu_bus_id", "--format=csv,noheader,nounits"])
    own = os.getpid() if own_pid is None else own_pid
    rows = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4 or not p[0].isdigit() or int(p[0]) == own:
            continue
        if p[3].lower().endswith(bus_id.lower()[-7:]):
            rows.append((int(p[0]), os.path.basename(p[1]), int(float(p[2])) if p[2].replace(".", "").isdigit() else 0))
    return rows


def verdict(need_mib, free_mib, total_mib, others, what="the model"):
    """None when need_mib fits in free_mib, else the message that says who holds the memory"""
    if free_mib >= need_mib:
        return None
    held = sum(m for _, _, m in others)
    lines = ["kindi: not enough GPU memory for %s: %d MiB needed, %d MiB free of %d MiB." % (what, need_mib, free_mib, total_mib)]
    if others:
        lines.append("Other processes hold %d MiB of this card:" % held)
        lines += ["  pid %d  %s  %d MiB" % o for o in others]
        lines.append("Stop them (for an old Kindi, stop its container or process) and start again. Kindi does not fall back "
                     "to the CPU by itself; set KINDI_DEVICE=cpu to run on the CPU on purpose.")
    else:
        lines.append("No other compute process is listed (the memory may be held by the display, a desktop, or a process in "
                     "another container). Free it, use a smaller context or model, or set KINDI_DEVICE=cpu to run on the CPU.")
    return "\n".join(lines)


def check(need_mib, what="the model", log=print, runner=None):
    """exit with code 3 and the message when the current CUDA device lacks need_mib of free memory"""
    try:
        import cupy as cp
        dev = cp.cuda.Device()
        free, total = cp.cuda.runtime.memGetInfo()
        pci = cp.cuda.runtime.deviceGetPCIBusId(dev.id)
    except Exception:  # noqa: BLE001 - no CuPy or no driver: the engine reports it
        return
    others = holders(str(pci), runner)
    msg = verdict(need_mib, free // 2 ** 20, total // 2 ** 20, others, what)
    if msg:
        log(msg)
        raise SystemExit(EXIT_CODE)


def check_torch(need_gib, device, what, log=print, runner=None):
    """the same for a torch.cuda device (Flash-Next)"""
    try:
        import torch
        free, total = torch.cuda.mem_get_info(device)
        pci = torch.cuda.get_device_properties(device)
        bus = "%02x:%02x.0" % (pci.pci_bus_id, pci.pci_device_id)
    except Exception:  # noqa: BLE001
        return
    others = holders(bus, runner)
    msg = verdict(int(need_gib * 1024), free // 2 ** 20, total // 2 ** 20, others, what)
    if msg:
        log(msg)
        raise SystemExit(EXIT_CODE)
