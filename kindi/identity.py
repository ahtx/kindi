"""Who this server process is, for /health: a monitor that finds one server at several addresses (IP aliases, the
LAN and Tailscale, a relay or port forward) groups them by this id.

`instance_id` is random, made once per process start, so two servers on one machine never share it and a restarted
server is a new instance. `host` is the machine's name; `machine` is a short hash of the OS machine id (the id itself
is not sent).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import hashlib
import socket
import sys
import uuid

INSTANCE_ID = uuid.uuid4().hex


def _machine_raw():
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
                return str(winreg.QueryValueEx(k, "MachineGuid")[0])
        except OSError:
            return ""
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            with open(p, encoding="ascii") as f:
                v = f.read().strip()
                if v:
                    return v
        except OSError:
            continue
    return ""


def machine_hash(raw=None):
    raw = _machine_raw() if raw is None else raw
    return hashlib.sha256(("kindi:" + raw).encode()).hexdigest()[:16] if raw else ""


_MACHINE = None


def fields():
    """{"instance": {"id", "host", "machine"}} for /health"""
    global _MACHINE
    if _MACHINE is None:
        _MACHINE = machine_hash()
    out = {"id": INSTANCE_ID, "host": socket.gethostname()}
    if _MACHINE:
        out["machine"] = _MACHINE
    return {"instance": out}
