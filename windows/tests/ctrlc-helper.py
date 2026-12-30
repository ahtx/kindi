"""launcher-kill.ps1 case 3: Ctrl+C in kindi.exe's console. Runs in its own (hidden) console, started by the test:
clears the inherited "ignore Ctrl+C" flag (programs started from scripts and agents often carry it), starts kindi.exe
(kindi route, no card) in this console, writes "ready" with the launcher's PID when the port listens, waits for the
test's "go" file, then sends CTRL_C_EVENT to every process of this console (it ignores the event itself through a
handler routine, as kindi.exe does) and writes how long the port and kindi.exe took to go.
    python ctrlc-helper.py KINDI_EXE PORT STATE_DIR
Standard library only (the Kindi folder's embeddable Python runs it).
Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only."""
import ctypes
import json
import os
import socket
import subprocess
import sys
import time

exe, port, state = sys.argv[1], int(sys.argv[2]), sys.argv[3]
k = ctypes.windll.kernel32


def write(name, obj):
    tmp = os.path.join(state, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, os.path.join(state, name))


def listening():
    s = socket.socket()
    s.settimeout(0.2)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


k.SetConsoleCtrlHandler(None, False)                  # the inherited ignore flag off: kindi.exe must not inherit it
p = subprocess.Popen([exe, "route", "--to", "placeholder=http://127.0.0.1:9", "--port", str(port)])
t0 = time.time()
while not listening():
    if p.poll() is not None or time.time() - t0 > 120:
        write("result", {"error": "kindi.exe exited (%s) or did not listen within 120 s" % p.poll()})
        sys.exit(1)
    time.sleep(0.2)
write("ready", {"launcher": p.pid})
while not os.path.exists(os.path.join(state, "go")):
    if time.time() - t0 > 300:
        p.kill()
        write("result", {"error": "no go file within 300 s"})
        sys.exit(1)
    time.sleep(0.1)
HANDLER = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)(lambda t: 1)
k.SetConsoleCtrlHandler(HANDLER, True)                # this helper stays; every other process of the console gets it
t1 = time.time()
ok = k.GenerateConsoleCtrlEvent(0, 0)                 # CTRL_C_EVENT to the whole console (it cannot target a group)
port_s = exit_s = None
while time.time() - t1 < 20 and (port_s is None or exit_s is None):
    if port_s is None and not listening():
        port_s = round(time.time() - t1, 2)
    if exit_s is None and p.poll() is not None:
        exit_s = round(time.time() - t1, 2)
    time.sleep(0.05)
if p.poll() is None:
    p.kill()
write("result", {"sent": bool(ok), "port_closed_s": port_s, "launcher_exit_s": exit_s, "launcher_code": p.poll()})
