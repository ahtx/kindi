"""Unit tests for the Docker Desktop guard that install.ps1 installs on Windows.

The guard is the Python script embedded in install.ps1 as $GuardScript. It runs inside the Kindi WSL distribution
and repairs a Kindi container that is in a Docker restart loop after a Docker Desktop restart (the data folder is
not mounted, /data is empty, the server exits). These tests read the script out of install.ps1 (so a change to the
embedded script is tested too), run it in a module namespace and replace its docker runner (_docker) with a fake.

Run with `python tests/test_kindi_guard.py` (standard library only), or with pytest.
"""
import errno
import json
import os
import re
import shutil
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_PS1 = os.path.join(os.path.dirname(HERE), "install.ps1")
MOUNT_FMT = '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Source}}{{end}}{{end}}'
LABEL_FMT = '{{.Id}} {{index .Config.Labels "kindi.guard.probe"}}'
CREATED_PROBE_ID = "created-probe-id"


def guard_source():
    with open(INSTALL_PS1, encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"\$GuardScript = @'\r?\n(.*?)\r?\n'@", text, re.S)
    if not m:
        raise AssertionError("install.ps1 has no $GuardScript here-string")
    return m.group(1).replace("\r\n", "\n")


def load_guard():
    mod = types.ModuleType("kindi_guard")
    mod.__dict__["__name__"] = "kindi_guard"     # do not run main() at import
    exec(compile(guard_source(), "kindi-guard.py", "exec"), mod.__dict__)
    return mod


class FakeDocker(object):
    """Stands in for the guard's _docker(): answers `docker inspect` from tables and records every call."""

    def __init__(self, states=None, mounts=None, images=None, fail_create=None, ids=None, labels=None, taken=None,
                 created=None, available=True):
        self.states = states or {}
        self.mounts = mounts or {}
        self.images = images or {}
        self.fail_create = set(fail_create or ())
        self.ids = ids or {}
        self.labels = labels or {}
        self.taken = set(taken or ())
        self.created = created or {}
        self.available = available
        self.restart_code = 0
        self.calls = []

    def __call__(self, args, timeout=120):
        args = list(args)
        self.calls.append(args)
        cmd = args[0]
        if cmd == "version":
            return (0, "29.10.2") if self.available else (1, "")
        if cmd == "inspect":
            fmt, name = args[2], args[3]
            if fmt == "{{json .State}}":
                return (0, json.dumps(self.states[name])) if name in self.states else (1, "")
            if fmt == MOUNT_FMT:
                return (0, self.mounts[name]) if self.mounts.get(name) else (1, "")
            if fmt == "{{.Image}}":
                return (0, self.images[name]) if self.images.get(name) else (1, "")
            if fmt == "{{.Id}}":
                if name in self.ids or name in self.taken or name in self.labels:
                    return (0, self.ids.get(name, "id-" + name))
                return (1, "")
            if fmt == "{{.Created}}":
                return (0, self.created[name]) if self.created.get(name) else (1, "")
            if fmt == LABEL_FMT:
                # docker inspect (with .strip() in _docker) prints the id and an empty label for an existing
                # unlabelled container (rc 0); a missing container fails (rc 1)
                if name in self.labels:
                    return (0, "%s %s" % (self.ids.get(name, "id-" + name), self.labels[name]))
                if name in self.taken:
                    return (0, self.ids.get(name, "id-" + name))
                return (1, "")
            raise AssertionError("unexpected docker inspect format: %s" % fmt)
        if cmd == "create":
            image = args[args.index("--") + 1]        # the image follows --, so it cannot be read as an option
            probe = args[args.index("--name") + 1]
            if image in self.fail_create or probe in self.taken:
                return (1, "")
            return (0, CREATED_PROBE_ID)
        if cmd == "rm":
            return (0, "")
        if cmd == "restart":
            return (self.restart_code, "")
        raise AssertionError("unexpected docker command: %s" % cmd)

    def names(self):
        return [c[0] for c in self.calls]

    def calls_of(self, cmd):
        return [c for c in self.calls if c[0] == cmd]


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.g = load_guard()
        self.tmp = tempfile.mkdtemp(prefix="kindi-guard-test-")
        self.install_json = os.path.join(self.tmp, "install.json")
        self.g.INSTALL_JSON = self.install_json
        self.write_servers([{"container": "kindi", "image": "kindi:1.2.2", "port": 8093}])
        self.running = {"Status": "running", "Running": True, "Restarting": False, "ExitCode": 0,
                        "StartedAt": "2026-12-25T10:00:00Z"}
        self.restarting = {"Status": "restarting", "Running": True, "Restarting": True, "ExitCode": 1}
        self.exited = {"Status": "exited", "Running": False, "Restarting": False, "ExitCode": 1}
        self.stopped = {"Status": "exited", "Running": False, "Restarting": False, "ExitCode": 0}
        self.killed_by_docker_stop = {"Status": "exited", "Running": False, "Restarting": False, "ExitCode": 137}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_servers(self, servers):
        with open(self.install_json, "w", encoding="utf-8") as f:
            json.dump({"version": "1.2.2", "servers": servers}, f)

    def docker(self, states=None, mounts=None, images=None, fail_create=None, ids=None, labels=None, taken=None,
               created=None, available=True):
        d = FakeDocker(states, {"kindi": "/home/user/.kindi"} if mounts is None else mounts, images, fail_create, ids,
                       labels, taken, created, available)
        self.g._docker = d
        return d

    # ------------------------------------------------------------------ the script and its wiring

    def test_guard_script_is_embedded_in_install_ps1(self):
        src = guard_source()
        for name in ("servers", "state_of", "crash_looping", "data_mount", "container_id", "probe_name",
                     "warm_mount", "repair", "check", "acquire_lock", "main"):
            self.assertIn("def %s(" % name, src)

    def test_install_ps1_wires_the_guard(self):
        with open(INSTALL_PS1, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("kindi-guard.py", text)
        self.assertIn("$AppName Docker Desktop guard.lnk", text)
        self.assertIn("--exec python3", text)

    def test_install_ps1_stops_the_guard_processes(self):
        # stopping conhost alone leaves wsl.exe and python3 running: stop the guard in the distribution (exact
        # script path, as the recorded user) and the Windows launcher tree from the upgrade, switch and uninstall
        with open(INSTALL_PS1, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("function Stop-Guard", text)
        self.assertIn("'^python3[[:space:]]+' + [regex]::Escape($lp) + '$'", text)
        self.assertIn("if ($one -ne $d -and @(Get-GuardProcs $one).Count -eq 0) { continue }", text)  # no boot of a guardless old distro
        self.assertIn("function Wait-GuardGone", text)
        self.assertIn("ParentProcessId=$($p.ProcessId)", text)
        self.assertIn('Stop-Guard $Distro $oldGuardDistros "$($st.user)"', text)   # upgrade and switch away
        self.assertIn('Stop-Guard $d $oldGuardDistros "$($st.user)"', text)        # uninstall
        # the Docker Engine keep-alive is stopped with Stop-HiddenHelper (upstream 1.3.x), which also stops its child
        self.assertIn('Stop-HiddenHelper "-d $d --exec /bin/sleep infinity" | Out-Null', text)
        # -Purge stops the guard before install.sh deletes the lock file; the shortcut is removed after install.sh
        self.assertLess(text.index("Act 'stop the Docker Desktop guard before purging ~/.kindi'"),
                        text.index('Act "install.sh $($ua -join'))
        self.assertGreater(text.index("Act 'stop and remove the Docker Desktop guard'"),
                           text.index('Act "install.sh $($ua -join'))

    def test_install_ps1_finds_a_running_guard_by_its_command_line(self):
        # after a reboot the Startup item starts a guard whose PID is not guardPid in state.json: find it by its
        # command line so a re-run replaces it and removal stops it, but never match another distro's guard or an
        # unrelated process that mentions the script
        with open(INSTALL_PS1, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("function Get-GuardProcs", text)
        self.assertIn("if ($_.Name -notin @('conhost.exe', 'wsl.exe')) { return $false }", text)
        self.assertIn("$cl -notmatch '--headless'", text)
        self.assertIn("(?:-d|--distribution)", text)
        self.assertIn(r"--exec\s+python3", text)
        self.assertIn("Get-GuardProcs $d $OldDistro", text)
        self.assertIn("Get-GuardProcs $Distro $oldGuardDistros", text)
        self.assertNotIn("[regex]::Escape('kindi-guard.py')", text)   # guardPid alone is stale after a reboot
        self.assertIn("Set-Prop $st 'guardDistro' $Distro", text)
        self.assertIn("Set-Prop $st 'prevDistro' $st.distro", text)   # Select-Distro keeps the old distro
        self.assertIn("@($st.guardDistro, $st.prevDistro)", text)     # both candidates are kept
        self.assertIn("-not $st.prevDistro", text)                    # the first old distro is not overwritten

    def test_install_ps1_keeps_the_keep_alive_removal_and_the_guard_in_desktop_mode(self):
        # merged with upstream 1.3.x: in Docker Desktop mode a stale keep-alive is removed AND the guard is
        # installed; the guard block is not chained as "elseif", which would skip the keep-alive removal
        with open(INSTALL_PS1, encoding="utf-8") as f:
            text = f.read()
        self.assertIn('Act "remove the WSL keep-alive (Docker Engine is not used)"', text)
        self.assertIn("  if ($script:Mode -eq 'desktop') {", text)
        self.assertNotIn("elseif ($script:Mode -eq 'desktop')", text)
        # the removal condition: either the Startup item or a running keep-alive (not the Startup item alone)
        self.assertIn('if ((Test-Path $kstartup) -or @(Get-HiddenHelper "-d $Distro --exec /bin/sleep infinity").Count) {', text)
        self.assertIn('Stop-HiddenHelper "-d $Distro --exec /bin/sleep infinity" | Out-Null', text)
        self.assertLess(text.index('Act "remove the WSL keep-alive (Docker Engine is not used)"'),
                        text.index("  if ($script:Mode -eq 'desktop') {"))

    def test_install_ps1_only_claims_the_guard_runs_when_it_was_installed(self):
        with open(INSTALL_PS1, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("$script:GuardInstalled = $true", text)
        self.assertIn("$script:Mode -eq 'desktop' -and $script:GuardInstalled", text)

    # ------------------------------------------------------------------ one guard at a time

    def _fake_fcntl(self, flock):
        fake = types.ModuleType("fcntl")
        fake.LOCK_EX = 2
        fake.LOCK_NB = 4
        fake.flock = flock
        import sys
        old = sys.modules.get("fcntl")
        sys.modules["fcntl"] = fake
        return fake, old

    def _restore_fcntl(self, old):
        import sys
        if old is None:
            del sys.modules["fcntl"]
        else:
            sys.modules["fcntl"] = old

    def test_only_one_guard_runs_at_a_time(self):
        # the Startup item and an installer run must not both guard; an exclusive non-blocking flock decides
        first = None
        calls = []
        def flock(fd, op):
            calls.append(op)
            if len(calls) > 1:
                raise BlockingIOError(errno.EAGAIN, "another guard holds the lock")
        fake, old = self._fake_fcntl(flock)
        try:
            first = self.g.acquire_lock()
            self.assertIsNotNone(first)
            self.assertIsNone(self.g.acquire_lock())
        finally:
            self._restore_fcntl(old)
            if first is not None:
                first.close()
        self.assertEqual(calls, [fake.LOCK_EX | fake.LOCK_NB] * 2)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "kindi-guard.lock")))

    def test_acquire_lock_does_not_hide_real_errors(self):
        # a lock that cannot be used (EACCES is not flock's "held" errno; missing folder) must not look like
        # "another guard holds the lock"
        for err in (errno.EINVAL, errno.EACCES, errno.ENOTSUP):
            def flock(fd, op, err=err):
                raise OSError(err, os.strerror(err))
            fake, old = self._fake_fcntl(flock)
            try:
                with self.assertRaises(OSError):
                    self.g.acquire_lock()
                with self.assertRaises(OSError):
                    self.g.acquire_lock(os.path.join(self.tmp, "missing-folder", "kindi-guard.lock"))
            finally:
                self._restore_fcntl(old)

    def test_main_exits_when_another_guard_holds_the_lock(self):
        called, acquisitions = [], []
        def acquire():
            acquisitions.append(1)
            return None
        self.g.acquire_lock = acquire
        self.g.check = lambda *a: called.append(a)
        def no_sleep(s):
            raise AssertionError("main slept instead of exiting when another guard holds the lock")
        old_sleep = self.g.time.sleep
        self.g.time.sleep = no_sleep
        try:
            self.g.main()           # returns at once
        finally:
            self.g.time.sleep = old_sleep
        self.assertEqual(acquisitions, [1])
        self.assertEqual(called, [])

    def test_main_exits_when_fcntl_is_missing(self):
        import sys
        called = []
        self.g.check = lambda *a: called.append(a)
        def no_sleep(s):
            raise AssertionError("main slept instead of exiting when fcntl is missing")
        old_sleep = self.g.time.sleep
        self.g.time.sleep = no_sleep
        old = sys.modules.get("fcntl")
        sys.modules["fcntl"] = None             # import fcntl raises ImportError
        try:
            self.g.main()                       # returns at once, does not retry
        finally:
            self.g.time.sleep = old_sleep
            if old is None:
                del sys.modules["fcntl"]
            else:
                sys.modules["fcntl"] = old
        self.assertEqual(called, [])

    def test_main_keeps_trying_when_the_lock_cannot_be_taken(self):
        # an error (for example ~/.kindi is not writable yet) is logged and retried, not treated as "another guard"
        results = [OSError("~/.kindi is not writable"), None]
        def acquire():
            r = results.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        called, sleeps = [], []
        self.g.acquire_lock = acquire
        self.g.check = lambda *a: called.append(a)
        old_sleep = self.g.time.sleep
        self.g.time.sleep = lambda s: sleeps.append(s)
        try:
            self.g.main()           # first attempt errors (logged, sleeps), second returns None (guard running)
        finally:
            self.g.time.sleep = old_sleep
        self.assertEqual(called, [])
        self.assertEqual(sleeps, [self.g.POLL_SECONDS])
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("cannot take the guard lock", text)

    def test_main_logs_the_first_check_error_of_each_kind(self):
        # a bug in check() must not be silent: the first exception of each kind (its type) is logged once, not on
        # every poll, even when kinds alternate (remembered until a good pass)
        class StopLoop(Exception):
            pass
        errors = [ValueError("boom"), ValueError("boom"), TypeError("other"), ValueError("boom"),
                  TypeError("other")]
        def check(*a):
            raise errors.pop(0)
        def sleep(s):
            if not errors:
                raise StopLoop()
        self.g.acquire_lock = lambda: object()
        self.g.check = check
        old_sleep = self.g.time.sleep
        self.g.time.sleep = sleep
        try:
            with self.assertRaises(StopLoop):
                self.g.main()
        finally:
            self.g.time.sleep = old_sleep
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if "check failed" in l]
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("ValueError: boom", lines[0])
        self.assertIn("TypeError: other", lines[1])

    def test_main_logs_a_check_error_again_when_its_message_changes(self):
        # a different message of the same exception type is a new failure to diagnose: log it, still one entry per
        # type, and do not repeat an identical message
        class StopLoop(Exception):
            pass
        errors = [ValueError("boom"), ValueError("boom"), ValueError("boom 2"), ValueError("boom 2")]
        def check(*a):
            raise errors.pop(0)
        def sleep(s):
            if not errors:
                raise StopLoop()
        self.g.acquire_lock = lambda: object()
        self.g.check = check
        old_sleep = self.g.time.sleep
        self.g.time.sleep = sleep
        try:
            with self.assertRaises(StopLoop):
                self.g.main()
        finally:
            self.g.time.sleep = old_sleep
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if "check failed" in l]
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("ValueError: boom", lines[0])
        self.assertIn("ValueError: boom 2", lines[1])

    def test_main_logs_a_check_error_again_after_a_good_pass(self):
        # once check() works again, the next failure is a new incident and is logged again
        class StopLoop(Exception):
            pass
        results = [ValueError("boom"), None, ValueError("boom")]
        def check(*a):
            r = results.pop(0)
            if r is not None:
                raise r
        def sleep(s):
            if not results:
                raise StopLoop()
        self.g.acquire_lock = lambda: object()
        self.g.check = check
        old_sleep = self.g.time.sleep
        self.g.time.sleep = sleep
        try:
            with self.assertRaises(StopLoop):
                self.g.main()
        finally:
            self.g.time.sleep = old_sleep
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if "check failed" in l]
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("ValueError: boom", lines[0])
        self.assertIn("ValueError: boom", lines[1])

    def test_log_falls_back_when_the_install_folder_cannot_be_written(self):
        fallback = os.path.join(self.tmp, "fallback.log")
        self.g.FALLBACK_LOG = fallback
        self.g.INSTALL_JSON = os.path.join(self.tmp, "missing-folder", "install.json")
        self.g.log("cannot take the guard lock: test")
        with open(fallback, encoding="utf-8") as f:
            self.assertIn("cannot take the guard lock: test", f.read())

    # ------------------------------------------------------------------ install.json

    def test_servers_read_install_json(self):
        self.write_servers([{"container": "kindi", "image": "kindi:1.2.2", "port": 8093},
                            {"container": "kindi-2", "image": "kindi:1.2.2", "port": 8094},
                            {"image": "no container name"}])
        self.assertEqual([s["container"] for s in self.g.servers()], ["kindi", "kindi-2"])

    def test_servers_without_install_json_is_empty(self):
        os.remove(self.install_json)
        self.assertEqual(self.g.servers(), [])
        with open(self.install_json, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(self.g.servers(), [])

    def test_servers_reject_invalid_container_names(self):
        # a value that docker would read as an option (or a malformed name) must never reach the docker command line
        self.write_servers([{"container": "kindi"},
                            {"container": "--privileged"},
                            {"container": "kindi; rm -rf /"},
                            {"container": "kindi 2"},
                            {"container": ".kindi"},
                            {"container": "kindi\n"},
                            {"container": "kindi\r\n"},
                            {"container": "kindi\t"},
                            {"container": "//kindi"},
                            {"container": ""},
                            {"container": 7},
                            {"container": None}])
        self.assertEqual([s["container"] for s in self.g.servers()], ["kindi"])

    def test_servers_accept_valid_names_and_normalize_a_leading_slash(self):
        # docker accepts --name /kindi and shows it as kindi; the old fixed probe repaired it
        self.write_servers([{"container": "Kindi"}, {"container": "kindi.2_x-Y"}, {"container": "kindi-"},
                            {"container": "kindi."}, {"container": "/kindi"}])
        self.assertEqual([s["container"] for s in self.g.servers()],
                         ["Kindi", "kindi.2_x-Y", "kindi-", "kindi.", "kindi"])

    def test_check_repairs_a_leading_slash_container_name(self):
        self.write_servers([{"container": "/kindi", "image": "kindi:1.2.2"}])
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        self.assertEqual(self.g.check(1000.0, {}, {}), ["kindi"])
        self.assertEqual(d.calls_of("restart"), [["restart", "kindi"]])
        self.assertTrue(d.calls_of("create")[0][2].startswith("kindi-mount-warmup-kindi"))

    # ------------------------------------------------------------------ crash-loop detection

    def test_crash_looping(self):
        self.assertTrue(self.g.crash_looping(self.restarting))
        self.assertFalse(self.g.crash_looping(self.running))    # starting or loading the model
        self.assertFalse(self.g.crash_looping(self.stopped))    # docker stop: not started again
        self.assertFalse(self.g.crash_looping(None))            # Docker Desktop is not running
        self.assertFalse(self.g.crash_looping({}))

    def test_a_container_that_exited_is_not_repaired(self):
        # a crash loop shows as Restarting while Docker retries it; an exited container is not retried.
        # docker stop leaves exit code 137 when Docker kills the container after the stop timeout (for example
        # while the server is still loading the model) or 0 after a graceful shutdown; either way it stays stopped.
        self.assertFalse(self.g.crash_looping(self.exited))
        self.assertFalse(self.g.crash_looping(self.killed_by_docker_stop))

    # ------------------------------------------------------------------ repair

    def test_repair_recreates_mount_and_restarts(self):
        d = self.docker(states={"kindi": self.restarting})
        self.assertTrue(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual(d.calls[0], ["inspect", "--format", MOUNT_FMT, "kindi"])
        self.assertEqual(d.calls[1], ["inspect", "--format", LABEL_FMT, "kindi-mount-warmup-kindi"])  # no leftover
        self.assertEqual(d.calls_of("create"), [["create", "--name", "kindi-mount-warmup-kindi", "--label",
                                                  "kindi.guard.probe=1", "--entrypoint", "/bin/true",
                                                  "-v", "/home/user/.kindi:/data", "--", "kindi:1.2.2", "true"]])
        # the throwaway container is removed after the create, by the id docker create printed; restart is last
        self.assertEqual(d.calls_of("rm"), [["rm", "-f", CREATED_PROBE_ID]])
        self.assertEqual(d.calls_of("restart"), [["restart", "kindi"]])
        self.assertEqual(d.names(), ["inspect", "inspect", "create", "rm", "restart"])

    def test_repair_removes_a_labelled_leftover_probe_only(self):
        d = self.docker(states={"kindi": self.restarting}, labels={"kindi-mount-warmup-kindi": "1"})
        self.assertTrue(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual(d.calls_of("rm"), [["rm", "-f", "id-kindi-mount-warmup-kindi"], ["rm", "-f", CREATED_PROBE_ID]])

    def test_remove_probe_leaves_an_unlabelled_container_alone(self):
        # docker inspect returns rc 0 and an empty label for an existing unlabelled container; it is not ours
        d = self.docker(labels={"kindi-mount-warmup-kindi": ""})
        self.g.remove_probe("kindi-mount-warmup-kindi")
        self.assertEqual(d.calls_of("rm"), [])

    def test_repair_never_removes_a_user_container_with_the_probe_name(self):
        # an unlabelled container with the probe name is the user's: it is not removed; a second probe name works
        d = self.docker(states={"kindi": self.restarting}, taken={"kindi-mount-warmup-kindi"})
        self.assertTrue(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual([c[-1] for c in d.calls_of("rm")], [CREATED_PROBE_ID])
        self.assertEqual(len(d.calls_of("create")), 2)
        self.assertEqual(d.calls_of("create")[0][2], "kindi-mount-warmup-kindi")
        self.assertTrue(d.calls_of("create")[1][2].startswith("kindi-mount-warmup-kindi-"))

    def test_repair_gives_up_when_both_probe_names_are_taken(self):
        d = self.docker(states={"kindi": self.restarting}, taken={"kindi-mount-warmup-kindi",
                                                                   "kindi-mount-warmup-kindi-%d" % os.getpid()})
        self.assertFalse(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual(d.calls_of("rm"), [])
        self.assertEqual(d.calls_of("restart"), [])

    def test_warm_mount_rejects_an_image_that_looks_like_an_option(self):
        d = self.docker()
        for bad in ("--privileged", "-v", "", "kindi:1.2.2 --privileged", "kindi:1.2.2\n", 7, None):
            self.assertFalse(self.g.warm_mount("/home/user/.kindi", bad, "kindi"))
        for bad in ("--privileged", "kindi\n", "/kindi", "", None):
            self.assertFalse(self.g.warm_mount("/home/user/.kindi", "kindi:1.2.2", bad))
        self.assertEqual(d.names(), [])

    def test_repair_rejects_an_unsafe_container_name(self):
        d = self.docker()
        for bad in ("--privileged", "kindi\n", "kindi 2", "", None):
            self.assertFalse(self.g.repair({"container": bad, "image": "kindi:1.2.2"}))
        self.assertEqual(d.names(), [])

    def test_warmup_probe_name_is_per_container(self):
        # a shared probe name would let rm -f remove a user's container and make servers clash
        self.assertEqual(self.g.probe_name("kindi-2"), "kindi-mount-warmup-kindi-2")
        d = self.docker(states={"kindi-2": self.restarting}, mounts={"kindi-2": "/home/user/.kindi"})
        self.assertTrue(self.g.repair({"container": "kindi-2", "image": "kindi:1.2.2"}))
        self.assertEqual(d.calls_of("create"), [["create", "--name", "kindi-mount-warmup-kindi-2", "--label",
                                                  "kindi.guard.probe=1", "--entrypoint", "/bin/true",
                                                  "-v", "/home/user/.kindi:/data", "--", "kindi:1.2.2", "true"]])

    def test_repair_falls_back_to_the_container_image(self):
        # the image tag in install.json was removed, but the image the container runs still exists
        d = self.docker(states={"kindi": self.restarting}, images={"kindi": "sha256:abc123"}, fail_create={"kindi:1.2.2"})
        self.assertTrue(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        imgs = [c[c.index("--") + 1] for c in d.calls_of("create")]
        self.assertEqual(imgs, ["kindi:1.2.2", "sha256:abc123"])   # no duplicate attempt on an image failure
        self.assertEqual(d.calls_of("restart"), [["restart", "kindi"]])

    def test_repair_uses_the_container_image_when_install_json_has_none(self):
        d = self.docker(states={"kindi": self.restarting}, images={"kindi": "sha256:abc123"})
        self.assertTrue(self.g.repair({"container": "kindi"}))
        creates = d.calls_of("create")
        self.assertEqual(len(creates), 1)
        self.assertEqual(creates[0][creates[0].index("--") + 1], "sha256:abc123")

    def test_repair_does_nothing_without_a_data_mount(self):
        d = self.docker(states={"kindi": self.restarting}, mounts={})
        self.assertFalse(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual(d.names(), ["inspect"])

    def test_repair_does_not_restart_when_the_mount_cannot_be_warmed(self):
        d = self.docker(states={"kindi": self.restarting}, fail_create={"kindi:1.2.2"})
        self.assertFalse(self.g.repair({"container": "kindi", "image": "kindi:1.2.2"}))
        self.assertEqual(d.calls_of("restart"), [])

    def test_repair_writes_the_guard_log(self):
        self.docker(states={"kindi": self.restarting})
        self.g.repair({"container": "kindi", "image": "kindi:1.2.2"})
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("kindi:", text)
        self.assertIn("/home/user/.kindi", text)

    # ------------------------------------------------------------------ one pass (check)

    def test_check_repairs_only_crash_looping_servers(self):
        self.write_servers([{"container": "kindi", "image": "kindi:1.2.2"},
                            {"container": "kindi-2", "image": "kindi:1.2.2"}])
        d = self.docker(states={"kindi": self.restarting, "kindi-2": self.running},
                        mounts={"kindi": "/home/user/.kindi", "kindi-2": "/home/user/.kindi"})
        self.assertEqual(self.g.check(1000.0, {}), ["kindi"])
        self.assertEqual(d.calls_of("restart"), [["restart", "kindi"]])

    def test_check_skips_a_server_that_loads_or_was_stopped(self):
        d = self.docker(states={"kindi": self.running})
        self.assertEqual(self.g.check(1000.0, {}), [])
        d = self.docker(states={"kindi": self.stopped})
        self.assertEqual(self.g.check(1000.0, {}), [])
        self.assertEqual(d.names(), ["inspect"])    # no throwaway container and no restart
        d = self.docker(states={"kindi": self.killed_by_docker_stop})
        self.assertEqual(self.g.check(1000.0, {}), [])
        self.assertEqual(d.names(), ["inspect"])    # a stopped container with exit code 137 is not repaired

    def test_check_does_nothing_when_docker_desktop_is_stopped(self):
        d = self.docker(states={}, available=False)     # docker inspect and docker version fail
        self.assertEqual(self.g.check(1000.0, {}), [])
        self.assertEqual(d.names(), ["inspect", "version"])

    def test_check_respects_the_retry_cooldown(self):
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs = {}, {}
        self.assertEqual(self.g.check(1000.0, last, repairs), ["kindi"])
        self.assertEqual(last, {"kindi": 1000.0})
        d.calls[:] = []
        self.assertEqual(self.g.check(1000.0 + self.g.RETRY_SECONDS - 1, last, repairs), [])
        self.assertEqual(d.names(), ["inspect", "inspect"])    # state and id only; nothing created or restarted
        self.assertEqual(self.g.check(1000.0 + self.g.RETRY_SECONDS, last, repairs), ["kindi"])

    def test_check_remembers_a_failed_repair(self):
        d = self.docker(states={"kindi": self.restarting})
        d.restart_code = 1
        last = {}
        self.assertEqual(self.g.check(1000.0, last), [])
        self.assertEqual(last, {"kindi": 1000.0})

    # ------------------------------------------------------------------ giving up on a non-mount crash loop

    def test_check_gives_up_after_three_repairs(self):
        # a crash loop for another reason (a driver error, out of memory) is not fixed by the mount: stop after
        # three repairs, log it once, and do not create throwaway containers or restart the server again
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs = {}, {}
        t = 1000.0
        for _ in range(3):
            self.assertEqual(self.g.check(t, last, repairs), ["kindi"])
            t += self.g.RETRY_SECONDS
        d.calls[:] = []
        self.assertEqual(self.g.check(t, last, repairs), [])
        self.assertEqual(self.g.check(t + self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(d.calls_of("restart"), [])
        self.assertEqual(d.calls_of("create"), [])
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if "still restarting" in l]
        self.assertEqual(len(lines), 1)
        self.assertIn("still restarting after 3 repairs: not a missing mount", lines[0])
        self.assertIn("docker logs kindi", lines[0])

    def _give_up(self, d):
        last, repairs = {}, {}
        t = 1000.0
        for _ in range(3):
            d_repair = self.g.check(t, last, repairs)
            self.assertEqual(d_repair, ["kindi"])
            t += self.g.RETRY_SECONDS
        self.assertEqual(self.g.check(t, last, repairs), [])        # gave up (logged once)
        return last, repairs, t

    def test_give_up_resets_when_the_container_is_recreated(self):
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.ids["kindi"] = "cid2"                                    # install.sh re-created the container
        self.assertEqual(self.g.check(t + 1.0, last, repairs), ["kindi"])   # no old cooldown wait
        self.assertEqual(len(d.calls_of("restart")), 4)

    # (the running-phase reset tests use self.running, whose StartedAt does not change)

    def test_give_up_resets_after_the_container_has_been_running_for_a_while(self):
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states["kindi"] = self.running
        t += self.g.POLL_SECONDS
        self.assertEqual(self.g.check(t, last, repairs), [])        # running seen: start measuring
        t += self.g.RUNNING_SECONDS
        self.assertEqual(self.g.check(t, last, repairs), [])        # still running after RUNNING_SECONDS: reset
        d.states["kindi"] = self.restarting                         # a new crash loop later
        self.assertEqual(self.g.check(t + self.g.RETRY_SECONDS, last, repairs), ["kindi"])

    def test_a_brief_running_phase_does_not_reset_give_up(self):
        # a crash loop can show Status=running for a moment before it exits; one poll must not cancel the cap
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states["kindi"] = self.running
        self.assertEqual(self.g.check(t + self.g.POLL_SECONDS, last, repairs), [])
        d.states["kindi"] = self.restarting
        d.calls[:] = []
        self.assertEqual(self.g.check(t + 2 * self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(d.calls_of("restart"), [])
        self.assertEqual(d.calls_of("create"), [])
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if "still restarting" in l]
        self.assertEqual(len(lines), 1)

    def test_give_up_resets_after_a_docker_desktop_restart(self):
        # a later missing-mount loop on the same container id must still be repaired after a confirmed outage
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states.pop("kindi")                                       # Docker Desktop is stopped (inspect fails)
        d.available = False
        self.assertEqual(self.g.check(t + 1.0, last, repairs), [])  # unavailable confirmed: reset
        d.available = True
        d.states["kindi"] = self.restarting                         # same id, missing-mount loop again
        self.assertEqual(self.g.check(t + 2.0, last, repairs), ["kindi"])   # no old cooldown wait

    def test_a_single_failed_inspect_does_not_reset_give_up(self):
        # Docker is up (docker version answers) but one inspect fails: this is not a Docker Desktop outage
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states.pop("kindi")
        self.assertEqual(self.g.check(t + self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(repairs["kindi"]["repairs"], 3)
        self.assertTrue(repairs["kindi"]["gave_up"])
        d.states["kindi"] = self.restarting
        d.calls[:] = []
        self.assertEqual(self.g.check(t + 2 * self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(d.calls_of("restart"), [])

    def test_give_up_resets_after_the_container_was_stopped(self):
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states["kindi"] = self.stopped                            # the user stopped the server
        self.assertEqual(self.g.check(t + 1.0, last, repairs), [])
        d.states["kindi"] = self.restarting                         # started again, crash-looping
        self.assertEqual(self.g.check(t + 2.0, last, repairs), ["kindi"])   # no old cooldown wait

    def test_check_gives_up_after_three_failed_repairs(self):
        # a repair that cannot warm the mount or restart the container must not retry forever
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        d.restart_code = 1
        last, repairs = {}, {}
        t = 1000.0
        for _ in range(3):
            self.assertEqual(self.g.check(t, last, repairs), [])
            t += self.g.RETRY_SECONDS
        d.calls[:] = []
        self.assertEqual(self.g.check(t, last, repairs), [])
        self.assertEqual(self.g.check(t + self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(d.calls_of("restart"), [])
        with open(os.path.join(self.tmp, "kindi-guard.log"), encoding="utf-8") as f:
            text = f.read()
        lines = [l for l in text.splitlines() if "still restarting" in l]
        self.assertEqual(len(lines), 1)
        self.assertIn("still restarting after 3 repair attempts (0 completed)", lines[0])
        self.assertNotIn("not a missing mount", lines[0])
        self.assertNotIn("restarted the container", text)          # a failed restart must not be logged as success
        self.assertIn("restarting the container failed (docker exit code 1)", text)

    def test_container_id_read_failure_does_not_lose_a_repair(self):
        # {{.Id}} fails on the first pass, but .Created identifies the same container when the id becomes readable
        d = self.docker(states={"kindi": self.restarting}, created={"kindi": "created-1"})
        last, repairs = {}, {}
        self.assertEqual(self.g.check(1000.0, last, repairs), ["kindi"])
        d.ids["kindi"] = "cid1"
        self.assertEqual(self.g.check(1000.0 + self.g.RETRY_SECONDS, last, repairs), ["kindi"])
        self.assertEqual(self.g.check(1000.0 + 2 * self.g.RETRY_SECONDS, last, repairs), ["kindi"])
        d.calls[:] = []
        self.assertEqual(self.g.check(1000.0 + 3 * self.g.RETRY_SECONDS, last, repairs), [])   # gave up after 3
        self.assertEqual(d.calls_of("restart"), [])

    def test_unreadable_id_then_a_recreated_container_starts_fresh(self):
        d = self.docker(states={"kindi": self.restarting}, created={"kindi": "created-1"})
        last, repairs = {}, {}
        t = 1000.0
        for _ in range(3):
            self.assertEqual(self.g.check(t, last, repairs), ["kindi"])   # id unreadable; .Created identifies it
            t += self.g.RETRY_SECONDS
        self.assertEqual(self.g.check(t, last, repairs), [])                # gave up
        d.ids["kindi"] = "cid-new"
        d.created["kindi"] = "created-2"                                    # re-created while the id was unreadable
        self.assertEqual(self.g.check(t + 1.0, last, repairs), ["kindi"])

    def test_an_unreadable_created_time_does_not_reset_the_cap(self):
        d = self.docker(states={"kindi": self.restarting}, created={"kindi": "created-1"})
        last, repairs = {}, {}
        self.assertEqual(self.g.check(1000.0, last, repairs), ["kindi"])    # id unreadable, created = created-1
        d.ids["kindi"] = "cid1"
        d.created.pop("kindi")                                              # .Created now unreadable (None)
        d.calls[:] = []
        self.assertEqual(self.g.check(1000.0 + 5.0, last, repairs), [])     # cooldown kept, cap kept
        self.assertEqual(repairs["kindi"]["repairs"], 1)
        self.assertEqual(self.g.check(1000.0 + self.g.RETRY_SECONDS, last, repairs), ["kindi"])
        self.assertEqual(repairs["kindi"]["repairs"], 2)

    def test_unknown_created_time_then_readable_keeps_the_count(self):
        d = self.docker(states={"kindi": self.restarting})                  # id and .Created both unreadable
        last, repairs = {}, {}
        self.assertEqual(self.g.check(1000.0, last, repairs), ["kindi"])
        d.ids["kindi"] = "cid1"
        d.created["kindi"] = "created-1"
        d.calls[:] = []
        self.assertEqual(self.g.check(1000.0 + 5.0, last, repairs), [])     # still inside the cooldown
        self.assertEqual(repairs["kindi"]["repairs"], 1)

    def test_recreated_while_the_id_is_still_unreadable_starts_fresh(self):
        d = self.docker(states={"kindi": self.restarting}, created={"kindi": "created-1"})
        last, repairs = {}, {}
        t = 1000.0
        for _ in range(3):
            self.assertEqual(self.g.check(t, last, repairs), ["kindi"])
            t += self.g.RETRY_SECONDS
        self.assertEqual(self.g.check(t, last, repairs), [])                # gave up
        d.created["kindi"] = "created-2"                                    # re-created; .Id still unreadable
        self.assertEqual(self.g.check(t + 1.0, last, repairs), ["kindi"])

    def test_a_restart_during_the_running_phase_does_not_reset_give_up(self):
        # polls all see running, but Docker restarted the container in between (StartedAt changed)
        d = self.docker(states={"kindi": self.restarting}, ids={"kindi": "cid1"})
        last, repairs, t = self._give_up(d)
        d.states["kindi"] = dict(self.running, StartedAt="start-1")
        self.assertEqual(self.g.check(t + self.g.POLL_SECONDS, last, repairs), [])
        t2 = t + self.g.RUNNING_SECONDS - self.g.POLL_SECONDS
        self.assertEqual(self.g.check(t2, last, repairs), [])
        d.states["kindi"] = dict(self.running, StartedAt="start-2")     # unseen crash + restart
        self.assertEqual(self.g.check(t2 + self.g.POLL_SECONDS, last, repairs), [])
        self.assertEqual(self.g.check(t2 + self.g.RUNNING_SECONDS, last, repairs), [])
        d.states["kindi"] = self.restarting
        d.calls[:] = []
        self.assertEqual(self.g.check(t2 + self.g.RUNNING_SECONDS + self.g.RETRY_SECONDS, last, repairs), [])
        self.assertEqual(d.calls_of("restart"), [])


if __name__ == "__main__":
    unittest.main()
