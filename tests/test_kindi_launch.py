"""Tests for `kindi launch claude` (kindi/launch.py): start Claude Code connected to a running Kindi server without
changing the agent's settings file (the settings belong to that process only; stored Claude Code sessions can be
resumed as usual).

No server, Claude Code or network is needed: the tests fake the server probe, the `claude` path and the process
runner, and point CLAUDE_CONFIG_DIR at a temporary folder.

Run with `python tests/test_kindi_launch.py` (standard library only), or with pytest.
"""
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kindi import connect as K  # noqa: E402
from kindi import launch  # noqa: E402

MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
              "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL")


class FakeRunner(object):
    """stands in for subprocess.run: records the command, the environment and the settings file at call time"""

    def __init__(self, code=0):
        self.code = code
        self.calls = []

    def __call__(self, cmd, env=None):
        settings = None
        if "--settings" in cmd:
            with open(cmd[cmd.index("--settings") + 1], encoding="utf-8") as f:
                settings = json.load(f)
        self.calls.append({"cmd": list(cmd), "env": dict(env or {}), "settings": settings})
        return types.SimpleNamespace(returncode=self.code)


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kindi-launch-test-")
        self._old_cfg = os.environ.get("CLAUDE_CONFIG_DIR")
        os.environ["CLAUDE_CONFIG_DIR"] = self.tmp
        self.server = K.Server("http://127.0.0.1:8093", "bonsai2-27b", 96000, models=["bonsai2-27b"])

    def tearDown(self):
        if self._old_cfg is None:
            os.environ.pop("CLAUDE_CONFIG_DIR", None)
        else:
            os.environ["CLAUDE_CONFIG_DIR"] = self._old_cfg
        shutil.rmtree(self.tmp, ignore_errors=True)

    def probe(self, url, key_env=K.KEY_ENV, model=None):
        s = K.Server(url, self.server.model, self.server.ctx, needs_key=self.server.needs_key,
                     models=list(self.server.models))
        if model:
            s.model = model
        return s

    # ------------------------------------------------------------------ the environment for Claude Code

    def test_settings_env_matches_kindi_connect(self):
        env = launch.claude_settings_env(self.server, 8192)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8093")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "kindi")      # placeholder, no account credentials
        for k in MODEL_VARS:
            self.assertEqual(env[k], "bonsai2-27b")
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "96000")
        self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")
        self.assertEqual(env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")   # no background requests

    def test_settings_env_with_server_key_has_no_placeholder_token(self):
        self.server.needs_key = True
        env = launch.claude_settings_env(self.server, 8192)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", env)               # Claude Code takes it from the environment

    def test_child_env_sets_the_session_and_drops_the_anthropic_key(self):
        switches = launch.CLAUDE_PROVIDER_SWITCHES
        self.assertIn("CLAUDE_CODE_USE_BEDROCK", switches)
        self.assertIn("CLAUDE_CODE_USE_VERTEX", switches)
        self.assertIn("CLAUDE_CODE_USE_FOUNDRY", switches)
        self.assertIn("CLAUDE_CODE_USE_ANTHROPIC_AWS", switches)
        self.assertIn("CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD", switches)
        self.assertIn("CLAUDE_CODE_USE_GATEWAY", switches)
        self.assertIn("CLAUDE_CODE_USE_MANTLE", switches)
        base = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-x"}
        base.update((k, "1") for k in switches)
        env = launch.claude_env(self.server, 8192, base_env=base)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8093")
        self.assertEqual(env["ANTHROPIC_MODEL"], "bonsai2-27b")
        self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")
        self.assertNotIn("ANTHROPIC_API_KEY", env)                  # must not go to Kindi
        for k in switches:
            self.assertNotIn(k, env)                                # would make Claude Code ignore ANTHROPIC_BASE_URL
        self.assertEqual(set(env), set(MODEL_VARS) | {
            "PATH", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"})
        self.assertEqual(base["ANTHROPIC_API_KEY"], "sk-ant-x")     # the parent environment is not changed
        self.assertEqual(base, dict({"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-x"}, **dict.fromkeys(switches, "1")))

    def test_child_env_with_server_key(self):
        self.server.needs_key = True
        env = launch.claude_env(self.server, 8192, base_env={"KINDI_API_KEY": "from-key-env"})
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "from-key-env")
        env = launch.claude_env(self.server, 8192, base_env={"ANTHROPIC_AUTH_TOKEN": "secret"},
                                 key_env="ANTHROPIC_AUTH_TOKEN")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "secret")
        with self.assertRaises(K.ConnectError):
            launch.claude_env(self.server, 8192, base_env={})
        with self.assertRaises(K.ConnectError) as cm:
            launch.claude_env(self.server, 8192, base_env={"ANTHROPIC_AUTH_TOKEN": "personal"})
        self.assertIn("KINDI_API_KEY", str(cm.exception))          # an inherited Anthropic token is not sent to Kindi
        env = launch.claude_env(self.server, 8192, base_env={"ANTHROPIC_AUTH_TOKEN": "personal",
                                                             "KINDI_API_KEY": "kindi-key"})
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "kindi-key")
        self.assertNotIn("personal", env.values())
        with self.assertRaises(K.ConnectError) as cm:
            launch.claude_env(self.server, 8192, base_env={"ANTHROPIC_API_KEY": "sk-ant-personal"},
                              key_env="ANTHROPIC_API_KEY")
        self.assertIn("ANTHROPIC_API_KEY", str(cm.exception))

    def test_child_env_without_server_key_uses_placeholder_not_inherited_token(self):
        env = launch.claude_env(self.server, 8192, base_env={"PATH": "/usr/bin", "ANTHROPIC_AUTH_TOKEN": "personal"})
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "kindi")
        self.assertNotIn("personal", env.values())

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_child_env_drops_windows_case_variant_keys(self):
        base = {"PATH": "/usr/bin", "Anthropic_Api_Key": "sk-ant-x", "Anthropic_Auth_Token": "personal",
                "Claude_Code_Use_Bedrock": "1", "claude_code_use_vertex": "1",
                "Claude_Code_Use_Anthropic_Aws": "1", "claude_code_use_gateway": "1"}
        env = launch.claude_env(self.server, 8192, base_env=base)
        self.assertEqual(env.get("ANTHROPIC_AUTH_TOKEN"), "kindi")      # placeholder only
        self.assertNotIn("personal", env.values())
        self.assertNotIn("sk-ant-x", env.values())
        self.assertFalse(any(k.upper() in launch.CLAUDE_PROVIDER_SWITCHES for k in env))
        self.assertEqual(base["Anthropic_Api_Key"], "sk-ant-x")         # parent not changed

    # ------------------------------------------------------------------ launch

    def test_launch_spawns_claude_with_a_temporary_settings_file(self):
        r = FakeRunner(code=7)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("claude", self.server, 8192, agent_args=["--resume", "abc"], exe=r"C:\fake\claude.exe",
                               runner=r, has_flag=lambda f: True)
        self.assertEqual(rc, 7)                                     # the agent's exit code
        self.assertEqual(len(r.calls), 1)
        c = r.calls[0]
        self.assertEqual(c["cmd"][0], r"C:\fake\claude.exe")
        self.assertEqual(c["cmd"][1], "--settings")
        self.assertEqual(c["cmd"][3], "--exclude-dynamic-system-prompt-sections")   # stable prompt for the cache
        self.assertEqual(c["cmd"][4:], ["--resume", "abc"])
        self.assertEqual(c["settings"]["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8093")
        self.assertEqual(c["settings"]["env"]["ANTHROPIC_MODEL"], "bonsai2-27b")
        self.assertEqual(c["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8093")
        self.assertEqual(c["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "96000")
        self.assertEqual(c["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
        self.assertFalse(os.path.exists(os.path.dirname(c["cmd"][2])))   # the temporary file is removed

    def test_lean_removes_mcp_servers(self):
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            launch.launch("claude", self.server, 8192, agent_args=["--resume"], exe="claude", runner=r, lean=True,
                          has_flag=lambda f: True)
        cmd = r.calls[0]["cmd"]
        self.assertEqual(cmd[3:8], ["--exclude-dynamic-system-prompt-sections", "--strict-mcp-config", "--mcp-config",
                                    '{"mcpServers":{}}', "--resume"])
        self.assertNotIn("--disable-slash-commands", cmd)
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            launch.launch("claude", self.server, 8192, agent_args=["--resume"], exe="claude", runner=r,
                          has_flag=lambda f: True)
        self.assertNotIn("--strict-mcp-config", r.calls[0]["cmd"])

    def test_old_claude_code_without_the_flag_starts_without_it(self):
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: False)
        self.assertNotIn("--exclude-dynamic-system-prompt-sections", r.calls[0]["cmd"])
        self.assertIn("does not accept --exclude-dynamic-system-prompt-sections", out.getvalue())

    def test_launch_does_not_touch_the_agents_settings_file(self):
        path = os.path.join(self.tmp, "settings.json")
        switches = ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_ANTHROPIC_AWS",
                    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD", "CLAUDE_CODE_USE_GATEWAY", "CLAUDE_CODE_USE_MANTLE")
        original = json.dumps({"env": dict({"ANTHROPIC_BASE_URL": "http://elsewhere:1", "ANTHROPIC_API_KEY": "sk-ant-x"},
                                           **dict.fromkeys(switches, "1")),
                               "apiKeyHelper": "echo k"})
        with open(path, "w", encoding="utf-8") as f:
            f.write(original)
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: True)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), original)                    # unchanged
        self.assertIn("also sets env.ANTHROPIC_BASE_URL", out.getvalue())
        self.assertIn("sets env.ANTHROPIC_API_KEY", out.getvalue())
        for k in switches:
            self.assertIn("sets env.%s" % k, out.getvalue())
        self.assertIn("apiKeyHelper", out.getvalue())

    def write_settings(self, env):
        path = os.path.join(self.tmp, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"env": env}, f)
        return path

    def test_launch_allows_settings_placeholder_token(self):
        self.write_settings({"ANTHROPIC_AUTH_TOKEN": "kindi"})
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", out.getvalue())   # the placeholder is the intended value: no note

    def test_launch_allows_settings_token_when_keyless(self):
        self.write_settings({"ANTHROPIC_AUTH_TOKEN": "personal-token"})
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls[0]["settings"]["env"]["ANTHROPIC_AUTH_TOKEN"], "kindi")   # --settings outranks user settings
        self.assertIn("also sets env.ANTHROPIC_AUTH_TOKEN", out.getvalue())

    def test_launch_keyed_settings_token_must_match(self):
        self.server.needs_key = True
        self.write_settings({"ANTHROPIC_AUTH_TOKEN": "personal-token"})
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                              base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
        self.assertIn("KINDI_API_KEY", str(cm.exception))
        self.assertNotIn("personal-token", str(cm.exception))
        self.assertEqual(r.calls, [])
        self.write_settings({"ANTHROPIC_AUTH_TOKEN": "kindi-key"})
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                               base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
        self.assertEqual(rc, 0)

    def test_launch_keyed_refuses_project_and_local_settings_tokens(self):
        self.server.needs_key = True
        proj = os.path.join(self.tmp, "proj")
        os.makedirs(os.path.join(proj, ".claude"))
        oldcwd = os.getcwd()
        os.chdir(proj)
        try:
            for name in ("settings.json", "settings.local.json"):
                with open(os.path.join(proj, ".claude", name), "w", encoding="utf-8") as f:
                    json.dump({"env": {"ANTHROPIC_AUTH_TOKEN": "project-token"}}, f)
                r = FakeRunner()
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(K.ConnectError) as cm:
                        launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                                      base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
                self.assertIn(name, str(cm.exception))
                self.assertNotIn("project-token", str(cm.exception))
                self.assertEqual(r.calls, [])
                os.remove(os.path.join(proj, ".claude", name))
        finally:
            os.chdir(oldcwd)

    def test_launch_keyed_ignores_parent_directory_settings(self):
        self.server.needs_key = True
        parent = os.path.join(self.tmp, "parent")
        child = os.path.join(parent, "child")
        os.makedirs(os.path.join(parent, ".claude"))
        os.makedirs(child)
        with open(os.path.join(parent, ".claude", "settings.json"), "w", encoding="utf-8") as f:
            json.dump({"env": {"ANTHROPIC_AUTH_TOKEN": "parent-token"}}, f)
        oldcwd = os.getcwd()
        os.chdir(child)
        try:
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                                   base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
        finally:
            os.chdir(oldcwd)
        self.assertEqual(rc, 0)                                 # Claude Code reads only the cwd's .claude settings

    def test_launch_rejects_settings_overrides_after_double_dash(self):
        for args in (["--settings", "x.json"], ["--settings=x.json"],
                     ["--managed-settings", "x.json"], ["--managed-settings=x.json"]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError):
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, agent_args=args,
                                  has_flag=lambda f: True)
            self.assertEqual(r.calls, [])

    def test_launch_handles_unavailable_cwd(self):
        with mock.patch.object(launch.os, "getcwd", side_effect=OSError("cwd gone")):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(),
                                   has_flag=lambda f: True)
        self.assertEqual(rc, 0)

    def test_launch_keyed_refuses_empty_or_null_settings_token(self):
        self.server.needs_key = True
        for value in (None, "", 123):
            self.write_settings({"ANTHROPIC_AUTH_TOKEN": value})
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                                  base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
            self.assertIn("ANTHROPIC_AUTH_TOKEN", str(cm.exception))
            self.assertEqual(r.calls, [])

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_windows_duplicate_case_variant_settings_tokens_refused(self):
        self.server.needs_key = True
        for env in ({"ANTHROPIC_AUTH_TOKEN": "kindi-key", "anthropic_auth_token": "personal-token"},
                    {"anthropic_auth_token": "personal-token", "ANTHROPIC_AUTH_TOKEN": "kindi-key"}):
            self.write_settings(env)
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                                  base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
            self.assertNotIn("personal-token", str(cm.exception))
            self.assertEqual(r.calls, [])

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_windows_case_variant_settings_keys_are_detected(self):
        self.server.needs_key = True
        self.write_settings({"anthropic_auth_token": "case-token"})
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                              base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
        self.assertIn("ANTHROPIC_AUTH_TOKEN", str(cm.exception))
        self.assertNotIn("case-token", str(cm.exception))
        self.server.needs_key = False
        self.write_settings({"claude_code_use_bedrock": "1", "anthropic_api_key": "sk-ant-x"})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(),
                               has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertIn("sets env.CLAUDE_CODE_USE_BEDROCK", out.getvalue())
        self.assertIn("sets env.ANTHROPIC_API_KEY", out.getvalue())

    def test_launch_keyed_refuses_unreadable_settings(self):
        self.server.needs_key = True
        path = os.path.join(self.tmp, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                              base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
        self.assertIn(path, str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_launch_keyless_notes_unreadable_settings(self):
        path = os.path.join(self.tmp, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(),
                               has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertIn("could not read", out.getvalue())

    def test_launch_dry_run_keyed_missing_key_with_settings_token(self):
        self.server.needs_key = True
        self.write_settings({"ANTHROPIC_AUTH_TOKEN": "personal-token"})
        old = os.environ.pop("KINDI_API_KEY", None)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = launch.launch("claude", self.server, 8192, exe="claude", dry_run=True, runner=FakeRunner(),
                                   base_env={})
        finally:
            if old is not None:
                os.environ["KINDI_API_KEY"] = old
        self.assertEqual(rc, 0)
        self.assertIn("ANTHROPIC_AUTH_TOKEN=(from the environment)", out.getvalue())

    def test_launch_reports_temp_settings_error(self):
        with mock.patch.object(launch.tempfile, "mkdtemp", side_effect=OSError("disk full")):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(),
                                  has_flag=lambda f: True)
        self.assertIn("could not create the temporary settings file", str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "Windows .cmd shim")
    def test_launch_refuses_windows_cmd_shim(self):
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("claude", self.server, 8192, exe=r"C:\fake\claude.cmd", runner=r,
                              has_flag=lambda f: True)
        self.assertIn("claude.exe", str(cm.exception))
        self.assertEqual(r.calls, [])
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("claude", self.server, 8192, exe=r"C:\fake\claude.cmd", runner=r, dry_run=True,
                               has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls, [])

    def test_claude_help_probe_uses_sanitized_env(self):
        seen = []

        def fake_run(cmd, **kwargs):
            seen.append((cmd, kwargs.get("env")))
            return types.SimpleNamespace(stdout="--exclude-dynamic-system-prompt-sections")

        old = object()
        with mock.patch.object(launch.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(launch.subprocess, "Popen",
                                  return_value=types.SimpleNamespace(wait=lambda: 0)), \
                mock.patch.object(launch.signal, "getsignal", return_value=old), \
                mock.patch.object(launch.signal, "signal", return_value=old):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude",
                                   base_env={"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-x",
                                             "ANTHROPIC_AUTH_TOKEN": "personal", "CLAUDE_CODE_USE_BEDROCK": "1"})
        self.assertEqual(rc, 0)
        self.assertEqual(seen[0][0], ["claude", "--help"])
        env = seen[0][1]
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "kindi")
        self.assertNotIn("CLAUDE_CODE_USE_BEDROCK", env)

    def write_managed(self, env_dict):
        path = os.path.join(self.tmp, "managed-settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"env": env_dict}, f)
        return path

    def test_managed_settings_token_conflict_refused(self):
        path = self.write_managed({"ANTHROPIC_AUTH_TOKEN": "managed-token"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: True)
            self.assertIn(path, str(cm.exception))
            self.assertNotIn("managed-token", str(cm.exception))
            self.assertEqual(r.calls, [])
            self.server.needs_key = True
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError):
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r,
                                  base_env={"KINDI_API_KEY": "kindi-key"}, has_flag=lambda f: True)
            self.assertEqual(r.calls, [])

    def test_managed_settings_placeholder_allowed(self):
        path = self.write_managed({"ANTHROPIC_AUTH_TOKEN": "kindi"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r, has_flag=lambda f: True)
        self.assertEqual(rc, 0)

    def test_managed_settings_provider_switch_noted(self):
        path = self.write_managed({"CLAUDE_CODE_USE_BEDROCK": "1"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(),
                                   has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertIn("sets env.CLAUDE_CODE_USE_BEDROCK", out.getvalue())

    def test_launch_dry_run_starts_nothing(self):
        def boom(cmd, env=None):
            raise AssertionError("dry run must not start %s" % cmd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("claude", self.server, 8192, exe="claude", dry_run=True, runner=boom)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("http://127.0.0.1:8093/v1/messages", text)
        self.assertIn("model bonsai2-27b, context 96000, output 8192", text)
        self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:8093", text)
        self.assertIn("claude --settings <temporary settings file> --exclude-dynamic-system-prompt-sections", text)
        self.assertIn("dry run", text)

    def test_launch_dry_run_with_server_key_missing_key(self):
        self.server.needs_key = True
        old = os.environ.pop("KINDI_API_KEY", None)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = launch.launch("claude", self.server, 8192, exe="claude", dry_run=True, runner=FakeRunner(),
                                   base_env={})
        finally:
            if old is not None:
                os.environ["KINDI_API_KEY"] = old
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("model bonsai2-27b, context 96000, output 8192", text)
        self.assertIn("ANTHROPIC_AUTH_TOKEN=(from the environment)", text)

    def test_launch_reports_a_runner_that_cannot_start(self):
        def broken(cmd, env=None):
            raise OSError("No such file or directory")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError):
                launch.launch("claude", self.server, 8192, exe="claude", runner=broken, has_flag=lambda f: True)

    def test_launch_reports_a_popen_that_cannot_start(self):
        with mock.patch.object(launch.subprocess, "Popen", side_effect=OSError("No such file or directory")):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", has_flag=lambda f: True)
        self.assertIn("could not start", str(cm.exception))

    def test_launch_ignores_sigint_while_the_agent_runs(self):
        events = []
        old = object()
        child = types.SimpleNamespace(wait=lambda: 7)

        def popen(*a, **k):
            events.append("popen")
            return child

        def fake_signal(sig, handler):
            events.append((sig, handler))
            return old

        with mock.patch.object(launch.subprocess, "Popen", side_effect=popen) as popen_mock, \
                mock.patch.object(launch.signal, "getsignal", return_value=old), \
                mock.patch.object(launch.signal, "signal", side_effect=fake_signal):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", has_flag=lambda f: True)
        self.assertEqual(rc, 7)
        self.assertEqual(len(popen_mock.call_args_list), 1)
        self.assertEqual(events[1], "popen")
        self.assertEqual(events[0][0], signal.SIGINT)
        self.assertTrue(callable(events[0][1]))                   # caught handler during spawn: child resets to default
        self.assertEqual(events[2], (signal.SIGINT, signal.SIG_IGN))
        self.assertEqual(events[3], (signal.SIGINT, old))

    def test_launch_agent_restores_sigint_when_wait_raises(self):
        old = object()
        events = []

        def fail_wait():
            raise RuntimeError("wait failed")

        def popen(*a, **k):
            events.append("popen")
            return types.SimpleNamespace(wait=fail_wait)

        def fake_signal(sig, handler):
            events.append((sig, handler))
            return old

        with mock.patch.object(launch.subprocess, "Popen", side_effect=popen), \
                mock.patch.object(launch.signal, "getsignal", return_value=old), \
                mock.patch.object(launch.signal, "signal", side_effect=fake_signal):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    launch.launch("claude", self.server, 8192, exe="claude", has_flag=lambda f: True)
        self.assertEqual(events[-1], (signal.SIGINT, old))       # restored even when wait() raises

    def test_launch_agent_does_not_pass_an_ignored_sigint_to_the_child(self):
        events = []
        child = types.SimpleNamespace(wait=lambda: 0)

        def popen(*a, **k):
            events.append("popen")
            return child

        def fake_signal(sig, handler):
            events.append((sig, handler))
            return signal.SIG_IGN

        with mock.patch.object(launch.subprocess, "Popen", side_effect=popen), \
                mock.patch.object(launch.signal, "getsignal", return_value=signal.SIG_IGN), \
                mock.patch.object(launch.signal, "signal", side_effect=fake_signal):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(events[1], "popen")
        self.assertTrue(callable(events[0][1]))                  # not SIG_IGN: a caught handler resets on exec
        self.assertEqual(events[-1], (signal.SIGINT, signal.SIG_IGN))

    def test_launch_agent_converts_a_signal_exit_code(self):
        old = object()
        child = types.SimpleNamespace(wait=lambda: -9)
        with mock.patch.object(launch.subprocess, "Popen", return_value=child), \
                mock.patch.object(launch.signal, "getsignal", return_value=old), \
                mock.patch.object(launch.signal, "signal", return_value=old):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", has_flag=lambda f: True)
        self.assertEqual(rc, 137)                                 # 128 + SIGKILL, not a negative sys.exit status

    def _wait_for_file(self, path, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            if os.path.exists(path):
                return
            time.sleep(0.05)
        self.fail("timed out waiting for %s" % path)

    @unittest.skipIf(os.name == "nt", "POSIX process-group SIGINT test")
    def test_launch_ctrl_c_goes_to_the_agent_posix(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        agent = os.path.join(self.tmp, "fake-claude")
        with open(agent, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\n"
                    "import os, signal, sys, time\n"
                    "def on_int(sig, frm):\n"
                    "    open(os.environ['KINDI_TEST_INT'], 'w').write('interrupted')\n"
                    "    sys.exit(7)\n"
                    "signal.signal(signal.SIGINT, on_int)\n"
                    "open(os.environ['KINDI_TEST_READY'], 'w').write('ready')\n"
                    "while True: time.sleep(0.05)\n")
        os.chmod(agent, 0o755)
        result = os.path.join(self.tmp, "result.txt")
        ready = os.path.join(self.tmp, "ready")
        marker = os.path.join(self.tmp, "interrupted")
        helper = os.path.join(self.tmp, "run-launch.py")
        with open(helper, "w", encoding="utf-8") as f:
            f.write("import os, sys\n"
                    "sys.path.insert(0, sys.argv[1])\n"
                    "from kindi import connect as K, launch\n"
                    "server = K.Server('http://127.0.0.1:8093', 'bonsai2-27b', 96000)\n"
                    "rc = launch.launch('claude', server, 8192, exe=sys.argv[2], has_flag=lambda f: True,\n"
                    "                   base_env=dict(os.environ))\n"
                    "open(sys.argv[3], 'w').write(str(rc))\n")
        env = dict(os.environ, KINDI_TEST_READY=ready, KINDI_TEST_INT=marker, CLAUDE_CONFIG_DIR=self.tmp)
        proc = subprocess.Popen([sys.executable, helper, repo, agent, result], env=env, start_new_session=True)
        try:
            self._wait_for_file(ready)
            os.killpg(proc.pid, signal.SIGINT)
            self.assertEqual(proc.wait(timeout=20), 0)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        with open(result, encoding="utf-8") as f:
            self.assertEqual(f.read(), "7")                    # the agent's own exit code, not 130
        self.assertTrue(os.path.exists(marker))                # the agent received Ctrl+C

    def test_launch_rejects_agents_without_environment_settings(self):
        with self.assertRaises(K.ConnectError):
            launch.launch("codex", self.server, 8192, exe="claude", runner=FakeRunner())

    # ------------------------------------------------------------------ the command line

    def cli(self, argv, runner=None, which=lambda name: r"C:\fake\claude.exe"):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = launch.main(argv, {}, runner=runner or FakeRunner(), probe=self.probe, which=which,
                             has_flag=lambda f: True)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_passes_options_to_claude_for_kindi(self):
        r = FakeRunner()
        rc, out, err = self.cli(["claude", "--model", "bonsai2-27b", "--ctx", "4096", "--output", "1024",
                                 "--", "--resume", "abc"], r)
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls[0]["cmd"][4:], ["--resume", "abc"])
        self.assertEqual(r.calls[0]["env"]["ANTHROPIC_MODEL"], "bonsai2-27b")
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "4096")
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1024")

    def test_cli_passes_key_env_to_claude(self):
        self.server.needs_key = True
        old = os.environ.get("MY_KINDI_KEY")
        os.environ["MY_KINDI_KEY"] = "secret"
        try:
            r = FakeRunner()
            rc, out, err = self.cli(["claude", "--key-env", "MY_KINDI_KEY"], r)
        finally:
            if old is None:
                os.environ.pop("MY_KINDI_KEY", None)
            else:
                os.environ["MY_KINDI_KEY"] = old
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls[0]["env"]["ANTHROPIC_AUTH_TOKEN"], "secret")
        self.assertNotIn("secret", out + err)

    def test_cli_output_limit_defaults_to_a_third_of_the_context_at_most_8192(self):
        r = FakeRunner()
        self.cli(["claude", "--ctx", "4096"], r)
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1280")
        r = FakeRunner()
        self.cli(["claude"], r)
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")

    def test_cli_rejects_anthropic_api_key_as_key_env_before_probe(self):
        def boom(*a, **k):
            raise AssertionError("probe must not run for a rejected --key-env")

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            rc = launch.main(["claude", "--key-env", "ANTHROPIC_API_KEY"], {}, probe=boom, runner=FakeRunner(),
                             which=lambda name: "claude")
        self.assertEqual(rc, 2)
        self.assertIn("ANTHROPIC_API_KEY", err.getvalue())

    def test_cli_rejects_invalid_limits(self):
        for args in (["--ctx", "0"], ["--ctx", "-1"], ["--ctx", "1"], ["--output", "0"], ["--output", "-5"]):
            r = FakeRunner()
            rc, out, err = self.cli(["claude"] + args, r)
            self.assertEqual(rc, 2, (args, err))
            self.assertTrue("must be at least" in err, err)
            self.assertEqual(r.calls, [])

    def test_cli_accepts_claude_code_alias(self):
        r = FakeRunner()
        rc, out, err = self.cli(["claude-code", "--", "--version"], r)
        self.assertEqual(rc, 0, err)
        self.assertEqual(r.calls[0]["cmd"][4:], ["--version"])
        self.assertIn("Claude Code ->", out)

    def test_cli_unknown_agent(self):
        rc, out, err = self.cli(["codex"])
        self.assertEqual(rc, 2)
        self.assertIn("kindi launch supports claude", err)

    def test_cli_server_not_answering(self):
        def down(url, key_env=K.KEY_ENV, model=None):
            raise K.ConnectError("no server answers at %s" % url)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = launch.main(["claude"], {}, runner=FakeRunner(), probe=down, which=lambda name: "claude")
        self.assertEqual(rc, 2)
        self.assertIn("no server answers", err.getvalue())
        self.assertIn("Start the server", err.getvalue())

    def test_cli_claude_not_installed(self):
        rc, out, err = self.cli(["claude"], which=lambda name: None)
        self.assertEqual(rc, 2)
        self.assertIn("not on PATH", err)

    def test_cli_dry_run_without_claude_installed(self):
        r = FakeRunner()
        rc, out, err = self.cli(["claude", "--dry-run"], r, which=lambda name: None)
        self.assertEqual(rc, 0, err)
        self.assertIn("claude --settings <temporary settings file>", out)
        self.assertEqual(r.calls, [])

    # ------------------------------------------------------------------ the wrappers

    def _shadow_cwd(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        shadow = os.path.join(self.tmp, "shadow")
        os.makedirs(os.path.join(shadow, "kindi"))
        open(os.path.join(shadow, "kindi", "__init__.py"), "w").close()
        marker = os.path.join(self.tmp, "shadow-ran")
        stdlib_marker = os.path.join(self.tmp, "stdlib-ran")
        with open(os.path.join(shadow, "kindi", "__main__.py"), "w", encoding="utf-8") as f:
            f.write("open(%r, 'w').write('ran')\n" % marker)
        for name in ("runpy.py", "argparse.py"):
            with open(os.path.join(shadow, name), "w", encoding="utf-8") as f:
                f.write("open(%r, 'w').write('ran')\n" % stdlib_marker)
        return repo, shadow, marker, stdlib_marker

    @unittest.skipIf(os.name == "nt", "POSIX wrapper test")
    def test_posix_wrapper_does_not_import_kindi_from_cwd(self):
        repo, shadow, marker, stdlib_marker = self._shadow_cwd()
        env = dict(os.environ, KINDI_SRC=repo, KINDI_PYTHON=sys.executable)
        r = subprocess.run([os.path.join(repo, "bin", "kindi"), "--version"], cwd=shadow, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertFalse(os.path.exists(marker))                # the cwd's kindi package was not imported
        self.assertFalse(os.path.exists(stdlib_marker))         # nor the cwd's runpy/argparse modules
        self.assertIn("kindi ", r.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows wrapper test")
    def test_cmd_wrapper_handles_parentheses_and_cwd_shadow(self):
        repo, shadow, marker, stdlib_marker = self._shadow_cwd()
        env = dict(os.environ, KINDI_SRC=repo)
        r = subprocess.run(["cmd", "/c", os.path.join(repo, "bin", "kindi.cmd"), "--version", "(x)"],
                            cwd=shadow, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertFalse(os.path.exists(marker))                # the cwd's kindi package was not imported
        self.assertFalse(os.path.exists(stdlib_marker))         # nor the cwd's runpy/argparse modules
        self.assertEqual(r.stdout.count("kindi "), 1)            # not run twice by %* in a parenthesized block


if __name__ == "__main__":
    unittest.main()
