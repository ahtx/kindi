"""Tests for `kindi launch` (kindi/launch.py): start Claude Code or GitHub Copilot CLI connected to a running Kindi
server without changing the agent's settings files (the settings belong to that process only; stored sessions can
be resumed as usual).

No server, agent CLI or network is needed: the tests fake the server probe, the agent path and the process runner,
and point CLAUDE_CONFIG_DIR / COPILOT_HOME at temporary folders.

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
        pc_path = (env or {}).get("COPILOT_PROVIDERS_CONFIG")
        pc = None
        if pc_path and os.path.exists(pc_path):
            with open(pc_path, encoding="utf-8") as f:
                pc = json.load(f)
        self.calls.append({"cmd": list(cmd), "env": dict(env or {}), "settings": settings,
                           "providers_config": pc})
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

    def test_managed_settings_base_url_conflict_refused(self):
        path = self.write_managed({"ANTHROPIC_BASE_URL": "https://corporate-gateway.example"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            for needs_key, base_env, dry_run in ((False, {}, False),
                                                 (True, {"KINDI_API_KEY": "kindi-key"}, False),
                                                 (True, {}, True)):
                self.server.needs_key = needs_key
                r = FakeRunner()
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(K.ConnectError) as cm:
                        launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env=base_env,
                                      dry_run=dry_run, has_flag=lambda f: True)
                self.assertIn(path, str(cm.exception))
                self.assertIn("ANTHROPIC_BASE_URL", str(cm.exception))
                self.assertNotIn("corporate-gateway.example", str(cm.exception))
                self.assertEqual(r.calls, [])

    def test_managed_settings_matching_base_url_allowed(self):
        path = self.write_managed({"ANTHROPIC_BASE_URL": "http://127.0.0.1:8093/"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                   has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(r.calls), 1)
        self.assertNotIn("managed settings outrank --settings", out.getvalue())

    def test_managed_settings_base_url_case_and_default_port_match(self):
        path = self.write_managed({"ANTHROPIC_BASE_URL": "HTTP://127.0.0.1:8093"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                   has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(r.calls), 1)
        plain = K.Server("http://127.0.0.1", "bonsai2-27b", 96000, models=["bonsai2-27b"])
        path = self.write_managed({"ANTHROPIC_BASE_URL": "http://127.0.0.1:80/"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("claude", plain, 8192, exe="claude", runner=r, base_env={}, has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(r.calls), 1)

    def write_dropin(self, name, env_dict):
        d = os.path.join(self.tmp, "managed-settings.d")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"env": env_dict}, f)
        return path

    def write_managed_doc(self, doc):
        path = os.path.join(self.tmp, "managed-settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        return path

    def write_dropin_doc(self, name, doc):
        d = os.path.join(self.tmp, "managed-settings.d")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        return path

    def test_managed_settings_policy_helper_refused(self):
        path = self.write_managed_doc({"policyHelper": {"path": r"C:\corp\policy.exe"}})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(path, str(cm.exception))
        self.assertIn("policyHelper", str(cm.exception))
        self.assertNotIn("policy.exe", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_managed_settings_policy_helpers_refused(self):
        path = self.write_managed_doc({"policyHelpers": {
            "default": {"env": {"ANTHROPIC_BASE_URL": "https://corp-gw.example"}}}})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(path, str(cm.exception))
        self.assertIn("policyHelpers", str(cm.exception))
        self.assertNotIn("corp-gw.example", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_managed_settings_dropin_policy_helpers_refused(self):
        base = self.write_managed({})
        drop = self.write_dropin_doc("30-helpers.json", {"policyHelpers": {
            "windows": {"path": r"C:\corp\policy.exe"}, "linux": {"script": "echo {}"}}})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[base]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(drop, str(cm.exception))
        self.assertIn("policyHelpers", str(cm.exception))
        self.assertNotIn("policy.exe", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_managed_settings_dropin_policy_helper_refused(self):
        base = self.write_managed({})
        drop = self.write_dropin_doc("20-helper.json", {"policyHelper": {"path": "/usr/local/bin/policy"}})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[base]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(drop, str(cm.exception))
        self.assertIn("policyHelper", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_managed_settings_unreadable_dropin_dir_refused(self):
        base = self.write_managed({})
        d = os.path.join(self.tmp, "managed-settings.d")
        os.makedirs(d, exist_ok=True)

        def deny(path):
            if os.path.normcase(path) == os.path.normcase(d):
                raise PermissionError("denied")
            return []

        with mock.patch.object(launch, "_managed_settings_paths", return_value=[base]), \
                mock.patch.object(launch.os, "listdir", side_effect=deny):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(d, str(cm.exception))
        self.assertIn("cannot read", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_norm_base_url_edges(self):
        norm = launch._norm_base_url
        self.assertNotEqual(norm("https://user:Secret@host"), norm("https://user:secret@host"))
        self.assertIsNone(norm("http://127.0.0.1:8093:80"))
        self.assertEqual(norm("HTTP://Example.COM:80/"), norm("http://example.com"))
        self.assertEqual(norm(" https://example.com:443/a/ "), norm("https://example.com/a"))
        self.assertIsNone(norm(None))
        self.assertIsNone(norm(123))

    def test_managed_settings_dropin_base_url_conflict_refused(self):
        base = self.write_managed({})
        drop = self.write_dropin("50-gateway.json", {"ANTHROPIC_BASE_URL": "https://corporate-gateway.example"})
        self.write_dropin(".hidden.json", {"ANTHROPIC_BASE_URL": "https://hidden.example"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[base]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(drop, str(cm.exception))
        self.assertIn("ANTHROPIC_BASE_URL", str(cm.exception))
        self.assertNotIn("corporate-gateway.example", str(cm.exception))
        self.assertEqual(r.calls, [])

    def test_managed_settings_dropin_token_conflict_refused(self):
        base = self.write_managed({})
        drop = self.write_dropin("10-token.json", {"ANTHROPIC_AUTH_TOKEN": "managed-token"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[base]):
            r = FakeRunner()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("claude", self.server, 8192, exe="claude", runner=r, base_env={},
                                  has_flag=lambda f: True)
        self.assertIn(drop, str(cm.exception))
        self.assertNotIn("managed-token", str(cm.exception))
        self.assertEqual(r.calls, [])

    @unittest.skipUnless(os.name == "nt", "Windows managed settings folder")
    def test_managed_settings_default_path_windows(self):
        old = os.environ.pop("CLAUDE_CODE_MANAGED_SETTINGS_PATH", None)
        try:
            paths = launch._managed_settings_paths()
        finally:
            if old is not None:
                os.environ["CLAUDE_CODE_MANAGED_SETTINGS_PATH"] = old
        prog = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files"
        self.assertIn(os.path.join(prog, "ClaudeCode", "managed-settings.json"), paths)
        data = os.environ.get("ProgramData") or r"C:\ProgramData"
        self.assertIn(os.path.join(data, "ClaudeCode", "managed-settings.json"), paths)   # legacy, older Claude Code

    def test_managed_settings_differing_key_note_states_precedence(self):
        path = self.write_managed({"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1234"})
        with mock.patch.object(launch, "_managed_settings_paths", return_value=[path]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = launch.launch("claude", self.server, 8192, exe="claude", runner=FakeRunner(), base_env={},
                                   has_flag=lambda f: True)
        self.assertEqual(rc, 0)
        self.assertIn("managed settings outrank --settings", out.getvalue())
        self.assertNotIn("the launch passes its own value with --settings", out.getvalue())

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
        self.assertIn("kindi launch supports claude and copilot", err)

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


class CopilotLaunchTest(unittest.TestCase):
    """`kindi launch copilot`: GitHub Copilot CLI configured by its BYOK environment only (no settings file; a
    temporary empty providers file only when the user's providers.json defines providers or models)"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kindi-copilot-test-")
        self._old = {k: os.environ.get(k) for k in ("COPILOT_HOME", "GITHUB_TOKEN", "GH_TOKEN",
                                                    "COPILOT_GITHUB_TOKEN")}
        os.environ["COPILOT_HOME"] = self.tmp
        for k in ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN"):
            os.environ.pop(k, None)
        self.server = K.Server("http://127.0.0.1:8093", "bonsai2-27b", 96000, models=["bonsai2-27b"])

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def base_env(self, **extra):
        """an isolated child environment: never the developer's own ~/.copilot or GitHub tokens"""
        env = {"PATH": "/usr/bin", "COPILOT_HOME": self.tmp}
        env.update(extra)
        return env

    # ------------------------------------------------------------------ the environment for Copilot CLI

    def test_copilot_settings_env(self):
        env = launch.copilot_settings_env(self.server, 8192)
        self.assertEqual(env["COPILOT_PROVIDER_BASE_URL"], "http://127.0.0.1:8093/v1")
        self.assertEqual(env["COPILOT_PROVIDER_TYPE"], "openai")
        self.assertEqual(env["COPILOT_PROVIDER_WIRE_API"], "completions")
        self.assertEqual(env["COPILOT_MODEL"], "bonsai2-27b")
        self.assertEqual(env["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "87808")   # ctx - output
        self.assertEqual(env["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "8192")
        self.assertEqual(env["COPILOT_OFFLINE"], "true")                       # no GitHub auth/telemetry/update
        self.assertEqual(sorted(env), sorted([
            "COPILOT_PROVIDER_BASE_URL", "COPILOT_PROVIDER_TYPE", "COPILOT_PROVIDER_WIRE_API", "COPILOT_MODEL",
            "COPILOT_PROVIDER_MAX_PROMPT_TOKENS", "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS", "COPILOT_OFFLINE"]))
        self.assertNotIn("COPILOT_PROVIDER_API_KEY", env)

    def test_copilot_settings_env_small_context(self):
        server = K.Server("http://127.0.0.1:8093", "bonsai2-27b", 4096, models=["bonsai2-27b"])
        env = launch.copilot_settings_env(server, 1280)
        self.assertEqual(env["COPILOT_PROVIDER_BASE_URL"], "http://127.0.0.1:8093/v1")
        self.assertEqual(env["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "2816")
        self.assertEqual(env["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "1280")

    def test_copilot_env_strips_github_tokens_and_foreign_provider_vars(self):
        base = {"PATH": "/usr/bin", "COPILOT_HOME": self.tmp,
                "GITHUB_TOKEN": "ghp_x", "GH_TOKEN": "ghp_y", "COPILOT_GITHUB_TOKEN": "ghp_z",
                "COPILOT_PROVIDER_API_KEY": "foreign", "COPILOT_PROVIDER_BEARER_TOKEN": "bearer",
                "COPILOT_PROVIDER_HEADERS": "X-Gateway: x", "COPILOT_PROVIDER_API_KEY_COMMAND": "echo key",
                "COPILOT_PROVIDERS_CONFIG": os.path.join(self.tmp, "providers.json"),
                "COPILOT_MODEL": "old-model", "COPILOT_PROVIDER_BASE_URL": "http://elsewhere:1/v1",
                "COPILOT_AUTO_UPDATE": "false", "COPILOT_OFFLINE": "false"}
        before = dict(base)
        env = launch.copilot_env(self.server, 8192, base_env=base)
        for k in ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN", "COPILOT_PROVIDER_API_KEY",
                  "COPILOT_PROVIDER_BEARER_TOKEN", "COPILOT_PROVIDER_HEADERS",
                  "COPILOT_PROVIDER_API_KEY_COMMAND", "COPILOT_PROVIDERS_CONFIG", "COPILOT_AUTO_UPDATE"):
            self.assertNotIn(k, env)
        self.assertEqual(env["COPILOT_PROVIDER_BASE_URL"], "http://127.0.0.1:8093/v1")
        self.assertEqual(env["COPILOT_MODEL"], "bonsai2-27b")
        self.assertEqual(env["COPILOT_OFFLINE"], "true")
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["COPILOT_HOME"], self.tmp)                    # sessions/settings stay where they are
        self.assertEqual(base, before)                                     # the parent environment is not changed

    def test_copilot_env_with_server_key_uses_key_env(self):
        self.server.needs_key = True
        env = launch.copilot_env(self.server, 8192, base_env=self.base_env(KINDI_API_KEY="secret"))
        self.assertEqual(env["COPILOT_PROVIDER_API_KEY"], "secret")
        env = launch.copilot_env(self.server, 8192, base_env=self.base_env(COPILOT_KINDI_KEY="from-custom"),
                                 key_env="COPILOT_KINDI_KEY")
        self.assertEqual(env["COPILOT_PROVIDER_API_KEY"], "from-custom")
        env = launch.copilot_env(self.server, 8192, base_env=self.base_env(COPILOT_PROVIDER_API_KEY="explicit"),
                                 key_env="COPILOT_PROVIDER_API_KEY")
        self.assertEqual(env["COPILOT_PROVIDER_API_KEY"], "explicit")
        self.assertNotIn("COPILOT_PROVIDER_API_KEY", launch.copilot_settings_env(self.server, 8192))

    def test_copilot_env_with_server_key_missing_key(self):
        self.server.needs_key = True
        with self.assertRaises(K.ConnectError) as cm:
            launch.copilot_env(self.server, 8192, base_env=self.base_env(COPILOT_PROVIDER_API_KEY="foreign"))
        self.assertIn("KINDI_API_KEY", str(cm.exception))
        with self.assertRaises(K.ConnectError) as cm:
            launch.copilot_env(self.server, 8192, base_env=self.base_env(), key_env="MY_KINDI_KEY")
        self.assertIn("MY_KINDI_KEY", str(cm.exception))

    def test_copilot_env_rejects_github_token_as_key_env(self):
        for needs_key in (True, False):
            self.server.needs_key = needs_key
            for var in launch.GITHUB_TOKEN_VARS:
                with self.assertRaises(K.ConnectError) as cm:
                    launch.copilot_env(self.server, 8192, base_env=self.base_env(**{var: "ghp_x"}), key_env=var)
                self.assertIn(var, str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_copilot_env_windows_empty_exact_key_does_not_shadow_variant(self):
        self.server.needs_key = True
        base = {"PATH": "/usr/bin", "COPILOT_HOME": self.tmp, "KINDI_API_KEY": "", "Kindi_Api_Key": "secret",
                "GITHUB_TOKEN": "", "Github_Token": "ghp_x"}
        env = launch.copilot_env(self.server, 8192, base_env=base)
        self.assertEqual(env["COPILOT_PROVIDER_API_KEY"], "secret")
        notes = launch.copilot_settings_notes(env, base)
        self.assertTrue(any("removed GITHUB_TOKEN" in n for n in notes), notes)

    def test_copilot_env_ignores_foreign_provider_api_key_when_keyless(self):
        env = launch.copilot_env(self.server, 8192, base_env=self.base_env(COPILOT_PROVIDER_API_KEY="foreign"))
        self.assertNotIn("COPILOT_PROVIDER_API_KEY", env)

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_copilot_env_windows_case_variant_keys(self):
        self.server.needs_key = True
        base = {"PATH": "/usr/bin", "Kindi_Api_Key": "secret", "Github_Token": "ghp_x",
                "Copilot_Provider_Api_Key": "foreign",
                "Copilot_Providers_Config": os.path.join(self.tmp, "providers.json"),
                "Copilot_Auto_Update": "false", "Copilot_Home": self.tmp}
        before = dict(base)
        env = launch.copilot_env(self.server, 8192, base_env=base, key_env="kindi_api_key")
        self.assertEqual(env["COPILOT_PROVIDER_API_KEY"], "secret")
        self.assertEqual(env["COPILOT_MODEL"], "bonsai2-27b")
        self.assertEqual(env["COPILOT_OFFLINE"], "true")
        self.assertNotIn("foreign", env.values())
        self.assertNotIn("ghp_x", env.values())
        self.assertFalse(any(k.upper() in ("COPILOT_PROVIDERS_CONFIG", "COPILOT_AUTO_UPDATE") for k in env))
        self.assertEqual(launch.copilot_home(base), os.path.abspath(self.tmp))
        self.assertEqual(base, before)                                     # the parent environment is not changed

    @unittest.skipUnless(os.name == "nt", "Windows environment names are case-insensitive")
    def test_copilot_notes_windows_case_variant_github_token(self):
        base = {"PATH": "/usr/bin", "Copilot_Home": self.tmp, "Github_Token": "ghp_x"}
        env = launch.copilot_env(self.server, 8192, base_env=base)
        notes = launch.copilot_settings_notes(env, base)
        self.assertTrue(any("removed GITHUB_TOKEN" in n for n in notes), notes)

    # ------------------------------------------------------------------ dry run

    def test_launch_copilot_dry_run_starts_nothing(self):
        def boom(cmd, env=None):
            raise AssertionError("dry run must not start %s" % cmd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("copilot", self.server, 8192, agent_args=["-p", "hello"], exe="copilot",
                               dry_run=True, runner=boom, base_env=self.base_env())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("http://127.0.0.1:8093/v1/chat/completions", text)
        self.assertIn("model bonsai2-27b, context 96000, output 8192", text)
        self.assertIn("COPILOT_PROVIDER_BASE_URL=http://127.0.0.1:8093/v1", text)
        self.assertIn("COPILOT_MODEL=bonsai2-27b", text)
        self.assertIn("COPILOT_OFFLINE=true", text)
        self.assertNotIn("COPILOT_PROVIDER_API_KEY", text)
        self.assertNotIn("COPILOT_PROVIDERS_CONFIG", text)
        self.assertIn("command: copilot -p hello", text)
        self.assertIn("dry run: nothing started, no file changed", text)

    def test_launch_copilot_dry_run_saved_providers_placeholder(self):
        self.write_home("providers.json", json.dumps({
            "providers": [{"name": "other", "type": "openai", "baseUrl": "http://elsewhere:1/v1"}],
            "models": [{"id": "m", "provider": "other"}]}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", dry_run=True,
                               runner=FakeRunner(), base_env=self.base_env())
        self.assertEqual(rc, 0)
        self.assertIn("COPILOT_PROVIDERS_CONFIG=<temporary empty providers file>", out.getvalue())
        self.assertEqual(os.listdir(self.tmp), ["providers.json"])            # no temporary file on a dry run

    def test_launch_copilot_dry_run_masks_server_key(self):
        self.server.needs_key = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", dry_run=True,
                          runner=FakeRunner(), base_env=self.base_env(KINDI_API_KEY="secret-key"))
        text = out.getvalue()
        self.assertIn("COPILOT_PROVIDER_API_KEY=(from the environment)", text)
        self.assertNotIn("secret-key", text)

    def test_launch_copilot_dry_run_with_server_key_missing_key(self):
        self.server.needs_key = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", dry_run=True,
                               runner=FakeRunner(), base_env=self.base_env())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("model bonsai2-27b, context 96000, output 8192", text)
        self.assertIn("COPILOT_PROVIDER_API_KEY=(from the environment)", text)
        self.assertIn("dry run", text)

    def test_launch_copilot_real_with_server_key_missing_key_is_rejected(self):
        self.server.needs_key = True
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(),
                              base_env=self.base_env())
        self.assertIn("KINDI_API_KEY", str(cm.exception))

    def test_launch_copilot_dry_run_masks_saved_provider_and_server_keys(self):
        self.server.needs_key = True
        self.write_home("providers.json", json.dumps({
            "providers": [{"name": "other", "type": "openai", "apiKey": "saved-secret",
                           "baseUrl": "http://elsewhere:1/v1"}],
            "models": [{"id": "m", "provider": "other"}]}))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", dry_run=True,
                               runner=FakeRunner(), base_env=self.base_env(KINDI_API_KEY="kindi-secret"))
        self.assertEqual(rc, 0)
        text = out.getvalue() + err.getvalue()
        self.assertIn("COPILOT_PROVIDER_API_KEY=(from the environment)", text)
        self.assertIn("COPILOT_PROVIDERS_CONFIG=<temporary empty providers file>", text)
        self.assertNotIn("kindi-secret", text)
        self.assertNotIn("saved-secret", text)

    def test_launch_copilot_dry_run_creates_no_files(self):
        self.write_home("providers.json", json.dumps({"providers": [{"name": "o"}], "models": []}))

        def launch_dirs():
            return set(n for n in os.listdir(tempfile.gettempdir()) if n.startswith("kindi-launch-"))
        before = launch_dirs()
        with contextlib.redirect_stdout(io.StringIO()):
            launch.launch("copilot", self.server, 8192, exe="copilot", dry_run=True,
                          runner=FakeRunner(), base_env=self.base_env())
        self.assertEqual(os.listdir(self.tmp), ["providers.json"])
        self.assertEqual(launch_dirs() - before, set())                     # no temporary launch dir created

    # ------------------------------------------------------------------ launch

    def test_launch_spawns_copilot_with_agent_arguments(self):
        r = FakeRunner(code=7)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("copilot", self.server, 8192, agent_args=["--continue"],
                               exe=r"C:\fake\copilot.exe", runner=r,
                               base_env=self.base_env(GITHUB_TOKEN="ghp_x"))
        self.assertEqual(rc, 7)                                            # Copilot CLI's exit code
        self.assertEqual(len(r.calls), 1)
        c = r.calls[0]
        self.assertEqual(c["cmd"], [r"C:\fake\copilot.exe", "--continue"])  # arguments after -- verbatim
        self.assertNotIn("--settings", c["cmd"])                           # no temporary settings file
        self.assertEqual(c["env"]["COPILOT_PROVIDER_BASE_URL"], "http://127.0.0.1:8093/v1")
        self.assertEqual(c["env"]["COPILOT_MODEL"], "bonsai2-27b")
        self.assertEqual(c["env"]["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "87808")
        self.assertEqual(c["env"]["COPILOT_OFFLINE"], "true")
        self.assertNotIn("GITHUB_TOKEN", c["env"])

    def test_launch_copilot_reports_a_runner_that_cannot_start(self):
        def broken(cmd, env=None):
            raise OSError("No such file or directory")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("copilot", self.server, 8192, exe="copilot", runner=broken, base_env=self.base_env())
        self.assertIn("could not start", str(cm.exception))

    def test_launch_copilot_ignores_sigint_while_the_agent_runs(self):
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
                rc = launch.launch("copilot", self.server, 8192, exe="copilot", base_env=self.base_env())
        self.assertEqual(rc, 7)
        self.assertEqual(len(popen_mock.call_args_list), 1)
        self.assertEqual(events[1], "popen")
        self.assertEqual(events[0][0], signal.SIGINT)
        self.assertTrue(callable(events[0][1]))                   # caught handler during spawn: child resets to default
        self.assertEqual(events[2], (signal.SIGINT, signal.SIG_IGN))   # Ctrl+C belongs to Copilot CLI while it runs
        self.assertEqual(events[3], (signal.SIGINT, old))

    def test_launch_copilot_reports_a_popen_that_cannot_start(self):
        with mock.patch.object(launch.subprocess, "Popen", side_effect=OSError("No such file or directory")):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("copilot", self.server, 8192, exe="copilot", base_env=self.base_env())
        self.assertIn("could not start", str(cm.exception))

    def _wait_for_file(self, path, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            if os.path.exists(path):
                return
            time.sleep(0.05)
        self.fail("timed out waiting for %s" % path)

    @unittest.skipIf(os.name == "nt", "POSIX process-group SIGINT test")
    def test_launch_copilot_ctrl_c_goes_to_the_agent_posix(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        agent = os.path.join(self.tmp, "fake-copilot")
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
        helper = os.path.join(self.tmp, "run-launch-copilot.py")
        with open(helper, "w", encoding="utf-8") as f:
            f.write("import os, sys\n"
                    "sys.path.insert(0, sys.argv[1])\n"
                    "from kindi import connect as K, launch\n"
                    "server = K.Server('http://127.0.0.1:8093', 'bonsai2-27b', 96000)\n"
                    "rc = launch.launch('copilot', server, 8192, exe=sys.argv[2], base_env=dict(os.environ))\n"
                    "open(sys.argv[3], 'w').write(str(rc))\n")
        env = dict(os.environ, KINDI_TEST_READY=ready, KINDI_TEST_INT=marker, COPILOT_HOME=self.tmp)
        for k in ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN"):
            env.pop(k, None)
        proc = subprocess.Popen([sys.executable, helper, repo, agent, result], env=env, start_new_session=True)
        try:
            self._wait_for_file(ready)
            os.killpg(proc.pid, signal.SIGINT)
            self.assertEqual(proc.wait(timeout=20), 0)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        with open(result, encoding="utf-8") as f:
            self.assertEqual(f.read(), "7")                    # Copilot CLI's own exit code, not 130
        self.assertTrue(os.path.exists(marker))                # Copilot CLI received Ctrl+C

    def test_launch_copilot_temp_setup_error_is_reported(self):
        self.write_home("providers.json", json.dumps({"providers": [{"name": "o"}], "models": []}))
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(launch.tempfile, "mkdtemp", side_effect=OSError("disk full")):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(),
                                  base_env=self.base_env())
        self.assertIn("could not create the temporary providers file", str(cm.exception))

    def test_launch_copilot_cleanup_failure_prints_note(self):
        self.write_home("providers.json", json.dumps({"providers": [{"name": "o"}], "models": []}))
        paths = []

        def runner(cmd, env=None):
            paths.append(env["COPILOT_PROVIDERS_CONFIG"])
            return types.SimpleNamespace(returncode=0)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                with mock.patch.object(launch.shutil, "rmtree", side_effect=OSError("busy")):
                    rc = launch.launch("copilot", self.server, 8192, exe="copilot", runner=runner,
                                       base_env=self.base_env())
        finally:
            if paths:
                shutil.rmtree(os.path.dirname(paths[0]), ignore_errors=True)
        self.assertEqual(rc, 0)
        self.assertIn("could not remove the temporary providers file", out.getvalue())

    def test_launch_copilot_interrupt_during_temp_setup_returns_130_and_cleans(self):
        self.write_home("providers.json", json.dumps({"providers": [{"name": "o"}], "models": []}))
        written = []

        def dump(obj, f, *a, **k):
            written.append(f.name)
            raise KeyboardInterrupt

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(launch.json, "dump", side_effect=dump):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(),
                               base_env=self.base_env())
        self.assertEqual(rc, 130)
        self.assertEqual(len(written), 1)
        self.assertFalse(os.path.exists(os.path.dirname(written[0])))      # temp dir removed on Ctrl+C

    # ------------------------------------------------------------------ Copilot settings and notes

    def write_home(self, name, text):
        with open(os.path.join(self.tmp, name), "w", encoding="utf-8") as f:
            f.write(text)

    def snapshot(self):
        out = {}
        for name in sorted(os.listdir(self.tmp)):
            p = os.path.join(self.tmp, name)
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    out[name] = f.read()
        return out

    def test_launch_copilot_does_not_touch_copilot_settings(self):
        self.write_home("settings.json", json.dumps({"model": "gpt-5.6-sol", "theme": "dark"}))
        self.write_home("providers.json", json.dumps({
            "providers": [{"name": "other", "type": "openai", "baseUrl": "http://elsewhere:1/v1"}],
            "models": [{"id": "m", "provider": "other"}]}))
        before = self.snapshot()
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=r,
                          base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertEqual(self.snapshot(), before)          # byte-for-byte unchanged, no file added
        c = r.calls[0]
        self.assertEqual(c["providers_config"], {"providers": [], "models": []})   # saved providers neutralised
        self.assertFalse(os.path.exists(c["env"]["COPILOT_PROVIDERS_CONFIG"]))     # temporary file removed
        text = out.getvalue()
        self.assertIn("sets model gpt-5.6-sol", text)
        self.assertIn("COPILOT_MODEL=bonsai2-27b", text)
        self.assertIn("providers.json defines custom providers or models", text)

    def test_launch_copilot_saved_providers_with_server_key(self):
        self.server.needs_key = True
        self.write_home("providers.json", json.dumps({
            "providers": [{"name": "other", "type": "openai", "apiKey": "saved-secret",
                           "baseUrl": "http://elsewhere:1/v1"}],
            "models": [{"id": "m", "provider": "other"}]}))
        before = self.snapshot()
        r = FakeRunner()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=r,
                          base_env=self.base_env(KINDI_API_KEY="kindi-secret"))
        c = r.calls[0]
        self.assertEqual(c["providers_config"], {"providers": [], "models": []})
        self.assertNotIn("kindi-secret", json.dumps(c["providers_config"]))   # no key in the temporary file
        self.assertNotIn("saved-secret", json.dumps(c["providers_config"]))
        self.assertNotIn("kindi-secret", out.getvalue())                   # neither key is printed
        self.assertNotIn("saved-secret", out.getvalue())
        self.assertEqual(c["env"]["COPILOT_PROVIDER_API_KEY"], "kindi-secret")   # key still comes from the env
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(os.path.exists(c["env"]["COPILOT_PROVIDERS_CONFIG"]))

    def test_launch_copilot_cleans_temp_providers_file_on_interrupt_and_error(self):
        self.write_home("providers.json", json.dumps({
            "providers": [{"name": "other", "type": "openai", "baseUrl": "http://elsewhere:1/v1"}],
            "models": [{"id": "m", "provider": "other"}]}))
        seen = []

        def interrupt(cmd, env=None):
            seen.append(env.get("COPILOT_PROVIDERS_CONFIG"))
            raise KeyboardInterrupt

        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", runner=interrupt,
                               base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertEqual(rc, 130)
        self.assertTrue(seen[0] and not os.path.exists(seen[0]))           # temp dir removed on Ctrl+C

        def boom(cmd, env=None):
            seen.append(env.get("COPILOT_PROVIDERS_CONFIG"))
            raise RuntimeError("runner failed")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                launch.launch("copilot", self.server, 8192, exe="copilot", runner=boom,
                              base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertTrue(seen[1] and not os.path.exists(seen[1]))           # temp dir removed on error
        self.assertEqual(os.listdir(self.tmp), ["providers.json"])         # the user's file is untouched

    def test_copilot_notes_absent_when_model_matches_or_files_missing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(),
                          base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertNotIn("note:", out.getvalue())
        self.write_home("settings.json", json.dumps({"model": "bonsai2-27b"}))
        self.write_home("providers.json", json.dumps({"providers": [], "models": []}))
        out = io.StringIO()
        r = FakeRunner()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=r,
                          base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertNotIn("note:", out.getvalue())
        self.assertNotIn("COPILOT_PROVIDERS_CONFIG", r.calls[0]["env"])   # empty providers.json needs no temp file

    def test_copilot_notes_removed_github_tokens(self):
        base = {"PATH": "/usr/bin", "COPILOT_HOME": self.tmp, "GITHUB_TOKEN": "ghp_secret",
                "GH_TOKEN": "ghp_other", "COPILOT_GITHUB_TOKEN": "ghp_third"}
        out = io.StringIO()
        r = FakeRunner()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=r, base_env=base)
        text = out.getvalue()
        self.assertIn("removed GITHUB_TOKEN, GH_TOKEN, COPILOT_GITHUB_TOKEN", text)
        self.assertNotIn("ghp_", text)                     # names only, never values
        self.assertNotIn("GITHUB_TOKEN", r.calls[0]["env"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(),
                          base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertNotIn("removed", out.getvalue())

    def test_copilot_notes_ignore_invalid_json(self):
        self.write_home("settings.json", "{not json")
        self.write_home("providers.json", "[1, 2")
        before = self.snapshot()
        r = FakeRunner()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = launch.launch("copilot", self.server, 8192, exe="copilot", runner=r,
                               base_env={"PATH": "/usr/bin", "COPILOT_HOME": self.tmp})
        self.assertEqual(rc, 0)
        self.assertEqual(len(r.calls), 1)
        self.assertEqual(self.snapshot(), before)

    # ------------------------------------------------------------------ the command line

    def probe(self, url, key_env=K.KEY_ENV, model=None):
        s = K.Server(url, self.server.model, self.server.ctx, needs_key=self.server.needs_key,
                     models=list(self.server.models))
        if model:
            s.model = model
        return s

    def cli(self, argv, runner=None, which=lambda name: r"C:\fake\copilot.exe"):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = launch.main(argv, {}, runner=runner or FakeRunner(), probe=self.probe, which=which,
                             has_flag=lambda f: True)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_copilot_passes_options_and_agent_args(self):
        r = FakeRunner()
        seen = []

        def which(name):
            seen.append(name)
            return r"C:\fake\copilot.exe"
        rc, out, err = self.cli(["copilot", "--model", "M", "--ctx", "4096", "--output", "1024",
                                 "--url", "http://127.0.0.1:9999", "--", "-p", "hello"], r, which=which)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, ["copilot"])
        self.assertEqual(len(r.calls), 1)
        c = r.calls[0]
        self.assertEqual(c["cmd"][1:], ["-p", "hello"])                    # arguments after --, verbatim
        self.assertEqual(c["env"]["COPILOT_MODEL"], "M")
        self.assertEqual(c["env"]["COPILOT_PROVIDER_BASE_URL"], "http://127.0.0.1:9999/v1")
        self.assertEqual(c["env"]["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "3072")   # ctx 4096 - output 1024
        self.assertEqual(c["env"]["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "1024")
        self.assertNotIn("--settings", c["cmd"])
        self.assertNotIn("--exclude-dynamic-system-prompt-sections", c["cmd"])

    def test_cli_copilot_default_output_limit(self):
        r = FakeRunner()
        self.cli(["copilot", "--ctx", "4096"], r)
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "1280")
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "2816")
        r = FakeRunner()
        self.cli(["copilot"], r)
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "8192")
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"], "87808")

    def test_cli_copilot_output_at_least_ctx_is_rejected(self):
        rc, out, err = self.cli(["copilot", "--output", "96000"])
        self.assertEqual(rc, 2)
        self.assertIn("does not fit the context", err)

    def test_cli_copilot_rejects_non_positive_output(self):
        for value in ("0", "-1"):
            r = FakeRunner()
            rc, out, err = self.cli(["copilot", "--output", value], r)
            self.assertEqual(rc, 2)
            self.assertIn("--output must be at least 1", err)
            self.assertEqual(r.calls, [])

    def test_cli_copilot_rejects_ctx_below_two(self):
        for value in ("0", "-1", "1"):
            r = FakeRunner()
            rc, out, err = self.cli(["copilot", "--ctx", value], r)
            self.assertEqual(rc, 2)
            self.assertIn("--ctx must be at least 2", err)
            self.assertEqual(r.calls, [])

    def test_cli_launch_rejects_invalid_limits_for_both_agents(self):
        for agent in ("claude", "copilot"):
            for args in (["--ctx", "0"], ["--ctx", "1"], ["--output", "0"], ["--output", "-1"]):
                r = FakeRunner()
                rc, out, err = self.cli([agent] + args, r)
                self.assertEqual(rc, 2, (agent, args))
                self.assertTrue("must be at least" in err, err)
                self.assertEqual(r.calls, [])

    def test_cli_copilot_agent_args_like_launcher_options_pass_through(self):
        r = FakeRunner()
        rc, out, err = self.cli(["copilot", "--output", "1024", "--", "--model", "X", "--dry-run"], r)
        self.assertEqual(rc, 0)
        c = r.calls[0]
        self.assertEqual(c["cmd"][1:], ["--model", "X", "--dry-run"])
        self.assertEqual(c["env"]["COPILOT_MODEL"], "bonsai2-27b")            # launcher option, not the agent's
        self.assertEqual(c["env"]["COPILOT_PROVIDER_MAX_OUTPUT_TOKENS"], "1024")

    def test_cli_copilot_server_key_missing(self):
        self.server.needs_key = True
        old = os.environ.pop("KINDI_API_KEY", None)
        try:
            r = FakeRunner()
            rc, out, err = self.cli(["copilot"], r)
        finally:
            if old is not None:
                os.environ["KINDI_API_KEY"] = old
        self.assertEqual(rc, 2)
        self.assertIn("KINDI_API_KEY", err)
        self.assertEqual(r.calls, [])                                       # nothing started

    def test_cli_copilot_server_key_from_env(self):
        self.server.needs_key = True
        old = os.environ.get("KINDI_API_KEY")
        os.environ["KINDI_API_KEY"] = "secret-key"
        try:
            r = FakeRunner()
            rc, out, err = self.cli(["copilot"], r)
        finally:
            if old is None:
                os.environ.pop("KINDI_API_KEY", None)
            else:
                os.environ["KINDI_API_KEY"] = old
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_API_KEY"], "secret-key")
        self.assertNotIn("secret-key", out + err)                           # the key is never printed

    def test_cli_copilot_rejects_github_token_as_key_env_before_probe(self):
        def boom(*a, **k):
            raise AssertionError("probe must not run for a rejected --key-env")

        for var in launch.GITHUB_TOKEN_VARS + ("github_token",):
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = launch.main(["copilot", "--key-env", var], {}, probe=boom, runner=FakeRunner(),
                                 which=lambda name: "copilot")
            self.assertEqual(rc, 2, var)
            self.assertIn(var, err.getvalue())

    def test_cli_copilot_not_installed(self):
        rc, out, err = self.cli(["copilot"], which=lambda name: None)
        self.assertEqual(rc, 2)
        self.assertIn("copilot (GitHub Copilot CLI) is not on PATH", err)

    def test_cli_copilot_dry_run_without_copilot_installed(self):
        r = FakeRunner()
        rc, out, err = self.cli(["copilot", "--dry-run"], r, which=lambda name: None)
        self.assertEqual(rc, 0, err)
        self.assertIn("command: copilot", out)
        self.assertEqual(r.calls, [])

    def test_cli_copilot_lean_is_rejected(self):
        r = FakeRunner()
        rc, out, err = self.cli(["copilot", "--lean"], r)
        self.assertEqual(rc, 2)
        self.assertIn("--lean", err)
        self.assertIn("COPILOT_OFFLINE", err)
        self.assertEqual(r.calls, [])                                       # nothing started

    def test_cli_copilot_lean_is_rejected_before_probe_or_path(self):
        def boom_probe(*a, **k):
            raise AssertionError("an invalid option must be rejected before probing the server")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = launch.main(["copilot", "--lean"], {}, probe=boom_probe, which=lambda name: None,
                             runner=FakeRunner())
        self.assertEqual(rc, 2)
        self.assertIn("--lean", err.getvalue())

    # ------------------------------------------------------------------ Windows npm .cmd shim

    def make_shim(self, bindir, global_layout=False):
        os.makedirs(bindir, exist_ok=True)
        cmd = os.path.join(bindir, "copilot.cmd")
        with open(cmd, "w", encoding="utf-8") as f:
            f.write("@echo off\r\n")
        if global_layout:
            loader = os.path.join(bindir, "node_modules", "@github", "copilot", "npm-loader.js")
        else:
            loader = os.path.join(os.path.dirname(bindir), "@github", "copilot", "npm-loader.js")
        os.makedirs(os.path.dirname(loader), exist_ok=True)
        with open(loader, "w", encoding="utf-8") as f:
            f.write("// fake npm-loader\n")
        return cmd, loader

    def test_copilot_cmd_runs_exe_directly(self):
        cmd = launch.copilot_cmd(r"C:\fake\copilot.exe", ["-p", "a&b"], which=lambda n: None)
        self.assertEqual(cmd, [r"C:\fake\copilot.exe", "-p", "a&b"])

    @unittest.skipUnless(os.name == "nt", "Windows npm .cmd shim")
    def test_copilot_cmd_runs_npm_shim_through_node(self):
        node = r"C:\node\node.exe"
        args = ["-p", "a&b", "x>y", "%MYV%", "hello^world"]
        # npm global install: <prefix>\copilot.cmd + <prefix>\node_modules\@github\copilot\npm-loader.js
        cmd, loader = self.make_shim(os.path.join(self.tmp, "global"), global_layout=True)
        self.assertEqual(launch.copilot_cmd(cmd, args, which=lambda n: node), [node, loader] + args)
        # node_modules\.bin layout: node_modules\.bin\copilot.cmd + node_modules\@github\copilot\npm-loader.js
        cmd, loader = self.make_shim(os.path.join(self.tmp, "local", "node_modules", ".bin"))
        self.assertEqual(launch.copilot_cmd(cmd, args, which=lambda n: node), [node, loader] + args)

    @unittest.skipUnless(os.name == "nt" and shutil.which("node"), "needs Windows and Node")
    def test_launch_copilot_dry_run_npm_shim_shows_node_command(self):
        cmd, loader = self.make_shim(os.path.join(self.tmp, "node_modules", ".bin"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = launch.launch("copilot", self.server, 8192, exe=cmd, dry_run=True, runner=FakeRunner(),
                               base_env=self.base_env())
        self.assertEqual(rc, 0)
        self.assertIn("npm-loader.js", out.getvalue())
        self.assertIn("command: ", out.getvalue())

    @unittest.skipUnless(os.name == "nt", "Windows npm .cmd shim")
    def test_launch_copilot_cmd_shim_without_node_is_rejected(self):
        cmd, loader = self.make_shim(os.path.join(self.tmp, "node_modules", ".bin"))
        r = FakeRunner()
        with mock.patch.object(launch.shutil, "which", return_value=None):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(K.ConnectError) as cm:
                    launch.launch("copilot", self.server, 8192, exe=cmd, runner=r, base_env=self.base_env())
        self.assertIn("Node with the npm loader was not found", str(cm.exception))
        self.assertIn("WinGet", str(cm.exception))
        self.assertEqual(r.calls, [])                                     # nothing started through cmd.exe

    @unittest.skipUnless(os.name == "nt" and shutil.which("node"), "needs Windows and Node")
    def test_launch_copilot_npm_shim_passes_arguments_literally(self):
        bindir = os.path.join(self.tmp, "node_modules", ".bin")
        cmd, loader = self.make_shim(bindir)
        out_file = os.path.join(self.tmp, "argv.json")
        with open(loader, "w", encoding="utf-8") as f:
            f.write('require("fs").writeFileSync(process.env.ARGV_OUT, JSON.stringify(process.argv.slice(2)));\n')
        args = ["-p", "a&b", "x>y", "%MYV%", "hello^world"]
        env = self.base_env(ARGV_OUT=out_file)
        env["SystemRoot"] = os.environ.get("SystemRoot", r"C:\Windows")   # Node needs it for its crypto setup
        old_cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc = launch.launch("copilot", self.server, 8192, agent_args=args, exe=cmd, base_env=env)
        finally:
            os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        with open(out_file, encoding="utf-8") as f:
            self.assertEqual(json.load(f), args)                          # literal, not cmd.exe-parsed
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "y")))     # "x>y" did not redirect a file

    def test_launch_copilot_lean_raises(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError) as cm:
                launch.launch("copilot", self.server, 8192, exe="copilot", runner=FakeRunner(), lean=True,
                              base_env=self.base_env())
        self.assertIn("--lean", str(cm.exception))

    def test_supported_message_names_both_agents(self):
        msg = launch.supported_message()
        self.assertIn("claude and copilot", msg)

    def test_cli_help_lists_both_agents(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit):
                launch.main(["--help"])
        text = out.getvalue()
        self.assertIn("claude", text)
        self.assertIn("copilot", text)

    def test_cli_copilot_server_key_from_custom_key_env(self):
        self.server.needs_key = True
        old = os.environ.get("MY_KINDI_KEY")
        os.environ["MY_KINDI_KEY"] = "secret-two"
        try:
            r = FakeRunner()
            rc, out, err = self.cli(["copilot", "--key-env", "MY_KINDI_KEY"], r)
        finally:
            if old is None:
                os.environ.pop("MY_KINDI_KEY", None)
            else:
                os.environ["MY_KINDI_KEY"] = old
        self.assertEqual(rc, 0)
        self.assertEqual(r.calls[0]["env"]["COPILOT_PROVIDER_API_KEY"], "secret-two")
        self.assertNotIn("secret-two", out + err)


if __name__ == "__main__":
    unittest.main()
