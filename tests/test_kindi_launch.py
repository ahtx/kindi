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
import sys
import tempfile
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
        base = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-x"}
        env = launch.claude_env(self.server, 8192, base_env=base)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8093")
        self.assertEqual(env["ANTHROPIC_MODEL"], "bonsai2-27b")
        self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")
        self.assertNotIn("ANTHROPIC_API_KEY", env)                  # must not go to Kindi
        self.assertEqual(base["ANTHROPIC_API_KEY"], "sk-ant-x")     # the parent environment is not changed
        self.assertEqual(base, {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-x"})

    def test_child_env_with_server_key(self):
        self.server.needs_key = True
        env = launch.claude_env(self.server, 8192, base_env={"ANTHROPIC_AUTH_TOKEN": "secret"})
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "secret")
        env = launch.claude_env(self.server, 8192, base_env={"KINDI_API_KEY": "from-key-env"})
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "from-key-env")
        with self.assertRaises(K.ConnectError):
            launch.claude_env(self.server, 8192, base_env={})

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
        original = json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://elsewhere:1", "ANTHROPIC_API_KEY": "sk-ant-x"},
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
        self.assertIn("apiKeyHelper", out.getvalue())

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

    def test_launch_reports_a_runner_that_cannot_start(self):
        def broken(cmd, env=None):
            raise OSError("No such file or directory")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(K.ConnectError):
                launch.launch("claude", self.server, 8192, exe="claude", runner=broken, has_flag=lambda f: True)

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

    def test_cli_output_limit_defaults_to_a_third_of_the_context_at_most_8192(self):
        r = FakeRunner()
        self.cli(["claude", "--ctx", "4096"], r)
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1280")
        r = FakeRunner()
        self.cli(["claude"], r)
        self.assertEqual(r.calls[0]["settings"]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")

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
        self.server.needs_key = True
        for var in launch.GITHUB_TOKEN_VARS:
            with self.assertRaises(K.ConnectError) as cm:
                launch.copilot_env(self.server, 8192, base_env=self.base_env(**{var: "ghp_x"}), key_env=var)
            self.assertIn(var, str(cm.exception))

    def test_copilot_env_ignores_foreign_provider_api_key_when_keyless(self):
        env = launch.copilot_env(self.server, 8192, base_env=self.base_env(COPILOT_PROVIDER_API_KEY="foreign"))
        self.assertNotIn("COPILOT_PROVIDER_API_KEY", env)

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

    def test_cli_copilot_not_installed(self):
        rc, out, err = self.cli(["copilot"], which=lambda name: None)
        self.assertEqual(rc, 2)
        self.assertIn("copilot (GitHub Copilot CLI) is not on PATH", err)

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
