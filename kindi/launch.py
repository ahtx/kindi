# SPDX-License-Identifier: AGPL-3.0-only
"""kindi launch AGENT: start a coding agent connected to a running Kindi server without changing its settings file.

  kindi launch claude                       start Claude Code against the Kindi server
  kindi launch claude --model bonsai2-27b   the model id for this launch
  kindi launch claude --lean                smaller prompt: no MCP servers (their tool definitions are not sent)
  kindi launch claude --dry-run             show the server, the limits and the command; start nothing
  kindi launch claude -- --continue         everything after -- goes to Claude Code itself: --continue and
                                            --resume resume a stored Claude Code conversation
  kindi launch copilot                      start GitHub Copilot CLI against the Kindi server
  kindi launch copilot --model bonsai2-27b  the model id for this launch
  kindi launch copilot --dry-run            show the server, the limits, the env and the command; start nothing
  kindi launch copilot -- -p "hello"        everything after -- goes to Copilot CLI itself (--continue, --resume, -p)

The base URL, model id, context and output limit come from the server, as with `kindi connect`, but they are given to
this one process only. Claude Code gets them in its environment and in a temporary settings file passed with
--settings; GitHub Copilot CLI gets them in its BYOK environment only (COPILOT_PROVIDER_*; a saved providers.json is
ignored for the run through a temporary empty providers file). Neither agent's own settings file is changed
(~/.claude/settings.json, ~/.copilot/settings.json and providers.json), so the next run without `kindi launch` uses
your normal configuration again. Stored sessions are not touched either: resume one with
`kindi launch AGENT -- --continue` or `-- --resume`.

Kindi's prompt cache reuses the tokens an earlier request ends with, so an agent prompt is read again from the point
where it changed. For Claude Code the launch therefore passes --exclude-dynamic-system-prompt-sections (the
per-machine sections - cwd, env info, git status - move into the first user message, the system prompt stays the
same) and CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 (no telemetry, error reports or update requests; Kindi serves
one request at a time). For GitHub Copilot CLI the launch sets COPILOT_OFFLINE=true (no GitHub sign-in, telemetry,
update requests, web tools or GitHub MCP server) and removes GitHub tokens and inherited COPILOT_PROVIDER_* settings
from the child environment; Copilot CLI has no --lean option here.

Supported agents: claude (Claude Code) and copilot (GitHub Copilot CLI). Both read the base URL, token and model
from the environment. The other agents of `kindi connect` (opencode, codex, pi, hermes, openclaw) take their
settings from files only: use `kindi connect AGENT` for those.

Runs on the computer where the agent runs (standard library only, Python 3.6 or later).
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.parse

from . import connect as K

LAUNCH_AGENTS = ("claude", "copilot")
GITHUB_TOKEN_VARS = ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN")
# Runtime settings for Claude Code with Kindi, given to this process only:
#  --exclude-dynamic-system-prompt-sections: moves the per-machine sections (cwd, env info, git status) from the
#    system prompt into the first user message, so the system prompt stays the same between requests and sessions
#    and Kindi's prompt cache reuses it (a cold read of a Claude Code prompt costs tens of seconds).
#  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: no telemetry, error reports or update requests; Kindi serves one
#    request at a time.
#  LEAN_ARGS (opt-in, --lean): no MCP servers in the prompt: their tool definitions are not sent with every request.
#    (Measured: 14,471 prompt tokens instead of 15,206 with the MCP servers configured on the test machine. Do not add
#    --disable-slash-commands: it made the prompt larger, 17,441 tokens.)
CLAUDE_ARGS = ("--exclude-dynamic-system-prompt-sections",)
LEAN_ARGS = ("--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}')
SESSION_ENV = {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
# Provider switches that make Claude Code ignore ANTHROPIC_BASE_URL (and so bypass Kindi): not passed to the child.
CLAUDE_PROVIDER_SWITCHES = (
    "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS", "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
    "CLAUDE_CODE_USE_GATEWAY", "CLAUDE_CODE_USE_GATEWAY_AUTH", "CLAUDE_CODE_USE_MANTLE",
)


def claude_settings_env(server, out_limit):
    """the env block for Claude Code: the keys `kindi connect claude` writes to ~/.claude/settings.json, plus the
    session settings for Kindi"""
    env = {"ANTHROPIC_BASE_URL": server.url}
    if not server.needs_key:
        env["ANTHROPIC_AUTH_TOKEN"] = "kindi"   # placeholder: Claude Code sends no account credentials to Kindi
    for k in K.ClaudeCode.MODEL_VARS:
        env[k] = server.model
    env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(server.ctx)
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(out_limit)
    env.update(SESSION_ENV)
    return env


def _env_get(env, key):
    """the value of KEY in env; on Windows environment names are not case-sensitive (an empty exact entry does not
    hide a non-empty case variant)"""
    v = env.get(key)
    if v or os.name != "nt":
        return v
    u = key.upper()
    for k, val in env.items():
        if k.upper() == u and val:
            return val
    return v


def _drop_env(env, names):
    """remove NAMES from env; on Windows match the names case-insensitively"""
    names = set(names)
    for k in list(env):
        if k in names or (os.name == "nt" and k.upper() in names):
            env.pop(k, None)


def claude_env(server, out_limit, base_env=None, key_env=K.KEY_ENV, require_key=True):
    """the environment of the Claude Code child process: the session settings, the server's key when it has one (from
    key_env only), and no Anthropic API key or inherited auth token (they must not go to Kindi)"""
    if key_env.upper() == "ANTHROPIC_API_KEY":
        raise K.ConnectError("--key-env must not name ANTHROPIC_API_KEY: it is removed so no Anthropic API key goes to "
                             "Kindi")
    base = os.environ if base_env is None else base_env
    token = _env_get(base, key_env) if server.needs_key else None
    env = dict(base)
    _drop_env(env, ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") + CLAUDE_PROVIDER_SWITCHES)
    env.update(claude_settings_env(server, out_limit))
    if server.needs_key:
        if token:
            env["ANTHROPIC_AUTH_TOKEN"] = token
        elif require_key:
            raise K.ConnectError("the server needs an API key: set %s to the server's api_key before running kindi "
                                 "launch" % key_env)
    return env


# GitHub Copilot CLI is configured by its BYOK environment variables (copilot help providers-env): the OpenAI
# completions API of the server, the model and the limits, and offline mode (no GitHub auth, telemetry, update
# requests, web tools or GitHub MCP server; Kindi serves one request at a time). COPILOT_OFFLINE needs no GitHub token.
COPILOT_PROVIDER_PREFIX = "COPILOT_PROVIDER_"
COPILOT_PROVIDERS_CONFIG = "COPILOT_PROVIDERS_CONFIG"
COPILOT_NO_LEAN = ("--lean is not available for copilot: COPILOT_OFFLINE=true already disables GitHub and built-in "
                   "MCP servers")


def copilot_settings_env(server, out_limit):
    """the environment settings for GitHub Copilot CLI: the server as an OpenAI-compatible provider, the model and
    limits (the prompt budget leaves room for the reply inside the server's context) and offline mode"""
    return {
        "COPILOT_PROVIDER_BASE_URL": server.v1,
        "COPILOT_PROVIDER_TYPE": "openai",
        "COPILOT_PROVIDER_WIRE_API": "completions",
        "COPILOT_MODEL": server.model,
        # ctx - output: Kindi.generate refuses a prompt with len(T) + 1 >= ctx and clamps max_tokens to ctx - len(T) - 1
        "COPILOT_PROVIDER_MAX_PROMPT_TOKENS": str(max(1, server.ctx - out_limit)),
        "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS": str(out_limit),
        "COPILOT_OFFLINE": "true",              # also disables auto-update and telemetry; keeps a cached newer CLI
    }


def copilot_env(server, out_limit, base_env=None, key_env=K.KEY_ENV, require_key=True):
    """the environment of the GitHub Copilot CLI child process: the launch settings only, with no GitHub token and
    no inherited Copilot provider settings (a providers file or a foreign key/token would win over this launch), and
    the server's key when it has one (never written to a file)"""
    env = dict(os.environ if base_env is None else base_env)
    if key_env.upper() in GITHUB_TOKEN_VARS:
        raise K.ConnectError("--key-env must not name %s: GitHub tokens are removed from the Copilot CLI environment; "
                             "set another variable to the server's api_key" % key_env)
    token = _env_get(env, key_env) if server.needs_key else None
    # AUTO_UPDATE=false would make a WinGet install run its older bundled CLI
    _drop_env(env, GITHUB_TOKEN_VARS + (COPILOT_PROVIDERS_CONFIG, "COPILOT_AUTO_UPDATE"))
    for k in list(env):                     # a foreign provider key, bearer token or headers would win over this launch
        if k.startswith(COPILOT_PROVIDER_PREFIX) or (
                os.name == "nt" and k.upper().startswith(COPILOT_PROVIDER_PREFIX)):
            env.pop(k, None)
    env.update(copilot_settings_env(server, out_limit))
    if server.needs_key:
        if token:
            env["COPILOT_PROVIDER_API_KEY"] = token
        elif require_key:
            raise K.ConnectError("the server needs an API key: set %s to the server's api_key before running kindi "
                                 "launch" % key_env)
    return env


def copilot_home(env):
    """the Copilot home directory of the child process: $COPILOT_HOME, else ~/.copilot"""
    v = _env_get(env or {}, "COPILOT_HOME")
    return os.path.abspath(os.path.expanduser(v)) if v else os.path.join(K.home(), ".copilot")


def copilot_saved_providers(env):
    """the path of the user's providers.json when it defines providers or models, else None (never changed)"""
    path = os.path.join(copilot_home(env), "providers.json")
    try:
        cfg, _ = K.load_json(K.read_text(path)[0], path)
    except Exception:
        return None
    return path if isinstance(cfg, dict) and (cfg.get("providers") or cfg.get("models")) else None


def copilot_settings_notes(env, base_env=None):
    """notes when the Copilot home has settings that differ from this launch, or GitHub tokens were removed from
    the child environment; the files are never changed"""
    base = os.environ if base_env is None else base_env
    notes = []
    removed = [k for k in GITHUB_TOKEN_VARS if _env_get(base, k)]
    if removed:
        notes.append("removed %s from Copilot CLI's environment (BYOK needs no GitHub token)" % ", ".join(removed))
    home = copilot_home(env)
    path = os.path.join(home, "settings.json")
    try:
        cfg, _ = K.load_json(K.read_text(path)[0], path)
    except Exception:
        cfg = None
    if isinstance(cfg, dict) and cfg.get("model") and str(cfg["model"]) != str(env.get("COPILOT_MODEL")):
        notes.append("%s sets model %s; the launch passes COPILOT_MODEL=%s for this run"
                     % (path, cfg["model"], env.get("COPILOT_MODEL")))
    path = copilot_saved_providers(env)
    if path:
        notes.append("%s defines custom providers or models; the launch's environment provider is used for this run "
                     "(a temporary empty providers file is passed with COPILOT_PROVIDERS_CONFIG; Copilot CLI ignores "
                     "the saved models)" % path)
    return notes


def supports_flag(exe, flag, env=None):
    """True when this Claude Code accepts the option `flag`: an older Claude Code has no
    --exclude-dynamic-system-prompt-sections and stops on an unknown option. Reads `claude --help`; when the help
    cannot be read, the option is left out. `env` is the sanitized child environment, not the caller's."""
    try:
        r = subprocess.run([exe, "--help"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=30, env=env)
    except Exception:
        return False
    return flag in (r.stdout or "")


def _settings_values(ue, key):
    """every value of KEY in a settings env block (case-insensitive on Windows)"""
    if os.name == "nt":
        u = key.upper()
        return [v for k, v in ue.items() if k.upper() == u]
    return [ue[key]] if key in ue else []


def _settings_get(ue, key):
    """the value of KEY in a settings env block (the last case-insensitive match on Windows, as Claude Code applies it)"""
    vals = _settings_values(ue, key)
    return vals[-1] if vals else None


def _settings_has(ue, key):
    return bool(_settings_values(ue, key))


def _settings_sources(agent):
    """(path, env block, document, error) for the user settings and the .claude/settings.json and settings.local.json
    of the current directory (the files Claude Code reads; parent directories are not read); files that exist but
    cannot be parsed have error set"""
    paths = list(agent.paths()[:1])
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = None
    if cwd:
        paths += [os.path.join(cwd, ".claude", "settings.json"), os.path.join(cwd, ".claude", "settings.local.json")]
    seen, out = set(), []
    for p in paths:
        n = os.path.normcase(os.path.abspath(p))
        if n in seen:
            continue
        seen.add(n)
        if not os.path.exists(p):
            continue
        try:
            cfg, _ = K.load_json(K.read_text(p)[0], p)
        except Exception as e:
            out.append((p, {}, None, str(e)))
            continue
        ue = cfg.get("env") if isinstance(cfg, dict) else None
        out.append((p, ue if isinstance(ue, dict) else {}, cfg, None))
    return out


def _managed_settings_paths():
    """the machine-wide (managed) settings files Claude Code reads: CLAUDE_CODE_MANAGED_SETTINGS_PATH when set (a
    file, or a directory holding managed-settings.json), then the platform's default path"""
    paths = []
    env_path = os.environ.get("CLAUDE_CODE_MANAGED_SETTINGS_PATH")
    if env_path:
        p = os.path.abspath(os.path.expanduser(env_path))
        paths.append(os.path.join(p, "managed-settings.json") if os.path.isdir(p) else p)
    if os.name == "nt":
        prog = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files"
        paths.append(os.path.join(prog, "ClaudeCode", "managed-settings.json"))
        other = os.environ.get("ProgramFiles")
        if other and os.path.normcase(other) != os.path.normcase(prog):     # 32-bit Python on 64-bit Windows
            paths.append(os.path.join(other, "ClaudeCode", "managed-settings.json"))
        data = os.environ.get("ProgramData") or r"C:\ProgramData"
        paths.append(os.path.join(data, "ClaudeCode", "managed-settings.json"))   # legacy, older Claude Code
    elif sys.platform == "darwin":
        paths.append("/Library/Application Support/ClaudeCode/managed-settings.json")
    else:
        paths.append("/etc/claude-code/managed-settings.json")
    return paths


def _managed_settings_dropins(path):
    """(drop-in files, error) for the managed-settings.d/*.json files beside a managed settings file (sorted,
    dot-files skipped); a drop-in folder that exists but cannot be read is an error"""
    d = os.path.join(os.path.dirname(os.path.abspath(path)), "managed-settings.d")
    try:
        names = sorted(os.listdir(d))
    except (FileNotFoundError, NotADirectoryError):
        return [], None
    except OSError as e:
        return [], (d, str(e))
    files = [os.path.join(d, n) for n in names
             if n.endswith(".json") and not n.startswith(".") and os.path.isfile(os.path.join(d, n))]
    return files, None


def _managed_settings_sources():
    """(path, env block, document, error) for the managed settings files that exist, managed-settings.json and its
    managed-settings.d/*.json drop-ins; they outrank --settings"""
    seen, out = set(), []
    candidates = []
    for p in _managed_settings_paths():
        candidates.append(p)
        files, dropin_err = _managed_settings_dropins(p)
        candidates.extend(files)
        if dropin_err:
            d, msg = dropin_err
            n = os.path.normcase(os.path.abspath(d))
            if n not in seen:
                seen.add(n)
                out.append((d, {}, None, msg))
    for p in candidates:
        n = os.path.normcase(os.path.abspath(p))
        if n in seen:
            continue
        seen.add(n)
        if not os.path.exists(p):
            continue
        try:
            cfg, _ = K.load_json(K.read_text(p)[0], p)
        except Exception as e:
            out.append((p, {}, None, str(e)))
            continue
        ue = cfg.get("env") if isinstance(cfg, dict) else None
        out.append((p, ue if isinstance(ue, dict) else {}, cfg, None))
    return out


def settings_token_conflict(agent, needs_key, expected_token, key_env=K.KEY_ENV):
    """an error when a settings file sets ANTHROPIC_AUTH_TOKEN to a different value than the launch: for a server
    with a key the temporary --settings file carries no token, so Claude Code sends the settings token to Kindi
    instead of the environment key; a keyless launch puts the placeholder `kindi` in --settings, which outranks
    the user and project settings files, but not managed settings. With a key, the user and project settings files
    are checked too; managed settings are always checked."""
    conflicts, unreadable = [], []
    sources = list(_managed_settings_sources())
    if needs_key:
        sources = list(_settings_sources(agent)) + sources
    for path, ue, _, err in sources:
        if err:
            unreadable.append(path)
            continue
        values = _settings_values(ue, "ANTHROPIC_AUTH_TOKEN")
        if not values:
            continue
        if (expected_token is not None
                and all(isinstance(v, str) and v == expected_token for v in values)):
            continue
        conflicts.append(path)
    if conflicts:
        msg = ("%s sets env.ANTHROPIC_AUTH_TOKEN to a value other than the launch's %s; Claude Code would send it "
               "to Kindi instead. Remove it from %s before running kindi launch"
               % (", ".join(conflicts),
                  "server key (%s)" % key_env if needs_key else "placeholder (kindi)",
                  "the file" if len(conflicts) == 1 else "the files"))
        if unreadable:
            msg += " Could not read %s to check it." % ", ".join(unreadable)
        return msg
    if unreadable:
        return ("cannot read %s to check env.ANTHROPIC_AUTH_TOKEN for the launch's token; fix or remove the file or "
                "folder before running kindi launch" % ", ".join(unreadable))
    return None


def _norm_base_url(u):
    """a base URL for comparison: surrounding space, a trailing slash, scheme/host case and a default port do not
    matter; userinfo keeps its case; None for a non-string value or a URL that cannot be parsed"""
    if not isinstance(u, str):
        return None
    s = u.strip()
    try:
        parts = urllib.parse.urlsplit(s)
        port = parts.port
    except ValueError:
        return None
    if not parts.scheme or not parts.hostname:
        return s.rstrip("/") or None
    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    if ":" in host:
        host = "[%s]" % host
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        host = "%s:%d" % (host, port)
    info = ""
    if parts.username is not None:
        info = parts.username + (":" + parts.password if parts.password is not None else "") + "@"
    return "%s://%s%s%s%s%s" % (scheme, info, host, parts.path.rstrip("/"),
                                "?" + parts.query if parts.query else "",
                                "#" + parts.fragment if parts.fragment else "")


def managed_settings_conflict(server_url):
    """an error when a managed settings file sets ANTHROPIC_BASE_URL to a value other than the launch's server,
    or sets policyHelper or policyHelpers (whose output or static payload cannot be inspected): managed settings
    outrank --settings and the environment, so Claude Code would send its requests (and the launch's token or
    placeholder) elsewhere"""
    expected = _norm_base_url(server_url)
    conflicts, helpers, unreadable = [], [], []
    for path, ue, cfg, err in _managed_settings_sources():
        if err:
            unreadable.append(path)
            continue
        if isinstance(cfg, dict) and (cfg.get("policyHelper") or cfg.get("policyHelpers")):
            helpers.append(path)
            continue
        values = _settings_values(ue, "ANTHROPIC_BASE_URL")
        if not values:
            continue
        if all(_norm_base_url(v) is not None and _norm_base_url(v) == expected for v in values):
            continue
        conflicts.append(path)
    if helpers:
        msg = ("%s sets policyHelper or policyHelpers, whose managed settings output cannot be inspected (it could "
               "set ANTHROPIC_BASE_URL or ANTHROPIC_AUTH_TOKEN and send Claude Code elsewhere); remove it from %s "
               "before running kindi launch"
               % (", ".join(helpers), "the file" if len(helpers) == 1 else "the files"))
        if unreadable:
            msg += " Could not read %s to check it." % ", ".join(unreadable)
        return msg
    if conflicts:
        msg = ("%s sets env.ANTHROPIC_BASE_URL to a value other than the launch's server (%s); managed settings "
               "outrank --settings, so Claude Code would use that endpoint instead of Kindi. Remove it from %s "
               "before running kindi launch"
               % (", ".join(conflicts), server_url,
                  "the file" if len(conflicts) == 1 else "the files"))
        if unreadable:
            msg += " Could not read %s to check it." % ", ".join(unreadable)
        return msg
    if unreadable:
        return ("cannot read %s to check the managed settings for ANTHROPIC_BASE_URL and policyHelper/policyHelpers; "
                "fix or remove the file or folder before running kindi launch" % ", ".join(unreadable))
    return None


def user_settings_notes(agent, env):
    """notes when the agent's own settings files or the managed settings set keys of this launch too, send a key to
    Kindi, switch to another provider, or cannot be read"""
    notes = []
    for managed, sources in ((False, _settings_sources(agent)), (True, _managed_settings_sources())):
        for path, ue, cfg, err in sources:
            if err:
                notes.append("could not read %s to check its settings: %s" % (path, err))
                continue
            for k in sorted(ue, key=lambda s: s.lower() if os.name == "nt" else s):
                if not _settings_has(env, k):
                    continue
                have, want = ue[k], _settings_get(env, k)
                if (managed and k.upper() == "ANTHROPIC_BASE_URL" and _norm_base_url(have) is not None
                        and _norm_base_url(have) == _norm_base_url(want)):
                    continue
                if str(have) != str(want):
                    if managed:
                        notes.append("%s also sets env.%s; managed settings outrank --settings, so Claude Code uses "
                                     "that value" % (path, k))
                    else:
                        notes.append("%s also sets env.%s (the launch passes its own value with --settings)"
                                     % (path, k))
            if any(_settings_values(ue, "ANTHROPIC_API_KEY")):
                notes.append("%s sets env.ANTHROPIC_API_KEY; Claude Code sends it to Kindi too (remove it if you do "
                             "not want that)" % path)
            for k in CLAUDE_PROVIDER_SWITCHES:
                if any(_settings_values(ue, k)):
                    notes.append("%s sets env.%s; Claude Code uses that provider instead of Kindi (remove it if you "
                                 "want Kindi)" % (path, k))
            if isinstance(cfg, dict) and cfg.get("apiKeyHelper"):
                notes.append("%s sets apiKeyHelper; Claude Code sends its value to Kindi too" % path)
    return notes


def copilot_cmd(exe, agent_args=(), which=None):
    """the command that starts GitHub Copilot CLI with the agent arguments. On Windows an npm .cmd/.bat shim is run
    through Node and the npm loader (node_modules/@github/copilot/npm-loader.js), so cmd.exe does not interpret
    characters such as &, % or > in the arguments; any other executable is started directly"""
    args = list(agent_args or ())
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        d = os.path.dirname(os.path.abspath(exe))
        for loader in (os.path.join(d, "node_modules", "@github", "copilot", "npm-loader.js"),
                       os.path.join(os.path.dirname(d), "@github", "copilot", "npm-loader.js")):
            if os.path.isfile(loader):
                node = os.path.join(d, "node.exe")
                if not os.path.isfile(node):
                    node = (which or shutil.which)("node")
                if node:
                    return [node, loader] + args
    return [exe] + args


def launch_copilot(server, out_limit, key_env=K.KEY_ENV, agent_args=(), exe=None, dry_run=False, runner=None,
                   base_env=None, lean=False):
    """start GitHub Copilot CLI connected to server by its environment only; returns its exit code"""
    if lean:
        raise K.ConnectError(COPILOT_NO_LEAN)
    exe = exe or shutil.which("copilot")
    if not exe:
        if not dry_run:
            raise K.ConnectError("copilot (GitHub Copilot CLI) is not on PATH: install GitHub Copilot CLI first")
        exe = "copilot"
    env = copilot_env(server, out_limit, base_env, key_env, require_key=not dry_run)
    settings = copilot_settings_env(server, out_limit)
    saved_providers = copilot_saved_providers(env)
    cmd = copilot_cmd(exe, agent_args)
    shim = os.name == "nt" and exe.lower().endswith((".cmd", ".bat"))
    K.say("GitHub Copilot CLI -> %s (model %s, context %d, output %d)" % (server.v1 + "/chat/completions",
                                                                          server.model, server.ctx, out_limit))
    for n in copilot_settings_notes(env, base_env):
        K.say("note: " + n)
    if shim and cmd[0] == exe:
        raise K.ConnectError("%s is a .cmd shim and Node with the npm loader was not found (node on PATH or node.exe "
                             "beside the shim, and the @github/copilot npm-loader.js in the package's node_modules): "
                             "install the WinGet copilot.exe or reinstall Copilot CLI with npm" % exe)
    if dry_run:
        for k in sorted(settings):
            K.say("  %s=%s" % (k, settings[k]))
        if saved_providers:
            K.say("  COPILOT_PROVIDERS_CONFIG=<temporary empty providers file>")
        if server.needs_key:
            K.say("  COPILOT_PROVIDER_API_KEY=(from the environment)")
        K.say("  command: %s" % " ".join(cmd))
        K.say("dry run: nothing started, no file changed")
        return 0
    d = None
    try:
        try:
            if saved_providers:
                # an older Copilot CLI lets a saved providers.json win over the environment provider; an explicit
                # empty providers file (no key in it) makes the environment provider win on every version
                try:
                    d = tempfile.mkdtemp(prefix="kindi-launch-")
                    pc = os.path.join(d, "providers.json")
                    with open(pc, "w", encoding="utf-8") as f:
                        json.dump({"providers": [], "models": []}, f)
                except OSError as e:
                    raise K.ConnectError("could not create the temporary providers file: %s" % e)
                env[COPILOT_PROVIDERS_CONFIG] = pc
            if runner is not None:
                r = runner(cmd, env=env)
                return r.returncode if r is not None else 0
            return launch_agent(cmd, env)       # Ctrl+C reaches Copilot CLI while it runs
        except KeyboardInterrupt:
            return 130
        except OSError as e:
            raise K.ConnectError("could not start %s: %s" % (exe, e))
    finally:
        if d:
            try:
                shutil.rmtree(d)
            except OSError:
                K.say("note: could not remove the temporary providers file at %s" % d)


def launch_agent(cmd, env):
    """start the agent and wait for it; while it runs Ctrl+C (SIGINT) belongs to the agent, not to this launcher"""
    old = signal.getsignal(signal.SIGINT)
    # A caught handler during startup absorbs Ctrl+C in the parent; the child resets a caught handler to the default
    # on exec (SIG_IGN would be inherited), and after spawn SIGINT is ignored while the parent waits.
    signal.signal(signal.SIGINT, lambda sig, frame: None)
    try:
        child = subprocess.Popen(cmd, env=env)
    except OSError as e:
        signal.signal(signal.SIGINT, old)
        raise K.ConnectError("could not start %s: %s" % (cmd[0], e))
    except BaseException:
        signal.signal(signal.SIGINT, old)
        raise
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # set after the child starts: an ignored signal is inherited
    try:
        rc = child.wait()
        return 128 - rc if rc < 0 else rc          # POSIX: killed by signal N -> exit status 128 + N
    finally:
        signal.signal(signal.SIGINT, old)


def launch(agent_id, server, out_limit, key_env=K.KEY_ENV, agent_args=(), exe=None, dry_run=False, runner=None,
           base_env=None, lean=False, has_flag=None):
    """start the agent connected to server without changing its settings file; returns its exit code"""
    if (agent_id or "").lower() == "copilot":
        return launch_copilot(server, out_limit, key_env, agent_args, exe=exe, dry_run=dry_run, runner=runner,
                              base_env=base_env, lean=lean)
    try:
        agent = K.find_agent(agent_id)
    except K.ConnectError:
        raise K.ConnectError(supported_message())
    if agent.id not in LAUNCH_AGENTS:
        raise K.ConnectError(supported_message())
    agent_id = agent.id
    exe = exe or shutil.which("claude")
    if not exe:
        if not dry_run:
            raise K.ConnectError("claude (Claude Code) is not on PATH: install Claude Code first")
        exe = "claude"
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        if not dry_run:
            raise K.ConnectError("%s is a Windows .cmd shim: its arguments pass through cmd.exe, which interprets &, "
                                 "%% and >, and it may be a different Claude Code. Install the native Claude Code "
                                 "(claude.exe) or use WinGet/install script, then run kindi launch again" % exe)
    for arg in agent_args or ():
        if arg in ("--settings", "--managed-settings") or arg.startswith(("--settings=", "--managed-settings=")):
            raise K.ConnectError("kindi launch manages --settings for Claude Code: do not pass %s after --"
                                 % arg.split("=", 1)[0])
    env = claude_env(server, out_limit, base_env, key_env, require_key=not dry_run)
    settings = {"env": claude_settings_env(server, out_limit)}
    conflict = None
    if not dry_run or env.get("ANTHROPIC_AUTH_TOKEN") is not None:
        conflict = settings_token_conflict(agent, server.needs_key, env.get("ANTHROPIC_AUTH_TOKEN"), key_env)
    if not conflict:
        conflict = managed_settings_conflict(server.url)
    if conflict:
        raise K.ConnectError(conflict)
    if has_flag is None:
        # a dry run starts nothing, not even `claude --help`: the flag is shown as if this Claude Code has it
        has_flag = (lambda flag: True) if dry_run else (lambda flag: supports_flag(exe, flag, env))   # noqa: E731
    extra = [f for f in CLAUDE_ARGS if has_flag(f)]
    dropped = [f for f in CLAUDE_ARGS if f not in extra]
    if lean:
        extra += list(LEAN_ARGS)
    K.say("%s -> %s (model %s, context %d, output %d)" % (agent.title, agent.endpoint(server), server.model,
                                                         server.ctx, out_limit))
    for f in dropped:
        K.say("note: this Claude Code does not accept %s (an older version): the system prompt is sent as it is; "
              "update Claude Code so that Kindi's prompt cache can reuse it" % f)
    for n in user_settings_notes(agent, settings["env"]):
        K.say("note: " + n)
    if dry_run:
        for k in sorted(settings["env"]):
            K.say("  %s=%s" % (k, settings["env"][k]))
        if server.needs_key:
            K.say("  ANTHROPIC_AUTH_TOKEN=(from the environment)")
        K.say("  command: %s --settings <temporary settings file>%s%s"
              % (exe, "".join(" " + a for a in extra), "".join(" " + a for a in agent_args)))
        K.say("dry run: nothing started, no file changed")
        return 0
    d = None
    try:
        try:
            d = tempfile.mkdtemp(prefix="kindi-launch-")
            sp = os.path.join(d, "settings.json")
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
        except OSError as e:
            raise K.ConnectError("could not create the temporary settings file: %s" % e)
        cmd = [exe, "--settings", sp] + extra + list(agent_args or ())
        try:
            if runner is not None:
                r = runner(cmd, env=env)
                return r.returncode if r is not None else 0
            return launch_agent(cmd, env)
        except KeyboardInterrupt:
            return 130
        except OSError as e:
            raise K.ConnectError("could not start %s: %s" % (exe, e))
    finally:
        if d:
            shutil.rmtree(d, ignore_errors=True)


def supported_message():
    return ("kindi launch supports %s (Claude Code, GitHub Copilot CLI); the other agents keep their settings in "
            "files: use 'kindi connect AGENT' for them" % " and ".join(LAUNCH_AGENTS))


def resolve_server(a, cfg, probe=None):
    """the Kindi server for the options a: --url, or the configured host and port, then the installer's servers"""
    cfg = cfg or {}
    urls = [K.base_url(a.url)] if a.url else K.default_urls(cfg.get("host", "127.0.0.1"), cfg.get("port", 8093))
    probe = probe or K.probe
    server, errs = None, []
    for u in urls:
        try:
            server = probe(u, a.key_env, model=a.model)
            break
        except K.ConnectError as e:
            errs.append(str(e))
    if server is None:
        raise K.ConnectError("%s. Start the server (kindi serve), or give its address with --url" % "; ".join(errs))
    if a.model:
        server.model = a.model
    elif len(server.models) > 1:
        K.say("note: the server lists %s; using %s (choose another with --model)" % (", ".join(server.models),
                                                                                   server.model))
    if a.ctx:
        server.ctx = a.ctx
    return server


def main(argv=None, cfg=None, runner=None, probe=None, which=None, has_flag=None):
    p = argparse.ArgumentParser(prog="kindi launch", description="start a coding agent connected to the running Kindi "
                                "server without changing its settings file: %s" % ", ".join(LAUNCH_AGENTS))
    p.add_argument("agent", help="the agent to start (%s); arguments after -- go to the agent"
                   % ", ".join(LAUNCH_AGENTS))
    p.add_argument("--url", help="the Kindi server (default: the configured host and port, then the installer's "
                                 "servers)")
    p.add_argument("--model", help="the model id for the session (default: the first one the server lists)")
    p.add_argument("--ctx", type=int, help="the context for the session (default: the server's own)")
    p.add_argument("--output", type=int, help="the output limit for the session (default: a third of the context, at "
                   "most %d)" % K.OUTPUT_MAX)
    p.add_argument("--key-env", default=K.KEY_ENV, help="the environment variable that holds the server's key "
                   "(default %s; Claude Code receives it as ANTHROPIC_AUTH_TOKEN; pass --key-env "
                   "ANTHROPIC_AUTH_TOKEN to use that variable; Copilot CLI receives it as "
                   "COPILOT_PROVIDER_API_KEY)" % K.KEY_ENV)
    p.add_argument("--lean", action="store_true", help="smaller prompt: no MCP servers (--strict-mcp-config "
                   "--mcp-config {}); claude only")
    p.add_argument("--dry-run", action="store_true", help="show the server, the limits and the command; start nothing")
    argv = list(sys.argv[1:] if argv is None else argv)
    agent_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, agent_args = argv[:i], argv[i + 1:]
    a = p.parse_args(argv)
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a.key_env):
        p.error("--key-env must be an environment variable name")
    try:
        agent_id = a.agent.lower()
        if agent_id == "copilot":
            if a.key_env.upper() in GITHUB_TOKEN_VARS:
                raise K.ConnectError("--key-env must not name %s: GitHub tokens are removed from the Copilot CLI "
                                     "environment; set another variable to the server's api_key" % a.key_env)
            if a.lean:
                raise K.ConnectError(COPILOT_NO_LEAN)
        else:
            try:
                agent = K.find_agent(agent_id)
            except K.ConnectError:
                raise K.ConnectError(supported_message())
            if agent.id not in LAUNCH_AGENTS:
                raise K.ConnectError(supported_message())
            agent_id = agent.id
            if a.key_env.upper() == "ANTHROPIC_API_KEY":
                raise K.ConnectError("--key-env must not name ANTHROPIC_API_KEY: it is removed so no Anthropic API key "
                                     "goes to Kindi")
        if a.ctx is not None and a.ctx < 2:
            raise K.ConnectError("--ctx must be at least 2 tokens")
        if a.output is not None and a.output < 1:
            raise K.ConnectError("--output must be at least 1 token")
        server = resolve_server(a, cfg, probe)
        exe_name, title = ("copilot", "GitHub Copilot CLI") if agent_id == "copilot" else ("claude", "Claude Code")
        exe = (which or shutil.which)(exe_name)
        if not exe:
            if not a.dry_run:
                raise K.ConnectError("%s (%s) is not on PATH: install %s first" % (exe_name, title, title))
            exe = exe_name
        return launch(agent_id, server, K.output_limit(server.ctx, a.output), a.key_env, agent_args, exe=exe,
                      dry_run=a.dry_run, runner=runner, lean=a.lean, has_flag=has_flag)
    except K.ConnectError as e:
        sys.stderr.write("kindi launch: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
