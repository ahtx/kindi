# SPDX-License-Identifier: AGPL-3.0-only
"""kindi connect AGENT: point a coding agent at a running Kindi server.

  kindi connect                      the agents found on this computer, and whether each one uses Kindi
  kindi connect AGENT                write the agent's settings for the server (base URL, model, context, output)
  kindi connect AGENT --dry-run      show the change without writing it
  kindi connect --undo AGENT         put back the file as it was before the last connect

Agents: opencode, claude (Claude Code), codex (Codex CLI), pi, hermes (Hermes Agent), openclaw. Each one has its own
config file in its documented place. The command reads the model id and the context size from the server
(GET /health and /v1/models), changes only the keys that point the agent at Kindi, keeps every other setting, saves a
timestamped copy of the old file next to it, and prints the difference. It never writes an API key: when the server
needs a key, the agent reads it from an environment variable, and the command names it.

It runs on the computer where the agent runs (beside a container too: the module needs only the Python standard
library, Python 3.6 or later).
"""
import argparse
import collections
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time

try:
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError, URLError
except ImportError:  # pragma: no cover - Python 2 is not supported
    raise

PROVIDER = "kindi"              # the provider id Kindi adds to each agent
KEY_ENV = "KINDI_API_KEY"       # the variable that holds the server's key (the same name `kindi serve` reads)
OUTPUT_MAX = 8192               # the output limit written for each agent, at most a third of the context
BACKUP = ".kindi-"              # backups: FILE.kindi-YYYYmmdd-HHMMSS.bak (FILE.kindi-....none: there was no file)


class ConnectError(Exception):
    pass


def say(msg=""):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


# ------------------------------------------------------------------------------------------------------- the server

class Server(object):
    def __init__(self, url, model, ctx, needs_key=False, models=None, version=None):
        self.url, self.model, self.ctx, self.needs_key = url, model, int(ctx), needs_key
        self.models, self.version = list(models or [model]), version

    @property
    def v1(self):
        return self.url + "/v1"


def _get(url, key=None, timeout=5.0):
    """(status, parsed JSON or None) for GET URL; status 0 when nothing answers"""
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        r = urlopen(Request(url, headers=headers), timeout=timeout)
        status, body = r.getcode(), r.read()
    except HTTPError as e:
        status, body = e.code, e.read()
    except (URLError, OSError, ValueError):
        return 0, None
    try:
        return status, json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return status, None


def base_url(url):
    """http://host:port for URL (a trailing /v1 or / is dropped; http:// is added when there is no scheme)"""
    url = url.strip().rstrip("/")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def default_urls(cfg_host="127.0.0.1", cfg_port=8093):
    """the addresses tried without --url: the configured port, then the ports of the installer's servers"""
    host = cfg_host if cfg_host not in ("", "0.0.0.0", "::", "[::]") else "127.0.0.1"
    out = ["http://%s:%s" % (host, cfg_port)]
    rec = os.path.join(os.path.expanduser(os.environ.get("KINDI_HOME") or "~/.kindi"), "install.json")
    try:
        with open(rec) as f:
            for s in json.load(f).get("servers") or []:
                u = "http://127.0.0.1:%d" % int(s["port"])
                if u not in out:
                    out.append(u)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return out


def probe(url, key_env=KEY_ENV, timeout=5.0, model=None):
    """the Server at URL: its model id and context from /health and /v1/models, and whether it needs a key"""
    url = base_url(url)
    from concurrent.futures import ThreadPoolExecutor
    # Both calls are public. Only retry the model list with credentials after a challenge.
    with ThreadPoolExecutor(max_workers=1) as pool:
        check = pool.submit(_get, url + "/health", timeout=timeout)
        ms, models = _get(url + "/v1/models", timeout=timeout)
        needs_key = ms in (401, 403)
        if needs_key and os.environ.get(key_env):
            ms, models = _get(url + "/v1/models", key=os.environ[key_env], timeout=timeout)
        hs, health = check.result()
    if hs == 0 and ms == 0:
        raise ConnectError("no server answers at %s" % url)
    ids, contexts = [], {}
    if ms == 200 and isinstance(models, dict):
        for m in models.get("data") or []:
            if isinstance(m, dict) and m.get("id"):
                ids.append(str(m["id"]))
                meta = m.get("meta")
                contexts[ids[-1]] = (m.get("context_length") or m.get("max_model_len") or
                                     (meta.get("n_ctx") if isinstance(meta, dict) else None))
    h = health if isinstance(health, dict) else {}
    if not ids and h.get("model"):
        ids = [str(h["model"])]
    selected = model or (ids[0] if ids else None)
    ctx = contexts.get(selected)
    if h.get("ctx") and (not ctx or h.get("model") == selected or (not h.get("model") and len(ids) == 1)):
        ctx = h["ctx"]
    if not ctx and model and model not in contexts and ids:
        ctx = contexts.get(ids[0])  # explicit alias on a server without /health
    if not ids or not ctx:
        raise ConnectError("%s answers, but not as a Kindi server (no model or context in /health and /v1/models)"
                           % url)
    try:
        if int(ctx) < 1:
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ConnectError("invalid context size for %s at %s" % (selected, url))
    return Server(url, selected, int(ctx), needs_key=needs_key, models=ids, version=h.get("kindi"))


def output_limit(ctx, wanted=None):
    """the output limit for a context of CTX tokens: at most a third of it and OUTPUT_MAX, in steps of 256"""
    if wanted:
        if wanted >= ctx:
            raise ConnectError("--output %d does not fit the context of %d tokens" % (wanted, ctx))
        return int(wanted)
    n = min(OUTPUT_MAX, ctx // 3)
    return max(256, n - n % 256) if n >= 256 else max(1, n)


# --------------------------------------------------------------------------------------------- text and file safety

def _newline(text):
    return "\r\n" if "\r\n" in text else "\n"


def read_text(path):
    """(text with \\n line ends, newline, had_bom) or (None, \\n, False) when the file does not exist"""
    if not os.path.exists(path):
        return None, "\n", False
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    return text.replace("\r\n", "\n"), _newline(text), bom


def write_text(path, text, newline="\n", bom=False):
    """write TEXT (\\n line ends) to PATH through a temporary file; a link is followed, the file's mode is kept"""
    real = os.path.realpath(path)
    d = os.path.dirname(real)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    tmp = "%s.kindi-tmp-%d" % (real, os.getpid())
    data = text.replace("\n", newline).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + data)
    if os.path.exists(real):
        try:
            shutil.copymode(real, tmp)
        except OSError:
            pass
    os.replace(tmp, real)


def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def backups(path):
    """this file's backups, the newest last"""
    d, base = os.path.split(os.path.abspath(path))
    try:
        names = os.listdir(d)
    except OSError:
        return []
    pat = re.compile(r"^%s%s(\d{8}-\d{6})(?:-\d+)?\.(bak|none)$" % (re.escape(base), re.escape(BACKUP)))
    return sorted((os.path.join(d, n) for n in names if pat.match(n)), key=lambda p: (pat.match(
        os.path.basename(p)).group(1), p))


def make_backup(path):
    """copy PATH to PATH.kindi-STAMP.bak (or an empty PATH.kindi-STAMP.none when PATH does not exist)"""
    stamp, n = _stamp(), 0
    while True:
        suffix = stamp if n == 0 else "%s-%d" % (stamp, n)
        kind = "bak" if os.path.exists(path) else "none"
        out = "%s%s%s.%s" % (path, BACKUP, suffix, kind)
        if not os.path.exists(out):
            break
        n += 1
    if kind == "bak":
        shutil.copy2(path, out)
    else:
        d = os.path.dirname(os.path.abspath(out))
        if not os.path.isdir(d):
            os.makedirs(d)
        open(out, "w").close()
    return out


SETTING = re.compile(r"""^[-+ ]\s*["']?([\w.-]+)["']?\s*[:=]\s*(.+)$""")
SECRET_KEY = re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|authorization|credentials?)$")


def mask(line):
    """a diff line with the value of a key-like setting hidden (references to an environment variable stay)"""
    m = SETTING.match(line)
    if not m or line.startswith(("+++", "---")) or not SECRET_KEY.search(m.group(1)):
        return line
    v = m.group(2).strip().rstrip(",").strip("\"'")
    if not v or re.match(r"^(\$\{?[A-Z_][A-Z0-9_]*\}?|\{env:[A-Za-z_][A-Za-z0-9_]*\}|none|kindi)$", v):
        return line
    return line[:m.start(2)] + "<hidden>"


def diff(path, old, new):
    lines = difflib.unified_diff((old or "").splitlines(), new.splitlines(), fromfile=path + " (before)",
                                 tofile=path + " (after)", lineterm="", n=2)
    return [mask(l) for l in lines]


# ----------------------------------------------------------------------------------------------------- JSON / JSON5

def _relaxed_json(text):
    """JSONC and JSON5 (comments, trailing commas, unquoted keys, single quotes) as plain JSON text"""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j, buf = i + 1, []
            while j < n and text[j] != c:
                if text[j] == "\\" and j + 1 < n:
                    if c == "'" and text[j + 1] == "'":
                        buf.append("'")
                    else:
                        buf.append(text[j:j + 2])
                    j += 2
                    continue
                buf.append('\\"' if text[j] == '"' else text[j])
                j += 1
            out.append('"' + "".join(buf) + '"')
            i = j + 1
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            e = text.find("*/", i + 2)
            i = n if e < 0 else e + 2
        elif c == ",":
            j = i + 1
            while j < n:
                if text[j].isspace():
                    j += 1
                elif text.startswith("//", j):
                    while j < n and text[j] != "\n":
                        j += 1
                elif text.startswith("/*", j):
                    e = text.find("*/", j + 2)
                    j = n if e < 0 else e + 2
                else:
                    break
            if j < n and text[j] in "]}":
                i += 1                      # a trailing comma
            else:
                out.append(c)
                i += 1
        elif c.isalpha() or c in "_$":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            word = text[i:j]
            k = j
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == ":" and word not in ("true", "false", "null"):
                out.append(json.dumps(word))          # an unquoted key
            else:
                out.append(word)
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def load_json(text, path):
    """(object, lossy): lossy when the file had comments or JSON5 syntax that plain JSON output drops"""
    if text is None or not text.strip():
        return collections.OrderedDict(), False
    try:
        obj, lossy = json.loads(text, object_pairs_hook=collections.OrderedDict), False
    except ValueError:
        try:
            obj, lossy = json.loads(_relaxed_json(text), object_pairs_hook=collections.OrderedDict), True
        except ValueError as e:
            raise ConnectError("%s is not valid JSON (%s); fix it or move it away, then run kindi connect again"
                               % (path, e))
    if not isinstance(obj, dict):
        raise ConnectError("%s does not hold a JSON object" % path)
    return obj, lossy


def _indent(text):
    for line in (text or "").splitlines():
        m = re.match(r"^(\s+)\S", line)
        if m:
            return "\t" if m.group(1).startswith("\t") else len(m.group(1))
    return 2


def dump_json(obj, old_text):
    return json.dumps(obj, indent=_indent(old_text), ensure_ascii=False) + "\n"


def _child(d, key):
    """d[key] as a dict, created when absent; a non-object value there is an error"""
    v = d.get(key)
    if v is None:
        v = d[key] = collections.OrderedDict()
    if not isinstance(v, dict):
        raise ConnectError("the %r setting is not an object; fix it by hand" % key)
    return v


# ---------------------------------------------------------------------------------------------------------- TOML

def _toml_statements(lines):
    """[(first, last, kind, name)]: kind 'table' (name = the header), 'key' (name = the dotted key) or 'other'"""
    out, i, n = [], 0, len(lines)
    while i < n:
        first, line = i, lines[i]
        s = line.strip()
        if not s or s.startswith("#"):
            out.append((i, i, "other", None))
            i += 1
            continue
        m = re.match(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$", line)
        if m:
            out.append((i, i, "table", _toml_name(m.group(1))))
            i += 1
            continue
        m = re.match(r"""^\s*((?:[A-Za-z0-9_-]+|"[^"]*"|'[^']*')(?:\s*\.\s*(?:[A-Za-z0-9_-]+|"[^"]*"|'[^']*'))*)\s*=""",
                     line)
        name = _toml_name(m.group(1)) if m else None
        # the value can go on over lines: a multi-line string or an array / inline table
        ml, depth = None, 0
        while True:
            ml, depth = _toml_scan(lines[i][m.end() if (m and i == first) else 0:], ml, depth)
            if ml is None and depth <= 0 or i + 1 >= n:
                break
            i += 1
        out.append((first, i, "key" if m else "other", name))
        i += 1
    return out


def _toml_name(s):
    parts = re.findall(r"""[A-Za-z0-9_-]+|"[^"]*"|'[^']*'""", s)
    return ".".join(p[1:-1] if p[:1] in "\"'" else p for p in parts)


def _toml_scan(s, ml, depth):
    """the multi-line string and bracket state after S"""
    i, n = 0, len(s)
    while i < n:
        if ml:
            e = s.find(ml, i)
            if e < 0:
                return ml, depth
            i, ml = e + 3, None
            continue
        c = s[i]
        if s.startswith('"""', i) or s.startswith("'''", i):
            ml, i = s[i:i + 3], i + 3
        elif c == '"':
            i += 1
            while i < n and s[i] != '"':
                i += 2 if s[i] == "\\" else 1
            i += 1
        elif c == "'":
            e = s.find("'", i + 1)
            i = n if e < 0 else e + 1
        elif c == "#":
            break
        else:
            if c in "[{":
                depth += 1
            elif c in "]}":
                depth -= 1
            i += 1
    return ml, depth


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    return json.dumps(str(v), ensure_ascii=False)


class Toml(object):
    """a TOML file edited in place: only the keys it is told to set or remove change, comments and order stay"""

    def __init__(self, text):
        self.lines = (text or "").split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()

    def text(self):
        return "\n".join(self.lines) + "\n" if self.lines else ""

    def _sections(self):
        """[(table name or None, [statements])]"""
        secs, cur = [(None, [])], None
        for st in _toml_statements(self.lines):
            if st[2] == "table":
                cur = st[3]
                secs.append((cur, [st]))
            else:
                secs[-1][1].append(st)
        return secs

    def get(self, table, key):
        for name, sts in self._sections():
            if name == table:
                for a, b, kind, k in sts:
                    if kind == "key" and k == key:
                        v = "\n".join(self.lines[a:b + 1]).split("=", 1)[1].strip()
                        v = re.sub(r"\s+#.*$", "", v) if not v.startswith(('"', "'")) else v
                        try:
                            return json.loads(v)
                        except ValueError:
                            m = re.match(r"""^(["'])(.*?)\1""", v)
                            return m.group(2) if m else v
        return None

    def has_table(self, table):
        return any(name == table for name, _ in self._sections())

    def conflicts(self, table):
        """the table also given another way (a dotted key or an inline table) than a [table] header"""
        for name, sts in self._sections():
            if name is not None and (name == table or name.startswith(table + ".")):
                continue                                    # keys under the [table] header itself
            for a, b, kind, k in sts:
                if kind != "key":
                    continue
                full = k if name is None else name + "." + k
                if full == table or full.startswith(table + "."):
                    return a + 1
        return None

    def set(self, table, key, value):
        line = "%s = %s" % (key, toml_value(value))
        secs = self._sections()
        for name, sts in secs:
            if name != table:
                continue
            for a, b, kind, k in sts:
                if kind == "key" and k == key:
                    self.lines[a:b + 1] = [line]
                    return
            keys = [st for st in sts if st[2] in ("key", "table")]
            at = keys[-1][1] + 1 if keys else 0
            self.lines.insert(at, line)
            return
        if self.lines and self.lines[-1].strip():
            self.lines.append("")
        self.lines += ["[%s]" % table, line]

    def remove(self, table, key):
        for name, sts in self._sections():
            if name == table:
                for a, b, kind, k in sts:
                    if kind == "key" and k == key:
                        del self.lines[a:b + 1]
                        return True
        return False

    def remove_table(self, table):
        """drop [table] and its sub-tables ([table.x]) with their keys; the blank line before goes too"""
        changed = True
        while changed:
            changed = False
            for name, sts in self._sections():
                if name is not None and (name == table or name.startswith(table + ".")):
                    a, b = sts[0][0], sts[-1][1]
                    while b > a and not self.lines[b].strip():
                        b -= 1
                    if a > 0 and not self.lines[a - 1].strip():
                        a -= 1
                    del self.lines[a:b + 1]
                    changed = True
                    break

    def add_table(self, table, items):
        while self.lines and not self.lines[-1].strip():
            self.lines.pop()
        if self.lines:
            self.lines.append("")
        self.lines.append("[%s]" % table)
        for k, v in items:
            self.lines.append("%s = %s" % (k, toml_value(v)))


# ---------------------------------------------------------------------------------------------------------- YAML

def yaml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    return json.dumps(str(v), ensure_ascii=False)       # a YAML double-quoted scalar


class YamlBlock(object):
    """one top-level mapping of a YAML file (model: in Hermes's config.yaml), edited by its direct keys only"""

    def __init__(self, text, name):
        self.name = name
        self.lines = (text or "").split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()

    def text(self):
        return "\n".join(self.lines) + "\n" if self.lines else ""

    def _head(self):
        pat = re.compile(r"^%s\s*:(.*)$" % re.escape(self.name))
        for i, l in enumerate(self.lines):
            m = pat.match(l)
            if m:
                return i, re.sub(r"\s+#.*$", "", m.group(1)).strip()
        return None, None

    def _block(self):
        """(head line, end line exclusive, child indent, [(key, first, last)])"""
        h, rest = self._head()
        if h is None:
            return None
        if rest and not rest.startswith(("&", "!")):
            if rest.startswith(("{", "[", "|", ">")):
                raise ConnectError("the %s: setting is written in flow style; change it to a block by hand" % self.name)
            return h, h + 1, 2, []                           # a plain value (model: NAME): replaced by a block
        end, indent, kids = h + 1, None, []
        while end < len(self.lines):
            l = self.lines[end]
            if l.strip() and not l[:1].isspace():
                break
            end += 1
        while end > h + 1 and not self.lines[end - 1].strip():
            end -= 1
        for i in range(h + 1, end):
            l = self.lines[i]
            if not l.strip() or l.lstrip().startswith("#"):
                continue
            ind = len(l) - len(l.lstrip(" "))
            if indent is None:
                indent = ind
            if ind == indent:
                m = re.match(r"^\s*([A-Za-z0-9_.-]+|\"[^\"]*\"|'[^']*')\s*:", l)
                kids.append([m.group(1).strip("\"'") if m else None, i, i])
            elif kids:
                kids[-1][2] = i
        return h, end, indent or 2, kids

    def get(self, key):
        b = self._block()
        if not b:
            return None
        for k, a, z in b[3]:
            if k == key:
                v = re.sub(r"\s+#.*$", "", self.lines[a].split(":", 1)[1]).strip()
                try:
                    return json.loads(v)
                except ValueError:
                    return v.strip("'") if v[:1] == "'" else v
        return None

    def update(self, values, remove=()):
        """set VALUES (an ordered list of (key, value)) and remove the keys in REMOVE, in this block only"""
        b = self._block()
        if b is None:
            while self.lines and not self.lines[-1].strip():
                self.lines.pop()
            if self.lines:
                self.lines.append("")
            self.lines.append("%s:" % self.name)
            b = self._block()
        h, end, ind, kids = b
        if not kids and self.lines[h].split(":", 1)[1].strip() and not self.lines[h].split(":", 1)[1].strip(
                ).startswith("#"):
            self.lines[h] = "%s:" % self.name                # model: NAME -> model: followed by its keys
        pad = " " * ind
        for k, a, z in sorted(kids, key=lambda t: -t[1]):
            if k in remove:
                del self.lines[a:z + 1]
        b = self._block()
        h, end, ind, kids = b
        have = {k: (a, z) for k, a, z in kids}
        add = []
        for k, v in values:
            line = "%s%s: %s" % (pad, k, yaml_value(v))
            if k in have:
                a, z = have[k]
                self.lines[a:z + 1] = [line]
                b = self._block()
                have = {kk: (aa, zz) for kk, aa, zz in b[3]}
            else:
                add.append(line)
        if add:
            b = self._block()
            at = b[3][-1][2] + 1 if b[3] else b[0] + 1
            self.lines[at:at] = add


# -------------------------------------------------------------------------------------------------------- agents

def home():
    return os.path.normpath(os.path.expanduser("~"))


def _env_dir(var, default):
    v = os.environ.get(var)
    return os.path.abspath(os.path.expanduser(v)) if v else default


def _which(names):
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


class Plan(object):
    """what connect writes for one agent: {path: new text}, notes to print, and the variable the key comes from"""

    def __init__(self):
        self.files = collections.OrderedDict()
        self.notes = []
        self.lossy = []


class Agent(object):
    id = title = None
    bins = ()
    aliases = ()

    def paths(self):
        raise NotImplementedError

    def endpoint(self, server):
        return server.v1 + "/chat/completions"

    def installed(self):
        return _which(self.bins) or next((p for p in self.paths() if os.path.exists(p)), None)

    def plan(self, server, out_limit, key_env, texts):
        raise NotImplementedError

    def state(self, texts):
        """(connected URL or None, model or None)"""
        raise NotImplementedError


def _key_ref(server, key_env, fmt):
    return fmt % key_env if server.needs_key else None


class OpenCode(Agent):
    """OpenCode (opencode.ai/docs/config, /docs/providers): the global config ~/.config/opencode/opencode.json (or
    .jsonc). The provider is "kindi", the model "kindi/MODEL" with limit.context and limit.output. OpenCode 2 writes
    custom providers under "providers" ("package", "settings.baseURL"); OpenCode 1 under "provider" ("npm",
    "options.baseURL"). The form follows the file, else the installed version."""
    id, title, bins = "opencode", "OpenCode", ("opencode",)

    def paths(self):
        d = os.path.join(_env_dir("XDG_CONFIG_HOME", os.path.join(home(), ".config")), "opencode")
        for n in ("opencode.jsonc", "opencode.json"):
            if os.path.exists(os.path.join(d, n)):
                return [os.path.join(d, n)]
        return [os.path.join(d, "opencode.json")]

    def version(self):
        exe = _which(self.bins)
        if not exe:
            return None
        try:
            p = subprocess.Popen([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 stdin=subprocess.DEVNULL)
            out, _ = p.communicate(timeout=15)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        m = re.search(rb"(\d+)\.(\d+)", out or b"")
        return (int(m.group(1)), int(m.group(2))) if m else None

    def form(self, cfg):
        if "providers" in cfg:
            return 2
        if "provider" in cfg:
            return 1
        v = self.version()
        return 1 if v and v[0] < 2 else 2

    def plan(self, server, out_limit, key_env, texts):
        p, path = Plan(), self.paths()[0]
        cfg, lossy = load_json(texts[path], path)
        if lossy:
            p.lossy.append(path)
        cfg.setdefault("$schema", "https://opencode.ai/config.json")
        key = _key_ref(server, key_env, "{env:%s}")
        model = collections.OrderedDict([("name", "%s (Kindi)" % server.model),
                                         ("limit", collections.OrderedDict([("context", server.ctx),
                                                                            ("output", out_limit)]))])
        form = self.form(cfg)
        if form == 2:
            prov = collections.OrderedDict([("name", "Kindi"), ("package", "@opencode/ai/providers/openai-compatible")])
            settings = collections.OrderedDict([("baseURL", server.v1)])
            if key:
                settings["apiKey"] = key
            prov["settings"] = settings
            prov["models"] = collections.OrderedDict([(server.model, model)])
            _child(cfg, "providers")[PROVIDER] = prov
        else:
            opts = collections.OrderedDict([("baseURL", server.v1)])
            if key:
                opts["apiKey"] = key
            prov = collections.OrderedDict([("npm", "@ai-sdk/openai-compatible"), ("name", "Kindi"),
                                            ("options", opts),
                                            ("models", collections.OrderedDict([(server.model, model)]))])
            _child(cfg, "provider")[PROVIDER] = prov
        cfg["model"] = "%s/%s" % (PROVIDER, server.model)
        p.files[path] = dump_json(cfg, texts[path])
        p.notes.append("OpenCode %s form (\"%s\")" % (form, "providers" if form == 2 else "provider"))
        return p

    def state(self, texts):
        path = self.paths()[0]
        try:
            cfg, _ = load_json(texts[path], path)
        except ConnectError:
            return None, None
        prov = (cfg.get("providers") or {}).get(PROVIDER) or (cfg.get("provider") or {}).get(PROVIDER) or {}
        url = (prov.get("settings") or {}).get("baseURL") or (prov.get("options") or {}).get("baseURL")
        model = cfg.get("model") or ""
        return (url, model.split("/", 1)[1]) if url and model.startswith(PROVIDER + "/") else (None, None)


class ClaudeCode(Agent):
    """Claude Code (code.claude.com/docs: settings, llm-gateway, env-vars, model-config): the "env" block of the user
    settings file ~/.claude/settings.json ($CLAUDE_CONFIG_DIR/settings.json). Kindi serves the Anthropic Messages API
    at /v1/messages, so ANTHROPIC_BASE_URL is the server's root. Every model alias and the subagent model resolve to
    the served model; CLAUDE_CODE_MAX_CONTEXT_TOKENS and CLAUDE_CODE_MAX_OUTPUT_TOKENS give the limits. A settings
    value wins over the shell, so with a server key the file holds no ANTHROPIC_AUTH_TOKEN at all: Claude Code takes
    it from the environment. Without one it holds the placeholder "kindi", so Claude Code does not send the
    account's own credentials to the server."""
    id, title, bins, aliases = "claude", "Claude Code", ("claude",), ("claude-code", "claudecode")
    MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                  "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL")

    def paths(self):
        return [os.path.join(_env_dir("CLAUDE_CONFIG_DIR", os.path.join(home(), ".claude")), "settings.json")]

    def endpoint(self, server):
        return server.url + "/v1/messages"

    def plan(self, server, out_limit, key_env, texts):
        p, path = Plan(), self.paths()[0]
        cfg, lossy = load_json(texts[path], path)
        if lossy:
            p.lossy.append(path)
        env = _child(cfg, "env")
        env["ANTHROPIC_BASE_URL"] = server.url
        if server.needs_key:
            if env.pop("ANTHROPIC_AUTH_TOKEN", None) is not None:
                p.notes.append("removed ANTHROPIC_AUTH_TOKEN from the env block: a settings value would win over the "
                               "key in your environment")
        else:
            env["ANTHROPIC_AUTH_TOKEN"] = "kindi"
        for k in self.MODEL_VARS:
            env[k] = server.model
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(server.ctx)
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(out_limit)
        for k in ("ANTHROPIC_API_KEY",):
            if k in env:
                p.notes.append("the env block also sets %s; Claude Code sends it to Kindi too (remove it if you do not "
                               "want that)" % k)
        if cfg.get("apiKeyHelper"):
            p.notes.append("apiKeyHelper is set; Claude Code sends its value to Kindi too")
        p.files[path] = dump_json(cfg, texts[path])
        return p

    def state(self, texts):
        path = self.paths()[0]
        try:
            cfg, _ = load_json(texts[path], path)
        except ConnectError:
            return None, None
        env = cfg.get("env") or {}
        if env.get("ANTHROPIC_BASE_URL") and env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS") and env.get("ANTHROPIC_MODEL"):
            return env["ANTHROPIC_BASE_URL"], env["ANTHROPIC_MODEL"]
        return None, None


class Codex(Agent):
    """Codex CLI (learn.chatgpt.com/docs/config-file, config-reference and config-advanced): ~/.codex/config.toml
    ($CODEX_HOME). A [model_providers.kindi] table on the Responses API (the only wire_api), with model,
    model_provider and model_context_window at the top. web_search = "disabled" and [agents] enabled = false
    take out the hosted web search tool and the namespaced sub-agent tools, which a local model cannot serve. Codex
    has no documented output limit setting."""
    id, title, bins = "codex", "Codex CLI", ("codex",)
    TABLE = "model_providers." + PROVIDER

    def paths(self):
        return [os.path.join(_env_dir("CODEX_HOME", os.path.join(home(), ".codex")), "config.toml")]

    def endpoint(self, server):
        return server.v1 + "/responses"

    def plan(self, server, out_limit, key_env, texts):
        p, path = Plan(), self.paths()[0]
        t = Toml(texts[path])
        bad = t.conflicts(self.TABLE)
        if bad:
            raise ConnectError("%s line %d sets %s without a [%s] header; edit it by hand" % (path, bad, self.TABLE,
                                                                                            self.TABLE))
        for k, v in (("model", server.model), ("model_provider", PROVIDER), ("model_context_window", server.ctx),
                     ("web_search", "disabled")):
            t.set(None, k, v)
        if t.conflicts("agents"):                        # agents.x = ... at the top: the same form
            t.set(None, "agents.enabled", False)
        else:
            t.set("agents", "enabled", False)
        t.remove_table(self.TABLE)
        items = [("name", "Kindi"), ("base_url", server.v1), ("wire_api", "responses")]
        if server.needs_key:
            items.append(("env_key", key_env))
        t.add_table(self.TABLE, items)
        p.files[path] = t.text()
        p.notes.append("Codex sends no output limit: the server's max_tokens (kindi.conf, KINDI_MAX_TOKENS) caps each "
                       "reply; %d or more suits an agent" % OUTPUT_MAX)
        return p

    def state(self, texts):
        t = Toml(texts[self.paths()[0]])
        if t.get(None, "model_provider") == PROVIDER:
            return t.get(self.TABLE, "base_url"), t.get(None, "model")
        return None, None


class Pi(Agent):
    """pi (its docs/models.md and docs/settings.md): the provider "kindi" in ~/.pi/agent/models.json
    ($PI_CODING_AGENT_DIR) on the chat completions API, with the compat fields that the Kindi installer prints, and
    defaultProvider / defaultModel in settings.json of the same folder."""
    id, title, bins = "pi", "pi", ("pi",)

    def _dir(self):
        return _env_dir("PI_CODING_AGENT_DIR", os.path.join(home(), ".pi", "agent"))

    def paths(self):
        return [os.path.join(self._dir(), "models.json"), os.path.join(self._dir(), "settings.json")]

    def plan(self, server, out_limit, key_env, texts):
        p = Plan()
        mpath, spath = self.paths()
        models, lossy = load_json(texts[mpath], mpath)
        if lossy:
            p.lossy.append(mpath)
        prov = collections.OrderedDict([
            ("baseUrl", server.v1), ("api", "openai-completions"),
            ("apiKey", "$" + key_env if server.needs_key else "none"),
            ("compat", collections.OrderedDict([("supportsDeveloperRole", False), ("supportsReasoningEffort", False),
                                                ("thinkingFormat", "qwen-chat-template"),
                                                ("thinkingTokenBudgetField", "thinking_budget_tokens")])),
            ("models", [collections.OrderedDict([("id", server.model), ("name", server.model), ("reasoning", True),
                                                 ("input", ["text"]), ("contextWindow", server.ctx),
                                                 ("maxTokens", out_limit)])])])
        _child(models, "providers")[PROVIDER] = prov
        p.files[mpath] = dump_json(models, texts[mpath])
        settings, lossy = load_json(texts[spath], spath)
        if lossy:
            p.lossy.append(spath)
        settings["defaultProvider"] = PROVIDER
        settings["defaultModel"] = server.model
        p.files[spath] = dump_json(settings, texts[spath])
        return p

    def state(self, texts):
        mpath, spath = self.paths()
        try:
            models, _ = load_json(texts[mpath], mpath)
            settings, _ = load_json(texts[spath], spath)
        except ConnectError:
            return None, None
        prov = (models.get("providers") or {}).get(PROVIDER) or {}
        if prov.get("baseUrl") and settings.get("defaultProvider") == PROVIDER:
            return prov["baseUrl"], settings.get("defaultModel")
        return None, None


class Hermes(Agent):
    """Hermes Agent (its website/docs: integrations/providers.md, getting-started/installation.md): the model block of
    config.yaml in HERMES_HOME (~/.hermes; %LOCALAPPDATA%\\hermes on Windows): provider custom, base_url, default (the
    model) and context_length; key_env names the key's variable. An api_key there is removed (it would go to Kindi).
    Hermes has no output limit setting and needs a context of at least 64,000 tokens."""
    id, title, bins = "hermes", "Hermes Agent", ("hermes",)
    MIN_CTX = 64000

    def paths(self):
        if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
            d = os.path.join(os.environ["LOCALAPPDATA"], "hermes")
        else:
            d = os.path.join(home(), ".hermes")
        return [os.path.join(_env_dir("HERMES_HOME", d), "config.yaml")]

    def plan(self, server, out_limit, key_env, texts):
        p, path = Plan(), self.paths()[0]
        y = YamlBlock(texts[path], "model")
        had_key = y.get("api_key") not in (None, "", "null", "~")
        values = [("provider", "custom"), ("base_url", server.v1), ("default", server.model),
                  ("context_length", server.ctx)]
        remove = ["api_key"]
        if server.needs_key:
            values.append(("key_env", key_env))
        else:
            remove.append("key_env")
        y.update(values, remove=remove)
        p.files[path] = y.text()
        if had_key:
            p.notes.append("removed model.api_key (the key of the earlier provider; it would be sent to Kindi)")
        if server.ctx < self.MIN_CTX:
            p.notes.append("Hermes needs a context of at least %d tokens and this server has %d: start it with "
                           "--ctx 65536 (or ctx = 65536 in kindi.conf) if the card has the memory"
                           % (self.MIN_CTX, server.ctx))
        p.notes.append("Hermes sends no output limit: the server's max_tokens (kindi.conf, KINDI_MAX_TOKENS) caps each "
                       "reply; %d or more suits an agent" % OUTPUT_MAX)
        return p

    def state(self, texts):
        try:
            y = YamlBlock(texts[self.paths()[0]], "model")
            if y.get("provider") == "custom" and y.get("base_url"):
                return y.get("base_url"), y.get("default")
        except ConnectError:
            pass
        return None, None


class OpenClaw(Agent):
    """OpenClaw (its docs: concepts/model-providers.md, gateway/configuration-reference.md): ~/.openclaw/openclaw.json
    (JSON5; $OPENCLAW_CONFIG_PATH, or openclaw.json in $OPENCLAW_STATE_DIR). The provider models.providers.kindi on
    openai-completions, agents.defaults.model.primary "kindi/MODEL", and an entry in the agents.defaults.models
    allowlist when there is one. A missing ${VAR} stops OpenClaw at load, so the key variable must be set."""
    id, title, bins = "openclaw", "OpenClaw", ("openclaw",)

    def paths(self):
        if os.environ.get("OPENCLAW_CONFIG_PATH"):
            return [os.path.abspath(os.path.expanduser(os.environ["OPENCLAW_CONFIG_PATH"]))]
        return [os.path.join(_env_dir("OPENCLAW_STATE_DIR", os.path.join(home(), ".openclaw")), "openclaw.json")]

    def plan(self, server, out_limit, key_env, texts):
        p, path = Plan(), self.paths()[0]
        cfg, lossy = load_json(texts[path], path)
        if lossy:
            p.lossy.append(path)
        prov = collections.OrderedDict([
            ("baseUrl", server.v1), ("apiKey", "${%s}" % key_env if server.needs_key else "none"),
            ("api", "openai-completions"),
            ("models", [collections.OrderedDict([("id", server.model), ("name", "%s (Kindi)" % server.model),
                                                 ("contextWindow", server.ctx), ("maxTokens", out_limit)])])])
        _child(_child(cfg, "models"), "providers")[PROVIDER] = prov
        ref = "%s/%s" % (PROVIDER, server.model)
        defaults = _child(_child(cfg, "agents"), "defaults")
        if isinstance(defaults.get("model"), str):
            defaults["model"] = ref
        else:
            _child(defaults, "model")["primary"] = ref
        if isinstance(defaults.get("models"), dict) and ref not in defaults["models"]:
            defaults["models"][ref] = collections.OrderedDict()
            p.notes.append("added %s to the agents.defaults.models allowlist" % ref)
        p.files[path] = dump_json(cfg, texts[path])
        return p

    def state(self, texts):
        path = self.paths()[0]
        try:
            cfg, _ = load_json(texts[path], path)
        except ConnectError:
            return None, None
        prov = ((cfg.get("models") or {}).get("providers") or {}).get(PROVIDER) or {}
        m = ((cfg.get("agents") or {}).get("defaults") or {}).get("model")
        m = m.get("primary") if isinstance(m, dict) else m
        if prov.get("baseUrl") and isinstance(m, str) and m.startswith(PROVIDER + "/"):
            return prov["baseUrl"], m.split("/", 1)[1]
        return None, None


AGENTS = [OpenCode(), ClaudeCode(), Codex(), Pi(), Hermes(), OpenClaw()]


def find_agent(name):
    n = name.lower()
    for a in AGENTS:
        if n == a.id or n in a.aliases:
            return a
    raise ConnectError("unknown agent %r; one of: %s" % (name, ", ".join(a.id for a in AGENTS)))


def _key_note(agent, server, key_env):
    if not server.needs_key:
        return None
    var = "ANTHROPIC_AUTH_TOKEN" if agent.id == "claude" else key_env
    have = "it is set in this shell" if os.environ.get(var) else "it is not set in this shell"
    return ("The server needs an API key. %s reads it from the environment variable %s (%s); set it to the "
            "server's api_key in the environment that starts %s. No key is written to a file."
            % (agent.title, var, have, agent.title))


def _texts(paths):
    return {p: read_text(p)[0] for p in paths}


# ---------------------------------------------------------------------------------------------------------- commands

def connect(agent, server, out_limit, key_env=KEY_ENV, dry_run=False):
    """write the agent's files (or show them with dry_run); returns the list of changed paths"""
    paths = agent.paths()
    texts = _texts(paths)
    plan = agent.plan(server, out_limit, key_env, texts)
    changed = [p for p, new in plan.files.items() if new != texts.get(p)]
    say("%s -> %s (model %s, context %d, output %d)" % (agent.title, agent.endpoint(server), server.model, server.ctx,
                                                        out_limit))
    for p in plan.files:
        if p not in changed:
            say("  %s: already connected, nothing to change" % p)
            continue
        say("")
        for line in diff(p, texts.get(p), plan.files[p]):
            say(line)
    say("")
    for p in plan.lossy:
        if p in changed:
            say("note: %s has comments or JSON5 syntax; the new file is plain JSON (the backup keeps the original)" % p)
    for n in plan.notes:
        say("note: " + n)
    kn = _key_note(agent, server, key_env)
    if kn:
        say(kn)
    if dry_run:
        say("dry run: nothing written" if changed else "dry run: nothing to change")
        return changed
    for p in changed:
        _, nl, bom = read_text(p)
        b = make_backup(p)
        write_text(p, plan.files[p], nl, bom)
        say("wrote %s (backup %s)" % (p, os.path.basename(b)))
    if changed:
        say("undo: kindi connect --undo %s" % agent.id)
    return changed


def undo(agent, dry_run=False, paths=None):
    """put back each file of AGENT from its newest backup; the current file is kept as a backup of its own"""
    done = 0
    for p in paths or agent.paths():
        bs = backups(p)
        if not bs:
            continue
        b = bs[-1]
        cur, nl, bom = read_text(p)
        if b.endswith(".none"):
            say("%s: there was no file before kindi connect; %s" % (p, "it would be removed" if dry_run else
                                                                  "removed"))
            if not dry_run:
                if cur is not None:
                    keep = make_backup(p)
                    say("  (the current file is kept as %s)" % os.path.basename(keep))
                    os.remove(p)
                os.remove(b)
        else:
            old, _, _ = read_text(b)
            for line in diff(p, cur, old):
                say(line)
            if not dry_run:
                if cur is not None:
                    keep = make_backup(p)
                    say("  (the current file is kept as %s)" % os.path.basename(keep))
                shutil.copy2(b, os.path.realpath(p))
                os.remove(b)
                say("restored %s from %s" % (p, os.path.basename(b)))
        done += 1
    if not done:
        say("%s: no kindi connect backup next to %s" % (agent.title, ", ".join(paths or agent.paths())))
        return 1
    if dry_run:
        say("dry run: nothing written")
    return 0


def list_agents():
    say("%-9s %-13s %-10s %s" % ("agent", "name", "installed", "state"))
    for a in AGENTS:
        where = a.installed()
        try:
            url, model = a.state(_texts(a.paths()))
        except ConnectError:
            url, model = None, None
        if url:
            st = "uses Kindi at %s (%s)" % (url, model or "?")
        elif any(os.path.exists(p) for p in a.paths()):
            st = "not connected"
        else:
            st = "no config file yet"
        nb = sum(len(backups(p)) for p in a.paths())
        if nb:
            st += "; %d backup%s" % (nb, "" if nb == 1 else "s")
        say("%-9s %-13s %-10s %s" % (a.id, a.title, "yes" if where else "no", st))
        say("%-9s %-13s %-10s %s" % ("", "", "", ", ".join(a.paths())))
    say("")
    say("kindi connect AGENT points one at the server; --dry-run shows the change; --undo AGENT puts it back.")
    return 0


def _in_container():
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def main(argv=None, cfg=None):
    p = argparse.ArgumentParser(prog="kindi connect", description="point a coding agent at the running Kindi server: "
                                "%s" % ", ".join(a.id for a in AGENTS))
    p.add_argument("agent", nargs="?", help="the agent (no agent: list the agents and their state)")
    p.add_argument("--url", help="the Kindi server (default: the configured host and port, then the installer's "
                                 "servers)")
    p.add_argument("--model", help="the model id to write (default: the first one the server lists)")
    p.add_argument("--ctx", type=int, help="the context to write (default: the server's own)")
    p.add_argument("--output", type=int, help="the output limit to write (default: a third of the context, at most %d)"
                   % OUTPUT_MAX)
    p.add_argument("--key-env", default=KEY_ENV, help="the environment variable that holds the server's key (default "
                   "%s; Claude Code always reads ANTHROPIC_AUTH_TOKEN)" % KEY_ENV)
    p.add_argument("--needs-key", action="store_true", help="write the key variable even if the server answers "
                   "without a key")
    p.add_argument("--dry-run", action="store_true", help="show the change and write nothing")
    p.add_argument("--undo", action="store_true", help="put the agent's files back as they were before the last "
                   "connect")
    a = p.parse_args(argv)
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a.key_env):
        p.error("--key-env must be an environment variable name")
    try:
        if not a.agent:
            if a.undo:
                p.error("--undo needs an agent")
            return list_agents()
        agent = find_agent(a.agent)
        if a.undo:
            return undo(agent, dry_run=a.dry_run)
        if _in_container():
            say("note: this runs in a container; the agent's files are on the computer where the agent runs. Run "
                "kindi connect there (python3 -m kindi connect from the Kindi source folder).")
        cfg = cfg or {}
        urls = [base_url(a.url)] if a.url else default_urls(cfg.get("host", "127.0.0.1"), cfg.get("port", 8093))
        server, errs = None, []
        for u in urls:
            try:
                server = probe(u, a.key_env, model=a.model)
                break
            except ConnectError as e:
                errs.append(str(e))
        if server is None:
            if a.model and a.ctx:
                server = Server(urls[0], a.model, a.ctx)
                say("note: %s; writing the given --model and --ctx for %s" % ("; ".join(errs), server.url))
            else:
                raise ConnectError("%s. Start the server (kindi serve), or give its address with --url" %
                                   "; ".join(errs))
        if a.model:
            server.model = a.model
        elif len(server.models) > 1:
            say("note: the server lists %s; writing %s (choose another with --model)" % (", ".join(server.models),
                                                                                       server.model))
        if a.ctx:
            server.ctx = a.ctx
        if a.needs_key:
            server.needs_key = True
        connect(agent, server, output_limit(server.ctx, a.output), a.key_env, a.dry_run)
        return 0
    except ConnectError as e:
        sys.stderr.write("kindi connect: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
