# Using Kindi with agents and chat clients

Kindi is an OpenAI-compatible endpoint. Use these values:

- Base URL: `http://<host>:8093/v1` (on the same computer: `http://127.0.0.1:8093/v1`).
- Model: `bonsai2-2b` (or your `model_name`).
- API key: your `api_key`. If you did not set an `api_key`, any string works.

For tool calls, Kindi uses the standard `tools` / `tool_calls` fields. A reply can hold several calls, as in the
OpenAI API. `parallel_tool_calls` is `true` unless the request sets it to `false`. With `false`, a reply holds one
call.

## Connect a coding agent: kindi connect

`kindi connect AGENT` points a coding agent at the running Kindi server. It reads the model id and the context size
from the server (`/health` and `/v1/models`) and writes them, with the base URL and an output limit, into the agent's
own config file:

```sh
kindi connect                     # the agents on this computer, and whether each one uses Kindi
kindi connect opencode --dry-run  # show the change without writing it
kindi connect opencode            # write it
kindi connect --undo opencode     # put the old file back
```

The agents are `opencode`, `claude` (Claude Code), `codex` (Codex CLI), `pi`, `hermes` (Hermes Agent) and `openclaw`.
Run the command on the computer where the agent runs. With Kindi in a container, run `python3 -m kindi connect AGENT`
from the Kindi source folder on the host (the installer keeps it in `~/.kindi/src-VERSION`); the module needs only
the Python standard library. From a source checkout, the wrapper `bin/kindi` (`bin\kindi.cmd` on Windows) runs the
command without `python3 -m` (see the next section).

| Agent | File | What `kindi connect` sets |
|---|---|---|
| OpenCode | `~/.config/opencode/opencode.json` (or `.jsonc`; `$XDG_CONFIG_HOME`) | the provider `kindi` (OpenAI-compatible) with the model's `limit.context` and `limit.output`, and `model: "kindi/MODEL"` |
| Claude Code | `~/.claude/settings.json` (`$CLAUDE_CONFIG_DIR`) | in `env`: `ANTHROPIC_BASE_URL` (Kindi's `/v1/messages`), the model for `ANTHROPIC_MODEL`, the opus, sonnet and haiku aliases and the subagents, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` |
| Codex CLI | `~/.codex/config.toml` (`$CODEX_HOME`) | `[model_providers.kindi]` on the Responses API, `model`, `model_provider`, `model_context_window`, `web_search = "disabled"` and `[agents] enabled = false` |
| pi | `~/.pi/agent/models.json` and `settings.json` (`$PI_CODING_AGENT_DIR`) | the provider `kindi` (the same entry that the installer prints), `defaultProvider` and `defaultModel` |
| Hermes Agent | `config.yaml` in `~/.hermes` (Windows: `%LOCALAPPDATA%\hermes`; `$HERMES_HOME`) | in `model:`: `provider: custom`, `base_url`, `default` and `context_length` |
| OpenClaw | `~/.openclaw/openclaw.json` (`$OPENCLAW_CONFIG_PATH`, `$OPENCLAW_STATE_DIR`) | `models.providers.kindi` and `agents.defaults.model.primary: "kindi/MODEL"` (and an allowlist entry when `agents.defaults.models` is set) |

How it works:

- **Only the keys that point the agent at Kindi change.** Other providers, settings, comments and TOML tables stay as
  they were. Running the command again with the same server changes nothing.
- **A backup of each file.** Before it writes, the command copies the file to `FILE.kindi-YYYYmmdd-HHMMSS.bak` (or
  records `FILE.kindi-...none` when there was no file), and it prints the difference. Values of keys and tokens in
  the difference are hidden.
- **`--undo AGENT`** puts back the newest backup. The current file is kept as a backup of its own, so an undo can be
  undone. A file that did not exist before is removed.
- **JSONC and JSON5 files** (OpenCode, OpenClaw) are written back as plain JSON. The command says so, and the backup
  keeps the comments.
- **The limits.** The context is the server's `ctx`. The output limit is a third of the context, at most 8,192 tokens
  (24,576 -> 8,192; 4,096 -> 1,280). `--model`, `--ctx` and `--output` change them, and `--url` chooses the server.
  Without `--url` the command tries the configured `host` and `port`, then the ports of the installer's servers.
- **Codex CLI and Hermes Agent send no output limit**, so the server's `max_tokens` (default 1,024) caps each reply.
  For these agents, start the server with `KINDI_MAX_TOKENS=8192` (or `max_tokens = 8192` in `kindi.conf`).
- **Hermes Agent needs a context of at least 64,000 tokens.** The command writes the server's context and says when it
  is smaller.
- **Codex CLI** uses the Responses API (`/v1/responses`). Its hosted web search tool and its sub-agent tools are
  turned off, because Kindi runs only function tools.

**A server with an API key.** The command never writes a key into a file. When the server answers `/v1/models` with
401, each agent reads the key from an environment variable: `KINDI_API_KEY` (choose another name with `--key-env`) for
OpenCode, Codex CLI, pi, Hermes Agent and OpenClaw, and `ANTHROPIC_AUTH_TOKEN` for Claude Code. The command names the
variable and says whether it is set. Set it to the server's `api_key` in the environment that starts the agent, for
example `export KINDI_API_KEY=...`. OpenClaw stops at start when the variable is not set. Without a server key,
Claude Code gets the placeholder token `kindi`, so it does not send your Anthropic credentials to the server.

## Run Claude Code without changing its settings: kindi launch claude

`kindi launch claude` starts Claude Code connected to the running Kindi server without changing any settings file.
The server's model, context and output limit go into the environment of this one process and into a temporary Claude
Code settings file (`--settings`, removed when Claude Code exits). `~/.claude/settings.json` stays as it is, so the
next `claude` without `kindi launch` uses your normal configuration again.

```sh
kindi launch claude                       # Claude Code -> the running Kindi server
kindi launch claude --model bonsai2-27b   # the model id for this launch
kindi launch claude --lean                # smaller prompt: no MCP servers
kindi launch claude --dry-run             # show the server, the limits, the env and the command; start nothing
kindi launch claude -- --continue         # resume the most recent conversation in this directory (-c)
kindi launch claude -- --resume           # pick a stored session (or: -- --resume SESSION_ID)
```

Run it on the computer where Claude Code runs. With Kindi in a container, run `python3 -m kindi launch claude` from
the Kindi source folder (`~/.kindi/src-VERSION`), or use the wrapper `bin/kindi` from a source checkout
(`bin\kindi.cmd` on Windows, which uses `py -3` or `python`): put `bin/` on `PATH`, or copy the wrapper next to your
other commands and set `KINDI_SRC` to the source folder. The wrappers and the module need only the Python standard
library. On Windows, use the native Claude Code installer (`claude.exe`): an npm install gives `claude.cmd`, and
Windows starts a `.cmd` file through `cmd.exe`, which can interpret characters such as `&`, `%` or `>` in arguments
after `--`. `kindi launch claude` therefore refuses a `.cmd` or `.bat` Claude Code for a real launch (and never runs
it for the `--help` check); `--dry-run` still prints the command.

Claude Code's stored sessions are kept and resume as usual: `-- --continue` continues the most recent conversation in
this directory, `-- --resume` (or `-- --resume SESSION_ID`) resumes a stored one, and `-- --resume --fork-session`
starts a copy under a new id. Run the command from the same project directory the conversation was started in. The
settings belong to the launched process only; the stored sessions and `~/.claude/settings.json` are not changed.
While Claude Code runs, Ctrl+C goes to Claude Code (the launcher ignores SIGINT while it waits), so it interrupts the
current reply or clears the input as usual; the launcher exits with Claude Code's exit code when it exits.

What `kindi launch claude` sets for the process it starts - the same keys `kindi connect claude` writes, plus settings
for Kindi's prompt cache:

- `ANTHROPIC_BASE_URL` (the server's root; Kindi serves the Anthropic Messages API at `/v1/messages`), the model in
  `ANTHROPIC_MODEL`, the opus, sonnet and haiku aliases and the subagent model, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` and
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (a third of the context, at most 8,192)
- `--exclude-dynamic-system-prompt-sections`: Claude Code moves the per-machine sections (cwd, env info, git status)
  into the first user message, so the system prompt stays the same between requests and sessions and Kindi's prompt
  cache reuses it. Without it a Claude Code prompt is read again from the start (tens of seconds); with it the next
  request resumes from the saved turn (see [PROMPT-CACHE.md](PROMPT-CACHE.md))
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`: no telemetry, error reports or update requests, which would queue
  in front of your prompt on a server that serves one request at a time
- `--lean` (optional): `--strict-mcp-config --mcp-config '{"mcpServers":{}}'` leaves the MCP servers and their tool
  definitions out of the prompt, which makes the prompt smaller (and the first read faster)
- `ANTHROPIC_API_KEY` is removed from the environment of the process, so no Anthropic key goes to Kindi (if
  `~/.claude/settings.json` sets one in its `env` block, the command prints a note). A server key comes from
  `KINDI_API_KEY` (or `--key-env`) into `ANTHROPIC_AUTH_TOKEN` for the process; pass `--key-env
  ANTHROPIC_AUTH_TOKEN` to use that variable instead. An inherited `ANTHROPIC_AUTH_TOKEN` is never used or passed on
  unless it is named with `--key-env`; `--key-env` must not name `ANTHROPIC_API_KEY`
- the provider switches `CLAUDE_CODE_USE_BEDROCK`, `CLAUDE_CODE_USE_VERTEX`, `CLAUDE_CODE_USE_FOUNDRY`,
  `CLAUDE_CODE_USE_ANTHROPIC_AWS`, `CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD`, `CLAUDE_CODE_USE_GATEWAY`,
  `CLAUDE_CODE_USE_GATEWAY_AUTH` and `CLAUDE_CODE_USE_MANTLE` are removed from the environment of the process: any of
  them makes Claude Code use that provider and ignore `ANTHROPIC_BASE_URL` (Kindi)
- `--model`, `--ctx`, `--output` and `--url` work as in `kindi connect` (`--ctx` at least 2 tokens, `--output` at
  least 1); arguments after `--` go to Claude Code (`--continue`, `--resume`, `-p ...`; `--settings` and
  `--managed-settings` are not allowed there because the launch manages settings); `--dry-run` prints the settings
  and the command without starting Claude Code, and works even when `claude` is not on `PATH`
- an older Claude Code without `--exclude-dynamic-system-prompt-sections` still starts: the option is left out and
  the command prints a note. Claude Code's settings precedence is `--settings` (the launch's temporary file) over
  the current directory's `.claude/settings.json` and `.claude/settings.local.json`, `~/.claude/settings.json` and the
  environment (parent directories' `.claude` files are not read). For a keyless server the temporary file sets the
  placeholder `ANTHROPIC_AUTH_TOKEN=kindi` (what `kindi connect claude` writes), so a personal token in your settings
  is not sent to Kindi. For a server with a key the temporary file carries no key (it comes from
  `KINDI_API_KEY`/`--key-env` in the environment); if the user settings or the current directory's project/local
  settings set `ANTHROPIC_AUTH_TOKEN` to a different value (or to an empty or non-string value), or cannot be read,
  the command stops with an error instead of sending it to Kindi. The `claude --help` check runs with the same
  cleaned environment. Machine-wide managed settings (`CLAUDE_CODE_MANAGED_SETTINGS_PATH` when set, otherwise
  `%ProgramData%\ClaudeCode\managed-settings.json` on Windows, `/Library/Application Support/ClaudeCode/managed-settings.json`
  on macOS or `/etc/claude-code/managed-settings.json` on Linux) outrank `--settings`; if they set
  `ANTHROPIC_AUTH_TOKEN` to a value other than the launch's (the placeholder `kindi` or the server key), or cannot be
  read, the command stops for both keyless and keyed servers. Other differing settings keys, an
  `env.ANTHROPIC_API_KEY`, a provider switch or an `apiKeyHelper` produce a note; the files are never edited.
  Only `claude` is supported; the other agents take their settings from files, so use `kindi connect` for them.

## What to set in any client

1. **Context window: 24,576 tokens** (or your `ctx`). Clients that summarise old turns ("compaction") should do it
   before that.
2. **A long request timeout - 30 to 60 minutes.** Kindi reads new prompt text at about 25-33 tokens/s. The first request
   from an agent that writes code often has 5,000+ tokens of system prompt and tool definitions. The first read of
   that text takes about 3 minutes. The cache then saves it (see the README), so later turns and later sessions are
   fast. Some clients stop after 60-120 s and send the request again. This makes the problem worse: the retry waits
   behind the request that Kindi still reads.
3. **One retry at most**, and no parallel requests: Kindi serves one request at a time, unless the server runs with
   `--slots N` ([CONFIGURATION.md](CONFIGURATION.md)).
4. **A short system prompt and few tools.** Every tool schema is prompt text. Keep the tool list fixed between calls.
   A different set of tools per call changes the start of the prompt, and then the cache cannot help.
5. **Temperature 0.1-0.7.** Greedy (`0`) is reproducible; the model publisher recommends 0.7 / top_p 0.8 / top_k 20.

Watch a long first read with `curl -s localhost:8093/health` - the `busy` field shows `prompt_read` progress.

## Examples

**Any OpenAI SDK**

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8093/v1", api_key="none", timeout=3600, max_retries=1)
```

**Agents for code that have an OpenAI-compatible provider setting** (for example pi, or similar terminal agents):

1. Add a provider with these values (for pi, the exact `models.json` entry is in
   [DOCKER.md](DOCKER.md#pi-and-other-agents-beside-the-container); do not use pi's built-in OpenAI provider, which
   talks to OpenAI's servers):
   - Base URL: `http://127.0.0.1:8093/v1`.
   - API style: "openai-completions" / "chat completions".
   - Model: `bonsai2-2b`.
   - Context window: `24576`.
   - Max output: `2048`.
2. Increase the request timeout of the agent, as above.

A shorter custom system prompt helps the first turn.

**Chat UIs** (Open WebUI, LibreChat and similar): add an OpenAI connection with the base URL above.

## What to expect from a 2B model

For its size, the model does short shell and Python tasks, file edits, factual questions, summaries and tool calls
well. It also makes the usual mistakes of a small model:

- Wrong tool arguments. Agents usually recover when they send the error back to the model.
- Repetition in long answers.
- Weak multi-step reasoning.

Give it small, concrete steps.
