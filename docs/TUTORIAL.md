# Tutorial: from nothing to a working agent

Follow the steps in order. Each step ends with a check that must pass before you go on. If a check fails, the
last line of the step says where to look.

## 1. Check what your computer can run

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash -s -- --dry-run
```

A dry run changes nothing. It prints each card that it found, the models that run on it ("will it work"), and the RAM
and disk that you have. [MACHINES.md](MACHINES.md) has the same answer per model. Check: the card you expect is in
the list. If it is not, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md) (the driver).

## 2. Install

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash
```

The installer downloads the model, checks it against llama.cpp (`kindi verify`) and starts the server. With Podman
instead of Docker, add `--runtime podman` ([CONTAINERS.md](CONTAINERS.md)). Check:

```bash
curl -s localhost:8093/health
```

The answer holds `"ok":true` and `"device": "gpu"` (or `"cpu"` if you chose the CPU).

## 3. Ask a question

```bash
curl -s localhost:8093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}'
```

Check: the reply has a `choices[0].message.content`. The first request after a start is slower, because Kindi
compiles its kernels once (about a minute; the speed is normal after that).

## 4. Use a chat window

Kindi Bridge opens a browser page with a chat and an agent. The installer prints its address. If you prefer another
chat client (Open WebUI and similar), add an OpenAI connection with the base URL `http://127.0.0.1:8093/v1` and any
API key ([AGENTS.md](AGENTS.md)).

## 5. Connect a coding agent

Read [AGENTS.md](AGENTS.md) for the settings that every client needs: a long request timeout and a fixed list of
tools. For pi, the installer prints the provider entry for `~/.pi/agent/models.json`. Start pi with
`pi --provider kindi --model <model name>`. Check:

```bash
curl -s localhost:8093/v1/models
```

The model name pi uses can be any name. The base URL must end in `/v1`. If the agent does not connect, go to the
checklist "An agent cannot connect" in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

Keep the prompt append-only. Kindi keeps the state of the last prompt and reads only the new tokens at its end. If
the agent changes text before the end of the prompt (for example, a date or a tool list in the system prompt), Kindi
must read the prompt again from the first changed token. On a long agent prompt, this can take many seconds. Put the
text that changes at the end of the prompt, and do not edit earlier turns. See "Each request reads the whole prompt
again" in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 6. Use it from another computer (optional)

```bash
bash install.sh --lan
```

This serves your local network with an API key that the installer makes and prints. Do not forward the port from your
router. See [DOCKER.md](DOCKER.md#serve-your-local-network) for the same setting without the installer.

## 7. Measure it

```bash
kindi bench       # speed at several context sizes
kindi verify      # the output against llama.cpp
```

For Flash-Next and DeepSeek, each `kindi bench` row prints the CPU cores that it used and the drafted and accepted
token counts, so a speed on one machine can be compared with a speed on another.
