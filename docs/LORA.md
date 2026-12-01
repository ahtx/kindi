# LoRA adapters (experimental)

Kindi 0.9 can apply a LoRA adapter to a model while it runs. This feature is experimental. The page does not claim
any speed or quality result for adapters.

## What you need

- A base model that the Flash-Next engine or a Qwen card engine runs, such as [Qwen3.6-35B-A3B](A3B.md) or
  [Qwen3.8-27B (dense)](QWEN27B-DENSE.md).
- An adapter as a GGUF LoRA file for the same base model. The file has `general.type = adapter` and
  `adapter.type = lora`.

Kindi keeps the adapter beside the base model. It does not change the base weights.

## Start the server with adapters

```bash
kindi serve --lora name=FILE[:scale]
```

- `name` is the name that clients use for the adapter. Without a name, Kindi uses the file name.
- `scale` is a number. The default is 1.
- Repeat `--lora` to load more than one adapter. One adapter is active for each request.

The first `--lora` is the default adapter for requests that name no adapter.

## Choose an adapter for a request

Use one of these two methods.

1. Add the `adapter` field to the request body. Use `adapter_scale` to change the scale for this request.
2. Add `+NAME` to the model id, for example `qwen36-35b-a3b+name`.

To use the base model, set `adapter` to `base` or `none`. A scale of 0 gives the same output as the base model.

If the name is not loaded, the server returns HTTP 400 and lists the loaded names. `/v1/models` lists the aliases.
`/health` shows the loaded and the active adapter.

```bash
curl http://127.0.0.1:8093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen36-35b-a3b","adapter":"name","messages":[{"role":"user","content":"Hello"}]}'
```

## Limits

- A change of adapter drops the kept prompt states of the prompt cache.
- Adapter weights use extra card memory. Keep free card memory for them.
- Kindi 0.9 does not state a speed or quality result for adapters.
