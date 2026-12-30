"""Generation for the Inkling 2 Mini backend in Kindi's server (server.Kindi with backend "kindi_inkling2"): the chat
template of the GGUF, the thinking message as reasoning, tool calls in the model's JSON form as OpenAI tool_calls,
the sampling values of the GGUF, and prompt reuse.

The model writes its reply as messages, each a special token sequence:
  <|message_model|><|content_thinking|>...<|end_message|>        thinking  -> "reasoning"
  <|message_model|><|content_text|>...<|end_message|>            the answer -> "text"
  <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>   a tool call
and ends the reply with <|content_model_end_sampling|> (the GGUF's EOS).

Prompt reuse: the engine keeps the tokens it holds (the last prompt and the reply it wrote). A prompt that continues
them reads only its new tokens. The state at the end of the last prompt is also copied (inkling2.Engine.snapshot:
the short-conv history and the sliding-window KV rings), so a prompt that continues the last prompt but not the
reply (the client re-renders the assistant turn differently) goes back there and reads from that point."""
import codecs
import json
import re
import os
import time
import uuid

import numpy as np

from .oai import parallel_calls

MESSAGE_MODEL, CONTENT_TEXT, CONTENT_THINKING = "<|message_model|>", "<|content_text|>", "<|content_thinking|>"
INVOKE_JSON, INVOKE_TEXT, END_MESSAGE = "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|end_message|>"
# a token that starts another speaker's turn ends the reply
TURN_ENDS = ("<|content_model_end_sampling|>", "<|endoftext|>", "<|message_user|>", "<|message_system|>",
             "<|message_tool|>")


# suffix drafting: the time of a check of n tokens in one-token steps (UD-Q4_K_M, RTX 3090 at 310 W, 2026-12-12,
# tools/suffix_bench.py --costs)
INKLING_SUFFIX_COST = {1: 1.0, 2: 1.27, 3: 1.47, 4: 1.64, 5: 2.13, 6: 2.35, 7: 2.56, 8: 2.76}


def model_sampling(kv):
    """the sampling values that the GGUF recommends (general.sampling.*: Thinking Machines Lab's model card values
    are temperature 1.0, top-p 1.0, top-k off, min-p 0)"""
    out = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
    for k, key in (("temperature", "general.sampling.temp"), ("top_p", "general.sampling.top_p"),
                   ("top_k", "general.sampling.top_k"), ("min_p", "general.sampling.min_p")):
        if kv.get(key) is not None:
            out[k] = type(out[k])(kv[key])
    return out


def _lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def parse_call(header, body, names, call_id=None):
    """one tool call: the message header (the tool name) and its JSON body {"name": ..., "args": {...}} -> an OpenAI
    tool call, or None when it is not a call of an offered tool"""
    try:
        obj, _ = json.JSONDecoder().raw_decode(body.strip())
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or header.strip()
    args = obj.get("args", obj.get("arguments", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return None
    if not isinstance(args, dict) or (names and name not in names):
        return None
    return {"id": call_id or "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


_NAME_RE = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ARGS_RE = re.compile(r'"(?:args|arguments)"\s*:\s*(?=\{)')


class CallStream(object):
    """the OpenAI tool_calls deltas of one call while its JSON body {"name": ..., "args": {...}} is written: the
    first delta (id, type, name) once the name is known, then the text of the args object as it grows, up to its
    closing brace (strings and nesting tracked). Arguments given as a JSON string are not streamed; the final
    parse sends them (rest())."""

    def __init__(self, index, header, names):
        self.index, self.header, self.names = index, header.strip(), names
        self.id = "call_" + uuid.uuid4().hex[:24]
        self.body, self.started, self.a0, self.sent, self.done = "", False, -1, 0, False
        self.depth, self.in_str, self.esc = 0, False, False

    def feed(self, piece):
        self.body += piece
        out = []
        if not self.started:
            m = _NAME_RE.search(self.body)
            name = json.loads('"%s"' % m.group(1)) if m else None
            a = _ARGS_RE.search(self.body)
            if name is None and a is not None:
                name = self.header or None                 # (the name in the header only)
            if name is None or (self.names and name not in self.names):
                return out
            self.started = True
            out.append({"index": self.index, "id": self.id, "type": "function",
                        "function": {"name": name, "arguments": ""}})
        if self.a0 < 0:
            a = _ARGS_RE.search(self.body)
            if a is None:
                return out
            self.a0 = self.sent = a.end()
        if self.done:
            return out
        end = len(self.body)
        for i in range(self.sent, len(self.body)):
            c = self.body[i]
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif c == "\\":
                    self.esc = True
                elif c == '"':
                    self.in_str = False
            elif c == '"':
                self.in_str = True
            elif c in "{[":
                self.depth += 1
            elif c in "}]":
                self.depth -= 1
                if self.depth == 0:
                    end, self.done = i + 1, True
                    break
        if end > self.sent:
            out.append({"index": self.index, "function": {"arguments": self.body[self.sent:end]}})
            self.sent = end
        return out


def _key(call):
    """a parsed call as (name, arguments): two calls with the same key are the same call"""
    f = call.get("function") or {}
    return f.get("name"), f.get("arguments")


class Reply(object):
    """sorts the reply's tokens into reasoning, text and tool calls, one token at a time. feed() returns the pieces to
    stream as (kind, text); ended is True after a token that ends the reply."""

    def __init__(self, tok, names, stream_calls=False):
        self.tok, self.names = tok, names
        self.stream_calls = stream_calls  # tool calls also as ("tool_call", OpenAI delta) pieces while written
        self.cs, self.n_streams = None, 0
        self.sid = {s: tok.sid[s] for s in (MESSAGE_MODEL, CONTENT_TEXT, CONTENT_THINKING, INVOKE_JSON, END_MESSAGE)
                    + TURN_ENDS + (INVOKE_TEXT,) if s in tok.sid}
        self.ends = {self.sid[s] for s in TURN_ENDS if s in self.sid}
        self.kind = "text"            # (text before any message header is answer text)
        self.header, self.body = "", ""
        self.calls, self.bad = [], []
        self.ended = False
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, t):
        s = self.sid
        if t in self.ends:
            self.ended = True
            return []
        if t == s.get(MESSAGE_MODEL):
            self.kind, self.header = "header", ""
            return []
        if t == s.get(CONTENT_THINKING):
            self.kind = "reasoning"
            return []
        if t == s.get(CONTENT_TEXT):
            self.kind = "text"
            return []
        if t in (s.get(INVOKE_JSON), s.get(INVOKE_TEXT)):
            self.kind, self.body = "call", ""
            self.cs = CallStream(self.n_streams, self.header, self.names) if self.stream_calls else None
            return []
        if t == s.get(END_MESSAGE):
            out = []
            if self.kind == "call":
                cs = self.cs if (self.cs is not None and self.cs.started) else None
                c = parse_call(self.header, self.body, self.names, call_id=cs.id if cs else None)
                if c is not None:
                    self.calls.append(c)
                    if cs is not None and cs.a0 < 0:     # (arguments as a JSON string: sent whole, now)
                        out.append(("tool_call", {"index": cs.index, "function": {"arguments": c["function"]["arguments"]}}))
                else:
                    self.bad.append(self.header + self.body)
                if cs is not None:
                    self.n_streams += 1
                self.cs = None
            self.kind = "between"
            return out
        if t in self.tok.special:
            return []                 # another control token: not text
        piece = self.dec.decode(self.tok.decode_bytes(t))
        if self.kind == "header":
            self.header += piece
        elif self.kind == "call":
            self.body += piece
            if self.cs is not None and piece:
                return [("tool_call", d) for d in self.cs.feed(piece)]
        elif self.kind in ("text", "reasoning") and piece:
            return [(self.kind, piece)]
        return []


class InklingBackend(object):
    name = "Inkling"
    repeat_logits = False
    repeat_prompt = None
    suffix = False
    suffix_sampled = False
    head_sampled = False

    def __init__(self, man, cfg, log=print, engine=None):
        from .inkling2_tokenizer import Inkling2Tokenizer
        self.log = log
        self.path = man["model_path"]
        if engine is None:                 # (engine: another engine with this interface, e.g. kindi/arc/inkserve.py)
            from .inkling2 import Engine
            # the context plan leaves room for the draft head only when the server will attach one (1.2: a 19 GB
            # card got 512 tokens of context with a fixed 1 GB drafter reserve)
            spec_on = os.environ.get("KINDI_INKLING_SPEC", "1") != "0"
            engine = Engine(self.path, ctx=int(cfg["ctx"]), log=log,
                            drafter=((self._draft_paths(man) or None) if spec_on else None))
        self.eng = engine
        self.tok = Inkling2Tokenizer(self.eng.gguf.kv)
        self.tok.tokens = self.tok.vocab
        self.tok.stop_ids = {self.tok.sid[s] for s in TURN_ENDS if s in self.tok.sid}
        self.sampling = model_sampling(self.eng.gguf.kv)
        self.cached = []              # the tokens in the engine, in order
        self.snap = []                # the prompt whose end state is copied (engine.snapshot)
        self.snap_state = None
        self.earlier_snap = []
        self.earlier_state = None
        # parked conversations (0.9): another client's prompt does not throw the last conversation away. The state of a
        # conversation (K/V rows, sliding-window rings, short-conv history) goes to a host buffer when another one
        # takes the engine, and comes back when a prompt continues it. KINDI_INKLING_PARK_MB is the host RAM for all
        # of them (0: off, the default); park_max the number of conversations kept.
        self.parked = []              # newest first: {"tokens", "pos", "end", "snap", "ringp", "bytes"}
        self.park_mb = int(os.environ.get("KINDI_INKLING_PARK_MB", "0") or 0)
        self.park_max = int(cfg.get("park_max") or 0) if self.park_mb else 0
        self.park_min = int(os.environ.get("KINDI_INKLING_PARK_MIN", "1024"))
        if self.park_max and not self.eng.can_park():
            self.log("Inkling: parked conversations need the whole-GPU mode; off")
            self.park_max = 0
        if self.park_max:
            self.log("Inkling: up to %d parked conversations in %d MB of host RAM" % (self.park_max, self.park_mb))
        # tiered conversation block prefix cache (kindi/inkling2_convcache.py): opt-in via KINDI_INKLING_CONV_CACHE=1
        # (or explicit KINDI_INKLING_CONV_RAM_MB / KINDI_INKLING_CONV_DISK_MB / KINDI_INKLING_CONV_DIR).
        self.blocks = None
        conv_env = os.environ.get("KINDI_INKLING_CONV_CACHE", "").strip()
        env_ram = os.environ.get("KINDI_INKLING_CONV_RAM_MB")
        env_disk = os.environ.get("KINDI_INKLING_CONV_DISK_MB")
        env_dir = os.environ.get("KINDI_INKLING_CONV_DIR")
        conv_on = (conv_env == "1") or (conv_env != "0" and any(v is not None and v.strip() != ""
                                                                for v in (env_ram, env_disk, env_dir)))
        if conv_on:
            if not (self.eng.can_park() and hasattr(self.eng, "capture_kv_range")):
                self.log("Inkling: conversation block cache needs whole-GPU execution; off")
            else:
                from .inkling2_convcache import BlockStore, fingerprint, resolve_limits
                bsize = max(64, int(os.environ.get("KINDI_INKLING_CONV_BLOCK", "1024") or 1024))
                root = env_dir or os.path.join(os.path.expanduser(cfg.get("state_dir") or "~/.kindi/state"),
                                               "inkling2-conv-cache")
                lim = resolve_limits(root, env_ram=env_ram, env_disk=env_disk)
                ram_mb, disk_mb = lim["ram"]["mb"], lim["disk"]["mb"]
                if ram_mb > 0 or disk_mb > 0:
                    fp = fingerprint(self.eng, self.path, bsize)
                    self.blocks = BlockStore(root, fp, bsize, ram_mb << 20, disk_mb << 20,
                                             log=self.log, sizing=lim)
                    self.log("Inkling: conversation block cache on (block %d, RAM %d MiB [%s], disk %d MiB [%s], dir %s)" % (
                        bsize, ram_mb, lim["ram"]["source"], disk_mb, lim["disk"]["source"], self.blocks.dir or "off"))
        # speculative decoding (0.9.1): the official draft head (dspark-*.gguf next to the model, or KINDI_INKLING_DRAFT)
        # on the same card; greedy requests only (temperature 0, no repeat penalty), the same tokens as without it.
        # KINDI_INKLING_SPEC=0 turns it off; KINDI_INKLING_SPEC_K is the number of drafted tokens per pass.
        self.spec, self.spec_k = False, int(os.environ.get("KINDI_INKLING_SPEC_K", "3") or 3)
        draft = self._draft_path(man)
        planned = getattr(self.eng, "plan_drafter", None)
        if isinstance(planned, str) and planned != "auto":
            draft = planned                    # (the head the context plan chose)
        if draft and os.environ.get("KINDI_INKLING_SPEC", "1") != "0" and not getattr(self.eng, "head_dropped", False):
            try:
                self.eng.attach_dspark_gpu(draft)
                self.spec = True
                # sampled requests with the head (1.2, speculative sampling; KINDI_INKLING_SPEC_SAMPLED=1, opt-in)
                self.head_sampled = (os.environ.get("KINDI_INKLING_SPEC_SAMPLED", "0") == "1"
                                     and hasattr(self.eng, "ds_sample_tokens"))
                # (DFlash 2 drafts a block of 8, but verifying 8 tokens costs ~2.8 steps on a 3090: k=3 was fastest,
                # 12-01 session 8, so both drafters keep the default)
            except Exception as e:  # noqa: BLE001 - drafting is optional; plain decoding goes on
                self.log("Inkling: no speculative decoding (%s)" % e)
        # suffix drafting (1.2 N4; kindi.suffix_draft; off by default for Inkling, KINDI_SUFFIX_DRAFT=1 turns it on: run 19,
        # 3090, edits 1.03-1.19x, under the 1.2x bar, and write -0.5 to -0.8% with the back-off):
        # greedy replies copy runs of tokens from the prompt and the reply and check them in one batch; with the draft
        # head, a pass takes the copied run for a match of 12 tokens or more (KINDI_SUFFIX_HEAD_MIN). Needs the
        # whole-GPU mode (the batched check). RTX 3090, UD-Q4_K_M, 512 greedy tokens, same tokens as plain:
        # edits 1.10x / 1.25x without the head, 1.31x / 1.55x with it (adaptive head); chat 0.98-1.00x.
        self.suffix = (os.environ.get("KINDI_SUFFIX_DRAFT", "0") == "1" and getattr(self.eng, "mode", "") in ("gpu_full", "gpu_full_multi")
                       and getattr(self.eng, "gpu_ctx", None) is not None and hasattr(self.eng, "suffix_tokens"))
        # sampled requests (temperature > 0 or a repeat penalty) draft copied runs too, checked by speculative
        # sampling: the same distribution as sampling one token at a time (tests/test_suffix_sampled.py, chi-square).
        # RTX 3090, 512 tokens, top-p 0.95: edits 1.07x / 1.11x at temperature 0.7, 1.05x / 1.27x at 1.0; chat
        # 0.99-1.00x. KINDI_SUFFIX_SAMPLED=0 turns it off.
        self.suffix_sampled = (self.suffix and os.environ.get("KINDI_SUFFIX_SAMPLED", "1") != "0"
                               and hasattr(self.eng, "sample_tokens"))
        if self.suffix:
            self.log("Inkling: suffix drafting on (greedy%s requests)" % (" and sampled" if self.suffix_sampled else ""))
        repeat_available = getattr(self.eng, "repeat_checkpoint_available", None)
        repeat_mode = os.environ.get("KINDI_INKLING_REPEAT_LOGITS", "auto")
        repeat_selected = repeat_mode == "1" or (repeat_mode == "auto" and not self.spec)
        self.repeat_logits = (repeat_selected and repeat_available is not None
                              and repeat_available(automatic=repeat_mode == "auto"))
        if self.repeat_logits:
            self.log("Inkling: GPU exact-repeat checkpoint enabled")
        if os.environ.get("KINDI_INKLING_SELFCHECK", "1") != "0":
            self.selfcheck()

    # ---- prompt reading
    def _render(self, req, tools):
        from .inkling2_chat import render
        kw = req.get("chat_template_kwargs") or {}
        effort = kw.get("reasoning_effort", req.get("reasoning_effort"))
        if effort is None:
            effort = os.environ.get("KINDI_INKLING_EFFORT") or None
        if isinstance(effort, str):
            try:
                effort = float(effort)
            except ValueError:
                effort = effort.strip().lower()
        thinking = kw.get("enable_thinking", req.get("enable_thinking", True)) is not False
        text = render(self.path, req.get("messages") or [], tools=tools, enable_thinking=thinking,
                      reasoning_effort=effort)
        if not thinking and not tools:
            # thinking off: the reply starts in the text channel (the model writes no thought message at all). Not with
            # tools: a tool call is its own model message (<|message_model|>NAME<|content_invoke_tool_json|>...), so a
            # forced text channel would leave the model no way to call one (the template's effort 0 still applies)
            text += MESSAGE_MODEL + CONTENT_TEXT
        return text

    def _draft_path(self, man):
        c = self._draft_paths(man)
        return c[0] if c else None

    def _draft_paths(self, man):
        """the draft heads the server may use, best first: KINDI_INKLING_DRAFT (or the manifest's) alone; else a
        DFlash 2 folder (config.json + model.safetensors) next to the model, then a DSpark GGUF. The context plan
        takes the first that keeps 16K tokens of context (Engine._plan_chunk)."""
        p = os.environ.get("KINDI_INKLING_DRAFT") or man.get("draft_path")
        if p:
            return [p] if os.path.exists(p) else []
        d = os.path.dirname(os.path.abspath(self.path))
        out = [os.path.join(d, sub) for sub in ("dflash2", "Inkling-2-Mini-DFlash2")
               if os.path.isfile(os.path.join(d, sub, "model.safetensors"))][:1]
        try:
            hits = sorted(f for f in os.listdir(d) if f.startswith("dspark-") and f.endswith(".gguf"))
        except OSError:
            hits = []
        return out + [os.path.join(d, h) for h in hits[:1]]

    def _read(self, ids, want_logits, spec=False):
        """bring the engine to the end of ids, reusing what it holds; returns (greedy next token, logits of the last
        position or None, reused tokens)"""
        eng = self.eng
        repeat = self.repeat_prompt
        if repeat is not None and not spec and repeat[0] == ids and repeat[1] == want_logits:
            if eng.repeat_checkpoint(len(ids), save=False):
                self.cached = list(ids)
                return repeat[2], repeat[3], len(ids)
            self.cached = []  # the ordinary pre-last snapshot can recover after a failed restore
        self.repeat_prompt = None  # a different request can overwrite the shared global KV rows
        if self.cached and _lcp(self.cached, ids) == len(self.cached) and len(self.cached) < len(ids):
            start = len(self.cached)                       # the prompt continues the engine's tokens
        elif self.snap and _lcp(self.snap, ids) == len(self.snap) and len(self.snap) < len(ids):
            eng.restore(self.snap_state)                   # the prompt continues the last prompt
            start = len(self.snap)
        elif self.earlier_snap and _lcp(self.earlier_snap, ids) == len(self.earlier_snap) < len(ids):
            eng.restore(self.earlier_state)
            start = len(self.earlier_snap)
        else:
            self.earlier_snap = []
            self.earlier_state = None
            hit = self._best_parked(ids) if self.park_max else None
            if self.park_max:
                self._park_active(keep=hit[0] if hit else None)
            use_blocks = self.blocks is not None and not spec
            block_len = self.blocks.prefix_len(ids, len(ids) - 1) if use_blocks else 0
            if hit is not None and hit[2] >= block_len:
                start = self._unpark(*hit)
            elif use_blocks and block_len > 0:
                from .inkling2_convcache import restore_blocks
                t0 = time.time()
                blks = self.blocks.longest(ids, len(ids) - 1)
                if blks:
                    start = restore_blocks(eng, blks, self.blocks.B)
                    self.log("Inkling: restored %d tokens (%d blocks) from block cache (%.2f s)" % (
                        start, len(blks), time.time() - t0))
                else:
                    eng.reset()
                    start = 0
            else:
                if use_blocks:
                    self.blocks.longest(ids, len(ids) - 1)      # opens a fresh active conversation in the store
                eng.reset()
                start = 0
        self.cached = []                                   # (until the read is done)
        body, last = ids[start:-1], ids[-1]
        if body:
            busy = getattr(self, "_busy", None)
            if busy is not None:
                busy.update(cached=start, read=0)
            done = (lambda n: busy.update(read=n)) if busy is not None else None
            if spec:
                eng.ds_prefill(body, start, progress=done)  # (also fills the draft head's cache)
            elif self.blocks is not None and not getattr(eng, "edit_prefix", False):
                from .inkling2_convcache import capture_block, chain_keys
                B = self.blocks.B
                keys = chain_keys(ids[:-1], B)
                cur, read_done = start, 0
                for b in range(start // B, len(keys)):
                    if self.blocks.has(keys[b]):
                        continue
                    end = (b + 1) * B
                    seg = ids[cur:end]
                    cb = (lambda n, base=read_done: done(base + n)) if done is not None else None
                    eng.prefill(seg, cur, progress=cb, _prefix_only=True)
                    read_done += len(seg)
                    cur = end
                    self.blocks.put(keys[b], capture_block(eng, b, B), parent=keys[b - 1] if b else None)
                if cur < len(ids) - 1:
                    seg = ids[cur:len(ids) - 1]
                    cb = (lambda n, base=read_done: done(base + n)) if done is not None else None
                    eng.prefill(seg, cur, progress=cb, _prefix_only=True)
            else:
                read_body = getattr(eng, "prefill_body", eng.prefill)
                body_start = start
                # Leave a tail before the regular end snapshot.
                if getattr(eng, "edit_prefix", False):
                    batch = getattr(eng, "checkpoint_batch", eng.maxb)
                    prefix = (len(body) - 1) // batch * batch
                    if prefix and start + prefix >= 4096:
                        checkpoint_read = getattr(eng, "prefill_with_checkpoint", None)
                        if checkpoint_read is None:
                            read_body(body[:prefix], start, progress=done)
                            checkpoint = eng.snapshot("early")
                            body_start = start + prefix
                            body = body[prefix:]
                            done = (lambda n: busy.update(read=prefix + n)) if busy is not None else None
                        else:
                            checkpoint = checkpoint_read(body, start, prefix, progress=done)
                            body = ()
                        if checkpoint is not None:
                            self.earlier_state = checkpoint
                            self.earlier_snap = list(ids[:start + prefix])
                if body:
                    read_body(body, body_start, progress=done)
        else:
            eng.pos = start
        # the state before the last token is the one kept (engine.snapshot): a later prompt that continues ids[:-1],
        # including the same prompt again, goes back there and reads only its new tokens (at least the last one)
        self.snap_state, self.snap = eng.snapshot(), list(ids[:-1])
        if spec and want_logits:                           # sampled with the head (1.2): the row, taps on
            row = eng.ds_prefill_logits(last)
            greedy = int(np.argmax(row))
        elif spec:
            row, greedy = None, eng.ds_prefill([last])     # one token, as step() reads it
        elif want_logits:
            row = eng.forward_logits([last])[-1]
            greedy = int(np.argmax(row))
        else:
            row = None
            greedy = eng.step(last)
        self.cached = list(ids)
        if self.repeat_logits and not spec:
            if eng.repeat_checkpoint(len(ids), save=True):
                self.repeat_prompt = (list(ids), want_logits, greedy, None if row is None else row.copy())
            else:
                self.repeat_logits = False
                self.log("Inkling: GPU exact-repeat checkpoint unavailable")
        return greedy, row, start

    # ---- parked conversations
    def _best_parked(self, ids):
        """(entry, kind, length): the parked conversation that ids continues furthest. kind "end": ids starts with the
        tokens the engine held at the end of its reply; "prompt": with the prompt before the reply (the client wrote
        the assistant turn differently)"""
        best = None
        for e in self.parked:
            for kind, toks in (("end", e["tokens"]), ("prompt", e["snap"])):
                n = len(toks)
                if toks and n < len(ids) and _lcp(toks, ids) == n and (best is None or n > best[2]):
                    best = (e, kind, n)
        return best

    def _park_active(self, keep):
        """copy the engine's conversation to a host buffer before another one overwrites it"""
        eng = self.eng
        toks = self.cached
        if len(toks) < self.park_min or eng.pos != len(toks):
            return
        if any(e["tokens"] == toks for e in self.parked if e is not keep):
            return
        t0 = time.time()
        try:
            end = eng.park(len(toks))
            ringp, snap = None, []
            if self.snap and self.snap_state is not None and len(self.snap) < len(toks) and toks[:len(self.snap)] == self.snap:
                eng.restore(self.snap_state)                    # the engine is overwritten next: go back to the prompt's end
                ringp, snap = eng.park(len(self.snap), rings_only=True), list(self.snap)
        except Exception as e:  # noqa: BLE001 - parking is a convenience; the read goes on from scratch
            self.log("Inkling: could not park the conversation (%s)" % e)
            self.parked = []
            return
        ent = {"tokens": list(toks), "pos": len(toks), "end": end, "snap": snap, "ringp": ringp,
               "bytes": int(end.nbytes + (ringp.nbytes if ringp is not None else 0))}
        self.parked.insert(0, ent)
        while len(self.parked) > self.park_max or sum(e["bytes"] for e in self.parked) > self.park_mb << 20:
            if len(self.parked) <= 1 and sum(e["bytes"] for e in self.parked) <= self.park_mb << 20:
                break
            self.parked.pop()
        self.log("Inkling: parked a %d-token conversation (%.0f MB, %.2f s); %d parked" % (
            len(toks), ent["bytes"] / 2 ** 20, time.time() - t0, len(self.parked)))

    def _unpark(self, ent, kind, n):
        eng = self.eng
        t0 = time.time()
        eng.unpark(ent["end"], ent["pos"])
        if kind == "prompt":
            eng.unpark(ent["ringp"], len(ent["snap"]), rings_only=True)
        self.parked = [e for e in self.parked if e is not ent]
        self.log("Inkling: brought back a parked conversation, %d tokens (%s state, %.2f s)" % (n, kind, time.time() - t0))
        return n

    def _next(self, token, want_logits):
        if want_logits:
            row = self.eng.forward_logits([token])[-1]
            return int(np.argmax(row)), row
        return self.eng.step(token), None

    @staticmethod
    def _dist(row, temperature, top_p, top_k, min_p, penalty):
        """the sampler's distribution for one logits row: (token ids, probabilities); one token at temperature 0"""
        from .sampling import distribution, penalize
        w = 30.0 * max(temperature, 0.1)
        cand = np.flatnonzero(row >= row.max() - w).astype(np.int64)
        sc = row[cand].astype(np.float64)
        if cand.size > 256:
            keep = np.argpartition(sc, -256)[-256:]
            cand, sc = cand[keep], sc[keep]
        if penalty is not None:
            sc = penalize(cand, sc, penalty[0], penalty[1])
        if temperature <= 0:
            return cand[int(np.argmax(sc))][None], np.ones(1)
        return distribution(cand, sc, temperature, top_p, top_k, min_p)

    @staticmethod
    def _pick(greedy, row, temperature, top_p, top_k, rng, min_p, penalty):
        if row is None:
            return greedy
        idx, p = InklingBackend._dist(row, temperature, top_p, top_k, min_p, penalty)
        if temperature <= 0:
            return int(idx[0])
        return int(rng.choice(idx, p=p))

    def selfcheck(self):
        """before the first request: a greedy reply read twice from the start gives the same tokens, and going back
        to the end of the prompt (engine.snapshot / restore) after a reply longer than the sliding-window slack
        gives them again. A failure raises, so that the service restarts."""
        from .inkling2_chat import render
        ids = self.tok.encode(render(self.path, [{"role": "user", "content": "Count from one to ten in words."}],
                                     enable_thinking=False))
        n, eng = 24, self.eng

        def reply(first):
            out = [first]
            while len(out) < n:
                out.append(eng.step(out[-1]))
            return out
        eng.reset()
        eng.prefill(ids[:-1], 0)
        snap = eng.snapshot()
        a = reply(eng.step(ids[-1]))
        spare = getattr(eng, "maxb", 128)                  # the spare slots of a window ring
        if spare + 72 <= 200:
            for _ in range(200):                           # more than the spare slots
                eng.step(a[-1])
        else:
            eng.prefill([a[-1]] * (spare + 72))            # the same, read as one prompt (512 spare on AArch64)
        eng.restore(snap)
        b = reply(eng.step(ids[-1]))
        eng.reset()
        eng.prefill(ids[:-1], 0)
        row = eng.forward_logits([ids[-1]])[-1]           # the sampling path: the same first token
        eng.reset()
        self.cached, self.snap = [], []
        self.earlier_snap, self.earlier_state = [], None
        self.repeat_prompt = None
        ok = a == b and len(set(a)) > 3 and int(np.argmax(row)) == a[0]
        if not ok:
            raise RuntimeError("Inkling self-check failed: %s / %s (logits argmax %d)" % (a, b, int(np.argmax(row))))
        self.log("Inkling self-check: %r, the same after going back to the prompt's end" % self.tok.decode(a)[:60])

    # ---- one request
    def generate(self, K, req, cancel=None):
        from .config import DEFAULTS
        from .oai import check
        from .server import ContextOverflow, _looping
        cfg = K.cfg
        tools, _ = check(req, can_force=False)            # a forced call or a JSON schema gets a 400, not free text
        ids = self.tok.encode(self._render(req, tools))
        if not ids:
            raise ValueError("the Inkling-2 chat template produced an empty prompt")
        if len(ids) >= self.eng.ctx:
            raise ContextOverflow(len(ids), self.eng.ctx)
        if req.get("_kindi_check"):
            return
        g = lambda k, d: d if req.get(k) is None else req.get(k)  # noqa: E731
        dflt = lambda k: cfg[k] if str(cfg.get(k)) != DEFAULTS.get(k) else self.sampling[k]  # noqa: E731
        temperature = float(g("temperature", dflt("temperature")))
        top_p = float(g("top_p", dflt("top_p")))
        top_k = int(g("top_k", dflt("top_k")))
        min_p = float(g("min_p", dflt("min_p")))
        rp = float(g("repeat_penalty", cfg.get("repeat_penalty", 1.0)))
        rlast = int(g("repeat_last_n", cfg.get("repeat_last_n", 64)))
        want_logits = temperature > 0 or rp > 1.0
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or cfg["max_tokens"])
        max_new = max(1, min(max_new, self.eng.ctx - len(ids)))
        stop = req.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        repeat_stop = True if str(cfg.get("repeat_stop")) == DEFAULTS.get("repeat_stop") else bool(int(cfg["repeat_stop"]))
        parallel = parallel_calls(req)    # several calls unless the client sets parallel_tool_calls false
        seed = req.get("seed")
        rng = np.random.RandomState(seed if seed is not None else int(time.time() * 1000) % 2 ** 31)
        names = {(t.get("function") or t).get("name") for t in tools} if tools else set()
        reply = Reply(self.tok, names, stream_calls=bool(tools) and bool(req.get("_stream_tool_deltas")))
        started = time.time()
        K.busy.update(active=True, phase="prompt", prompt_tokens=len(ids), cached=0, read=0, generated=0,
                      started=started)
        K.stats["requests"] += 1
        generated, text, finish = [], "", "length"
        got = {"text": [], "reasoning": []}
        reuse = 0
        spec_it, fed, spec_st = None, [], {}
        try:
            # live read progress for /health: tokens of the prompt computed so far (reused ones not counted)
            self._busy = K.busy
            use_spec = self.spec and not want_logits
            head_samp = self.spec and want_logits and self.head_sampled
            greedy, row, reuse = self._read(ids, want_logits, spec=use_spec or head_samp)
            sfx = None
            if self.suffix and (not want_logits or self.suffix_sampled):
                from .suffix_draft import SuffixIndex
                sfx = SuffixIndex(ids, cost=INKLING_SUFFIX_COST)
            if head_samp:
                # sampled replies with the draft head (1.2): its drafts and copied runs checked by speculative
                # sampling (Engine.ds_sample_tokens), the same distribution as sampling one token at a time
                def dist(r, outs):
                    hist = ids + outs
                    pen = (rp, set(hist[-rlast:] if rlast > 0 else hist)) if rp > 1.0 else None
                    return self._dist(r, temperature, top_p, top_k, min_p, pen)
                pen0 = (rp, set(ids[-rlast:] if rlast > 0 else ids)) if rp > 1.0 else None
                first = self._pick(greedy, row, temperature, top_p, top_k, rng, min_p, pen0)
                fed, spec_st = [], {}
                spec_it = self.eng.ds_sample_tokens(first, max_new, dist, rng, k=self.spec_k, stats=spec_st, fed=fed,
                                                    suffix=sfx)
            elif want_logits and sfx is not None:
                # sampled replies (1.2): copied runs checked by speculative sampling, the same distribution as
                # sampling one token at a time (kindi.sampling.spec_accept); at most 3 drafts a pass
                def dist(r, outs):
                    hist = ids + outs
                    pen = (rp, set(hist[-rlast:] if rlast > 0 else hist)) if rp > 1.0 else None
                    return self._dist(r, temperature, top_p, top_k, min_p, pen)
                pen0 = (rp, set(ids[-rlast:] if rlast > 0 else ids)) if rp > 1.0 else None
                first = self._pick(greedy, row, temperature, top_p, top_k, rng, min_p, pen0)
                fed, spec_st = [], {}
                spec_it = self.eng.sample_tokens(first, max_new, sfx, dist, rng, stats=spec_st, fed=fed)
            elif use_spec:
                fed, spec_st = [], {}
                spec_it = self.eng.ds_tokens(greedy, max_new, k=self.spec_k, stats=spec_st, fed=fed, suffix=sfx)
            elif sfx is not None:
                fed, spec_st = [], {}
                spec_it = self.eng.suffix_tokens(greedy, max_new, sfx, stats=spec_st, fed=fed)
            K.busy.update(read=len(ids) - reuse, cached=reuse, phase="generating")
            prompt_done = time.time()
            for n in range(max_new):
                if cancel is not None and cancel.is_set():
                    finish = "stop"
                    break
                pen = (rp, set((ids + generated)[-rlast:] if rlast > 0 else ids + generated)) if rp > 1.0 else None
                if spec_it is not None:
                    token = next(spec_it, None)
                    if token is None:
                        break
                else:
                    token = self._pick(greedy, row, temperature, top_p, top_k, rng, min_p, pen)
                pieces = reply.feed(token)
                if reply.ended:
                    finish = "stop"
                    break
                generated.append(token)
                K.busy["generated"] = len(generated)
                if repeat_stop and len(generated) % 16 == 0 and _looping(generated):
                    self.log(self.name + ": the reply repeats a block of tokens; stopped (repeat_stop)")
                    finish = "stop"
                    break
                full = spec_it is None and self.eng.pos >= self.eng.ctx
                advance = spec_it is None and n + 1 < max_new and not full
                early_first = advance and n == 0 and reuse == len(ids) and not tools and not stop
                if advance and not early_first:
                    greedy, row = self._next(token, want_logits)
                    self.cached.append(token)
                hit = False
                for kind, part in pieces:
                    if kind == "tool_call":           # (a delta of a tool call being written; not text)
                        yield kind, part
                        continue
                    text += part
                    got[kind].append(part)
                    yield kind, part
                    hit = hit or bool(next((x for x in stop if x and x in text), None))
                if hit:
                    finish = "stop"
                    break
                if reply.calls and reply.kind == "between" and not parallel:
                    finish = "stop"           # one call per reply: the client set parallel_tool_calls false
                    break
                if parallel and len(reply.calls) > 1 and reply.kind == "between" and _key(reply.calls[-1]) in \
                        [_key(c) for c in reply.calls[:-1]]:
                    # a call that repeats an earlier one ends the reply. A call already streamed as deltas stays
                    # (the client has it); otherwise the repeat is dropped
                    if not reply.stream_calls:
                        reply.calls.pop()
                    self.log("Inkling: a call repeated an earlier one; stopped after the calls")
                    finish = "stop"
                    break
                if full:
                    break
                # Exact prompt replay already has the first token. Stream it before running the next step.
                if early_first:
                    if cancel is not None and cancel.is_set():
                        finish = "stop"
                        break
                    greedy, row = self._next(token, want_logits)
                    self.cached.append(token)
        finally:
            K.busy["active"] = False
            if spec_it is not None:
                spec_it.close()
                self.cached = list(ids) + fed               # the tokens whose K/V the engine holds
        elapsed = max(0.001, time.time() - prompt_done)
        calls = reply.calls if tools else []
        if reply.bad:
            self.log(self.name + ": a tool call did not parse: %r" % reply.bad[0][:200])
        if calls:
            finish = "tool_calls"
        K.stats["prompt_tokens"] += len(ids)
        K.stats["cached_tokens"] += reuse
        K.stats["completion_tokens"] += len(generated)
        self.log(self.name + ": prompt %d (%d reused, %.2f s), %d tokens at %.1f tok/s, %s" % (
            len(ids), reuse, prompt_done - started, len(generated), len(generated) / elapsed, finish))
        if spec_st.get("passes"):
            self.log(self.name + ": drafted %d, accepted %d in %d passes" % (
                spec_st["drafted"], spec_st["accepted"], spec_st["passes"]))
            if spec_st.get("sfx_passes") or "plain" in spec_st:
                self.log(self.name + ": suffix drafts %d, accepted %d in %d passes (%d plain steps)" % (
                    spec_st.get("sfx_drafted", spec_st["drafted"]), spec_st.get("sfx_accepted", spec_st["accepted"]),
                    spec_st.get("sfx_passes", spec_st["passes"]), spec_st.get("plain", 0)))
        yield "done", {"content": "".join(got["text"]).strip(), "tool_calls": calls,
                       "reasoning": "".join(got["reasoning"]).strip() or None, "finish": finish, "logprobs": None,
                       "usage": {"prompt_tokens": len(ids), "completion_tokens": len(generated),
                                 "total_tokens": len(ids) + len(generated),
                                 "prompt_tokens_details": {"cached_tokens": reuse}},
                       "timing": {"prompt_s": round(prompt_done - started, 2), "prompt_new_tokens": len(ids) - reuse,
                                  "gen_s": round(elapsed, 2), "gen_tok_s": round(len(generated) / elapsed, 2),
                                  "engine": "inkling"}}

    # ---- /health
    def health_extra(self):
        if self.blocks is None:
            return {}
        return {"conv_cache": self.blocks.health()}

    def drafting(self):
        """the official draft head on the GPU and/or suffix drafts (greedy requests), or off"""
        if not self.spec:
            if self.suffix:
                return {"enabled": True, "method": "suffix", "greedy_only": True}
            return {"enabled": False, "method": None}
        out = {"enabled": True, "method": "dspark-gpu", "k": self.spec_k, "greedy_only": True}
        if self.suffix:
            out["suffix"] = True
        return out
