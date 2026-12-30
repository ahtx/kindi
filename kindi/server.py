"""Kindi OpenAI-compatible server.\n\n  GET  /health                 status, live progress of the request being served, GPU memory\n  GET  /v1/models              the model and its real context (context_length, max_model_len, meta.n_ctx)\n  POST /v1/chat/completions    messages (+ tools) -> answer; stream=true for SSE; tool calls as OpenAI tool_calls;\n                               dry_run=true -> the exact prompt_tokens, no generation\n  POST /v1/tokenize            {"content": text} or {"messages": [...], "tools": [...]} -> count, tokens\n  POST /v1/detokenize          {"tokens": [...]} -> text\n  POST /v1/messages            the Anthropic Messages API on the same chat path (tools, thinking, streaming);\n                               /v1/messages/count_tokens counts the prompt (kindi/anthropic.py)\n  POST /v1/responses           the OpenAI Responses API on the same chat path (stateless; streaming supported)\n  GET  /sessions               chat sessions from state_dir/sessions (?status=&tag= filters); host-only\n  POST /sessions               create a session ({\"title\": ..., \"messages\": [{\"role\": ..., \"content\": ...}], ...})\n  GET  /sessions/<id>          one session with its messages; /sessions/<id>/export is raw markdown\n  POST /sessions/<id>/status   move a session through triage ({\"status\": \"open\"|\"needs-review\"|\"resolved\"})\n  POST /sessions/<id>/tags     add a tag ({\"tag\": \"...\"}); /sessions/<id>/read clears unread\n\nA prompt that does not fit is an HTTP 400 (code context_length_exceeded, OpenAI's wording) before the request waits\nfor the engine. A stream gets an SSE comment ": kindi progress {...}" every KINDI_KEEPALIVE_S (10) seconds while\nnothing else goes out; kindi_keepalive=true gives a non-streaming request spaces before its JSON. After each answer\nthe end-of-turn state is saved to disk in the background (turn_save, see cache.Turns).\n\nOne request at a time (one engine on one GPU); concurrent requests queue. Thinking is off unless the request sets\nchat_template_kwargs.enable_thinking (or top-level enable_thinking); a stream then carries the thinking as\ndelta.reasoning_content. thinking_budget_tokens (or thinking_budget) caps it: at the budget the server closes the\nthinking itself and the model goes on to answer. temperature 0 = greedy (token-exact with llama.cpp in the exact head\nmode)."""
import asyncio
import codecs
import concurrent.futures
import json
import os
import threading
import time
import uuid

import numpy as np

from . import COMMIT, __version__, apierr, chat, gputel, identity
from .api import responses as responses_api
from . import cachestats
from .cache import Cancelled, Runner
from .constrained import STRUCTURED_TYPES, is_structured
from .engine import EOS
from .oai import RequestError, parallel_calls
from .sampling import Sampler


THINK_CLOSE = "\n\nI have thought enough; time to act.\n</think>\n\n"

# while a long prompt is read nothing else is sent: an SSE comment this often keeps the stream alive and tells the
# client how far the read is (Node's fetch, which pi uses, drops a body that is silent for 300 s)
KEEPALIVE_S = float(os.environ.get("KINDI_KEEPALIVE_S", "10"))


class ContextOverflow(OverflowError):
    """The prompt does not fit the context. The message is OpenAI's wording: client libraries (litellm, which the
    terminus-2 agent harness uses, and the OpenAI SDKs) recognise it as a context-window error and shorten the
    conversation in place of sending the same request again."""

    def __init__(self, n, ctx, reserve=1):
        self.n, self.ctx = int(n), int(ctx)
        OverflowError.__init__(self, "This model's maximum context length is %d tokens. However, your messages "
                               "resulted in %d tokens (%d are needed for the reply to start). Please reduce the length "
                               "of the messages." % (self.ctx, self.n, self.n + reserve))


def _response_format_schema(response_format):
    """The JSON schema inside a json_schema response_format, or None.

    Accepts the OpenAI wrapper {"type": "json_schema", "json_schema": {"name": ...,
    "schema": {...}}} and the bare {"schema": {...}} shape; a json_schema payload
    whose keys are not the wrapper is taken as the schema itself.
    """
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        return None
    if isinstance(js.get("schema"), dict):
        return js["schema"]
    if set(js) <= {"schema", "name", "strict"}:
        return None
    return js


def _response_format_grammar(response_format, req=None):
    """Build the decode grammar for a response_format (validation compiled it already)."""
    parked = req.get("_grammar") if isinstance(req, dict) else None
    if parked is not None:
        return parked
    from .jsongrammar import grammar_from_schema, json_object_grammar

    if response_format.get("type") == "json_object":
        return json_object_grammar()
    if response_format.get("type") == "grammar":
        from .gbnf import Grammar

        return Grammar.from_string(response_format.get("grammar") or "")
    return grammar_from_schema(_response_format_schema(response_format))


def _oai_check(req, can_force):
    """oai.check without its response_format refusal: this server constrains that field itself."""
    from . import oai
    return oai.check({k: v for k, v in req.items() if k != "response_format"}, can_force=can_force)


def _validate_response_format(req):
    """Validate the request-level response_format contract before the engine runs.

    The grammar is compiled here and parked on the request, so generation reuses the
    automaton instead of paying for the same compilation twice. A refusal is a 400
    naming response_format; it never reaches the prompt cache.
    """
    response_format = req.get("response_format")
    if response_format is None:
        return
    if os.environ.get("KINDI_RESPONSE_FORMAT", "") == "ignore":
        req.pop("response_format")          # the documented switch for clients that always send the field
        return
    if not isinstance(response_format, dict):
        raise RequestError("response_format must be an object", param="response_format")
    rtype = response_format.get("type")
    if not isinstance(rtype, str):
        raise RequestError("response_format.type must be a string", param="response_format")
    if rtype == "text":
        return
    if rtype not in STRUCTURED_TYPES:
        raise RequestError(
            "structured output (response_format type %r) is not supported; use text, "
            "json_object, json_schema or grammar" % rtype, param="response_format")
    if req.get("tools"):
        raise RequestError("tools are not supported together with structured output",
                           param="response_format")
    if rtype == "grammar":
        grammar_text = response_format.get("grammar")
        if not isinstance(grammar_text, str) or not grammar_text.strip():
            raise RequestError(
                "a grammar response_format needs a non-empty \"grammar\" string (GBNF)",
                param="response_format")
        from .gbnf import Grammar

        try:
            req["_grammar"] = Grammar.from_string(grammar_text)
        except ValueError as e:
            raise RequestError("invalid grammar: %s" % e, param="response_format")
    elif rtype == "json_schema":
        schema = _response_format_schema(response_format)
        if schema is None:
            raise RequestError("json_schema must be an object with a \"schema\" object",
                               param="response_format")
        from .jsongrammar import grammar_from_schema

        try:
            req["_grammar"] = grammar_from_schema(schema)
        except ValueError as e:
            raise RequestError("invalid JSON schema: %s" % e, param="response_format")


def _looping(gen, min_span=240):
    """True when the last tokens are one block of 4..256 tokens repeated (at least 4 times and min_span tokens):\n    a model stuck in a loop. Short legitimate repeats (table rules, a few identical lines) stay below it."""
    n = len(gen)
    for P in range(4, 257):
        reps = max(4, -(-min_span // P))
        if P * reps > n:
            break
        tail = gen[n - P:]
        if all(gen[n - (k + 1) * P:n - k * P] == tail for k in range(1, reps)):
            return True
    return False



def _two_cards():
    """Gemma 4 in tensor parallel: KINDI_G4_TP=1 always, 0 never; auto (the default) when exactly two GPUs of the
    same kind are visible"""
    mode = os.environ.get("KINDI_G4_TP", "auto")
    if mode in ("0", "1"):
        return mode == "1"
    try:
        import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
        if n != 2:
            return False
        names = [cp.cuda.runtime.getDeviceProperties(i)["name"] for i in range(2)]
        return names[0] == names[1]
    except Exception:
        return False

def slots_ignored(variant, has_slots, env=None):
    """the start-up line when KINDI_SLOTS (or --slots) asks for more than one decode slot and the engine has none
    (#89: the setting did nothing, silently); None when nothing was asked or the engine has slots"""
    env = os.environ if env is None else env
    try:
        n = int(env.get("KINDI_SLOTS", "1") or 1)
    except ValueError:
        return None
    if n <= 1 or has_slots:
        return None
    return "KINDI_SLOTS=%d ignored: the %s engine has no decode slots (one request at a time)" % (n, variant)


def _text_match(owner, T, cache, tok):
    """the prompt with its cached prefix found by text (kindi/textmatch.py): cache (a Runner or a G4Cache) holds
    .tokens and .parked; T when off or nothing to find"""
    from . import textmatch
    cands = [getattr(cache, "tokens", None)] + [P.get("tokens") for P in getattr(cache, "parked", None) or []
                                                 if isinstance(P, dict)]
    return textmatch.apply(owner, T, [c for c in cands if c], tok, log=getattr(owner, "log", None))


def _pack_source(pack, man):
    """the pack's source GGUF path where it exists (its "model_path", the pack folder, or the installer's models folder
    beside the packs folder); else a path in the pack folder (so an mmproj is looked for there)"""
    name = man.get("source_file") or "model.gguf"
    cands = [man.get("model_path"), os.path.join(pack, name),
             os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(pack))), "models", name)]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return os.path.join(pack, name)


def _on_card(K):
    """the server's engine runs on a card. CuPy can be importable on a CPU run: the Windows package always carries it,
    and with no card visible the engine falls back to the CPU (engine._no_gpu); /health then must not ask CuPy for
    card memory (cudaErrorNoDevice, found by the Windows feature matrix)"""
    if getattr(K, "cp", None) is None or os.environ.get("KINDI_DEVICE", "gpu") == "cpu":
        return False
    eng = getattr(K, "eng", None)
    return not (eng is not None and type(eng).__module__.endswith(".cpu"))


class Kindi(object):
    """Engine + tokenizer + cache + sampler, shared by the HTTP layer and `kindi chat`."""

    def __init__(self, cfg, log=print):
        try:
            import cupy as cp
        except ImportError:              # a CPU-only host (KINDI_DEVICE=cpu)
            cp = None
        from .engine import make_engine
        from .tokenizer import Tok
        self.cp, self.cfg, self.log = cp, cfg, log
        pack = cfg["pack"]
        if not os.path.exists(os.path.join(pack, "kindi_pack.json")):
            raise SystemExit("kindi: no model pack at %s - run: kindi convert <model.gguf>" % pack)
        man = json.load(open(os.path.join(pack, "kindi_pack.json")))
        self.pack_id = (man.get("source_sha256") or "pack")[:12]
        self.native = man.get("backend") == "kindi_gemma4"
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0, "read": 0, "generated": 0,
                     "started": 0.0}
        self.nanbeige = None
        if man.get("backend") == "kindi_nanbeige":        # llama-arch K/I-quant GGUF (Nanbeige 4.3 33B)
            from .nanbeige_gen import NanbeigeBackend
            self.variant = "nanbeige"
            self.nanbeige = NanbeigeBackend(man, cfg, log=log)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_dense":         # Llama 3.x, Qwen2, Qwen3 (kindi/dense_gen.py)
            from .dense_gen import DenseBackend
            self.variant = "dense"
            self.nanbeige = DenseBackend(man, cfg, log=log)       # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_kq":            # BPE models on the Nanbeige kernels (MiniCPM5, LFM3)
            from .kq_gen import KQBackend
            self.variant = "kq"
            self.nanbeige = KQBackend(man, cfg, log=log)          # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_qwen4exp":      # Qwen3.8-Flash-Next (the qwen4exp card engine)
            from .qwen4exp_cli import check_shards
            check_shards(man)
            from .fingerprint import fast_path_gate
            fast_path_gate(man, log=log)         # a file without a reference that is not verified: the exact path
            from .qwen4exp_gen import FlashNextBackend
            self.variant = "flashnext"
            self.nanbeige = FlashNextBackend(man, cfg, log=log)   # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_lightning":     # Nemotron-H MoE GGUF (Nemotron 3.5 Lightning 30B-A3B)
            from .lightning_gen import LightningBackend
            self.variant = "lightning"
            self.nanbeige = LightningBackend(man, cfg, log=log)   # (the same backend interface as Nanbeige's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_arc":           # Qwen3.8-27B / Qwen3.6-35B-A3B / Ornith on the Arc engine
            from .arc.backend import ArcBackend
            self.variant = "arc"
            self.nanbeige = ArcBackend(man, cfg, log=log)         # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_vulkan":        # Ternary-Bonsai on the Vulkan engine (experimental)
            from .vk.backend import VulkanBackend
            self.variant = "vulkan"
            self.nanbeige = VulkanBackend(man, cfg, log=log)      # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_arc_inkling":   # Inkling 2 Mini on the Intel Arc engine (kindi/arc/inkling.py)
            from .arc.inkserve import backend as arc_inkling
            self.variant = "inkling2"
            self.nanbeige = arc_inkling(man, cfg, log=log)        # (InklingBackend over the Arc engine)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_inkling2":      # Inkling 2 Mini (looped MoE; kindi/inkling2.py)
            from .inkling2_gen import InklingBackend
            self.variant = "inkling2"
            self.nanbeige = InklingBackend(man, cfg, log=log)     # (the same backend interface as Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif self.native:
            from .gemma4 import Engine as NativeEngine
            from .gemma4_tokenizer import Tok as GemmaTok
            self.variant = "gemma4"
            self.model_path = man["model_path"]
            man["pack_path"] = pack
            self.tok = GemmaTok(self.model_path)
            if _two_cards():
                from .gemma4_tp import TPEngine as NativeEngine
            self.eng = NativeEngine(man, ctx=cfg["ctx"], log=log)
            from .gemma4_cache import G4Cache
            self.g4cache = G4Cache(self.eng, log=log)
            self.runner = None
            self.sample = None
        else:
            self.variant = chat.template_variant(pack)      # qwen35 (2B/4B/9B) or bonsai27 (the 27B template)
            tandem = str(cfg.get("tandem", "off") or "off").strip().lower().replace("_", "-")
            clusters = None
            if tandem == "off":
                cl_path = os.path.join(pack, "head_clusters.npz")
                if os.path.exists(cl_path):
                    clusters = dict(np.load(cl_path))
            from . import lora as _lora
            self.eng = make_engine(pack, ctx=cfg["ctx"], clusters=clusters, log=log,
                                   lora=_lora.resolve(cfg.get("lora", ""), pack, log=log), tandem=tandem,
                                   cpu_layers=cfg.get("tandem_cpu_layers"), gpu=cfg.get("tandem_gpu"))
            self.tok = Tok(self.eng.vocab, os.path.join(pack, "merges.txt"))
            self.vision = self._load_vision(man, cfg, tandem, log)
            if tandem != "off":
                from .tandem import TandemRunner
                self.runner = TandemRunner(self.eng, log=log, progress=self.busy)
            else:
                self.runner = Runner(self.eng, cfg, self.pack_id, log, progress=self.busy)
            self.sample = Sampler(self.eng)
        # The dense and Gemma 4 paths implement constrained sampling. Lightning and Nanbeige
        # still need a token filter in their backend adapters; until then the route refuses
        # structured output for them instead of silently returning unconstrained text.
        if self.variant != "dense":                   # KINDI_KVQ: the dense engine only (kindi/kvq.py)
            from . import kvq as _kvq
            _kvq.ignored(self.variant, log=log)
        self.supports_json_grammar = self.variant in ("qwen35", "bonsai27", "gemma4")
        self.lock = threading.RLock()        # reentrant: a background request runs waiting chat requests inside its own turn
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        self.t0 = time.time()
        self.slot_views = None
        if getattr(self.eng, "slots", None) is not None:
            self._make_slots(cfg, log)
        else:
            note = slots_ignored(self.variant, False)
            if note:
                log(note)

    def _load_vision(self, man, cfg, tandem, log):
        """(1.3) the vision tower of a Qwen3.5 / Bonsai pack (kindi/vision/serve.py): KINDI_MMPROJ, the pack's
        "mmproj", or the one mmproj file of the model's width beside the source GGUF (else in the pack folder);
        None: text only (as before).
        The engine reads image rows through feed_row and multimodal rope rows (rope_slots); one without them (the
        tandem and plan engines) stays text only."""
        if tandem != "off" or not (hasattr(self.eng, "feed_row") and hasattr(self.eng, "rope_slots")):
            return None
        from .vision import serve as _vs
        src = _pack_source(cfg["pack"], man)
        dev = "cpu" if self.cp is None or type(self.eng).__module__.endswith(".cpu") else "cuda:0"
        return _vs.load_for(src, man, device=dev, ctx=int(cfg["ctx"]),
                            width=(man.get("dimensions") or {}).get("width"), log=log)

    # ------------------------------------------------------------------ decode slots (F7, kindi/slots.py)
    def _make_slots(self, cfg, log):
        """one view of this server per slot: its own engine facade, prompt cache, progress and lock; the views share
        the stats. A request takes a free view (acquire) and runs generate on it."""
        import copy
        from .slots import Batcher, Slot
        from .cache import _ram_bytes
        ss = self.eng.slots
        self.batcher = Batcher(ss)
        c2 = dict(cfg)
        budget = int(cfg.get("checkpoint_budget_mb") or 0) or _ram_bytes() // 5 // 2 ** 20
        c2["checkpoint_budget_mb"] = max(64, budget // ss.n)
        views = []
        for k in range(ss.n):
            v = copy.copy(self)
            v.slot, v.slot_views = k, None
            v.eng = Slot(ss, self.batcher, k)
            v.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0, "read": 0, "generated": 0,
                      "started": 0.0}
            v.runner = Runner(v.eng, c2, self.pack_id, log, progress=v.busy)
            v.sample = Sampler(v.eng)
            v.lock = threading.RLock()
            v.last_used = 0.0
            views.append(v)
        self.slot_views, self.slot_free = views, list(views)
        self.slot_cv = threading.Condition()
        log("decode slots: %d requests at a time; drafting (KINDI_SPEC, the MTP head, DSpine) is off with slots" % ss.n)

    def acquire(self, req):
        """the view a request runs on: this server (one slot), or a free slot; the slot that served the same
        conversation (session) last is preferred, since its prompt cache holds it, then the lowest free slot"""
        if getattr(self, "slot_views", None) is None:
            return self
        session = req.get("_kindi_session") or req.get("kindi_session") or req.get("user")
        with self.slot_cv:
            while not self.slot_free:
                self.slot_cv.wait()
            pick = None
            if session:
                pick = next((v for v in self.slot_free if v.runner.session == session), None)
            if pick is None:
                # the lowest free slot: a batched pass covers slots 0 .. the highest writing one, so low slots keep
                # the passes small
                pick = min(self.slot_free, key=lambda v: v.slot)
            self.slot_free.remove(pick)
            return pick

    def release(self, v):
        if v is self:
            return
        v.eng.release()
        with self.slot_cv:
            v.last_used = time.time()
            self.slot_free.append(v)
            self.slot_cv.notify()

    def head_mode(self):
        """exact | fast: the state file (written by `kindi head`) wins over the config."""
        try:
            v = open(os.path.join(self.cfg["state_dir"], "head_mode")).read().strip().lower()
            if v in ("exact", "fast"):
                return v
        except OSError:
            pass
        return self.cfg["head"]

    def head_active(self):
        """the head that runs: "fast" only when the engine has a fast head (the 27B, Nanbeige and the CPU engine have none)"""
        m = self.head_mode()
        if m == "fast" and getattr(self.eng, "hsl", None) is None and getattr(self.eng, "fast_centroids", None) is None:
            return "exact"
        return m

    def _pick(self, nxt, temperature, top_p, top_k, rng, min_p=0.0, penalty=None, allowed=None):
        """the next token: already drawn by speculative sampling, or sampled now"""
        ps = getattr(self.eng, "spec_presampled", None)
        if ps is not None:
            self.eng.spec_presampled = None
            return ps
        return self.sample(nxt, temperature, top_p, top_k, rng, min_p, penalty, allowed=allowed)

    def _g4_text(self,token):
        return self.tok.decode_bytes(token).decode("utf-8","replace")

    def _g4_call_token(self,logits,grammar,gst,temperature,top_p,top_k,rng):
        """the next token inside a tool call: the best candidates that keep the call syntax valid. The search widens
        (64, 1,024, 8,192 candidates) until one fits; if none fits, the free choice stands and the parser decides."""
        for width in (64,1024,8192):
            width=min(width,logits.size)
            idx=self.cp.argpartition(logits,-width)[-width:]
            cand=self.cp.asnumpy(idx).astype(np.int64,copy=False); sc=self.cp.asnumpy(logits[idx]).astype(np.float64)
            order=np.argsort(-sc); cand,sc=cand[order],sc[order]
            keep=[i for i,c in enumerate(cand) if int(c) not in self.tok.stop_ids
                  and grammar.advance(gst,self._g4_text(int(c))) is not None]
            if keep:
                cand,sc=cand[keep],sc[keep]
                if temperature<=0: return int(cand[0])
                return Sampler._pick(cand,sc,temperature,top_p,top_k,rng)
        return int(self.cp.argmax(logits).item())

    def _g4_json_token(self,logits,grammar,gstate,temperature,top_p,top_k,rng):
        """The next token inside a structured-output reply: the best grammar-legal one,
        from the full vocabulary, so the finished reply parses against the schema by
        construction (the same allowed-set rule as the dense path)."""
        if not hasattr(self,"_grammar_texts"):
            self._grammar_texts=[self.tok.decode_bytes(i).decode("utf-8","replace") for i in range(len(self.tok.tokens))]
        allowed=grammar.vocab_allowed(gstate,self._grammar_texts)
        if grammar.done(gstate):
            allowed=np.concatenate([allowed,np.array(sorted(self.tok.stop_ids),dtype=np.int64)])
        if allowed.size==0:
            raise RuntimeError("structured-output grammar allowed no token")
        scores=self.cp.asnumpy(logits)[allowed]
        if temperature<=0: return int(allowed[int(np.argmax(scores))])
        return Sampler._pick(allowed,scores.astype(np.float64),temperature,top_p,top_k,rng)

    def _generate_gemma(self,req,cancel=None):
        from .gemma4_chat import render as render_gemma
        from . import gemma4_tools
        cfg=self.cfg; messages=gemma4_tools.prepare_messages(req.get("messages") or [])
        from . import oai
        tools,_=_oai_check(req,can_force=False)       # #38: a forced call or a JSON schema gets a 400, not free text
        kw=dict(req.get("chat_template_kwargs") or {})
        kw["enable_thinking"]=bool(kw.get("enable_thinking",req.get("enable_thinking",False)))
        kw["conversational_mode"]=bool(kw.get("conversational_mode",False))
        if is_structured(req.get("response_format") or {}):
            kw["enable_thinking"]=False       # a structured reply is the whole reply
        prompt=render_gemma(self.model_path,messages,tools,kw,True)
        jgrammar=jstate=None
        rf=req.get("response_format") or {}
        if is_structured(rf):
            jgrammar=_response_format_grammar(rf, req); jstate=jgrammar.start()
            thinking_open=False     # a structured reply is the whole reply: it never enters a thought channel
        else:
            thinking_open=prompt.endswith(gemma4_tools.THINK_OPEN+"thought\n")   # after a tool response, thinking on
        sorter=gemma4_tools.Stream(thinking_open)
        ids=self.tok.encode(prompt)
        if not ids: raise ValueError("Gemma 4 chat template produced an empty prompt")
        if len(ids)>=self.eng.ctx:
            raise ContextOverflow(len(ids),self.eng.ctx)
        if req.get("_kindi_check"): return ids            # check_prompt(): the prompt is valid, nothing to run
        ids=_text_match(self,ids,getattr(self,"g4cache",None),self.tok)
        self.eng.shortlist=cfg["fast_clusters"] if self.head_mode()=="fast" and self.eng.fast_centroids is not None else 0
        max_new=int(req.get("max_tokens") or req.get("max_completion_tokens") or cfg["max_tokens"])
        max_new=max(1,min(max_new,self.eng.ctx-len(ids)))
        temperature=float(req.get("temperature",cfg["temperature"]))
        top_p=float(req.get("top_p",cfg["top_p"])); top_k=int(req.get("top_k",cfg["top_k"]))
        # OpenAI logprobs: the model's own distribution (the logits at temperature 1), as llama.cpp reports it
        want_lp=bool(req.get("logprobs")); n_lp=max(0,min(20,int(req.get("top_logprobs") or 0)))
        lp_out=[] if want_lp else None
        seed=req.get("seed")
        rng=np.random.RandomState(seed if seed is not None else int(time.time()*1000)%2**31)
        stop=req.get("stop") or []
        if isinstance(stop,str): stop=[stop]
        self.eng.reset()
        started=time.time()
        self.busy.update(active=True,phase="prompt",prompt_tokens=len(ids),cached=0,read=0,generated=0,started=started)
        self.stats["requests"]+=1
        self.log("Gemma 4 request: %d prompt tokens (max %d new)"%(len(ids),max_new))
        try:
            batch_size=max(1,min(512,int(os.environ.get("KINDI_G4_PREFILL_BATCH","512"))))   # the KV ring takes 512 at once
            end_prompt=len(ids)-1
            pos=self.g4cache.prepare(ids)                  # positions already on the card (the prompt cache)
            self.busy["cached"]=pos
            while pos<end_prompt:
                if cancel is not None and cancel.is_set():
                    self.busy["active"]=False; return
                end=min(end_prompt,pos+batch_size)
                if end-pos>1:
                    self.eng.forward_batch(ids[pos:end],pos)
                else:
                    self.eng.forward(ids[pos],pos,logits=False)
                self.g4cache.advanced(ids[:end],checkpoint=True)
                pos=end;self.busy["read"]=pos
            if cancel is not None and cancel.is_set():
                self.busy["active"]=False;return
            logits=self.eng.forward(ids[-1],len(ids)-1,logits=True)
            self.g4cache.advanced(ids,checkpoint=True)
            self.busy["read"]=len(ids)
            prompt_done=time.time()
            self.busy["phase"]="generating"
            decoder=codecs.getincrementaldecoder("utf-8")(errors="replace")
            content=[]; generated=[]; finish="length"; text=""
            # inside a tool call, only tokens that keep the call syntax valid are sampled (as llama.cpp's grammar does)
            grammar=gemma4_tools.CallGrammar([(t.get("function") or t).get("name") for t in tools]) if tools else None
            call_open=self.tok.ids.get(gemma4_tools.CALL_OPEN)
            parallel=parallel_calls(req)      # several calls unless the client sets false; a repeated call ends the reply
            gst=None; seen=0; repeated=False
            for n in range(max_new):
                if cancel is not None and cancel.is_set():
                    finish="stop"; break
                if jgrammar is not None:
                    token=self._g4_json_token(logits,jgrammar,jstate,temperature,top_p,top_k,rng)
                elif gst is not None:
                    token=self._g4_call_token(logits,grammar,gst,temperature,top_p,top_k,rng)
                elif temperature<=0:
                    token=int(self.cp.argmax(logits).item())
                else:
                    if top_k>0 and top_k<logits.size:
                        shortlist=self.cp.argpartition(logits,-top_k)[-top_k:]
                        scores=self.cp.asnumpy(logits[shortlist])
                        candidates=self.cp.asnumpy(shortlist).astype(np.int64,copy=False)
                    else:
                        scores=self.cp.asnumpy(logits)
                        candidates=np.arange(scores.size,dtype=np.int64)
                    token=Sampler._pick(candidates,scores,temperature,top_p,top_k,rng)
                if token in self.tok.stop_ids:
                    finish="stop"; break
                if want_lp:
                    lz=logits.astype(self.cp.float32); m=lz.max()
                    lse=float((m+self.cp.log(self.cp.exp(lz-m).sum())).item())
                    ent={"token":self._g4_text(token),"id":int(token),"logprob":float(lz[token].item())-lse}
                    if n_lp:
                        ti=self.cp.argpartition(-lz,n_lp)[:n_lp]; tv=self.cp.asnumpy(lz[ti]); ti=self.cp.asnumpy(ti)
                        ent["top_logprobs"]=[{"token":self._g4_text(int(ti[j])),"id":int(ti[j]),"logprob":float(tv[j])-lse}
                                             for j in np.argsort(-tv)]
                    lp_out.append(ent)
                generated.append(token); self.busy["generated"]=len(generated)
                if n+1<max_new:      # queue the next step first: the text work below runs while the GPU computes it
                    logits=self.eng.forward(token,len(ids)+n); self.g4cache.append(token)
                piece=decoder.decode(self.tok.decode_bytes(token))
                text+=piece
                if jgrammar is not None:
                    advanced=jgrammar.advance(jstate,self._g4_text(token))
                    if advanced is None:
                        raise RuntimeError("structured-output grammar rejected a token it had allowed")
                    jstate=advanced
                hit=next((x for x in stop if x and x in text),None)
                if hit:
                    text=text[:text.index(hit)]; finish="stop"; break
                if piece:
                    content.append(piece)
                    for kind,part in sorter.feed(piece):
                        # with tools, the text goes out once, parsed, at the end: a client never sees call markup
                        if kind=="text" and tools: continue
                        yield kind,part
                if grammar is not None:
                    if gst is None:
                        if token==call_open: gst=grammar.start()
                    else:
                        gst=grammar.advance(gst,self._g4_text(token))
                        if grammar.done(gst):
                            gst=None
                            if not parallel:               # one call per reply: the client set parallel_tool_calls false
                                finish="stop"; break
                            keys=[(c["function"]["name"],c["function"]["arguments"])
                                  for c in gemma4_tools.split_reply((gemma4_tools.THINK_OPEN+"thought\n" if thinking_open else "")
                                                                   +"".join(content))[2]]
                            if len(keys)>seen and len(set(keys))<len(keys):
                                repeated=True; finish="stop"; break   # a call that repeats an earlier one ends the reply
                            seen=len(keys)
            self.busy["active"]=False
        except BaseException:
            self.busy["active"]=False
            raise
        elapsed=max(0.001,time.time()-prompt_done)
        self.stats["prompt_tokens"]+=len(ids)
        self.stats["cached_tokens"]+=self.busy.get("cached",0)
        self.stats["completion_tokens"]+=len(generated)
        self.log("Gemma 4 done: %d tokens in %.1fs (%.1f tok/s, %s)"%
                 (len(generated),elapsed,len(generated)/elapsed,finish))
        raw=(gemma4_tools.THINK_OPEN+"thought\n" if thinking_open else "")+"".join(content)
        reply,reasoning,calls=gemma4_tools.split_reply(raw)
        if not tools and calls: reply,calls=raw.strip(),[]
        if repeated:                       # the repeat itself is dropped
            keep,keys=[],set()
            for c in calls:
                k=(c["function"]["name"],c["function"]["arguments"])
                if k not in keys: keys.add(k); keep.append(c)
            calls=keep
            self.log("Gemma 4: a call repeated an earlier one; stopped after the calls")
        if tools and not calls and gemma4_tools.CALL_CLOSE in raw:
            self.log("Gemma 4: call markup but no call parsed; the reply starts %r"%raw[:160])
        if calls: finish="tool_calls"
        if tools and reply: yield "text",reply
        yield "done",{"content":reply,"tool_calls":calls,"reasoning":reasoning,"finish":finish,"logprobs":lp_out,
          "usage":{"prompt_tokens":len(ids),"completion_tokens":len(generated),"total_tokens":len(ids)+len(generated),
                   "prompt_tokens_details":{"cached_tokens":self.busy.get("cached",0)}},
          "timing":{"prompt_s":round(prompt_done-started,2),"prompt_new_tokens":len(ids),
                    "gen_s":round(elapsed,2),"gen_tok_s":round(len(generated)/elapsed,2)}}

    def check_adapter(self, req):
        """a request's LoRA adapter (Flash-Next / A3B backend): ValueError (HTTP 400) for an unknown one"""
        f = getattr(self.nanbeige, "adapter_for", None)
        if f is not None:
            f(req)
        elif req.get("adapter") not in (None, "base", "none"):
            raise ValueError("adapter %r: this model's engine has no per-request adapters" % req.get("adapter"))

    def adapters(self):
        bank = getattr(self.nanbeige, "lora", None)
        if bank is None:
            return None
        return {"loaded": bank.names(), "active": bank.active, "scale": bank.active_scale,
                "default": self.nanbeige.lora_default[0]}

    def check_prompt(self, req):
        """Renders and counts the prompt of a request without the GPU or the lock, and returns its token ids. Raises
        ContextOverflow (the prompt does not fit the context) or ValueError (the prompt is not valid), so that a
        request gets an HTTP 400 at once: before the first byte of a stream, and before it waits for the engine.
        A backend (Flash-Next, Lightning, Nanbeige, Inkling) keeps per-request state in its generate(), so its check
        waits for the engine lock: a second request (opencode's title request beside its main one) then waits
        for the first instead of breaking it."""
        if self.nanbeige is not None:
            with self.lock:
                return self._check_prompt(req)
        return self._check_prompt(req)

    def _check_prompt(self, req):
        g = self.generate(dict(req, _kindi_check=True))
        try:
            while True:
                next(g)
        except StopIteration as e:
            return list(e.value or [])

    def encode_text(self, text, special=True):
        """the token ids of plain text (no chat template)"""
        try:
            return list(self.tok.encode(text, add_bos=special))     # SentencePiece tokenizers (Nanbeige)
        except TypeError:
            return list(self.tok.encode(text))

    def decode_ids(self, ids):
        dec = getattr(self.tok, "decode", None)
        if dec is not None:
            return dec([int(i) for i in ids])
        return b"".join(self.tok.decode_bytes(int(i)) for i in ids).decode("utf-8", "replace")

    def after_turn(self, locked=False):
        """after a request has been answered, on the engine thread: queue the end-of-turn state for disk.
        locked: the caller holds self.lock already (the stream generator)."""
        r = getattr(self, "runner", None)
        if r is None or not hasattr(r, "turn_end") or getattr(self, "slot_views", None):
            return                                   # (decode slots: each slot saves its turn before it is freed)
        if locked:
            r.turn_end()
        else:
            with self.lock:
                r.turn_end()

    def drafting(self):
        """speculative drafting, for /health (Kindi Bridge shows it): on or off, the method, and the last request's
        drafts and how many were accepted"""
        last = getattr(self, "last_spec", None)
        out = {"enabled": False, "method": None, "drafter": None, "last": None}
        if self.nanbeige is not None and hasattr(self.nanbeige, "drafting"):
            out.update(self.nanbeige.drafting())
        elif self.nanbeige is not None:
            m = [n for n, on in (("lookup", int(self.cfg.get("lookup") or 0) > 0),
                                 ("mtp", bool(self.cfg.get("mtp_head")))) if on]
            out.update(enabled=bool(m), method="+".join(m) or None)
        elif getattr(self.eng, "arm_lookup_enabled", lambda: False)():
            out.update(enabled=True, method="arm-lookup")
        elif not self.native and hasattr(self.eng, "spec_begin"):
            mode = os.environ.get("KINDI_SPEC", "0")
            if mode not in ("0", "", "off"):
                dr = getattr(self.eng, "drafter", None)
                out.update(enabled=True, method=getattr(self.eng, "spec_mode", None) or mode,
                           drafter=getattr(getattr(dr, "eng", None), "pack", None) or (type(dr).__name__ if dr else None))
        if last and last.get("drafted"):
            out["last"] = {"passes": last.get("passes", 0), "drafted": last["drafted"], "accepted": last.get("accepted", 0),
                           "acceptance": round(last.get("accepted", 0) / float(last["drafted"]), 3)}
        return out

    def progress(self):
        """the request being served: phase, tokens reused, read and to read, generated"""
        if getattr(self, "slot_views", None):
            act = [v for v in self.slot_views if v.busy["active"]]
            if not act:
                return None
            p = act[0].progress()
            p["slots_busy"] = len(act)
            return p
        b = self.busy
        if not b["active"]:
            return None
        return {"phase": b["phase"], "elapsed_s": round(time.time() - b["started"]),
                "prompt_tokens": b["prompt_tokens"], "reused": b["cached"], "read": b["read"],
                "to_read": max(0, b["prompt_tokens"] - b["cached"]), "generated": b["generated"]}

    def generate(self, req, cancel=None):
        """Yields ("text", piece) while generating, then ("done", info). cancel: a threading.Event set when the
        client disconnects (prompt reading and generation stop at the next token)."""
        if getattr(self.nanbeige if self.nanbeige is not None else self, "vision", None) is None and \
                os.environ.get("KINDI_IMAGES", "") != "ignore":
            from .vision import parts as _vp
            if _vp.has_images(req.get("messages")):
                # (1.3) image parts were dropped silently before: the model answered without the image
                raise _vp.ImagePartError("model %s has no image input (no mmproj loaded)" % (
                    req.get("model") or "this model"))
        if self.nanbeige is not None:
            return (yield from self.nanbeige.generate(self, req, cancel))
        if self.native:
            return (yield from self._generate_gemma(req, cancel))
        grammar = None
        gstate = None
        rf = req.get("response_format")
        if is_structured(rf):
            grammar = _response_format_grammar(rf, req)
            gstate = grammar.start()
            if not hasattr(self, "_grammar_texts"):
                self._grammar_texts = [self.tok.decode_bytes(i).decode("utf-8", "replace")
                                        for i in range(len(self.tok.vocab))]
        cfg = self.cfg
        messages = req.get("messages") or []
        from . import oai
        tools, force = _oai_check(req, can_force=True)   # #38: tool_choice and response_format are honoured or refused
        think = bool((req.get("chat_template_kwargs") or {}).get("enable_thinking", req.get("enable_thinking", False)))
        if force is not None:
            think = False                                # a forced call is the whole reply: no thinking block first
        forced = oai.forced_call_prefix(force) if force is not None else ""
        if grammar is not None:
            think = False                                # a structured reply is the whole reply
        budget = req.get("thinking_budget_tokens") or req.get("thinking_budget") or cfg.get("thinking_budget") or 0
        budget = int(budget) if think else 0
        g = lambda k, d: d if req.get(k) is None else req.get(k)  # noqa: E731
        temperature = float(g("temperature", cfg["temperature"]))
        top_p = float(g("top_p", cfg["top_p"]))
        top_k = int(g("top_k", cfg["top_k"]))
        min_p = float(g("min_p", cfg.get("min_p", 0)))
        rp = float(g("repeat_penalty", cfg.get("repeat_penalty", 1.0)))
        rlast = int(g("repeat_last_n", cfg.get("repeat_last_n", 64)))
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or cfg["max_tokens"])
        repeat_stop = bool(cfg.get("repeat_stop"))
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        seed = req.get("seed")
        rng = np.random.RandomState(seed if seed is not None else int(time.time() * 1000) % 2 ** 31)
        kw = req.get("chat_template_kwargs") or {}
        effort = req.get("reasoning_effort") or kw.get("reasoning_effort") or cfg.get("reasoning_effort") or None
        body, gp = chat.render(messages, tools, think, variant=self.variant, reasoning_effort=effort,
                               preserve_thinking=kw.get("preserve_thinking"))
        Tb = self.tok.encode(body)
        T = Tb + self.tok.encode(gp + forced)             # a forced call: the reply starts with the call's opening
        images = []
        if getattr(self, "vision", None) is not None:
            # (1.3) each image's <|image_pad|> -> its rows' pseudo-ids (kindi/vision/seq.py; a check: pad counts)
            from .vision import serve as _vs
            images = _vs.request_images(self.vision, messages, req.get("model") or "this model",
                                        check=bool(req.get("_kindi_check")))
            n0 = len(T)
            T = _vs.put_images(T, images)
            Tb = T[:len(Tb) + len(T) - n0]                # (the generation prompt holds no image)
        ctx = self.eng.ctx
        if len(T) + 1 >= ctx:
            raise ContextOverflow(len(T), ctx)
        if req.get("_kindi_check"):                       # check_prompt(): the prompt is valid, nothing to run
            return T
        nT = len(T)
        if not images:                                    # (a match by text cannot see an image's rows)
            T = _text_match(self, T, self.runner, self.tok)
        Tb = T[:max(0, min(len(T), len(Tb) + len(T) - nT))]       # (only the matched prefix changes its split)
        fast = self.head_mode() == "fast"
        if fast and self.eng.hsl is None:
            fast = False
        self.eng.shortlist = cfg["fast_clusters"] if fast else 0
        max_new = max(1, min(max_new, ctx - len(T) - 1))
        t0 = time.time()
        self.busy.update(active=True, phase="matching cache", prompt_tokens=len(T), cached=0, read=0, generated=0,
                         started=t0)
        self.log("request: %d prompt tokens (max %d new)" % (len(T), max_new))
        try:
            im_end = 248046                                   # <|im_end|> closes the first message
            opening_end = T.index(im_end) + 1 if im_end in T else len(T)
            session = req.get("_kindi_session") or req.get("kindi_session") or req.get("user")
            nxt, cached = self.runner.prepare(T, len(Tb), opening_end, cancel, session=session)
        except Cancelled as e:
            self.busy["active"] = False
            self.log("stopped: %s" % e)
            return
        except BaseException:
            self.busy["active"] = False
            raise
        t1 = time.time()
        self.log("prompt: %d reused, %d read in %.1fs" % (cached, len(T) - cached, t1 - t0))
        self.busy["phase"] = "generating"
        pen = rp != 1.0 and rlast != 0
        if hasattr(self.eng, "spec_begin"):
            if pen or grammar is not None:                     # the speculative paths do not apply these: no drafts
                self.eng.spec_begin(False)
            else:                                              # speculative decoding (KINDI_SPEC), min-p included
                self.eng.spec_begin(temperature <= 0, temperature, top_p, top_k, rng, min_p)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text, gen, finish = forced, [], "length"
        if forced:
            yield "text", forced                          # so a stream holds the call back as it does for a written one
        # while thinking, pieces go out as ("reasoning", ...) - the last 8 characters are held back in case they are
        # the start of "</think>"; after it, as ("text", ...)
        st = {"think": think, "sent": 0, "forced": False, "lead": think}

        def route(piece):
            if not st["think"]:
                if st["lead"]:                                # the newlines that follow </think>
                    piece = piece.lstrip("\n")
                    st["lead"] = not piece
                return [("text", piece)] if piece else []
            out = []
            if "</think>" in text:
                end = text.index("</think>")
                if end > st["sent"]:
                    out.append(("reasoning", text[st["sent"]:end]))
                after = text[end + len("</think>"):].lstrip("\n")
                st["think"] = False
                if after:
                    st["lead"] = False
                    out.append(("text", after))
            elif len(text) - 8 > st["sent"]:
                out.append(("reasoning", text[st["sent"]:len(text) - 8]))
                st["sent"] = len(text) - 8
            return out

        # repeat_penalty: over the last repeat_last_n tokens of the prompt and the reply (-1: all of them)
        recent = lambda: (rp, set(t for t in ((T + gen)[-rlast:] if rlast > 0 else T + gen) if t >= 0)) \
            if pen else None  # noqa: E731                 (image rows: negative pseudo-ids, never penalised)
        allowed = None
        if grammar is not None:
            allowed = grammar.vocab_allowed(gstate, self._grammar_texts)
            if grammar.done(gstate):
                allowed = np.concatenate([allowed, np.array(EOS, dtype=np.int64)])
        tok = self.sample(nxt, temperature, top_p, top_k, rng, min_p, recent(), allowed=allowed)
        draft = None
        if temperature <= 0 and not fast and not pen and grammar is None and hasattr(self.eng, "arm_lookup") \
                and not images:                           # (the lookup replays token ids: not image rows)
            draft = self.eng.arm_lookup(self.runner.tokens)
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    self.log("stopped: the client went away after %d tokens" % len(gen))
                    return
                if tok in EOS:
                    finish = "stop"
                    break
                gen.append(tok)
                self.busy["generated"] = len(gen)
                piece = dec.decode(self.tok.decode_bytes(tok))
                text += piece
                if grammar is not None:
                    advanced = grammar.advance(gstate, piece)
                    if advanced is None:
                        raise RuntimeError(
                            "constrained grammar rejected token %r it had allowed" % piece)
                    gstate = advanced
                hit = None if st["think"] else next((s for s in stops if s and s in text), None)
                if hit:
                    text = text[:text.index(hit)]
                    finish = "stop"
                    break
                for item in route(piece):
                    yield item
                if len(gen) >= max_new:
                    break
                loop = repeat_stop and len(gen) % 16 == 0 and _looping(gen)
                if loop and not st["think"]:
                    self.log("stopped a repeating loop after %d tokens" % len(gen))
                    finish = "length"
                    break
                nxt = draft.step(tok, max_new - len(gen)) if draft else self.runner.step(tok)
                if loop and st["think"] and not st["forced"]:
                    budget = len(gen)                         # a loop in the thinking: close it now, then answer
                if st["think"] and budget and len(gen) >= budget and not st["forced"]:
                    # thinking budget spent: close the thinking for the model, then let it answer
                    st["forced"] = True
                    self.log("thinking budget of %d tokens reached; closing the thinking" % budget)
                    for ft in self.tok.encode(THINK_CLOSE):
                        gen.append(ft)
                        piece = dec.decode(self.tok.decode_bytes(ft))
                        text += piece
                        for item in route(piece):
                            yield item
                        nxt = draft.step(ft, 1) if draft else self.runner.step(ft)
                allowed = None
                if grammar is not None:
                    allowed = grammar.vocab_allowed(gstate, self._grammar_texts)
                    if grammar.done(gstate):
                        allowed = np.concatenate([allowed, np.array(EOS, dtype=np.int64)])
                tok = self._pick(nxt, temperature, top_p, top_k, rng, min_p, recent(), allowed=allowed)
        finally:
            sp = self.eng.spec_end() if hasattr(self.eng, "spec_end") else None
            if draft:
                sp = draft.close()
            self.busy["active"] = False
            if hasattr(self.runner, "idle"):
                self.runner.idle()                            # (KINDI_CKPT_VRAM: checkpoint host copies now)
        if sp:
            self.last_spec = dict(sp)
        if sp and sp["passes"]:
            self.log("speculative: %d tokens in %d passes, %d of %d drafted tokens accepted" % (
                len(gen), sp["passes"], sp["accepted"], sp["drafted"]))
        if st["think"] and len(text) > st["sent"]:
            yield "reasoning", text[st["sent"]:]
        t2 = time.time()
        self.log("done: %d tokens in %.1fs (%s)" % (len(gen), t2 - t1, finish))
        for k, v in (("requests", 1), ("prompt_tokens", len(T)), ("cached_tokens", cached),
                     ("completion_tokens", len(gen))):
            self.stats[k] += v
        reasoning = ""
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
            text = text.lstrip("\n")
        content, calls = chat.parse_tool_calls(text, tools) if tools else (text.strip(), [])
        if calls:
            finish = "tool_calls"
        yield "done", {"content": content, "tool_calls": calls, "reasoning": reasoning, "finish": finish,
                       "usage": {"prompt_tokens": len(T), "completion_tokens": len(gen),
                                 "total_tokens": len(T) + len(gen), "prompt_tokens_details": {"cached_tokens": cached}},
                       "timing": {"prompt_s": round(t1 - t0, 2), "prompt_new_tokens": len(T) - cached,
                                  "gen_s": round(t2 - t1, 2),
                                  "gen_tok_s": round(len(gen) / (t2 - t1), 2) if t2 > t1 else 0.0}}


# Every engine call runs on this one thread. CuPy keeps a cuBLAS/hipBLAS handle per thread: on the default executor,
# each new worker thread made a new handle, and on a full card that fails (CUBLAS_STATUS_ALLOC_FAILED) once the K/V and
# the parked conversations hold the memory. One thread makes one handle, at its first use, as one request did before.
# (A handle made before the engine would load the cuBLAS code ahead of the context fit and cost small cards context.)
GPU_THREAD = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="kindi-gpu")

# priority classes (0.6.0): every request names a class with "kindi_priority" (or the header X-Kindi-Priority).
# chat (the default) goes before background (cron jobs, batch work, agents' side work). A background request that
# is reading its prompt stops between two chunks when a chat request arrives; the chat request runs, and the
# background request then goes on from the prompt cache (its tokens read so far stay in the cache, or parked).
PRIO_TURN, PRIO_CHAT, PRIO_BACKGROUND = -1, 0, 1
_PRIO_NAMES = {"chat": PRIO_CHAT, "interactive": PRIO_CHAT, "high": PRIO_CHAT,
               "background": PRIO_BACKGROUND, "cron": PRIO_BACKGROUND, "batch": PRIO_BACKGROUND, "low": PRIO_BACKGROUND}


def priority_of(req, headers=None):
    v = req.get("kindi_priority") or (headers.get("x-kindi-priority") if headers is not None else None) or "chat"
    return _PRIO_NAMES.get(str(v).strip().lower(), PRIO_CHAT)


class Scheduler(object):
    """The engine jobs in priority order on the one engine thread: each task on GPU_THREAD runs the best job waiting
    at that moment (the lowest priority number, then the oldest)."""

    def __init__(self):
        import heapq
        self.heapq, self.heap, self.lk, self.seq = heapq, [], threading.Lock(), 0

    def submit(self, fn, prio=PRIO_CHAT):
        f = concurrent.futures.Future()
        with self.lk:
            self.heapq.heappush(self.heap, (prio, self.seq, fn, f))
            self.seq += 1
        GPU_THREAD.submit(self._run_one)
        return f

    def _pop(self, max_prio=None):
        with self.lk:
            if not self.heap or (max_prio is not None and self.heap[0][0] > max_prio):
                return None
            return self.heapq.heappop(self.heap)

    def _run(self, job):
        _, _, fn, f = job
        if not f.set_running_or_notify_cancel():
            return
        try:
            f.set_result(fn())
        except BaseException as e:  # noqa: BLE001 - the waiting request reports it
            f.set_exception(e)

    def _run_one(self):
        job = self._pop()
        if job is not None:
            self._run(job)

    def waiting(self, max_prio=PRIO_CHAT):
        """jobs waiting with this priority or a better one"""
        with self.lk:
            return sum(1 for j in self.heap if j[0] <= max_prio)

    def counts(self):
        with self.lk:
            return {"chat": sum(1 for j in self.heap if j[0] == PRIO_CHAT),
                    "background": sum(1 for j in self.heap if j[0] == PRIO_BACKGROUND)}

    def run_waiting(self, max_prio=PRIO_CHAT):
        """run the waiting jobs of this priority or better now, on this thread (a background request yields)"""
        n = 0
        while True:
            job = self._pop(max_prio)
            if job is None:
                return n
            self._run(job)
            n += 1


SCHED = Scheduler()


class _Yield(object):
    """the cancel event of a background request: also set while it reads its prompt and a chat request waits"""

    def __init__(self, cancel, K):
        self.cancel, self.K, self.fired = cancel, K, False

    def is_set(self):
        if self.cancel.is_set():
            return True
        if self.K.busy.get("phase") in ("matching cache", "reading prompt", "prompt") and SCHED.waiting(PRIO_CHAT):
            self.fired = True
            return True
        return False

    def set(self):
        self.cancel.set()


# the speeds of the last finished request, for /health (Kindi Monitor and Bridge read them)
LAST = {}


def _note_last(info, t0, t_first):
    """the "done" info of a request -> LAST: prompt and write speeds. The engines that report "timing" give their
    own; the others are timed here (from the start of the request to its first piece, then to its end)."""
    now = time.time()
    u = info.get("usage") or {}
    tm = info.get("timing") or {}
    n = int(u.get("completion_tokens") or 0)
    new = int(tm.get("prompt_new_tokens", int(u.get("prompt_tokens") or 0) -
                     int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)))
    if tm:
        ps, gs, wt = float(tm.get("prompt_s") or 0), float(tm.get("gen_s") or 0), float(tm.get("gen_tok_s") or 0)
    else:
        tf = t_first or now
        ps, gs = max(0.0, tf - t0), max(0.0, now - tf)
        wt = (n - 1) / gs if n > 1 and gs > 0 else 0.0
    LAST.clear()
    LAST.update(prompt_tokens=int(u.get("prompt_tokens") or 0), prompt_new=new, tokens=n,
                prompt_s=round(ps, 3), write_s=round(gs, 3), prompt_tps=round(new / ps, 1) if ps > 0 and new > 0 else 0.0,
                write_tps=round(wt, 2), finished=round(now, 1))
    # the DeepSeek server's names for the same numbers (Kindi Monitor reads either)
    LAST.update(prefill_s=LAST["prompt_s"], prefill_tok_s=LAST["prompt_tps"], decode_tok_s=LAST["write_tps"])


def run_generate(K, req, cancel, prio):
    """K.generate with the priority classes: a background request that yields to chat requests runs them here, then
    starts again (from the prompt cache). Yields what K.generate yields."""
    while True:
        # (decode slots: requests do not wait for one another, so a background request does not yield)
        c = _Yield(cancel, K) if prio >= PRIO_BACKGROUND and getattr(K, "slot", None) is None else cancel
        done = False
        t0, t_first = time.time(), None
        for item in K.generate(req, c):
            if t_first is None and item[0] in ("text", "reasoning"):
                t_first = time.time()
            if item[0] == "done":
                done = True
                if not parallel_calls(req) and len(item[1].get("tool_calls") or []) > 1:
                    # parallel_tool_calls false: one call per reply on every engine (Lightning, Inkling and Gemma 4
                    # also stop writing after it)
                    item = ("done", dict(item[1], tool_calls=item[1]["tool_calls"][:1]))
                try:
                    _note_last(item[1], t0, t_first)
                    cachestats.note(K, item[1])
                except Exception:  # noqa: BLE001 - telemetry only
                    pass
            yield item
        if done or cancel.is_set() or not getattr(c, "fired", False):
            return
        K.yields = getattr(K, "yields", 0) + 1
        K.log("a background request yields to %d chat request(s) while it reads its prompt" % SCHED.waiting(PRIO_CHAT))
        SCHED.run_waiting(PRIO_CHAT)


def _check_error(e):
    """a prompt check (check_prompt: no GPU work) that raised something other than a bad request: the journal gets
    the traceback"""
    import traceback
    print("[kindi] prompt check error: %s: %s" % (type(e).__name__, e), flush=True)
    print("".join(traceback.format_exception(type(e), e, e.__traceback__)[-6:]), flush=True)


def _after_engine_error(K, e):
    """An engine error other than a bad request. Drop the cache state (it may be half updated), and if the GPU
    context is broken (an illegal memory access is sticky in CUDA: every later call fails too), exit so that the
    container's restart policy brings the server back, in place of answering every request with an error."""
    # every engine error reaches the journal (0.9.5: a CUDA out-of-memory went back to the client with no log line)
    import traceback
    oom = "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"
    print("[kindi] engine error%s: %s: %s" % (" (CUDA out of memory)" if oom else "", type(e).__name__, e), flush=True)
    print("".join(traceback.format_exception(type(e), e, e.__traceback__)[-6:]), flush=True)
    r = getattr(K, "runner", None)
    if r is not None:
        try:
            r.eng.reset(); r.tokens = []; r.ckpt.clear()
        except Exception:
            pass
    fb = getattr(K, "nanbeige", None)            # the Flash-Next / Qwen backend keeps its prompt state on the card
    if oom and fb is not None and hasattr(fb, "drop_state"):
        try:
            fb.drop_state()
        except Exception:
            pass
    if not _on_card(K):
        return                                   # the CPU engine has no GPU context to lose
    broken = "IllegalAddress" in str(e) or "illegal memory access" in str(e)
    try:
        K.cp.cuda.runtime.deviceSynchronize()
        K.cp.cuda.runtime.memGetInfo()
    except Exception:
        broken = True
    if broken:
        print("[kindi] the GPU context is broken (%s): exiting so that the server restarts" % e, flush=True)
        threading.Timer(1.0, os._exit, (70,)).start()


def _make_engine(cfg, log):
    return Kindi(cfg, log)


def create_app(cfg, log=print):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    K = GPU_THREAD.submit(_make_engine, cfg, log).result()
    if getattr(K, "slot_views", None):
        # decode slots: one engine thread per slot (and one for the turn saves); each thread makes its own cuBLAS
        # handle at its first use (the tensor-core plans do not use cuBLAS)
        globals()["GPU_THREAD"] = concurrent.futures.ThreadPoolExecutor(max_workers=len(K.slot_views) + 1,
                                                                        thread_name_prefix="kindi-slot")
    model_id = cfg["model_name"]
    app = FastAPI(title="Kindi", version=__version__)
    from .admission import Admission
    adm = []                     # the middleware instance, for /health (Starlette builds it at the first request)

    class _Admission(Admission):
        def __init__(self, app, **kw):        # starlette 0.19 (the CUDA image's fastapi 0.79.1) builds it as cls(app=app, ...)
            Admission.__init__(self, app, **kw)
            adm.append(self)
    # PR #63: a cap on waiting requests, on the body size and (optional) on the rate per client
    app.add_middleware(_Admission, queue_max=cfg.get("queue_max", 64), max_body_mb=cfg.get("max_body_mb", 32),
                       rate_limit_per_min=cfg.get("rate_limit_per_min", 0),
                       running=lambda: len(getattr(K, "slot_views", None) or ()) or 1)

    def _err(code, msg, typ="invalid_request_error", param=None):
        return JSONResponse(apierr.body(msg, typ, param=param), status_code=code)

    # FastAPI's own errors (an unknown path, a wrong method, a body its validation refuses) in the same OpenAI body
    # (PR #58); by default they are {"detail": ...}, which OpenAI clients do not read
    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException as _HTTPError

    @app.exception_handler(_HTTPError)
    async def _http_error(request, e):
        typ = "not_found_error" if e.status_code == 404 else "invalid_request_error"
        return JSONResponse(apierr.body(e.detail, typ), status_code=e.status_code, headers=getattr(e, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request, e):
        errs = e.errors()
        loc = [str(x) for x in (errs[0].get("loc") or ()) if x != "body"] if errs else []
        msg = "; ".join("%s: %s" % (".".join(str(x) for x in r.get("loc", ())), r.get("msg", "")) for r in errs)
        return JSONResponse(apierr.body(msg or "invalid request", param=".".join(loc) or None), status_code=422)

    def _bad(e):
        """a ValueError of a request as HTTP 400; an oai.RequestError also names the field (#38)"""
        p = getattr(e, "param", None)
        if p:
            code = "unsupported_" + p if p in ("tool_choice", "response_format") else None
            return JSONResponse(apierr.body(e, code=code, param=p), status_code=400)
        return _err(400, str(e))

    def _auth(request):
        key = cfg["api_key"]
        return not key or request.headers.get("authorization", "") == "Bearer " + key

    on_gpu = _on_card(K)
    card = {}
    if on_gpu:   # the card this server runs on, so a monitor can match it with NVML (CUDA_VISIBLE_DEVICES renumbers)
        try:
            dev = K.cp.cuda.Device()
            card["gpu_pci"] = str(dev.pci_bus_id).lower()
            u = bytes(K.cp.cuda.runtime.getDeviceProperties(dev.id).get("uuid", b"") or b"")[:16]
            if len(u) == 16:
                h = u.hex()
                card["gpu_uuid"] = "GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:])
        except Exception:  # noqa: BLE001 - telemetry only
            pass

    def _busy(b):
        if not b["active"]:
            return None
        return {"phase": b["phase"], "elapsed_s": round(time.time() - b["started"]),
                "prompt_tokens": b["prompt_tokens"], "reused": b["cached"],
                "prompt_read": "%d/%d" % (b["read"], b["prompt_tokens"] - b["cached"]), "generated": b["generated"]}

    mem = [0.0, 0, 0]   # (time, free, total): memGetInfo at most once a second, however often /health is asked

    @app.get("/health")
    def health():
        free = total = 0
        if on_gpu:
            now = time.time()
            if now - mem[0] >= 1.0:
                mem[1], mem[2] = K.cp.cuda.runtime.memGetInfo()
                mem[0] = now
            free, total = mem[1], mem[2]
        views = getattr(K, "slot_views", None) or [K]
        each = [_busy(v.busy) for v in views]
        busy = next((e for e in each if e), None)
        bv = next((v.busy for v in views if v.busy.get("active")), None)
        # live progress with the DeepSeek server's names: the prompt's tokens, those read so far, those reused
        state = ({"phase": bv["phase"], "prompt": bv["prompt_tokens"], "computed": bv["read"], "cached": bv["cached"],
                  "generated": bv["generated"], "elapsed_s": round(time.time() - bv["started"], 1)}
                 if bv else {"phase": "idle"})
        out = dict({"ok": True, "kindi": __version__, "commit": COMMIT, "model": model_id, "ctx": K.eng.ctx, "lora": getattr(K.eng, "lora_hash", None) or K.adapters(),
                     "state": state,
                     "head": K.head_active(), "uptime_s": round(time.time() - K.t0), "busy": busy, "stats": K.stats,
                     "drafting": K.drafting(), "queue": dict(SCHED.counts(), yields=getattr(K, "yields", 0),
                                                            **(adm[-1].stats() if adm else {})),
                     "slots": {"n": len(views), "busy": sum(1 for e in each if e),
                               "each": [e or {"phase": "idle"} for e in each]},
                     "last": dict(LAST) or None, "prompt_cache": cachestats.health(),
                     "gpu_free_mib": round(free / 1048576.0), "gpu_total_mib": round(total / 1048576.0),
                     "device": "gpu" if on_gpu else "cpu"}, **card, **{k: v for k, v in _extra().items()
                                                                      if k not in card})
        out.update(identity.fields())   # one id per server process: a monitor groups its addresses by it
        if out.get("device") == "gpu":   # the card's name, use, memory, temperature and power (absent when unknown)
            out.update({k: v for k, v in gputel.for_card(out.get("gpu_pci"), out.get("gpu_uuid")).items() if k not in out})
        return out

    def _extra():
        """a backend's own /health fields (Flash-Next: its card fields, PyTorch not CuPy, and the expert numbers)"""
        f = getattr(K.nanbeige, "health_extra", None)
        if f is None:
            return {}
        try:
            return dict(f())
        except Exception:  # noqa: BLE001 - telemetry only
            return {}

    def _overflow(e):
        return JSONResponse(apierr.overflow(e), status_code=400)

    @app.get("/v1/models")
    def models(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        ctx = K.eng.ctx
        # the real window under every name that agent harnesses read (vLLM, llama.cpp, LM Studio, OpenRouter style)
        ad = K.adapters()
        ids = [model_id] + (["%s+%s" % (model_id, n) for n in ad["loaded"]] + ["%s+base" % model_id] if ad else [])
        # the real window under every name that agent harnesses read (vLLM, llama.cpp, LM Studio, OpenRouter style);
        # with LoRA adapters, one alias per adapter (<model>+<adapter>, and <model>+base for none)
        return {"object": "list", "data": [{"id": i, "object": "model", "created": int(K.t0),
                                            "owned_by": "kindi", "context_length": ctx, "max_model_len": ctx,
                                            "max_context_length": ctx, "meta": {"n_ctx": ctx}} for i in ids]}

    async def _tokenize(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            req = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "the body is not JSON")
        ctx = K.eng.ctx
        try:
            if req.get("messages") is not None:   # a chat request: the whole prompt, as the chat endpoint builds it
                ids = await asyncio.get_event_loop().run_in_executor(None, K.check_prompt, dict(req, stream=False))
            else:
                text = req.get("content", req.get("prompt"))
                if not isinstance(text, str):
                    return _err(400, "send content (text) or messages")
                ids = K.encode_text(text, req.get("add_special_tokens", True) is not False)
        except ContextOverflow as e:              # counting still works: report the count and that it does not fit
            return {"count": e.n, "max_model_len": ctx, "fits": False, "tokens": []}
        except ValueError as e:
            return _err(400, str(e))
        except Exception as e:  # noqa: BLE001 - the same error body as the dry run's
            _check_error(e)
            return _err(500, "kindi: the prompt could not be counted: %s: %s" % (type(e).__name__, e), "server_error")
        out = {"count": len(ids), "max_model_len": ctx, "fits": len(ids) + 1 < ctx}
        if req.get("messages") is not None and \
                getattr(getattr(K, "nanbeige", None) or K, "vision", None) is not None:
            n_img = sum(1 for t in ids if t == 248056)          # image rows: <|image_pad|> in a prompt check
            if n_img:
                out["image_tokens"] = n_img
        if req.get("return_tokens", True) is not False:
            out["tokens"] = ids
        return out

    async def _detokenize(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            req = await request.json()
            ids = [int(i) for i in req.get("tokens") or []]
        except Exception:  # noqa: BLE001
            return _err(400, "send tokens: a list of token ids")
        text = K.decode_ids(ids)
        return {"prompt": text, "content": text}

    app.add_api_route("/tokenize", _tokenize, methods=["POST"])
    app.add_api_route("/v1/tokenize", _tokenize, methods=["POST"])
    app.add_api_route("/detokenize", _detokenize, methods=["POST"])
    app.add_api_route("/v1/detokenize", _detokenize, methods=["POST"])

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            req = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "the body is not JSON")
        from . import oai
        try:
            oai.check_messages(req)
            getattr(K, "check_adapter", lambda r: None)(req)   # test doubles and older backends have no adapters
        except ValueError as e:
            return _bad(e)
        try:
            _validate_response_format(req)
        except RequestError as e:
            return _bad(e)
        if is_structured(req.get("response_format") or {}) and not getattr(K, "supports_json_grammar", False):
            return _bad(RequestError("structured output (response_format) is not supported by the %s backend"
                                     % getattr(K, "variant", ""), "response_format"))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        # every request is counted before it waits for the engine: a prompt that does not fit gets its HTTP 400 at
        # once (a queued request used to wait for the request ahead of it, then fail), and a dry run ends here
        dry = bool(req.get("dry_run") or req.get("kindi_dry_run"))
        try:
            ids = await asyncio.get_event_loop().run_in_executor(None, K.check_prompt, req)
        except ContextOverflow as e:
            if dry:
                return {"object": "kindi.prompt_count", "model": model_id, "fits": False, "max_model_len": K.eng.ctx,
                        "usage": {"prompt_tokens": e.n, "completion_tokens": 0, "total_tokens": e.n}}
            return _overflow(e)
        except ValueError as e:
            return _bad(e)
        except Exception as e:  # noqa: BLE001
            # anything else: a dry run (and /v1/messages/count_tokens, which is one) reports it as an HTTP 500;
            # before 1.2.2 it answered 200 with prompt_tokens 0. A real request goes on and reports it itself.
            if dry:
                _check_error(e)
                return _err(500, "kindi: the prompt could not be counted: %s: %s" % (type(e).__name__, e), "server_error")
            ids = None
        if dry:
            n = len(ids or [])
            return {"object": "kindi.prompt_count", "model": model_id, "fits": n + 1 < K.eng.ctx,
                    "max_model_len": K.eng.ctx, "usage": {"prompt_tokens": n, "completion_tokens": 0,
                                                          "total_tokens": n}}

        def chunk(delta, finish=None, usage=None):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        cancel = threading.Event()
        mine = {"started": False}             # this request holds the engine (else it waits behind another one)
        prio = priority_of(req, request.headers)
        if request.headers.get("x-kindi-session"):
            req["_kindi_session"] = request.headers["x-kindi-session"]      # the conversation this request belongs to

        def progress_note():
            if not mine["started"]:
                return {"phase": "queued"}
            return K.progress() or {"phase": "finishing"}

        if req.get("stream"):
            def sse():
                V = K.acquire(req)
                try:
                    for item in _sse(V):
                        yield item
                finally:
                    K.release(V)

            def _sse(V):
                with V.lock:
                    mine["started"] = True
                    yield chunk({"role": "assistant", "content": ""})
                    held, in_call = "", False
                    streamed = set()                  # ids of tool calls already sent as deltas (B6)
                    try:
                        # a backend that can (Inkling) streams each tool call as OpenAI deltas while it is written
                        sreq = dict(req, _stream_tool_deltas=True) if req.get("tools") else req
                        for kind, val in run_generate(V, sreq, cancel, prio):
                            if kind == "tool_call":
                                if held and not in_call and not streamed:
                                    yield chunk({"content": held})    # text held back before the first call
                                    held = ""
                                if val.get("id"):
                                    streamed.add(val["id"])
                                yield chunk({"tool_calls": [val]})
                                continue
                            if kind == "reasoning":
                                yield chunk({"reasoning_content": val})
                            elif kind == "text":
                                held += val
                                if in_call:
                                    continue                  # keep the call text until it parses (or not)
                                if req.get("tools") and "<tool_call>" in held:
                                    pre = held[:held.index("<tool_call>")]
                                    if pre:
                                        yield chunk({"content": pre})
                                    held, in_call = held[held.index("<tool_call>"):], True
                                    continue
                                # hold back a possible start of '<tool_call>' / '<think>' / '</think>'
                                cut = max([held.rfind("<")] + [0]) if "<" in held[-12:] else len(held)
                                out, held = held[:cut], held[cut:]
                                if out:
                                    yield chunk({"content": out})
                            else:
                                info = val
                                if info["tool_calls"] and held and not in_call:
                                    yield chunk({"content": held})        # text held back before the calls
                                rest = [dict(tc, index=len(streamed) + j) for j, tc in
                                        enumerate(c for c in info["tool_calls"] if c.get("id") not in streamed)]
                                if rest:
                                    yield chunk({"tool_calls": rest})
                                elif held and not info["tool_calls"]:
                                    # also an unfinished call (cut off by max_tokens): send its raw text, do not drop it
                                    yield chunk({"content": held})
                                inc = (req.get("stream_options") or {}).get("include_usage")
                                yield chunk({}, info["finish"], info["usage"] if inc else None)
                    except OverflowError as e:
                        yield "data: " + json.dumps(apierr.overflow(e)) + "\n\n"
                    except ValueError as e:
                        yield "data: " + json.dumps(apierr.body(e)) + "\n\n"
                    except Exception as e:
                        yield "data: " + json.dumps(apierr.body("kindi: %s" % e, "server_error")) + "\n\n"
                        _after_engine_error(V, e)
                    yield "data: [DONE]\n\n"
                    if not cancel.is_set():
                        V.after_turn(locked=True)     # the client has its answer; the next request waits for this     # the client has its answer; the next request waits for this
            async def relay():
                # the generator runs in a worker thread; if the client disconnects, Starlette cancels this
                # coroutine, the finally sets `cancel`, and the engine stops at its next token
                loop = asyncio.get_event_loop()
                q = asyncio.Queue()
                END = object()

                def pump():
                    try:
                        for item in sse():
                            loop.call_soon_threadsafe(q.put_nowait, item)
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, END)
                fut = asyncio.wrap_future(SCHED.submit(pump, prio))
                try:
                    while True:
                        # an SSE comment every KEEPALIVE_S while nothing else is sent (waiting in the queue, reading
                        # a long prompt): it keeps the stream alive and says how far the read is. SSE clients
                        # ignore comment lines.
                        try:
                            item = await asyncio.wait_for(q.get(), timeout=KEEPALIVE_S)
                        except asyncio.TimeoutError:
                            yield ": kindi progress " + json.dumps(progress_note()) + "\n\n"
                            continue
                        if item is END:
                            break
                        yield item
                finally:
                    cancel.set()
                    await asyncio.wait([fut], timeout=30)
            return StreamingResponse(relay(), media_type="text/event-stream")

        def run():
            V = K.acquire(req)
            try:
                with V.lock:
                    mine["started"] = True
                    info = None
                    for kind, val in run_generate(V, req, cancel, prio):
                        if kind == "done":
                            info = val
                    if V is not K and info is not None and not cancel.is_set():
                        V.after_turn(locked=True)     # (a slot saves its turn before another request takes it)
                    return info
            finally:
                K.release(V)

        def answer(info):
            msg = {"role": "assistant",
                   "content": info["content"] if (info["content"] or not info["tool_calls"]) else None}
            if info["tool_calls"]:
                msg["tool_calls"] = info["tool_calls"]
            if info["reasoning"]:
                msg["reasoning_content"] = info["reasoning"]
            choice = {"index": 0, "message": msg, "finish_reason": info["finish"]}
            if info.get("logprobs") is not None:
                choice["logprobs"] = {"content": info["logprobs"]}
            return {"id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [choice], "usage": info["usage"], "timing": info["timing"]}

        def failed(e):
            """(status, body) of a request that raised"""
            if isinstance(e, OverflowError):
                return 400, apierr.overflow(e)
            if isinstance(e, ValueError):
                return 400, apierr.body(e)
            _after_engine_error(K, e)
            return 500, apierr.body("kindi: %s" % e, "server_error")

        loop = asyncio.get_event_loop()
        # kindi_keepalive (or the header X-Kindi-Keepalive: 1): a non-streaming client behind a proxy with an idle
        # timeout gets a space every KEEPALIVE_S until the JSON answer. JSON allows whitespace before the value, but
        # the status is then 200 before the answer is known: an error comes as an {"error": ...} body with status
        # 200. So it is off unless the client asks for it.
        if req.get("kindi_keepalive") or request.headers.get("x-kindi-keepalive", "") in ("1", "true"):
            async def body():
                fut = asyncio.wrap_future(SCHED.submit(run, prio))
                try:
                    while True:
                        done, _ = await asyncio.wait([fut], timeout=KEEPALIVE_S)
                        if done:
                            break
                        yield " "
                    try:
                        info = fut.result()
                        out = answer(info) if info is not None else apierr.body("request cancelled", "cancelled")
                    except Exception as e:  # noqa: BLE001
                        out = failed(e)[1]
                    yield json.dumps(out, ensure_ascii=False)
                    if not cancel.is_set():
                        SCHED.submit(K.after_turn, PRIO_TURN)
                finally:
                    cancel.set()
            return StreamingResponse(body(), media_type="application/json")
        try:
            fut = asyncio.wrap_future(SCHED.submit(run, prio))
            while not fut.done():
                done, _ = await asyncio.wait([fut], timeout=1.0)
                if not done and await request.is_disconnected():
                    cancel.set()
            info = fut.result()
            if info is None:
                return _err(499, "request cancelled", "cancelled")
        except Exception as e:  # noqa: BLE001
            code, out = failed(e)
            return JSONResponse(out, status_code=code)
        # the save of the turn's end state runs on the engine thread after this answer is sent, before the next request
        SCHED.submit(K.after_turn, PRIO_TURN)
        return answer(info)

    # ------------------------------------------------------------------ the Anthropic Messages API (PR #64)
    # A Messages request is translated to a chat request and run by completions() above, streamed, so it shares the
    # slots, the queue, priorities, the prompt cache, tool calls and thinking; kindi/anthropic.py maps the chunks back.
    from starlette.requests import Request as _Request
    from . import anthropic as A

    def _a_err(status, msg):
        st, body = A.error(status, msg)
        return JSONResponse(body, status_code=st)

    def _a_auth(request):
        key = cfg["api_key"]
        return not key or request.headers.get("x-api-key", "") == key or _auth(request)

    async def _a_chat(request, chat):
        """run a chat request through completions() as if it came over HTTP; the outer request's disconnect
        reaches it, so a client that goes away stops the engine as on the chat endpoint"""
        raw = json.dumps(chat).encode()
        hs = [(k, v) for k, v in request.scope["headers"] if k not in (b"content-length", b"authorization",
                                                                         b"x-api-key", b"content-type")]
        hs += [(b"content-length", str(len(raw)).encode()), (b"content-type", b"application/json")]
        if cfg["api_key"]:
            hs.append((b"authorization", ("Bearer " + cfg["api_key"]).encode()))
        sent = [False]

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await request.receive()
        return await completions(_Request(dict(request.scope, headers=hs, path="/v1/chat/completions"), receive))

    async def _a_body(request):
        if not _a_auth(request):
            return None, _a_err(401, "invalid API key (send x-api-key)")
        try:
            return await request.json(), None
        except Exception:  # noqa: BLE001
            return None, _a_err(400, "the body is not JSON")

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count(request: Request):
        body, bad = await _a_body(request)
        if bad is not None:
            return bad
        try:
            chat = A.to_chat(dict(body, max_tokens=1) if isinstance(body, dict) else body)
        except A.BadRequest as e:
            return _a_err(400, str(e))
        r = await _a_chat(request, dict(chat, stream=False, dry_run=True))
        if isinstance(r, dict):
            return {"input_tokens": r["usage"]["prompt_tokens"]}
        st, b = A.from_openai_error(r.status_code, json.loads(r.body))
        return JSONResponse(b, status_code=st)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body, bad = await _a_body(request)
        if bad is not None:
            return bad
        try:
            chat = A.to_chat(body)
        except A.BadRequest as e:
            return _a_err(400, str(e))
        r = await _a_chat(request, chat)
        if not isinstance(r, StreamingResponse):
            st, b = A.from_openai_error(r.status_code, json.loads(r.body))
            return JSONResponse(b, status_code=st)
        tr = A.Translator(body.get("model") or model_id)

        async def events():
            it = r.body_iterator
            try:
                for e in tr.start():
                    yield e
                async for item in it:
                    for ln in (item.decode() if isinstance(item, bytes) else item).split("\n"):
                        for e in tr.line(ln):
                            yield e
                for e in tr.end():
                    yield e
            finally:
                await it.aclose()                 # a client that went away: the chat relay stops the engine
        if body.get("stream"):
            return StreamingResponse(events(), media_type="text/event-stream")
        # not streamed: collect the events, and stop the engine if the client goes away meanwhile
        gen = events()
        task = asyncio.ensure_future(_drain(gen))
        while not task.done():
            done, _ = await asyncio.wait([task], timeout=1.0)
            if not done and await request.is_disconnected():
                task.cancel()
                await gen.aclose()
                return _a_err(400, "request cancelled")
        if tr.failed:
            return JSONResponse(tr.failed[1], status_code=tr.failed[0])
        return tr.message()

    async def _drain(gen):
        async for _ in gen:
            pass

    # ------------------------------------------------------------------ the OpenAI Responses API (PR #62)
    # Stateless: the request is translated to a chat request and run by completions() above, streamed, so it shares
    # the slots, the queue, priorities, the prompt cache and tool calls; kindi/api/responses.py maps the chunks back.
    @app.post("/v1/responses")
    async def responses(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "the body is not JSON")
        try:
            chat_req = responses_api.to_chat(body)
        except ValueError as e:
            return _err(400, str(e))
        want_stream = bool(chat_req.pop("stream", False))
        r = await _a_chat(request, dict(chat_req, stream=True, stream_options={"include_usage": True}))
        if not isinstance(r, StreamingResponse):
            return r                                 # the chat endpoint's own error body (too long, busy, ...)
        tr = responses_api.Stream(body.get("model") or model_id, chat_req)

        async def events():
            it = r.body_iterator
            try:
                for e in tr.start():
                    yield e
                async for item in it:
                    for ln in (item.decode() if isinstance(item, bytes) else item).split("\n"):
                        for e in tr.line(ln):
                            yield e
                for e in tr.end():
                    yield e
            finally:
                await it.aclose()                     # a client that went away: the chat relay stops the engine
        if want_stream:
            return StreamingResponse(events(), media_type="text/event-stream")
        gen = events()
        task = asyncio.ensure_future(_drain(gen))
        while not task.done():
            done, _ = await asyncio.wait([task], timeout=1.0)
            if not done and await request.is_disconnected():
                task.cancel()
                await gen.aclose()
                return _err(400, "request cancelled")
        if tr.failed:
            return JSONResponse(tr.failed[1], status_code=tr.failed[0])
        return tr.object()

    # Saved sessions (1.0 R1, kindi/kvsave.py): /v1/kv/save, /v1/kv/restore, /v1/kv, DELETE /v1/kv/{key}
    from . import kvsave
    kvsave.add_routes(app, K, cfg, _auth, _err, lambda: GPU_THREAD, log=log)

    # Chat sessions (REQ-0016): the host-only store `kindi chat` records and the `kindi sessions` CLI reads.
    # These routes never touch the engine, the GPU or the prompt cache.
    from .sessions import STATUSES as SESSION_STATUSES
    from .sessions import SessionStore
    from .sessions import slug as session_slug

    # Each request gets its own store, so the lock must live in the app: two concurrent
    # status/tag posts would otherwise race their read-modify-write.
    _SESSIONS_LOCK = threading.Lock()

    def _session_store():
        root = cfg.get("state_dir") or os.path.join(os.getcwd(), ".kindi")
        return SessionStore(os.path.join(root, "sessions"))

    def _session_summary(rec):
        return {"id": rec.get("id"), "title": rec.get("title"), "status": rec.get("status"),
                "tags": rec.get("tags") or [], "created": rec.get("created"), "updated": rec.get("updated"),
                "unread": bool(rec.get("unread")), "protected": bool(rec.get("protected")),
                "message_count": len(rec.get("messages") or [])}

    def _valid_session_id(sid):
        return isinstance(sid, str) and len(sid) == 12 and all(c in "0123456789abcdef" for c in sid)

    def _session_or_none(sid):
        """The record for sid, or an error response. Only the store's 12-hex ids reach a file read."""
        if not _valid_session_id(sid):
            return None, _err(400, "invalid session id", "invalid_request_error", param="id")
        try:
            return _session_store().get(sid), None
        except KeyError:
            return None, _err(404, "no session %r" % sid, "not_found", param="id")

    @app.get("/sessions")
    def sessions_list(request: Request, status: str = None, tag: str = None):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        if status is not None and status not in SESSION_STATUSES:
            return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                        "invalid_request_error", param="status")
        with _SESSIONS_LOCK:
            rows = _session_store().list(status=status, tag=tag)
        return {"sessions": [_session_summary(r) for r in rows]}

    @app.post("/sessions", status_code=201)
    async def sessions_create(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "the body is not JSON")
        if not isinstance(body, dict):
            return _err(400, "the body must be a JSON object")
        title = body.get("title", "")
        if not isinstance(title, str):
            return _err(400, "title must be a string", "invalid_request_error", param="title")
        tags = body.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            return _err(400, "tags must be a list of strings", "invalid_request_error", param="tags")
        status = body.get("status", "open")
        if status not in SESSION_STATUSES:
            return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                        "invalid_request_error", param="status")
        protected = body.get("protected", False)
        if not isinstance(protected, bool):
            return _err(400, "protected must be true or false", "invalid_request_error", param="protected")
        raw_messages = body.get("messages", [])
        if not isinstance(raw_messages, list):
            return _err(400, "messages must be a list", "invalid_request_error", param="messages")
        messages = []
        for i, message in enumerate(raw_messages):
            if not isinstance(message, dict):
                return _err(400, "messages[%d] must be an object" % i, "invalid_request_error", param="messages")
            role, content = message.get("role"), message.get("content")
            if role not in ("system", "user", "assistant", "tool"):
                return _err(400, "messages[%d].role must be system, user, assistant or tool" % i,
                            "invalid_request_error", param="messages")
            if not isinstance(content, str):
                return _err(400, "messages[%d].content must be a string" % i,
                            "invalid_request_error", param="messages")
            messages.append((role, content))
        with _SESSIONS_LOCK:
            rec = _session_store().create(title=title, messages=messages, tags=tags,
                                          status=status, protected=protected)
        return rec

    @app.get("/sessions/{sid}")
    def sessions_show(request: Request, sid: str):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        with _SESSIONS_LOCK:
            rec, err = _session_or_none(sid)
        if err is not None:
            return err
        return rec

    @app.get("/sessions/{sid}/export")
    def sessions_export(request: Request, sid: str):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        with _SESSIONS_LOCK:
            rec, err = _session_or_none(sid)
            if err is not None:
                return err
            text = _session_store().export_markdown(rec)
            name = "%s-%s.md" % (rec["created"][:10], session_slug(rec["title"]) or rec["id"])
        return Response(text, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="%s"' % name})

    async def _sessions_post(request: Request, sid: str, action):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        if action == "read":
            with _SESSIONS_LOCK:
                rec, err = _session_or_none(sid)
                if err is not None:
                    return err
                return _session_summary(_session_store().mark_read(rec["id"]))
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return _err(400, "the body is not JSON")
        if not isinstance(body, dict):
            return _err(400, "the body must be a JSON object")
        if action == "status":
            status = body.get("status")
            if status not in SESSION_STATUSES:
                return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                            "invalid_request_error", param="status")
        else:
            tag = body.get("tag")
            if not isinstance(tag, str) or not tag.strip():
                return _err(400, "tag must be a non-empty string", "invalid_request_error", param="tag")
        with _SESSIONS_LOCK:
            rec, err = _session_or_none(sid)
            if err is not None:
                return err
            store = _session_store()
            if action == "status":
                return _session_summary(store.set_status(rec["id"], body.get("status")))
            return _session_summary(store.add_tag(rec["id"], body.get("tag")))

    async def _sessions_status(request: Request, sid: str):
        return await _sessions_post(request, sid, "status")

    async def _sessions_tags(request: Request, sid: str):
        return await _sessions_post(request, sid, "tags")

    async def _sessions_read(request: Request, sid: str):
        return await _sessions_post(request, sid, "read")

    app.add_api_route("/sessions/{sid}/status", _sessions_status, methods=["POST"])
    app.add_api_route("/sessions/{sid}/tags", _sessions_tags, methods=["POST"])
    app.add_api_route("/sessions/{sid}/read", _sessions_read, methods=["POST"])

    return app


def serve(cfg, log=print):
    import uvicorn
    app = create_app(cfg, log)
    log("serving on http://%s:%d/v1 (model %s)" % (cfg["host"], cfg["port"], cfg["model_name"]))
    log("pack %s, selected by %s" % (cfg["pack"], cfg.get("pack_source", "?")))
    uvicorn.run(app, host=cfg["host"], port=int(cfg["port"]), log_level="warning")
