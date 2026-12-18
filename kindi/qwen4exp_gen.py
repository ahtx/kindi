"""Qwen3.8-Flash-Next (the qwen4exp card engine, kindi.qwen4exp_gpu) in Kindi's server: server.Kindi with backend
"kindi_qwen4exp".

The chat side is the Lightning backend's (kindi.lightning_gen): the model's own chat template from the GGUF (Qwen
style: <|im_start|> turns, the thinking block, tool calls in the XML form <tool_call><function=...>), the thinking
block as reasoning, the tool-call parser, the repeat guard and sampling. Only the engine differs, through Engine
below, and the defaults of sampling (Qwen's published values).

Prompt reuse: the engine's state after a prompt (GDN states, attention caches, the n-gram context) is kept; a request
whose prompt continues the last prompt reads only the new tokens. The decode runs on a copy of that state (the CUDA
graph decoder), so the reply's tokens are not in the kept state: the next turn renders the reply again in its prompt
anyway. A second copy is kept at the last assistant header of each prompt (a new turn of the same chat starts
there), as the Lightning backend does. The CPU engine reuses its live state for an exact extension of the tokens
it has processed and rereads edited prompts."""
import os
import time

import numpy as np

from .lightning_gen import LightningBackend, ThinkSorter  # noqa: F401  (ThinkSorter: the tests import it from here)
from . import lightning_gen as _lg

# Qwen's published sampling for the Qwen3.8 models (thinking / no thinking), used when neither the request nor the
# configuration sets a value
SAMPLING_THINK = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
SAMPLING_PLAIN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


def _clone(st):
    """a deep copy of a qwen4exp state dict (tensors cloned)"""
    out = {}
    for k, v in st.items():
        if isinstance(v, dict):
            out[k] = {kk: (vv.clone() if hasattr(vv, "clone") else vv) for kk, vv in v.items()}
        elif hasattr(v, "clone"):
            out[k] = v.clone()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def band(z, temperature):
    """(token ids, logits as float64) of the tokens of logit row z within 16 temperatures of the best
    (each other token has relative probability under e^-16 against the best), at most 256 of the best; None when
    more than 4096 qualify even at a narrow band (the caller then takes the best token). The candidates of plain
    sampling and of drafted sampling, so both sample the same distribution."""
    z = z.float().reshape(-1)
    host = z.detach().numpy() if z.device.type == "cpu" else None
    peak = host.max() if host is not None else z.max()
    w = 16.0 * max(temperature, 0.1)
    got = None
    while True:
        if host is not None:
            idx = np.flatnonzero(host >= peak - np.float32(w))
            if idx.size <= 4096:
                got = idx.astype(np.int64), host[idx].astype(np.float64)
                break
        else:
            idx = (z >= peak - w).nonzero().reshape(-1)
            if idx.numel() <= 4096:
                got = idx.cpu().numpy().astype(np.int64), z[idx].double().cpu().numpy()
                break
        if w <= 0.5:
            break
        w /= 2
    if got is None:
        return None
    cand, sc = got
    if cand.size > 256:
        keep = np.argpartition(sc, -256)[-256:]
        cand, sc = cand[keep], sc[keep]
    return cand, sc


def row_dist(z, temperature, top_p, top_k, min_p=0.0, penalty=None, got=None):
    """the sampler's distribution for logit row z: (token ids, probabilities) after the repeat penalty, top-k, top-p,
    min-p and the temperature (kindi.sampling.distribution); one-hot on the best token at temperature 0 or when
    the band is too wide (as FlashNextBackend._pick). got: band(z, temperature) when the caller has it."""
    from .sampling import distribution, penalize
    got = band(z, temperature) if got is None else got
    if got is None:
        return np.array([int(z.reshape(-1).argmax())], dtype=np.int64), np.ones(1)
    cand, sc = got
    if penalty is not None and penalty[0] > 1.0:
        sc = penalize(cand, sc, penalty[0], penalty[1])
    if temperature <= 0:
        return np.array([int(cand[int(np.argmax(sc))])], dtype=np.int64), np.ones(1)
    return distribution(cand, sc, temperature, top_p, top_k, min_p)


class DraftSampler(object):
    """speculative sampling for the drafted stream (kindi.qwen4exp_mtp.GraphDrafter, sampler=): each row of a
    verify window gets the distribution plain sampling would use there (row_dist, with the repeat penalty over the
    history up to that row), and kindi.sampling.spec_accept keeps each draft (the head's argmax, so q is one-hot)
    with probability p(draft), else draws from p without it. The output is distributed as plain sampling; the
    request's random generator (its seed) draws every random number."""

    def __init__(self, temperature, top_p, top_k, min_p, rp, rlast, rng):
        self.t, self.top_p, self.top_k = float(temperature), float(top_p), int(top_k or 0)
        self.min_p, self.rp, self.rlast, self.rng = float(min_p or 0.0), float(rp or 1.0), int(rlast), rng

    def _pen(self, hist):
        if self.rp <= 1.0:
            return None
        return self.rp, set(hist[-self.rlast:] if self.rlast > 0 else hist)

    def dist(self, z, hist):
        return row_dist(z, self.t, self.top_p, self.top_k, self.min_p, self._pen(hist))

    def first(self, z, ids):
        idx, p = self.dist(z, ids)
        return int(self.rng.choice(idx, p=p))

    def accept(self, lgT, drafts, ids, out):
        from .sampling import spec_accept
        drafts = list(drafts)
        if self.rp > 1.0:
            hist = list(ids) + list(out)

            def hd(i):
                return hist + drafts[:i]
        else:
            def hd(i):
                return ()
        return spec_accept(lambda i: self.dist(lgT[i], hd(i)), drafts, self.rng)


# the card memory of the parts beside the hot experts (GB; FLASHNEXT-STATUS: dense 3.64, head 0.53; the compact MTP head
# 0.71 + its draft vocabulary 0.11; the CUDA context, graphs and buffers 1.2) for KINDI_FN_DRAFT=auto's check
DENSE_GB, HEAD_GB, RESERVE_GB = 4.17, 0.82, 1.2


class Engine(object):
    """The interface the Lightning backend drives (reset, prefill, step, snapshot, restore, candidates, generate,
    pos, ctx), over kindi.qwen4exp_gpu.Model. The prompt goes through Model.logits on a kept state; the decode
    steps through the CUDA-graph decoder loaded from a copy of it."""

    def __init__(self, path, ctx, log=print, lora=None):
        import torch
        from .qwen35moe_gpu import open_gpu as Model     # qwen4exp (Flash-Next) or qwen35moe (A3B)
        self.torch = torch
        devs = [int(x) for x in os.environ.get("KINDI_FN_CARDS", "0").split(",") if x.strip() != ""]
        from .cores import default_cpu_list
        # the CPU expert pool: one thread per physical core of every socket (KINDI_FN_CPUS overrides; 0.7 had 0-15)
        cpus = os.environ.get("KINDI_FN_CPUS", os.environ.get("KINDI_MOE_CPUS0")) or default_cpu_list()
        t0 = time.time()
        # KINDI_FN_EXPERT_GB: the VRAM for hot experts on each card ("6" or "6,3"); default: what is free
        eg = os.environ.get("KINDI_FN_EXPERT_GB")
        eg = [float(x) for x in eg.split(",")] if eg else None
        if eg is not None and len(eg) == 1:
            eg = eg * len(devs)
        # the context: the decoder's caches hold KINDI_QXG_LMAX positions and the expert plan keeps room for them,
        # so it is set before the model loads (the configured ctx, else the engine's default)
        # the MTP head when the server does not draft (KINDI_FN_DRAFT unset or 0): left out (KINDI_FN_HEAD_IDLE=0, the
        # default), since a loaded head costs the plain decode: every decode product goes to the tensor cores (slower
        # than the one-token dense kernels on the 3060) and its experts and draft vocabulary take 0.8-1.5 GB from the
        # hot experts (card hit 0.45-0.48 against 0.62 without it, B2). KINDI_FN_HEAD_IDLE=1 loads it anyway.
        # KINDI_FN_DRAFT=auto: draft only where it pays (the engine's rule: at least KINDI_MTP_MIN_HOT_GB, now 0, of hot
        # experts beside the head on the card); the head is loaded only when the card's free memory can hold the dense
        # layers, the head and that much of experts, so a card that would not draft does not pay for an idle head
        # default auto (0.7): B32-B38 on the 3060 (12 GB) showed drafting k = 2 paying with the head's small cache,
        # so auto needs only the dense layers, the head and the reserve (KINDI_MTP_MIN_HOT_GB, now 0, adds a floor)
        mode = os.environ.get("KINDI_FN_DRAFT", "auto")
        if mode == "auto":
            need = DENSE_GB + HEAD_GB + RESERVE_GB + float(os.environ.get("KINDI_MTP_MIN_HOT_GB", "0"))
            free = torch.cuda.mem_get_info(devs[0] if devs else 0)[0] / 1e9
            if len(devs) != 1 or free < need:
                mode = "0"
                log("Flash-Next: KINDI_FN_DRAFT=auto: %s; plain decode, no head" % (
                    "drafting runs on one card" if len(devs) != 1 else
                    "%.1f GB free on the card, drafting pays from %.1f GB" % (free, need)))
        self.draft_mode = mode
        if (mode not in ("1", "auto") and os.environ.get("KINDI_FN_HEAD_IDLE", "0") == "0"
                and "KINDI_MTP" not in os.environ):
            os.environ["KINDI_MTP"] = "0"
            log("Flash-Next: drafting is off and KINDI_FN_HEAD_IDLE=0: the MTP head is not loaded")
        # who set the context, for the advice of a context fit (1.1.5): KINDI_QXG_LMAX in the environment (the
        # installer's service units write it, and it wins over ctx), else the configured ctx (KINDI_CTX, --ctx)
        from . import qwen4exp_gpu as _qg
        _qg.LMAX_FROM_ENV = "KINDI_QXG_LMAX" in os.environ
        if "KINDI_QXG_LMAX" not in os.environ and int(ctx) > 0:
            os.environ["KINDI_QXG_LMAX"] = str(int(ctx))
        # U3: the dense layers and the reserve must fit on the first card; otherwise say who holds it (not a quiet plan
        # with fewer hot experts)
        from . import vramguard
        vramguard.check_torch(DENSE_GB + RESERVE_GB, devs[0] if devs else 0, "the Flash-Next dense layers", log=log)
        self.gm = Model(path, devices=devs, cpu_experts=cpus, expert_gb=eg, log=log, lora=lora)
        lmax = int(os.environ.get("KINDI_QXG_LMAX", "8192"))
        self.ctx = lmax
        limit = getattr(self.gm, "ctx_limit", 0)     # the 27B over several cards in 1.0 (qwen35dense)
        if limit and self.ctx > limit:
            self.ctx = limit
        # drafting with the MTP head (KINDI_FN_DRAFT=1): the engine's drafted stream (greedy, the same tokens as
        # plain decoding on sm_80+; on sm_50-75 the tokens can differ at near-ties, KINDI_FN_DRAFT=0 for exact output),
        # on one card of sm_50 or later with the mailbox pass and in-process CPU experts (Amir 11-22: on by default there too)
        # (AMD: off until measured; torch's capability there is the gfx number, not an sm)
        from kindi.qx_gpu import is_hip
        sm = (0, 0) if is_hip() else torch.cuda.get_device_capability(devs[0] if devs else 0)
        self.can_draft = (bool(self.gm.mtp) and len(devs) == 1 and sm[0] >= 5
                          and os.environ.get("KINDI_QXG_PASS", "0") == "1" and not cpus.startswith("tcp:"))
        # auto (default): drafting whenever it can run (the head loaded, one card, the mailbox pass). B32-B38 (3060,
        # unseen chats): drafting k = 2 with the CUDA-core window kernels beats plain on chat (23.9 against 16-19) and
        # after a 4K prompt (19.0), with the head's 12 GB-card plan (gm.draft_ok, the 6 GB rule, no longer decides)
        self.draft_on = self.can_draft and mode in ("1", "auto")
        if mode == "auto":
            log("Flash-Next: KINDI_FN_DRAFT=auto: drafting %s" % ("on" if self.draft_on else "off (the engine's rule)"))
        self._gen, self.dstats = None, {}
        self.draft_prompt_cache = {} if os.environ.get("KINDI_FN_DRAFT_CACHE", "0") == "1" else None
        self.log = log
        self.st, self.pos, self.dec, self.live = None, 0, None, False
        self.row = None                 # the logits of the last position (prompt or step), on the card
        self.prompt_logits = None
        self._snap = self._edited_snap = None
        self.devices = devs
        log("Flash-Next engine ready on cards %s (%.0f s; context %d, MTP head %s)" % (
            devs, time.time() - t0, self.ctx, "loaded" if self.gm.mtp else "off"))

    # ---- the state
    def reset(self):
        self.st, self.pos, self.live = self.gm.new_state(), 0, False
        self.prompt_logits = None
        self._snap = self._edited_snap = None          # the kept K/V rows are gone
        if self.draft_prompt_cache is not None:
            self.draft_prompt_cache.clear()

    # the per-position caches of a state: tensors whose rows are positions 0 .. pos - 1, grown by appending (torch.cat
    # keeps the rows before), so a snapshot needs only their lengths
    _ROWS = ("k", "v", "ik")

    def snapshot(self, edited=False, state=None):
        """the state at the last assistant header: the small states copied, the K/V (and index keys) as their row
        counts. The rows below the snapshot are never changed later (reads and the reply append after them), so a
        restore takes them from the live state. Copying the K/V (0.9 rc4) kept two to three copies of a long prompt's
        K/V on the card per turn: multi-turn serving ran out of memory on small cards."""
        snap = {}
        source = self.st if state is None else state
        for key, val in source.items():
            if key in self._ROWS and isinstance(val, dict):
                snap[key] = {l: int(t.shape[0]) for l, t in val.items()}
            else:
                snap[key] = _clone({key: val})[key] if state is None else val
        if edited:
            self._edited_snap = snap
        else:
            self._snap = snap

    def restore(self, edited=False):
        """the snapshot's state; False (nothing changed) when the live state no longer holds its rows"""
        live = self.st
        snap = self._edited_snap if edited else self._snap
        if snap is None or live is None:
            return False
        for key in self._ROWS:
            for l, n in (snap.get(key) or {}).items():
                t = (live.get(key) or {}).get(l)
                if t is None or t.shape[0] < n:
                    return False
        st = {}
        for key, val in snap.items():
            if key in self._ROWS and isinstance(val, dict):
                st[key] = {l: live[key][l][:n] for l, n in val.items()}
            else:
                st[key] = _clone({key: val})[key]
        self.st, self.live = st, False
        self.pos = self.st["pos"]
        self.prompt_logits = None
        return True

    def replay_prompt(self, pos):
        """Reuse the retained prompt state after the backend matches the complete token sequence."""
        if self.prompt_logits is None or self.st is None or self.st["pos"] != pos:
            return None
        greedy, self.row = self.prompt_logits
        self.pos, self.live = pos, False
        return greedy

    # ---- reading and writing
    def prefill(self, ids, start, *, checkpoints=()):
        """read ids at positions start ..; returns the greedy next token"""
        self.prompt_logits = None
        if self.st is None or start == 0:
            self.reset()
        if start != self.st["pos"]:
            raise RuntimeError("Flash-Next: prefill at %d, the kept state is at %d" % (start, self.st["pos"]))
        if self.st["pos"] + len(ids) >= self.ctx:
            raise OverflowError("the prompt has %d tokens; context is %d" % (self.st["pos"] + len(ids), self.ctx))
        options = {"_prompt_checkpoints": checkpoints} if checkpoints else {}
        lg = self.gm.logits(list(ids), last_n=1, state=self.st, **options)
        self.row = lg[-1].float()
        self.pos, self.live = self.st["pos"], False
        return int(self.row.argmax())

    def start_drafted(self, ids, n, cancel=None, stop=(), sampler=None):
        """reply of ids with MTP drafts (kindi.qwen4exp_mtp.GraphDrafter.stream; greedy, or sampled with a
        DraftSampler): returns the first token; each step() then gives the next accepted token. The drafter reads the
        prompt itself and holds its own optional paired target and head states."""
        from .qwen4exp_mtp import GraphDrafter
        self.dstats = {}
        self._gen = GraphDrafter(self.gm, k=int(os.environ.get("KINDI_FN_DRAFT_K", "2"))).stream(
            list(ids), n, cancel=cancel, stop=tuple(stop), stats=self.dstats, sampler=sampler,
            prompt_cache=self.draft_prompt_cache)
        self.st, self._snap, self.live, self.pos = None, None, False, len(ids)
        first = int(next(self._gen))
        self._dhist = list(ids) + [first]             # the prompt and the tokens handed out
        return first

    def end_drafted(self):
        if self._gen is not None:
            self._gen.close()
        self._gen = None

    def step(self, tok=None):
        """write tok at the next position (the decoder, loaded from the kept state at the first step); returns the
        greedy next token"""
        if self._gen is not None and tok is not None and int(tok) != self._dhist[-1]:
            # the caller writes another token than the drafter's (the thinking budget closes the thinking): the
            # drafted stream ends; the plain path reads the reply so far with tok, and goes on from there
            h = self._dhist[:-1] + [int(tok)]
            self.end_drafted()
            self.reset()
            return self.prefill(h, 0)
        if self._gen is not None:                     # a drafted reply: the drafter's next accepted token
            self.pos += 1
            try:
                t = int(next(self._gen))
            except StopIteration:
                return int(tok)
            self._dhist.append(t)
            return t
        if not self.live:
            if self.dec is None:
                self.dec = self.gm.decoder(self.ctx)
            self.dec.load(self.st)
            self.live = True
        self.row = self.dec.step(int(tok)).float().reshape(-1)
        self.pos += 1
        return int(self.row.argmax())

    def generate(self, ids, n):
        self.reset()
        t = self.prefill(ids, 0)
        out = [t]
        while len(out) < n:
            out.append(self.step(out[-1]))
        return out

    def drafting_now(self):
        """a drafted reply is running: step() hands out the drafter's tokens (sampled already when sampling)"""
        return self._gen is not None

    def candidates(self, w):
        """(token ids, logits) of the tokens within w of the best, or None when more than 4096 qualify"""
        z = self.row
        idx = (z >= z.max() - w).nonzero().reshape(-1)
        if idx.numel() > 4096:
            return None
        return idx.cpu().numpy().astype(np.int64), z[idx].double().cpu().numpy()

    # ---- telemetry
    def stats(self):
        """the expert and drafting numbers for /health (what the engine reports; empty when it reports nothing)"""
        gm, out = self.gm, {}
        if hasattr(gm, "stats"):                      # the engine's cumulative numbers since load
            try:
                out = dict(gm.stats())
            except Exception:  # noqa: BLE001 - telemetry only
                out = {}
            out.setdefault("mtp_head", bool(gm.mtp))
            hx = out.get("hot_experts")
            if isinstance(hx, dict):                  # (an engine that reports it per card: the total, and per card)
                out["hot_experts_by_card"], out["hot_experts"] = hx, int(sum(hx.values()))
            out["cards"] = len(self.devices)
            if self.dstats:
                out["drafting_last"] = dict(self.dstats)
            return out
        out["hot_experts"] = int(sum(getattr(gm, "hot_count", {}).get(l, 0) for l in range(gm.L)))
        out["mtp_head"] = bool(gm.mtp)
        out["cards"] = len(self.devices)
        log = getattr(self.dec, "step_log", None) if self.dec is not None else None
        if log is not None:
            try:
                rows = log()
            except Exception:  # noqa: BLE001 - telemetry only
                rows = []
            tok = sum(r[1] for r in rows) if rows else 0
            picks = sum(r[4] for r in rows) if rows else 0
            on = sum(r[5] for r in rows) if rows else 0
            if tok:
                out["last"] = {"tokens": tok, "cpu_expert_ms_per_token": round(1000.0 * sum(r[3] for r in rows) / tok, 1),
                               "card_hit_rate": round(on / float(picks), 3) if picks else None}
                self._last_stats = out["last"]
        if "last" not in out and getattr(self, "_last_stats", None):
            out["last"] = self._last_stats
        return out


class CPUDecode:
    """The CPU model keeps one live sequence, including every token fed during decode. With the MTP head beside the
    model (kindi.fn_cpu.Model.has_mtp) replies are drafted (KINDI_FN_DRAFT=0: plain): k drafts a pass
    (KINDI_FN_DRAFT_K, default 2) checked in one window of the main model, greedy or by speculative sampling."""

    draft_prompt_cache = None
    _gen = None          # the drafted reply generator; None = plain decode

    def __init__(self, path, ctx, log):
        import torch
        from .cores import parse_list
        from .fn_cpu import Model
        from .gguf import GGUF
        from .qwen4exp_ref import shards
        if GGUF(shards(path)[0]).kv.get("general.architecture") == "qwen35moe":
            from .a3b_cpu import Model             # Qwen3.6-35B-A3B on the CPU alone (FM_A3B; Ornith-1.5 with its in-file MTP block too)
        selected = os.environ.get("KINDI_FN_CPUS")
        self.model = Model(path, ctx=ctx or 8192, cpus=parse_list(selected) if selected else None, log=log)
        self.ctx = self.model.ctx
        self.history = []
        self.row = None
        self.torch = torch
        self.draft_on = self.model.has_mtp and os.environ.get("KINDI_FN_DRAFT", "auto") != "0"
        self._gen, self.dstats = None, {}
        log("Flash-Next CPU: drafting %s" % ("on" if self.draft_on else "off"))

    @property
    def pos(self):
        return self.model.pos

    def reset(self):
        self.model.reset()
        self.history.clear()
        self.row = None

    def prefill(self, ids):
        self.row = self.torch.from_numpy(self.model.forward(ids)[-1])
        self.history.extend(ids)
        return int(self.row.argmax())

    def start_drafted(self, ids, n, cancel=None, stop=(), sampler=None, mark=None):
        """reply of ids with MTP drafts: returns the first token; each step() then gives the next accepted token.
        mark: where the prompt's generation header starts (the drafted path's prompt cache keeps the state there)"""
        self.dstats = {}
        self.history.clear()                          # (the drafted reply leaves a state the next request rereads)
        self._gen = self.model.drafted(list(ids), n, k=int(os.environ.get("KINDI_FN_DRAFT_K", "2")), sampler=sampler,
                                       stop=tuple(stop), cancel=cancel, stats=self.dstats, mark=mark)
        first = int(next(self._gen))
        self._dhist = list(ids) + [first]
        return first

    def end_drafted(self):
        if self._gen is not None:
            self._gen.close()
        self._gen = None

    def step(self, token):
        if self._gen is not None and int(token) != self._dhist[-1]:
            h = self._dhist[:-1] + [int(token)]       # the caller writes another token: read the reply plainly
            self.end_drafted()
            self.reset()
            return self.prefill(h)
        if self._gen is not None:
            try:
                t = int(next(self._gen))
            except StopIteration:
                return int(token)
            self._dhist.append(t)
            return t
        return self.prefill([token])

    def generate(self, ids, n):
        self.reset()
        output = [self.prefill(ids)]
        while len(output) < n:
            output.append(self.step(output[-1]))
        return output

    def drafting_now(self):
        return self._gen is not None

    @property
    def snap_tokens(self):
        """the tokens of the drafted path's prompt snapshot (for the text match)"""
        s = getattr(self.model, "psnap", None)
        return s["tokens"] if s else None

    # ---- saved sessions (kindi/kvsave.py)
    def state_export(self):
        """the reusable state: the drafted path's prompt snapshot, else the live sequence (plain decode)"""
        s = getattr(self.model, "psnap", None)
        if s is not None:
            return {"tokens": list(s["tokens"]), "arrays": {"state": s["state"], "pending": s["pending"]},
                    "meta": {"kind": "fncpu-psnap"}}
        if not self.history or self.model.pos != len(self.history):
            return None
        return {"tokens": list(self.history), "arrays": {"state": self.model.state_save()},
                "meta": {"kind": "fncpu-live"}}

    def state_import(self, blob):
        a, kind = blob["arrays"], blob["meta"].get("kind")
        if kind == "fncpu-psnap":
            self.model.psnap = {"tokens": list(blob["tokens"]), "state": a["state"], "pending": a["pending"]}
            self.reset()
            self.history.clear()
        elif kind == "fncpu-live":
            self.model.state_load(a["state"])
            self.history[:] = list(blob["tokens"])
            self.row = None
        else:
            raise ValueError("not a state of this engine (%s)" % kind)


PROTOCOL_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


class FlashNextBackend(LightningBackend):
    """The Lightning backend's chat handling with the Flash-Next engine, tokenizer and sampling defaults"""

    name = "Flash-Next"

    def __init__(self, man, cfg, log=print):
        from .gguf import GGUF
        from .lightning_tokenizer import LightningTokenizer
        self.log = log
        self.path = man["model_path"]
        # <think>, </think> and <tool_call> are user-defined tokens (type 4) in this GGUF: whole tokens, as in the
        # model's training (as text pieces, a thinking-off reply starts with <|im_end|>: an empty answer)
        self.tok = LightningTokenizer(GGUF(self.path).kv, user_defined=True)
        self.tok.tokens = self.tok.vocab
        self.stop_ids = {self.tok.eos} | {i for i, t in enumerate(self.tok.types) if t == 3}
        # in ggml-org's Qwen4-35B-A3B GGUF the thinking and tool-call tags are control tokens (type 3): they are part
        # of the reply there, not its end (stopping on them ended every reply at </think> or <tool_call>)
        self.stop_ids -= {self.tok.sid[t] for t in PROTOCOL_TAGS if t in self.tok.sid}
        self.im_start = self.tok.sid[_lg.IM_START]
        self.cpu = os.environ.get("KINDI_DEVICE", "gpu").lower() == "cpu"
        engine = CPUDecode if self.cpu else Engine
        lora = cfg.get("lora") or os.environ.get("KINDI_LORA", "")
        if lora and self.cpu:
            raise SystemExit("kindi: LoRA adapters need the card engine (KINDI_DEVICE=gpu)")
        self.eng = engine(self.path, ctx=int(cfg["ctx"]), log=log, **({"lora": lora} if lora else {}))
        self.cached, self.snap = [], []
        # LoRA (kindi/lora_qx.py): the adapter a request names, else the server's default (the first --lora, or
        # KINDI_LORA_ACTIVE); "base" runs the adapted path with every adapter off
        self.lora = getattr(self.eng.gm, "lora", None) if not self.cpu else None
        self.lora_default = (self.lora.active, self.lora.active_scale) if self.lora else (None, 0.0)
        if os.environ.get("KINDI_FN_SELFCHECK", "1") != "0":
            self.selfcheck()

    def adapter_for(self, req):
        """the request's adapter -> (name or None, scale or None). Fields: "adapter" (a name, or "base" / "none"),
        "adapter_scale"; or a model alias "<anything>+<name>", or the adapter's own name. ValueError for an unknown
        name."""
        name = req.get("adapter", req.get("lora"))
        model = str(req.get("model") or "")
        if name is None and self.lora is not None:
            if "+" in model:
                name = model.rsplit("+", 1)[1]
            elif model in self.lora.adapters or model in ("base", "kindi-base"):
                name = model
        scale = req.get("adapter_scale", req.get("lora_scale"))
        if scale is not None:
            try:
                scale = float(scale)
            except (TypeError, ValueError):
                raise ValueError("adapter_scale must be a number")
        if name is None:
            if self.lora is None:
                return None, None
            if scale is not None and self.lora_default[0] is not None:
                return self.lora_default[0], scale
            return self.lora_default
        name = str(name)
        if name in ("base", "none", "kindi-base", ""):
            return None, None
        if self.lora is None:
            raise ValueError("adapter %r: this server has no LoRA adapters (kindi serve --lora FILE)" % name)
        if name not in self.lora.adapters:
            raise ValueError("adapter %r is not loaded (loaded: %s)" % (name, ", ".join(self.lora.names())))
        return name, scale

    def use_adapter(self, req):
        """switch the card slots to the request's adapter; a switch drops the kept prompt states (they were read
        with the other adapter)"""
        if self.lora is None:
            return
        name, scale = self.adapter_for(req)
        if self.lora.activate(name, scale):
            self.cached, self.snap, self._prompt = [], [], []
            self.eng.st = None
            self.eng.prompt_logits = None
            if getattr(self.eng, "draft_prompt_cache", None) is not None:
                self.eng.draft_prompt_cache.clear()
            self.log("LoRA: %s (scale %s)" % (name or "base", self.lora.active_scale))

    def selfcheck(self):
        """before the first request: the same greedy tokens twice from the same prompt, not a degenerate run"""
        from .lightning_chat import render
        ids = self.tok.encode(render(self.path, [{"role": "user", "content": "Count from one to ten in words."}],
                                     enable_thinking=False))
        a = self.eng.generate(ids, 10)
        b = self.eng.generate(ids, 10)
        self.cached, self.snap = [], []
        ok = lambda t: len(set(t)) > 3 and t[0] not in self.stop_ids
        # fast mode (the default) drops CPU expert picks at a high router rank, and which experts are on the CPU
        # changes as the card cache fills after the first run: two runs can then differ at a near-tie. The exact
        # path (KINDI_FAST=0) must repeat token for token; fast mode must give two sound runs with the same start.
        exact = self.cpu or os.environ.get("KINDI_FAST", "1") != "1"
        if not exact and ok(a) and ok(b) and a[0] != b[0]:
            # K6 (C6): the first tokens of two sound runs differ at a near-tie (the card cache filled between them, so
            # other experts were on the CPU). A third run decides: it must agree with one of them
            c = self.eng.generate(ids, 10)
            self.cached, self.snap = [], []
            self.log("Flash-Next self-check: fast mode, the first tokens differ (%d / %d); a third run gives %d"
                     % (a[0], b[0], c[0]))
            if ok(c) and c[0] in (a[0], b[0]):
                b = c if c[0] == a[0] else b
                a = a if c[0] == a[0] else c
        if not (ok(a) and ok(b) and (a == b if exact else a[0] == b[0])):
            raise RuntimeError("Flash-Next self-check failed: %s / %s" % (a, b))
        if a != b:
            self.log("Flash-Next self-check: fast mode, the second run differs after token %d (KINDI_FAST=0 is exact)"
                     % next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))))
        self.log("Flash-Next self-check: %s" % repr(self.tok.decode(a))[:60])

    def _pick(self, greedy, temperature, top_p, top_k, rng, min_p=0.0, penalty=None):
        if temperature <= 0 and (penalty is None or penalty[0] <= 1.0 or greedy not in penalty[1]):
            return greedy
        if self.eng.drafting_now():                   # drafted sampling: the drafter drew this token (DraftSampler)
            return greedy
        got = band(self.eng.row, temperature)
        if got is None:
            return greedy
        idx, p = row_dist(self.eng.row, temperature, top_p, top_k, min_p, penalty, got=got)
        if temperature <= 0:
            return int(idx[0])
        return int(rng.choice(idx, p=p))

    def drop_state(self):
        """after an engine error (a CUDA out-of-memory): forget the kept prompt, its snapshot and the decoder's live
        state, and give PyTorch's cached blocks back, so the next request starts from a clean card"""
        import gc
        import torch
        self._prompt, self.snap, self.cached = [], [], []
        eng = self.eng
        if not self.cpu:
            eng.reset()
            eng.live = False
            dec = getattr(eng, "dec", None)
            if dec is not None and hasattr(dec, "free_windows"):
                dec.free_windows()            # (captured again at the next window)
            gc.collect()                      # (tensors of the failed read still held by reference cycles)
            for d in getattr(eng.gm, "devices", []):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()

    def _read(self, ids):
        """_read_once(); a CUDA out-of-memory there (before any token of the reply exists) is logged, the kept state is
        dropped and the cached blocks given back, and the prompt is read once more from a clean card. 0.9.5 (reality,
        3090, all experts on the card, 2.6 GB free): a 15K-token agent prompt read after a load test's requests ran
        out of card memory and the error went back to the client, with no journal line."""
        import torch
        try:
            return self._read_once(ids)
        except torch.cuda.OutOfMemoryError as e:
            self.log(self.name + ": CUDA out of memory reading a %d-token prompt (%s); kept state dropped, reading "
                     "it again from a clean card" % (len(ids), str(e).splitlines()[0][:160] if str(e) else ""))
        self.drop_state()
        try:
            return self._read_once(ids, joint_checkpoints=False)
        except torch.cuda.OutOfMemoryError as e:
            self.log(self.name + ": CUDA out of memory again for the %d-token prompt: %s" % (len(ids), e))
        # 1.1.2: then a step down. The layer-major read holds the experts of KINDI_QXG_LM_TOK tokens at once (8,192 by
        # default); a pick's row does not depend on its batch, so a smaller batch gives the same bits with a lower
        # peak. Last, the prompt chunk by chunk without the layer-major buffers: slower, but the request is answered.
        # Public 1.1.1 on a 3090 at --ctx 32768 ran out of memory twice on a 29,069-token prompt and failed it.
        gm = getattr(self.eng, "gm", None)
        if not self.cpu and gm is not None and getattr(gm, "layer_major", False):
            for step in ("batch", "chunks"):
                self.drop_state()
                old_tok, old_lm = os.environ.get("KINDI_QXG_LM_TOK"), gm.layer_major
                failed = None
                try:
                    if step == "batch":
                        if int(old_tok or "8192") <= 2048:
                            continue
                        os.environ["KINDI_QXG_LM_TOK"] = "2048"
                        self.log(self.name + ": reading the %d-token prompt in 2,048-token expert batches" % len(ids))
                    else:
                        gm.layer_major = False
                        self.log(self.name + ": reading the %d-token prompt chunk by chunk (no layer-major buffers)"
                                 % len(ids))
                    return self._read_once(ids, joint_checkpoints=False)
                except torch.cuda.OutOfMemoryError as e:
                    failed = str(e).splitlines()[0][:160] if str(e) else ""
                finally:
                    gm.layer_major = old_lm
                    if old_tok is None:
                        os.environ.pop("KINDI_QXG_LM_TOK", None)
                    else:
                        os.environ["KINDI_QXG_LM_TOK"] = old_tok
                self.log(self.name + ": CUDA out of memory in the %s step too: %s" % (step, failed))
        # (outside the except block: an error raised inside it would carry the out-of-memory error and its frames,
        # whose tensors then stayed allocated while the server kept the error: the next request, even 512 tokens,
        # found 0.08 GB free on the 3090)
        self.drop_state()
        raise RuntimeError("kindi: the card has no room for this %d-token prompt now (out of memory after "
                           "freeing the kept state); retry, or lower the context" % len(ids))

    def _read_once(self, ids, *, joint_checkpoints=True):
        """the kept state holds the last prompt (not its reply): reuse it when ids continues that prompt, or the copy
        at its last assistant header; else read from the start"""
        eng = self.eng
        if self.cpu:
            # the live sequence (prompt + reply) when ids continue it; else the prompt snapshot at the last request's
            # generation header (1.0 R1: the chat template renders a reply again differently, so the next turn
            # rarely continues the live sequence; KINDI_FN_CPU_PCACHE=0: off)
            pc = os.environ.get("KINDI_FN_CPU_PCACHE", "1") != "0"
            start = len(eng.history)
            if eng.pos != start or start >= len(ids) or ids[:start] != eng.history:
                snap = getattr(eng.model, "psnap", None) if pc else None
                n = len(snap["tokens"]) if snap else 0
                if snap and n < len(ids) and ids[:n] == snap["tokens"]:
                    eng.reset()
                    eng.model.state_load(snap["state"])
                    eng.history.extend(snap["tokens"])
                    start = n
                else:
                    eng.reset()
                    start = 0
            reused = start
            mark = eng.model.snap_point(max((i for i, t in enumerate(ids) if t == self.im_start), default=-1))
            if pc and mark is not None and start < mark < len(ids):
                eng.prefill(ids[start:mark])
                eng.model.psnap = {"tokens": list(ids[:mark]), "state": eng.model.state_save(), "pending": None}
                start = mark
            greedy = eng.prefill(ids[start:])
            self._prompt = list(ids)
            self.cached = list(ids)
            return greedy, reused
        prev = getattr(self, "_prompt", [])
        replay_mode = os.environ.get("KINDI_FN_REPEAT_LOGITS", "auto")
        replay = ((replay_mode == "1" or replay_mode == "auto" and getattr(eng.gm, "flash_stream", False))
                  and getattr(eng.gm.ref, "arch", "qwen4exp") == "qwen4exp")
        if replay and prev == ids:
            greedy = eng.replay_prompt(len(ids))
            if greedy is not None:
                return greedy, len(ids)
        eng.prompt_logits = None
        edited = getattr(self, "_edited_prefix", ())
        edit_policy = os.environ.get("KINDI_QXG_EDIT_PREFIX", "0")
        chunk = getattr(eng.gm, "prompt_chunk", 0) if edit_policy in ("1", "layer-major") else 0
        if prev and _lg._lcp(prev, ids) == len(prev) and len(prev) < len(ids) and eng.st is not None \
                and eng.st["pos"] == len(prev):
            start = len(prev)
        elif self.snap and _lg._lcp(self.snap, ids) == len(self.snap) and len(self.snap) < len(ids) and eng.restore():
            start = len(self.snap)
        elif chunk and edited and len(edited) < len(ids) and _lg._lcp(edited, ids) == len(edited) \
                and eng.restore(edited=True):
            start = len(edited)
            self.snap = []
        else:
            eng.reset()
            start = 0
            self.snap = []
            if chunk:
                self._edited_prefix = ()
        reused = start
        mark = max((i for i, t in enumerate(ids) if t == self.im_start), default=-1)
        checkpointed = (joint_checkpoints and edit_policy == "layer-major" and chunk and start < mark < len(ids)
                        and chunk < len(ids) - start <= getattr(eng.gm, "lm_cap", 1 << 30)
                        and (mark - start) // chunk == (len(ids) - start - 1) // chunk
                        and getattr(eng.gm, "layer_major", False) and len(eng.gm.devices) == 1)
        if checkpointed:
            edit_mark = start + (mark - start - 1) // chunk * chunk
            header_state = eng.gm.new_state()
            header_state["pos"] = mark
            checkpoints = [header_state]
            if edit_mark >= 2 * chunk and edit_mark > start:
                edit_state = eng.gm.new_state()
                edit_state["pos"] = edit_mark
                checkpoints.append(edit_state)
            greedy = eng.prefill(ids[start:], start, checkpoints=checkpoints)
            eng.snapshot(state=header_state)
            self.snap = list(ids[:mark])
            if len(checkpoints) == 2:
                eng.snapshot(edited=True, state=edit_state)
                self._edited_prefix = list(ids[:edit_mark])
        elif start < mark:
            if chunk:
                edit_mark = start + (mark - start - 1) // chunk * chunk
                if edit_mark >= 2 * chunk and edit_mark > start:
                    eng.prefill(ids[start:edit_mark], start)
                    eng.snapshot(edited=True)
                    self._edited_prefix = list(ids[:edit_mark])
                    start = edit_mark
            eng.prefill(ids[start:mark], start)
            eng.snapshot()
            self.snap = list(ids[:mark])
            start = mark
        if not checkpointed:
            greedy = eng.prefill(ids[start:], start)
        if replay:
            eng.prompt_logits = greedy, eng.row.clone()
        self._prompt = list(ids)
        self.cached = list(ids)
        return greedy, reused

    def _read_drafted(self, ids):
        """Read and draft with the MTP head and the request's sampling settings."""
        d = self._draft
        sampler = None
        if d["sampled"]:
            s = self._samp
            sampler = DraftSampler(s["temperature"], s["top_p"], s["top_k"], s["min_p"], s["rp"], s["rlast"], self._rng)
        kw = {}
        if self.cpu:
            kw["mark"] = max((i for i, t in enumerate(ids) if t == self.im_start), default=None)
        else:
            self.eng.prompt_logits = None
        greedy = self.eng.start_drafted(ids, d["n"], cancel=d["cancel"], stop=sorted(self.stop_ids), sampler=sampler,
                                        **kw)
        self._prompt, self.cached, self.snap = (list(ids) if self.eng.draft_prompt_cache is not None else []), [], []
        return greedy, self.eng.dstats.get("reused", 0)

    def generate(self, K, req, cancel=None):
        self.use_adapter(req)
        # Qwen's sampling defaults for the request's thinking mode (MODEL_SAMPLING of the Lightning backend)
        kw = req.get("chat_template_kwargs") or {}
        thinking = kw.get("enable_thinking", req.get("enable_thinking", True)) is not False
        saved = dict(_lg.MODEL_SAMPLING)
        _lg.MODEL_SAMPLING.update(SAMPLING_THINK if thinking else SAMPLING_PLAIN)
        # drafting, when the engine can draft: a greedy request (temperature 0 given, no repeat penalty) takes the
        # drafter's greedy stream, as in 0.7.0; any other request (0.7.1) drafts with speculative sampling
        # (DraftSampler: the output is distributed as plain sampling). KINDI_FN_DRAFT_SAMPLED=0: sampled requests
        # decode plainly
        greedy_t = req.get("temperature") is not None and float(req.get("temperature")) <= 0
        greedy_req = greedy_t and float(req.get("repeat_penalty") or 1.0) <= 1.0
        sampled_ok = not greedy_t and os.environ.get("KINDI_FN_DRAFT_SAMPLED", "1") != "0"
        self._draft = None
        if self.eng.draft_on and (greedy_req or sampled_ok) and not req.get("_kindi_check"):
            n = int(req.get("max_tokens") or req.get("max_completion_tokens") or K.cfg["max_tokens"])
            self._draft = {"n": n, "cancel": (lambda: cancel.is_set()) if cancel is not None else None,
                           "sampled": not greedy_req}
        read = self._read
        if self._draft is not None:
            self._read = self._read_drafted
        try:
            for item in LightningBackend.generate(self, K, req, cancel):
                if item[0] == "done":
                    item[1]["timing"]["engine"] = "flash-next"
                yield item
        finally:
            self._read = read
            self.eng.end_drafted()
            _lg.MODEL_SAMPLING.clear()
            _lg.MODEL_SAMPLING.update(saved)
            self.cached = list(getattr(self, "_prompt", []))
            if self._draft is not None and self.eng.dstats:
                K.last_spec = {"drafted": self.eng.dstats.get("drafted", 0), "accepted": self.eng.dstats.get("accepted", 0),
                               "passes": self.eng.dstats.get("passes", 0), "sampled": bool(self._draft["sampled"])}

    # ---- /health
    def drafting(self):
        """the MTP head is loaded by default; greedy requests draft with it when KINDI_FN_DRAFT=1 and the card can
        (sm_50+, one card, KINDI_QXG_PASS=1)"""
        if self.cpu:
            on = bool(self.eng.draft_on)
            return {"enabled": on, "method": "mtp" if on else None, "drafter": "MTP head" if on else None}
        on = bool(self.eng.draft_on)
        return {"enabled": on, "method": "mtp" if self.eng.gm.mtp else None,
                "drafter": "MTP head" if self.eng.gm.mtp else None}

    def health_extra(self):
        """the card fields (the engine is PyTorch, not CuPy) and the expert numbers"""
        if self.cpu:
            out = {"device": "cpu", "experts": {"cards": 0, "hot_experts": 0, "mtp_head": bool(self.eng.model.has_mtp)}}
            if self.eng.dstats:
                out["drafting_last"] = dict(self.eng.dstats)
            return out
        torch = self.eng.torch
        out = {"experts": self.eng.stats(), "device": "gpu"}
        try:
            dv = self.eng.devices[0] if self.eng.devices else 0
            free, total = torch.cuda.mem_get_info(dv)
            out["gpu_free_mib"], out["gpu_total_mib"] = round(free / 1048576.0), round(total / 1048576.0)
            p = torch.cuda.get_device_properties(dv)
            u = getattr(p, "uuid", None)
            if u is not None:
                out["gpu_uuid"] = "GPU-" + str(u)
            bus = getattr(p, "pci_bus_id", None)
            if bus is not None:
                out["gpu_pci"] = "%08x:%02x:%02x.0" % (getattr(p, "pci_domain_id", 0), bus, getattr(p, "pci_device_id", 0))
        except Exception:  # noqa: BLE001 - telemetry only
            pass
        return out
