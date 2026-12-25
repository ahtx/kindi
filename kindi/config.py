"""Kindi configuration.

Precedence (later wins): built-in defaults < config file < environment (KINDI_<KEY>) < command-line flags.
The config file is INI with a [kindi] section; it is looked for at --config, $KINDI_CONFIG, ./kindi.conf and
~/.kindi/kindi.conf, in that order. See kindi.conf.example for every key.
"""
import configparser
import json
import os
import re

DEFAULTS = {
    # where things live
    "pack": "~/.kindi/pack",            # the converted model (kindi convert)
    "state_dir": "~/.kindi/state",      # saved prompt openings, head mode, kernel cache
    # server
    "host": "127.0.0.1",                # 0.0.0.0 to serve the LAN
    "port": "8093",
    "api_key": "",                      # if set, clients must send Authorization: Bearer <api_key>
    "model_name": "auto",              # infer the reported id from the selected pack
    "queue_max": "64",                  # generation requests that may wait for a slot; more get HTTP 429 (0: no cap)
    "max_body_mb": "32",                # largest request body; a larger one gets HTTP 413
    "rate_limit_per_min": "0",          # requests per client address in any minute; more get HTTP 429 (0: off)
    # engine
    "ctx": "24576",                     # requested context; each backend clamps it to available device memory
    "slots": "1",                       # requests written at the same time (decode slots, plan engine with KINDI_TC=1)
    "lora": "",                         # LoRA adapter: a PEFT folder / file, or the hash of one converted into the pack
    "inkling_engine": "upstream",       # Inkling-2-Mini: upstream (kindi's own engine) | p4 (the small-card engine, kindi/inkling2p)
    "exact": "0",                       # Inkling p4 engine only: 1 = exact mode, every default that changes the computed function off (docs/INKLING2P.md)
    "head": "exact",                    # exact | fast (shortlist head, ~15% faster, approximate)
    "fast_clusters": "256",             # clusters scored by the fast head
    "tandem_vram_mb": "0",              # tandem GPU ceiling in MiB (0: no ceiling)
    "tandem_reserve_mb": "512",         # free card memory the tandem planner leaves for the display/driver
    # prompt cache
    "checkpoint_every": "256",          # recurrent-state checkpoint spacing (tokens)
    "prefix_max": "8",                  # saved prompt openings kept on disk
    "prefix_min": "512",                # smallest opening worth saving (tokens)
    "park_max": "3",                    # other conversations kept in host RAM
    "checkpoint_budget_mb": "0",        # host RAM for checkpoints and parked conversations (0: 20% of the RAM)
    "turn_save": "1",                   # 1: save the state at the end of each turn to disk, in the background
    "turn_keep": "4",                   # saved turns: conversations kept on disk (the newest turn of each)
    "turn_disk_mb": "4096",             # saved turns: disk space they may use
    "turn_min": "64",                   # saved turns: shortest conversation worth saving (tokens)
    "conv_block": "1024",               # Inkling p4 engine: block prefix cache, tokens per block (multiple of 64)
    "conv_ram_mb": "",                  # ... host RAM for blocks (empty: min(4096, 25% of MemAvailable) at start)
    "conv_disk_mb": "",                 # ... disk for blocks (empty: min(65536, 50% of free space))
    "conv_dir": "",                     # ... directory (empty: <state_dir>/inkling2-blocks)
    "repeat_stop": "0",                 # 1: stop a reply caught in a repeating loop (close it while thinking)
    "lookup": "5",                      # Nanbeige: prompt-lookup drafting, up to this many tokens per check (0: off)
    "mtp_head": "",                     # Nanbeige: an MTP head file, a second draft source (empty: none)
    "draft_model": "",                  # dense Llama-family files: a smaller GGUF of the same vocabulary for lossless speculative decoding (empty: off)
    "draft_k": "4",                     # dense speculative decoding: drafted tokens per round
    "kv_cache": "auto",                 # Nanbeige: the K/V cache, auto, f16 or q8_0 (auto: f16 when it fits, else q8_0)
    "turbo": "0",                       # 1: the faster settings with slightly different output (kindi turbo lists them)
    "reasoning_effort": "",             # 27B template: xhigh | medium | low (empty: the template default, xhigh)
    # generation defaults (a request's own values win)
    "max_tokens": "1024",
    "temperature": "0.7",
    "top_p": "0.8",
    "top_k": "20",
    "min_p": "0",                       # 0: off; else drop the tokens below min_p times the best one's probability
    "repeat_penalty": "1.0",            # 1.0: off; llama.cpp's repeat penalty (the output is then not token-exact)
    "repeat_last_n": "64",              # the tokens that repeat_penalty looks at (-1: the whole context)
}

EMPTY_INT_OK = {"conv_ram_mb", "conv_disk_mb"}     # empty = not set: the block cache suggests a size at start
INT_KEYS = {"exact", "conv_block", "conv_ram_mb", "conv_disk_mb", "queue_max", "max_body_mb", "rate_limit_per_min", "repeat_stop", "lookup", "draft_k", "port", "ctx", "slots", "tandem_vram_mb", "tandem_reserve_mb", "fast_clusters", "checkpoint_every", "checkpoint_budget_mb", "prefix_max", "prefix_min", "park_max",
            "turn_save", "turn_keep", "turn_disk_mb", "turn_min",
            "max_tokens", "top_k", "repeat_last_n"}
FLOAT_KEYS = {"temperature", "top_p", "min_p", "repeat_penalty"}
PATH_KEYS = {"pack", "state_dir"}


class Config(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def path(self, k, *more):
        return os.path.join(self[k], *more)


def _candidates(explicit):
    if explicit:
        return [explicit]
    out = []
    if os.environ.get("KINDI_CONFIG"):
        out.append(os.environ["KINDI_CONFIG"])
    out += ["kindi.conf", os.path.expanduser("~/.kindi/kindi.conf")]
    return out


BONSAI25_HEAD = "bonsai25-mtp.npz"


def _sm_major():
    """the compute capability major of the first visible CUDA card (0 when there is none), without a context"""
    try:
        import ctypes
        from kindi.gpudrv import libcuda
        cu, dev, major = libcuda(), ctypes.c_int(0), ctypes.c_int(0)
        if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), 0) or cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev):
            return 0
        return major.value
    except (OSError, AttributeError):
        return 0


def _bonsai_release(man):
    """The catalog id of a Ternary-Bonsai-2 release pack ("bonsai-27b"), found by its source sha256; else None."""
    from .catalog_id import variant_for
    v = variant_for(man)
    mid = v.get("model_id") if v and v.get("family") == "bonsai-ternary" else None
    return mid if mid and mid.startswith("bonsai-") else None


def _bonsai25_mtp(cfg):
    """Bonsai 2.5 27B with its MTP head in the pack (python -m kindi.bonsai25_mtp) on an sm_80+ card: two-draft MTP on
    the tensor-core plan engine by default (0.8, RTX 3090: write 85-87 -> 135-167 tok/s, the same greedy tokens).
    Any KINDI_SPEC setting (KINDI_SPEC=0: off) wins."""
    head = os.path.join(cfg.get("pack") or "", BONSAI25_HEAD)
    if cfg.get("model_name") != "bonsai25-27b" or "KINDI_SPEC" in os.environ or not os.path.isfile(head):
        return
    if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or _sm_major() < 8:
        return
    for k, v in (("KINDI_TC", "1"), ("KINDI_FD", "1"), ("KINDI_SPEC", "mtp"), ("KINDI_SPEC_K", "2"),
                 ("KINDI_MTP_HEAD", head)):
        os.environ.setdefault(k, v)


SELECTION = "kindi-use.json"      # written by `kindi use` next to packs/ when KINDI_PACK in the environment is a folder


def pack_home(pack):
    """the folder that holds models/ and packs/ for PACK (/data for /data/pack-27b and for /data/packs/ID)"""
    base = os.path.dirname(os.path.normpath(os.path.expanduser(pack)))
    if os.path.basename(base) == "packs":
        base = os.path.dirname(base)
    return base or "."


def _use_selection(env_pack, env_name):
    """the `kindi use` choice that replaces KINDI_PACK=ENV_PACK, or None.

    A container keeps the KINDI_PACK that the installer gave it, so `kindi use` cannot change the environment. It
    records the pack it selected and the KINDI_PACK value it replaces in PACK_HOME/kindi-use.json. That choice wins only
    while KINDI_PACK still has that value: a new KINDI_PACK (a new install, or a container made again) wins over it."""
    path = os.path.join(pack_home(env_pack), SELECTION)
    try:
        with open(path) as f:
            sel = json.load(f)
    except (OSError, ValueError):
        return None
    norm = lambda p: os.path.abspath(os.path.expanduser(p or ""))
    if norm(sel.get("replaces_pack")) != norm(env_pack) or not os.path.isfile(os.path.join(sel.get("pack", ""),
                                                                                           "kindi_pack.json")):
        return None
    sel["path"] = path
    sel["keep_name"] = env_name is not None and env_name != sel.get("replaces_model_name")
    return sel


def load(explicit=None, overrides=None):
    vals = dict(DEFAULTS)
    set_by_user = set()                 # the keys the user set (file, KINDI_<KEY>, flags), not the built-in defaults
    source, file_pack = None, False
    for p in _candidates(explicit):
        if p and os.path.exists(p):
            cp = configparser.ConfigParser()
            cp.read(p)
            if cp.has_section("kindi"):
                for k, v in cp.items("kindi"):
                    if k not in DEFAULTS:
                        raise SystemExit("kindi: unknown config key %r in %s" % (k, p))
                    vals[k] = v
                    set_by_user.add(k)
            file_pack = cp.has_option("kindi", "pack")
            source = p
            break
        if explicit:
            raise SystemExit("kindi: config file not found: %s" % p)
    pack_source = "config file %s" % source if file_pack else "built-in default"
    for k in DEFAULTS:
        e = os.environ.get("KINDI_" + k.upper())
        if e is not None:
            vals[k] = e
            set_by_user.add(k)
    if "KINDI_PACK" in os.environ:
        pack_source = "KINDI_PACK in the environment"
        sel = _use_selection(os.environ["KINDI_PACK"], os.environ.get("KINDI_MODEL_NAME"))
        if sel:
            vals["pack"] = sel["pack"]
            if not sel["keep_name"]:
                vals["model_name"] = "auto"
            pack_source = "kindi use %s (%s), which replaces KINDI_PACK=%s" % (sel.get("model", "?"), sel["path"],
                                                                              os.environ["KINDI_PACK"])
    if vals["inkling_engine"].strip() == "p4" or os.environ.get("KINDI_INKLING_ENGINE") == "p4" or (overrides or {}).get("inkling_engine") == "p4":
        from .inkling2p.exact import from_env     # KINDI_EXACT / KINDI_FAST=0 / INK2_EXACT=1: only read for the p4 engine
        try:
            want = from_env(os.environ)
        except ValueError as e:
            raise SystemExit("kindi: %s (KINDI_EXACT / KINDI_FAST / INK2_EXACT)" % e)
        if want is not None:
            vals["exact"] = "1" if want else "0"
            set_by_user.add("exact")
    for k, v in (overrides or {}).items():
        if v is not None:
            vals[k] = str(v)
            set_by_user.add(k)
            if k == "pack":
                pack_source = "--pack on the command line"
    cfg = Config()
    cfg.explicit = frozenset(set_by_user)
    for k, v in vals.items():
        v = v.strip()
        if k == "exact":
            from .inkling2p.exact import parse_bool
            try:
                cfg[k] = int(parse_bool(v))
            except ValueError as e:
                raise SystemExit("kindi: exact: %s" % e)
        elif k in INT_KEYS:
            cfg[k] = v if (v == "" and k in EMPTY_INT_OK) else int(v)
        elif k in FLOAT_KEYS:
            cfg[k] = float(v)
        elif k in PATH_KEYS:
            cfg[k] = os.path.abspath(os.path.expanduser(v))
        elif k == "lora" and v:
            cfg[k] = os.path.expanduser(v)
        else:
            cfg[k] = v
    if cfg["model_name"] == "auto":
        manifest = os.path.join(cfg["pack"], "kindi_pack.json")
        m = json.load(open(manifest)) if os.path.isfile(manifest) else {}
        if m.get("model_id"):
            cfg["model_name"] = m["model_id"]
        elif m.get("model") == "Ternary-Bonsai-2.5-27B":
            cfg["model_name"] = "bonsai25-27b"
        elif m.get("backend") in ("kindi_gemma4", "kindi_lightning", "kindi_qwen4exp", "kindi_inkling2", "kindi_inkling2p"):
            cfg["model_name"] = m.get("model_id") or m.get("model_name") or m.get("model") or "gemma4"
        elif _bonsai_release(m):
            # a Ternary-Bonsai-2 release file, known by its sha256 whatever its file name (kindi.catalog_id)
            cfg["model_name"] = _bonsai_release(m).replace("bonsai-", "bonsai2-", 1)
        else:
            # the GGUF's general.name, then its file name: some files name the model only "Hf"
            size = None
            for text in (m.get("model") or "", m.get("source_file") or ""):
                size = re.search(r"(\d+(?:\.\d+)?)b(?:\b|-|_)", text.lower())   # Ternary-Bonsai-2-9B -> 9b
                if size:
                    break
            cfg["model_name"] = "bonsai2-%sb" % (size.group(1) if size else "2")
    _bonsai25_mtp(cfg)
    if cfg["inkling_engine"] not in ("upstream", "p4"):
        raise SystemExit("kindi: inkling_engine must be upstream or p4, not %r" % cfg["inkling_engine"])
    if cfg["head"] not in ("exact", "fast"):
        raise SystemExit("kindi: head must be exact or fast, not %r" % cfg["head"])
    cfg["source"] = source or "(built-in defaults)"
    cfg["pack_source"] = pack_source
    return cfg
