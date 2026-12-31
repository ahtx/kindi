"""kindi - command line.

  kindi convert MODEL.gguf      build the weight pack from the PTQ1_0 GGUF (once; ~1 minute)
  kindi fast-head               build the cluster file for the fast head (optional; ~2 minutes)
  kindi verify                  check greedy output against llama.cpp's reference (token for token)
  kindi bench                   measure speed and GPU memory
  kindi io                      measure this host's memory-tier rates (RAM copy, disk read, PCIe)
  kindi serve                   run the OpenAI-compatible server
  kindi chat                    chat in the terminal (no server needed; saves the session unless --no-record;
                                --resume SESSION_ID continues a saved session in place)
  kindi sessions                list, triage, tag and export chat sessions as raw markdown
  kindi head exact|fast         choose the output head of a running server (next request, no restart)
  kindi connect [AGENT]         point a coding agent (opencode, claude, codex, pi, hermes, openclaw) at the server;
                                --dry-run shows the change, --undo AGENT puts the old settings back
  kindi launch AGENT [-- ARGS]  start Claude Code or GitHub Copilot CLI connected to the server without changing its
                                settings (no config file is changed); AGENT: claude, copilot; --model, --ctx,
                                --output, --url, --dry-run; after --: agent arguments (--continue, --resume, -p ...)
  kindi info                    show the configuration, the pack and the GPU
  kindi intel-info              read-only Intel probe: CPU, display, NPU, Level Zero and OpenVINO
  kindi check                   first-run checks: folders, disk, NVIDIA driver, runtime libraries
  kindi logs                    the log folder (one for every Kindi program) and the last error
  kindi reset                   delete the caches, saved state and downloaded runtimes (--models: the models too)
  kindi uninstall               remove the installed Kindi for Windows (--purge: the models and settings too)
Global options: --config FILE, --pack DIR, --state-dir DIR, --ctx N.
Tandem: verify/bench/serve/chat accept --tandem cpu-first|gpu-first --tandem-cpu-layers N|LIST|gdn:N
        and --tandem-gpu auto|plan|plain (the plan engine owner frees the offloaded layers' VRAM),
where LIST is an explicit layer set (0,1,2,4 or 0-2,4-6) and gdn:N moves the first N gated-delta
(non-attention) layers to the CPU, which keeps decode flat with context."""
import argparse
import json
import os
import re
import sys
import time

from . import __version__
from . import config as C


def log(msg):
    sys.stdout.write("[kindi %s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stdout.flush()


def cmd_sessions(cfg, a):
    """kindi sessions list|show|export|triage|tag|status|import (host-only; reads state_dir/sessions)."""
    from .sessions import SessionStore, STATUSES
    st = SessionStore(os.path.join(cfg["state_dir"], "sessions"))

    def _flags(r):
        out = ""
        if r.get("unread"):
            out += "  [unread]"
        if r.get("protected"):
            out += "  [protected]"
        return out
    if a.action == "list":
        rows = st.list(status=a.status, tag=a.tag)
        if not rows:
            log("no sessions")
            return 0
        for r in rows:
            log("%s  %-24s %-13s %d msgs  %s%s" % (r["id"], r["title"][:24], r["status"],
                                               len(r.get("messages") or []),
                                               ",".join(r.get("tags") or []), _flags(r)))
        return 0
    if a.action == "show":
        if not a.id:
            raise SystemExit("kindi sessions show: give a session id")
        rec = st.get(a.id[0])
        st.mark_read(a.id[0])
        sys.stdout.write(st.export_markdown(rec))
        return 0
    if a.action == "triage":
        rows = st.triage()
        if not rows:
            log("triage queue is empty")
            return 0
        for r in rows:
            log("%s  %-24s %-13s %d msgs  %s%s" % (r["id"], r["title"][:24], r["status"],
                                               len(r.get("messages") or []),
                                               ",".join(r.get("tags") or []), _flags(r)))
        return 0
    if a.action == "protect":
        if not a.id:
            raise SystemExit("kindi sessions protect: give a session id")
        rec = st.set_protected(a.id[0], on=not a.off)
        log("session %s %sprotected" % (a.id[0], "un" if a.off else ""))
        return 0
    if a.action == "export":
        if not a.id:
            raise SystemExit("kindi sessions export: give at least one session id")
        for sid in a.id:
            path = st.export_file(st.get(sid), a.out or os.getcwd())
            log("exported %s -> %s" % (sid, path))
        return 0
    if a.action == "tag":
        if not a.id or not a.tag:
            raise SystemExit("kindi sessions tag: give a session id and --tag")
        st.add_tag(a.id[0], a.tag)
        log("tagged %s with %s" % (a.id[0], a.tag))
        return 0
    if a.action == "status":
        if not a.id or not a.status:
            raise SystemExit("kindi sessions status: give a session id and --status")
        if a.status not in STATUSES:
            raise SystemExit("kindi sessions: status must be one of %s (got %r)" % (STATUSES, a.status))
        st.set_status(a.id[0], a.status)
        log("session %s -> %s" % (a.id[0], a.status))
        return 0
    if a.action == "import":
        if not a.id:
            raise SystemExit("kindi sessions import: give a markdown file (or - for stdin)")
        text = sys.stdin.read() if a.id[0] == "-" else open(a.id[0], encoding="utf-8").read()
        rec = st.import_markdown(text)
        log("imported %s (%d msgs)" % (rec["id"], len(rec["messages"])))
        return 0
    if a.action == "prune":
        rows = st.prune(older_than_days=a.days, statuses=None if a.all else ("resolved",),
                        dry_run=bool(a.dry_run))
        if not rows:
            log("no sessions older than %d days" % a.days)
            return 0
        kept = sum(1 for r in rows if r.get("protected"))
        for r in rows:
            log("%s  %-24s %-13s updated %s%s" % (r["id"], r["title"][:24], r["status"], r["updated"],
                                                  "  (protected: kept)" if r.get("protected") else ""))
        log("%s %d session(s)" % ("would prune" if a.dry_run else "pruned", len(rows) - kept))
        if kept:
            log("%d protected session(s) kept" % kept)
        return 0
    if a.action == "stats":
        stats = st.stats()
        if a.json:
            import json as _json
            sys.stdout.write(_json.dumps(stats, indent=2) + "\n")
            return 0
        log("sessions: %d (open %d, needs-review %d, resolved %d, unread %d, protected %d)" % (
            stats["sessions"], stats["by_status"]["open"],
            stats["by_status"]["needs-review"], stats["by_status"]["resolved"],
            stats["unread"], stats["protected"]))
        log("messages: %d, stored bytes: %d" % (stats["messages"], stats["bytes"]))
        if stats["sessions"]:
            log("oldest updated %s, newest updated %s" % (stats["oldest_updated"], stats["newest_updated"]))
        return 0
    raise SystemExit("kindi sessions: unknown action")


def _record_chat(cfg, msgs):
    """Save a chat transcript as a session (host-only; no GPU touched)."""
    from .sessions import SessionStore
    convo = [m for m in msgs if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()]
    if not convo:
        return None
    title = next((str(m["content"]).strip().splitlines()[0][:60] for m in convo if m["role"] == "user"), "chat")
    st = SessionStore(os.path.join(cfg["state_dir"], "sessions"))
    rec = st.create(title=title, messages=[(m["role"], m["content"]) for m in convo])
    return rec["id"]


def _resume_chat(cfg, sid):
    """Load a stored session's turns as the chat seed; unknown or malformed ids refuse loudly."""
    from .sessions import SessionStore
    if not sid or not re.fullmatch(r"[0-9a-f]{12}", str(sid)):
        raise SystemExit("kindi chat --resume: the session id must be 12 hex characters (got %r)" % sid)
    st = SessionStore(os.path.join(cfg["state_dir"], "sessions"))
    try:
        rec = st.get(sid)
    except KeyError:
        raise SystemExit("kindi chat --resume: no session %s (kindi sessions list)" % sid)
    return rec, [{"role": m["role"], "content": m["content"]}
                  for m in rec.get("messages", [])
                  if m.get("role") in ("system", "user", "assistant")]


def _append_chat(cfg, sid, msgs):
    """Append the new turns of a resumed chat back to its stored session."""
    from .sessions import SessionStore
    convo = [m for m in msgs if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()]
    if not convo:
        return None
    st = SessionStore(os.path.join(cfg["state_dir"], "sessions"))
    rec = st.append_messages(sid, [(m["role"], m["content"]) for m in convo])
    return rec["id"]


def _setup_gpu_env(cfg):
    """Kernel caches under state_dir, set before CUDA starts: CuPy's (CUDA C -> PTX) and the driver's JIT cache
    (PTX -> sm_30 code, ~1 minute on a K420 - without a writable cache the driver redoes it on every start)."""
    kdir = os.path.join(cfg["state_dir"], "kernels")
    jdir = os.path.join(cfg["state_dir"], "kernels", "driver")
    os.makedirs(jdir, exist_ok=True)
    os.environ.setdefault("CUPY_CACHE_DIR", kdir)
    os.environ.setdefault("CUDA_CACHE_PATH", jdir)
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(512 * 1024 * 1024))
    # The tandem engine reads these before it builds the GPU owner. The config loader has already
    # applied file < environment < CLI precedence; writing them here makes that one decision the
    # value every backend sees, including a direct TandemEngine construction.
    os.environ["KINDI_TANDEM_VRAM_MB"] = str(int(cfg.get("tandem_vram_mb", 0) or 0))
    os.environ["KINDI_TANDEM_RESERVE_MB"] = str(int(cfg.get("tandem_reserve_mb", 512) or 0))


def cmd_convert(cfg, a):
    if not a.gguf:
        raise SystemExit("kindi convert: give the model GGUF")
    from .convert import convert
    out = a.out or cfg["pack"]
    if os.path.exists(os.path.join(out, "kindi_pack.json")) and not a.force:
        raise SystemExit("kindi: %s already holds a pack (use --force to rebuild)" % out)
    manifest = convert(a.gguf, out, log=log, force=a.backend)
    if manifest.get("backend") == "kindi_gemma4":
        log("Gemma 4 model ready for Kindi native CUDA inference")
    else:
        log("next: kindi verify")
    return 0


def cmd_fast_head(cfg, a):
    _setup_gpu_env(cfg)
    manifest_path=os.path.join(cfg["pack"],"kindi_pack.json")
    manifest=json.load(open(manifest_path)) if os.path.isfile(manifest_path) else {}
    if manifest.get("backend")=="kindi_gemma4":
        from .gemma4 import build_fast_head
        build_fast_head(manifest["model_path"],cfg["pack"],K=a.clusters,iters=a.iters,log=log)
    else:
        from .cluster import build
        build(cfg["pack"], K=a.clusters, iters=a.iters, log=log)
    log("restart `kindi serve`, then `kindi head fast` to use it")
    return 0


def cmd_verify(cfg, a):
    up = _server_up(cfg)
    if up:                               # #135: the same note as kindi bench
        from .gemma4_run import SERVER_NOTE
        log("note: " + SERVER_NOTE % up)
    _setup_gpu_env(cfg)
    cfg = type(cfg)(cfg, server_url=up)
    from .verify import run
    rc = run(cfg, log=log)
    if rc in (0, 1):                     # PASS or FAIL (2: no reference): kept for kindi plan (the verify-once cache)
        from .fingerprint import record_verify
        record_verify(cfg["pack"], rc, log=log)
    return rc


def _server_up(cfg):
    """the address of a Kindi server that answers on this machine's configured port, or None"""
    import urllib.request
    url = "http://127.0.0.1:%d/health" % int(cfg["port"])
    try:
        with urllib.request.urlopen(url, timeout=0.5) as r:
            return url if b'"kindi"' in r.read(4096) else None
    except Exception:  # noqa: BLE001 - nothing answers: no server here
        return None


def cmd_bench(cfg, a):
    up = _server_up(cfg)
    if up:
        from .gemma4_run import SERVER_NOTE
        log("note: " + SERVER_NOTE % up)
    _setup_gpu_env(cfg)
    cfg = type(cfg)(cfg, sample_vram=bool(getattr(a, "sample_vram", False)),
                    vram_sample_s=getattr(a, "vram_sample_s", None), server_url=up)
    from .bench import run
    return run(cfg, log=log)


def cmd_turbo(cfg, a):
    from .turbo import table
    print(table())
    return 0


def cmd_io(cfg, a):
    from . import io_probe
    mib = a.mib if a.mib is not None else io_probe.DEFAULT_MIB
    return io_probe.run(mib, a.disk_dir, a.skip, a.json)


def cmd_intel_info(cfg, a):
    """Read-only Intel probe; it never loads a backend or enters an engine path."""
    from . import intel
    report = intel.probe()
    if getattr(a, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(intel.render(report))
    return 0


def _vision_args(s):
    s.add_argument("--mmproj", metavar="FILE", help="vision tower GGUF for image input (default: an mmproj*.gguf "
                   "beside the model file whose width matches it)")
    s.add_argument("--no-vision", dest="no_vision", action="store_true", help="do not load a vision tower")


def _vision_env(a):
    """--mmproj / --no-vision -> the environment kindi/vision/serve.py reads"""
    if getattr(a, "mmproj", None):
        os.environ["KINDI_MMPROJ"] = os.path.abspath(a.mmproj)
    if getattr(a, "no_vision", False):
        os.environ["KINDI_NO_VISION"] = "1"


def _image_part(path):
    """an image file -> a chat image part (a data: URL)"""
    import base64
    import mimetypes
    with open(path, "rb") as f:
        data = f.read()
    mt = mimetypes.guess_type(path)[0] or "image/png"
    return {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mt, base64.b64encode(data).decode())}}


def cmd_serve(cfg, a):
    from . import turbo
    if getattr(a, "explain", False):
        print(turbo.table())
        return 0
    if turbo.active(cfg):
        os.environ["KINDI_TURBO"] = "1"          # the DeepSeek server and engines read it from the environment
        turbo.apply("serve", log=log, cfg=cfg)
    _setup_gpu_env(cfg)
    _vision_env(a)
    if getattr(a, "slots", None):
        cfg["slots"] = a.slots
    if int(cfg.get("slots") or 1) > 1:                  # decode slots: the engine reads KINDI_SLOTS (kindi/slots.py)
        os.environ["KINDI_SLOTS"] = str(int(cfg["slots"]))
    from .server import serve
    serve(cfg, log=log)
    return 0


def cmd_chat(cfg, a):
    _setup_gpu_env(cfg)
    _vision_env(a)
    pending = []
    for f in getattr(a, "image", None) or []:
        try:
            pending.append(_image_part(f))
        except OSError as e:
            print("kindi: %s" % e, file=sys.stderr)
            return 2
    from .server import Kindi
    K = Kindi(cfg, log=log)
    msgs, seed_len = [], 0
    if a.resume:
        rec, seeded = _resume_chat(cfg, a.resume)
        msgs = [{"role": "system", "content": a.system}] if a.system else []
        msgs += seeded
        seed_len = len(msgs)
        print("resumed session %s (%d prior turns)" % (rec["id"], len(seeded)))
    elif a.system:
        msgs.append({"role": "system", "content": a.system})
    print("Kindi %s - type a message, /reset to start over, /exit to quit." % __version__)
    while True:
        try:
            line = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() in ("/exit", "/quit"):
            break
        if line.strip() == "/reset":
            msgs = msgs[:1] if a.system else []
            continue
        if line.strip().startswith("/image "):
            try:
                pending.append(_image_part(line.strip()[7:].strip().strip('"')))
                print("(image attached to your next message)")
            except OSError as e:
                print("kindi: %s" % e)
            continue
        if not line.strip():
            continue
        if pending:
            msgs.append({"role": "user", "content": pending + [{"type": "text", "text": line}]})
            pending = []
        else:
            msgs.append({"role": "user", "content": line})
        sys.stdout.write("kindi> ")
        reply = ""
        try:
            for kind, val in K.generate({"messages": msgs, "temperature": a.temperature, "max_tokens": a.max_tokens}):
                if kind == "text":
                    reply += val
                    sys.stdout.write(val)
                    sys.stdout.flush()
                else:
                    sys.stdout.write("\n  (%.1f tokens/s)" % val["timing"]["gen_tok_s"])
        except ValueError as e:                     # an image the model cannot read (no tower, bad file): say so
            if not isinstance(msgs[-1]["content"], list):
                raise
            print("\nkindi: %s" % e)
            msgs.pop()
            continue
        msgs.append({"role": "assistant", "content": reply})
    # sessions keep the text of a turn; an attached image is recorded as [image], not its bytes
    msgs = [dict(m, content="".join(p.get("text", "") if p.get("type") == "text" else "[image] " for p in m["content"]))
            if isinstance(m.get("content"), list) else m for m in msgs]
    if not a.no_record:
        if a.resume:
            sid = _append_chat(cfg, a.resume, msgs[seed_len:])
            if sid:
                print("\nappended to session %s (kindi sessions list)" % sid)
        else:
            sid = _record_chat(cfg, msgs)
            if sid:
                print("\nsaved session %s (kindi sessions list)" % sid)


def cmd_caps(cfg, a):
    from . import caps as _caps
    report = _caps.probe()
    if getattr(a, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    for line in _caps.render(report):
        print(line)
    return 0


def cmd_head(cfg, a):
    os.makedirs(cfg["state_dir"], exist_ok=True)
    if a.mode == "fast" and not os.path.exists(os.path.join(cfg["pack"], "head_clusters.npz")):
        raise SystemExit("kindi: the fast head needs the cluster file - run: kindi fast-head")
    with open(os.path.join(cfg["state_dir"], "head_mode"), "w") as f:
        f.write(a.mode + "\n")
    log("head mode: %s (the next request uses it)" % a.mode)
    return 0


def cmd_models(cfg, a):
    from .catalog import list_models
    list_models(cfg, log=log, as_json=getattr(a, "json", False))
    return 0


def cmd_use(cfg, a):
    from .catalog import use
    return use(cfg, a.model, gguf=a.gguf, log=log)


def cmd_runtime(cfg, a):
    from . import wincublas
    if os.name != "nt":
        log("kindi runtime cublas is for the Windows package; here CuPy finds cuBLAS in the CUDA toolkit or its wheels")
        return 0
    d = wincublas.ensure(log=log, wheel=a.wheel)
    log("cuBLAS loads%s" % (" from %s" % d if d else " (already installed)"))
    return 0


def cmd_cards(cfg, a):
    from . import cards
    return cards.main(["--json"] if a.json else [])


def cmd_plan(cfg, a):
    if a.rest and a.rest[0] == "--tiers":
        from . import expert_tier
        return expert_tier.main(a.rest[1:])
    if a.rest and not a.rest[0].startswith("-"):
        from . import fingerprint
        return fingerprint.main(a.rest)
    from . import place
    return place.main(a.rest)


def cmd_route(cfg, a):
    from . import route
    return route.main(a.rest)


def cmd_info(cfg, a):
    print("Kindi %s" % __version__)
    print("config: %s" % cfg["source"])
    print("pack selected by: %s" % cfg.get("pack_source", "?"))
    for k in sorted(C.DEFAULTS):
        v = cfg[k]
        print("  %-17s %s" % (k, "(set)" if k == "api_key" and v else v))
    man = os.path.join(cfg["pack"], "kindi_pack.json")
    if os.path.exists(man):
        m = json.load(open(man))
        print("pack: %s - %s, from %s" % (cfg["pack"], m.get("model"), m.get("source_file")))
        if m.get("backend") == "kindi_qwen4exp":
            print("backend: Kindi Flash-Next (qwen4exp: card engine, CPU experts, MTP head)")
        elif m.get("backend") == "kindi_lightning":
            print("backend: Kindi Lightning CUDA (Nemotron-H MoE), exact head")
        elif m.get("backend") == "kindi_inkling2":
            print("backend: Kindi Inkling 2 (looped MoE: CPU, hybrid or full-VRAM CUDA)")
        elif m.get("backend") == "kindi_gemma4":
            print("backend: Kindi Gemma 4 CUDA")
            print("fast head: %s" % ("available" if os.path.exists(os.path.join(cfg["pack"],"head_clusters.npz"))
                                     else "not built (kindi fast-head)"))
        else:
            print("fast head: %s" % ("available" if os.path.exists(os.path.join(cfg["pack"], "head_clusters.npz"))
                                     else "not built (kindi fast-head)"))
    else:
        print("pack: none at %s (kindi convert MODEL.gguf)" % cfg["pack"])
    try:
        import cupy as cp
        d = cp.cuda.Device()
        free, total = cp.cuda.runtime.memGetInfo()
        name = cp.cuda.runtime.getDeviceProperties(d.id)["name"]
        name = name.decode() if isinstance(name, bytes) else name
        print("GPU: %s, compute %s, %.0f of %.0f MiB free" % (name, d.compute_capability, free / 2 ** 20, total / 2 ** 20))
    except Exception as e:  # noqa: BLE001
        print(_torch_gpu_line() or "GPU: not available (%s)" % e)
    return 0


def _torch_gpu_line():
    """Flash-Next, Lightning and Gemma 4 installs run the card through torch and have no CuPy (issue #138: info said
    "GPU: not available" while bench ran on the card). Report the card torch sees, or None when torch has none."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        return "GPU: %s, compute %d%d, %.0f of %.0f MiB free (through torch)" % (
            p.name, p.major, p.minor, free / 2 ** 20, total / 2 ** 20)
    except Exception:  # noqa: BLE001
        return None


def _malloc_tuning():
    """Checkpoints are dozens of 2 MB host arrays per state copy. glibc raises its mmap threshold as large blocks are
    freed, after which such arrays come from the heap of each thread and are never given back (a 9B server grew by
    ~60 MB per request). A fixed 1 MB threshold keeps every such array in its own mapping, returned when freed."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20)       # M_MMAP_THRESHOLD = -3
    except (OSError, AttributeError):
        pass                                               # not glibc: nothing to tune


def _mib_arg(text):
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be an integer number of MiB") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _vram_args(s):
    """A per-card ceiling and free-memory reserve for the dense tandem planner."""
    s.add_argument("--vram-budget-mib", type=_mib_arg, default=None, metavar="N",
                   help="ceiling in MiB for the tandem GPU side (0: no ceiling); the planner uses "
                        "min(free - reserve, this budget), so a 6 GiB P106 can be capped at 6144 "
                        "and a display card can keep a lower barrier")
    s.add_argument("--vram-reserve-mib", type=_mib_arg, default=None, metavar="N",
                   help="free card memory the tandem planner leaves for the display/driver "
                        "(default: 512; KINDI_TANDEM_RESERVE_MB)")


def _tandem_args(s):
    """The dense CPU+GPU split flags, available on the commands that build an engine."""
    s.add_argument("--tandem", choices=("off", "cpu-first", "gpu-first"), default=None,
                   help="split the Bonsai layers between the CPU and one GPU (default: off)")
    s.add_argument("--tandem-cpu-layers", default=None,
                   help="layers the CPU owns in a tandem split: a count (cpu-first prefix / "
                        "gpu-first suffix), an explicit list such as 0,1,2,4,5,6 / 0-2,4-6, "
                        "gdn:N (the first N non-attention layers) or auto[:MiB] (the smallest "
                        "set that makes the context fit, or refuse when no split is needed) "
                        "(default: a quarter of the model)")
    s.add_argument("--tandem-gpu", choices=("auto", "plan", "plain"), default=None,
                   help="engine that owns the GPU side of a tandem split: auto (the plan engine, "
                        "which loads only the GPU-owned layers and uses q8_0 K/V), plan or plain "
                        "(also q8_0 K/V; the only owner for a two-card split)")
    _vram_args(s)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "kv":                    # saved sessions of a running server (kindi/kvsave.py)
        from . import kvsave
        return kvsave.cli(args[1:])
    if args and args[0] == "vulkan":                 # the Vulkan engine (experimental), its own options
        if args[1:2] == ["pack"]:
            from .vk import backend as vk_backend
            return vk_backend.pack(args[2:])
        from .vk import bonsairun as vk_run          # kindi vulkan MODEL.gguf --ref FILE: the token gate and speed
        return vk_run.main(args[1:])
    if args and args[0] == "arc":                    # the Intel Arc engine (preview), its own options
        if args[1:2] == ["pack"]:
            from .arc import backend as arc_backend
            return arc_backend.pack(args[2:])
        if args[1:2] == ["mtp"]:                     # the A3B MTP head for the Arc engine (kindi/arc/mtpget.py)
            from .arc import mtpget
            return mtpget.main(args[2:])
        from .arc import run as arc_run
        return arc_run.main(args[1:])
    if args and args[0] == "connect":               # point a coding agent at the server (kindi/connect.py)
        from . import connect
        try:
            cfg = C.load()                           # the configured host and port, when there is a kindi.conf
        except (SystemExit, Exception):  # noqa: BLE001 - connect also works without a usable config
            cfg = {}
        return connect.main(args[1:], cfg)
    if args and args[0] == "launch":                # start a coding agent without changing its settings (kindi/launch.py)
        from . import launch
        try:
            cfg = C.load()                           # the configured host and port, when there is a kindi.conf
        except (SystemExit, Exception):  # noqa: BLE001 - launch also works without a usable config
            cfg = {}
        return launch.main(args[1:], cfg)
    if args and args[0] in ("check", "logs", "reset", "uninstall"):   # housekeeping (kindi/upkeep.py), own options
        from . import upkeep
        return upkeep.main(args, lambda path: C.load(path))
    if args and args[0] in ("plan", "route"):       # their own options (kindi plan --help), no config needed
        if args[0] == "plan":
            if len(args) > 1 and args[1] == "--tiers":           # kindi plan --tiers FILE: the expert tiers (4A)
                from . import expert_tier
                return expert_tier.main(args[2:])
            if len(args) > 1 and not args[1].startswith("-"):     # kindi plan FILE: the model-family fingerprint
                from . import fingerprint
                return fingerprint.main(args[1:])
            from . import place
            return place.main(args[1:])
        from . import route
        return route.main(args[1:])
    _malloc_tuning()
    p = argparse.ArgumentParser(prog="kindi", description="Kindi %s - native CUDA inference for ternary models and Gemma 4" % __version__)
    p.add_argument("--config")
    p.add_argument("--pack")
    p.add_argument("--state-dir", dest="state_dir")
    p.add_argument("--ctx", type=int)
    p.add_argument("--lora", action="append",
                   help="LoRA adapter: [name=]FILE[:scale] (a GGUF LoRA, a PEFT folder, or the hash of one converted "
                        "into the pack); repeat for more adapters (A3B / Flash-Next engine: chosen per request by "
                        "the adapter field or the model alias MODEL+NAME)")
    p.add_argument("--version", action="version", version="kindi " + __version__)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("convert", help="build the weight pack from the GGUF")
    s.add_argument("gguf", nargs="?")
    s.add_argument("--out", help="pack directory (default: the configured pack)")
    s.add_argument("--force", action="store_true")
    s.add_argument("--backend", help="use this engine for the file (nanbeige, dense, qwen4exp, lightning, inkling, gemma4, ternary) "
                   "instead of the one chosen from the file")
    s = sub.add_parser("fast-head", help="build the fast-head cluster file")
    s.add_argument("--clusters", type=int, default=1024)
    s.add_argument("--iters", type=int, default=12)
    s = sub.add_parser("verify", help="check against llama.cpp's reference output")
    _tandem_args(s)
    s = sub.add_parser("bench", help="measure speed")
    _tandem_args(s)
    s.add_argument("--sample-vram", action="store_true", help="log each card's VRAM peak during the run (nvidia-smi)")
    s.add_argument("--vram-sample-s", type=float, metavar="SECONDS", help="the sampling interval (default 0.5)")
    s = sub.add_parser("io", help="measure this host's memory-tier rates: RAM copy, disk read, PCIe copies")
    s.add_argument("--mib", type=int, default=None, help="buffer/file size per probe in MiB (default 128)")
    s.add_argument("--disk-dir", default=None,
                   help="where to create the temporary disk-probe file (default: the system temp dir)")
    s.add_argument("--skip", default="", help="comma-separated probes to skip: ram,disk,pcie")
    s.add_argument("--json", nargs="?", const=True, default=False, metavar="FILE",
                   help="print the report as JSON, or write it to FILE for plan/autotune reuse")
    s = sub.add_parser("inkling", help="run experimental Inkling 2 Mini text inference")
    s.add_argument("gguf", help="local Inkling 2 Mini GGUF")
    s.add_argument("prompt")
    s.add_argument("--max-tokens", type=int, default=128)
    s.add_argument("--raw", action="store_true", help="use a raw completion prompt")
    s = sub.add_parser("serve", help="run the OpenAI-compatible server")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--api-key", dest="api_key")
    s.add_argument("--head", choices=("exact", "fast"))
    s.add_argument("--slots", type=int, help="requests written at the same time (decode slots; one card, KINDI_TC=1)")
    s.add_argument("--turbo", action="store_true",
                   help="faster settings with slightly different output (kindi turbo lists them)")
    s.add_argument("--explain", action="store_true", help="with --turbo: print what turbo changes and exit")
    # docs/LORA.md and the 0.9 CHANGELOG write `kindi serve --lora ...`: the same option after the subcommand (its own
    # dest, since a subparser's default would overwrite the value given before it)
    s.add_argument("--lora", action="append", dest="serve_lora", metavar="[NAME=]FILE[:SCALE]",
                   help="LoRA adapter (as kindi --lora); repeat for more adapters")
    _vision_args(s)
    _tandem_args(s)
    sub.add_parser("turbo", help="list the turbo settings: speed and output change for each")
    s = sub.add_parser("chat", help="chat in the terminal")
    s.add_argument("--system", default="")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-tokens", dest="max_tokens", type=int, default=1024)
    s.add_argument("--no-record", action="store_true", help="do not save this chat as a session (state_dir/sessions)")
    s.add_argument("--resume", metavar="SESSION_ID", help="continue a saved session (kindi sessions list) instead of starting a new one; new turns append back to it")
    s.add_argument("--image", action="append", default=[], metavar="FILE",
                   help="attach an image file to the first message (repeat for more; /image FILE attaches one later)")
    _vision_args(s)
    _tandem_args(s)
    s = sub.add_parser("sessions", help="list, triage, tag and export chat sessions (state_dir/sessions)")
    s.add_argument("action", choices=("list", "show", "export", "triage", "tag", "status", "import", "prune", "stats", "protect"))
    s.add_argument("--off", action="store_true", help="protect: clear the protection flag instead of setting it")
    s.add_argument("id", nargs="*", help="session id (show/export/tag/status) or file (import, - for stdin)")
    s.add_argument("--out", help="export directory (default: current directory)")
    s.add_argument("--tag", help="tag filter (list) or tag to add (tag)")
    s.add_argument("--status", help="status filter (list) or new status (status)")
    s.add_argument("--days", type=int, default=30, help="prune: delete sessions not updated for this many days")
    s.add_argument("--all", action="store_true", help="prune: delete sessions of any status (default: resolved only)")
    s.add_argument("--dry-run", action="store_true", help="prune: list what would be deleted without deleting")
    s.add_argument("--json", action="store_true", help="stats: print the summary as JSON")
    s = sub.add_parser("head", help="exact or fast output head for a running server")
    s.add_argument("mode", choices=("exact", "fast"))
    sub.add_parser("info", help="show configuration, pack and GPU")
    s = sub.add_parser("caps", help="what each card and this CPU can do, and which Kindi paths that enables")
    s.add_argument("--json", action="store_true", help="machine-readable report")
    s = sub.add_parser("intel-info", help="read-only Intel probe: CPU, display, NPU, Level Zero and OpenVINO")
    s.add_argument("--json", action="store_true", help="print the report as JSON")
    s = sub.add_parser("models", help="list the models and what fits this machine")
    s.add_argument("--json", action="store_true", help="one JSON list (id, what, size_gb, fits, downloaded)")
    s = sub.add_parser("cards", help="list every GPU: VRAM, free memory, PCIe link, bandwidth, supported or not")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("plan", help="kindi plan FILE: what a GGUF is and how Kindi runs it (header only; also "
                                    "ORG/REPO/FILE.gguf on Hugging Face); kindi plan --model ...: place models on the "
                                    "cards (kindi plan --help)", add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("route", help="one OpenAI endpoint in front of the plan's servers (kindi route --help)", add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("kv", help="save and restore a running server's sessions (kindi kv --help)", add_help=False)
    sub.add_parser("connect", help="point a coding agent at the running server (kindi connect --help)", add_help=False)
    sub.add_parser("launch", help="start a coding agent connected to the running server without changing its settings "
                   "(kindi launch --help)", add_help=False)
    s = sub.add_parser("arc", help="Intel Arc engine (preview): kindi arc MODEL.gguf --gate / --bench (kindi arc --help)",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("vulkan", help="Vulkan engine (experimental, Ternary-Bonsai): kindi vulkan pack MODEL.gguf / "
                       "kindi vulkan MODEL.gguf --ref FILE", add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("use", help="download a model, build its pack and select it")
    s.add_argument("model")
    s.add_argument("--gguf", help="use this GGUF file instead of downloading it")
    for name, what in (("check", "first-run checks: folders, disk, NVIDIA driver, runtime libraries"),
                       ("logs", "the log folder and the last error (kindi logs --help)"),
                       ("reset", "delete the caches, saved state and downloaded runtimes (kindi reset --help)"),
                       ("uninstall", "remove the installed Kindi for Windows (kindi uninstall --help)")):
        sub.add_parser(name, help=what, add_help=False)      # listed in kindi --help; kindi/upkeep.py parses them
    s = sub.add_parser("runtime", help="Windows: get NVIDIA cuBLAS for Nemotron E4B (kindi use nemotron-e4b does it too)")
    s.add_argument("part", choices=["cublas"])
    s.add_argument("--from", dest="wheel", metavar="FILE",
                   help="the nvidia-cublas-cu12 wheel copied from another computer (no download)")
    a, extra = p.parse_known_args(argv)
    if extra:
        # `kindi sessions export --out DIR ID`: an optional-before-positional order that argparse leaves over
        # when a positional takes any number of values (Python before 3.13); the ids are those leftovers
        if a.cmd == "sessions" and not any(x.startswith("-") for x in extra):
            a.id = list(a.id) + extra
        else:
            p.error("unrecognized arguments: %s" % " ".join(extra))
    if not a.cmd:
        p.print_help()
        return 1
    if a.cmd == "inkling":
        from .inkling2_cli import run
        if a.max_tokens < 1 or (a.ctx is not None and a.ctx < 512):
            p.error("inkling requires --max-tokens >= 1 and --ctx >= 512")
        return run(a)
    if a.cmd == "serve" and getattr(a, "turbo", False):
        os.environ["KINDI_TURBO"] = "1"
    ov = {k: getattr(a, k, None) for k in ("pack", "state_dir", "ctx", "host", "port", "api_key", "head", "lora")}
    if getattr(a, "serve_lora", None):
        ov["lora"] = (ov.get("lora") or []) + a.serve_lora
    if isinstance(ov.get("lora"), list):
        ov["lora"] = ",".join(ov["lora"])
    cfg = C.load(a.config, ov)
    if getattr(a, "tandem", None) is not None:
        cfg["tandem"] = a.tandem
    if getattr(a, "tandem_cpu_layers", None) is not None:
        cfg["tandem_cpu_layers"] = a.tandem_cpu_layers
    if getattr(a, "tandem_gpu", None) is not None:
        cfg["tandem_gpu"] = a.tandem_gpu
    if getattr(a, "vram_budget_mib", None) is not None:
        cfg["tandem_vram_mb"] = int(a.vram_budget_mib)
    if getattr(a, "vram_reserve_mib", None) is not None:
        cfg["tandem_reserve_mb"] = int(a.vram_reserve_mib)
    return {"convert": cmd_convert, "fast-head": cmd_fast_head, "verify": cmd_verify, "bench": cmd_bench,
            "io": cmd_io, "sessions": cmd_sessions, "caps": cmd_caps, "serve": cmd_serve, "chat": cmd_chat,
            "head": cmd_head, "info": cmd_info, "intel-info": cmd_intel_info, "models": cmd_models,
            "use": cmd_use, "runtime": cmd_runtime, "cards": cmd_cards, "plan": cmd_plan, "route": cmd_route,
            "turbo": cmd_turbo}[a.cmd](cfg, a)


if __name__ == "__main__":
    from . import errlog                       # errors that stop a command are also kept in one log folder
    sys.exit(errlog.run(main))
