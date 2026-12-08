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
  kindi info                    show the configuration, the pack and the GPU
Global options: --config FILE, --pack DIR, --state-dir DIR, --ctx N."""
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


def cmd_convert(cfg, a):
    if not a.gguf:
        raise SystemExit("kindi convert: give the model GGUF")
    from .convert import convert, file_refusal
    out = a.out or cfg["pack"]
    if os.path.isfile(a.gguf):
        reason = file_refusal(a.gguf)      # the file type decides, not the destination
        if reason:
            raise SystemExit("kindi convert: " + reason)
    if os.path.exists(os.path.join(out, "kindi_pack.json")) and not a.force:
        raise SystemExit("kindi: %s already holds a pack (use --force to rebuild)" % out)
    manifest = convert(a.gguf, out, log=log)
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
    _setup_gpu_env(cfg)
    from .verify import run
    rc = run(cfg, log=log)
    if rc in (0, 1):                     # PASS or FAIL (2: no reference): kept for kindi plan (the verify-once cache)
        from .fingerprint import record_verify
        record_verify(cfg["pack"], rc, log=log)
    return rc


def cmd_bench(cfg, a):
    _setup_gpu_env(cfg)
    cfg = type(cfg)(cfg, sample_vram=bool(getattr(a, "sample_vram", False)), vram_sample_s=getattr(a, "vram_sample_s", None))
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


def cmd_serve(cfg, a):
    from . import turbo
    if getattr(a, "explain", False):
        print(turbo.table())
        return 0
    if turbo.active(cfg):
        os.environ["KINDI_TURBO"] = "1"          # the DeepSeek server and engines read it from the environment
        turbo.apply("serve", log=log, cfg=cfg)
    _setup_gpu_env(cfg)
    if getattr(a, "slots", None):
        cfg["slots"] = a.slots
    if int(cfg.get("slots") or 1) > 1:                  # decode slots: the engine reads KINDI_SLOTS (kindi/slots.py)
        os.environ["KINDI_SLOTS"] = str(int(cfg["slots"]))
    from .server import serve
    serve(cfg, log=log)
    return 0


def cmd_chat(cfg, a):
    _setup_gpu_env(cfg)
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
        if not line.strip():
            continue
        msgs.append({"role": "user", "content": line})
        sys.stdout.write("kindi> ")
        reply = ""
        for kind, val in K.generate({"messages": msgs, "temperature": a.temperature, "max_tokens": a.max_tokens}):
            if kind == "text":
                reply += val
                sys.stdout.write(val)
                sys.stdout.flush()
            else:
                sys.stdout.write("\n  (%.1f tokens/s)" % val["timing"]["gen_tok_s"])
        msgs.append({"role": "assistant", "content": reply})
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


def cmd_cards(cfg, a):
    from . import cards
    return cards.main(["--json"] if a.json else [])


def cmd_plan(cfg, a):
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
        print("GPU: not available (%s)" % e)
    return 0


def _malloc_tuning():
    """Checkpoints are dozens of 2 MB host arrays per state copy. glibc raises its mmap threshold as large blocks are
    freed, after which such arrays come from the heap of each thread and are never given back (a 9B server grew by
    ~60 MB per request). A fixed 1 MB threshold keeps every such array in its own mapping, returned when freed."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20)       # M_MMAP_THRESHOLD = -3
    except (OSError, AttributeError):
        pass                                               # not glibc: nothing to tune


def cmd_intel_info(cfg, a):
    """Read-only Intel M1 probe; it never loads a backend or enters an engine path."""
    from . import intel
    report = intel.probe()
    if getattr(a, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(intel.render(report))
    return 0


def cmd_intel_smoke(cfg, a):
    """Level Zero device-memory round trip on an Intel GPU; no kernel or model."""
    from . import intel_l0

    report = intel_l0.run_smoke(a.mib, loader=a.loader, device=a.device)
    if a.json:
        print(intel_l0.dumps(report))
    else:
        for line in intel_l0.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_cl(cfg, a):
    """Runtime-compiled OpenCL vector-add and GEMM on an Intel GPU; no model."""
    from . import intel_cl

    report = intel_cl.run_smoke(a.n, dim=a.dim, repeats=a.repeats, loader=a.loader,
                                device=a.device, device_name=a.device_name)
    if a.json:
        print(intel_cl.dumps(report))
    else:
        for line in intel_cl.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_support(cfg, a):
    """Model metadata -> the Arc path, resident bytes and context fit."""
    from . import intel_support

    reports = []
    ctx = getattr(a, "ctx", None)
    ctx = int(ctx) if ctx is not None else int(cfg.get("ctx") or 4096)
    for path in a.paths:
        try:
            reports.append(intel_support.inspect_path(
                path, ctx=ctx, loops=a.loops, device_name=a.device_name))
        except (OSError, ValueError) as exc:
            raise SystemExit("kindi: %s" % exc)
    if a.json:
        print(intel_support.dumps(reports[0] if len(reports) == 1 else reports))
    else:
        print("\n\n".join(intel_support.render(report) for report in reports))
    return 0


def cmd_intel_ternary(cfg, a):
    """Packed ternary GEMV probe on an Intel GPU; no backend, model or support claim."""
    from . import intel_ternary

    report = intel_ternary.run_probe(a.rows, cols=a.cols, repeats=a.repeats, loader=a.loader,
                                     device=a.device, parts=a.parts, device_name=a.device_name,
                                     kernel=a.kernel)
    if a.json:
        print(intel_ternary.dumps(report))
    else:
        for line in intel_ternary.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_step(cfg, a):
    """cmd_kindi `intel-step`: one full decode step of the pack on an Intel GPU, tested against the CPU engine."""
    from . import intel_step

    report = intel_step.run_step(a.pack, None, a.steps, loader=a.loader, device=a.device,
                                 device_name=a.device_name)
    if a.json:
        print(intel_step.dumps(report))
    else:
        print(intel_step.render(report))
    return 0 if report.get("ok") else 1


def cmd_intel_run(cfg, a):
    """cmd_kindi `intel-run`: greedy decode of a prompt on an Intel GPU (no CPU engine)."""
    from . import intel_step

    tok = intel_step.load_tokenizer(a.pack)
    text = a.prompt
    if a.chat:
        from . import chat
        with open(os.path.join(a.pack, "kindi_pack.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        variant = chat.template_variant(manifest)
        body, generation = chat.render([{"role": "user", "content": a.prompt}], variant=variant,
                                       enable_thinking=False)
        text = body + generation
    ids = tok.encode(text)
    if not ids:
        raise SystemExit("intel-run: the prompt encodes to no tokens")
    report = intel_step.run_generate(a.pack, ids, a.tokens, loader=a.loader, device=a.device,
                                     device_name=a.device_name, ctx=a.ctx, tok=tok)
    report["prompt"] = a.prompt
    report["chat"] = bool(a.chat)
    if a.json:
        print(intel_step.dumps(report))
    else:
        print(intel_step.render_generate(report))
    return 0 if report.get("ok") else 1


def cmd_intel_pack(cfg, a):
    """Time a converted pack's ternary shapes on an Intel GPU; no model run or support claim."""
    from . import intel_pack

    report = intel_pack.run_pack(a.pack, repeats=a.repeats, loader=a.loader, device=a.device,
                                 device_name=a.device_name, parts=a.parts, persist=not a.no_persist)
    if a.json:
        print(intel_pack.dumps(report))
    else:
        for line in intel_pack.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_norm(cfg, a):
    """Time the decode step's norm+fold and the embedding row on an Intel GPU; no model run."""
    from . import intel_layer

    report = intel_layer.run_norm(a.pack, repeats=a.repeats, loader=a.loader, device=a.device,
                                  device_name=a.device_name, trials=a.trials)
    if a.json:
        print(intel_layer.dumps(report))
    else:
        for line in intel_layer.render(report):
            print(line)
    return 0 if not report["errors"] else 1


def cmd_intel_sycl(cfg, a):
    """SYCL vector-add smoke on an Intel GPU; no backend or support claim."""
    from . import intel_sycl

    report = intel_sycl.smoke(root=a.oneapi_root, compiler=a.compiler, vcvars=a.vcvars,
                              selector=a.selector, device_name=a.device_name)
    if a.json:
        print(intel_sycl.dumps(report))
    else:
        for line in intel_sycl.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_caps(cfg, a):
    """Device-capability probe for the Arc decode hypotheses; no kernel or model."""
    from . import intel_caps

    report = intel_caps.run_probe(loader=a.loader, device=a.device,
                                  device_name=a.device_name)
    if a.json:
        print(intel_caps.dumps(report))
    else:
        print(intel_caps.render(report))
    return 0 if report["result"] == "pass" else 1


def cmd_intel_tier(cfg, a):
    """Cold-tier gate probe: device-to-host copy rate vs a disk baseline."""
    from . import intel_tier

    report = intel_tier.run_probe(a.mib, repeats=a.repeats, loader=a.loader,
                                  device=a.device, device_name=a.device_name,
                                  disk_dir=a.disk_dir)
    if a.json:
        print(intel_tier.dumps(report))
    else:
        print(intel_tier.render(report))
    return 0 if report["result"] == "pass" else 1


def cmd_intel_gemm(cfg, a):
    """Ternary GEMM in the engine's q8 shape on an Intel GPU; no backend or support claim."""
    from . import intel_gemm

    report = intel_gemm.run_probe(rows=a.rows, tokens=a.tokens, cols=a.cols, repeats=a.repeats,
                                  loader=a.loader, device=a.device, staging=a.staging,
                                  device_name=a.device_name)
    if a.json:
        print(intel_gemm.dumps(report))
    else:
        for line in intel_gemm.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def _build_parser():
    """The complete command-line grammar: global options plus every subcommand."""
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
    s = sub.add_parser("fast-head", help="build the fast-head cluster file")
    s.add_argument("--clusters", type=int, default=1024)
    s.add_argument("--iters", type=int, default=12)
    sub.add_parser("verify", help="check against llama.cpp's reference output")
    s = sub.add_parser("bench", help="measure speed")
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
    sub.add_parser("turbo", help="list the turbo settings: speed and output change for each")
    s = sub.add_parser("chat", help="chat in the terminal")
    s.add_argument("--system", default="")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-tokens", dest="max_tokens", type=int, default=1024)
    s.add_argument("--no-record", action="store_true", help="do not save this chat as a session (state_dir/sessions)")
    s.add_argument("--resume", metavar="SESSION_ID", help="continue a saved session (kindi sessions list) instead of starting a new one; new turns append back to it")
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
    s = sub.add_parser("intel-norm", help="time the norm+fold and the embedding row of a decode "
                         "step on an Intel GPU (no model run or support claim)")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--repeats", type=int, default=9, help="timed calls per width (default 9, max 20)")
    s.add_argument("--trials", type=int, default=12,
                   help="random vectors for the sigma comparison (default 12, max 64)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-info", help="read-only Intel M1 probe: CPU, display, NPU, Level Zero and OpenVINO (a probe: no backend)")
    s.add_argument("--json", action="store_true", help="print the whole probe as JSON")
    s = sub.add_parser("intel-smoke", help="Level Zero device-memory round trip on an Intel GPU (no kernel, no backend)")
    s.add_argument("--mib", type=int, default=1, help="device USM allocation in MiB (default 1, max 256)")
    s.add_argument("--device", type=int, default=0, help="Level Zero device index (default 0)")
    s.add_argument("--loader", default=None, help="Level Zero loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-sycl", help="SYCL vector-add smoke on an Intel GPU (no backend)")
    s.add_argument("--compiler", default=None, help="oneAPI DPC++ compiler (default: discovered)")
    s.add_argument("--oneapi-root", default=None,
                   help="oneAPI install root (default: KINDI_ONEAPI_ROOT, then ONEAPI_ROOT, then the "
                        "standard install location)")
    s.add_argument("--vcvars", default=None, help="vcvars64.bat (default: found with vswhere)")
    s.add_argument("--selector", default="level_zero:gpu",
                   help="ONEAPI_DEVICE_SELECTOR for the child (default level_zero:gpu)")
    s.add_argument("--device-name", default="A770",
                   help="the device name the child must report (default A770)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-caps", help="device caps behind the Arc decode hypotheses (no kernel, model or backend)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-support", help="what a Bonsai pack, Dory GGUF or Inkling GGUF can do on one Arc (metadata only)")
    s.add_argument("paths", nargs="+", metavar="MODEL",
                   help="a Kindi pack directory or a Dory/Inkling GGUF")
    s.add_argument("--ctx", type=int, default=argparse.SUPPRESS,
                   help="context tokens for the K/V estimate (default: the configured --ctx)")
    s.add_argument("--loops", type=int, default=2,
                   help="Dory recurrent loops for the K/V envelope (default 2)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the Intel GPU whose name contains SUBSTR (e.g. Arc)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-tier", help="cold-tier gate: device-to-host copy rate vs a disk baseline (no model or backend)")
    s.add_argument("--mib", type=int, default=64, help="copy chunk in MiB (default 64, 1-1024)")
    s.add_argument("--repeats", type=int, default=5, help="timed copies per side (default 5, max 20)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--disk-dir", default=None, help="where to write the disk-baseline temp file "
                   "(default: the system temp dir; the path is never recorded)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-gemm", help="ternary GEMM in the engine's q8 shape on an Intel GPU (no backend)")
    s.add_argument("--rows", type=int, default=128, help="matrix rows, a multiple of 128 (default 128)")
    s.add_argument("--tokens", type=int, default=128,
                   help="prompt tokens in the tile, a multiple of 128 (default 128)")
    s.add_argument("--cols", type=int, default=512, help="matrix columns, a multiple of 128 (default 512)")
    s.add_argument("--staging", choices=("local", "global"), default="local",
                   help="stage each group's tiles in local memory (default) or read them "
                        "from global memory at every use (the first measured shape)")
    s.add_argument("--repeats", type=int, default=5, help="timed GEMM launches (default 5, max 50)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-ternary", help="packed ternary GEMV probe on an Intel GPU (no backend)")
    s.add_argument("--rows", type=int, default=64, help="matrix rows (default 64, 1-4096)")
    s.add_argument("--cols", type=int, default=1024, help="matrix columns, a multiple of 128 (default 1024)")
    s.add_argument("--parts", type=int, default=None,
                   help="phase groups run in parallel, one work-item per (row, part) "
                        "(default: one per 128-weight phase, capped at 64)")
    s.add_argument("--repeats", type=int, default=5, help="timed launches (default 5, max 50)")
    s.add_argument("--kernel", default="auto", choices=["auto", "scalar", "rows4"],
                   help="GEMV kernel: one work-item per row (scalar), one per four rows with "
                        "4-byte vector loads (rows4), or auto (rows4 when four rows fit)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")

    s = sub.add_parser("intel-pack", help="time a converted pack's ternary shapes on an Intel GPU "
                         "(no model run, engine or support claim)")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--repeats", type=int, default=5, help="timed launches per shape (default 5, max 20)")
    s.add_argument("--parts", type=int, default=None,
                   help="phase groups run in parallel (default: one per 128-weight phase, capped at 64)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--no-persist", action="store_true",
                   help="skip the persistent eight-row kernel (one launch per chunk over every tensor)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-step", help="one full decode step on an Intel GPU (norm/fold + pack GEMV on the device, host math for the rest); compared against the CPU engine")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--steps", type=int, default=4, help="decode steps per prompt (default 4)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-run", help="greedy-decode a prompt on an Intel GPU: the Arc step in a loop, no CPU engine, so packs larger than RAM can run")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--prompt", required=True, help="prompt text (with --chat it is wrapped in the pack's chat template)")
    s.add_argument("--tokens", type=int, default=16, help="tokens to generate (default 16)")
    s.add_argument("--chat", action="store_true", help="render the prompt as a user message with the pack's chat template")
    s.add_argument("--ctx", type=int, default=2048, help="context length (default 2048; the pack's KV cost grows with it)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-cl", help="compile and run OpenCL vector-add/GEMM on an Intel GPU (no model, no backend)")
    s.add_argument("--n", type=int, default=1048576, help="vector-add elements (default 1048576, max 16777216)")
    s.add_argument("--dim", type=int, default=128, help="square GEMM dimension (default 128, 8-512)")
    s.add_argument("--repeats", type=int, default=5, help="timed GEMM launches (default 5, max 50)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("use", help="download a model, build its pack and select it")
    s.add_argument("model")
    s.add_argument("--gguf", help="use this GGUF file instead of downloading it")
    return p


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in ("plan", "route"):       # their own options (kindi plan --help), no config needed
        if args[0] == "plan":
            if len(args) > 1 and not args[1].startswith("-"):     # kindi plan FILE: the model-family fingerprint
                from . import fingerprint
                return fingerprint.main(args[1:])
            from . import place
            return place.main(args[1:])
        from . import route
        return route.main(args[1:])
    _malloc_tuning()
    p = _build_parser()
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
    return {"convert": cmd_convert, "fast-head": cmd_fast_head, "verify": cmd_verify, "bench": cmd_bench,
            "io": cmd_io, "sessions": cmd_sessions, "caps": cmd_caps, "serve": cmd_serve, "chat": cmd_chat, "head": cmd_head, "info": cmd_info,
            "models": cmd_models, "use": cmd_use, "cards": cmd_cards, "plan": cmd_plan, "route": cmd_route,
            "turbo": cmd_turbo, "intel-info": cmd_intel_info, "intel-smoke": cmd_intel_smoke,
            "intel-sycl": cmd_intel_sycl, "intel-cl": cmd_intel_cl, "intel-caps": cmd_intel_caps,
            "intel-support": cmd_intel_support, "intel-tier": cmd_intel_tier,
            "intel-gemm": cmd_intel_gemm, "intel-ternary": cmd_intel_ternary,
            "intel-pack": cmd_intel_pack, "intel-step": cmd_intel_step,
            "intel-run": cmd_intel_run}[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
