# SPDX-License-Identifier: AGPL-3.0-only
"""Bonsai 2.5 27B MTP at k=1 on the Arc A770: acceptance and the head's cost, no speed claim.

The CPU k=1 run (``tools/mtp_k1_bench.py``) measures the batched verifier's wall time.  The
Arc has no batched verify kernel, so this tool measures what the device can answer today:
for one guessed next token, is the draft the model's own greedy token, and what does the
head's row cost next to the trunk step that produced its residual?  It walks the model
teacher-forced (the model's token is always taken), scores one draft per step, and reports
acceptance plus the trunk / output-projection / draft split.  Nothing is substituted, so
there is no speedup and no tokens/s claim.

    python tools/mtp_arc_k1.py --pack ~/.kindi/packs/bonsai-2.5-27b-mtp --tokens 16 --out k1.json

The pack must carry ``mtp_blk64.npz`` (the ``-mtp`` pack does).  The head is the same
``intel_mtp.Head`` / ``I8Head`` the k=4 Arc replay uses; ``--mode`` selects the sidecar row
format (default ``q40``, as in ``tools/mtp_same_rows.py``).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kindi import intel_mtp, intel_step, tokenizer  # noqa: E402

PROMPTS = ("In one sentence: what is a ternary weight?",
           "2 + 2 = ? Answer with the number only.",
           "Name three colours and stop.")


def _load_tok(pack):
    with open(os.path.join(pack, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    return tokenizer.Tok(vocab, os.path.join(pack, "merges.txt"))


def _ref_token(step, h):
    """The trunk's own greedy token for the residual ``h``, without advancing the cache again."""
    step._norm_fold(h, "output_norm.weight")
    if step.use_argmax:
        bufs, _ = step._gemv_launch([step.head])
        return int(step._argmax_device(bufs[0], step.vocab)[0])
    return int(np.argmax(step._gemv(step.head)))


def _step_h(step, tok, pos):
    """One headless trunk step: its residual and the model's greedy token at ``pos + 1``."""
    h = step.step(tok, pos, head=False)
    return h, _ref_token(step, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--mode", default="q40", choices=sorted(intel_mtp.MTP_MODES))
    ap.add_argument("--device", default=None, help="Level Zero device name substring")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reference", default=None,
                    help="a tools/mtp_k1_bench.py JSON; compare the greedy tokens prompt by prompt")
    args = ap.parse_args()
    if args.tokens < 1:
        ap.error("--tokens must be positive")

    def log(*m):
        print(*m, flush=True)

    t0 = time.time()
    step = intel_step.ArcStep(args.pack, ctx=args.ctx, device_name=args.device)
    sidecar = os.path.join(args.pack, intel_mtp.SIDECAR)
    head = intel_mtp.open_head(sidecar, step._mtp_eng(), step._mtp_embed,
                               step.signs[step.D], step.HB, k=1, window=args.window,
                               mode_name=args.mode, log=log)
    load_s = time.time() - t0
    tk = _load_tok(args.pack)
    runs = []
    for text in (args.prompt or PROMPTS):
        ids = tk.encode(text)
        step.reset()
        head.reset()
        for p, tok in enumerate(ids[:-1]):
            step.step(tok, p, head=False)
        offered = matched = 0
        trunk_ms = head_ms = 0.0
        drafts = []
        # Same round shape as speculative_decode at k=1: `pending` is the model's token at
        # `pos`, `h` is the residual at pos-1, and the draft predicts pos+1.  On a match the
        # draft and the model token are both committed and the next residual is the draft row;
        # on a miss only `pending` is committed and that row's residual is kept.
        t = time.time()
        h, pending = _step_h(step, int(ids[-1]), len(ids) - 1)
        trunk_ms += 1000.0 * (time.time() - t)
        pos, toks = len(ids), list(ids)
        generated = []
        while len(generated) < args.tokens:
            t = time.time()
            draft = int(head.draft(toks + [pending], h, 1)[0])
            head_ms += 1000.0 * (time.time() - t)
            t = time.time()
            h_pending, ref = _step_h(step, pending, pos)
            if draft == ref:
                # the accepted draft is ref; its row supplies the next residual
                h, nxt = _step_h(step, ref, pos + 1)
                generated += [pending, ref]
                toks += [pending, ref]
                pending, pos = nxt, pos + 2
            else:
                h = h_pending
                generated.append(pending)
                toks.append(pending)
                pending, pos = ref, pos + 1
            trunk_ms += 1000.0 * (time.time() - t)
            offered += 1
            matched += int(draft == ref)
            drafts.append(draft)
        generated = generated[:args.tokens]
        runs.append({"prompt": text, "ids": ids, "tokens": generated,
                     "drafts": drafts, "offered": offered, "matched": matched,
                     "rate": matched / float(offered),
                     "trunk_ms": trunk_ms, "head_ms": head_ms,
                     # a round is one draft; an accepted round emits two tokens
                     "trunk_ms_per_round": trunk_ms / offered,
                     "trunk_ms_per_token": trunk_ms / len(generated),
                     "head_ms_per_draft": head_ms / offered})
        log("%-46s accepted %d/%d (%.0f%%)  trunk %.0f ms/tok  head %.0f ms/tok" % (
            text[:46], matched, offered, 100.0 * runs[-1]["rate"],
            runs[-1]["trunk_ms_per_token"], runs[-1]["head_ms_per_draft"]))
    offered = sum(r["offered"] for r in runs)
    matched = sum(r["matched"] for r in runs)
    exact = None
    if args.reference:
        ref = json.load(open(args.reference, encoding="utf-8"))
        exact = sum(1 for r, rr in zip(runs, ref["runs"], strict=False)
                    if r["tokens"] == rr["plain_ids"])
        if len(ref["runs"]) != len(runs):
            log("WARN: reference has %d prompts, this run has %d" % (len(ref["runs"]), len(runs)))
    emitted = sum(len(r["tokens"]) for r in runs)
    trunk_total = sum(r["trunk_ms"] for r in runs)
    head_total = sum(r["head_ms"] for r in runs)
    doc = {"pack": os.path.abspath(args.pack), "device": args.device or "Arc A770",
           "tokens": args.tokens, "ctx": args.ctx, "window": args.window,
           "mode": args.mode, "load_s": load_s, "offered": offered, "matched": matched,
           "exact": exact, "reference": args.reference,
           "rate": (matched / float(offered)) if offered else 0.0,
           "trunk_ms_per_token": trunk_total / emitted if emitted else 0.0,
           "trunk_ms_per_round": trunk_total / offered if offered else 0.0,
           "head_ms_per_draft": head_total / offered if offered else 0.0,
           "note": "teacher-forced greedy tokens; one draft scored per step; no batching and no speed claim",
           "runs": runs}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        log("wrote %s" % args.out)
    log("accepted %d/%d (%.1f%%), head %.0f ms/draft, trunk %.0f ms/token (%.0f ms/round)" % (
        matched, offered, 100.0 * doc["rate"], doc["head_ms_per_draft"],
        doc["trunk_ms_per_token"], doc["trunk_ms_per_round"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
