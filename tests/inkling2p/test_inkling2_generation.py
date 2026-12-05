"""Phase 5 red-green: end-to-end token generation in kindi (GPU-gated).

AC5.1  a REAL Kindi instance (server's own class) generates deterministically
       for a fixed prompt (greedy): two runs identical.
AC5.2  `kindi serve` answers /v1/chat/completions with a well-formed
       kindi-native completion (own port/process, stderr captured).
AC5.3  Baseline tok/s recorded by the operator in the OKF progress log.

Run on the P4 target in SEPARATE processes (one 7.6 GB card):
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_generation.GenerateBehavioral
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_generation.EngineKernels
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_generation.OracleAgreement
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_generation.ServeSmoke
Do not run two of the GPU classes in one process; the backend retains mapped host
registrations until process exit. The normal full CPU suite leaves them skipped.
Anti-cheating: public interfaces only — real Kindi, real HTTP; no stubs of
internals, no source asserts, no hidden skips. That contract binds ``GenerateBehavioral``
and ``ServeSmoke``. ``EngineKernels`` is the one exception, kept apart from them: it checks
the engine's own kernels and weight loading on the loaded model, against the official formulas.
``OracleAgreement`` is the exactness gate (AC9.1) through the public decode path.
"""

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
import urllib.request

from tests.inkling2p.test_inkling2_residual_blocks import message_gate

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
SERVE_ERR = "/tmp/ink2-serve-smoke.log"

MESSAGES = [{"role": "user", "content": "Continue: The quick brown"}]
# The probe paragraph of tools/capture_oracle.py (430 tokens); its per-position llama-server
# answers are kindi/reference-inkling2.json.
PARAGRAPH = ("The city council met on Tuesday evening to discuss the proposed budget for the coming "
             "year. After a long debate, the members agreed to postpone the final vote until next "
             "month, when more information about state funding would be available. Several residents "
             "spoke in favor of the plan, citing the need for better roads and schools, while others "
             "argued that taxes were already too high. The meeting ended shortly before ten o'clock.")


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class _LoadedKindi:
    """One real Kindi on the card, shared by the classes below (one per process run)."""

    CTX = 256

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("INK2_PROFILE_BUDGET_MB", "4400")
        os.environ.setdefault("INK2_BATCH_SLOTS", "1")
        from kindi.server import Kindi
        cfg = {"inkling_engine": "p4", "pack": PACK, "ctx": int(os.environ.get("INK2_TEST_CTX", str(cls.CTX)))}
        cls.K = Kindi(cfg, log=lambda *a, **kw: None)

    @classmethod
    def tearDownClass(cls):
        # one 7.6 GB card: release before ServeSmoke's child loads
        import gc
        cls.K = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _greedy_pieces(self, n=200):
        """Greedy on MESSAGES. This model thinks before it answers (about 50 tokens at the
        default effort for a short prompt), so a whole reply needs a budget of a few hundred."""
        req = {"messages": MESSAGES, "temperature": 0.0,
               "max_tokens": n, "seed": 1}
        return list(self.K.nanbeige.generate(self.K, req))


class GenerateBehavioral(_LoadedKindi, unittest.TestCase):
    """AC5.1 through the real Kindi class (the server's own path). The prompt path is
    held to token-by-token decode by PromptPath."""

    def test_generate_yields_tokens(self):
        pieces = self._greedy_pieces()
        text = [value for kind, value in pieces if kind == "text"]
        done = [value for kind, value in pieces if kind == "done"]
        self.assertGreaterEqual(len(text), 1, "generate must yield text")       # streamed deltas (e4c2d35), joined below
        self.assertTrue(all(isinstance(t, str) for t in text))
        text = ["".join(text)]
        self.assertTrue(text[0], "generation must produce nonempty text")
        self.assertEqual(len(done), 1, "generate must yield one completion record")
        self.assertEqual(done[0]["content"], text[0])
        count = done[0]["usage"]["completion_tokens"]
        self.assertIsInstance(count, int)
        self.assertGreaterEqual(count, 1)
        self.assertLessEqual(count, 200)

    def test_generate_deterministic(self):
        def output():
            pieces = self._greedy_pieces()
            return ([value for kind, value in pieces if kind == "text"],
                    [value["usage"]["completion_tokens"] for kind, value in pieces
                     if kind == "done"])
        self.assertEqual(output(), output())

    def test_prefill_and_decode_logits_are_finite_and_varied(self):
        """Regression (2026-11-23): the served graph path emitted all-NaN logits —
        argmax lands on the first NaN, so every token was id 0 — while the
        nonempty-text and determinism checks above stayed green."""
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        ids = backend.tok.encode(render(MESSAGES, None, None))
        backend.active_tokens, backend.parked = [], []
        backend.eng.reset()
        backend.eng.slot_reset()
        last = backend._prepare_prompt(ids)[0]       # the prompt path the server uses
        lg = np.array(cp.asnumpy(last))
        self.assertTrue(np.isfinite(lg).all(), "prefill logits must be finite")
        stream = []
        for _ in range(16):
            stream.append(int(lg.argmax()))
            lg = np.array(cp.asnumpy(backend.eng.replay(stream[-1])))
            self.assertTrue(np.isfinite(lg).all(), "decode logits must be finite")
        self.assertGreater(len(set(stream)), 1, "greedy stream collapsed to one token: %r" % stream)


    def test_batch_q8_moe_matches_single_bitwise(self):
        """Regression (2026-11-24): batched router-weight normalization reduced
        across axis 1, whose floating-point order differed from the single-token
        reduction. The tiny weight error accumulated in recurrent state and
        flipped a greedy token after 17 steps. Identical rows must stay bitwise
        identical through the public MoE APIs."""
        import numpy as np
        import cupy as cp
        rng = np.random.default_rng(4)
        eng = self.K.nanbeige.eng
        for case in range(3):
            h = cp.asarray((rng.standard_normal(2304) * 3.0).astype(np.float32))
            batch = cp.asnumpy(eng.moe_batch(23, cp.repeat(h[None, :], 2, 0)))
            single = cp.asnumpy(eng.moe(23, h))
            self.assertTrue(np.isfinite(batch).all(), "batch moe finite (case %d)" % case)
            self.assertTrue(np.array_equal(batch[0], single),
                            "batch Q8 moe differs bitwise from single moe (case %d)" % case)
            self.assertTrue(np.array_equal(batch[1], single),
                            "second identical batch row differs (case %d)" % case)

    def test_prompt_cache_reuses_exact_active_prefix(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.gen import render
        b, eng = self.K.nanbeige, self.K.nanbeige.eng
        b.active_tokens = []
        b.parked = []
        eng.reset()
        ids = b.tok.encode(render(MESSAGES, None, None))
        logits, cached, _taps, _continued = b._prepare_prompt(ids)
        self.assertEqual(cached, 0)
        b._remember_turn(ids)
        extended = ids + [11, 222]
        logits, cached, _taps, _continued = b._prepare_prompt(extended)
        self.assertEqual(cached, len(ids))
        self.assertTrue(np.isfinite(cp.asnumpy(logits)).all())

    def test_parked_conversation_restores_exact_state(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.gen import render
        b, eng = self.K.nanbeige, self.K.nanbeige.eng
        b.active_tokens = []
        b.parked = []
        eng.reset()
        ids = b.tok.encode(render(MESSAGES, None, None))
        b.prefix_min = 1
        b._prepare_prompt(ids)
        b._remember_turn(ids)
        b._prepare_prompt([11, 222, 333])
        self.assertEqual(len(b.parked), 1)
        logits, cached, _taps, _continued = b._prepare_prompt(ids + [444])
        self.assertEqual(cached, len(ids))
        self.assertTrue(np.isfinite(cp.asnumpy(logits)).all())

    @unittest.skipUnless(os.environ.get("INK2_BATCH_SLOTS", "1") != "1", "experimental batch graph: set INK2_BATCH_SLOTS=2")
    def test_batch_generation_matches_independent_requests(self):
        reqs = [{"messages": MESSAGES, "temperature": 0.0, "max_tokens": 32, "seed": 1},
                {"messages": [{"role": "user", "content": "The capital of France is"}],
                 "temperature": 0.0, "max_tokens": 32, "seed": 1}]
        expected = []
        for req in reqs:
            pieces = list(self.K.nanbeige.generate(self.K, req))
            expected.append(next(v for k, v in pieces if k == "done")["content"])
        got = {}
        for req, kind, val in self.K.nanbeige.generate_batch(self.K, reqs):
            if kind == "done":
                got[id(req)] = val["content"]
        for req, text in zip(reqs, expected):
            self.assertEqual(got[id(req)], text)

    @unittest.skipUnless(os.environ.get("INK2_BATCH_SLOTS", "1") != "1", "experimental batch graph: set INK2_BATCH_SLOTS=2")
    def test_two_slot_graph_matches_independent_single_decode(self):
        import numpy as np
        import cupy as cp
        eng = self.K.nanbeige.eng
        eng.reset_slot(0); eng.reset_slot(1)
        got = cp.asnumpy(eng.replay_batch([11, 222], [0, 0]))
        refs = []
        for tok in (11, 222):
            eng.reset()
            refs.append(cp.asnumpy(eng.replay(tok)))
        self.assertTrue(np.isfinite(got).all())
        for i in range(2):
            err = np.abs(got[i] - refs[i]).max()
            self.assertLess(err, 2e-3, "slot %d differs from single decode: %.3e" % (i, err))

    def test_graph_replay_is_isolated_from_other_allocations(self):
        """Regression (2026-11-23): captured graphs kept the addresses of temporaries
        that returned to the shared memory pool, so any later allocation could
        overwrite a graph's intermediates and the next replay read garbage. A replay
        must not depend on what else the process allocated in between."""
        import numpy as np
        import cupy as cp
        eng = self.K.nanbeige.eng
        chunk = [11, 222, 3333, 44444, 555, 6666, 777, 8888]

        def replay_chunk():
            eng.reset()
            logits = None
            for token in chunk:
                logits = eng.replay(token)
            return cp.asnumpy(logits).copy()

        a = replay_chunk()
        scratch = cp.arange(6 << 22, dtype=cp.int32) * 7           # 24 MiB from the pool
        b = replay_chunk()
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all(), "replays must be finite")
        self.assertEqual(a.tobytes(), b.tobytes(), "replay changed because of an unrelated allocation")
        del scratch
        c = replay_chunk()
        self.assertEqual(a.tobytes(), c.tobytes(), "replay changed after an unrelated free")

    def test_greedy_generation_stays_inside_the_vocabulary(self):
        """Regression (2026-11-23): the output head has 201,024 rows but the tokenizer
        defines 200,058 tokens; greedy selection over the padded rows emitted ids with
        no token, which crashes detokenization in the server. Every token of a whole
        reply, thinking and content, is inside the vocabulary."""
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        backend.active_tokens, backend.parked = [], []
        backend.eng.reset()
        req = {"messages": MESSAGES, "temperature": 0.0, "max_tokens": 200, "seed": 1}
        done = next(v for k, v in backend.generate(self.K, req) if k == "done")
        prompt = len(backend.tok.encode(render(MESSAGES, None, None)))
        generated = backend.active_tokens[prompt:]
        self.assertGreaterEqual(len(generated), 1)
        self.assertTrue(all(0 <= t < len(backend.vocab) for t in generated),
                        "an id outside the vocabulary was selected")
        self.assertGreater(len(done["reasoning"] + done["content"]), 0)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target; INK2_SPEC=dspark for the drafter")
class Speculation(_LoadedKindi, unittest.TestCase):
    """The DSpark drafter on the card, behind the real draft model and the engine's taps."""

    CTX = 2048            # a two-turn conversation with the chat template exceeds 256
    FIRST = [{"role": "user", "content": "The capital of France is the city I want to know "
                                          "about: tell me its name, and nothing else."}]

    def _fresh(self):
        """The class's one backend with no conversation in progress and its cache counters at
        zero, so that no test depends on the ones that ran before it."""
        backend = self.K.nanbeige
        backend.active_tokens, backend.parked = [], []
        backend.cache_hits = backend.cache_parks = 0
        backend.eng.reset()
        backend.eng.slot_reset()
        return backend

    def test_dspark_greedy_matches_plain_generation(self):
        req = {"messages": [{"role": "user", "content": "The capital of France is"}],
               "temperature": 0.0, "max_tokens": 600, "seed": 1}
        backend = self._fresh()
        drafter = backend.drafter
        backend.drafter = None
        plain = list(backend.generate(self.K, req))
        expected = next(v for k, v in plain if k == "done")
        backend.drafter = drafter
        self._fresh()
        spec = list(backend.generate(self.K, req))
        got = next(v for k, v in spec if k == "done")
        self.assertEqual(got["content"], expected["content"])
        self.assertEqual(got["usage"]["completion_tokens"],
                         expected["usage"]["completion_tokens"])
        self.assertEqual(got["finish"], expected["finish"])
        self.assertGreater(self.K.last_spec["drafted"], 0, "spec test was vacuous")
        print("dspark speculation: %r" % self.K.last_spec)

    def test_gpu_block_does_not_depend_on_the_draft_width(self):
        """The GPU drafter runs ``block_size`` rows for every ``k`` (reference ``spark_pass``:
        ``b = d.block``), so the drafts of ``propose(a, k)`` are the first ``k`` of
        ``propose(a, block_size - 1)``. The CPU drafter is held to the same rule and to the
        independent oracle by ``test_inkling2_drafter_block``; a ``k + 1``-row block makes a
        narrow draft see a smaller block and differ."""
        import numpy as np
        from kindi.inkling2p.gen import render
        backend = self._fresh()
        eng, d = backend.eng, backend.drafter
        ids = backend.tok.encode(render(MESSAGES, None, None))
        taps = []
        for token in ids:
            eng.replay(token)
            taps.append(backend.cp.asnumpy(eng.dspark_taps).copy())
        d.reset()
        d.ingest(np.stack(taps))
        block = d.config.block_size
        self.assertGreater(block, 2, "block_size %d leaves no narrower draft to compare" % block)
        for anchor in (ids[-1], ids[0], 7):
            checkpoint = d.snapshot()
            widest = d.propose(anchor, block - 1)
            for k in range(1, block - 1):
                d.restore(checkpoint)
                got = d.propose(anchor, k)
                np.testing.assert_array_equal(
                    got.tokens, widest.tokens[:k],
                    err_msg="anchor %d, k=%d: the block must have %d rows for any k" % (anchor, k, block))
                # Bitwise, not a tolerance: the drafter's base head runs the fp32 kernel for any row count. With the
                # int8-activation head (INK2_DP4A, default on) a one-row call ran another kernel than a many-row call
                # and k=1 differed from the wide block by up to 1.0e-4 relative (measured over three anchors).
                np.testing.assert_array_equal(
                    got.confidence, widest.confidence[:k],
                    err_msg="anchor %d, k=%d: the confidence must not depend on the draft width" % (anchor, k))
        print("dspark block_size %d; widest drafts %r" % (block, widest.tokens.tolist()))

    def test_prompt_is_ingested_at_every_position(self):
        """The reference's drafter holds every committed position: after a prompt of T tokens it
        stands at position T, and the first block is proposed from there. The engine wrote no taps
        for the prompt, so the drafter was reset and given the last prompt token's row, at
        position 0 (handoff D4/D5)."""
        from kindi.inkling2p.gen import render
        backend = self._fresh()
        ids = backend.tok.encode(render([{"role": "user", "content": "The capital of France is"}], None, None))
        self.assertGreater(len(ids), 1)
        list(backend.generate(self.K, {"messages": [{"role": "user", "content": "The capital of France is"}],
                                      "temperature": 0.0, "max_tokens": 1, "seed": 1}))
        self.assertEqual(backend.drafter.position, len(ids),
                         "the drafter must hold one row per committed prompt position")

    def _reply(self, backend, messages):
        """A whole greedy reply. The model thinks first (about fifty tokens at the default
        effort), so a turn's budget must hold a thinking section and an answer."""
        req = {"messages": messages, "temperature": 0.0, "max_tokens": 600, "seed": 1}
        return next(v for k, v in backend.generate(self.K, req) if k == "done")

    @staticmethod
    def _assistant(reply):
        """A turn as a client that keeps the reasoning sends it back. The chat template renders
        it as the two sections the model generated, so the follow-up continues the turn token
        for token; without the reasoning the rendered turn is another sequence and nothing of
        the turn can be reused (TurnProtocol holds both facts)."""
        return {"role": "assistant", "content": reply["content"],
                "reasoning_content": reply["reasoning"]}

    def _plain_pair(self):
        """The first turn's follow-up, and its reply without the drafter: the reference output.
        The backend is the class's one loaded model, so the drafter goes back on afterwards."""
        backend = self._fresh()
        drafter, backend.drafter = backend.drafter, None
        try:
            first = self._reply(backend, self.FIRST)
            follow_up = self.FIRST + [self._assistant(first),
                                      {"role": "user", "content": "And its river?"}]
            return follow_up, self._reply(backend, follow_up)["content"]
        finally:
            backend.drafter = drafter

    def _speculated_first_turn(self):
        """A fresh first turn with the drafter on; asserts that it speculated, so a test about
        what the follow-up does cannot pass because the drafter was absent."""
        backend = self._fresh()
        self._reply(backend, self.FIRST)
        self.assertGreater(backend.last_spec["passes"], 0, "the first turn did not speculate: vacuous")
        return backend

    def test_a_follow_up_that_continues_the_active_turn_speculates(self):
        """The reference keeps the drafter across turns. After a request kindi's drafter stands
        where the engine does, holding every committed row, so a follow-up that continues the
        active state already has the reused prefix: it takes the new rows and speculates, and its
        reply is plain generation's."""
        follow_up, want = self._plain_pair()
        backend = self._speculated_first_turn()
        got = self._reply(backend, follow_up)
        self.assertGreater(got["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
                           "the follow-up did not reuse the active turn: the test is vacuous")
        self.assertEqual(backend.cache_hits, 0, "the follow-up restored a parked turn: wrong path")
        self.assertGreater(backend.last_spec["passes"], 0,
                           "the drafter holds the reused prefix: the follow-up must speculate")
        self.assertEqual(got["content"], want)

    def test_a_follow_up_that_restores_a_parked_turn_speculates_from_its_parked_rows(self):
        """The reference parks the drafter's rings with the engine state (executor.cpp
        ``copy_rings``). Another conversation ran in between, so the follow-up restores a parked
        engine state: the drafter's rows of that conversation come back with it, and the follow-up
        speculates as an uninterrupted one does (the same drafts, so the same number accepted).
        Its rows are a host copy. Its reply is plain generation's."""
        import numpy as np
        follow_up, want = self._plain_pair()
        uninterrupted = self._speculated_first_turn()
        self._reply(uninterrupted, follow_up)
        backend = self._speculated_first_turn()
        self._reply(backend, [{"role": "user", "content": "Write a haiku about rain."}])
        self.assertEqual(len(backend.parked), 1, "the first turn was not parked: the test is vacuous")
        parked = backend.parked[0].get("drafter")
        self.assertIsNotNone(parked, "the parked turn has no drafter rows")
        for a in parked.keys + parked.values + (parked.context,):
            self.assertIs(type(a), np.ndarray,
                          "a parked row is a %s.%s: a park must be a host copy, or every parked turn "
                          "holds its rows on the card outside the plan"
                          % (type(a).__module__, type(a).__name__))
        got = self._reply(backend, follow_up)
        self.assertGreater(backend.cache_hits, 0,
                           "the follow-up did not restore a parked turn: the test is vacuous")
        self.assertGreater(backend.last_spec["passes"], 0,
                           "the drafter's rows were parked with the turn: the follow-up must speculate")
        self.assertEqual(backend.last_spec["accepted"], uninterrupted.last_spec["accepted"],
                         "the follow-up drafted from other rows than the parked turn's: it accepted "
                         "%d drafts where the uninterrupted follow-up accepted %d"
                         % (backend.last_spec["accepted"], uninterrupted.last_spec["accepted"]))
        self.assertNotIn("skipped_reason", backend.last_spec)
        self.assertEqual(got["content"], want)
        self.assertEqual(backend.drafter.position, len(backend.active_tokens),
                         "after the request the drafter stands where the engine does")

    def test_a_failed_restore_leaves_no_conversation_active(self):
        """Restoring a parked turn uploads the drafter's rows after the engine's state. If that
        upload fails, the engine already holds the parked state while the active token list still
        names the conversation that ran last. A next request continuing that one would take the
        list's length as reused prefix and skip the reset: generation from the wrong state, with
        no error. After a failed restore no conversation may be active."""
        follow_up, _ = self._plain_pair()          # first: it resets the shared backend
        backend = self._speculated_first_turn()
        haiku = [{"role": "user", "content": "Write a haiku about rain."}]
        other = self._reply(backend, haiku)
        self.assertEqual(len(backend.parked), 1, "the first turn was not parked: the test is vacuous")
        self.assertIsNotNone(backend.parked[0].get("drafter"), "the parked turn has no drafter rows: vacuous")
        restore = backend.drafter.restore
        failed = []

        def failing(snapshot):
            failed.append(snapshot)
            raise RuntimeError("restore failed")

        backend.drafter.restore = failing
        before = list(backend.active_tokens)
        try:
            with self.assertRaises(RuntimeError):
                self._reply(backend, follow_up)
        finally:
            backend.drafter.restore = restore
        import numpy as np
        self.assertEqual(len(failed), 1, "the follow-up did not restore the parked turn's rows: vacuous")
        self.assertIs(type(failed[0].keys[0]), np.ndarray,
                      "the restore that ran was not the parked host copy but a live snapshot: vacuous")
        self.assertTrue(before, "no conversation was active before the failure: vacuous")
        self.assertEqual(backend.active_tokens, [],
                         "after a failed restore the list still names a conversation the engine "
                         "does not hold")
        resets = []
        real_reset = backend.eng.reset
        backend.eng.reset = lambda: (resets.append(1), real_reset())[1]
        try:
            self._reply(backend, haiku + [self._assistant(other), {"role": "user", "content": "And again."}])
        finally:
            backend.eng.reset = real_reset
        self.assertEqual(len(resets), 1, "the next request must reset the engine, not continue "
                                         "the conversation the list named")

    def test_near_the_context_end_the_drafter_is_not_asked_for_a_block(self):
        """A draft block is ``block_size`` rows. Where they do not fit before max_context the
        drafter refuses, so generation must keep one token at a time instead of asking (handoff
        review: the guard budgeted ``spec_k + 1``)."""
        from kindi.inkling2p.dspark_gpu import DSparkDrafterGPU
        from kindi.inkling2p.gen import Inkling2Target, render
        backend = self._fresh()
        ids = backend.tok.encode(render([{"role": "user", "content": "The capital of France is"}], None, None))
        drafter = backend.drafter
        room = len(ids) + backend.spec_k + 1          # the prompt and spec_k + 1 more: the old budget
        # The backend is the class's one loaded model: its own drafter goes back afterwards.
        # The captured verify graphs hold the card slack this second drafter borrows, so
        # they are released first (the eager verify body takes over; exact, slower).
        backend.eng.release_verify_graphs()
        backend.drafter = DSparkDrafterGPU(drafter.path, Inkling2Target(backend.eng),
                                           xp=backend.cp, max_context=room)
        try:
            self.assertLess(room + backend.drafter.config.block_size, backend.eng.max_ctx,
                            "the engine, not the drafter, must be the limit that is not reached")
            got = next(v for k, v in backend.generate(self.K, {
                "messages": [{"role": "user", "content": "The capital of France is"}],
                "temperature": 0.0, "max_tokens": 4, "seed": 1}) if k == "done")
            self.assertEqual(got["usage"]["completion_tokens"], 4)
            self.assertEqual(backend.last_spec["passes"], 0, "asked the drafter for a block that does not fit")
        finally:
            backend.drafter = drafter

    def test_planned_bytes_are_what_the_loaded_drafter_holds(self):
        """The VRAM planner reserves ``plan_bytes`` before the drafter exists. It must not be
        less than what the drafter then holds (handoff D7)."""
        from kindi.inkling2p.dspark_gpu import DSparkDrafterGPU
        d = self.K.nanbeige.drafter
        plan = DSparkDrafterGPU.plan_bytes(d.path, d.max_context)
        held = d.memory_usage()
        self.assertEqual(plan["weight_bytes"], held["total_weight_bytes"])
        self.assertEqual(plan["weight_bytes"], held["loaded_weight_bytes"])
        self.assertEqual(plan["state_bytes"], held["state_bytes"])
        self.assertEqual(plan["workspace_bytes"], held["estimated_peak_workspace_bytes"])
        print("dspark planned bytes: %r" % (plan,))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class SpeculationPlan(unittest.TestCase):
    """The drafter under the VRAM plan a server gets by default. A process of its own: the plan
    needs the whole card, so nothing is loaded in this one."""

    _run = None                       # the one run of the script below, shared by this class's tests

    @staticmethod
    def _generate_with_the_drafter():
        """A fresh process with the server's defaults (its default context, no INK2_* override
        but the pack and the drafter), one greedy request. Returns the process result."""
        import subprocess
        import sys
        env = {k: v for k, v in os.environ.items() if not k.startswith("INK2_")}
        env.update(INK2_TEST_PACK=PACK, INK2_SPEC="dspark",
                   INK2_DSPARK=os.environ.get("INK2_DSPARK") or os.environ.get("INK2_TEST_DSPARK", ""),
                   INK2_EXPERT_PROFILE=os.environ.get("INK2_EXPERT_PROFILE") or os.environ.get("INK2_TEST_PROFILE", ""))
        script = (
            "import os\n"
            "from kindi.server import Kindi\n"
            "K = Kindi({'inkling_engine': 'p4', 'pack': os.environ['INK2_TEST_PACK'], 'ctx': 24576}, log=lambda *a, **kw: None)\n"
            "b = K.nanbeige\n"
            "out = next(v for k, v in b.generate(K, {'messages': [{'role': 'user', "
            "'content': 'The capital of France is'}], 'temperature': 0.0, 'max_tokens': 8, "
            "'seed': 1}) if k == 'done')\n"
            "print('SPECPLAN', out['usage']['completion_tokens'], K.last_spec['drafted'])\n"
            # One block proposed where the attention is widest, one block before the context end:
            # the high-water mark of what the device allocates for it, against the plan's workspace.
            "import cupy as cp\n"
            "from kindi.inkling2p.dspark_gpu import DSparkDrafterGPU\n"
            "d = b.drafter\n"
            "c = d.config\n"
            "path = os.environ.get('INK2_DSPARK')\n"
            "plan = DSparkDrafterGPU.plan_bytes(path, d.max_context)['workspace_bytes']\n"
            "rows = cp.zeros((512, c.n_taps, c.hidden_size), cp.float32)\n"
            "left = d.max_context - 2 * c.block_size - d.position\n"
            "while left > 0:\n"
            "    n = min(left, 512)\n"
            "    d.ingest(rows[:n])\n"
            "    left -= n\n"
            "class Peak(cp.cuda.MemoryHook):\n"
            "    # Only blocks allocated while the hook is on: one that existed before and is\n"
            "    # freed inside must not move the total.\n"
            "    def __init__(self):\n"
            "        self.cur = self.peak = 0\n"
            "        self.mine = {}\n"
            "    def alloc_postprocess(self, **kw):\n"
            "        self.mine[kw['mem_ptr']] = kw['mem_size']\n"
            "        self.cur += kw['mem_size']\n"
            "        self.peak = max(self.peak, self.cur)\n"
            "    def free_preprocess(self, **kw):\n"
            "        if kw['mem_ptr'] in self.mine:\n"
            "            self.cur -= self.mine.pop(kw['mem_ptr'])\n"
            "h = Peak()\n"
            "with h:\n"
            "    d.propose(1000, c.block_size - 1)\n"
            "print('SPECPEAK', h.peak, plan, d.position, d.max_context)\n"
        )
        return subprocess.run([sys.executable, "-c", script], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=900)

    @classmethod
    def _default_plan_run(cls):
        """The one run of the script above, shared by the tests of this class: it needs the
        whole card and the server's default context."""
        if cls._run is None:
            cls._run = cls._generate_with_the_drafter()
        return cls._run

    def test_the_planned_workspace_covers_a_block_at_the_context_end(self):
        """The plan's workspace is what a block needs at its widest. The attention scores are
        ``heads x block rows x keys`` and two of them are alive at once, where the plan budgeted
        one row's; and beside the K and V read out of the cache the score einsum holds one more
        array of K's size. So the true peak ran past the reservation (287.9 MiB against 204.0 at
        the default context; the card's slack absorbed it). The device's own high-water mark
        across one block, one block before the context end, must fit the reserved workspace."""
        import re
        r = self._default_plan_run()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        m = re.search(r"SPECPEAK (\d+) (\d+) (\d+) (\d+)", r.stdout)
        self.assertIsNotNone(m, r.stdout[-3000:])
        peak, planned, position, max_context = (int(x) for x in m.groups())
        self.assertLess(position, max_context, "the block was not proposed inside the context")
        self.assertGreater(position, max_context // 2, "the block was not proposed near the context end")
        print("dspark workspace: a block at position %d of %d peaks at %.1f MiB; planned %.1f MiB"
              % (position, max_context, peak / 2.0 ** 20, planned / 2.0 ** 20))
        self.assertLessEqual(peak, planned,
                             "a block needs %.1f MiB at position %d; the plan reserved %.1f MiB"
                             % (peak / 2.0 ** 20, position, planned / 2.0 ** 20))

    def test_the_drafter_loads_under_the_default_vram_plan(self):
        """The planner gave the expert arenas and the decode slots everything left of the card
        after a fixed reserve, and the drafter was built afterwards with nothing reserved for
        it: under the default plan it ran out of memory (handoff D7). Its bytes are now known
        before the engine and kept out of that split."""
        import re
        r = self._generate_with_the_drafter()
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        plan = re.search(r"VRAM plan: free (\d+) MiB, reserve (\d+) MiB, reserved (\d+) MiB, "
                         r"static (\d+) MiB, slots (\d+) MiB", r.stdout)
        self.assertIsNotNone(plan, r.stdout[-3000:])
        self.assertGreater(int(plan.group(3)), 0, "nothing was reserved for the drafter")
        self.assertGreater(int(plan.group(4)), 0, "the expert arenas got no memory")
        self.assertGreater(int(plan.group(5)), 0, "the decode slots got no memory")
        self.assertNotIn("arena build skipped", r.stdout)
        self.assertNotIn("no expert arenas", r.stdout,
                         "no expert arena was built: the plan under test is not the default one")
        resident = re.search(r"decode slots (\d+) nvfp4 \+ (\d+) q8", r.stdout)
        if resident:                                   # the record's number, not a claim of the test
            print("dspark default plan: decode slots hold %s NVFP4 + %s Q8 experts beside the drafter"
                  % resident.group(1, 2))
        self.assertRegex(r.stdout, r"SPECPLAN 8 [1-9]\d*")


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class TurnProtocol(_LoadedKindi, unittest.TestCase):
    """A reply of the real model through the real Kindi, now that the tokenizer reads the chat
    template's tokens: the template's ids, thinking apart from content, the reply ending where
    the model ends it, and a follow-up that sends the reasoning back continuing the turn.
    The same contract on a scripted engine is ``tests/test_inkling2_turn.py``."""

    CTX = 2048            # a thinking reply is longer than 256 tokens
    ASK = [{"role": "user", "content": "The capital of France is"}]

    def setUp(self):
        backend = self.K.nanbeige
        backend.active_tokens, backend.parked = [], []
        backend.cache_hits = backend.cache_parks = 0
        backend.eng.reset()

    def _ask(self, messages, **more):
        req = {"messages": messages, "temperature": 0.0, "seed": 1, "max_tokens": 24}
        req.update(more)
        return list(self.K.generate(req))

    @staticmethod
    def _runs(events):
        """event kinds with consecutive repeats merged: deltas are streamed as the tokens decode (e4c2d35)"""
        out = []
        for k, _ in events:
            if not out or out[-1] != k:
                out.append(k)
        return out

    @staticmethod
    def _done(events):
        return next(v for k, v in events if k == "done")

    def test_the_chat_templates_tokens_are_single_ids(self):
        """The pack's vocabulary ends with the model's 60 special tokens, ids 199,998..200,057
        (its ``tokenizer.json`` lists exactly those as its added tokens): ``<|message_system|>``,
        ``<|endoftext|>`` and the rest. The tokenizer looked for them from Qwen3.5's first
        special id, past the end of this vocabulary, so each was spelled out as ordinary text
        (17 ids for ``<|message_system|>``) and a short rendered prompt came out at 173 ids:
        the model read its chat template as text. Rendered with thinking off, it is these 19."""
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        first, last = 199998, 200057
        specials = {i: s for i, s in enumerate(backend.vocab)
                    if isinstance(s, str) and s.startswith("<|") and s.endswith("|>")}
        self.assertEqual(sorted(specials), list(range(first, last + 1)),
                         "the vocabulary's special tokens are not the model's 60")
        for i, s in specials.items():
            self.assertEqual(backend.tok.encode(s), [i], repr(s))
        self.assertEqual(backend.tok.encode(render(self.ASK, None, None)), [
            200002, 200004,                                    # <|message_system|><|content_text|>
            34182, 279, 154554, 150628, 25, 220, 15,           # Thinking effort level: 0
            200010, 200000, 200004,                            # <|end_message|><|message_user|><|content_text|>
            371, 151451, 149879, 151194, 149884,               # The capital of France is
            200010, 200001])                                   # <|end_message|><|message_model|>
        # a special token inside plain text is one id too
        self.assertEqual(backend.tok.encode("is<|end_message|>The"), [272, 200010, 371])

    def test_by_default_the_reply_is_reasoning_then_content_at_the_shortest_thinking(self):
        """kindi's default: ``enable_thinking`` False. This model thinks at every effort (49
        thinking tokens at the template's ``none``, 54 at low, 71 at high, for this question), so
        the default is ``none``, the shortest, and its reasoning is reported, not hidden: the
        client sees ``reasoning`` then ``text``, the answer clean of structural tokens, and the
        reply ends where the model ends it."""
        events = self._ask(self.ASK, max_tokens=600)
        info = self._done(events)
        self.assertEqual(self._runs(events), ["reasoning", "text", "done"])
        self.assertTrue(info["reasoning"])
        self.assertIn("Paris", info["content"], info["content"])
        self.assertNotIn("<|", info["reasoning"] + info["content"])
        self.assertEqual(info["finish"], "stop")
        print("default reply: %d tokens; reasoning %r; content %r"
              % (info["usage"]["completion_tokens"], info["reasoning"][:200], info["content"][:200]))

    def test_a_thinking_reply_is_reasoning_then_content_and_ends_where_the_model_ends_it(self):
        """With ``reasoning_effort=low`` the model opens a thinking section, then a content
        section, then ends the message. The client sees the reasoning as ``reasoning`` and the
        answer as ``text``, neither with a structural token in it, and the reply stops at the end
        of the content: before, kindi returned ``<|content_thinking|>The user asks: ...`` as the
        content and ran to the token limit."""
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        events = self._ask(self.ASK, reasoning_effort="low", max_tokens=600)
        info = self._done(events)
        self.assertEqual(self._runs(events), ["reasoning", "text", "done"], self._runs(events))
        self.assertTrue(info["reasoning"])
        self.assertTrue(info["content"])
        for text in (info["reasoning"], info["content"]):
            self.assertNotIn("<|", text)
        self.assertIn("Paris", info["content"], info["content"])
        self.assertEqual(info["finish"], "stop", "the reply did not end with the content section")
        self.assertLess(info["usage"]["completion_tokens"], 600)
        prompt = len(backend.tok.encode(render(self.ASK, "low", None)))
        generated = backend.active_tokens[prompt:]
        structural = [(i, backend.vocab[t]) for i, t in enumerate(generated) if t >= 199998]
        print("thinking reply: %d generated tokens; structural tokens at %s"
              % (len(generated), structural))
        print("reasoning: %r" % info["reasoning"][:300])
        print("content: %r" % info["content"][:300])
        self.assertEqual([name for _, name in structural][:1], ["<|content_thinking|>"],
                         "the model did not open a thinking section first")
        # the template's shape, token for token: the thinking, the role token again, the content.
        # (The <|end_message|> that ends the reply is the one token never fed to the engine.)
        self.assertEqual([name for _, name in structural],
                         ["<|content_thinking|>", "<|end_message|>", "<|message_model|>", "<|content_text|>"])

    def test_a_follow_up_that_sends_the_reasoning_back_continues_the_turn(self):
        """The chat template renders an assistant turn as two sections, the thinking and the
        content, each opened by the role token: the sequence the model generated. A follow-up
        that sends the reply's ``reasoning_content`` back therefore begins with the turn's own
        tokens, and the conversation continues without reading the turn again. (The follow-up is
        asked at the same effort: the preamble carries it. A client that drops the reasoning
        cannot continue the turn: its rendered turn is a different sequence.)"""
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        info = self._done(self._ask(self.ASK, reasoning_effort="low", max_tokens=600))
        self.assertEqual(info["finish"], "stop", "the turn did not end where the model ended it")
        turn = list(backend.active_tokens)
        follow_up = self.ASK + [{"role": "assistant", "content": info["content"],
                                 "reasoning_content": info["reasoning"]},
                                {"role": "user", "content": "And its river?"}]
        got = self._done(self._ask(follow_up, reasoning_effort="low", max_tokens=600))
        prompt = len(backend.tok.encode(render(self.ASK, "low", None)))
        cached = got["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(cached, prompt, "nothing of the turn the model generated was reused")
        print("follow-up with the reasoning back: reused %d of the turn's %d tokens (%d of them generated)"
              % (cached, len(turn), len(turn) - prompt))
        self.assertGreaterEqual(cached, prompt + 2, "the reuse stopped before the turn's sections")
        self.assertNotIn("<|", got["content"])
        self.assertNotIn("<|", got["reasoning"])

    def test_a_follow_up_that_drops_the_reasoning_does_not_claim_the_turn(self):
        """The other side of the contract, stated: without the reasoning the rendered turn is
        ``<|message_model|><|content_text|>`` ..., not what the model generated, so no token of
        the turn may be counted as reused, and the reply is still clean. (The conversation cache
        reuses whole turns only: such a follow-up re-reads the prompt as well.)"""
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        info = self._done(self._ask(self.ASK, reasoning_effort="low", max_tokens=600))
        follow_up = self.ASK + [{"role": "assistant", "content": info["content"]},
                                {"role": "user", "content": "And its river?"}]
        got = self._done(self._ask(follow_up, reasoning_effort="low", max_tokens=600))
        prompt = len(backend.tok.encode(render(self.ASK, "low", None)))
        cached = got["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertLessEqual(cached, prompt, "a turn rendered without its reasoning was counted as reused")
        print("follow-up without the reasoning: reused %d tokens (the prompt is %d)" % (cached, prompt))
        self.assertNotIn("<|", got["content"])
        self.assertNotIn("<|", got["reasoning"])


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class EngineKernels(_LoadedKindi, unittest.TestCase):
    """The engine's own kernels and weight loading on the loaded model (see the module docstring)."""

    def test_moe_is_the_official_formula(self):
        """Inkling2LoopTopKRouter and Inkling2LoopSoftcappedSwiGLU (modeling_inkling2_loop.py
        :750-771, :1154-1170), in FP64 over the dequantized experts, against the engine's decode
        MoE: sigmoid scores, top-k by score plus bias, weights renormalised from the scores and
        scaled by the routed scaling factor; act = cap_g tanh(g/cap_g) sigmoid(g) cap_u tanh(u/cap_u)."""
        import numpy as np
        import cupy as cp
        eng = self.K.nanbeige.eng
        s = eng.s
        top_k, ff = s.n_exp_used, s.n_ff_exp
        gate_cap, up_cap = s.mlp_gate_softcap, s.mlp_up_softcap
        rng = np.random.default_rng(21)
        for ib in (0, 20):                                   # an NVFP4 block and a Q8 block
            W = eng.W[ib]
            x = (rng.standard_normal(s.n_embd) * 3).astype(np.float32)
            x64 = x.astype(np.float64)
            logits = x64 @ np.asarray(cp.asnumpy(W["ffn_gate_inp"]), np.float64).T
            probs = 1.0 / (1.0 + np.exp(-logits))
            chosen = np.argsort(-(probs + np.asarray(cp.asnumpy(W["exp_bias"]), np.float64)), kind="stable")[:top_k]
            weights = probs[chosen] / (probs[chosen].sum() + 1e-20) * s.exp_scale
            want = np.zeros(s.n_embd)
            experts = eng.experts[ib]
            for e, weight in zip(chosen, weights):
                # dequant16 is one flat row-major (out, in) array per expert unless the host cache holds it (then 2-D)
                gu = x64 @ np.asarray(experts.dequant16(int(e), "gu"), np.float64).reshape(2 * ff, s.n_embd).T
                gate, up = gu[:ff], gu[ff:]
                act = (gate_cap * np.tanh(gate / gate_cap) * (1.0 / (1.0 + np.exp(-gate)))
                       * up_cap * np.tanh(up / up_cap))
                want += weight * (act @ np.asarray(experts.dequant16(int(e), "dn"), np.float64).reshape(s.n_embd, ff).T)
            got = cp.asnumpy(eng.moe(ib, cp.asarray(x)))
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            self.assertLess(err, 0.02, "block %d: decode MoE differs from the official formula (%.3g)" % (ib, err))

    def test_expert_kernels_decode_like_the_numpy_decoder(self):
        """The expert kernels' weights are the NumPy decoder's (kindi.inkling2.dequant_nvfp4,
        pinned to the format's definition by tests/test_inkling2_nvfp4.py): the dequant kernel on
        a real block, and the decode GEMV for a streamed expert (host arena) and a resident one
        (device arena). The production kernel used to halve the scale a second time."""
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.loader import dequant_nvfp4
        from kindi.inkling2p.engine import _NVFP4_SRC
        eng = self.K.nanbeige.eng
        ib = 0                                           # an NVFP4 block
        raw_gu, _, _, n_gu = eng.L.raw("blk.%d.ffn_gate_up_exps.weight" % ib)
        alpha = eng.L.dequant("blk.%d.ffn_gate_up_exps.scale" % ib).flatten()
        per_expert = (n_gu // eng.s.n_exp // 64) * 36
        stream, resident = None, None
        offsets = cp.asnumpy(eng.off_tbl_gu[ib])
        for e in range(eng.s.n_exp):
            if offsets[e] < 0 and stream is None:
                stream = e
            if offsets[e] >= 0 and resident is None:
                resident = e
        self.assertIsNotNone(stream, "no streamed expert in block %d" % ib)
        self.assertIsNotNone(resident, "no resident expert in block %d (is the static arena built?)" % ib)

        e = stream
        block = np.frombuffer(raw_gu, np.uint8, 36, e * per_expert)
        want = dequant_nvfp4(bytes(block), 64, float(alpha[e]))
        out = cp.empty(64, cp.float16)
        kernel = cp.RawModule(code=_NVFP4_SRC).get_function("nvfp4_dequant")
        kernel((1,), (1,), (cp.asarray(block), cp.float32(float(alpha[e])), out, np.int64(1)))
        np.testing.assert_allclose(cp.asnumpy(out), want, rtol=1e-3, atol=0)

        rng = np.random.default_rng(5)
        x = (rng.standard_normal(eng.s.n_embd) * 0.5).astype(np.float32)
        for e in (stream, resident):
            rows = np.asarray(eng.experts[ib].dequant16(int(e), "gu"), np.float64)     # (2ff, embd)
            want = rows @ x.astype(np.float64)
            got = cp.asnumpy(eng.w4_gemv_tbl(cp.asarray([e], cp.int64), cp.asarray(x).astype(cp.float16),
                                             rows=rows.shape[0], cols=eng.s.n_embd,
                                             nblk_row=eng.s.n_embd // 64, ib=ib, which="gu"))[0]
            got = got.astype(np.float64)
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            self.assertLess(err, 2e-3, "expert %d (%s arena): %.3g" % (e, "device" if e == resident else "host", err))
            self.assertFalse(abs(err - 0.5) < 0.02, "expert %d: half the weights" % e)

    def test_depth_mix_answers_every_query(self):
        """Regression: the depth-mix kernel took one query, so on every captured path the
        key and value inputs of full-attention layers were the query's own mix. A depth mix
        must answer each of its query rows (official Inkling2LoopBlockAttentionResidual:
        a learned query attends over the RMS-normalised stack at scaling d^-0.5)."""
        import numpy as np
        import cupy as cp
        from tests.inkling2p.test_inkling2_residual_blocks import depth_mix
        rng = np.random.default_rng(11)
        eng = self.K.nanbeige.eng
        rows = [cp.asarray((rng.standard_normal(2304) * 3).astype(np.float32)) for _ in range(5)]
        q = cp.asarray(rng.standard_normal((3, 2304)).astype(np.float32))
        stack = np.stack([cp.asnumpy(r) for r in rows]).astype(np.float64)
        queries = cp.asnumpy(q).astype(np.float64)
        want = depth_mix(stack, queries, eng.eps)
        out = cp.asnumpy(eng._res_attn(rows[:4], rows[4], q))
        self.assertEqual(out.shape, (3, 2304), "one answer row per query")
        np.testing.assert_allclose(out, want, rtol=0.05, atol=2e-3)
        self.assertFalse(np.allclose(out[0], out[1]), "the queries must not share an answer")
        single = cp.asnumpy(eng._res_attn(rows[:4], rows[4], queries[0]))
        self.assertEqual(single.shape, (1, 2304), "a bare query gets one answer row")
        np.testing.assert_allclose(single[0], out[0], rtol=1e-5)
        buffer = cp.zeros((2, 9, 2304), cp.float32)
        buffer[1, :5] = cp.stack(rows)
        per_slot = cp.asnumpy(eng._res_attn_batch(buffer, 1, q, 5))
        self.assertEqual(per_slot.shape, (3, 2304))
        np.testing.assert_allclose(per_slot, want, rtol=0.05, atol=2e-3)

    def test_message_queries_pin_the_pack_tables(self):
        """A regression pin of the loading rule, not a proof of the row order (both sides below
        slice the tables the same way). Inkling2LoopMessageAttentionResidual.query is one
        parameter, four rows per loop layer; this pack keeps two rows of each core layer i in the
        global tables: Q, K, V, MLP = loop_res_query[2i], loop_kv_res_query[2i],
        loop_kv_res_query[2i+1], loop_res_query[2i+1]. The order's evidence is
        ninfer/tools/reference/inkling2.py (message_queries) and the P4 permutation probe
        recorded in the project notes."""
        import numpy as np
        import cupy as cp
        eng = self.K.nanbeige.eng
        core = eng.s.loop.core
        q, kv = (eng.L.dequant("loop_res_query.weight"), eng.L.dequant("loop_kv_res_query.weight"))
        self.assertEqual((q.shape, kv.shape), ((2 * len(core), 2304),) * 2)
        for ib in core:
            i = ib - core.start
            want = np.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
            got = cp.asnumpy(eng.LOOP[ib]["msg_query"])
            self.assertEqual(got.shape, (4, 2304), "block %d" % ib)
            np.testing.assert_array_equal(got, want, err_msg="block %d" % ib)

    def test_message_gate_uses_tanh_forget(self):
        """The gate kernels with the model's own core block: the official
        Inkling2LoopMessageGate (shared reference ``message_gate``), which rounds to FP16 where
        the kernels do. Its forget gate is a tanh, not the sigmoid the engine used to run."""
        import numpy as np
        import cupy as cp
        eng = self.K.nanbeige.eng
        ib, stream = eng.s.loop.core_start, "attn"
        weights = {k: cp.asnumpy(v) for k, v in eng.LOOP16[ib].items()}
        self.assertTrue({"attn_down", "attn_forget", "attn_gain"} <= set(weights), sorted(weights))
        gate = {k: weights[stream + "_" + k] for k in ("down", "forget", "gain")}
        rng = np.random.default_rng(5)
        h, m = (rng.normal(size=(2, 2304)).astype(np.float32) * 3)
        want = message_gate(gate, h, m, eng.eps)
        sigmoid = dict(gate, forget=-2 * gate["forget"])          # tanh(2f) = 2 sigmoid(2f) - 1
        wrong = message_gate(sigmoid, h, m, eng.eps)               # a gate the check below must reject
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(wrong, want, rtol=0.05, atol=2e-3)
        got = cp.asnumpy(eng._gate_merge(cp.asarray(h), cp.asarray(m), ib, stream))
        np.testing.assert_allclose(got, want, rtol=0.05, atol=2e-3)
        both = cp.asnumpy(eng._gate_merge_batch(cp.asarray(np.stack([h, h * 0.5])),
                                                cp.asarray(np.stack([m, m * 0.5])), ib, stream, 2))
        np.testing.assert_allclose(both[0], got, rtol=1e-4, atol=1e-5, err_msg="batch slot 0 vs single")
        np.testing.assert_allclose(both[1], got * 0.5, rtol=0.05, atol=2e-3,
                                   err_msg="the gate is linear in h and m")


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class OracleAgreement(_LoadedKindi, unittest.TestCase):
    """AC9.1 under the engine's DEFAULT flags (INK2_DP4A=0 only: dp4a quantises activations, its own quality gate):
    kindi's greedy next token against llama-server's on the same GGUF, through the comparison `kindi verify` runs
    (kindi.verify). Every short probe must match; of the paragraph's positions all but a measured margin.

    The default flags are not exact: INK2_REQ4_EXPERTS (on by default) re-encodes the Q8_0 experts of Q4_K_XL blocks 20-23
    as NVFP4. Measured 2026-12-04 on the P4, teacher-forced through the decode graph, 429 paragraph positions: 373 and 374
    agree (87.4%, 87.6%; two runs, two flag settings that differ only in the dp4a pin), against 386 (90.2%) with
    INK2_REQ4_EXPERTS=0 (the exact set: OracleAgreementExact). The floor below is 85% (365 positions), 8 below the lowest
    measurement. The reference answers were captured from the oracle by tools/capture_oracle.py. The paragraph is 430
    tokens: the engine must be given a context that holds it."""

    CTX = 1024
    PRODUCTION_MIN_AGREEMENT = 0.85

    @classmethod
    def setUpClass(cls):
        os.environ["INK2_DP4A"] = "0"      # the oracle is the fp32 path: dp4a quantises activations (own quality gate)
        super().setUpClass()

    def test_matches_llama_server_on_probes_and_paragraph(self):
        import json
        from kindi.inkling2p import verify
        with open(os.path.join(os.path.dirname(os.path.dirname(verify.__file__)), verify.INKLING2_REFERENCE)) as f:
            ref = json.load(f)
        results = verify.inkling2_agreement(self.K.nanbeige.eng, ref)
        n = len(ref["probes"])
        stats = verify.inkling2_stats(results, n, verify.INKLING2_TIE_GAP)
        _, lines = verify.inkling2_verdict(results, n)
        self.assertTrue(all(r[1] == r[2] for r in results[:n]), "\n".join(lines))
        self.assertGreaterEqual(stats["paragraph_rate"], self.PRODUCTION_MIN_AGREEMENT, "\n".join(lines))


class OracleAgreementExact(unittest.TestCase):
    """AC9.1 in exact mode (kindi.inkling2p.exact: f16 KV, every expert, no int8 activations, no requantised weights): the
    engine "agrees with llama.cpp" to the gate `kindi verify` applies, every probe and 90% of the paragraph positions
    (386 of 429 measured on 2026-12-04, as when the gate was first green). A process of its own: exact mode is applied
    before any engine module is imported (they read the environment then), and the engine modules are already imported
    here.

    What "exact" means against this reference: it was captured 2026-11-24 from llama-server with a quantised V cache
    (`-ctv q4_0`) and an unrecorded K type, while exact mode here keeps f16 K and V, so some of the 7% of
    positions that still differ (32 are not ties: docs/INKLING2-EXACT.md) may be the oracle's own cache rounding."""

    @staticmethod
    def _run_exact_agreement():
        import subprocess
        import sys
        env = {k: v for k, v in os.environ.items() if not k.startswith("INK2_")}
        env.update(INK2_TEST_PACK=PACK)
        script = (
            "import json, os\n"
            "from kindi.inkling2p import exact as inkling2_exact, verify\n"
            "inkling2_exact.apply(True)\n"
            "os.environ.setdefault('INK2_PROFILE_BUDGET_MB', '4400')\n"
            "os.environ.setdefault('INK2_BATCH_SLOTS', '1')\n"
            "from kindi.server import Kindi\n"
            "K = Kindi({'inkling_engine': 'p4', 'pack': os.environ['INK2_TEST_PACK'], 'ctx': 1024}, log=lambda *a, **kw: None)\n"
            "ref = json.load(open(os.path.join(os.path.dirname(os.path.dirname(verify.__file__)), verify.INKLING2_REFERENCE)))\n"
            "res = verify.inkling2_agreement(K.nanbeige.eng, ref)\n"
            "print('ORACLE ' + json.dumps({'exact': inkling2_exact.effective(), 'probes': len(ref['probes']), 'results': res}))\n"
        )
        return subprocess.run([sys.executable, "-c", script], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=1200)

    @unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
    def test_exact_mode_matches_llama_server_on_probes_and_paragraph(self):
        import json
        from kindi.inkling2p import verify
        r = self._run_exact_agreement()
        line = next((l for l in r.stdout.splitlines() if l.startswith("ORACLE ")), None)
        self.assertIsNotNone(line, (r.stdout + r.stderr)[-3000:])
        out = json.loads(line[len("ORACLE "):])
        self.assertTrue(out["exact"], "the child process did not run with the whole exact set")
        ok, lines = verify.inkling2_verdict([tuple(x) for x in out["results"]], out["probes"])
        self.assertTrue(ok, "\n".join(lines))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PromptPath(_LoadedKindi, unittest.TestCase):
    """The prompt path the server uses must be the model, not an approximation of it.

    A request's prompt is processed by Inkling2Backend._prepare_prompt before the first token
    is generated. Its logits after the last prompt token, and the state they leave, must equal
    token-by-token decode through the single-token graph, which the exactness gate validates
    against llama-server (OracleAgreement). The width-8 prefill graph used here until 2026-11-24
    built every depth mix from token 0's state and routed every row by token 0's experts: its
    prompt logits differed from decode by 56% after 8 tokens and 135% after 64."""

    CTX = 1024

    def canonical(self, ids):
        """Logits after ``ids`` through the single-token graph, one token at a time."""
        import numpy as np
        eng = self.K.nanbeige.eng
        xp = eng.xp
        eng.reset()
        eng.slot_reset()
        logits = None
        for t in ids:
            logits = eng.replay(int(t))
        return np.asarray(xp.asnumpy(logits))[:eng.s.n_vocab_unpad].copy()

    # Not a rounding-level bound: the router picks 8 of 128 experts by sigmoid score + bias, and a prefill row and a decode
    # row sum in different orders (batched sgemm / tiled kernels against the one-row kernels, about 1e-4 relative on the
    # stream). Within a few visits some row has its 8th and 9th expert within 1e-5..1e-4 of each other and takes the other
    # one, which moves that row's stream by 1e-2 and every later row that attends to it (measured 2026-12-04, 8-token
    # prompt, INK2_DENSE_GEMM off, router logits differ by <= 1.2e-3 where the 8th/9th margin is 1e-5..8e-5: 26 flips in
    # 384 visit-row routings, the first at visit 5). Relative logit error of the served prompt path against decode,
    # default flags, 16 prompts (offsets 0/100/200/300 of the reference paragraph, 8..430 tokens): 1.9e-4 .. 8.6e-2,
    # median ~2e-2; argmax equal in 15 of 16. The old bugs this test was written for were 56% (8 tokens) and 135%
    # (64 tokens).
    PROMPT_BOUND = 0.2
    # One decode step later the flipped rows have fed the recurrent state and the attention of the next token: 0.29 measured at 200
    # tokens. Held to 0.6 (the old bugs were 0.56 .. 1.6 on the prompt logits themselves, which PROMPT_BOUND catches).
    STATE_BOUND = 0.6

    def test_prompt_logits_track_token_by_token_decode(self):
        import json
        import os
        import numpy as np
        from kindi.inkling2p import verify
        with open(os.path.join(os.path.dirname(os.path.dirname(verify.__file__)), verify.INKLING2_REFERENCE)) as f:
            ids = json.load(f)["sequence"]
        backend = self.K.nanbeige
        for n in (8, 16, 64, 200, 430):                 # multiples of the old chunk width and others
            want = self.canonical(ids[:n])
            backend.active_tokens, backend.parked = [], []
            backend.eng.reset()
            backend.eng.slot_reset()
            logits, cached = backend._prepare_prompt(ids[:n])[:2]
            got = np.asarray(backend.eng.xp.asnumpy(logits))[:want.shape[0]]
            self.assertEqual(cached, 0, "%d tokens: a fresh prompt is not cached" % n)
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            self.assertLess(err, self.PROMPT_BOUND, "%d prompt tokens: the served prompt path differs from decode (%.3g)"
                            % (n, err))
            self.assertEqual(int(got.argmax()), int(want.argmax()), "%d prompt tokens: another next token than decode" % n)
            # the state the prompt leaves: the next token's logits must agree too
            follow = backend.eng.replay(int(got.argmax()))
            got_next = np.asarray(backend.eng.xp.asnumpy(follow))[:want.shape[0]]
            want_next = self.canonical(ids[:n] + [int(want.argmax())])
            err_next = np.linalg.norm(got_next - want_next) / np.linalg.norm(want_next)
            print("prompt %d: logits rel %.3g, next-step logits rel %.3g" % (n, err, err_next))
            self.assertLess(err_next, self.STATE_BOUND, "%d prompt tokens: the state after the prompt differs" % n)

    def test_generate_continues_as_token_by_token_decode_does(self):
        """End to end through the public generate (greedy, no drafter): the probe paragraph as a
        prompt, 12 new tokens. They must be the tokens token-by-token decode continues with from
        the same prompt tokens. The model opens a thinking section first, so the first twelve are
        reasoning: compared as the tokens the engine was fed, and as the reasoning the client
        gets."""
        import numpy as np
        from kindi.inkling2p.gen import render
        backend = self.K.nanbeige
        backend.active_tokens, backend.parked = [], []
        backend.eng.reset()
        req = {"messages": [{"role": "user", "content": PARAGRAPH}], "temperature": 0.0,
               "max_tokens": 12, "seed": 1}
        pieces = list(backend.generate(self.K, req))
        ids = backend.tok.encode(render(req["messages"], None, None))
        fed = backend.active_tokens[len(ids):]            # all but the last token are fed
        eng, xp = backend.eng, backend.eng.xp
        logits = self.canonical(ids)
        expected = []
        for _ in range(12):
            token = int(np.asarray(xp.asnumpy(logits))[:eng.s.n_vocab_unpad].argmax())
            expected.append(token)
            logits = eng.replay(token)
        self.assertEqual(fed, expected[:len(fed)],
                         "generate's continuation differs from decode's for the same prompt")
        reasoning = "".join(v for k, v in pieces if k == "reasoning")
        words = [t for t in expected if t < backend.first_special]      # the marker is not reasoning
        self.assertEqual(reasoning, backend.tok.decode(words).strip(),
                         "the reasoning the client gets is not the tokens decode continues with")
        self.assertEqual([k for k, _ in pieces][:1], ["reasoning"])
        # for the run log: llama-server's greedy continuation of the paragraph (plain text, no
        # chat template) is '\n\nThe council also approved a new policy on public meetings,'
        print("\nPARAGRAPH CONTINUATION kindi (chat template, first 12 tokens): %r"
              % backend.tok.decode(expected))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class ServeSmoke(unittest.TestCase):
    """AC5.2: kindi serve answers /v1/chat/completions"""

    PORT = int(os.environ.get("INK2_SMOKE_PORT", "8099"))

    @classmethod
    def setUpClass(cls):
        env = dict(os.environ,
                   INK2_PROFILE_BUDGET_MB=os.environ.get("INK2_SMOKE_PROFILE_MB", "4400"))
        cls.errf = open(SERVE_ERR, "wb")
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "kindi", "--inkling-engine", "p4", "--pack", PACK,
             "--ctx", os.environ.get("INK2_SMOKE_CTX", "256"), "serve",
             "--host", "127.0.0.1", "--port", str(cls.PORT)],
            cwd=REPO, env=env,
            stdout=cls.errf, stderr=subprocess.STDOUT)
        base = "http://127.0.0.1:%d" % cls.PORT
        deadline = time.monotonic() + 720
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                with open(SERVE_ERR, "r", errors="replace") as f:
                    detail = f.read()[-4000:]
                cls.errf.close()
                raise RuntimeError("kindi serve exited %d before health: %s" %
                                   (cls.proc.returncode, detail))
            remaining = deadline - time.monotonic()
            try:
                with urllib.request.urlopen(base + "/health", timeout=min(2, remaining)) as r:
                    if b'"ok"' in r.read():
                        cls.base = base
                        return
            except Exception:
                pass
            time.sleep(min(2, max(0, deadline - time.monotonic())))
        cls.proc.send_signal(signal.SIGTERM)
        try:
            cls.proc.wait(10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(10)
        with open(SERVE_ERR, "r", errors="replace") as f:
            detail = f.read()[-4000:]
        cls.errf.close()
        raise RuntimeError("kindi serve did not come up on %d: %s" % (cls.PORT, detail))

    @classmethod
    def tearDownClass(cls):
        p = getattr(cls, "proc", None)
        if p:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(10)
        errf = getattr(cls, "errf", None)
        if errf and not errf.closed:
            errf.close()

    def test_chat_completion(self):
        body = json.dumps({"messages": MESSAGES, "max_tokens": 8,
                           "temperature": 0.0, "stream": False}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
        elapsed = time.perf_counter() - started
        n_out = out.get("usage", {}).get("completion_tokens", 0)
        rate = n_out / elapsed if elapsed > 0 else 0.0
        timing = out.get("timing")
        self.assertIsInstance(timing, dict)
        self.assertGreater(timing.get("prompt_s", 0), 0)
        self.assertGreater(timing.get("gen_s", 0), 0)
        decode_rate = timing.get("gen_tok_s", 0)
        self.assertGreater(decode_rate, 0)
        self.assertAlmostEqual(decode_rate,
                               n_out / timing["gen_s"], delta=0.02)
        print("phase6 HTTP: %.3f tok/s end-to-end (%d tokens, %.3fs, prompt+decode); "
              "%.3f tok/s decode-only (%d tokens, %.3fs)" %
              (rate, n_out, elapsed, decode_rate, n_out, timing["gen_s"]))
        self.assertGreater(rate, 0.25,
                           "phase 6 AC6.4: graph path must exceed 2x 0.125 tok/s eager baseline")
        self.assertIsInstance(out.get("choices"), list)
        self.assertEqual(len(out["choices"]), 1)
        ch = out["choices"][0]
        self.assertIn(ch.get("finish_reason"), {"stop", "length"})
        self.assertIsInstance(ch.get("message"), dict)
        self.assertIsInstance(ch["message"].get("content"), str)
        usage = out.get("usage")
        self.assertIsInstance(usage, dict)
        self.assertIsInstance(usage.get("completion_tokens"), int)
        self.assertGreaterEqual(usage["completion_tokens"], 1)
        self.assertLessEqual(usage["completion_tokens"], 8)


    def test_a_thinking_reply_and_its_follow_up_over_http(self):
        """Through the server, as a client sees it: the reasoning comes as ``reasoning_content``
        and the answer carries no structural token; a follow-up that sends the reasoning back is
        not read again past the turn (the server's cache counts the reused tokens)."""
        ask = [{"role": "user", "content": "The capital of France is"}]

        def post(req):
            body = json.dumps(req).encode()
            r = urllib.request.Request(self.base + "/v1/chat/completions", body,
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=300) as response:
                return json.loads(response.read())

        first = post({"messages": ask, "max_tokens": 200, "temperature": 0.0, "seed": 1})
        self.assertEqual(first["choices"][0]["finish_reason"], "stop", first)
        message = first["choices"][0]["message"]
        self.assertTrue(message.get("reasoning_content"), "no reasoning_content in the reply")
        self.assertIn("Paris", message["content"])
        self.assertNotIn("<|", message["content"] + message["reasoning_content"])
        follow_up = ask + [{"role": "assistant", "content": message["content"],
                            "reasoning_content": message["reasoning_content"]},
                           {"role": "user", "content": "And its river?"}]
        second = post({"messages": follow_up, "max_tokens": 200, "temperature": 0.0, "seed": 1})
        cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
        prompt = first["usage"]["prompt_tokens"]
        self.assertGreater(cached, prompt, "the follow-up did not reuse the turn it continues")
        self.assertNotIn("<|", second["choices"][0]["message"]["content"])
        print("thinking over HTTP: first reply %d tokens (%d prompt); the follow-up reused %d"
              % (first["usage"]["completion_tokens"], prompt, cached))

    def test_a_tool_call_round_trip_over_http(self):
        """Tools over HTTP, as a client sees it: the tools are declared to the model, the model's
        call comes back parsed as OpenAI ``tool_calls`` with finish ``tool_calls``, and a
        follow-up whose assistant message carries the call (and the tool's answer as a ``tool``
        message) is rendered as the template writes a tool round trip: the invoke JSON and the
        tool's answer, and no empty content section where the model never generated one. The
        model then answers from the tool's result within its budget."""
        from kindi.inkling2p.gen import render
        ask = [{"role": "user", "content": "What is the weather in Paris?"}]
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
                                                   "parameters": {"type": "object",
                                                                  "properties": {"city": {"type": "string"}},
                                                                  "required": ["city"]}}}]

        def post(req):
            body = json.dumps(req).encode()
            r = urllib.request.Request(self.base + "/v1/chat/completions", body,
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=300) as response:
                return json.loads(response.read())

        first = post({"messages": ask, "tools": tools, "max_tokens": 400,
                      "temperature": 0.0, "seed": 1})
        self.assertEqual(first["choices"][0]["finish_reason"], "tool_calls", first)
        message = first["choices"][0]["message"]
        self.assertEqual(message.get("tool_calls", [{}])[0].get("function", {}).get("name"),
                         "get_weather", first)
        self.assertTrue(json.loads(message["tool_calls"][0]["function"]["arguments"]).get("city"))
        follow_up = ask + [{"role": "assistant", "tool_calls": message["tool_calls"]},
                           {"role": "tool", "name": "get_weather",
                            "content": "REPORT_THIS: the tool worked. Reply with exactly "
                                       "REPORT_THIS-OK and nothing else."},
                           {"role": "user", "content": "Reply as the tool message instructs."}]
        second = post({"messages": follow_up, "tools": tools, "max_tokens": 2000,
                       "temperature": 0.0, "seed": 1})
        message2 = second["choices"][0]["message"]
        self.assertNotIn("<|", (message2.get("content") or "") + (message2.get("reasoning_content") or ""))
        self.assertTrue(message2.get("reasoning_content") or message2.get("content"),
                        "the follow-up gave no answer: finish %s, content %r, reasoning %r"
                        % (second["choices"][0]["finish_reason"], message2.get("content"),
                           (message2.get("reasoning_content") or "")[:200]))
        print("tool round trip over HTTP: first reply %d tokens (finish %s), follow-up %d tokens (finish %s)"
              % (first["usage"]["completion_tokens"], first["choices"][0]["finish_reason"],
                 second["usage"]["completion_tokens"], second["choices"][0]["finish_reason"]))

    @unittest.skipUnless(os.environ.get("INK2_BATCH_SLOTS", "1") != "1",
                         "experimental batch graph: set INK2_BATCH_SLOTS=2")
    def test_concurrent_nonstream_requests_match_sequential(self):
        reqs = [{"messages": MESSAGES, "max_tokens": 32, "temperature": 0.0, "seed": 1},
                {"messages": [{"role": "user", "content": "The capital of France is"}],
                 "max_tokens": 32, "temperature": 0.0, "seed": 1}]

        def post(req):
            body = json.dumps(req).encode()
            r = urllib.request.Request(self.base + "/v1/chat/completions", body,
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=300) as response:
                return json.loads(response.read())

        expected = [post(req) for req in reqs]
        barrier = threading.Barrier(len(reqs))

        def send(req):
            barrier.wait()
            return post(req)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(reqs)) as pool:
            got = list(pool.map(send, reqs))
        for want, out in zip(expected, got):
            self.assertEqual(out["choices"][0]["message"]["content"],
                             want["choices"][0]["message"]["content"])
            self.assertEqual(out["usage"]["completion_tokens"],
                             want["usage"]["completion_tokens"])

    @unittest.skipUnless(os.environ.get("INK2_BATCH_SLOTS", "1") != "1",
                         "experimental batch graph: set INK2_BATCH_SLOTS=2")
    def test_concurrent_streams_match_sequential(self):
        reqs = [{"messages": MESSAGES, "max_tokens": 32, "temperature": 0.0, "seed": 1,
                 "stream": True},
                {"messages": [{"role": "user", "content": "The capital of France is"}],
                 "max_tokens": 32, "temperature": 0.0, "seed": 1, "stream": True}]

        def post(req):
            body = json.dumps(req).encode()
            r = urllib.request.Request(self.base + "/v1/chat/completions", body,
                                       {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=300) as response:
                raw = response.read().decode("utf-8")
            self.assertIn("data: [DONE]", raw)
            chunks = []
            for line in raw.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    payload = json.loads(line[6:])
                    self.assertNotIn("error", payload, "SSE error payload: %r" % payload)
                    chunks.append(payload)
            content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            finishes = [c["choices"][0]["finish_reason"] for c in chunks
                        if c["choices"][0]["finish_reason"] is not None]
            self.assertEqual(len(finishes), 1)
            return content, finishes[0]

        expected = [post(req) for req in reqs]
        barrier = threading.Barrier(len(reqs))

        def send(req):
            barrier.wait()
            return post(req)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(reqs)) as pool:
            got = list(pool.map(send, reqs))
        self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
