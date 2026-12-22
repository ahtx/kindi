# SPDX-License-Identifier: AGPL-3.0-only
"""The Arc decode engine behind the server and prompt cache.

``ArcStep`` is the measured OpenCL decode step (``kindi intel-step``): its GDN/conv
state and, under ``KINDI_INTEL_ATTN=1``, its K/V cache live on the device, its
state dicts are keyed by layer, and its default K11 path returns only a token.
``kindi.server`` and ``kindi.cache`` expect the CPU engine's contract instead:
ordered ``M``/``conv``/``Kc``/``Vc`` sequences, ``feed``/``step``/``reset``, and a
NumPy logits row for sampling and grammars.  This adapter is that boundary.

Two deliberate limits keep the cache honest:

* **Full logits.**  The server samples, applies penalties and compiles grammars,
  so K11 stays off here even when ``KINDI_INTEL_ARGMAX=1``.  The cost is the
  993 KiB logits read at the 27B vocabulary; it is what makes the path a server
  rather than a greedy probe.
* **f16 K/V with a host mirror.**  Saved openings and turns store ``Kc``/``Vc``
  only.  The q8_0/k8v4 caches keep separate scale arrays that those files do not
  carry, so the server refuses those instead of resuming from a state it cannot
  reproduce.  Device attention keeps the f16 cache on the card and fills the
  host mirror lazily at checkpoints/saves; a restore uploads it again.

The default 27B path keeps ``M`` and the conv state on the device
(``KINDI_INTEL_GATES=1``/``DELTA=1``).  ``kindi.cache`` checkpoints host arrays,
so this adapter reads the device state back when the cache asks for it and
uploads the host state after a restore, through the optional
``state_restored`` hook in ``kindi.cache``.
"""
import hashlib
import os
from typing import Any

import numpy as np

from .gate import pack_identity
from ...jsonio import load_json


def _device_index():
    """``KINDI_INTEL_DEVICES``: the one card this server path uses."""
    raw = os.environ.get("KINDI_INTEL_DEVICES", "").strip()
    if not raw:
        return 0
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 1:
        raise SystemExit("kindi: the Arc server path uses one device; KINDI_INTEL_DEVICES=%r names %d. "
                         "Multiple Arc cards are not supported yet; leave it unset or set one index."
                         % (raw, len(parts)))
    try:
        return int(parts[0])
    except ValueError:
        raise SystemExit("kindi: KINDI_INTEL_DEVICES must be a device index, not %r" % raw) from None


def _server_modes():
    """Refuse the Arc K/V modes saved openings/turns cannot represent."""
    kv = os.environ.get("KINDI_KV", "").strip().lower()
    if kv not in ("", "f16", "fp16"):
        raise SystemExit(
            "kindi: the Arc server path keeps f16 K/V only (KINDI_KV=%r); "
            "unset KINDI_KV or set it to f16." % kv)


def _server_resident():
    """The server defaults to the resident layer loop now that it keeps a host mirror."""
    raw = os.environ.get("KINDI_INTEL_SERVER_RESIDENT", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


class ArcEngine(object):
    """``ArcStep`` presented with the CPU engine's server/cache contract."""

    def __init__(self, pack, ctx=4096, log=print, step=None, device=None, device_name=None,
                 resident=None):
        self.pack = pack
        self.log = log or (lambda *a: None)
        self._closed = False
        self._restore_error = None
        self.step_impl: Any = None
        if step is None:
            _server_modes()
            # The server/cache path is wired and measured for the 2.5 27B and
            # Bonsai 2 2B and Bonsai 2.5 27B; other packs stay refused until a server run exists.
            # A same-shaped Bonsai 2 27B, or a 2B pack from a different source
            # quantization, is refused too: geometry alone is not the artifact
            # that was run (kindi.arc.a770.gate owns this decision).
            from .gate import server_refusal, server_supported

            man = load_json(os.path.join(pack, "kindi_pack.json"))
            if not server_supported(man):
                raise SystemExit(server_refusal(man))
            dev = _device_index() if device is None else int(device)
            name = device_name
            if name is None:
                name = os.environ.get("KINDI_INTEL_DEVICE_NAME") or None
            from .step import ArcStep

            use_resident = _server_resident() if resident is None else bool(resident)
            step = ArcStep(pack, ctx=ctx, device=dev, device_name=name, resident=use_resident)
        # The engine owns the step once passed (close() already closes it), including
        # the test seam. Refuse a resident/device-attention step through that one rule.
        self.step_impl = step
        self._resident = bool(getattr(step, "use_resident", False))
        self._device_attn = bool(getattr(step, "use_attn", False))
        self._has_kv_mirror = (hasattr(step, "read_kv_mirror")
                               and hasattr(step, "write_kv_mirror"))
        if (self._resident or self._device_attn) and not self._has_kv_mirror:
            self.close()
            raise SystemExit(
                "kindi: the Arc server path needs a resident/device-attention step that can "
                "write the host K/V mirror; use the default ArcStep.")
        if self._device_attn and not self._resident:
            self.close()
            raise SystemExit(
                "kindi: the Arc server cannot combine KINDI_INTEL_ATTN=1 with "
                "KINDI_INTEL_SERVER_RESIDENT=0; the resident loop is what keeps the host K/V "
                "mirror in step. Unset KINDI_INTEL_ATTN for the host-attention fallback, or "
                "unset KINDI_INTEL_SERVER_RESIDENT for the resident server path.")
        self._mirror = self._has_kv_mirror and (self._resident or self._device_attn)
        # Sampling, penalties and grammars need the row; K11's saved read is not
        # compatible with the server contract.
        step.use_argmax = False
        self.ctx = int(step.ctx)
        self.kv = str(step.kv)
        if self.kv != "f16":
            self.close()
            raise SystemExit("kindi: the Arc server path supports f16 K/V only (got %r)" % self.kv)
        self.man = step.manifest
        self.g5 = bool(str((self.man or {}).get("trit_pack")) == "5")
        # Split-K attention is the server default.  A prompt and a reply both run the
        # per-token decode step here, so the 8/16-head packs gain 1.13-2.09x on this
        # host (2026-12-11 A770 page).  An explicit KINDI_INTEL_ATTN_SPLIT (including
        # 0) wins; 24-head packs and fused steps keep the existing kernel.
        if (not os.environ.get("KINDI_INTEL_ATTN_SPLIT")
                and getattr(step, "use_resident", False)
                and not getattr(step, "use_attn_fused", False)
                and hasattr(step, "NH")
                and not getattr(step, "attn_split", 0)):
            from .step import _attn_split_auto
            auto_k = int(_attn_split_auto(step.NH))
            if auto_k:
                step.attn_split = auto_k
                rep = getattr(step, "report", None)
                if isinstance(rep, dict):
                    rep["attn_split"] = auto_k
                    rep["attn_split_auto"] = True
        # The token-axis path is opt-in until its measured prefill rate beats the decode
        # loop on this host: `KINDI_INTEL_PREFILL=1` makes cache.Runner use it.  The direct
        # `feed_batch` API is always available and chunks at the kernel's own row limit.
        self.batch_max = 1
        if os.environ.get("KINDI_INTEL_PREFILL", "") not in ("", "0"):
            self.batch_max = int(getattr(step, "pf_T", 1))

        try:
            self.vocab = load_json(os.path.join(pack, "vocab.json"))
        except BaseException:
            # ArcStep owns OpenCL buffers; a bad/missing vocabulary must not leak it.
            self.close()
            raise
        if len(self.vocab) != int(step.vocab):
            self.close()
            raise SystemExit("kindi: %s/vocab.json has %d entries, the pack's head has %d"
                             % (pack, len(self.vocab), int(step.vocab)))
        self.report = getattr(step, "report", {})
        dev_report = self.report.get("device") if isinstance(self.report, dict) else None
        self.device_name = dev_report.get("name") if isinstance(dev_report, dict) else None
        # The cache wants only the layers that own each state, in model order, as
        # the CPU engine presents them (not ArcStep's all-layer dicts).
        self._attn = list(step.attn_layers)
        self._attn_set = set(self._attn)
        self._gdn = [il for il in range(step.NL) if il not in self._attn_set]
        self.D, self.NL, self.W = int(step.D), int(step.NL), int(step.W)
        # Attributes the server and diagnostics read on every engine.
        self.hsl = None
        self.shortlist = 0
        self.threads = None
        self.tc = False
        self.chunk = None
        self.cards = None
        self.gpu = False
        self.ylog = np.zeros(int(step.vocab), dtype=np.float32)
        self.ylog_n = int(step.vocab)
        self.ylog_map = None
        self.logits = self.ylog
        self._host_dirty = False
        self._restoring = False
        self._kv_dirty = False
        self._kv_high = 0
        self.log("kindi-arc ready: %s, ctx %d, f16 K/V, %s attention, full logits for sampling"
                 % (self.device_name or "Arc", self.ctx,
                    "device" if self._device_attn else "host"))

    def _check_usable(self):
        if self._restore_error is not None:
            raise RuntimeError(
                "kindi: the Arc engine did not complete a state restore or prefill batch; "
                "reset it before decoding again"
            ) from self._restore_error

    # -- state views -----------------------------------------------------
    def _sync_recurrent(self):
        self._check_usable()
        """Bring the host ``M``/conv arrays up to date after device-path tokens.

        With KINDI_INTEL_GATES=1 the conv state lives in ``conv_state`` and, with
        DELTA=1, ``M`` lives in ``Mdev``; the host dicts are only the fallback for
        the host-gates path.  A checkpoint or a saved opening reads the same
        arrays as the CPU engine, so read the device state once per dirty span.
        """
        if not self._host_dirty:
            return
        step = self.step_impl
        if getattr(step, "use_gates", False):
            conv = step.dev.read(step.conv_state, step.NL * 3 * step.CC,
                                 "clEnqueueReadConvState")
            conv = np.asarray(conv, dtype=np.float32).reshape(step.NL, 3 * step.CC)
            for il in range(step.NL):
                np.copyto(step.conv[il], conv[il])
            if getattr(step, "use_delta", False):
                flat = step.dev.read(step.Mdev, step.NL * step.NV * step.HK * step.HK,
                                     "clEnqueueReadMState")
                m = np.asarray(flat, dtype=np.float32).reshape(step.NL, step.NV, step.HK, step.HK)
                for il in range(step.NL):
                    np.copyto(step.M[il], m[il])
        self._host_dirty = False

    def _sync_kv(self):
        """Bring the host K/V mirror up to date before a checkpoint/save.

        The resident path writes K/V only on the device.  Reading it per token
        would add a drain per layer; cache users ask for ``Kc``/``Vc`` only at
        checkpoints and saved openings, so the mirror is filled lazily there.
        """
        if not self._kv_dirty or not self._mirror:
            return
        step = self.step_impl
        step.read_kv_mirror(min(self._kv_high, self.ctx))
        self._kv_dirty = False

    @property
    def M(self):
        if not self._restoring:
            self._sync_recurrent()
        return [self.step_impl.M[il] for il in self._gdn]

    @property
    def conv(self):
        if not self._restoring:
            self._sync_recurrent()
        return [self.step_impl.conv[il] for il in self._gdn]

    @property
    def Kc(self):
        if not self._restoring:
            self._sync_kv()
        return [self.step_impl.Kc[il] for il in self._attn]

    @property
    def Vc(self):
        if not self._restoring:
            self._sync_kv()
        return [self.step_impl.Vc[il] for il in self._attn]

    # -- the CPU engine contract ----------------------------------------
    def feed(self, tok, pos):
        self._check_usable()
        self.step_impl.step(int(tok), int(pos), head=False)
        self._host_dirty = bool(getattr(self.step_impl, "use_gates", False))
        if self._mirror:
            self._kv_dirty = True
            self._kv_high = max(self._kv_high, int(pos) + 1)

    def feed_batch(self, toks, pos):
        """Feed a prompt chunk with token-axis prefill (finding 4) and keep the checkpoint state.

        The host ``M``/conv arrays and the K/V mirror are the batch path's state; sync them
        from the device first, then upload the advanced state once at the end.  `cache.Runner`
        splits chunks at its checkpoint boundary and at ``batch_max``, so a checkpoint is only
        taken between chunks, never in the middle of the layer-wise pass.  A chunk exception
        marks the engine unusable until reset, because the host mirrors may already be ahead
        of the device state.
        """
        self._check_usable()
        toks = [int(t) for t in toks]
        pos = int(pos)
        if not toks:
            return
        if pos < 0 or pos + len(toks) > self.ctx:
            raise ValueError("kindi: feed_batch [%d, %d) is outside the context (0..%d)"
                             % (pos, pos + len(toks), self.ctx - 1))
        step = self.step_impl
        # Split-K attention only changes the per-token decode kernel (`attn_split`);
        # the token-axis prefill below uses the host K/V mirror and never launches it.
        # The chunk syncs that host state before and after, so a split decode is safe
        # after a batch prefill (2026-12-11 A770 server run).
        supported = getattr(step, "prefill_supported", lambda: True)
        if not hasattr(step, "prefill_batch") or not supported():
            # Test doubles, older step implementations and unsupported cache modes keep
            # the exact per-token contract; the measured ArcStep takes the chunk path.
            for off, tok in enumerate(toks):
                self.feed(tok, pos + off)
            return
        self._sync_recurrent()
        self._sync_kv()
        end = pos
        limit = int(getattr(step, "pf_T", 1))
        try:
            for off in range(0, len(toks), limit):
                chunk = toks[off:off + limit]
                step.prefill_batch(chunk, pos + off)
                end = pos + off + len(chunk)
        except BaseException:
            # A chunk may have advanced the host mirrors before it failed.  Do not let the
            # next feed/step run against a device that still holds the pre-batch state.
            self.restore_failed()
            raise
        # The host state is authoritative after the chunk.  state_restored() writes conv/M
        # and the K/V prefix in one drained upload, then clears both dirty flags.
        self.state_restored(end)

    def step(self, tok, pos):
        self._check_usable()
        got, logits = self.step_impl.step(int(tok), int(pos), head=True)
        if logits is None:
            raise RuntimeError("kindi: the Arc step returned no logits; the server needs the full row "
                               "(KINDI_INTEL_ARGMAX is forced off by ArcEngine)")
        self.ylog = np.asarray(logits, dtype=np.float32)
        self.ylog_n = int(self.ylog.size)
        self.logits = self.ylog
        self._host_dirty = bool(getattr(self.step_impl, "use_gates", False))
        if self._mirror:
            self._kv_dirty = True
            self._kv_high = max(self._kv_high, int(pos) + 1)
        return int(got)

    def generate(self, ids, n):
        """Greedy continuation, the CPU/verify engine contract.

        The server drives ``feed``/``step`` itself; ``kindi verify`` and
        ``verify.gap_after`` call this method, which the Arc adapter did not
        expose before the 2B exactness gate.
        """
        ids = [int(t) for t in ids]
        n = int(n)
        if n <= 0:
            return []
        self.reset()
        for pos, tok in enumerate(ids[:-1]):
            self.feed(tok, pos)
        pos = len(ids) - 1
        out = [self.step(ids[-1], pos)]
        while len(out) < n:
            pos += 1
            out.append(self.step(out[-1], pos))
        return out

    def reset(self):
        if self.step_impl is not None:
            self.step_impl.reset()
        if self.ylog is not None:
            self.ylog.fill(0)
        self._host_dirty = False
        self._kv_dirty = False
        self._kv_high = 0
        self._restoring = False
        self._restore_error = None

    def begin_restore(self):
        """The cache is about to replace the host arrays: capture the device K/V first.

        The readback is deliberate.  ``state_restored(n)`` then uploads only the
        restored prefix and clamps the high-water mark, so a shorter branch does
        not leave rows from the previous conversation visible on the next sync.
        """
        if not self._restoring:
            self._sync_kv()
        self._restoring = True
        self._kv_dirty = False

    def restore_failed(self):
        """A cache copy or prefill batch could not finish; refuse decode until reset."""
        self._restoring = False
        self._host_dirty = True
        self._restore_error = RuntimeError("the Arc host-state transfer was interrupted")

    def state_restored(self, n=None):
        """Upload a restored host state (called by ``kindi.cache``).

        ``n`` is the restored prefix length.  It is passed to the K/V upload so
        only those rows are written, and it replaces the old high-water mark: a
        branch restored to a shorter prefix must not expose rows that still
        belong to the conversation that was active before the restore.
        """
        step = self.step_impl
        wrote = False
        try:
            if getattr(step, "use_gates", False):
                conv = np.concatenate([np.asarray(step.conv[il], dtype=np.float32).reshape(-1)
                                       for il in range(step.NL)])
                step.dev.write(step.conv_state, conv, "clEnqueueWriteConvState")
                wrote = True
                if getattr(step, "use_delta", False):
                    m = np.concatenate([np.asarray(step.M[il], dtype=np.float32).reshape(-1)
                                        for il in range(step.NL)])
                    step.dev.write(step.Mdev, m, "clEnqueueWriteMState")
                    wrote = True
            if self._mirror:
                high = min(self._kv_high, self.ctx) if n is None else max(0, min(int(n), self.ctx))
                if high:
                    step.write_kv_mirror(high)
                    wrote = True
            if wrote:
                # dev.write is non-blocking and borrows the host arrays; drain before
                # they go out of scope.
                step.finish()
        except BaseException as exc:
            # A partial upload would leave feed/step advancing the old device state
            # while M/conv expose the new host state. Refuse both until reset.
            self._restore_error = exc
            self._restoring = False
            raise
        if n is not None:
            self._kv_high = max(0, min(int(n), self.ctx))
        self._restore_error = None
        self._host_dirty = False
        self._kv_dirty = False
        self._restoring = False

    def cache_fingerprint(self):
        """The Arc arithmetic and pack identity a saved opening depends on.

        ``cache.engine_fingerprint`` hashes this description, so a saved state is
        reused only by the same kernels, modes and pack layout/source.
        """
        here = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for name in ("engine.py", "step.py", "layer.py", "gemv.py", "ternary.py", "cl.py"):
            path = os.path.join(here, name)
            try:
                with open(path, "rb") as f:
                    h.update(f.read())
            except OSError:
                h.update(name.encode())
        step = self.step_impl
        return "arc-%s gates=%d delta=%d attn=%d resident=%d kv=%s pack[%s]" % (
            h.hexdigest()[:12], int(getattr(step, "use_gates", False)),
            int(getattr(step, "use_delta", False)), int(getattr(step, "use_attn", False)),
            int(self._mirror), self.kv, pack_identity(self.man))

    def close(self):
        if self._closed:
            return
        self._closed = True
        step, self.step_impl = self.step_impl, None
        try:
            if step is not None:
                try:
                    step.close()
                except Exception:  # noqa: BLE001 - close is best-effort, as on the CPU engine
                    pass
        finally:
            # A saved-turn writer or another retained helper can keep this adapter alive.
            # Drop its host views and vocabulary too; a closed engine is never served again.
            self.vocab = None
            self.man = None
            self.ylog = None
            self.logits = None
            self._host_dirty = False
            self._kv_dirty = False
            self._restoring = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
