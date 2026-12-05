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
* **f16 K/V and host attention.**  Saved openings and turns store ``Kc``/``Vc``
  only.  The q8_0/k8v4 caches keep separate scale arrays that those files do not
  carry, and the device-attention path never writes the host K/V rows.  Both are
  still available to ``kindi intel-step``/``intel-run``; the server refuses them
  instead of resuming from a state it cannot reproduce.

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

from .jsonio import load_json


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
    """Refuse the Arc modes saved openings/turns cannot represent."""
    attn = os.environ.get("KINDI_INTEL_ATTN", "0").strip().lower()
    if attn not in ("", "0"):
        raise SystemExit(
            "kindi: the Arc server path needs host attention for its saved openings and turns; "
            "unset KINDI_INTEL_ATTN (the device-attention path keeps K/V only on the card). "
            "`kindi intel-step --attn` still measures it.")
    kv = os.environ.get("KINDI_KV", "").strip().lower()
    if kv not in ("", "f16", "fp16"):
        raise SystemExit(
            "kindi: the Arc server path keeps f16 K/V; saved openings and turns do not store "
            "the q8_0/k8v4 scale rows (KINDI_KV=%r). Unset KINDI_KV or set it to f16. "
            "`kindi intel-step` still runs the quantized caches." % kv)


class ArcEngine(object):
    """``ArcStep`` presented with the CPU engine's server/cache contract."""

    def __init__(self, pack, ctx=4096, log=print, step=None, device=None, device_name=None):
        self.pack = pack
        self.log = log or (lambda *a: None)
        self._closed = False
        self._restore_error = None
        self.step_impl: Any = None
        if step is None:
            _server_modes()
            # The server/cache path is wired and measured for the 2.5 27B; the
            # smaller packs remain `intel-step` probes until a server run exists.
            # A same-shaped Bonsai 2 27B is refused too: geometry alone is not
            # the artifact that was run (kindi.intel_gate owns this decision).
            from .intel_gate import server_refusal, server_supported

            man = load_json(os.path.join(pack, "kindi_pack.json"))
            if not server_supported(man):
                raise SystemExit(server_refusal(man))
            dev = _device_index() if device is None else int(device)
            name = device_name
            if name is None:
                name = os.environ.get("KINDI_INTEL_DEVICE_NAME") or None
            from .intel_step import ArcStep

            step = ArcStep(pack, ctx=ctx, device=dev, device_name=name)
        # Sampling, penalties and grammars need the row; K11's saved read is not
        # compatible with the server contract.
        step.use_argmax = False
        self.step_impl = step
        self.ctx = int(step.ctx)
        self.kv = str(step.kv)
        if self.kv != "f16":
            self.close()
            raise SystemExit("kindi: the Arc server path supports f16 K/V only (got %r); "
                             "use `kindi intel-step` for the quantized cache modes" % self.kv)
        self.man = step.manifest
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
        self.log("kindi-arc ready: %s, ctx %d, f16 K/V, host attention, full logits for sampling"
                 % (self.device_name or "Arc", self.ctx))

    def _check_usable(self):
        if self._restore_error is not None:
            raise RuntimeError(
                "kindi: the Arc engine did not complete a cache restore; reset it before decoding again"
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
        return [self.step_impl.Kc[il] for il in self._attn]

    @property
    def Vc(self):
        return [self.step_impl.Vc[il] for il in self._attn]

    # -- the CPU engine contract ----------------------------------------
    def feed(self, tok, pos):
        self._check_usable()
        self.step_impl.step(int(tok), int(pos), head=False)
        self._host_dirty = bool(getattr(self.step_impl, "use_gates", False))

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
        return int(got)

    def reset(self):
        self.step_impl.reset()
        self.ylog.fill(0)
        self._host_dirty = False
        self._restoring = False
        self._restore_error = None

    def begin_restore(self):
        """The cache is about to replace the host arrays; skip the device readback."""
        self._restoring = True

    def restore_failed(self):
        """The cache could not finish its copy; refuse decode until the engine is reset."""
        self._restoring = False
        self._host_dirty = True
        self._restore_error = RuntimeError("the Arc host-state copy was interrupted")

    def state_restored(self):
        """Upload a restored host state (called by ``kindi.cache``)."""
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
        self._restore_error = None
        self._host_dirty = False
        self._restoring = False

    def cache_fingerprint(self):
        """The Arc arithmetic a saved opening depends on, for ``engine_fingerprint``."""
        here = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for name in ("intel_engine.py", "intel_step.py", "intel_layer.py", "intel_pack.py", "intel_ternary.py",
                     "intel_cl.py"):
            path = os.path.join(here, name)
            try:
                with open(path, "rb") as f:
                    h.update(f.read())
            except OSError:
                h.update(name.encode())
        step = self.step_impl
        return "arc-%s gates=%d delta=%d attn=%d kv=%s" % (
            h.hexdigest()[:12], int(getattr(step, "use_gates", False)),
            int(getattr(step, "use_delta", False)), int(getattr(step, "use_attn", False)), self.kv)

    def close(self):
        if self._closed:
            return
        self._closed = True
        step, self.step_impl = self.step_impl, None
        if step is not None:
            try:
                step.close()
            except Exception:  # noqa: BLE001 - close is best-effort, as on the CPU engine
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
