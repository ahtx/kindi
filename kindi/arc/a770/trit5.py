# SPDX-License-Identifier: AGPL-3.0-only
"""The 5-trit-per-byte weight layout used by the Arc pack, shared by the converter and host probes.

A 128-weight phase is 24 bytes of five base-3 digits (columns 0..119) followed by two bytes of four
digits (columns 120..127): 26 code bytes where the 4-trit layout uses 32.  Each byte is
``t0 + 3*t1 + 9*t2 + 27*t3 (+ 81*t4)`` with balanced trits written as 0, 1, 2 (weight = (t-1)*d).
Bytes are stored slot-major, so slot ``s`` of row ``r`` of phase ``ph`` is at
``bc_off + (ph * 26 + s) * rows + r``.  One fp16 scale per (phase, row) follows the existing layout.
"""
import os

import numpy as np

BYTES_PER_PHASE = 26
FIVE_TRIT_BYTES = 24


def require_four(manifest, engine):
    """Refuse a 5-trit pack on an engine that decodes only the 4-trit layout."""
    trit_pack = int(manifest.get("trit_pack", 4))
    if trit_pack != 4:
        raise SystemExit("kindi: %s reads 4-trit packs only; this pack uses trit_pack=%r "
                         "(use KINDI_DEVICE=cpu or the Arc path)" % (engine, trit_pack))
    return trit_pack


def expected_codes_bytes(index_tensors, trit_pack):
    """The code bytes a pack's ternary geometry needs at `trit_pack` trits per byte.

    `check_pack` already compares the manifest's count with the actual file; this is the
    independent size the tensor shapes imply, so a stale count cannot let a reader slice a
    4-trit file with 5-trit offsets.
    """
    if trit_pack not in (4, 5):
        raise ValueError("trit_pack must be 4 or 5, got %r" % (trit_pack,))
    per_phase = BYTES_PER_PHASE if trit_pack == 5 else 32
    total = 0
    for name, entry in index_tensors.items():
        rows, cols = int(entry["rows"]), int(entry["ne0"])
        if rows <= 0 or cols <= 0 or cols % 128:
            raise ValueError("pack: %s has %d rows and ne0=%d; a ternary tensor needs a positive "
                             "row count and whole 128-weight phases" % (name, rows, cols))
        total += rows * (cols // 128) * per_phase
    return total


def _check_extents(items, total, what):
    """Offsets must be strictly increasing, non-overlapping and inside the recorded file."""
    items.sort()
    previous = 0
    for index, (off, size, name) in enumerate(items):
        if index == 0 and off != 0:
            raise ValueError("pack: the first %s extent starts at %d, not 0" % (what, off))
        if off < previous:
            raise ValueError("pack: %s's %s bytes start at %d, but the previous tensor ends at %d"
                             % (name, what, off, previous))
        previous = off + size
    if total is not None and previous > total:
        raise ValueError("pack: the index needs %d %s bytes, but kindi_pack.json records %d"
                         % (previous, what, total))


def _check_scale_order(items, total):
    """Scale offsets are even, contiguous and in code order; readers index dpm by dpm_off // 2."""
    items.sort()
    previous = 0
    for _bc_off, dpm_off, size, name in items:
        if dpm_off % 2:
            raise ValueError("pack: %s's dpm_off %d is not even" % (name, dpm_off))
        if dpm_off != previous:
            raise ValueError("pack: %s's dpm_off is %d, but the preceding tensors need %d; scale "
                             "offsets must be even, contiguous and in code order"
                             % (name, dpm_off, previous))
        previous = dpm_off + size
    if total is not None and previous > total:
        raise ValueError("pack: the index needs %d scale bytes, but kindi_pack.json records %d"
                         % (previous, total))


def _check_tensor_index(tensors, trit_pack, manifest):
    """Every tensor's code and scale extent must fit, in order, in the recorded files."""
    code_bytes = BYTES_PER_PHASE if trit_pack == 5 else 32
    codes, scales = [], []
    for name, entry in tensors.items():
        rows, cols = int(entry["rows"]), int(entry["ne0"])
        if "bc_off" not in entry or "dpm_off" not in entry:
            raise ValueError("pack: %s has no bc_off/dpm_off; the code index must carry both"
                             % name)
        phases = cols // 128
        codes.append((int(entry["bc_off"]), rows * phases * code_bytes, name))
        scales.append((int(entry["bc_off"]), int(entry["dpm_off"]), rows * phases * 2, name))
    needed = expected_codes_bytes(tensors, trit_pack)
    recorded = int(manifest.get("bcodes_bytes", needed))
    if needed != recorded:
        raise ValueError("kindi_pack.json records %d code bytes, but the index's %d tensors "
                         "need %d at %d trits/byte"
                         % (recorded, len(tensors), needed, trit_pack))
    _check_extents(codes, int(manifest.get("bcodes_bytes") or 0) or None, "code")
    _check_scale_order(scales, int(manifest.get("dpm_bytes") or 0) or None)


def check_pack(manifest, index, pack_dir=None):
    """Return the pack's trit width after checking the manifest against its code index and files.

    A 5-trit manifest with 4-trit offsets is the dangerous mixed case: both layouts have plausible
    offsets and only the phase stride differs, so every reader that opens only one index must come
    through here.  ``pack_dir`` also pins the byte files to the manifest's recorded sizes.
    """
    trit_pack = int(manifest.get("trit_pack", 4))
    if trit_pack not in (4, 5):
        raise ValueError("pack manifest has trit_pack=%r; expected 4 or 5" % (trit_pack,))
    if "trit_pack" in index and int(index["trit_pack"]) != trit_pack:
        raise ValueError("kindi_pack.json says trit_pack=%d but bcodes_index.json says %r"
                         % (trit_pack, index.get("trit_pack")))
    if pack_dir is not None:
        for name, key in (("bcodes.bin", "bcodes_bytes"), ("dpm.bin", "dpm_bytes")):
            if key not in manifest:
                continue
            actual = os.path.getsize(os.path.join(pack_dir, name))
            expected = int(manifest[key])
            if actual != expected:
                raise ValueError("%s is %d bytes, but kindi_pack.json records %d"
                                 % (name, actual, expected))
    tensors = index.get("tensors")
    if isinstance(tensors, dict) and tensors:
        _check_tensor_index(tensors, trit_pack, manifest)
    return trit_pack
POW5 = np.array([1, 3, 9, 27, 81], dtype=np.int32)
POW4 = np.array([1, 3, 9, 27], dtype=np.int32)


def phase_bytes5(tr):
    """(nb, N) trits -> (nb, N/128*26) bytes; 24 five-trit bytes then 2 four-trit bytes per phase."""
    tr = np.asarray(tr)
    if tr.ndim != 2 or tr.shape[1] % 128:
        raise ValueError("5-trit packing needs whole 128-weight phases, got shape %r"
                         % (tuple(tr.shape),))
    rows, cols = tr.shape
    groups = cols // 128
    g = tr.reshape(rows, groups, 128).astype(np.int32)
    five = g[:, :, :120].reshape(rows, groups, FIVE_TRIT_BYTES, 5)
    b5 = (five[..., 0] + 3 * five[..., 1] + 9 * five[..., 2]
          + 27 * five[..., 3] + 81 * five[..., 4])
    tail = g[:, :, 120:].reshape(rows, groups, 2, 4)
    b4 = tail[..., 0] + 3 * tail[..., 1] + 9 * tail[..., 2] + 27 * tail[..., 3]
    return np.concatenate((b5, b4), axis=2).astype(np.uint8).reshape(rows, groups * BYTES_PER_PHASE)


def to_four(codes, rows, cols):
    """Re-encode a 5-trit code blob as the 4-trit `[C/4][R]` bytes the CPU engine loads.

    The CPU's pair-code kernels have their own 4-trit layout.  Decoding the 5-trit phases here keeps
    those kernels unchanged and preserves the exact weights; it does not change the pack on disk.
    One phase is decoded at a time: the vectorised all-phase form would hold several GB of int32
    temporaries for a 27B tensor (the largest is 248,320 rows x 5,120 columns).
    """
    phases = cols // 128
    raw = np.asarray(codes, dtype=np.uint8).reshape(phases, BYTES_PER_PHASE, rows)
    out = np.empty((phases * 32, rows), dtype=np.uint8)
    for ph in range(phases):
        five = raw[ph, :FIVE_TRIT_BYTES].astype(np.int32)      # (24, rows)
        tail = raw[ph, FIVE_TRIT_BYTES:].astype(np.int32)      # (2, rows)
        five = np.transpose((five[..., None] // POW5) % 3, axes=(0, 2, 1)).reshape(120, rows)
        tail = np.transpose((tail[..., None] // POW4) % 3, axes=(0, 2, 1)).reshape(8, rows)
        g = np.vstack((five, tail)).reshape(32, 4, rows)
        out[ph * 32:(ph + 1) * 32] = (g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2]
                                      + 27 * g[:, 3]).astype(np.uint8)
    return out


def row5(bcodes, dpm16, entry, row):
    """One row of a 5-trit tensor, decoded in the same order and layout as the Arc GEMV."""
    cols = int(entry.get("ne0", entry.get("cols")))
    rows = int(entry["rows"])
    bcodes = np.asarray(bcodes).reshape(-1)
    dpm16 = np.asarray(dpm16).reshape(-1)
    out = np.empty(cols, dtype=np.float32)
    code = int(entry["bc_off"])
    dpm = int(entry["dpm_off"]) // 2
    slots5 = np.arange(FIVE_TRIT_BYTES) * rows
    tail_slots = np.arange(2) * rows
    for ph in range(cols // 128):
        base = code + ph * BYTES_PER_PHASE * rows + row
        byte = np.asarray(bcodes[base + slots5], dtype=np.int32)
        trits = ((byte[:, None] // POW5[None, :]) % 3) - 1
        tail = np.asarray(bcodes[base + FIVE_TRIT_BYTES * rows + tail_slots], dtype=np.int32)
        tail = ((tail[:, None] // POW4[None, :]) % 3) - 1
        scale = float(dpm16[dpm + ph * rows + row])
        out[(ph << 7):((ph + 1) << 7)] = np.concatenate((trits.reshape(-1),
                                                          tail.reshape(-1))) * scale
    return out


def partials5(codes, dpm, x, rows, cols, parts):
    """Host model of the Arc 5-trit GEMV: one float32 partial per (part, row).

    The accumulation order matches ``pack_gemv5``: each 5-trit byte's five terms are added as one
    left-to-right group, the two 4-trit tail bytes follow, and the phase is scaled once.
    """
    phases = cols // 128
    raw = np.asarray(codes, dtype=np.uint8).reshape(phases, BYTES_PER_PHASE, rows)
    scales = np.asarray(dpm, dtype=np.float16).astype(np.float32)
    if scales.ndim == 1:
        scales = scales.reshape(phases, rows)
    xv = np.asarray(x, dtype=np.float32).reshape(phases, 128)
    out = np.zeros((parts, rows), dtype=np.float32)
    for ph in range(phases):
        b = raw[ph].astype(np.int32)                              # (26, rows)
        dot = np.zeros(rows, dtype=np.float32)
        for s in range(FIVE_TRIT_BYTES):
            d = xv[ph, 5 * s:5 * s + 5]
            terms = [((b[s] // p) % 3 - 1).astype(np.float32) * d[j]
                     for j, p in enumerate(POW5)]
            val = ((((terms[0] + terms[1]) + terms[2]) + terms[3]) + terms[4]).astype(np.float32)
            dot = (dot + val).astype(np.float32)
        for s in range(2):
            d = xv[ph, 120 + 4 * s:124 + 4 * s]
            terms = [((b[FIVE_TRIT_BYTES + s] // p) % 3 - 1).astype(np.float32) * d[j]
                     for j, p in enumerate(POW4)]
            val = (((terms[0] + terms[1]) + terms[2]) + terms[3]).astype(np.float32)
            dot = (dot + val).astype(np.float32)
        part = ph % parts
        out[part] = (out[part] + (dot * scales[ph, :])).astype(np.float32)
    return out
