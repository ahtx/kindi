"""Fix the K160 GGUF's wrong metadata expert_count (256 -> the tensor's 160).

The file's expert tensors are [.., .., 160] and ffn_gate_inp is [4096,160], but
deepseek4.expert_count says 256. llama.cpp (and any strict loader) rejects the model
with "expected 4096,256, got 4096,160". This patches the uint32 in place (same size,
no data shift), after saving the whole metadata prefix (data_start bytes) so the
change is reversible.

    python tools/fix_dsv4_expert_count.py            # patch
    python tools/fix_dsv4_expert_count.py --restore  # restore the prefix
"""
import argparse
import os
import struct
import sys


def parse_kv_offset(path, key=b"deepseek4.expert_count"):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise SystemExit("not a GGUF")
        ver = struct.unpack("<I", f.read(4))[0]
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        def val(ty):
            if ty == 4: return struct.unpack("<I", f.read(4))[0]
            if ty == 5: return struct.unpack("<i", f.read(4))[0]
            if ty == 6: return struct.unpack("<f", f.read(4))[0]
            if ty == 7: return f.read(1)[0]
            if ty == 8: return rstr()
            if ty == 0: return f.read(1)[0]
            if ty == 1: return struct.unpack("<b", f.read(1))[0]
            if ty == 2: return struct.unpack("<H", f.read(2))[0]
            if ty == 3: return struct.unpack("<h", f.read(2))[0]
            if ty == 10: return struct.unpack("<Q", f.read(8))[0]
            if ty == 11: return struct.unpack("<q", f.read(8))[0]
            if ty == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(ty)

        def arr():
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if et == 8:
                for _ in range(n): rstr()
            else:
                f.seek(n * sz[et], 1)

        off = None
        for _ in range(nkv):
            k = rstr()
            ty = struct.unpack("<I", f.read(4))[0]
            vpos = f.tell()
            if k == key:
                off = vpos
                cur = struct.unpack("<I", f.read(4))[0]
            elif ty == 9:
                arr()
            else:
                val(ty)
        start = f.tell()
        exp = None
        for _ in range(nt):
            nm = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ty = struct.unpack("<I", f.read(4))[0]
            toff = struct.unpack("<Q", f.read(8))[0]
            if nm == b"blk.0.ffn_gate_exps.weight":
                exp = int(ne[2])
        data_start = f.tell()
    if off is None or exp is None:
        raise SystemExit("key or expert tensor missing")
    return off, cur, exp, data_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--backup", default=os.path.join(os.environ.get("TEMP", "."), "dsv4_meta.bin"))
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    off, cur, exp, data_start = parse_kv_offset(a.model)
    print("value offset %d: %d, tensors say %d, data_start %d" % (off, cur, exp, data_start))
    if a.restore:
        with open(a.backup, "rb") as b:
            pref = b.read()
        with open(a.model, "r+b") as f:
            f.seek(0); f.write(pref)
        print("restored %d bytes from %s" % (len(pref), a.backup))
        return
    with open(a.model, "rb") as f:
        prefix = f.read(data_start)
    with open(a.backup, "wb") as b:
        b.write(prefix)
    print("metadata prefix backed up to %s (%d bytes)" % (a.backup, len(prefix)))
    with open(a.model, "r+b") as f:
        f.seek(off)
        f.write(struct.pack("<I", exp))
    off2, cur2, exp2, _ = parse_kv_offset(a.model)
    print("patched: offset %d now %d (tensor says %d)" % (off2, cur2, exp2))


if __name__ == "__main__":
    main()
