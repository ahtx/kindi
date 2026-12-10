"""P1-2: compare the CPU oracle's layer-0/pos-0 KV row with the GPU's.

The oracle now saves the pre-write row and the stored row when
KINDI_REF_KV_DUMP=<prefix> is set (kindi/deepseek4_ref.py, layer 0, pos 0).
The GPU dumps come from `hip_moe/dsv4_gpu_device.py --kv-dump PREFIX --kv-layer 0`
under KINDI_KV_F16=0/1; row 0 is position 0.

Checks:
  1 oracle f32 src vs its stored row   - the f32 write must be a copy
  2 oracle f16 src vs its stored row   - is the f16 write real rounding, or a
                                         no-op because the row is already f16?
  3 oracle f32 src vs GPU f32 row      - are the two implementations writing the
                                         same row at all (same weights/prompt)?
  4 cast(oracle f32) vs GPU f16 row    - do both stores round the same source?

Run:
  python tools/oracle_kv_row.py --oracle32 PREFIX0 --oracle16 PREFIX1 \
      --gpu32 kv0.l0.npy --gpu16 kv1.l0.npy
"""
import argparse
import numpy as np


def load(p):
    return np.load(p).reshape(-1).astype(np.float64)


def bits(a, dt):
    a = np.ascontiguousarray(np.asarray(a).astype(dt))
    return a.view(np.uint16) if dt == np.float16 else a.view(np.uint32)


def exact(a, b, dt=np.float16):
    return int(np.count_nonzero(bits(a, dt) == bits(b, dt))), int(np.asarray(a).size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle32", required=True, help="prefix with .src.npy/.stored.npy from KINDI_REF_KV_F16=0")
    ap.add_argument("--oracle16", required=True, help="prefix from KINDI_REF_KV_F16=1")
    ap.add_argument("--gpu32", required=True, help="GPU kv dump, KINDI_KV_F16=0 (row 0)")
    ap.add_argument("--gpu16", required=True, help="GPU kv dump, KINDI_KV_F16=1 (row 0)")
    a = ap.parse_args()

    o32 = load(a.oracle32 + ".src.npy")
    o32s = load(a.oracle32 + ".stored.npy")
    o16 = load(a.oracle16 + ".src.npy")
    o16s = load(a.oracle16 + ".stored.npy")
    g32 = load(a.gpu32)[:512]
    g16 = load(a.gpu16)[:512]

    print("oracle f32: src == stored        %s" % (np.array_equal(o32, o32s)))
    print("oracle f16: src == stored        %s" % (np.array_equal(o16, o16s)))
    n, t = exact(o16, o16s, np.float16)
    print("oracle f16: stored == cast(src)  %d/%d bits" % (n, t))
    n, t = exact(o32, o16, np.float16)
    print("oracle f32 src == f16 src        %d/%d f16 bits" % (n, t))
    n, t = exact(o32, g32, np.float32)
    print("oracle f32 row == GPU f32 row    %d/%d f32 bits" % (n, t))
    n, t = exact(o32, g16, np.float16)
    print("cast(oracle f32) == GPU f16 row  %d/%d f16 bits" % (n, t))
    n, t = exact(o16, g16, np.float16)
    print("oracle f16 stored == GPU f16 row %d/%d f16 bits" % (n, t))
    print("max|oracle f32 - GPU f32| %.3e   max|oracle f16 - GPU f16| %.3e"
          % (np.abs(o32 - g32).max(), np.abs(o16 - g16).max()))


if __name__ == "__main__":
    main()
