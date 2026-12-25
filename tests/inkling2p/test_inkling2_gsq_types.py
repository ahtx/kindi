"""GSQ-RCO GGUF types: CUDA dequantizers vs the numpy dequantizers (ggml.ref_dequant)
on real tensors of the Q2_K_XL file; and the numpy dequantizers vs the same weights in the
Q4_K_XL file (independent plausibility check of the grids/sign tables)."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from kindi.inkling2p import ggml as G

NEW = os.environ.get("INK2_TEST_GSQ", "")
OLD = os.environ.get("INK2_TEST_Q4XL", "")
HAVE = os.path.exists(NEW) and os.path.exists(OLD)
GPU = os.environ.get("INK2_GPU_TESTS") == "1"
NBLK = 2048


def _first_tensor_per_type(g):
    seen = {}
    for name, ne, ty, off in g.tensors:
        if ty in G.TYPES and ty not in seen:
            seen[ty] = (name, ne, off)
    return seen


def _sample(g, mm, name, ne, off, ty, skip_blocks):
    n = int(np.prod(ne))
    qk, bb = G.TYPES[ty][1:]
    nb = min(NBLK, n // qk - skip_blocks)
    st = g.data_start + off + skip_blocks * bb
    return mm[st:st + nb * bb], nb * qk


@unittest.skipUnless(HAVE and GPU, "needs both GGUFs and INK2_GPU_TESTS=1")
class TestGsqDequantGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.gguf import GGUF
        from kindi.inkling2p.loader import Loader
        cls.cp, cls.g = cp, GGUF(NEW)
        cls.L = Loader(cls.g)
        cls.seen = _first_tensor_per_type(cls.g)

    def test_all_types_present(self):
        self.assertEqual(set(self.seen), set(G.TYPES))

    def test_kernel_matches_reference_on_real_tensors(self):
        for ty, (name, ne, off) in sorted(self.seen.items()):
            for skip in (0, 20000 if int(np.prod(ne)) // G.TYPES[ty][1] > 40000 else 0):
                raw, n = _sample(self.g, self.L.mm, name, ne, off, ty, skip)
                ref = G.ref_dequant(ty, raw, n)
                got = G.gpu_dequant(ty, raw, n, self.cp).get()
                self.assertTrue(np.array_equal(ref, got), "%s %s skip %d: max diff %g" % (
                    G.TYPES[ty][0], name, skip, np.abs(ref - got).max()))
                self.assertGreater(np.abs(ref).max(), 0)

    def test_mutated_table_is_detected(self):
        """red proof: a wrong grid entry / a wrong sign-mask bit in the kernel's tables must fail."""
        cp = self.cp
        base = {k: v.copy() for k, v in G.tables().items()}
        muts = {"iq2xxs_grid": 16, "iq2xs_grid": 17, "iq2s_grid": 22, "iq3xxs_grid": 18, "iq1s_grid": 19,
                "kvalues_iq4nl": 20, "ksigns_iq2xs": 16, "kmask_iq2xs": 22}
        for key, ty in muts.items():
            m = {k: v.copy() for k, v in base.items()}
            if key.startswith("k"):
                m[key] = (m[key] ^ 1) if key == "kvalues_iq4nl" else np.roll(m[key], 1)
            else:
                m[key] = (m[key] ^ np.array(0x0101, m[key].dtype)).astype(m[key].dtype)
            name, ne, off = self.seen[ty]
            raw, n = _sample(self.g, self.L.mm, name, ne, off, ty, 0)
            ref = G.ref_dequant(ty, raw, n)
            got = G.gpu_dequant(ty, raw, n, cp, tab_override={k: cp.asarray(v) for k, v in m.items()}).get()
            self.assertFalse(np.array_equal(ref, got), "mutation of %s not detected" % key)


@unittest.skipUnless(HAVE, "needs both GGUFs")
class TestGsqReferenceVsQ4File(unittest.TestCase):
    """numpy ports vs the SAME weights stored in the Q4_K_XL file (NVFP4/Q8_0): correlation floors."""
    FLOOR = {8: .999, 12: .99, 13: .99, 14: .99, 23: .99, 16: .90, 17: .92, 18: .95, 19: .83,
             20: .99, 22: .94, 29: .85, 42: .90}

    def test_correlation(self):
        from kindi.gguf import GGUF
        from kindi.inkling2p.loader import Loader, dequant_nvfp4
        g, ga = GGUF(NEW), GGUF(OLD)
        L, La = Loader(g), Loader(ga)
        for ty, (name, ne, off) in sorted(_first_tensor_per_type(g).items()):
            n = int(np.prod(ne)); qk, bb = G.TYPES[ty][1:]
            if "exps" in name:
                per, e = n // 128, 5
                take = min(per, 2304 * 8 if "gate_up" in name else 1152 * 8)
                st = g.data_start + off + e * (per // qk * bb)
                r = G.ref_dequant(ty, L.mm[st:st + take // qk * bb], take)
                rawa, _, tya, na = La.raw(name)
                if tya == 40:
                    bs = na // 128 // 64 * 36
                    o = dequant_nvfp4(rawa[e * bs:(e + 1) * bs], na // 128,
                                      La.dequant(name.replace("weight", "scale")).flatten()[e])[:take]
                else:
                    o = La.dequant(name).reshape(128, -1)[e][:take]
            else:
                raw, take = _sample(g, L.mm, name, ne, off, ty, 0)
                r = G.ref_dequant(ty, raw, take)
                o = La.dequant(name).reshape(-1)[:take]
            c = np.corrcoef(r, o)[0, 1]
            self.assertGreater(c, self.FLOOR[ty], "%s %s corr %.4f" % (G.TYPES[ty][0], name, c))


class Tables(unittest.TestCase):
    def test_grid_tables_load_from_the_package_data_dir(self):
        from kindi.inkling2p import ggml
        t = ggml.tables()
        self.assertEqual({k: t[k].shape for k in ("iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq1s_grid", "ksigns_iq2xs", "kvalues_iq4nl")},
                         {"iq2xxs_grid": (256,), "iq2xs_grid": (512,), "iq2s_grid": (1024,), "iq3xxs_grid": (256,), "iq1s_grid": (2048,),
                          "ksigns_iq2xs": (128,), "kvalues_iq4nl": (16,)})


    def test_tables_match_the_codebooks_already_in_the_tree(self):
        """ggml_tables.py (generated) vs the C headers kindi already ships for the overlapping codebooks"""
        import re
        here = os.path.join(os.path.dirname(__file__), "..", "..", "kindi")
        t = G.tables()

        def header(fn, name, dt):
            txt = open(os.path.join(here, fn)).read()
            body = re.search(name + r"\[\d+\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
            return np.array([int(v.rstrip("uUlL"), 0) for v in re.findall(r"0x[0-9a-fA-F]+[uUlL]*|\d+", body)], dt)

        for ours, fn, theirs, dt in (("kmask_iq2xs", "inkling2_iq2_tables.h", "ik_kmask_iq2xs", np.uint8),
                                     ("ksigns_iq2xs", "inkling2_iq2_tables.h", "ik_ksigns_iq2xs", np.uint8),
                                     ("iq2xxs_grid", "inkling2_iq2_tables.h", "ik_iq2xxs_grid", np.uint64),
                                     ("iq2xs_grid", "inkling2_iq2_tables.h", "ik_iq2xs_grid", np.uint64),
                                     ("iq3xxs_grid", "nbq_grids.h", "nbq_iq3xxs_grid", np.uint32),
                                     ("iq2s_grid", "nbq_grids.h", "nbq_iq2s_grid", np.uint64)):
            self.assertTrue(np.array_equal(t[ours], header(fn, theirs, dt)), ours)

    def test_tables_have_the_ggml_dtypes_and_a_known_checksum_of_the_small_ones(self):
        t = G.tables()
        self.assertEqual({k: str(v.dtype) for k, v in t.items()},
                         {"kmask_iq2xs": "uint8", "ksigns_iq2xs": "uint8", "iq2xxs_grid": "uint64", "iq2xs_grid": "uint64",
                          "iq2s_grid": "uint64", "iq3xxs_grid": "uint32", "kvalues_iq4nl": "int8", "iq1s_grid": "uint64"})
        self.assertEqual(t["kvalues_iq4nl"].tolist(), [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])


if __name__ == "__main__":
    unittest.main()
