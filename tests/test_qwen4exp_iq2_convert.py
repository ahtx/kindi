"""kindi convert's kernel check (kindi.fingerprint.kernel_check / check_convert) accepts the IQ2_XXS, IQ2_XS and IQ1_M
routed experts of the GSQ-RCO file, and still refuses a type the engine has no kernel for."""
import os
import unittest

from kindi import fingerprint as F

GGUF = os.environ.get("KINDI_TEST_IQ_GGUF", "")      # the first shard of Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS


class Iq2Convert(unittest.TestCase):
    def test_kernel_check_by_type(self):
        for ty in (16, 17, 29):
            fp = {"nextn": 0, "layers": 40, "_tensors": {"blk.3.ffn_gate_exps.weight": ([2048, 512, 256], ty)}}
            k = F.kernel_check(fp, "qwen")
            self.assertEqual(k["card"], [], "type %d" % ty)          # (the CPU-only engine: test_qwen4exp_iq2_cpu_only.py)
        fp = {"nextn": 0, "layers": 40, "_tensors": {"blk.3.ffn_gate_exps.weight": ([2048, 512, 256], 19)}}      # IQ1_S: no kernel
        k = F.kernel_check(fp, "qwen")
        self.assertEqual([m[0] for m in k["card"]], ["IQ1_S"])

    @unittest.skipUnless(os.path.exists(GGUF), "set KINDI_TEST_IQ_GGUF")
    def test_convert_check_passes_the_real_file(self):
        fam = F.check_convert(GGUF, log=lambda *a: None)
        self.assertIsNotNone(fam)


if __name__ == "__main__":
    unittest.main()
