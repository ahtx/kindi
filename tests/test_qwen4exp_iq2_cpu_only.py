"""The CPU-only Flash-Next engine (kindi/fn_cpu.py, fncpu.c) has no kernels for IQ2_XXS, IQ2_XS and IQ1_M: it says so at once
(its repack loop never ended on them), and `kindi plan` does not list the CPU for such a file."""
import subprocess
import sys
import unittest

from kindi import fingerprint
from kindi import qwen4exp_quant as Q

NEW = {16: "IQ2_XXS", 17: "IQ2_XS", 29: "IQ1_M"}


class CpuOnly(unittest.TestCase):
    def test_a_tensor_of_these_types_is_refused_by_name(self):
        for ty, name in NEW.items():
            code = ("import numpy as np\nfrom kindi import fn_cpu as F\nF.pool([0])\n"
                    "F.Tensor(%d, np.zeros(%d, np.uint8), 32, 256)\n" % (ty, 32 * Q.nbytes(ty, 256)))
            r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no CPU-only kernels for %s" % name, r.stderr)

    def test_the_plan_lists_them_for_the_card_only(self):
        for ty in NEW:
            fp = {"_tensors": {"blk.0.ffn_up_exps.weight": ([256, 32, 4], ty)}, "nextn": 0, "layers": 1}
            k = fingerprint.kernel_check(fp, "qwen")
            self.assertEqual(k["card"], [])
            self.assertEqual(len(k["cpu"]), 1)


if __name__ == "__main__":
    unittest.main()
