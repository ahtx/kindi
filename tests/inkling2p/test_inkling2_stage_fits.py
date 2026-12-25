"""Prefill staging copies every host-resident expert of a visit into the decode slot region: with a region too small for one
visit (a small INK2_SLOT_MB) it must be off, not write past the arena. No card needed: the arena is a stub."""
import types
import unittest
from unittest import mock

import numpy as np

from kindi.inkling2p import engine as E


def owner():
    return next(c for c in vars(E).values() if isinstance(c, type) and "_stage_ready" in vars(c))


class StageFits(unittest.TestCase):
    PER = 1024                                             # bytes of a gate/up or down half; 100 of 128 experts on the host

    def _engine(self, region):
        tbl = np.full((1, 128), -1, np.int64)
        tbl[0, :28] = 0
        xp = types.SimpleNamespace(asnumpy=np.asarray, cuda=types.SimpleNamespace(Stream=lambda **k: object()))
        e = types.SimpleNamespace(
            xp=xp, nat={0: {"per_g": self.PER, "per_d": self.PER}}, slot_on=True, host_registered=True,
            nat_classes=[{"bg": 4096}], off_tbl_gu0=tbl, off_tbl_dn0=tbl,
            arena_nat=types.SimpleNamespace(size=4096 + region + 256))
        cls = owner()
        e._stage_geometry = lambda: cls._stage_geometry(e)
        with mock.patch.dict("os.environ", {"INK2_PREFILL_STAGE": "1", "INK2_STAGE_AHEAD": "1"}):
            return cls._stage_ready(e), (e._stage_geometry() if hasattr(e, "_stage_base") else None)

    def test_a_region_smaller_than_one_visit_turns_staging_off(self):
        self.assertFalse(self._engine(200 * self.PER - 256)[0])

    def test_one_visit_fits_with_one_buffer_and_two_with_two(self):
        self.assertEqual(self._engine(200 * self.PER), (True, (200 * self.PER, 1)))
        self.assertEqual(self._engine(400 * self.PER), (True, (200 * self.PER, 2)))


if __name__ == "__main__":
    unittest.main()
