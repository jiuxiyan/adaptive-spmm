"""Negative acceptance tests of the R6 verifier on a completed smoke archive.

The campaign runs the same check on its own fresh smoke output. Outside a
campaign, point SPMM_R6_SMOKE at a smoke directory to run it from the suite.
"""
import os
import unittest
from pathlib import Path


class Acceptance(unittest.TestCase):
    def test_every_corruption_is_rejected(self):
        folder=os.environ.get('SPMM_R6_SMOKE')
        if not folder:
            self.skipTest('set SPMM_R6_SMOKE to a completed R6 smoke directory')
        from spmm import round6_verify as v
        self.assertEqual(len(v.CORRUPTIONS),20)
        self.assertEqual(sorted(v.acceptance(Path(folder))),sorted(name for name,_ in v.CORRUPTIONS))


if __name__=='__main__':
    unittest.main()
