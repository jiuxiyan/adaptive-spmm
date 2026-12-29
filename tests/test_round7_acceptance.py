"""Negative acceptance tests of the R7 verifier on a completed smoke archive.

The campaign runs the same check on its own fresh smoke output and repeats
the stress-block corruptions on the formal archive. Outside a campaign,
point SPMM_R7_SMOKE at a smoke directory to run it from the suite.
"""
import os
import unittest
from pathlib import Path


class Acceptance(unittest.TestCase):
    def test_every_corruption_is_rejected(self):
        folder=os.environ.get('SPMM_R7_SMOKE')
        if not folder:
            self.skipTest('set SPMM_R7_SMOKE to a completed R7 smoke directory')
        from spmm import round7_verify as v
        self.assertEqual(len(v.CORRUPTIONS),27)
        self.assertEqual(sorted(n for n,_ in v.CORRUPTIONS),sorted(set(n for n,_ in v.CORRUPTIONS)))
        outcome=v.acceptance(Path(folder))
        self.assertEqual(outcome['accepted'],[])
        self.assertEqual(sorted(outcome['rejected']+outcome['not_applicable']),
                         sorted([n for n,_ in v.CORRUPTIONS]+list(v.EXPORT_CLASSES)))
        # What the smoke cannot contain is repeated on the formal archive.
        self.assertTrue(set(outcome['not_applicable'])<=set(v.FORMAL_ONLY))


if __name__=='__main__':
    unittest.main()
