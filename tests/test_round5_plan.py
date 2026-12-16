"""Prospective checks. No CUDA timings, downloads, or use of test performance."""
import unittest
from unittest.mock import patch

import numpy as np

from spmm import round5_inputs as data
from spmm import round5_design as design
from spmm.dispatch_v4 import POOL


class Inputs(unittest.TestCase):
    def test_no_heldout_or_duplicate_calibration(self):
        for names in ((data.HOLD[0].name,), (data.SOLVE.name,), (), ('upwind',),
                      (data.FIT[0].name,)*2):
            with self.assertRaises(ValueError):
                next(data.calibration(names))
        inventory = data._reference()
        self.assertEqual(len(inventory), 19)
        data._check_partition(inventory)
        with self.assertRaises(ValueError):
            data._check_partition(inventory+[dict(inventory[0], matrix='alias')])

    def test_lock_rejects_changed_bytes(self):
        row = data._reference()[0]
        with patch.object(data, "_reference", return_value=[dict(row,sha256="0"*64)]):
            with self.assertRaisesRegex(ValueError,"differs"):
                next(data.calibration([row["matrix"]]))

    def test_local_and_scatter_control(self):
        a,b = [data._build(s._replace(rows=128,cols=512)) for s in data.FIT[:2]]
        self.assertTrue(a.has_canonical_format and b.has_canonical_format)
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(np.sort(a.data.reshape(-1,7),axis=1),
                                      np.sort(b.data.reshape(-1,7),axis=1))
        self.assertFalse(np.array_equal(a.indices,b.indices))

    def test_stencil_corners(self):
        a = data._build(next(s for s in data.HOLD if s.kind=="stencil"))
        self.assertEqual(a.shape,(1001**2,)*2)
        self.assertEqual(a.nnz,5*1001**2-4*1001)
        np.testing.assert_array_equal(a[0].indices, [0,1,1001])
        np.testing.assert_array_equal(a[1000].indices, [999,1000,2001])
        np.testing.assert_array_equal(a[-1].indices, [a.shape[0]-1002,a.shape[0]-2,a.shape[0]-1])

    def test_solver_input(self):
        name,a = data.solver()
        self.assertEqual(name,design.SYSTEMS[-1])
        np.testing.assert_array_equal(a.diagonal(),np.ones(a.shape[0]))
        self.assertTrue(np.all(abs(a).sum(axis=1)==1.5))
        self.assertEqual(np.diff(a.indptr).max(),2049)


class Plan(unittest.TestCase):
    def test_parity(self):
        self.assertEqual(design.V4, POOL)
        for phase in (*design.CAL,*design.TEST):
            for block in design.WIDTHS:
                r = design.phase_spec(phase,block)
                self.assertEqual(len(set(r["methods"])),len(r["methods"]))
                fixed = set(r["methods"])-set(r["adaptive"])
                for k in r["widths"]:
                    self.assertEqual(design.candidates(k), design.candidates(k,"width_v5"))
                    self.assertEqual(design.candidates(k), design.candidates(k,"budget_v5"))
                    self.assertEqual("union4" in fixed, k>=64)
                    for policy in design.SCHEDULES:
                        self.assertTrue(set(design.candidates(k,policy))<=fixed)
        with self.assertRaises(ValueError):
            design.candidates(8)
        with self.assertRaises(ValueError):
            design.phase_spec("fit_hold","wide")

    def test_grid_counts(self):
        # 14/18 candidates per block since the sorted_* paths were added
        # (protocol.md section 8.2); the original plan had 12/15.
        for phases, expected in ((design.CAL,(79488,2944)),(design.TEST,(209790,4662))):
            specs=[design.phase_spec(phase,b) for phase in phases for b in design.WIDTHS]
            self.assertEqual(tuple(sum(s[x] for s in specs) for x in ("raw","events")),expected)
        plan = design.plan()
        self.assertEqual((plan["solver_raw"],plan["solver_diagnostics"]),(2592,864))
        self.assertEqual(plan["status"],"planned_only")
