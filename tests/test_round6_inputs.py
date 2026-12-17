"""R6 input controls and separation. No benchmark timing or GPU required."""
import unittest
from unittest.mock import patch

import numpy as np

from spmm import round6_inputs as data


class Round6Inputs(unittest.TestCase):
    def test_partition(self):
        pinned = data._reference()
        self.assertEqual(len(pinned), 16)
        data._check_partition(pinned)
        for changed in (dict(pinned[0], matrix="alias"), dict(pinned[0], sha256="a"*64)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                data._check_partition(pinned+[changed])
        for specs, units in ((data.FIT, data.FIT_UNITS), (data.HOLD, data.HOLD_UNITS)):
            self.assertEqual(list(map(len, units)), [4, 2, 2])
            self.assertEqual(tuple(s.name for s in specs), sum(units, ()))
            self.assertEqual(len(set(s.seed for s in specs)), len(units))
            by_name = {s.name: s for s in specs}
            for group in units:
                self.assertEqual(len({by_name[name].unit for name in group}), 1)

    def test_bad_calibration_requests(self):
        for names in ([], ["unknown"], [data.HOLD[0].name], [data.FIT[0].name]*2):
            with self.assertRaisesRegex(ValueError, "invalid names"):
                next(data.calibration(names))

    def test_fingerprint_and_labels_are_pinned(self):
        name = data.FIT[-1].name
        got, a = next(data.calibration([name]))
        self.assertEqual((got, a.shape), (name, (49152, 65536)))
        for bad in (dict(sha256="0"*64), dict(unit="alias")):
            rows = [dict(r, **bad) if r["matrix"] == name else r for r in data._reference()]
            with patch.object(data, "_reference", return_value=rows):
                with self.assertRaisesRegex(ValueError, "differs"):
                    next(data.calibration([name]))

    def test_overlap_by_group_with_partial_last_group(self):
        for cohort in (data.FIT, data.HOLD):
            values = None
            for spec in cohort[:4]:
                a = data._build(spec._replace(rows=39, cols=1024))
                self.assertTrue(a.has_canonical_format)
                self.assertEqual(a.data.dtype, np.float32)
                self.assertEqual(a.indices.dtype, np.int32)
                self.assertEqual(a.indptr.dtype, np.int32)
                if values is None:
                    values = a.data
                np.testing.assert_array_equal(values, a.data)
                for start in range(0, a.shape[0], 4):
                    rows = a.indices.reshape(-1, spec.degree)[start:start+4]
                    self.assertEqual(np.unique(rows).size,
                                     len(rows)*spec.degree-(len(rows)-1)*spec.shared)
                if spec.layout == "local":
                    self.assertLess(np.diff(a.indices.reshape(-1, spec.degree)).max(), 5)
                else:
                    self.assertGreater(np.diff(a.indices.reshape(-1, spec.degree)).max(), 5)

    def test_hubs_pair_control(self):
        for cohort, longest in ((data.FIT, 4096), (data.HOLD, 12288)):
            a, b = [data._build(s._replace(rows=8195, cols=65536)) for s in cohort[4:6]]
            np.testing.assert_array_equal(a.indptr, b.indptr)
            np.testing.assert_array_equal(a.data, b.data)
            self.assertFalse(np.array_equal(a.indices, b.indices))
            self.assertEqual(np.diff(a.indptr).max(), longest)
            self.assertEqual(np.diff(a.indptr).min(), 0)
            for start in range(0, 8195, 4):
                cols = a.indices[a.indptr[start]:a.indptr[min(start+4, 8195)]]
                self.assertEqual(np.unique(cols).size, cols.size)

    def test_block_2d_alignment(self):
        for s in data.FIT[-2:]+data.HOLD[-2:]:
            a = data._build(s._replace(rows=17, cols=1024))
            ids = a.indices.reshape(-1, s.degree)
            np.testing.assert_array_equal(ids, ids[np.arange(len(ids))//4*4])
            blocks = ids.reshape(-1, 4)
            np.testing.assert_array_equal(blocks, blocks[:, :1]+np.arange(4))
            self.assertTrue(np.all(blocks[:, 0] % 4 == 0))
