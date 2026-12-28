import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import round7_pilot as pilot
from spmm import round6_report as report, round7_score as score, round7_design as d
from spmm import round7_synthetic as synth
from spmm.stats import read


class TestDesign(unittest.TestCase):
    def test_grid(self):
        plan = d.plan()
        self.assertEqual(len(d.identities()), 103)
        self.assertEqual(len(plan["calibration_units"]), 39)
        self.assertEqual(len(plan["test_units"]), 48)
        self.assertEqual(len(set(d.SCHEDULES)), 15)
        self.assertEqual(len(d.FIXED), 17)
        self.assertNotIn("packed_cusparse", d.FIXED)
        self.assertEqual(plan["totals"]["evaluation"],
                         dict(matrices=55, raw=478062, events=8470, primary=819))
        self.assertEqual(plan["totals"]["calibration"]["raw"], 214272)
        self.assertEqual(plan["separate_stress"]["primary"], 0)
        self.assertEqual(plan["separate_stress"]["raw"], 2538)
        for spec in plan["phases"]:
            self.assertEqual(len(spec["methods"]), len(set(spec["methods"])))
            for k, policy in product(spec["widths"], spec["adaptive"]):
                self.assertTrue(set(d.candidates(k, policy)) <= set(spec["methods"]))
        self.assertNotIn("packed_cusparse", d.candidates(128, "v7_no_library"))
        self.assertNotIn("bucket7", d.candidates(128, "reuse_only_v7"))
        self.assertEqual(set(pilot.NAMES), set(d.inventory("fit7")))
        self.assertEqual(pilot.plan()["timings"], 1488)

    def test_synthetic(self):
        ids = d.identities()
        a, b = (synth.build(x) for x in synth.FIT[4:6])
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(a.data, b.data)
        self.assertFalse(np.array_equal(a.indices, b.indices))
        for spec in synth.FIT[:4]:
            row = synth.describe(spec, synth.build(spec))
            self.assertEqual(ids[spec.name], row["sha256"])
            self.assertTrue(row["tail"] and spec.rows < 65536)

    def test_metadata(self):
        units = {"a": 0, "b": 1, "c": 2}
        cells = {}
        for name, k, n in product(units, score.WIDTHS, d.COUNTS):
            cost = dict.fromkeys(d.candidates(k), 5.)
            cost["compact"] = 2.
            cost["packed_cusparse"] = 1.
            if k >= 64:
                cost["bucket7"] = .1
            if k == 1 or n == 16:
                cost["tile"] = .0001
            cells[name, k, n] = (4096, cost)
        plan = score.fit(cells, units)
        self.assertEqual(plan["selected"], "compact")
        self.assertEqual(plan["calibration_cells"], 45)
        table = score.Metadata(json.loads(json.dumps(plan)))
        for m in ("scale_only_v7", "reuse_only_v7", "scale_reuse_v7"):
            self.assertEqual(table.entry({"rows": 500000}, 128, 32, m), "packed_cusparse")
        self.assertEqual(table.entry({"rows": 2}, 128, 1, "width_v7"), "bucket7")
        self.assertEqual(table.entry({"rows": 2}, 128, 16, "scale_budget_v7"), "tile")
        self.assertEqual(table.entry({"rows": 500000}, 128, 16, "scale_v7"), "bucket7")
        cells.popitem()
        with self.assertRaises(ValueError):
            score.fit(cells, units)
        with TemporaryDirectory() as folder:
            (Path(folder)/"public7_stress_raw.csv").touch()
            with self.assertRaisesRegex(ValueError, "already started"):
                score.freeze(Path(folder))
            (Path(folder)/"test_base_raw.csv").touch()
            with self.assertRaisesRegex(ValueError, "already started"):
                score.freeze(Path(folder))

    def test_tail_visibility(self):
        folder = synth.ROOT/"benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251"
        meta = {r["matrix"]: r for p in d.REGRESSION
                for r in read(folder/(p+"_base_matrices.csv"))}
        rows = read(folder/"selection.csv")
        data = report.tail_visibility(meta, rows, "adaptive_v6")
        main = next(r for r in data if r["scope"] == "primary")
        self.assertEqual([main[k] for k in ("cells", "tail_cells", "tp", "fn", "unread_tail", "fp")],
                         [705, 180, 48, 3, 129, 2])
        for r in rows:
            r["final"] = r["default"]
        self.assertEqual(report.tail_visibility(meta, rows, "adaptive_v6"), data)

    def test_repeat_mismatch(self):
        methods = ("adaptive_v7", "v7_repeat")
        spec = dict(methods=methods, adaptive=methods, widths=[64], counts=[8], raw=18)
        rows = [dict(matrix="a", k=64, N=8, trial=t, method=m, chosen="bucket7",
                     prepare_ms=1., call_ms=1., total_ms=9., rel=0., component=0.)
                for m, t in product(methods, range(9))]
        def validate():
            return list(score.old.block_rows(rows, spec, {"a"}, design=d))
        self.assertEqual(len(validate()), 1)
        for row in rows[9:]:
            row["chosen"] = "wide7"
        with self.assertRaisesRegex(ValueError, "repeat"):
            validate()
