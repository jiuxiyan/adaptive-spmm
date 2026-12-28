"""No network or GPU needed for the RTX 3080 R1 protocol checks."""
import csv
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from scripts import rtx3080_r1 as r


class TestRTX3080(unittest.TestCase):
    def test_scopes(self):
        p = r.plan()
        self.assertEqual(p['branch'], 'rtx3080')
        self.assertEqual(p['status'], 'planned_only')
        self.assertEqual(p['calibration_primary'], 720)
        self.assertEqual(p['operator']['evaluation']['primary'], 705 + 90 + 24)
        self.assertEqual(p['stress']['primary'], 0)
        self.assertEqual(p['stress']['widths'], (128,))
        self.assertEqual(p['solver_counts'], dict(formal=3456, diagnostic=1152, ablation=864))
        self.assertEqual(set(p['pilot']['names']), set(r.design.inventory("fit7")))
        self.assertNotIn("packed_cusparse", p["global_pool"])

    def test_hardware(self):
        r.check_device("NVIDIA GeForce RTX 3080", "86", 68, 10240 << 20)
        r.check_device("RTX 3080", "8.6", 68, 10235 << 20)
        for name, cc, sm, mib in (("RTX 4060 Laptop GPU", "89", 24, 8192),
                                  ("RTX 3080 Ti", "86", 68, 10240),
                                  ("RTX 3080", "86", 70, 12288),
                                  ("RTX 3080", "86", 68, 12288),
                                  ("RTX 3080", "89", 68, 10240)):
            with self.assertRaises(RuntimeError):
                r.check_device(name, cc, sm, mib << 20)

    def test_git(self):
        for branch in ('rtx4060', 'main', ''):
            with patch.object(r.subprocess, 'check_output', return_value=branch):
                with self.assertRaises(RuntimeError):
                    r.revision()
        with patch.object(r.subprocess, 'check_output', return_value='rtx3080'):
            with patch.object(r.pilot, 'revision', return_value={'dirty': True}):
                with self.assertRaises(RuntimeError):
                    r.revision()

    def test_development_lock(self):
        with r.LOCK.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertTrue(set(r.design.identities().values()).isdisjoint(x["sha256"] for x in rows))
        it = r.dev_inputs()
        for kind, *_ in r.DEV:
            name, a = next(it)
            other, b = next(it)
            self.assertEqual((name, other), tuple(f'dev3080_{kind}_{i}' for i in (0, 1)))
            np.testing.assert_array_equal(a.indptr, b.indptr)
            np.testing.assert_array_equal(a.data, b.data)
            self.assertFalse(np.array_equal(a.indices, b.indices))
        self.assertEqual(list(it), [])

    def test_cache_offline(self):
        with tempfile.TemporaryDirectory() as d:
            public = Path(d)
            before = r.cache_report(public)
            self.assertEqual(len(before["files"]), 24)
            self.assertLessEqual(before['ready'], 2)
            self.assertEqual(list(public.iterdir()), [])
            (public / before['files'][0]['file']).write_bytes(b'wrong')
            self.assertEqual(r.cache_report(public)['files'][0]['status'], "mismatch")
            self.assertEqual(r.file_hash(public / before['files'][0]['file']),
                             hashlib.sha256(b'wrong').hexdigest())

    def test_smoke_math_fixture(self):
        # Exercise the reference only. This stub is never a CUDA result.
        class Fixture:
            def prepare(self, a, k, method):
                return lambda x: a @ x
            def sync(self):
                pass
            def array(self, x):
                return x
            host = array
        self.assertEqual(len(r.smoke(Fixture())), 12)
