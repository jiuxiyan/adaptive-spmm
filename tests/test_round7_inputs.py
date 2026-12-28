"""No downloads and no large allocations."""
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from spmm import round7_inputs as r7


class Public7(unittest.TestCase):
    def test_offline_inventory_and_budget(self):
        with patch.object(r7.subprocess, "run", side_effect=AssertionError):
            plan = list(r7.plan())
        self.assertEqual(len(plan), 10)
        rows = json.loads(r7.MANIFEST.read_text(encoding="utf8"))
        self.assertEqual(tuple(row["matrix"] for row in rows), r7.NAMES)
        for row in rows:
            name = row["matrix"]
            spec = r7.SOURCES[name]
            self.assertEqual((row["rows"], row["cols"], row["nnz"]),
                             (spec.order, spec.order, spec.nonzeros))
            self.assertEqual(row["url"], r7.url(name))
            self.assertEqual(len(bytes.fromhex(row["source_sha256"])), 32)
            self.assertEqual(len(bytes.fromhex(row["sha256"])), 32)
            widths = [p for p in plan if p["matrix"] == name]
            self.assertEqual([p["k"] for p in widths if p["scope"] == "public7"], [4, 16, 32, 64])
            self.assertEqual(widths[-1]["scope"], "stress")
            self.assertGreater(widths[-1]["gpu_model_bytes"], 8 * 1024**3)
            for p in widths:
                self.assertEqual(p["gpu_core_bytes"], p["csr_bytes"] + 16*spec.order*p["k"])
                self.assertGreaterEqual(p["gpu_model_bytes"], p["gpu_core_bytes"])
        self.assertTrue(set(r7.NAMES).isdisjoint(p["matrix"] for p in r7.plan(extra=True)))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def archive(self, content, member="tiny/tiny.mtx", regular=True):
        path = self.root / "tiny.tar.gz"
        with tarfile.open(path, "w:gz") as f:
            entry = tarfile.TarInfo(member)
            if not regular:
                entry.type = tarfile.SYMTYPE
                entry.linkname = "other"
            entry.size = len(content)
            f.addfile(entry, BytesIO(content))
        return path

    def test_explicit_zero_source_lock_and_cache(self):
        spec = r7.Spec("Demo", 1, 3, 2, 1, "real")
        path = self.archive(b"%%MatrixMarket matrix coordinate real general\n"
                            b"3 3 3\n1 2 -2\n3 1 0\n1 1 1\n")
        lock = self.root / "public7.json"
        with patch.multiple(r7, SOURCES={"tiny": spec}, NAMES=("tiny",),
                            CACHE=self.root, MANIFEST=lock), patch.object(
                                r7.subprocess, "run", side_effect=AssertionError):
            record, = r7.pin()
            self.assertEqual(record["fp32_underflow"], 0)
            with self.assertRaises(FileExistsError):
                r7.pin()
            (name, a), = r7.inputs()
            self.assertEqual(name, "tiny")
            self.assertTrue(a.has_canonical_format)
            self.assertEqual((a.data.dtype, a.indptr.dtype, a.indices.dtype),
                             (np.float32, np.int32, np.int32))
            np.testing.assert_array_equal(a.toarray(), [[1, -2, 0], [0, 0, 0], [0, 0, 0]])
            record["sha256"] = "0"*64
            lock.write_text(json.dumps([record]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "CSR mismatch"):
                list(r7.inputs())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "archive SHA-256"):
                list(r7.inputs())
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                list(r7.inputs())

    def test_keep_direction_and_reject_malformed_members(self):
        text = b"%%MatrixMarket matrix coordinate pattern general\n3 3 2\n1 2\n3 1\n"
        with patch.dict(r7.SOURCES, tiny=r7.Spec("Demo", 1, 3, 2, 0, "pattern")):
            a, lost = r7._read_matrix("tiny", self.archive(text))
            self.assertEqual(lost, 0)
            np.testing.assert_array_equal(a.toarray(), [[0, 1, 0], [0, 0, 0], [1, 0, 0]])
            for path, regular in [("../tiny.mtx", True), ("tiny/tiny.mtx", False)]:
                with self.assertRaises(ValueError):
                    r7._read_matrix("tiny", self.archive(text, path, regular))
            for bad in (text.replace(b"3 3 2", b"4 4 2"), text.replace(b"3 1", b"1 2")):
                with self.assertRaises(ValueError):
                    r7._read_matrix("tiny", self.archive(bad))

    def test_underflow_count(self):
        text = b"%%MatrixMarket matrix coordinate real general\n3 3 2\n1 2 1e-55\n3 1 -1\n"
        with patch.dict(r7.SOURCES, tiny=r7.Spec("Demo", 1, 3, 2, 0, "real")):
            a, lost = r7._read_matrix("tiny", self.archive(text))
            self.assertEqual((a.nnz, lost), (1, 1))


if __name__ == "__main__":
    unittest.main()
