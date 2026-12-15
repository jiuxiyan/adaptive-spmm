"""Holdout invariants. All tests run without the network or a GPU."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from spmm import holdout as h
from spmm.datasets import PUBLIC


class Holdout(unittest.TestCase):
    def test_names_order_and_lazy_public_loading(self):
        expected = ("stencil19", "cube8", "rect_mixed", "bcsstk18", "bcsstk16", "lastfm_asia")
        self.assertEqual(h.NAMES, expected)
        self.assertTrue(set(expected).isdisjoint(PUBLIC + ["upwind", "coupled4", "zipf"]))
        with patch.dict(h._SYNTHETIC, {key: lambda: None for key in expected[:3]}), \
                patch.object(h, "_public", return_value=None) as loader:
            stream = h.holdout()
            self.assertEqual([next(stream)[0] for _ in range(3)], list(expected[:3]))
            loader.assert_not_called()
            self.assertEqual(next(stream)[0], expected[3])
            loader.assert_called_once_with(expected[3])
            self.assertEqual([key for key, _ in stream], list(expected[4:]))

    def test_offline_cases(self):
        specs = {
            "stencil19": ((99029, 99029), 1817797, 7, 19),
            "cube8": ((32768, 32768), 2555904, 78, 78),
            "rect_mixed": ((64007, 32768), 1649960, 0, 1024),
        }
        seen = []
        with patch.object(h, "_public", side_effect=AssertionError("offline use")):
            for name, a in h.holdout(public=False):
                seen.append(name)
                with self.subTest(name=name):
                    self.assertTrue(sparse.isspmatrix_csr(a) and a.has_canonical_format)
                    self.assertEqual(a.dtype, np.float32)
                    self.assertEqual(a.indptr.dtype, np.int32)
                    self.assertEqual(a.indices.dtype, np.int32)
                    self.assertTrue(np.isfinite(a.data).all() and (a.data != 0).all())
                    lengths = np.diff(a.indptr)
                    self.assertEqual((a.shape, a.nnz, lengths.min(), lengths.max()), specs[name])
                    slots = np.maximum.reduceat(lengths, np.arange(0, len(lengths), 32)).sum() * 32
                    self.assertLess(8 * slots, 192 * 1024**2)  # SELL32 values and columns
                    if name == "stencil19":
                        self.assertEqual(a[48, 49], 0)  # no wrapping across x boundaries
                        self.assertEqual(a[0, 49 + 1], -1)
                        self.assertEqual(a[0, 49 * 47 + 49 + 1], 0)
                    if name == "rect_mixed":
                        self.assertEqual(set(lengths), {0, 12, 44, 1024})
                del a
        self.assertEqual(seen, list(specs))

    def test_public_download_validation_cache_and_structure(self):
        graph = b"node_1,node_2\n0,1\n1,2\n"
        matrix = b"%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n1 1 2\n2 1 -3\n"
        for key, data, order, nnz in (("lastfm_asia", graph, 3, 4), ("bcsstk18", matrix, 2, 3)):
            url = h.SOURCES[key][0]
            fixture = (url, sha256(data).hexdigest(), order, nnz)
            with self.subTest(name=key), TemporaryDirectory() as tmp, \
                    patch.object(h, "ROOT", Path(tmp)), patch.dict(h.SOURCES, {key: fixture}), \
                    patch.object(h, "urlopen", return_value=BytesIO(data)) as fetch:
                a = h._public(key)
                self.assertEqual((a != a.T).nnz, 0)
                self.assertEqual((a != h._public(key)).nnz, 0)
                self.assertEqual(a[0, 1], 1 if key == "lastfm_asia" else -3)
                fetch.assert_called_once_with(url, timeout=60)
                with patch.dict(h.SOURCES, {key: (url, fixture[1], order, nnz + 1)}):
                    with self.assertRaisesRegex(ValueError, "unexpected shape"):
                        h._public(key)
                (Path(tmp) / url.rsplit("/", 1)[1]).write_bytes(data + b"!")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    h._public(key)

    def test_bad_download_not_cached(self):
        with TemporaryDirectory() as tmp, patch.object(h, "ROOT", Path(tmp)), \
                patch.object(h, "urlopen", return_value=BytesIO(b"incomplete")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                h._public("bcsstk16")
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
