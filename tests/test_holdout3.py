"""Tests for the independent round 3 matrices. No network or GPU needed."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from spmm import holdout3 as h
from spmm.experiment import digest
from spmm.holdout import NAMES as PREVIOUS
from spmm.round2 import ORIGINAL


class Round3Inputs(unittest.TestCase):
    def test_synthetic_inputs_and_independence(self):
        self.assertEqual(h.NAMES, ('interp6', 'fanout8192', 'af23560', 'email-enron'))
        self.assertTrue(set(h.NAMES).isdisjoint(ORIGINAL + PREVIOUS))
        self.assertEqual(set(h.DIGESTS), set(h.NAMES))
        with patch.object(h, 'urlopen', side_effect=AssertionError('offline only')):
            matrices = dict(h.holdout(public=False))
        self.assertEqual(tuple(matrices), h.NAMES[:2])
        for name, a in matrices.items():
            self.assertTrue(sparse.isspmatrix_csr(a) and a.has_canonical_format)
            self.assertEqual((a.dtype, a.indices.dtype, a.indptr.dtype),
                             (np.float32, np.int32, np.int32))
            self.assertEqual(digest(a), h.DIGESTS[name])
            lengths = np.diff(a.indptr)
            slots = np.maximum.reduceat(lengths, np.arange(0, len(lengths), 32)).sum() * 32
            self.assertLess(slots * 8, 192 * 1024**2)
        a = matrices['interp6']
        self.assertEqual((a.shape, a.nnz), ((131072, 65536), 786432))
        self.assertTrue(np.all(np.diff(a.indptr) == 6))
        self.assertTrue(np.all(a.sum(axis=1) == 1))
        self.assertEqual((a[0, 255], a[0, 256], a[256, 256], a[-1, 0]),
                         (3/16, 2/16, 6/16, 3/16))
        a = matrices['fanout8192']
        self.assertEqual((a.shape, a.nnz), ((65536, 65536), 1185024))
        sizes, counts = np.unique(np.diff(a.indptr), return_counts=True)
        self.assertEqual(dict(zip(sizes, counts)), {0: 4096, 8: 58016, 32: 2048, 128: 1024,
                                                    512: 256, 2048: 64, 8192: 32})

    def test_public_decoding_and_validation(self):
        graph = b'0 1\n1 0\n1 2\n2 1\n'
        matrix = b'%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 2\n1 2 0\n2 1 -3\n'
        for key, data, order, nnz in (('email-enron', graph, 3, 4), ('af23560', matrix, 2, 2)):
            url = h.SOURCES[key][0]
            spec = (url, sha256(data).hexdigest(), order, nnz)
            with self.subTest(key=key), TemporaryDirectory() as tmp, \
                    patch.object(h, 'ROOT', Path(tmp)), patch.dict(h.SOURCES, {key: spec}), \
                    patch.object(h, 'urlopen', return_value=BytesIO(data)) as fetch:
                a = h._public(key)
                self.assertEqual((a[0, 1], a[1, 0]), (1, 1) if key == 'email-enron' else (0, -3))
                self.assertEqual((a != h._public(key)).nnz, 0)
                fetch.assert_called_once_with(url, timeout=120)
                with patch.dict(h.SOURCES, {key: (url, spec[1], order, nnz + 1)}):
                    with self.assertRaisesRegex(ValueError, 'unexpected shape'):
                        h._public(key)
                (Path(tmp) / url.rsplit('/', 1)[1]).write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    h._public(key)

    def test_bad_download_never_cached(self):
        with TemporaryDirectory() as tmp, patch.object(h, 'ROOT', Path(tmp)), \
                patch.object(h, 'urlopen', return_value=BytesIO(b'truncated')):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                h._public('af23560')
            self.assertFalse(list(Path(tmp).iterdir()))


if __name__ == '__main__':
    unittest.main()
