"""R4 large inputs. All unit tests run without network access or a GPU."""
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from spmm import large_inputs as large
from spmm.experiment import digest
from spmm.round3 import TEST_NAMES


class LargeInputs(unittest.TestCase):
    def test_distinct_inputs(self):
        self.assertEqual(len(large.NAMES), 7)
        self.assertEqual(len(large.SOURCES), 4)
        self.assertEqual(set(large.DIGESTS), set(large.NAMES))
        self.assertEqual(len(set(large.DIGESTS.values())), len(large.NAMES))
        self.assertTrue(set(large.NAMES).isdisjoint(TEST_NAMES))
        self.assertGreaterEqual(min(m for m, _, _ in large.SPECS.values()), 250000)
        self.assertGreaterEqual(max(large.SPECS[x][0] for x in large.SOURCES), 1000000)
        with self.assertRaises(KeyError):
            large.load('unknown')

    def test_synthetic_structures(self):
        tested = []
        with patch.object(large, 'urlopen', side_effect=AssertionError('offline only')):
            for name, a in large.large_inputs(public=False):
                tested.append(name)
                self.assertTrue(sparse.isspmatrix_csr(a) and a.has_canonical_format)
                self.assertEqual((a.dtype, a.indices.dtype, a.indptr.dtype),
                                 (np.float32, np.int32, np.int32))
                self.assertEqual((*a.shape, a.nnz), large.SPECS[name])
                self.assertEqual(digest(a), large.DIGESTS[name])
                lengths = np.diff(a.indptr)
                if name == 'block256k':
                    self.assertTrue(np.all(lengths == 32))
                    # At the top-left corner the periodic neighbors wrap in x and y.
                    np.testing.assert_array_equal(a.indices[:32:8]//8, [1, 255, 256, 127*256])
                    self.assertEqual(a[0, 8], 1/16)
                elif name == 'poisson1m':
                    self.assertEqual((lengths.min(), lengths.max()), (4, 7))
                    self.assertTrue(np.all(a.diagonal() == 6))
                    self.assertEqual((a[99, 100], a[99, 199], a[0, 10000]), (0, -1, -1))
                    self.assertEqual(np.count_nonzero(lengths == 7), 98**3)
                elif name == 'tail512k':
                    widths, counts = np.unique(lengths, return_counts=True)
                    self.assertEqual(dict(zip(widths, counts)), {
                        0:65536, 8:437632, 32:16384, 128:4096, 2048:512, 16384:128})
                del a
        self.assertEqual(tested, [x for x in large.NAMES if x not in large.SOURCES])

    def test_public_decode_direction_and_sparse_ids(self):
        # ID 1 does not occur and ID 3 is a sink. Keep the self-loop at 2.
        graph = b'# SNAP test\r\n2\t2\r\n0\t2\r\n2\t3\r\n'
        expected = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 0]], dtype='f')
        for name in ('amazon0312', 'web-Google-in', 'web-NotreDame', 'roadNet-PA'):
            data = gzip.compress(b'0 3\n3 0\n' if name == 'roadNet-PA' else graph)
            url = large.SOURCES[name][0]
            source = (url, sha256(data).hexdigest(), len(data))
            shape = (2, 2, 2) if name == 'roadNet-PA' else (3, 3, 3)
            with self.subTest(name=name), TemporaryDirectory() as tmp, \
                    patch.object(large, 'ROOT', Path(tmp)), \
                    patch.dict(large.SOURCES, {name:source}), \
                    patch.dict(large.SPECS, {name:shape}), \
                    patch.object(large, 'urlopen', return_value=BytesIO(data)) as get:
                a = large._public(name)
                matrix = [[0,1],[1,0]] if name == 'roadNet-PA' else (
                    expected.T if name == 'web-Google-in' else expected)
                np.testing.assert_array_equal(a.toarray(), matrix)
                with self.assertRaisesRegex(ValueError, 'canonical CSR'):
                    large.load(name)
                with patch.dict(large.DIGESTS, {name:digest(a)}):
                    self.assertEqual(large.load(name).nnz, shape[2])
                get.assert_called_once()
                target = Path(tmp)/url.rsplit('/', 1)[1]
                target.write_bytes(bytes(len(data)))
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    large.load(name)

    def test_failed_download_never_cached(self):
        name = 'web-Google-in'
        source = (large.SOURCES[name][0], sha256(b'good').hexdigest(), 4)
        for bad in (b'abc', b'bad!', b'12345'):
            with self.subTest(size=len(bad)), TemporaryDirectory() as tmp, \
                    patch.object(large, 'ROOT', Path(tmp)), \
                    patch.dict(large.SOURCES, {name:source}), \
                    patch.object(large, 'urlopen', return_value=BytesIO(bad)):
                with self.assertRaises(ValueError):
                    large.load(name)
                self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
