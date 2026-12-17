"""Network-free checks for the two SNAP holdouts."""
import csv
import gzip
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from spmm import round6_public as graphs


class PublicGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache = root / 'cache'
        self.lock = root / 'docs/public.csv'
        self.data = {
            'directed.gz': gzip.compress(b'# directed\n90 30\n90 10\n10 10\n'),
            'undirected.gz': gzip.compress(b'5 2\n8 5\n'),
        }
        fake = {
            'web-Stanford': ('https://example.org/directed.gz', 3, 3, False),
            'com-youtube': ('https://example.org/undirected.gz', 3, 2, True),
        }
        config = patch.multiple(graphs, MANIFEST=self.lock, CACHE=self.cache, SOURCES=fake)
        config.start()
        self.addCleanup(config.stop)
        network = patch.object(graphs, 'urlopen', side_effect=lambda url, timeout: BytesIO(self.data[Path(url).name]))
        self.fetch = network.start()
        self.addCleanup(network.stop)

    def test_pin_checks_direction_node_order_and_cache(self):
        graphs.pin()
        before = self.lock.read_bytes()
        with self.assertRaises(FileExistsError):
            graphs.pin()
        self.assertEqual(before, self.lock.read_bytes())
        mats = dict(graphs.inputs())
        self.assertEqual(self.fetch.call_count, 2)
        self.assertEqual(tuple(mats), graphs.NAMES)
        np.testing.assert_array_equal(mats['web-Stanford'].toarray(), [[1,0,0],[0,0,0],[1,1,0]])
        np.testing.assert_array_equal(mats['com-youtube'].toarray(), [[0,1,0],[1,0,1],[0,1,0]])
        for a in mats.values():
            self.assertEqual(a.dtype, np.float32)
            self.assertEqual(a.indices.dtype, np.int32)
            self.assertTrue(a.has_canonical_format)

    def test_bad_cache_and_download_rejected_before_parsing(self):
        graphs.pin()
        path = self.cache / 'directed.gz'
        self.data[path.name] = b'x' * len(self.data[path.name])
        path.write_bytes(self.data[path.name])
        with self.assertRaisesRegex(ValueError, 'compressed'):
            next(graphs.inputs())
        self.assertEqual(self.fetch.call_count, 2)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'compressed'):
            next(graphs.inputs())
        self.assertFalse(path.exists())

    def test_csr_digest_checked_separately_and_order_locked(self):
        graphs.pin()
        with self.lock.open() as f:
            rows = list(csv.DictReader(f))
        wrong = dict(rows[0], sha256='f' * 64)
        with self.assertRaisesRegex(ValueError, 'canonical CSR'):
            graphs._load('web-Stanford', wrong)
        with self.lock.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=graphs.FIELDS)
            writer.writeheader()
            writer.writerows(reversed(rows))
        with self.assertRaisesRegex(ValueError, 'inventory'):
            next(graphs.inputs())

    def test_duplicate_loop_missing_node_and_wrong_count(self):
        for malformed in (b'1 2\n2 1\n2 3\n', b'1 1\n2 3\n', b'1 2\n2 1\n', b'1 2\n3 4\n'):
            with self.assertRaises(ValueError):
                graphs._build('com-youtube', gzip.compress(malformed))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            graphs._build('web-Stanford', gzip.compress(b'4 8\n4 8\n7 4\n'))
        # A repeated undirected edge in reverse order must fail after expansion.
        with patch.dict(graphs.SOURCES, {'com-youtube': ('unused', 2, 2, True)}):
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                graphs._build('com-youtube', gzip.compress(b'1 2\n2 1\n'))


if __name__ == '__main__':
    unittest.main()
