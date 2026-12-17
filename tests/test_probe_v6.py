"""Host-only correctness and read-budget checks for the R6 selector probe."""
import json
import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from spmm.cpu_backend import INT_MAX, canonical, native
from spmm.probe_v6 import probe, warmup


def starts(m):
    groups = (m + 3) // 4
    count = min(groups, 128)
    return [4 * ((2*t+1) * groups // (2*count)) for t in range(count)]


def reference(a):
    lengths, spans, first_spans = [], [], []
    items = union = 0
    groups = starts(a.shape[0])
    for start in groups:
        columns, first = set(), []
        for row in range(start, min(start+4, a.shape[0])):
            lo, hi = map(int, a.indptr[row:row+2])
            lengths.append(hi - lo)
            prefix = a.indices[lo:min(hi,lo+32)].tolist()
            if prefix:
                first.append(prefix[0])
                spans.append(prefix[-1] - prefix[0])
                items += len(prefix)
                columns.update(prefix)
        if first:
            first_spans.append(max(first) - min(first))
        union += len(columns)
    mean = np.mean(lengths) if lengths else 0
    return dict(overlap=items/union if union else 0,
                local_span=np.mean(spans) if spans else 0,
                first_col_span=np.mean(first_spans) if first_spans else 0,
                sampled_mean=mean, sampled_cv=np.std(lengths)/mean if mean else 0,
                sampled_groups=len(groups), sampled_rows=len(lengths), sampled_items=items,
                sampled_union=union, sampled_empty=lengths.count(0), sampled_longest=max(lengths, default=0))


class TestProbeV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def check(self, a):
        expected, result = reference(a), probe(a)
        self.assertEqual(set(expected), set(result))
        for key in expected:
            self.assertAlmostEqual(result[key], expected[key], places=10, msg=key)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        if a.shape[0]:
            v = np.empty(10, np.float64)
            native().signature5(a.shape[0], a.indptr.ctypes.data, a.indices.ctypes.data, v.ctypes.data)
            self.assertEqual([result[x] for x in ('local_span','overlap','sampled_items','sampled_groups')],
                             v[6:10].tolist())

    def test_strata_empty_rows_and_tail(self):
        for shape in [(0,0),(0,2),(1,0),(5,7),(513,101)]:
            self.check(sparse.csr_matrix(shape,dtype='f'))
        rng = np.random.default_rng(606)
        for m in (1,2,3,4,5,7,13,511,512,513,514,515,516,517,1024,1031,4097):
            with self.subTest(m=m):
                x = rng.random((m,107)) < .42
                x[::5] = False
                self.check(canonical(sparse.csr_matrix(x)))

    def test_duplicate_normalization_and_max_column(self):
        raw = sparse.csr_matrix(([1.,3.,-1.,2.,5.],[2,0,2,3,3],[0,3,3,5]), shape=(3,4))
        self.check(canonical(raw))
        huge_columns = sparse.csr_matrix((np.ones(3,'f'),[0,INT_MAX-1,INT_MAX-1],[0,2,3]),
                                        shape=(2,INT_MAX))
        self.check(huge_columns)
        self.assertEqual(probe(huge_columns)['first_col_span'], INT_MAX-1)

    def test_full_reuse_and_limit_per_row(self):
        a = canonical(sparse.csr_matrix(np.ones((516,65),'f')))
        self.check(a)
        values = probe(a)
        self.assertEqual(values['overlap'], 4)
        self.assertEqual(values['sampled_rows'], 512)
        self.assertEqual(values['sampled_items'], 16384)
        self.assertEqual(values['sampled_union'], 4096)
        self.assertEqual(values['sampled_longest'], 65)
        self.assertEqual(values['local_span'], 31)
        a.indices.reshape(-1,65)[:,32:] = -1  # Poison all unexamined suffixes.
        self.assertEqual(values, probe(a))

    def test_million_rows_no_full_csr_scan(self):
        # Only the 128 sampled groups have valid pointers. The proxy lacks
        # data, nnz, has_canonical_format, and any method to convert it.
        m = 1_000_003
        p = np.full(m+1, -1, np.int32)
        for t, r in enumerate(starts(m)):
            p[r:r+5] = np.arange(5, dtype=np.int32) + 4*t
        a = SimpleNamespace(shape=(m,17), format='csr', indptr=p, indices=np.zeros(512,np.int32))
        values = probe(a)
        self.assertEqual(values['sampled_groups'], 128)
        self.assertEqual(values['sampled_rows'], 512)
        self.assertEqual(values['sampled_items'], 512)
        self.assertEqual(values['overlap'], 4)
        self.assertEqual(values['sampled_cv'], 0)
        # Even a valid CSR can hide a rare extreme row outside the sample.
        a.indptr = np.full(m+1, 512, np.int32)
        a.indptr[0] = 0
        a.indices = np.arange(512, dtype=np.int32)
        a.shape = (m,512)
        self.assertEqual(probe(a)['sampled_longest'], 0)
        self.assertEqual(probe(a)['sampled_empty'], 512)

    def test_reject_invalid_buffers_and_samples(self):
        with self.assertRaises(TypeError):
            probe(sparse.csc_matrix((4,4)))
        for bad in (np.array([0,1], np.int64), np.arange(4, dtype=np.int32)[::2],
                    np.zeros((1,2),np.int32), np.ndarray(2,np.int32,buffer=bytearray(9),offset=1)):
            a = sparse.eye(2,format='csr')
            a.indices = bad
            with self.assertRaises(TypeError):
                probe(a)
        for p, j in [([0,1], [1]),([-1,1,2],[0,1]),([0,1,4],[0,1]),([0,1,0],[0]),
                     ([0,1,2],[0,-1]),([0,1,2],[0,2]),([0,2,2],[1,0]),([0,2,2],[0,0])]:
            a = SimpleNamespace(shape=(2,2), format='csr', indptr=np.array(p,np.int32),
                                indices=np.array(j,np.int32))
            with self.subTest(p=p,j=j), self.assertRaises(ValueError):
                probe(a)


if __name__ == '__main__':
    unittest.main()
