"""Bounded R6 features for canonical host CSR. No timing or selection here."""
import numpy as np

from .cpu_backend import INT_MAX, native

FIELDS = ('overlap', 'local_span', 'first_col_span', 'sampled_mean', 'sampled_cv',
          'sampled_groups', 'sampled_rows', 'sampled_items', 'sampled_union',
          'sampled_empty', 'sampled_longest')


def warmup():
    """Initialize native code outside the timed job, including on a clean checkout."""
    native()


def probe(A):
    """Sample at most 128 groups of four rows, inspecting up to 32 columns per row.

    The caller supplies canonical, sorted, unique int32 CSR. Do not trigger
    scipy's lazy full-matrix canonical-format check during selection. Lengths
    are the full lengths of *sampled* rows, so a rare long row may go unseen.
    sampled_empty is a row count. overlap is the total sampled items divided
    by the sum of per-group union sizes. local_span averages the first-to-last
    prefix column difference over nonempty rows. first_col_span averages the
    range of the nonempty rows' first columns over nonempty groups. Empty
    denominators yield zero. All returned values are ordinary Python numbers.
    """
    if getattr(A, 'format', None) != 'csr' or len(A.shape) != 2:
        raise TypeError('expected a two-dimensional CSR matrix')
    m, n = A.shape
    p, j = A.indptr, A.indices
    for a in (p, j):
        if (not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype != np.int32
                or not a.flags.c_contiguous or not a.flags.aligned):
            raise TypeError('expected contiguous aligned int32 CSR buffers')
    if min(m, n) < 0 or max(m, n, j.size) > INT_MAX or p.size != m+1:
        raise ValueError('invalid CSR dimensions or index capacity')
    out = np.empty(len(FIELDS), np.float64)
    status = native().probe6(m, n, j.size, p.ctypes.data, j.ctypes.data, out.ctypes.data)
    if status:
        raise ValueError('invalid sampled CSR pointers' if status == -1
                         else 'invalid or noncanonical sampled CSR indices')
    values = out.tolist()
    return dict(zip(FIELDS, values[:5] + list(map(int, values[5:]))))
