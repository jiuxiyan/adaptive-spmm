"""Independent round 3 inputs. Do not use these for calibration or tuning.

Run python3 -m spmm.holdout3 to download missing public files and check all
four inputs. There is no synthetic substitution for unavailable public files.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy import sparse
from scipy.io import mmread

from .cpu_backend import canonical

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'public'
_RAW = 'https://raw.githubusercontent.com/'
# URL pinned by commit, SHA-256 of original bytes, order, canonical FP32 nnz.
SOURCES = {
    'af23560': (
        _RAW + 'SpMM-AscendC/DataSets/dfa401290b6a1be3cd1cf3261c984f118203b2f4/Bai/af23560.mtx',
        '05c09dafe83554758daa9479a5153d4939158782cf7af5465c9570058a511cf0',
        23560, 460598,
    ),
    'email-enron': (
        _RAW + 'safreita1/TIGER/60ebc3f77904d46691b5adf8b89b669203e8b74e/datasets/email-enron.txt',
        'a72b567bd0e87217e57e4c19484eb03eca94b910aab669fcdb9c94a9cc62289a',
        36692, 367662,
    ),
}


def _public(name):
    url, expected, order, nnz = SOURCES[name]
    target = ROOT / url.rsplit('/', 1)[1]
    cached = target.exists()
    if cached:
        data = target.read_bytes()
    else:
        with urlopen(url, timeout=120) as response:
            data = response.read(16 * 1024**2)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'{name}: SHA-256 mismatch for {target.name}. Check {url}')
    with BytesIO(data) as src:
        if name == 'email-enron':
            # Zero-based IDs. Each orientation already appears once in this file.
            i, j = np.loadtxt(src, dtype=np.int32, ndmin=2).T
            a = canonical(sparse.csr_matrix((np.ones(i.size, dtype=np.float32), (i, j)),
                                            shape=(order, order)))
            if (a != a.T).nnz or np.any(a.data != 1) or a.diagonal().any():
                raise ValueError('expected a simple undirected adjacency matrix')
        else:
            # Keep the original asymmetric values. Remove explicitly stored zeros.
            a = canonical(mmread(src))
    if a.shape != (order, order) or a.nnz != nnz:
        raise ValueError(f'{name}: unexpected shape {a.shape} or nnz {a.nnz}')
    if not cached:
        ROOT.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(target)
    return a


def _interp6():
    """Periodic x-smoothing and two y interpolation points per coarse site."""
    side = 256
    y, x = np.divmod(np.arange(2 * side**2, dtype=np.int32), side)
    # The two fine y-coordinates sample at 1/4 and 3/4 of a coarse cell.
    col = (x[:, None] + np.array([-1, 0, 1], dtype=np.int32)) % side
    coarse = (y // 2)[:, None]
    indices = np.hstack((coarse * side + col, (coarse + 1) % side * side + col))
    weights = np.array([[3, 6, 3, 1, 2, 1], [1, 2, 1, 3, 6, 3]], dtype=np.float32) / 16
    ptr = np.arange(y.size + 1, dtype=np.int32) * 6
    return canonical(sparse.csr_matrix((weights[y % 2].ravel(), indices.ravel(), ptr),
                                       shape=(y.size, side**2)))


def _fanout8192():
    """Geometric row-length tiers with scattered hubs and some isolated rows."""
    n = 65536
    counts = [32, 64, 256, 1024, 2048, 4096]
    size = np.repeat(np.array([8192, 2048, 512, 128, 32, 0, 8], dtype=np.int32),
                     counts + [n - sum(counts)])
    # Use the raw PCG64 stream directly to make ordering and values reproducible.
    raw = np.random.PCG64(31047).random_raw
    lengths = size[np.argsort(raw(n), kind='stable')]
    ptr = np.empty(n + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(lengths, out=ptr[1:])
    row = np.repeat(np.arange(n, dtype=np.int32), lengths)
    offset = np.arange(ptr[-1], dtype=np.int32) - ptr[row]
    # Odd increments are coprime to 2**16 so a row never repeats an index.
    start = (raw(n) % n).astype(np.int32)
    stride = (raw(n) % n).astype(np.int32) | 1
    indices = (start[row] + stride[row] * offset) % n
    values = ((raw(row.size) % 16).astype(np.float32) + 1) / 16
    return canonical(sparse.csr_matrix((values, indices, ptr), shape=(n, n)))


_SYNTHETIC = {'interp6': _interp6, 'fanout8192': _fanout8192}
NAMES = tuple(_SYNTHETIC) + tuple(SOURCES)
# Canonical CSR digests, using spmm.experiment.digest, separate from transport bytes.
DIGESTS = {
    'interp6': '1d6c31c8557cf36b1af0be1b72b22c352129a1c65687fed1e1bbc908b9a42676',
    'fanout8192': '7dada6e95832671e9206f91794d7ba49cce609666ee1c24f73cddd4d6189430a',
    'af23560': '3c6c4a682d16867e8c5f8d84ab9377b0e44eacc86d50308f397f1770b476d06d',
    'email-enron': '64d34bdf8176c6113c64e43f8da4f9185cf9d1b8470d151c7cb350bee536b558',
}


def holdout(public=True):
    """Yield one CSR matrix at a time. Offline smoke runs can disable downloads."""
    for name, make in _SYNTHETIC.items():
        yield name, make()
    if public:
        for name in SOURCES:
            yield name, _public(name)


if __name__ == '__main__':
    from .experiment import digest
    for key, matrix in holdout():
        print(key, *matrix.shape, matrix.nnz, digest(matrix), flush=True)
