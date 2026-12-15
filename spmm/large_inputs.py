"""Seven independent large R4 inputs. Never feed these into calibration.

python3 -m spmm.large_inputs          Download, verify, print shape and CSR hash.
python3 -m spmm.large_inputs --check  Also run CPU numerical tests at k=1 and 4.
"""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy import sparse

from .cpu_backend import canonical
from .experiment import check, digest

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'public'
_SNAP = 'https://snap.stanford.edu/data/'
# Original download URL, SHA-256 of the compressed bytes, size in bytes.
SOURCES = {
    'amazon0312': (_SNAP+'amazon0312.txt.gz',
                   '723ef5f6d130dd9bb4bac7611daf98f54a89a4a6c2e5135ed2cc397f5d8e8144', 11304294),
    'web-NotreDame': (_SNAP+'web-NotreDame.txt.gz',
                      'd4f4916db2b45060d4dde21fca2d6d757f245f4397528f72230eff3bb57e499e', 3708538),
    'web-Google-in': (_SNAP+'web-Google.txt.gz',
                      'bcac0af0471d749f4a8c010bca92b61cf2868a0570741de06892fc062f265ea6', 21168784),
    'roadNet-PA': (_SNAP+'roadNet-PA.txt.gz',
                   '450b8733635d887466a2b96b26411f6e62caf7006f8a264f59cf9b5d75cdf549', 9945340),
}

# Rows, columns and canonical nonzero count. Road edges already appear twice.
SPECS = {
    'block256k': (262144, 262144, 8388608),
    'tail512k': (524288, 524288, 7695360),
    'poisson1m': (1000000, 1000000, 6940000),
    'amazon0312': (400727, 400727, 3200440),
    'web-NotreDame': (325729, 325729, 1497134),
    'web-Google-in': (875713, 875713, 5105039),
    'roadNet-PA': (1088092, 1088092, 3083796),
}
NAMES = tuple(SPECS)
DIGESTS = {
    'block256k': '1e824b62699d519013596998bbdc695ae3d401e701a792a491851e4d6bcade65',
    'tail512k': '210ff71c60b778aa87e2dba6c3d29b3340151918939c41cc2d333b3aaa60c3a5',
    'poisson1m': '2a4ff1f37925b3878eec1d756c33c99614fa1a47c6efdad505433edc923f2ec3',
    'amazon0312': '6fe9a76627b8f9593769fb1381c13a5429e6466e5709ab920988424aa9d0f414',
    'web-NotreDame': '4f00b1039aaf81260c4154ecbb9b1dd1a013a3244301ada4a28d6ec31426ec0f',
    'web-Google-in': 'efe46d860dad240cd06e442abffcda9ea86a099ce8c4506b97b3b2dcebc03e5c',
    'roadNet-PA': '80c927e2a4375478d0c12017ded4832635b65457bf8940e7242aac7e3a6c8a68',
}


def _verify_stream(stream, name, output=None):
    _, expected, size = SOURCES[name]
    h = sha256()
    n = 0
    for chunk in iter(lambda: stream.read(1 << 20), b''):
        n += len(chunk)
        if n > size:
            raise ValueError(f'{name}: unexpected download size')
        h.update(chunk)
        if output is not None:
            output.write(chunk)
    if n != size or h.hexdigest() != expected:
        raise ValueError(f'{name}: compressed SHA-256 or size mismatch')


def _checked_file(name):
    url = SOURCES[name][0]
    path = ROOT / url.rsplit('/', 1)[1]
    if path.exists():
        with path.open('rb') as source:
            _verify_stream(source, name)
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            with urlopen(url, timeout=180) as source, staging.open('wb') as out:
                _verify_stream(source, name, out)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    return path


def _public(name):
    m, n, nnz = SPECS[name]
    # gzip and loadtxt decode incrementally. Keep two int32 columns, not
    # decompressed text, Python lists of edges, or a graph object per node.
    with gzip.open(_checked_file(name), 'rb') as stream:
        edges = np.loadtxt(stream, dtype=np.int32, ndmin=2)
    if edges.shape != (nnz, 2) or edges.min() < 0 or edges.max() >= 2*m:
        raise ValueError(f'{name}: unexpected edge count or ID range')
    # Compact sparse IDs in ascending order. Include endpoints on either side
    # so a node without outgoing (or incoming) edges retains its empty row.
    remap = np.zeros(int(edges.max())+1, dtype=np.int32)
    remap[edges] = 1
    np.cumsum(remap, dtype=np.int32, out=remap)
    if remap[-1] != m:
        raise ValueError(f'{name}: unexpected node count')
    remap -= 1
    src, dst = edges.T
    if name == 'web-Google-in':
        src, dst = dst, src
    a = sparse.csr_matrix((np.ones(nnz, dtype=np.float32), (remap[src], remap[dst])),
                          shape=(m, n))
    del src, dst, remap, edges
    if a.nnz != nnz or not np.all(a.data == 1):
        raise ValueError(f'{name}: duplicate edges')
    if name == 'roadNet-PA' and (a != a.T).nnz:
        raise ValueError('expected symmetric road adjacency')
    return canonical(a)


def _block256k():
    """Periodic 128 by 256 lattice: four neighbors, eight fields per site."""
    vertices = 128 * 256
    y, x = np.divmod(np.arange(vertices, dtype=np.int32), 256)
    adjacent = np.stack((((y-1) % 128)*256+x, y*256+(x-1) % 256,
                         y*256+(x+1) % 256, ((y+1) % 128)*256+x), axis=1)
    adjacent.sort(axis=1)
    columns = 8 * adjacent[:, :, None] + np.arange(8, dtype=np.int32)
    n = vertices * 8
    idx = np.empty((vertices, 8, 4, 8), dtype=np.int32)
    idx[:] = columns[:, None, :, :]
    # Dense blocks, exact positive dyadic weights, deterministic across hosts.
    field, neighbor, comp = np.indices((8, 4, 8))
    values = np.empty(idx.shape, dtype=np.float32)
    values[:] = ((3*field+5*neighbor+comp) % 16+1) / 16
    ptr = np.arange(n+1, dtype=np.int32)*32
    return canonical(sparse.csr_matrix((values.ravel(), idx.ravel(), ptr), shape=(n, n)))


def _tail512k():
    """Variable-length rows with a deliberately heavy upper tail and empty rows."""
    n = 1 << 19
    raw = np.random.PCG64(41261).random_raw
    lengths = np.repeat(np.array([16384, 2048, 128, 32, 0, 8], dtype=np.int32),
                        [128, 512, 4096, 16384, 65536, 437632])
    lengths = lengths[np.argsort(raw(n), kind='stable')]
    ptr = np.empty(n+1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=ptr[1:])
    idx = np.empty(ptr[-1], dtype=np.int32)
    values = np.empty(ptr[-1], dtype=np.float32)
    # Odd strides are coprime to the number of columns. Build at most 8192
    # rows per chunk, avoiding any nnz-sized 64-bit auxiliary arrays.
    start = (raw(n) % n).astype(np.int64)
    stride = (2*(raw(n) % (n//2))+1).astype(np.int64)
    for lo in range(0, n, 8192):
        hi = lo+8192
        a, b = int(ptr[lo]), int(ptr[hi])
        row = np.repeat(np.arange(lo, hi, dtype=np.int32), lengths[lo:hi])
        position = np.arange(a, b, dtype=np.int32)-ptr[row]
        idx[a:b] = (start[row]+stride[row]*position) % n
        values[a:b] = ((raw(b-a) % 16).astype(np.float32)+1)/16
    return canonical(sparse.csr_matrix((values, idx, ptr), shape=(n, n)))


def _poisson1m():
    """3D seven-point Dirichlet Laplacian, no wraparound at boundaries."""
    side = 100
    n = side**3
    rows = np.arange(n, dtype=np.int32)
    offsets = (-side**2, -side, -1, 1, side, side**2)

    def valid(delta):
        return (rows // abs(delta)) % side != (0 if delta < 0 else side-1)

    lengths = np.ones(n, dtype=np.int32)
    for delta in offsets:
        lengths += valid(delta)
    ptr = np.empty(n+1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=ptr[1:])
    cur = ptr[:-1].copy()
    idx = np.empty(ptr[-1], dtype=np.int32)
    values = np.full(ptr[-1], -1, dtype=np.float32)
    idx[cur] = rows
    values[cur] = 6
    cur += 1
    for delta in offsets:
        keep = valid(delta)
        idx[cur[keep]] = rows[keep]+delta
        cur[keep] += 1
    return canonical(sparse.csr_matrix((values, idx, ptr), shape=(n, n)))


_SYNTHETIC = {'block256k': _block256k, 'tail512k': _tail512k, 'poisson1m': _poisson1m}


def load(name):
    m, n, nnz = SPECS[name]
    a = _public(name) if name in SOURCES else _SYNTHETIC[name]()
    if a.shape != (m, n) or a.nnz != nnz or digest(a) != DIGESTS[name]:
        raise ValueError(f'{name}: unexpected dimensions, nnz or canonical CSR SHA-256')
    return a


def large_inputs(public=True):
    """Load one input at a time. public=False is for offline checks only."""
    for name in NAMES:
        if public or name not in SOURCES:
            yield name, load(name)


def _check_cpu(a, k):
    x = np.random.default_rng(42+k).standard_normal((a.shape[1], k), dtype=np.float32)
    fp64 = a.astype(np.float64)
    return check(a @ x, fp64 @ x, abs(fp64) @ abs(x))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Also run CPU numerical checks')
    args = parser.parse_args()
    for name, matrix in large_inputs():
        print(name, *matrix.shape, matrix.nnz, digest(matrix), flush=True)
        if args.check:
            for k in (1, 4):
                print('CPU FP32 vs FP64', name, k, *_check_cpu(matrix, k), flush=True)
        del matrix
