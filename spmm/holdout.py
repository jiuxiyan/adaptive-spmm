"""Previously unseen inputs for the second SpMM evaluation.

Do not use these matrices for fitting, calibration or threshold selection.
Run python3 -m spmm.holdout to populate and verify the local public cache.
Iterate holdout(public=False) to generate only the three offline cases.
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


ROOT = Path(__file__).resolve().parents[1] / "data" / "public"
_RAW = "https://raw.githubusercontent.com/"
_HB = _RAW + "SpMM-AscendC/DataSets/dfa401290b6a1be3cd1cf3261c984f118203b2f4/HB/"
# Original SuiteSparse matrices at https://sparse.tamu.edu/HB/bcsstk18 and
# https://sparse.tamu.edu/HB/bcsstk16. Graph from the FEATHER authors' dataset.
# Tuples give the pinned URL, SHA-256 of raw bytes, order, and expanded nnz.
SOURCES = {
    "bcsstk18": (
        _HB + "bcsstk18.mtx",
        "855ce8b1f293def284670cdf8ce6b719cffd54e24f0d991a08b50f8a58523748",
        11948, 149090,
    ),
    "bcsstk16": (
        _HB + "bcsstk16.mtx",
        "7375f469eb934cca5dc54eb570a15efd84d9c7ad40de03da8076ef0af31c7bf6",
        4884, 290378,
    ),
    "lastfm_asia": (
        _RAW + "benedekrozemberczki/FEATHER/045db7963fb367eb9aed6439ceea96320e8ac7cc/"
        "new_node_level_dataset/edges/lastfm_asia_edges.csv",
        "548eacff61bff564ab5007831fa4a7a30e1a3956075ffd24e43310ed33555842",
        7624, 55612,
    ),
}


def _checked_bytes(name):
    url, expected, _, _ = SOURCES[name]
    path = ROOT / url.rsplit("/", 1)[1]
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(8 * 1024**2)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{name}: SHA-256 mismatch for {path.name}. Check {url}")
    if not cached:
        ROOT.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    return data


def _public(name):
    _, _, order, expected_nnz = SOURCES[name]
    with BytesIO(_checked_bytes(name)) as data:
        if name == "lastfm_asia":
            # One unordered pair per line. Retain the provided 0-based node IDs.
            i, j = np.loadtxt(data, dtype=np.int32, delimiter=",", skiprows=1).T
            edges = sparse.csr_matrix((np.ones(i.size, dtype=np.float32), (i, j)),
                                      shape=(order, order))
            a = canonical(edges + edges.T)
        else:
            # mmread expands the symmetric triangle. No scaling or shift.
            a = canonical(mmread(data))
    if a.shape != (order, order) or a.nnz != expected_nnz:
        raise ValueError(f"{name}: unexpected shape {a.shape} or nnz {a.nnz}")
    return a


def _stencil19():
    """Anisotropic 3D operator with six axial and twelve face-diagonal neighbors."""
    nz, ny, nx = 43, 47, 49
    sites = np.arange(nz * ny * nx, dtype=np.int32).reshape(nz, ny, nx)
    # Accumulate each undirected off-diagonal only once. Slice each axis
    # independently so no adjacency wraps around a grid boundary.
    rows, cols, weights = [], [], []
    for dz, dy, dx, weight in (
        (1, 0, 0, 4), (0, 1, 0, 3), (0, 0, 1, 2),
        (1, 1, 0, 1), (1, -1, 0, 1), (1, 0, 1, 1),
        (1, 0, -1, 1), (0, 1, 1, 1), (0, 1, -1, 1),
    ):
        delta = (dz, dy, dx)
        src = tuple(slice(max(0, -d), n - max(0, d)) for n, d in zip(sites.shape, delta))
        dst = tuple(slice(max(0, d), n - max(0, -d)) for n, d in zip(sites.shape, delta))
        rows.append(sites[src].ravel())
        cols.append(sites[dst].ravel())
        weights.append(np.full(rows[-1].size, -weight, dtype=np.float32))
    edge = sparse.csr_matrix((np.concatenate(weights),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(sites.size, sites.size))
    return canonical(edge + edge.T + 31 * sparse.eye(sites.size, dtype=np.float32, format="csr"))


def _cube8():
    """Hypercube with eight variables per vertex and axis-specific partial blocks."""
    dimensions = 12
    vertices = 1 << dimensions
    # Each edge flips one bit. Alternate six and seven occupied columns per
    # row in each 8x8 block. Neighbor IDs are not local grid offsets.
    bits = np.arange(dimensions, dtype=np.int32)
    neighbors = np.arange(vertices, dtype=np.int32)[:, None] ^ (1 << bits)
    row, col = np.indices((8, 8))
    patterns = np.stack([
        np.where((col - row - axis) % 8 < 6 + axis % 2, (axis + 1) / 16, 0)
        for axis in range(dimensions)
    ]).astype(np.float32)
    ptr = np.arange(vertices + 1, dtype=np.int32) * dimensions
    blocks = np.tile(patterns, (vertices, 1, 1))
    return canonical(sparse.bsr_matrix((blocks, neighbors.ravel(), ptr),
                                       shape=(8 * vertices, 8 * vertices)))


def _rect_mixed():
    """Rectangular incidence matrix with four discrete row lengths and no repeats."""
    m, n = 64007, 32768
    rng = np.random.default_rng(8047)
    lengths = np.full(m, 12, dtype=np.int32)
    lengths[::5] = 44
    lengths[::37] = 0
    lengths[::128] = 1024
    rng.shuffle(lengths)
    ptr = np.empty(m + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(lengths, out=ptr[1:])
    # An odd stride is coprime to n. This guarantees exactly the stated
    # lengths without drawing or sorting an m-by-n array.
    starts = rng.integers(n, size=m, dtype=np.int32)
    strides = 2 * rng.integers(n // 2, size=m, dtype=np.int32) + 1
    rows = np.repeat(np.arange(m, dtype=np.int32), lengths)
    offset = np.arange(ptr[-1], dtype=np.int32) - ptr[rows]
    cols = (starts[rows] + offset * strides[rows]) % n
    values = rng.integers(1, 17, size=ptr[-1], dtype=np.int32).astype(np.float32) / 16
    return canonical(sparse.csr_matrix((values, cols, ptr), shape=(m, n)))


_SYNTHETIC = {"stencil19": _stencil19, "cube8": _cube8, "rect_mixed": _rect_mixed}
NAMES = tuple(_SYNTHETIC) + tuple(SOURCES)


def holdout(public=True):
    """Generate one canonical CSR at a time. Public data errors are fatal."""
    for name, make in _SYNTHETIC.items():
        yield name, make()
    if public:
        for name in SOURCES:
            yield name, _public(name)


if __name__ == "__main__":
    for key, matrix in holdout():
        print(key, *matrix.shape, matrix.nnz, flush=True)
