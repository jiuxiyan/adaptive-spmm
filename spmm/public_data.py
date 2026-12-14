"""Pinned scientific matrices and graphs. Run python -m spmm.public_data to cache.

No synthetic fallback and no rescaling. For SuiteSparse, Matrix Market symmetric
storage is expanded. Graphs use the two columns in file order (row, column),
compact the union of node IDs in ascending order, and preserve self-loops.
The CPU and GPU input represents the same canonical CSR in float32.
"""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import scipy
from scipy.io import mmread, loadmat
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1] / "data" / "public"
_RAW = "https://raw.githubusercontent.com/"
_HB = _RAW + "SpMM-AscendC/DataSets/dfa401290b6a1be3cd1cf3261c984f118203b2f4/HB/"
_PYAMG = _RAW + "pyamg/pyamg/d2afa8f210edbff4aa50e8c05929a89d65fe03ad/pyamg/gallery/example_data/"
_SCIPY = _RAW + "scipy/scipy/v1.13.1/scipy/"

# Raw transport SHA-256 (including line endings), rows, columns, canonical nnz.
# HB originals: https://sparse.tamu.edu/HB/<name>
# PROPACK illc1850: scipy/sparse/linalg/tests/test_propack.py
# CAREX #20: scipy/linalg/tests/test_solvers.py (Benner, Laub, Mehrmann)
# PyAMG samples: https://github.com/pyamg/pyamg/tree/main/pyamg/gallery/example_data
# Cora: https://linqs.org/datasets/ , ca-GrQc: https://snap.stanford.edu/data/ca-GrQc.html
SOURCES = {
    "bcsstk17": (_HB + "bcsstk17.mtx",
                 "5aa29908cafebb4454c69143c1d1960fa13d355fb48632717353d404b53c677b", 10974, 10974, 428650),
    "bcsstk14": (_HB + "bcsstk14.mtx",
                 "bfff003c526cf5090fbf4e134f9510f39f64d58c0c1b3bfc76a4d9914d7971fc", 1806, 1806, 63454),
    "sherman3": (_HB + "sherman3.mtx",
                 "f0fc231ed9acf984ac2e36382460a689abf5ae1c2b69ecacd03ceaa55ed13639", 5005, 5005, 20033),
    "sherman5": (_HB + "sherman5.mtx",
                 "99c2613fa11fe8a5024ce35d5b8dedae2aa6632c10559c9991a32983e58a426f", 3312, 3312, 20793),
    "1138_bus": (_HB + "1138_bus.mtx",
                 "eacd7be0ac142a387b8656efbba97051cc570e7eda7c4b7c19578bb5db5515ef", 1138, 1138, 4054),
    "bar": (_PYAMG + "bar.mat",
            "83274d002fe75db389c49c300b9820e127936e4f7d8e518edffd5b12d2467a64", 600, 600, 23402),
    "local_dg": (_PYAMG + "local_disc_galerkin_diffusion.mat",
                 "8707068ed307279fa91502cf3b7c247b5e3ad8393a02a29bbb9a0916f5d2fde1", 966, 966, 35338),
    "cora": (_RAW + "tkipf/pygcn/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora/cora.cites",
             "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e", 2708, 2708, 5429),
    "ca-GrQc": (_RAW + "safreita1/TIGER/60ebc3f77904d46691b5adf8b89b669203e8b74e/datasets/ca-GrQc.txt",
                "480b05a5578d3635581f397d2892191f99e4ca2bc724d1d12a38bfcae13969b7", 5242, 5242, 28980),
    "illc1850": (_SCIPY + "sparse/linalg/tests/propack_test_data.npz",
                 "bfe34d9a92353e08f400f3837136e553a8e91d441186913d39b59bf8a627bba3", 1850, 712, 8636),
    "carex20": (_SCIPY + "linalg/tests/data/carex_20_data.npz",
                "14e222d34a7118c7284a1675c6feceee77b84df951a5c6ba2a5ee9ff3054fa1d", 421, 421, 23415),
}


def available():
    """Names of all supported datasets, including those not yet cached."""
    return list(SOURCES)


def _checked_bytes(name):
    url, sha, *_ = SOURCES[name]
    path = ROOT / url.rsplit("/", 1)[1]
    if url.startswith(_SCIPY):
        local = Path(scipy.__file__).parent / url[len(_SCIPY):]
        if local.is_file():
            data = local.read_bytes()
            if hashlib.sha256(data).hexdigest() == sha:
                return data
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as resp:
            data = resp.read(32 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"{name}: SHA-256 mismatch for {path}. Verify source {url}")
    if not path.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as fp:
            fp.write(data)
        os.replace(fp.name, path)
    return data


def load(name):
    """Load one verified input, fetching it only when absent."""
    from io import BytesIO

    url, _, m, n, nnz = SOURCES[name]
    buf = BytesIO(_checked_bytes(name))
    if url.endswith(".mtx"):
        a = mmread(buf)
    elif url.endswith(".mat"):
        a = loadmat(buf, variable_names=["A"])["A"]
    elif name == "illc1850":
        # This SciPy fixture stores CSR in an object array. Never unpickle
        # arbitrary paths: only the above SHA-256-pinned bytes reach this call.
        with np.load(buf, allow_pickle=True) as z:
            a = z["A_real"].item()
    elif name == "carex20":
        with np.load(buf, allow_pickle=False) as z:
            a = z["A"]
    else:
        edges = np.loadtxt(buf, dtype=np.int64)
        ids, inverse = np.unique(edges.ravel(), return_inverse=True)
        r, c = inverse.reshape(-1, 2).T
        a = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(ids)))
    a = csr_matrix(a, dtype=np.float32)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    if a.shape != (m, n) or a.nnz != nnz or not np.isfinite(a.data).all():
        raise ValueError(f"Unexpected structure for {name}: {a.shape} nnz={a.nnz}")
    return a


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="*", help="Default: fetch and validate all inputs")
    for key in cli.parse_args().names or available():
        mat = load(key)
        print(key, *mat.shape, mat.nnz, SOURCES[key][1])
