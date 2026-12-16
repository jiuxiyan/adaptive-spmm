"""Deterministic R5 additions. No GPU bindings, benchmark timings or test labels in fitting.

Run python3 -m spmm.round5_inputs --check from the repository root.
The manifest pins the actual CSR bytes, not only generator parameters.
"""
import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from .experiment import digest

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "benchmarks/rtx4060/RTX4060_R4_20261215T180053Z-431"
MANIFEST = ROOT / "docs/round5/inputs.csv"
R4_COUNTS = {"cal": 4, "train": 8, "tune": 8, "test": 31}


class Spec(NamedTuple):
    name: str
    rows: int
    cols: int
    degree: int
    kind: str
    seed: int


# The first four have identical row lengths and value multisets within each size pair.
FIT = (
    Spec("fit5_local512", 524288, 524288, 7, "band", 501),
    Spec("fit5_scatter512", 524288, 524288, 7, "scatter", 501),
    Spec("fit5_local1m", 1048576, 1048576, 7, "band", 502),
    Spec("fit5_scatter1m", 1048576, 1048576, 7, "scatter", 502),
    Spec("fit5_pair256", 262144, 262144, 32, "pair", 503),
    Spec("fit5_pair640", 655360, 1048576, 12, "pair", 504),
    Spec("fit5_tail512", 524288, 524288, 5, "tail", 505),
    Spec("fit5_tail1m", 1048576, 1048576, 3, "tail", 506),
    Spec("fit5_extreme512", 524288, 524288, 6, "extreme", 507),
    Spec("fit5_extreme768", 786432, 1048576, 4, "extreme", 508),
    Spec("fit5_graph640", 655360, 524288, 11, "variable", 509),
    Spec("fit5_graph1m", 1048576, 1048576, 9, "variable", 510),
)
# Synthetic transfer tests. Sizes, randomness and structural variants differ from FIT.
HOLD = (
    Spec("hold5_rect", 394241, 524288, 14, "rect", 551),
    Spec("hold5_overlap", 350003, 524288, 20, "overlap", 552),
    Spec("hold5_mixed", 700001, 1048576, 8, "mixed", 553),
    Spec("hold5_twotail", 583717, 1048576, 4, "twotail", 554),
    Spec("hold5_hubs", 900001, 1048576, 3, "hubs", 555),
    Spec("hold5_stencil", 1002001, 1002001, 5, "stencil", 556),
)
SOLVE = Spec("solve5_irregular", 262144, 262144, 0, "jacobi", 591)
FIELDS = ("phase", "matrix", "rows", "cols", "nnz", "sha256", "family", "seed",
          "longest", "empty_rows")


def _draw(n, seed, limit):
    # Raw PCG64 integers and binary fractions avoid platform-dependent normal transforms.
    return (np.random.PCG64(seed).random_raw(n) % np.uint64(limit)).astype(np.int64)


def _lengths(spec):
    _, m, _, d, kind, seed = spec
    lengths = np.full(m, d, dtype=np.int32)
    if kind == "variable":
        lengths[:] = _draw(m, seed, d + 1)
    elif kind == "rect":
        lengths[:] = (_draw(m, seed, d + 1) + _draw(m, seed + 1, d + 1)) // 2
        lengths[::47] = 0
    elif kind == "tail":
        lengths[::512] = 1536
    elif kind == "extreme":
        lengths[::4096] = 8192
    elif kind == "twotail":
        lengths[11::313] = 512
        lengths[23::1607] = 3072
    elif kind == "hubs":
        lengths[::31] = 0
        lengths[37::5003] = 12288
    elif kind == "stencil":
        # Five-point grid with truncated boundaries (1001 x 1001).
        lengths[:1001] -= 1
        lengths[-1001:] -= 1
        lengths[::1001] -= 1
        lengths[1000::1001] -= 1
    elif kind == "jacobi":
        lengths[:] = 1 + (4 << _draw(m, seed, 3))
        lengths[::1024] = 2049
    return lengths


def _build(spec):
    _, m, n, _, kind, seed = spec
    lengths = _lengths(spec)
    ptr = np.empty(m+1, np.int32)
    ptr[0] = 0
    np.cumsum(lengths, out=ptr[1:])
    idx = np.empty(int(ptr[-1]), np.int32)
    val = np.empty(len(idx), np.float32)
    if kind == "stencil":
        i = np.arange(m)
        cursor = ptr[:-1].copy()
        for offset in (-1001, -1, 0, 1, 1001):
            mask = (i+offset >= 0) & (i+offset < m)
            if abs(offset) == 1:
                mask &= i//1001 == (i+offset)//1001
            rows = i[mask]
            idx[cursor[rows]] = rows + offset
            cursor[rows] += 1
        if not np.array_equal(cursor, ptr[1:]):
            raise ValueError("stencil boundary mismatch")
    else:
        if n & (n-1):
            raise ValueError("modular scatter requires a power-of-two column count")
        # Odd strides are invertible modulo n. Each row has unique columns.
        base = _draw(m, seed+1000, n)
        stride = _draw(m, seed+2000, n) | 1
        if kind == "jacobi":
            # All off-diagonal indices differ from i, even across wraparound.
            base[:] = np.arange(m)
        if kind in ("pair", "overlap"):
            group = 2 if kind == "pair" else 4
            first = np.arange(m) // group * group
            base, stride = base[first], stride[first]
            if kind == "overlap":
                base += (np.arange(m) % 4) * 3 * stride
        if kind in ("band", "mixed"):
            i = np.arange(m)
            local = i if kind == "band" else i[(i//128) % 3 != 0]
            base[local] = local - lengths[local]//2
            stride[local] = 1
        for lo in range(0, m, 32768):
            hi = min(lo+32768, m)
            start, end = map(int, (ptr[lo], ptr[hi]))
            rows = np.repeat(np.arange(lo, hi), lengths[lo:hi])
            j = np.arange(start, end) - ptr[rows]
            idx[start:end] = (base[rows] + j * stride[rows]) & (n-1)
            if kind == "jacobi":
                val[start:end] = np.where(j == 0, 1., -.5/(lengths[rows]-1))
    if kind != "jacobi":
        for lo in range(0, len(val), 1 << 19):
            target = val[lo:lo+(1 << 19)]
            target[:] = (2*_draw(len(target), seed+3000+(lo >> 19), 256)-255) / 256.
    a = csr_matrix((val, idx, ptr), shape=(m,n))
    a.sort_indices()
    a.check_format(full_check=True)
    if (not a.has_canonical_format or a.dtype != np.float32 or
            a.indices.dtype != np.int32 or a.indptr.dtype != np.int32 or
            not np.isfinite(a.data).all() or (a.data == 0).any()):
        raise ValueError("invalid CSR: " + spec.name)
    return a


def _describe(phase, spec, a):
    lengths = np.diff(a.indptr)
    return dict(zip(FIELDS, map(str, (phase, spec.name, *a.shape, a.nnz, digest(a), spec.kind,
                                     spec.seed, lengths.max(), (lengths == 0).sum()))))


def _reference():
    with MANIFEST.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def _load(phase, specs, names):
    allowed = {s.name:s for s in specs}
    names = tuple(allowed) if names is None else tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(allowed):
        raise ValueError("invalid names for " + phase)
    pinned = {r["matrix"]:r for r in _reference() if r["phase"] == phase}
    for name in names:
        a = _build(allowed[name])
        if _describe(phase, allowed[name], a) != pinned.get(name):
            raise ValueError("input differs from R5 lock: " + name)
        yield name, a
        del a


def calibration(names=None):
    return _load("fit5", FIT, names)


def holdout():
    return _load("hold5", HOLD, None)


def solver():
    return next(_load("solve5", (SOLVE,), None))


def _check_partition(rows):
    names = [r["matrix"] for r in rows]
    hashes = [r["sha256"] for r in rows]
    if len(set(names)) != len(names) or len(set(hashes)) != len(hashes):
        raise ValueError("duplicate name or CSR digest across phases")


def check():
    pinned = _reference()
    expected = [(phase, s.name) for phase, specs in
                (("fit5", FIT), ("hold5", HOLD), ("solve5", (SOLVE,))) for s in specs]
    if [(r["phase"], r["matrix"]) for r in pinned] != expected:
        raise ValueError("R5 inventory mismatch")
    rows = list(pinned)
    for phase, count in R4_COUNTS.items():
        with (HIST/(phase+"_matrices.csv")).open(encoding="utf8", newline="") as f:
            items = list(csv.DictReader(f))
        if len(items) != count:
            raise ValueError("R4 inventory mismatch: " + phase)
        rows.extend(items)
    _check_partition(rows)
    for phase, specs in (("fit5", FIT), ("hold5", HOLD), ("solve5", (SOLVE,))):
        for name,a in _load(phase, specs, None):
            if phase == "solve5":
                diagonal = a.diagonal()
                if not np.all(diagonal == 1) or not np.allclose(a.sum(axis=1), .5):
                    raise ValueError("invalid Jacobi system")
            print(phase,name,*a.shape,a.nnz,flush=True)
            del a
    print("R5 input lock verified. No timing data collected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
