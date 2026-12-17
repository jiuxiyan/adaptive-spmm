"""Controlled R6 inputs. Stream one canonical CSR at a time, without timing it.

Run python3 -m spmm.round6_inputs --check. FIT_UNITS and HOLD_UNITS group
matched variants for calibration folds and sensitivity analyses respectively.
Only the generated matrix (never its label) belongs in the online selector.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from .experiment import digest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/round6/inputs.csv"
HIST = ROOT / "benchmarks/rtx4060/RTX4060_R5_20261217T024239Z-461"


class Spec(NamedTuple):
    name: str
    rows: int
    cols: int
    degree: int                     # ordinary row length before hubs and empty rows
    family: str
    seed: int
    layout: str
    shared: int                     # common latent columns in a four-row group
    block: int = 1                  # consecutive columns per permuted unit

    @property
    def unit(self):
        return f"{self.family}_{self.seed}"


def _regular(phase, m, n, degree, family, seed, common):
    # 2 x 2 factorial: vary locality and overlap without changing shape,
    # row lengths, nonzero count, or the sequence of CSR values.
    return tuple(Spec(f"{phase}_{layout}_{tag}", m, n, degree, family, seed, layout, shared)
                 for layout in ("local", "scatter")
                 for tag, shared in (("disjoint", 0), ("shared", common)))


FIT = (
    *_regular("fit6", 262144, 524288, 16, "stripe16", 6101, 12),
    Spec("fit6_tail_disjoint", 1048576, 1048576, 4, "tail4096", 6102, "scatter", 0),
    Spec("fit6_tail_shared", 1048576, 1048576, 4, "tail4096", 6102, "scatter", 2),
    Spec("fit6_block_local", 49152, 65536, 24, "block24", 6103, "local", 24, 4),
    Spec("fit6_block_scatter", 49152, 65536, 24, "block24", 6103, "scatter", 24, 4),
)
HOLD = (
    *_regular("hold6", 350003, 524288, 12, "stripe12", 6501, 6),
    Spec("hold6_hubs_disjoint", 1000003, 1048576, 3, "hubs12288", 6502, "scatter", 0),
    Spec("hold6_hubs_shared", 1000003, 1048576, 3, "hubs12288", 6502, "scatter", 2),
    Spec("hold6_block_local", 98305, 131072, 20, "block20", 6503, "local", 20, 4),
    Spec("hold6_block_scatter", 98305, 131072, 20, "block20", 6503, "scatter", 20, 4),
)
PARTS = (("fit6", FIT), ("hold6", HOLD))


def _units(specs):
    return tuple(tuple(s.name for s in specs if s.unit == u)
                 for u in dict.fromkeys(s.unit for s in specs))


FIT_UNITS = _units(FIT)
HOLD_UNITS = _units(HOLD)
FIELDS = ("phase", "matrix", "rows", "cols", "nnz", "sha256", "family", "seed",
          "unit", "layout", "degree", "shared", "block", "longest", "empty_rows")


def _raw(s, stream):
    # Separate deterministic streams prevent changes to column generation
    # from changing the row-length or value controls.
    return np.random.PCG64([s.seed, stream]).random_raw


def _lengths(s):
    m = s.rows
    lengths = np.full(m, s.degree, np.int32)
    if s.family in ("tail4096", "hubs12288"):
        # Assign lengths to a pseudorandom subset without replacement.
        order = np.argsort(_raw(s, 1)(m), kind="stable")
        if s.family == "tail4096":
            lengths[order[:m//32]] = 0
            lengths[order[-max(1, m//2048):]] = 4096
        else:
            lengths[order[:m//10]] = 0
            lengths[order[m//10:m//10 + m//512]] = 256
            lengths[order[-max(1, m//4096):]] = 12288
    return lengths


def _build(s):
    m, n, b = s.rows, s.cols, s.block
    if (min(m, n, b, s.degree) <= 0 or n & (n-1) or n % b or
            not 0 <= s.shared <= s.degree or
            (b != 1 and (s.shared != s.degree or s.degree % b))):
        raise ValueError("invalid dimensions or overlap: " + s.name)
    lengths = _lengths(s)
    longest = int(lengths.max())
    if 4*longest - 3*s.shared > n or int(lengths.sum()) > np.iinfo(np.int32).max:
        raise ValueError("invalid column range or CSR size: " + s.name)
    groups = (m+3)//4
    buckets = n//b
    span = (4*longest - 3*s.shared)//b
    if s.layout == "local":
        base = np.arange(groups, dtype=np.int64) * (buckets-span+1) // groups
        stride = np.ones(groups, np.int64)
    elif s.layout == "scatter":
        base = (_raw(s, 2)(groups) % np.uint64(buckets)).astype(np.int64)
        stride = (_raw(s, 3)(groups) % np.uint64(buckets)).astype(np.int64) | 1
    else:
        raise ValueError("unknown layout")

    ptr = np.empty(m+1, np.int32)
    ptr[0] = 0
    np.cumsum(lengths, out=ptr[1:])
    index = np.empty(int(ptr[-1]), np.int32)
    for lo in range(0, m, 16384):
        hi = min(lo+16384, m)
        start, end = int(ptr[lo]), int(ptr[hi])
        row = np.repeat(np.arange(lo, hi, dtype=np.int32), lengths[lo:hi])
        j = np.arange(start, end, dtype=np.int32) - ptr[row]
        # Within a group only the first shared slots overlap. The rest
        # interleave four disjoint subsequences. Odd strides permute the
        # power-of-two bucket space and hence cannot introduce collisions.
        slot = np.where(j < s.shared, j, s.shared + 4*(j-s.shared) + row % 4)
        g = row//4
        bucket = (base[g] + (slot//b)*stride[g]) & (buckets-1)
        index[start:end] = bucket*b + slot%b

    # Assign the same nonzero dyadic weights by position in each *sorted*
    # row. This preserves the entire value buffer across matched variants.
    val = np.ones(len(index), np.float32)
    a = csr_matrix((val, index, ptr), shape=(m, n))
    a.sort_indices()
    draw = _raw(s, 4)
    for lo in range(0, len(val), 1 << 18):
        chunk = a.data[lo:lo+(1 << 18)]
        chunk[:] = (2*(draw(len(chunk)) % np.uint64(256)).astype(np.int32)-255)/256.
    a.check_format(full_check=True)
    if (not a.has_canonical_format or not np.all(a.data) or not np.isfinite(a.data).all()
            or a.dtype != np.float32 or a.indices.dtype != np.int32 or a.indptr.dtype != np.int32):
        raise ValueError("invalid CSR: " + s.name)
    return a


def _describe(phase, s, a):
    lengths = np.diff(a.indptr)
    return dict(zip(FIELDS, map(str, (phase, s.name, *a.shape, a.nnz, digest(a), s.family,
                                     s.seed, s.unit, s.layout, s.degree, s.shared, s.block,
                                     lengths.max(), (lengths == 0).sum()))))


def _read(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def _reference():
    rows = _read(MANIFEST)
    if [(r["phase"], r["matrix"]) for r in rows] != [
            (phase, s.name) for phase, specs in PARTS for s in specs]:
        raise ValueError("R6 input lock inventory mismatch")
    return rows


def _load(phase, specs, names):
    allowed = {s.name: s for s in specs}
    names = tuple(allowed) if names is None else tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(allowed):
        raise ValueError("invalid names for " + phase)
    pinned = {r["matrix"]: r for r in _reference() if r["phase"] == phase}
    for name in names:
        s = allowed[name]
        a = _build(s)
        if _describe(phase, s, a) != pinned.get(name):
            raise ValueError("input differs from R6 lock: " + name)
        yield name, a
        del a


def calibration(names=None):
    """Stream calibration CSRs. Subsets are intended for development only."""
    return _load("fit6", FIT, names)


def holdout():
    """Stream the entire synthetic evaluation cohort."""
    return _load("hold6", HOLD, None)


def _check_partition(rows):
    for key in ("matrix", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("duplicate " + key + " across phases")
    for key in ("seed", "family"):
        units = {}
        for s in FIT + HOLD:
            if units.setdefault(getattr(s, key), s.unit) != s.unit:
                raise ValueError("split R6 family or seed")
        if {getattr(s, key) for s in FIT} & {getattr(s, key) for s in HOLD}:
            raise ValueError("R6 calibration and holdout overlap")


def check():
    from .bounded import budget
    rows = _reference()
    for phase, expected in (("cal", 4), ("train", 8), ("tune", 8),
                            ("fit5", 12), ("test", 31), ("hold5", 6)):
        old = _read(HIST/(phase+"_base_matrices.csv"))
        if len(old) != expected:
            raise ValueError("R5 inventory mismatch: " + phase)
        rows.extend(old)
    _check_partition(rows)
    controls = {}
    high = 0
    for phase, specs in PARTS:
        for name, a in _load(phase, specs, None):
            s = next(s for s in specs if s.name == name)
            h = sha256(a.indptr)
            h.update(a.data)
            if controls.setdefault(s.unit, h.digest()) != h.digest():
                raise ValueError("matched input controls differ: " + name)
            high = max(high, budget(*a.shape, a.nnz, 128)["gpu_bytes"])
            print(phase, name, s.unit, *a.shape, a.nnz, flush=True)
            del a
    print(f"R6 verified: {len(FIT)} calibration + {len(HOLD)} synthetic holdout, "
          f"{len(rows)} distinct operator inputs including R5.")
    print(f"Largest k=128 device estimate {high/2**30:.3f} GiB before context, "
          "method-specific workspaces and pools. No GPU measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
