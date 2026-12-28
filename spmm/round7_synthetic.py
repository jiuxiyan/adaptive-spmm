"""R7 calibration and independent synthetic checks. No GPU, external data or scores."""
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from .experiment import digest

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "docs/round7/synthetic.csv"


class Spec(NamedTuple):
    name: str
    rows: int
    cols: int
    kind: str
    seed: int
    # paired layouts share row lengths and values, never split across folds
    share: bool = False

    @property
    def unit(self):
        return f"{self.kind}_{self.seed}"


FIT = (
    Spec("fit7_spikes", 8191, 16384, "spikes", 7101),
    Spec("fit7_geometric", 24593, 32768, "geometric", 7102),
    Spec("fit7_cluster", 40961, 65536, "cluster", 7103),
    Spec("fit7_stairs", 61439, 131072, "stairs", 7104),
    Spec("fit7_mid", 131071, 262144, "medium", 7105),
    Spec("fit7_mid_shared", 131071, 262144, "medium", 7105, True),
    Spec("fit7_ultra", 1500007, 2097152, "ultra", 7106),
    Spec("fit7_ultra_shared", 1500007, 2097152, "ultra", 7106, True),
)
HOLD = (
    Spec("hold7_pulse", 32749, 65536, "pulse", 7501),
    Spec("hold7_bands", 57347, 131072, "bands", 7502),
    Spec("hold7_irregular", 173003, 262144, "irregular", 7503),
    Spec("hold7_irregular_shared", 173003, 262144, "irregular", 7503, True),
    Spec("hold7_bursts", 786433, 1048576, "bursts", 7504),
    Spec("hold7_bursts_shared", 786433, 1048576, "bursts", 7504, True),
)


def units(specs):
    return tuple(tuple(s.name for s in specs if s.unit == u)
                 for u in dict.fromkeys(s.unit for s in specs))


def build(s):
    # PCG raw streams, power-of-two column domain and odd strides make the
    # structure deterministic. Four rows either reuse a prefix or interleave.
    m, n = s.rows, s.cols
    draw = np.random.PCG64([s.seed, 1]).random_raw
    d = (draw(m) % 7).astype(np.int32) + 1
    d[::37] = 0
    order = np.argsort(draw(m), kind="stable")
    if s.kind == "spikes":
        d[order[:8]] = 3072
    elif s.kind == "geometric":
        for i in range(5):
            d[order[2**i-1:2**(i+1)-1]] = 6144 >> i
    elif s.kind == "cluster":
        d[m//3:m//3+64] = 1024
    elif s.kind == "stairs":
        d[order[:160]] = np.repeat([256, 512, 1024, 2048], 40)
    elif s.kind == "medium":
        d[order[:m//80]] = 96
    elif s.kind == "ultra":
        d[order[:48]] = 32768
    elif s.kind == "pulse":
        d[11::997] = 1536
    elif s.kind == "bands":
        d[order[:96]] = np.tile([257, 1023, 4097], 32)
    elif s.kind == "irregular":
        d[order[:m//7]] = 43
    elif s.kind == "bursts":
        d[order[:96]] = 8193
        d[order[96:384]] = 511
    else:
        raise ValueError(s.kind)
    if n & (n-1) or 4*d.max() > n or d.sum() > np.iinfo(np.int32).max:
        raise ValueError("invalid CSR dimensions")
    ptr = np.empty(m+1, np.int32)
    ptr[0] = 0
    np.cumsum(d, out=ptr[1:])
    col = np.empty(int(ptr[-1]), np.int32)
    base = (draw((m+3)//4) % n).astype(np.int64)
    stride = (draw(len(base)) % n).astype(np.int64) | 1
    for lo in range(0, m, 16384):
        hi = min(m, lo+16384)
        row = np.repeat(np.arange(lo, hi, dtype=np.int32), d[lo:hi])
        j = np.arange(ptr[lo], ptr[hi], dtype=np.int32) - ptr[row]
        slot = j if s.share else 4*j + row%4
        col[ptr[lo]:ptr[hi]] = (base[row//4] + slot*stride[row//4]) & (n-1)
    a = csr_matrix((np.ones(len(col), np.float32), col, ptr), shape=(m, n))
    a.sort_indices()
    for start in range(0, a.nnz, 262144):
        v = a.data[start:start+262144]
        v[:] = (2*(draw(len(v)) % 256).astype(np.int32)-255)/256.
    if not a.has_canonical_format or a.indptr.dtype != np.int32 or a.indices.dtype != np.int32:
        raise ValueError("invalid structure")
    return a


def describe(s, a):
    d = np.diff(a.indptr)
    return dict(phase="fit7" if s in FIT else "hold7", matrix=s.name, unit=s.unit,
                rows=s.rows, cols=s.cols, nnz=a.nnz, longest=int(d.max()),
                tail=int(d.max() >= 256 and d.std() >= 1.5*d.mean()), sha256=digest(a))


def manifest():
    with LOCK.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    if ([(r["phase"], r["matrix"], r["unit"]) for r in rows] !=
            [("fit7" if s in FIT else "hold7", s.name, s.unit) for s in FIT+HOLD]
            or len({r["sha256"] for r in rows}) != len(rows)):
        raise ValueError("incorrect synthetic inventory")
    return {r["matrix"]: r for r in rows}


def inputs(phase):
    records = manifest()
    for s in {"fit7": FIT, "hold7": HOLD}[phase]:
        a = build(s)
        if {k: str(v) for k, v in describe(s, a).items()} != records[s.name]:
            raise ValueError("input differs from lock: "+s.name)
        yield s.name, a
        del a


if __name__ == "__main__":
    for part in ("fit7", "hold7"):
        for name, a in inputs(part):
            print(json.dumps([part, name, list(a.shape), a.nnz]))
            del a
