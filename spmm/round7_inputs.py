"""SuiteSparse public7 holdouts. Default: print the size plan, no I/O or GPU.

--pin creates the first lock. --fetch restores missing files against the lock.
--verify and inputs() read only cached archives. --extra selects a separate
supplement, never a substitute for a missing primary input.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
from scipy.io import mminfo, mmread

from .bounded import budget
from .cpu_backend import canonical
from .experiment import digest


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/public/round7"
MANIFEST = ROOT / "docs/round7/public7.json"
SUPPLEMENT = ROOT / "docs/round7/public7_extra.json"
WIDTHS = (4, 16, 32, 64)
STRESS = (128,)
MiB = 1 << 20
ARCHIVE_LIMIT = 512 * MiB
MTX_LIMIT = 1536 * MiB


class Spec(NamedTuple):
    group: str
    matrix_id: int
    order: int
    nonzeros: int
    explicit_zeros: int
    field: str


SOURCES = {
    "Freescale2": Spec("Freescale", 2662, 2999349, 14313235, 8729442, "real"),
    "wikipedia-20061104": Spec("Gleich", 1845, 3148440, 39383235, 0, "pattern"),
    "Freescale1": Spec("Freescale", 2216, 3428755, 17052626, 1867721, "real"),
}
NAMES = ("Freescale2", "wikipedia-20061104")
EXTRA = ("Freescale1",)


def url(name):
    return f"https://sparse.tamu.edu/MM/{SOURCES[name].group}/{name}.tar.gz"


def plan(extra=False):
    """Model bytes, not measurements. Includes two in-flight outputs in core."""
    for name in EXTRA if extra else NAMES:
        spec = SOURCES[name]
        m, nz = spec.order, spec.nonzeros
        csr = 4*(m+1) + 8*nz
        for k in WIDTHS + STRESS:
            model = budget(m, m, nz, k)
            yield dict(matrix=name, k=k,
                       scope="stress" if k in STRESS else ("public7_extra" if extra else "public7"),
                       rows=m, cols=m, nnz=nz, csr_bytes=csr, gpu_core_bytes=csr+16*m*k,
                       gpu_model_bytes=model["gpu_bytes"],
                       host_model_bytes=csr+model["host_bytes"], url=url(name))


def _checksum(path):
    h = sha256()
    if not 0 < path.stat().st_size <= ARCHIVE_LIMIT:
        raise ValueError(f"{path.name}: invalid archive size")
    with path.open("rb") as f:
        for block in iter(lambda: f.read(MiB), b""):
            h.update(block)
    return h.hexdigest()


def _read_matrix(name, path):
    """Read only the named regular member. Never extract tar paths."""
    spec = SOURCES[name]
    with tarfile.open(path, "r|gz") as archive, NamedTemporaryFile(
            suffix=".mtx", dir=path.parent) as tmp:
        for item in archive:
            if item.name != f"{name}/{name}.mtx":
                if item.isdir():
                    continue
                raise ValueError(f"{name}: unexpected first archive member")
            if not item.isfile() or item.issparse() or not 0 < item.size <= MTX_LIMIT:
                raise ValueError(f"{name}: invalid Matrix Market member")
            with archive.extractfile(item) as f:
                shutil.copyfileobj(f, tmp, length=MiB)
            tmp.flush()
            if tmp.tell() != item.size:
                raise ValueError(f"{name}: truncated Matrix Market member")
            break
        else:
            raise ValueError(f"{name}: missing Matrix Market member")
        count = spec.nonzeros + spec.explicit_zeros
        if mminfo(tmp.name) != (spec.order, spec.order, count, "coordinate",
                                 spec.field, "general"):
            raise ValueError(f"{name}: Matrix Market header differs from registered input")
        source = mmread(tmp.name)
    if source.nnz != count or np.count_nonzero(source.data) != spec.nonzeros:
        raise ValueError(f"{name}: wrong number of nonzeros or explicit zeros")
    source = source.tocsr()
    if source.nnz != count or not np.isfinite(source.data).all():
        raise ValueError(f"{name}: duplicate coordinates or nonfinite data")
    source.eliminate_zeros()
    a = canonical(source)
    # Account explicitly for true nonzeros lost when storing the source as FP32.
    underflow = int(np.count_nonzero(source.data.astype(np.float32) == 0))
    if a.nnz != spec.nonzeros - underflow or a.nnz == 0:
        raise ValueError(f"{name}: unexplained change in FP32 nnz")
    return a, underflow


def _load(name, expected=None, fetch=False):
    path = CACHE / (name + ".tar.gz")
    if not path.is_file() and not fetch:
        raise FileNotFoundError(f"{name}: missing cached archive, run --fetch")
    staging = None
    try:
        if not path.is_file():
            CACHE.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                staging = Path(tmp.name)
            subprocess.run(["curl", "--disable", "--fail", "--silent", "--show-error",
                            "--location", "--proto", "=https", "--proto-redir", "=https",
                            "--max-time", "900", "--max-filesize", str(ARCHIVE_LIMIT),
                            "--output", str(staging), url(name)], check=True)
        file = staging or path
        checksum = _checksum(file)
        if expected is not None and checksum != expected["source_sha256"]:
            raise ValueError(f"{name}: archive SHA-256 mismatch")
        a, lost = _read_matrix(name, file)
        row = dict(phase="public7_extra" if name in EXTRA else "public7",
                   matrix=name, **SOURCES[name]._asdict(),
                   url=url(name), source_bytes=file.stat().st_size, source_sha256=checksum,
                   rows=a.shape[0], cols=a.shape[1], nnz=int(a.nnz), fp32_underflow=lost,
                   sha256=digest(a))
        if expected is not None and row != expected:
            raise ValueError(f"{name}: metadata or canonical CSR mismatch")
        if staging:
            staging.replace(path)
        return row, a
    finally:
        if staging:
            staging.unlink(missing_ok=True)


def pin(extra=False):
    """First acquisition only. Never overwrite an existing lock."""
    path = SUPPLEMENT if extra else MANIFEST
    if path.exists():
        raise FileExistsError(path)
    rows = [_load(name, fetch=True)[0] for name in (EXTRA if extra else NAMES)]
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)
        f.write("\n")
    return rows


def inputs(extra=False, fetch=False):
    """Yield (name, canonical CSR) one at a time in frozen order."""
    path = SUPPLEMENT if extra else MANIFEST
    rows = json.loads(path.read_text(encoding="utf8"))
    if tuple(row["matrix"] for row in rows) != (EXTRA if extra else NAMES):
        raise ValueError("unexpected public7 inventory or order")
    for row in rows:
        name = row["matrix"]
        _, a = _load(name, expected=row, fetch=fetch)
        yield name, a
        del a


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    for flag in ("--pin", "--fetch", "--verify"):
        action.add_argument(flag, action="store_true")
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    if args.pin:
        print(json.dumps(pin(args.extra), indent=2))
    elif args.fetch or args.verify:
        for matrix, graph in inputs(args.extra, args.fetch):
            print(matrix, *graph.shape, graph.nnz, digest(graph), flush=True)
            del graph
    else:
        print(json.dumps(list(plan(args.extra)), indent=2))
