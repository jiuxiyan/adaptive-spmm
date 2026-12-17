"""Two new SNAP evaluation graphs, excluded from calibration and development.

python3 -m spmm.round6_public  # fetch missing cache entries and check both hashes
Sources: https://snap.stanford.edu/data/web-Stanford.html
         https://snap.stanford.edu/data/com-Youtube.html
"""
import argparse
import csv
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.sparse import csr_matrix

from .cpu_backend import canonical
from .experiment import digest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/public'
MANIFEST = ROOT / 'docs/round6/public.csv'
SNAP = 'https://snap.stanford.edu/data/'
# URL, source node and edge counts, expand each undirected edge into both arcs.
SOURCES = {
    'web-Stanford': (SNAP+'web-Stanford.txt.gz', 281903, 2312497, False),
    'com-youtube': (SNAP+'bigdata/communities/com-youtube.ungraph.txt.gz', 1134890, 2987624, True),
}
NAMES = tuple(SOURCES)
FIELDS = ('phase', 'matrix', 'rows', 'cols', 'nnz', 'sha256', 'longest', 'empty_rows',
          'url', 'source_edges', 'orientation', 'source_bytes', 'source_sha256')


def _build(name, raw):
    _, nodes, count, undirected = SOURCES[name]
    with gzip.GzipFile(fileobj=BytesIO(raw), mode='rb') as f:
        edges = np.loadtxt(f, dtype=np.int64, ndmin=2)
    if edges.shape != (count, 2) or edges.min() < 0:
        raise ValueError(f'{name}: unexpected edge list')
    # Include nodes that occur only as destinations. Compact both axes with
    # the same ascending map. Stanford retains its original direction and loops.
    ids, positions = np.unique(edges.ravel(), return_inverse=True)
    if len(ids) != nodes:
        raise ValueError(f'{name}: unexpected node count')
    src, dst = positions.astype(np.int32).reshape(-1, 2).T
    del positions, ids, edges
    if undirected:
        if (src == dst).any():
            raise ValueError(f'{name}: unexpected loop')
        src, dst = np.concatenate((src, dst)), np.concatenate((dst, src))
    a = csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(nodes, nodes))
    if a.nnz != len(src) or not np.all(a.data == 1):
        raise ValueError(f'{name}: duplicate edges, including reversed undirected edges')
    return canonical(a)


def _load(name, expected=None):
    url, _, count, undirected = SOURCES[name]
    path = CACHE / url.rsplit('/', 1)[1]
    cached = path.exists()
    limit = 64 * 1024**2 if expected is None else int(expected['source_bytes'])
    if not 0 < limit <= 64 * 1024**2:
        raise ValueError(f'{name}: invalid compressed size')
    with (path.open('rb') if cached else urlopen(url, timeout=180)) as f:
        raw = f.read(limit + 1)
    checksum = sha256(raw).hexdigest()
    if len(raw) > limit or (expected is not None and
                            (len(raw) != limit or checksum != expected['source_sha256'])):
        raise ValueError(f'{name}: compressed size or SHA-256 mismatch')
    a = _build(name, raw)
    lengths = np.diff(a.indptr)
    info = ('public6', name, *a.shape, a.nnz, digest(a), lengths.max(), (lengths == 0).sum(),
            url, count, 'symmetric' if undirected else 'directed', len(raw), checksum)
    row = dict(zip(FIELDS, map(str, info)))
    if expected is not None and row != expected:
        raise ValueError(f'{name}: canonical CSR or source metadata mismatch')
    if not cached:
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            staging.write_bytes(raw)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    return row, a


def pin():
    """Initial dataset preparation only. Never overwrite a committed lock."""
    if MANIFEST.exists():
        raise FileExistsError(f'Public lock already exists: {MANIFEST}')
    rows = [_load(name)[0] for name in NAMES]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    """Yield one locked evaluation matrix at a time, in the registered order."""
    with MANIFEST.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if tuple(reader.fieldnames or ()) != FIELDS or tuple(r['matrix'] for r in rows) != NAMES:
        raise ValueError('Unexpected R6 public inventory')
    for row in rows:
        _, a = _load(row['matrix'], row)
        yield row['matrix'], a
        del a


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pin', action='store_true', help='One-time creation, refuses an existing lock')
    if cli.parse_args().pin:
        pin()
    for matrix, graph in inputs():
        print(matrix, *graph.shape, graph.nnz, digest(graph), flush=True)
        del graph
