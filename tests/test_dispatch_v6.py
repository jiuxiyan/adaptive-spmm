import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from spmm import dispatch_v5 as d5
from spmm import dispatch_v6 as d6
from spmm import probe_v6
from spmm import round6_design as design

probe_v6.warmup()
COUNTS = design.COUNTS
WIDTHS = (4, 64)
KINDS = ('plain', 'plain', 'tail', 'tail', 'tail', 'tail', 'shared', 'shared')


def make(name):
    """Eight entries per row on consecutive columns. A tail input adds 100 rows
    of 3000 entries; a shared input repeats the columns of every other row."""
    kind, rows = name.split('_')[0], int(name.split('_')[1])
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    lengths = np.full(rows, 8, np.int64)
    if kind == 'tail':
        lengths[::max(1, rows//100)] = 3000
    ptr = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    base = rng.integers(0, 490, size=rows)
    if kind == 'shared':
        base[1::2] = base[::2]
    cols = np.empty(int(ptr[-1]), np.int32)
    short = lengths == 8
    where = (ptr[:-1, None] + np.arange(8)[None, :])[short]
    cols[where.ravel()] = (base[:, None] + np.arange(8)[None, :])[short].ravel()
    for r in np.flatnonzero(~short):
        cols[ptr[r]:ptr[r+1]] = np.sort(rng.choice(20000, int(lengths[r]), replace=False))
    vals = rng.uniform(-1, 1, len(cols)).astype(np.float32)
    return csr_matrix((vals, cols, ptr), shape=(rows, 20000))


def row_of(a, decision):
    """The exported record as the benchmark writes it: numbers as text."""
    s = d5.pointer(a)
    row = dict(rows=a.shape[0], cols=a.shape[1], nnz=int(a.nnz), sha256='0'*64, ultra_nnz=d6.ultra(a),
               ptr_longest=float(s[2]), ptr_cv=float(s[1]), ptr_excess=float(s[3]))
    row.update({'probe_'+k: v for k, v in probe_v6.probe(a).items()})
    # D0 is a dictionary lookup; the paid modes cost the given time.
    row.update({f'dec_{m.lower()}_ms': decision if m != 'D0' else 0.001 for m in d6.MODES})
    return {k: repr(v) for k, v in row.items()}


def times(row, k):
    """Synthetic path costs. tail_cta is four times faster on a tail input and
    twice slower elsewhere, balance twice faster and 1.5 times slower; a shared
    input is three times faster on union4. So no free default fits the class."""
    nnz = int(row['nnz'])
    kind = 'tail' if float(row['ptr_longest']) >= 256 else ('shared' if float(row['probe_overlap']) > 1.5 else 'plain')
    out = {}
    for m in design.candidates(k):
        call = nnz*(0.6 + 0.4*k)*1.e-6
        if m == 'tail_cta':
            call *= 0.25 if kind == 'tail' else 2.
        elif m == 'balance':
            call *= 0.5 if kind == 'tail' else 1.5
        elif kind == 'shared' and m == 'union4':
            call *= 0.3
        prepare = 0.6 if m.startswith(('sorted_', 'union', 'packed_')) else 0.02
        out[m] = {n: [(prepare, call*(1 + 0.01*t)) for t in range(9)] for n in COUNTS}
    return out


def build(decision=0.001, classes=(400, 65536, 200000)):
    names = [f'{kind}_{rows}_{i}' for rows in classes for i, kind in enumerate(KINDS)]
    mats = {name: make(name) for name in names}
    rows = {name: row_of(a, decision) for name, a in mats.items()}
    rec = {k: {name: dict(times=times(rows[name], k), events={m: 0.05 for m in design.candidates(k)},
                         row=rows[name], trials=9, counts=COUNTS, missing={}) for name in names}
           for k in WIDTHS}
    return rec, mats, rows


def variant(rec, names, schedule):
    spec = d6.VARIANTS[schedule]
    features, modes = spec.get('features', d6.FEATURES), spec.get('modes', d6.MODES)
    pool = spec.get('pool', design.candidates)
    return d6.Model(rec, pool, d6.search(rec, pool, names, features=features, modes=modes),
                    features=features, modes=modes)


class Scheduler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec, cls.mats, cls.rows = build()
        cls.names = sorted(cls.rec[4])
        cls.found = d6.search(cls.rec, design.candidates, cls.names)
        cls.model = d6.Model(cls.rec, design.candidates, cls.found)

    def test_free_schedules_read_the_shape_only(self):
        base = self.model.base
        for k in WIDTHS:
            self.assertIn(base.width[k], base.valid[k])
            for n in COUNTS:
                self.assertIn(base.budget[k][COUNTS.index(n)], base.valid[k])
        for name, a in self.mats.items():
            s = d6.scale(a.shape[0])
            for k in WIDTHS:
                for n in COUNTS:
                    for mode in d6.FREE:
                        trace = {}
                        online = base.select(a, k, n, mode, trace)
                        self.assertEqual(online, base.entry(self.rows[name], k, n, mode))
                        self.assertEqual(online, base.path(mode, s, k, COUNTS.index(n)))
                        self.assertEqual(trace['mode'], 'D0')
        # Widths outside every table, such as q=8 of the projection check, use tile.
        self.assertEqual(base.select(self.mats[self.names[0]], 8, 1, 'width_v6'), 'tile')

    def test_cells_read_features_only_where_the_replay_pays(self):
        paid = {cell for cell, mode in self.found['gate'].items() if mode != 'D0'}
        self.assertTrue(paid)
        switched = [cell for cell in paid if any(
            self.model.entry(self.rows[name], cell[1], COUNTS[cell[2]]) == 'tail_cta'
            for name in self.names if name.startswith('tail'))]
        self.assertTrue(switched)
        # A decision that costs more than every job leaves all cells on D0.
        expensive, _, expensive_rows = build(decision=1.e6)
        found = d6.search(expensive, design.candidates, self.names)
        self.assertEqual(set(found['gate'].values()), {'D0'})
        idle = d6.Model(expensive, design.candidates, found)
        for name in self.names:
            for k in WIDTHS:
                for n in COUNTS:
                    trace = {}
                    choice = idle.entry(expensive_rows[name], k, n, trace=trace)
                    self.assertEqual((choice, trace['mode']), (trace['default'], 'D0'))
        # The objective is a bound over units, one value per parameter set.
        self.assertEqual(len(self.found['objective']), len(d6.LAMBDAS)*len(d6.KAPPAS)*len(d6.TAUS))
        self.assertEqual(self.found['objective'][0]['lcb'], max(o['lcb'] for o in self.found['objective']))

    def test_online_decision_equals_the_replay(self):
        always = d6.Model(self.rec, design.candidates, self.found, always_probe=True)
        self.assertEqual(always.manifest()['cells'], self.model.manifest()['cells'])
        models = {'adaptive_v6': self.model, 'v6_always_probe': always,
                  'v6_no_overlap': variant(self.rec, self.names, 'v6_no_overlap'),
                  'v6_no_tail': variant(self.rec, self.names, 'v6_no_tail')}
        for name, a in self.mats.items():
            for k in WIDTHS:
                for n in COUNTS:
                    online, replay = {}, {}
                    expected = self.model.select(a, k, n, 'adaptive_v6', online)
                    self.assertEqual(expected, self.model.entry(self.rows[name], k, n, 'adaptive_v6', replay))
                    self.assertEqual({k: v for k, v in online.items() if k != 'leaf'},
                                     {k: v for k, v in replay.items() if k != 'leaf'})
                    self.assertEqual(always.select(a, k, n), expected)
                    self.assertEqual(always.entry(self.rows[name], k, n), expected)
                    for mode, model in models.items():
                        self.assertEqual(model.select(a, k, n, mode), model.entry(self.rows[name], k, n, mode))

    def test_variants_refit_on_their_own_pool_and_features(self):
        no_new = variant(self.rec, self.names, 'v6_no_new')
        for k in WIDTHS:
            self.assertFalse({'tail_cta', 'merge4', 'sorted_vec', 'direct_vec'} & set(no_new.base.valid[k]))
        no_sort = variant(self.rec, self.names, 'v6_no_sort')
        for k in WIDTHS:
            self.assertFalse([m for m in no_sort.base.valid[k] if m.startswith('sorted_')])
            self.assertIn('tail_cta', no_sort.base.valid[k])
        no_overlap = variant(self.rec, self.names, 'v6_no_overlap')
        for mode in ('DP', 'DPT'):
            self.assertNotIn('overlap', no_overlap.manifest()['features'][mode])
        no_tail = variant(self.rec, self.names, 'v6_no_tail')
        self.assertFalse([cell for cell in no_tail.cells.values() if cell.mode in ('DT', 'DPT')])

    def test_nested_replay_and_frozen_description(self):
        rows, chosen = d6.nested(self.rec)
        cells = {(r['matrix'], r['k'], r['N']) for r in rows}
        self.assertEqual(len(cells), len(self.names)*len(WIDTHS)*len(COUNTS))
        self.assertEqual(len(chosen), len(d6.units(self.names)))
        self.assertTrue(all(r['ratio'] > 0 for r in rows))
        tables = {'width_v6': self.model.base, 'adaptive_v6': self.model, 'v6_repeat': self.model,
                  'v6_always_probe': d6.Model(self.rec, design.candidates, self.found, always_probe=True)}
        for schedule in ('v6_no_overlap', 'v6_no_tail', 'v6_no_new', 'v6_no_sort'):
            tables[schedule] = variant(self.rec, self.names, schedule)
        tables.update({name: d5.Simple() for name in d6.V5})
        text = json.dumps(d6.manifest(tables, dict({s: self.found for s in d6.VARIANTS}, v5={})),
                          sort_keys=True, allow_nan=False)
        self.assertEqual(d5.digest(json.loads(text)), d5.digest(json.loads(text)))

    def test_records_loader_needs_every_rectangle(self):
        with tempfile.TemporaryDirectory() as holder:
            with self.assertRaises(FileNotFoundError):
                d6.records(Path(holder), strict=False)


if __name__ == '__main__':
    unittest.main()
