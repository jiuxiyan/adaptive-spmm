"""Small in-memory timings exercise aggregation only, never GPU performance."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from spmm.round2_report import summarize


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class Round2SummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.meta = dict(backend='cpu', device={'system':'local'}, rounds=3)
        self.ops, self.main, self.diag = [], [], []
        for name, speed in [('cora', 2), ('bcsstk18', 8)]:
            for t in range(3):
                for method, total in [('adaptive_v2', 1), ('adaptive', speed), ('csr', 3)]:
                    if name == 'cora' and method == 'csr' and t == 2:
                        continue
                    self.ops.append(dict(matrix=name, k=4, N=8, method=method,
                                         trial=t, chosen='csr', total_ms=total))
                for backend in ('csr', 'adaptive_v2'):
                    for mode in ('svd', 'qr'):
                        active = backend == 'adaptive_v2'
                        row = dict(matrix=name, rhs=4, method=backend+':'+mode,
                                   trial=t, steps=2, ok=True, residual=1e-6,
                                   total_ms=120 if mode == 'svd' else 60,
                                   prepare_ms=(1,10,10)[t] if active else 6,
                                   av_ms=(10,1,10)[t] if active else 16)
                        if not active and name == 'cora' and t == 1 and mode == 'qr':
                            row.update(ok=False, residual=1e-3)
                        self.main.append(row)
                        if t == 0:
                            self.diag.append(dict(row, ls_ms=12 if mode == 'svd' else 3,
                                                  total_ms=5000))
        self.run_summary()

    def run_summary(self):
        (self.folder/'test_run.json').write_text(json.dumps(self.meta))
        csv_write(self.folder/'test_raw.csv', self.ops)
        csv_write(self.folder/'solve_raw.csv', self.main)
        csv_write(self.folder/'solve_diagnostics.csv', self.diag)
        summarize(self.folder)
        self.a = {(r['scope'], r['baseline']): r for r in read(self.folder/'round2_operators.csv')}
        self.s = {(r['scope'], r['baseline'], r['candidate'], r['metric']): r
                  for r in read(self.folder/'round2_solvers.csv')}

    def test_coverage_and_clusters(self):
        for scope, expected in [('legacy', 2), ('holdout', 8), ('public', 4), ('multi_N8', 4)]:
            self.assertAlmostEqual(float(self.a[scope,'adaptive']['speedup']), expected)
        self.assertEqual(self.a['multi','csr']['matched'], '1')
        self.assertEqual(self.a['multi','csr']['missing'], '1')
        self.assertEqual(self.a['multi','csr']['ci_low'], '')
        self.assertEqual(self.a['multi','adaptive']['ci_low'], '2.000000')
        self.assertEqual(self.a['multi','adaptive']['ci_high'], '8.000000')
        self.assertIn('CPU', (self.folder/'summary.md').read_text())
        before = (self.folder/'round2_operators.csv').read_bytes()
        self.ops.reverse()
        self.run_summary()
        self.assertEqual(before, (self.folder/'round2_operators.csv').read_bytes())

    def test_diagnostics_failures_and_trial_sums(self):
        pair = ('multi', 'adaptive_v2:svd', 'adaptive_v2:qr')
        self.assertEqual(float(self.s[pair+('total_ms',)]['speedup']), 2)
        self.assertEqual(float(self.s[pair+('ls_ms',)]['speedup']), 4)
        data = self.s['multi', 'csr:qr', 'adaptive_v2:qr', 'plan_av_ms']
        self.assertEqual(data['eligible'], '2')
        self.assertEqual(data['matched'], '1')
        self.assertEqual(data['failed'], '1')
        # median([6+16]*3) / median([1+10,10+1,10+10]) = 2.
        self.assertEqual(float(data['speedup']), 2)
        for row in self.main:
            row.update(ok=False)
        self.run_summary()
        self.assertEqual(self.s[pair+('total_ms',)]['speedup'], '')
        self.assertEqual(self.s[pair+('total_ms',)]['failed'], '2')

    def test_smoke_protocol(self):
        self.meta['public'] = False
        self.main = [r for r in self.main if r['trial'] == 0]
        self.run_summary()
        row = self.s['multi', 'adaptive_v2:svd', 'adaptive_v2:qr', 'total_ms']
        self.assertEqual(row['matched'], '2')
        self.assertIn('试跑', (self.folder/'summary.md').read_text())

    def test_duplicate_measurements(self):
        self.ops.append(self.ops[0])
        with self.assertRaisesRegex(ValueError, 'Duplicate trial'):
            self.run_summary()


if __name__ == '__main__':
    unittest.main()
