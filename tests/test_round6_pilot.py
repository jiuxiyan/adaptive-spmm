"""Synthetic unit fixtures only. No CUDA, downloads, or held-out measurements."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import round6_pilot as p


def fixture():
    matrices = []
    for i, spec in enumerate(p.inventory().values()):
        matrices.append(dict(**spec, probe_first_ms=2, probe_ms=1,
                             probe_samples_ms=json.dumps([1]*p.PROBES), sampled_longest=4,
                             sampled_groups=128, sampled_rows=512, sampled_items=2048,
                             sampled_union=1024 if i % 2 else 2048, overlap=1+i%2,
                             local_span=30, first_col_span=20))
    raw, events = [], []
    for name, k, m in product(p.NAMES, p.WIDTHS, p.METHODS):
        base = dict(matrix=name, k=k, method=m)
        events.append(dict(**base, device_ms=2, windows_ms='[3, 2, 1]'))
        for n, trial in product(p.COUNTS, range(p.ROUNDS)):
            prep = (1+trial)*(2 if m == 'direct_compact' else 1)
            raw.append(dict(**base, N=n, trial=trial, chosen=m, prepare_ms=prep,
                            call_ms=1, total_ms=prep+n, rel=0, component=0))
    return matrices, raw, events


class Pilot(unittest.TestCase):
    def test_calibration_grid_and_replay(self):
        matrices, raw, events = fixture()
        self.assertEqual(p.NAMES, tuple(s.name for s in p.FIT[:6]))
        self.assertEqual(p.COUNTS, (1, 8, 16, 32))
        self.assertEqual((len(raw), len(events)), (1008, 84))
        self.assertEqual(p.plan()['expected_timings'], len(raw))
        paired = p.compare(p.check_grid(raw, events), p.check_inputs(matrices))
        self.assertEqual(len(paired), 48)
        for row in paired:
            n = row['N']
            self.assertEqual(row['compact_over_sorted'], (4+n)/(2+n))
            sort = row['overlap'] == 1
            self.assertEqual(row['replay_choice'], 'sorted_wide' if sort else 'direct_compact')
            self.assertEqual(row['replay_estimate_ms'], (2 if sort else 4)+n+1)

    def test_grid_rejects_damage(self):
        _, raw, events = fixture()
        for bad, ev in [(raw[1:], events), (raw+[raw[0]], events),
                        (raw, events[1:]), (raw, events+[events[0]])]:
            with self.assertRaises(ValueError):
                p.check_grid(bad, ev)
        for change in [dict(matrix='other'), dict(component=2.1e-5), dict(rel='nan'),
                       dict(chosen='balance'), dict(total_ms=77), dict(trial=3)]:
            with self.assertRaises(ValueError):
                p.check_grid([{**raw[0], **change}]+raw[1:], events)
        for change in [dict(windows_ms='[0, 2, 3]'), dict(device_ms=1)]:
            with self.assertRaises(ValueError):
                p.check_grid(raw, [{**events[0], **change}]+events[1:])

    def test_probe_and_digest_rejected(self):
        matrices, _, _ = fixture()
        for change in [dict(sha256='0'*64), dict(matrix='other'), dict(probe_ms=2),
                       dict(probe_samples_ms='[]'), dict(overlap=1.1), dict(sampled_groups=129),
                       dict(sampled_longest=100), dict(sampled_items=32768), dict(local_span='nan')]:
            with self.assertRaises(ValueError):
                p.check_inputs([{**matrices[0], **change}]+matrices[1:])

    def test_outputs_are_pilot_only(self):
        matrices, raw, events = fixture()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for tag, rows in [('matrices',matrices), ('raw',raw), ('events',events)]:
                p.write_rows(folder/f'pilot_{tag}.csv', rows)
            skips = folder/'pilot_skipped.json'
            skips.write_text('[{}]')
            with self.assertRaisesRegex(ValueError, 'skips'):
                p.audit(folder)
            skips.write_text('[]')
            self.assertEqual(p.audit(folder), dict(timings=1008, events=84, groups=48, skips=0))
            self.assertIn('不能作为 V6 实测', (folder/'summary.md').read_text(encoding='utf8'))
            self.assertEqual(len(p.read(folder/'probe_comparison.csv')), 48)

    def test_device_and_data_boundary(self):
        gpu = Mock()
        gpu.name = 'cuda'
        with TemporaryDirectory() as tmp, patch('spmm.cuda_backend.CUDA', return_value=gpu), \
                patch.object(p, 'revision', return_value=dict(dirty=False)), \
                patch.object(p.probe_v6, 'warmup'), patch.object(p, 'calibration') as inputs, \
                patch.object(p.bounded, 'run') as measure:
            folder = Path(tmp)
            gpu.metadata.return_value = dict(device='NVIDIA GeForce RTX 4060 Ti')
            with self.assertRaises(RuntimeError):
                p.run(folder)
            measure.assert_not_called()
            gpu.metadata.return_value = dict(device='NVIDIA GeForce RTX 4060 Laptop GPU')
            (folder/'pilot_skipped.json').write_text('[{}]')
            with self.assertRaisesRegex(ValueError, 'skips'):
                p.run(folder)
            inputs.assert_called_once_with(names=p.NAMES)
            measure.assert_called_once_with(gpu, folder, 'pilot', 3, (64, 128), (1, 8, 16, 32),
                                            False, p.METHODS, inputs.return_value, p.EVENTS,
                                            adaptive=(), extra_features=p.measure_probe)
            state = json.loads((folder/'status.json').read_text())
            self.assertTrue(state['pilot_only'])
            self.assertEqual(state['status'], 'incomplete')
