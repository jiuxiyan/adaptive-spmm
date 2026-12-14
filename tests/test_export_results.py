"""Temporary miniature fixtures only. No GPU or actual measurement files needed."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.export_results import FILES, export


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'export'
        self.folder = Path(tmp.name) / 'RTX4060_20000101T000000Z-1'
        self.full = self.folder / 'full'
        self.full.mkdir(parents=True)
        self.state = dict(
            run_id=self.folder.name, status='review', git_head=None,
            gpu='NVIDIA GeForce RTX 4060 Laptop GPU', source_sha256='a'*64,
            counts={'cal_raw.csv': 5, 'test_raw.csv': 5, 'test_matrices.csv': 1,
                    'test_events.csv': 1, 'solve_raw.csv': 5, 'projection_check.csv': 1},
            skips={'cal': 0, 'test': 0}, unconverged=0,
            events_complete=True, projections_complete=False)
        self.state_files()
        self.meta = dict(backend='cuda', rounds=5, methods=['cusparse'], public=True,
                         device=dict(device=self.state['gpu'], driver=1, cuda_runtime=1, cusparse=1),
                         widths=[1], counts=[1], matrices={'m': {}}, tol=1e-5)
        for phase in ('test', 'cal', 'solve'):
            self.write(phase+'_run.json', json.dumps(self.meta))
        for phase in ('test', 'cal'):
            self.write(phase+'_skipped.json', '[]')
            self.write(phase+'_matrices.csv', 'matrix,nnz,sha256\nm,1,' + phase)
            self.write(phase+'_raw.csv', 'matrix,k,N,method,trial,prepare_ms,call_ms,total_ms,gflops,rel,component\n'
                       + ''.join(f'm,1,1,cusparse,{i},1,1,2,2e-6,0,0\n' for i in range(5)))
            self.write(phase+'_median.csv', 'matrix,k,N,method,total_ms\nm,1,1,cusparse,2')
            self.write(phase+'_events.csv', 'matrix,k,method,device_ms\nm,1,cusparse,1')
        fields = 'matrix,rhs,method,total_ms,prepare_ms,av_ms,steps,calls,verify_ms,residual,solution_rel,'
        row = 'm,1,cusparse,3,1,1,1,1,1,0,0,'
        self.write('solve_raw.csv', fields+'trial,residuals,ok\n'
                   + ''.join(row+f'{i},[0],True\n' for i in range(5)))
        self.write('solve_median.csv', fields+'success\n'+row+'5\n')
        self.write('summary.md', self.state['gpu']+' test fixture')
        self.write('solve_trace.json', '{}')
        self.write('projection_check.csv', 'matrix,q,rhs,orthogonality,relative_to_fp64,residual_ratio\nm,1,1,0,0,1')
        for name in ('solve_comparison.csv', 'test_summary.csv',
                     'test_comparison.csv', 'debug.log', 'secret.zip', 'view.html'):
            self.write(name, 'fixture\n1\n')

    def write(self, name, text):
        (self.full / name).write_text(text, encoding='utf8')

    def state_files(self):
        (self.folder / 'status.json').write_text(json.dumps(dict(self.state, error='/home/private')))
        self.write('provenance.json', json.dumps(self.state))

    def test_review_and_no_overwrite(self):
        with redirect_stdout(io.StringIO()):
            path = export(self.folder, self.out)
        self.assertEqual(set(f.name for f in path.iterdir()), set(FILES))
        self.assertIn('review', (path / 'summary.md').read_text())
        self.assertNotIn('review', (self.full / 'summary.md').read_text())
        with self.assertRaises(FileExistsError):
            export(self.folder, self.out)

    def test_incomplete_or_wrong_gpu(self):
        for status, gpu in [('incomplete', self.state['gpu']), ('review', 'NVIDIA GeForce RTX 4080')]:
            self.state.update(status=status, gpu=gpu)
            self.state_files()
            with self.assertRaises(ValueError):
                export(self.folder, self.out)

    def test_cpu_mismatch(self):
        self.write('solve_run.json', json.dumps(dict(self.meta, backend='cpu')))
        with self.assertRaisesRegex(RuntimeError, 'CUDA'):
            export(self.folder, self.out)

    def test_private_paths_and_credentials(self):
        for value in ('/Users/name/src', r'C:\Users\name\folder', '/home/name', 'token=example'):
            self.write('solve_trace.json', json.dumps({'extra': value}))
            with self.assertRaisesRegex(ValueError, 'personal'):
                export(self.folder, self.out)
        self.assertFalse(self.out.exists())

    def test_incorrect_git_record(self):
        self.write('provenance.json', json.dumps(dict(self.state, git_head='f'*40)))
        with self.assertRaisesRegex(ValueError, 'provenance'):
            export(self.folder, self.out)

    def test_broken_timing(self):
        self.write('cal_median.csv', 'matrix,k,N,method,total_ms\nm,1,1,cusparse,999')
        with self.assertRaisesRegex(ValueError, 'median mismatch'):
            export(self.folder, self.out)
        self.assertFalse(self.out.exists())
