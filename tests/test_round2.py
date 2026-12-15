"""Local checks for calibration isolation, classification and crossed timings."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from scipy import sparse

from spmm import dispatch_v2 as d, experiment, round2
from spmm.cpu_backend import native, analyze, canonical, CPU
from spmm.datasets import calibration, grid
from spmm.round2_verify import event_check, needs_review
from spmm.stats import read
from verify import check_solver, check_phase


class Policies(unittest.TestCase):
    def setUp(self):
        self.samples=dict(calibration())

    @staticmethod
    def trials(prep, call):
        return {i:(prep,x) for i,x in enumerate(call)}

    def test_shared_upload_and_dispersion(self):
        costs={'csr':self.trials(.01,[.050]*5),'csr4':self.trials(.9,[.047]*5)}
        # A large apparent preparation difference must not bias the sister kernels.
        self.assertEqual(d.decide(costs,'cal_random',64,32,True),'csr4')
        costs['csr4']=self.trials(.1,[.07,.02,.08,.021,.04])
        self.assertEqual(d.decide(costs,'cal_random',16,32,True),'csr')
        costs['csr4']=self.trials(.1,[.01]*5)
        self.assertEqual(d.decide(costs,'cal_random',16,32,True),'csr4')
        costs['csr4'].pop(2)
        self.assertEqual(d.decide(costs,'cal_random',16,32,True),'csr')

    def test_conversion_break_even_and_warp_ablation(self):
        costs={'csr':self.trials(.05,[.05]*5),'split':self.trials(.50,[.02]*5)}
        self.assertEqual(d.decide(costs,'cal_hubs',4,8,False),'csr')
        self.assertEqual(d.decide(costs,'cal_hubs',4,32,False),'split')
        costs['warp_row']=self.trials(.05,[.009]*5)
        self.assertEqual(d.decide(costs,'cal_hubs',4,32,True),'warp_row')
        self.assertEqual(d.decide(costs,'cal_hubs',4,32,False),'split')

    def test_classification_and_scan_elision(self):
        routes=d.Routes({})
        for a in self.samples.values():
            f=analyze(a)
            self.assertEqual(bool(native().heavy_rows(a.shape[0],a.indptr.ctypes.data)),
                             f['cv']>=1.5 and f['longest']>=256)
        a=self.samples['cal_hubs']
        with patch.object(d,'native',side_effect=AssertionError('unneeded scan')):
            routes.table[16,8]=('csr',)*4
            self.assertEqual(routes.select(a,16,8),'csr')
            routes.table[16,8]=('csr','csr','split','csr')
            self.assertEqual(routes.select(a,16,None),'csr')
            self.assertEqual(routes.select(a,16,4),'csr')
            self.assertEqual(routes.select(a,64,1),'csr4')
            self.assertEqual(routes.select(a,13,8),'csr')
        with patch.object(d,'analyze',side_effect=AssertionError('unneeded block scan')):
            self.assertEqual(routes.select(a,16,8),'split')
        routes.table[16,8]=('csr','csr','split','bsr')
        self.assertEqual(routes.select(self.samples['cal_clumps'],16,8),'bsr')
        self.assertEqual(routes.select(self.samples['cal_tiny'],16,8),'csr')
        with self.assertRaises(ValueError):
            routes.select(a,16,0)

    def test_profile_only_reads_calibration(self):
        source=round2.FIRST
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'cal_raw.csv').write_bytes((source/'cal_raw.csv').read_bytes())
            (p/'test_raw.csv').write_text('must never be parsed')
            self.assertEqual(d.calibrated(p).manifest(),d.calibrated(source).manifest())

    def test_cpu_crossed_and_metadata(self):
        a=canonical(grid(6)+2*sparse.eye(36))
        cpu=CPU()
        cpu.routes=cpu.routes_without_warp=d.Routes({})
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            experiment.run(cpu,path,'test',3,(4,),(1,8),False,methods=('adaptive_v2','v2_no_warp','width_only','csr'),
                           inputs=[('tiny',a)])
            self.assertEqual(len(check_phase(path,'test')),1)
            round2.measure_solvers(cpu,path,[('tiny',a,'jacobi')],(4,),
                ('csr:svd','csr:qr','adaptive_v2:svd','adaptive_v2:qr'),3,1)
            check_solver(path)
            self.assertTrue(all('ls_ms' not in r for r in read(path/'solve_raw.csv')))
            self.assertEqual(len(read(path/'solve_diagnostics.csv')),4)
            from spmm.round2_report import summarize
            summarize(path)
            self.assertIn('CPU',(path/'summary.md').read_text())

    def test_event_windows_and_run_origin(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            rows=[dict(method=x,matrix='a',k=1,device_ms=2,windows_ms='[1, 2, 100]') for x in round2.CAL]
            experiment.write_rows(p/'cal_events.csv',rows)
            self.assertEqual(event_check(p,'cal',['a'],[1],3,set()),10)
            rows[0]['device_ms']=1
            experiment.write_rows(p/'cal_events.csv',rows)
            with self.assertRaises(ValueError):
                event_check(p,'cal',['a'],[1],3,set())
        state=dict(git_head='abc',git_head_end='abc',input_changes=[],skips=0,unconverged=0,
                   source_sha256='a',source_sha256_end='a',git_dirty=False,git_dirty_end=False,
                   sources_tracked=True,sources_tracked_end=True)
        self.assertFalse(needs_review(state))
        for key,changed in [('source_sha256_end','b'),('git_dirty_end',True),('unconverged',1),
                            ('input_changes',['A']),('git_head_end','def')]:
            self.assertTrue(needs_review(dict(state,**{key:changed})))


if __name__=='__main__':
    unittest.main()
