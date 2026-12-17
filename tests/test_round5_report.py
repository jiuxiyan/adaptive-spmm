"""Small deterministic fixtures for R5 reporting regressions. No GPU required."""
from itertools import product
import json
from pathlib import Path
from statistics import geometric_mean
from tempfile import TemporaryDirectory
import unittest

from spmm import round5_report as report
from spmm.experiment import write_rows


def trials(*values):
    return {i:dict(total_ms=v,prepare_ms=v/2,call_ms=v/2) for i,v in enumerate(values)}


class Round5Report(unittest.TestCase):
    def test_solver_uses_raw_av_even_with_equal_round_counts(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            methods=report.design.SOLVERS
            run=dict(rounds=3,diagnostic_rounds=3,methods=methods,widths=[4],matrices={'x':{}})
            (root/'solve_run.json').write_text(json.dumps(run))
            (root/'test_base_run.json').write_text(json.dumps(dict(device=dict(device='fixture'))))
            for source in ('raw','diagnostics'):
                rows=[]
                for method,t in product(methods,range(3)):
                    candidate=method.startswith(report.V5+':')
                    av=(1,10,10)[t] if candidate else 20
                    if source=='diagnostics' and candidate:
                        av=5
                    rows.append(dict(matrix='x',rhs=4,trial=t,method=method,ok=True,steps=1,
                                     residual=1e-7,solution_rel=1e-6,ls_fallbacks=0,
                                     total_ms=30 if candidate else 60,verify_ms=1,
                                     prepare_ms=(10,1,10)[t] if candidate else 2,av_ms=av))
                write_rows(root/f'solve_{source}.csv',rows)
            results,note,failures,timing=report._solve(root)
            index=report._solve_index(results)
            key=(3,'multi','cusparse:guarded','adaptive_v5:guarded')
            self.assertEqual(index[('raw',*key,'av_ms')]['speedup'],2)
            self.assertAlmostEqual(index[('diagnostics',*key,'av_ms')]['speedup'],4)
            # Same-trial plan + AV has median 11, not the sum of two medians (20).
            self.assertEqual(index[('raw',*key,'plan_av_ms')]['speedup'],2)
            with self.assertRaisesRegex(ValueError,'duplicate solver summary'):
                report._solve_index(results+[results[0]])
            report._text(root,{},[],[],results,[],[],[],{},3,[4],[8],{'sha256':'fixture'},
                         note,failures,timing,True)
            summary=(root/'summary.md').read_text()
            self.assertIn('cusparse:guarded → adaptive_v5:guarded | 多右端项 | 1/1 | 2.000× | 2.000× | 2.000×',summary)
            self.assertIn('width_v5:guarded → adaptive_v5:guarded',summary)

    def test_oracle_uses_same_held_fold_for_each_baseline(self):
        case={m:trials(*([100]*9)) for m in report.design.candidates(64)}
        case['compact']=trials(*([2]*9))
        case['sorted_wide']=trials(*([1,1,10]*3))
        case[report.W5]=trials(*([3,6,12]*3))
        case[report.V5]=trials(*([2,4,4]*3))
        case[report.LIB]=trials(*([4,4,8]*3))
        row=dict(matrix='m',k=64,**report._oracle(case,64,9))
        self.assertEqual(row['crossfit_ext'],'compact+compact+sorted_wide')
        best,held=report._space([row])[:2]
        self.assertEqual(best['width_over_selected_ext'],6)
        self.assertEqual(best['v5_over_selected_ext'],4)
        self.assertAlmostEqual(held['width_over_selected_ext'],geometric_mean([3/2,6/2,12/10]))
        self.assertAlmostEqual(held['v5_over_selected_ext'],geometric_mean([2/2,4/2,4/10]))
        self.assertAlmostEqual(held['lib_over_selected_ext'],geometric_mean([4/2,4/2,8/10]))
        # A missing new path invalidates the entire group for both pool contrasts.
        del case['union4'][0]
        gap=dict(matrix='n',k=64,**report._oracle(case,64,9))
        for item in report._space([row,gap]):
            self.assertEqual((item['common_groups'],item['eligible']),(1,2))

    def test_upload_counts_and_size(self):
        meta={'a':{'rows':196607},'b':{'rows':196608}}
        data={(m,k,n):dict(compact=trials(2),direct_compact=trials(3 if m=='a' else 1),
                           packed_wide=trials(2),direct_wide=trials(3))
              for m,k,n in product(meta,(16,64),(1,32))}
        rows=report._upload_rows(data,meta,1,list(data))
        index={(r['scope'],r['candidate']):r for r in rows if r['metric']=='total_ms'}
        self.assertEqual(index['upload_all','direct_compact']['wins'],4)
        self.assertEqual(index['upload_all','direct_compact']['matched'],8)
        self.assertEqual(index['upload_small','direct_compact']['wins'],0)
        self.assertEqual(index['upload_large_N32','direct_compact']['speedup'],2)
        self.assertEqual(index['upload_all','direct_wide']['eligible'],4)
        self.assertEqual(index['upload_all','direct_wide']['wins'],0)

    def test_diagnostic_model_does_not_override_endpoint(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'transfer_run.json').write_text(json.dumps(dict(counts=[1,32],rounds=1)))
            rows=[]
            for upload,n in product(('direct','packed'),(1,32)):
                # At 32 uses the actual preparation cost reverses the fitted prediction.
                prep,call=((1 if n==1 else 100),1) if upload=='direct' else (2,2)
                row=dict(matrix='x',kernel='compact',upload=upload,method=upload,trial=0,
                         k=16,N=n,reason='',total_ms=prep+n*call,prepare_ms=prep,call_ms=call)
                for field in ('equal_prepare','query','select','alloc','pack','enqueue','wait',
                              'transfer','replay','resident'):
                    row[field+'_ms']=1
                rows.append(row)
            write_rows(root/'transfer_diagnostics.csv',rows)
            result,=report._transfer(root)
            self.assertEqual(result['direct_faster_at'],'1')
            self.assertEqual(result['model_direct_faster_at'],'1+32')
            self.assertIn('首用胜而 32 次负 1 组',''.join(report._upload_text({},[result])))

    def test_initial_and_ablation_direction(self):
        key=('m',4,1)
        data={key:{report.W5:trials(6),report.V5:trials(1),'v5_initial':trials(2),'v5_no_wide':trials(4)}}
        pairs=[(report.W5,'v5_initial'),('v5_initial',report.V5),('v5_initial','v5_no_wide')]
        ops={('multi',a,b,'total_ms'):report.pair(data,[key],'multi',a,b,'total_ms',1) for a,b in pairs}
        summary='\n'.join(report._schedule_text(ops))
        self.assertIn('| v5_initial | 3.000× | 2.000× |',summary)
        self.assertIn('| v5_no_wide | 0.500× |',summary)


if __name__=='__main__':
    unittest.main()
