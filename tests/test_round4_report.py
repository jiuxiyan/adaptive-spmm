"""Temporary, labeled fixtures test the report logic without benchmark claims."""
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spmm.experiment import write_rows
from spmm.round3 import TEST_NAMES
from spmm.round4_report import (_scopes, _selection, _report, _index, _operators, _events,
                                NAMES, LARGE_SYSTEM, V4, WIDTH)
from spmm.stats import read


def trial(values, selected):
    return {i:dict(total_ms=x,chosen=selected) for i,x in enumerate(values)}


class Report(unittest.TestCase):
    def test_complete_grid(self):
        matrices = [dict(matrix=m,longest=4,cv=.5) for m in TEST_NAMES+NAMES]
        groups = _scopes(matrices,(1,4,16,32,64,128),(1,8,32))
        for g,n in [('legacy',288),('legacy_128',72),('large',105),('large_public',60),
                    ('multi',465),('public',300),('single',93),('N32',155)]:
            self.assertEqual(len(groups[g]),n)
        self.assertEqual(set(groups['multi']),set(groups['legacy']+groups['legacy_128']+groups['large']))

    def test_disjoint_folds_and_partial_pool(self):
        candidates=('compact','balance')
        runs = {V4:trial([2]*9,'balance'), WIDTH:trial([3]*9,'compact'),
                'compact':trial([1,1,10]*3,'compact'), 'balance':trial([2]*9,'balance')}
        key=('a',4,1)
        entry=_selection(runs,key,9,candidates)
        self.assertEqual(entry['hindsight_kernel'],'compact')
        self.assertEqual(entry['crossfit_kernels'],'balance+balance+compact')
        self.assertAlmostEqual(entry['width_over_crossfit'],(1.5*1.5*.3)**(1/3))
        self.assertEqual(entry['changed'],1)
        del runs['balance'][0]
        entry=_selection(runs,key,9,candidates)
        self.assertEqual(entry['width_over_v4'],1.5)
        self.assertEqual(entry['complete'],0)
        self.assertEqual(entry['missing_pool'],'balance')
        self.assertEqual(entry['width_over_crossfit'],'')

    def _inputs(self, folder):
        fixed=('cusparse','compact','balance','packed_cusparse')
        methods=fixed+(V4,WIDTH)
        matrices=[dict(matrix='cora',longest=3,cv=.2,rows=100,nnz=200),
                  dict(matrix='web-Google-in',longest=256,cv=1.5,rows=800000,nnz=2000000)]
        meta=dict(backend='cpu',public=False,methods=methods,widths=(1,4,128),counts=(8,),rounds=3)
        (folder/'test_run.json').write_text(json.dumps(meta))
        write_rows(folder/'test_matrices.csv',matrices)
        raw,events=[],[]
        for a,k,m in product(matrices,meta['widths'],methods):
            large=a['matrix']!='cora'
            if large and k==128:  # Entire width omitted due to memory budget.
                continue
            choice='packed_cusparse' if m==V4 and large else 'compact' if m in (WIDTH,V4) else m
            fields=dict(matrix=a['matrix'],k=k,method=m)
            if m in fixed:
                events.append(dict(**fields,device_ms=2 if m=='cusparse' else 1))
            for i in range(3):
                raw.append(dict(**fields,N=8,trial=i,chosen=choice,total_ms=1 if m==V4 else 2,
                                prepare_ms=.2,call_ms=.1))
        write_rows(folder/'test_raw.csv',raw)
        write_rows(folder/'test_events.csv',events)
        return fixed,meta,matrices

    def test_invalid_trial_and_event_rejected(self):
        with TemporaryDirectory() as t:
            folder=Path(t)
            fixed,meta,matrices=self._inputs(folder)
            for path,func,methods in [('test_raw.csv',_operators,fixed[1:]),('test_events.csv',_events,fixed)]:
                data=read(folder/path)
                write_rows(folder/path,data+[data[0]])
                with self.assertRaises(ValueError):
                    list(func(folder,meta,matrices,methods))

    def test_planned_denominator_and_separate_diagnostics(self):
        with TemporaryDirectory() as t:
            folder=Path(t)
            fixed,meta,matrices=self._inputs(folder)
            methods=[m+':'+ls for m,ls in product(('cusparse',V4),('svd','hybrid','guarded'))]
            info=dict(matrices={'coupled4':{},LARGE_SYSTEM:{}},widths=[4],rounds=3,
                      methods=methods,diagnostic_rounds=1)
            (folder/'solve_run.json').write_text(json.dumps(info))
            raw,diag=[],[]
            for name,m,i in product(info['matrices'],methods,range(3)):
                active=m.startswith(V4)
                invalid=i==1 and name==LARGE_SYSTEM and m==V4+':guarded'
                row=dict(matrix=name,rhs=4,method=m,trial=i,steps=4,ok=not invalid,
                         residual=1e-4 if invalid else 1e-6,solution_rel=1e-5,ls_fallbacks=0,
                         prepare_ms=(1,10,10)[i] if active else 6,av_ms=(10,1,10)[i] if active else 16,
                         total_ms=30 if active else 60)
                raw.append(row)
                if i==0:
                    diag.append(dict(row,ls_ms=2 if active else 6,total_ms=1000))
            write_rows(folder/'solve_raw.csv',raw)
            write_rows(folder/'solve_diagnostics.csv',diag)
            before=set(folder.iterdir())
            _report(folder,fixed,fixed[1:])
            self.assertEqual({p.name for p in set(folder.iterdir())-before},
                             {'round4_operators.csv','round4_solvers.csv','round4_device.csv',
                              'selection.csv','summary.md'})
            op=_index(read(folder/'round4_operators.csv'))
            rt=op['multi',WIDTH,V4,'total_ms']
            self.assertEqual((rt['eligible'],rt['matched'],rt['missing']),('4','3','1'))
            self.assertEqual((rt['speedup'],rt['ci_low'],rt['ci_high']),('2.000000',)*3)
            self.assertEqual(op['tail',WIDTH,V4,'total_ms']['eligible'],'2')
            self.assertEqual(op['switched',WIDTH,V4,'total_ms']['matched'],'1')
            self.assertEqual(op['same',WIDTH,V4,'total_ms']['matched'],'2')
            dev=_index(read(folder/'round4_device.csv'))
            self.assertEqual(dev['multi','cusparse','balance','device_ms']['missing'],'1')
            sel=read(folder/'selection.csv')
            self.assertEqual(len(sel),6)
            self.assertEqual(sum(r['v4']=='' for r in sel),1)
            sol=_index(read(folder/'round4_solvers.csv'))
            pair=('cusparse:guarded',V4+':guarded')
            self.assertEqual(sol[('large',*pair,'total_ms')]['failed'],'1')
            self.assertEqual(sol[('multi',*pair,'total_ms')]['matched'],'1')
            self.assertEqual(float(sol[('multi',*pair,'total_ms')]['speedup']),2.)
            self.assertEqual(float(sol[('legacy',*pair,'plan_av_ms')]['speedup']),2.)
            self.assertEqual(float(sol[('multi',*pair,'ls_ms')]['speedup']),3.)
            text=(folder/'summary.md').read_text()
            for token in ('试跑','选择库路径 1 组','3/4','screened_upwind_448','800,000'):
                self.assertIn(token,text)


if __name__=='__main__':
    unittest.main()
