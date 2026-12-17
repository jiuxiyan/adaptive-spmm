"""R5b schedules: features, fold baseline, conservative rule, replay and nesting."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from spmm import datasets, dispatch_v5 as d5, schedule_v5 as sv
from spmm.round5_design import candidates

WIDTHS=(16,64)
COUNTS=(1,8,16,32)


def row(name,rows,nnz,longest,cv=1.,mean=7.,span=12.):
    return dict(matrix=name,rows=rows,cols=rows,nnz=nnz,sha256='0'*64,longest=longest,excess128=0,
                pair_match=0.,narrow_share=1.,s5_longest=float(longest),s5_cv=cv,scan_ms=.05,heavy_ms=.01,
                ptr_mean=float(mean),ptr_cv=cv,ptr_longest=float(longest),ptr_excess=0.,ptr_long=0.,
                ptr_empty=0.,ptr_ms=.02,local_span=span,overlap=1.5)


def record(name,rows,spec,methods):
    return dict(times={m:{n:[(p*(1+.01*t),c*(1+.02*t)) for t in range(3)] for n in COUNTS}
                       for m,(p,c) in spec.items()},
                events={m:spec[m][1] for m in spec},
                row=row(name,rows,rows*7,1536 if name in ('c','d') else 7,cv=6. if name in ('c','d') else 1.),
                trials=3,counts=COUNTS,missing={})


def make_records(override=None):
    """Six matrices. c and d are tail-like and fast on sorted_tile; the rest
    keep the default path costs. override: name -> {method: (prepare, call)}."""
    records={}
    names=('a','b','c','d','e','f')
    for k in WIDTHS:
        records[k]={}
        for i,name in enumerate(names):
            methods=candidates(k)
            spec={m:(2.+.1*j,1.+.05*j) for j,m in enumerate(methods)}
            spec.update(csr=(1.,1.03),csr4=(1.,1.04),tile=(1.,1.),packed_csr=(1.,1.03),packed_csr4=(1.,1.04),
                        balance=(1.,1.5),compact=(1.,1.1),direct_tile=(.5,1.02),direct_compact=(.5,1.12),
                        stripe=(1.,1.2),packed_cusparse=(1.,1.3),warp_row=(1.,1.06),
                        sorted_tile=(2.4,1.6),sorted_compact=(2.5,1.65),sorted_wide=(2.8,1.9))
            if name in ('c','d'):
                spec.update(balance=(.5,.3),sorted_tile=(.6,.2))
            spec.update((override or {}).get(name,{}))
            records[k][name]=record(name,20000*(i+1),spec,methods)
    return records


def matrix(kind,n=4096):
    lengths=np.full(n,7,np.int32)
    if kind=='tail':
        lengths[::64]=1536
    if kind=='extreme':
        lengths[::512]=8192
    return datasets.random_rows(lengths,n,771)


def small_records():
    """Four small real matrices with their true feature records."""
    records={}
    for k in WIDTHS:
        records[k]={}
        for i,kind in enumerate(('regular','tail','extreme','pair')):
            a=matrix(kind)
            f=dict(d5.features(a),rows=a.shape[0],cols=a.shape[1],nnz=a.nnz,longest=int(np.diff(a.indptr).max()))
            methods=candidates(k)
            spec={m:(1.+.1*j,1.+.05*j) for j,m in enumerate(methods)}
            spec.update(tile=(1.,1.),balance=(1.2,.8) if kind=='tail' else (1.2,1.8))
            records[k][kind]=dict(times={m:{n:[(p*(1+.01*t),c*(1+.02*t)) for t in range(3)] for n in COUNTS}
                                        for m,(p,c) in spec.items()},
                                  events={m:spec[m][1] for m in spec},row=f,trials=3,counts=COUNTS,missing={})
    return records


class Schedule(unittest.TestCase):
    def test_fold_repeats_the_table_width(self):
        records=make_records()
        names=('a','b','c','d','e')
        fold=sv.Fold(records,names)
        for k in WIDTHS:
            sub={kk:{n:r for n,r in recs.items() if n in names} for kk,recs in records.items() if kk==k}
            table=d5.Table({k:sub[k]},lambda kk:candidates(kk))
            self.assertEqual(fold.width[k],table.width[k])
            self.assertEqual(fold.valid[k],list(table.accepted[k]))
            base=fold.valid[k].index(fold.width[k])
            self.assertTrue((fold.Y[k][:,base,:]==0).all())
        with self.assertRaises(ValueError):
            sv.Fold(records,('a','missing'))

    def test_feature_vectors(self):
        for kind in ('regular','tail','extreme','pair'):
            a=matrix(kind)
            f=dict(d5.features(a),rows=a.shape[0],cols=a.shape[1],nnz=a.nnz)
            full=sv.vector(a);cheap=sv.vector(a,True)
            np.testing.assert_array_equal(full,sv.from_row(f))
            np.testing.assert_array_equal(cheap,sv.from_row(f,True))
            np.testing.assert_array_equal(full[:sv.CHEAP],cheap)
            self.assertEqual(len(full),len(sv.FEATURES))
        x=sv.from_row(row('z',1000,7000,1536,cv=6.))
        self.assertEqual(int(sv.classes(x[None,:],np.array([1000]))[0]),0)      # small tail
        self.assertEqual(int(sv.classes(x[None,:],np.array([300000]))[0]),4)   # large tail

    def test_all_eight_cells_and_exact_thresholds(self):
        samples=[row('x',size,7*size,longest,cv=cv,mean=mean)
                 for size in (196607,196608)
                 for longest,cv,mean in ((256,1.5,28),(256,1.49,28),(255,1.,28),(255,1.,27.99))]
        X=np.array([sv.from_row(r,True) for r in samples])
        self.assertEqual(sv.classes(X,[r['rows'] for r in samples]).tolist(),list(range(8)))
        self.assertEqual([sv.cell_of(x) for x in X],list(range(8)))
        # Preserve the historical collision only in explicit archive mode.
        old=[sv.from_row(row('x',size,10000,length,cv=cv,mean=mean)) for size,length,cv,mean
             in [(100000,40,1.,30.),(300000,512,2.,5.)]]
        self.assertEqual([sv.cell_of(x,archived=True) for x in old],[2,2])
        self.assertEqual([sv.cell_of(x) for x in old],[2,4])

    def test_measured_sixteen_participates_in_training_and_replay(self):
        # Only the tail class at N=16 benefits from switching. Other horizons
        # and all default choices favour Tile.
        records={16:make_records()[16]}
        for name,r in records[16].items():
            for method,times in r['times'].items():
                for h in times:
                    cost=5. if method=='tile' else 10.
                    if name in ('c','d') and method=='balance' and h==16:
                        cost=.01
                    times[h]=[(cost,.001)]*3
        names=sorted(records[16])
        found=sv.search(records,names,'v5_conservative')
        self.assertIn((0,16,16),found['gate'])
        model=sv.Model(records,names,'v5_conservative',**found['best'],gate=found['gate'])
        self.assertTrue(model.needs_scan(16,16))
        trace={}
        self.assertEqual(model.entry(records[16]['c']['row'],16,16,trace=trace),'balance')
        self.assertFalse(trace['gated'])
        self.assertFalse(any(h==16 for s,k,h in sv.search(
            records,names,'v5_conservative',archived=True)['gate']))

    def test_archived_fold_is_separate(self):
        records=make_records()
        for recs in records.values():
            for rec in recs.values():
                rec['counts']=(1,8,32)
                for times in rec['times'].values():
                    del times[16]
        names=sorted(records[16])
        old=sv.Fold(records,names,archived=True)
        corrected=sv.Fold(records,names)
        self.assertIsNot(old,corrected)
        t=sv.HORIZONS.index(16)
        np.testing.assert_allclose(old.T[16][:,:,t],(old.T[16][:,:,1]+old.T[16][:,:,3])/2)
        np.testing.assert_allclose(corrected.T[16][:,:,t],(2*old.T[16][:,:,1]+old.T[16][:,:,3])/3)
        rows,_=sv.nested({16:records[16]},archived=True)
        self.assertEqual({r['N'] for r in rows},{1,8,32})

    def test_control_interfaces_for_round_six(self):
        def subset(folder,*,baseline_counts):
            self.assertEqual(folder,'current')
            records=make_records()
            for recs in records.values():
                for rec in recs.values():
                    rec['counts']=baseline_counts
                    for m,times in rec['times'].items():
                        rec['times'][m]={n:times[n] for n in baseline_counts}
            return {16:records[16]}
        with patch.object(d5,'calibration',side_effect=subset):
            for archived in (True,False):
                models,info=d5.baseline_models('current',archived=archived)
                counts=(1,8,32) if archived else (1,8,16,32)
                self.assertEqual(info['measured_counts'],list(counts))
                self.assertEqual(info['class_stride'],2 if archived else 4)
                self.assertEqual(info['revision'],'R5' if archived else 'V5.1')
                self.assertEqual(info[info['family']]['all']['cells'],6*len(counts))
                self.assertEqual(models['adaptive_v5'].archived,archived)
                self.assertEqual(models['width_v5'].select(None,16,16,'width_v5'),
                                 models['adaptive_v5'].width[16])
                self.assertIsInstance(models['simple_v5'],d5.Simple)
                d5.digest(dict(info=info,models={n:m.manifest() for n,m in models.items()}))

    def test_conservative_rule(self):
        records=make_records()
        model=sv.Model(records,('a','b','d','e','f'),'v5_conservative',.5,0.,lam=1.)
        r=records[16]['c']['row']
        trace={}
        # The held-out tail input shares the class of d and takes d's fast path.
        self.assertEqual(model.entry(r,16,32,'v5_conservative',trace),'sorted_tile')
        self.assertTrue(trace['switched'])
        self.assertGreater(trace['predicted_gain'],0)
        # A large uncertainty weight or a large margin keeps the width path.
        pred=model._predict(sv.from_row(r,True),16)
        self.assertEqual(model.rule(16,32,pred,3.,0.),model.fold.width[16])
        self.assertEqual(model.rule(16,32,pred,.5,.9),model.fold.width[16])
        yhat,sigma,LT,LF=pred
        self.assertTrue((sigma>=sv.FLOOR).all() and np.isfinite(sigma).all())
        # Widths without a table fall back like every schedule.
        self.assertEqual(model.select(matrix('regular'),8,8),'tile')
        # The scan is skipped exactly for cells where no training matrix switches.
        for n in (1,8,32):
            switched=any(model.entry(records[16][m]['row'],16,n)!=model.fold.width[16]
                         for m in ('a','b','d','e','f'))
            self.assertEqual(model.needs_scan(16,n),switched)

    def test_gate_and_class_default(self):
        records=make_records()
        names=('a','b','c','d','e','f')
        fold=sv.Fold(records,names)
        k=16
        table=d5.Table({k:records[k]},lambda kk:candidates(kk))
        for s in range(3):
            part=[n for n in names if fold.scale[n]==s]
            sub={k:{n:records[k][n] for n in part}}
            if len(part)>=sv.CLASS_MIN:
                self.assertEqual(fold.default(s,k),d5.Table(sub,lambda kk:candidates(kk)).width[k])
            else:
                self.assertEqual(fold.default(s,k),table.width[k])
        self.assertEqual(fold.default(0,999),None)
        for n in names:
            x=sv.from_row(records[k][n]['row'],True)
            self.assertEqual(sv.cell_of(x),int(sv.classes(x[None,:],np.array([records[k][n]['row']['rows']]))[0]))
        # a, b, c are small (d lies in the next scale class); features are read only for N=32.
        gate={(0,k,32)}
        model=sv.Model(records,('a','b','d','e','f'),'v5_conservative',.5,0.,gate=gate,lam=1.)
        self.assertEqual(model.gate,frozenset(gate))
        for n in ('a','b','c'):
            row=records[k][n]['row']
            for reuse in (1,8,16,32):
                trace={}
                got=model.entry(row,k,reuse,'v5_conservative',trace)
                if reuse==32:
                    self.assertFalse(trace['gated']);self.assertGreater(trace['overhead_ms'],0)
                else:
                    self.assertTrue(trace['gated']);self.assertEqual(trace['overhead_ms'],0.)
                    self.assertEqual(got,model.fold.default(sv.scale(int(row['rows'])),k))
            self.assertEqual(model.needs_scan(k,reuse),reuse==32)
        # d belongs to the next scale class and never reads features here.
        trace={}
        self.assertEqual(model.entry(records[k]['d']['row'],k,32,'v5_conservative',trace),model.fold.default(1,k))
        self.assertTrue(trace['gated'])
        # Online and replay agree on a real matrix of the gated class.
        for kind in ('regular','tail'):
            a=matrix(kind)
            real=dict(d5.features(a),rows=a.shape[0],cols=a.shape[1],nnz=a.nnz)
            for reuse in (1,32):
                self.assertEqual(model.select(a,k,reuse,'v5_conservative'),model.entry(real,k,reuse,'v5_conservative'))
            self.assertEqual(model.select(a,k,1,'v5_conservative'),model.fold.default(0,k))
        # The conservative decision is a lookup per cell: the replay of the same cell repeats.
        cells={sv.cell_of(sv.from_row(records[k][n]['row'],True)) for n in ('a','b','c')}
        self.assertEqual(len(model.decision),len(cells))

    def test_online_equals_replay_for_every_family(self):
        records=small_records()
        names=('regular','tail','extreme')
        for family,predictor in (('v5_conservative',dict(lam=1.)),('v5_knn',dict(neighbours=3)),
                                 ('v5_trees',dict(depth=2,leaf=2))):
            model=sv.Model(records,names,family,.5,0.,**predictor)
            for kind in ('regular','tail','extreme','pair'):
                a=matrix(kind)
                for k in (1,4,16,32,64,128):
                    for n in (1,8,16,32):
                        online=model.select(a,k,n)
                        self.assertEqual(online,model.entry(records[16][kind]['row'],k,n),(family,kind,k,n))
                        self.assertIn(online,candidates(k) if k in model.fold.width else ('tile',))
            man=model.manifest()
            self.assertEqual(d5.digest(man),d5.digest(json.loads(json.dumps(man))))
            self.assertEqual(model.width,model.fold.width)

    def test_neighbours_and_forest(self):
        records=small_records()
        names=('regular','tail','extreme')
        knn=sv.Model(records,names,'v5_knn',1.,0.,neighbours=3)
        forest=sv.Model(records,names,'v5_trees',1.,0.,depth=3,leaf=2)
        x=sv.from_row(records[16]['pair']['row'])
        for model in (knn,forest):
            yhat,sigma,LT,LF=model._predict(x,16)
            self.assertEqual(yhat.shape,(len(candidates(32)),len(d5.HORIZONS)))
            self.assertTrue(np.isfinite(yhat[~np.isnan(yhat)]).all() and (sigma[~np.isnan(sigma)]>=sv.FLOOR).all())
            self.assertEqual(LT.shape,(len(d5.HORIZONS),))
            self.assertTrue(np.isfinite(LF))
        # The tail input is the nearest neighbour of another tail input.
        z=sv.from_row(records[16]['tail']['row'])
        dist=np.sqrt(((knn.model['base'].Z-(np.append(z,4.)-knn.model['base'].mu)/knn.model['base'].sd)**2).sum(1))
        self.assertEqual(int(np.argmin(dist))%len(names),1)

    def test_nested_holds_out_whole_units(self):
        first=sv.nested(make_records())[0]
        second=sv.nested(make_records({'c':dict(sorted_tile=(9.,9.))}))[0]
        pick=lambda rows:{(r['matrix'],r['k'],r['N'],r['schedule']):(r['choice'],) for r in rows}
        a,b=pick(first),pick(second)
        # The held-out matrix never influenced its own decisions; only the
        # post-hoc oracle, which reads its timings, may change.
        self.assertEqual({k:v for k,v in a.items() if k[0]=='c' and k[3]!='oracle'},
                         {k:v for k,v in b.items() if k[0]=='c' and k[3]!='oracle'})
        self.assertTrue(any(k[0]=='c' and k[3]=='oracle' and a[k]!=b[k] for k in a))
        schedules={r['schedule'] for r in first}
        self.assertTrue(set(sv.FAMILIES)|{'width_v5','oracle'}<=schedules)
        for r in first:
            if r['schedule']=='oracle':
                self.assertGreaterEqual(r['ratio'],1-1e-12)
        report=sv.report(first)
        for family in sv.FAMILIES:
            self.assertEqual(report[family]['multi']['cells'],6*len(WIDTHS)*len(COUNTS))
            self.assertGreaterEqual(report[family]['all']['accuracy'],0)

    def test_search_build_and_choice(self):
        records=make_records()
        names=('a','b','c','d','e','f')
        for family in sv.FAMILIES:
            one=sv.search(records,names,family)
            self.assertEqual(one,sv.search(records,names,family))
            self.assertEqual(len(one['objective']),len(sv.GRID[family])*len(sv.KAPPAS)*len(sv.TAUS))
        models,info=sv.build(records)
        self.assertIn(info['family'],sv.FAMILIES)
        self.assertIs(models['adaptive_v5'],models[info['family']])
        self.assertEqual(set(models),set(sv.FAMILIES)|{'adaptive_v5'})
        # Everything that is frozen can be hashed and re-read.
        self.assertEqual(d5.digest(info),d5.digest(json.loads(json.dumps(info))))


if __name__=='__main__':
    unittest.main()
