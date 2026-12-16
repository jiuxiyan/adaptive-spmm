"""Independent R4 operator audit. NumPy only. Historical evidence is never edited."""
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'benchmarks/rtx4060'
R4 = BASE/'RTX4060_R4_20261215T180053Z-431'
R3 = BASE/'RTX4060_R3_20261215T101134Z-421'
OUT = ROOT/'docs/round4-audit'
C,V,W,P,OLD = 'cusparse','adaptive_v4','width_v4','packed_cusparse','adaptive_v3'
WIDTH = (1,4,16,32,64,128)
N = (1,8,32)
SYNTH={'upwind','coupled4','zipf','stencil19','cube8','rect_mixed','interp6','fanout8192',
       'block256k','tail512k','poisson1m'}
HASHES={
 (R4,'test_raw'):'45db8be226299aa2a5c5dc86a927a66bbed9dd1b667ddfcf860e754956b5ca57',
 (R4,'test_matrices'):'8ea9005c318ad2ffb49507b3d59bf74fbdaabc43f595af6a1151234b9e4190d9',
 (R4,'test_events'):'bf0d77617b5e835baae2efc4c846c033b0be43a1013c6a0ceb641757066a29cd',
 (R3,'test_raw'):'48efbf3755d909bbe2bcce56dec7b9c17461917d9c348d70ed4cdadcc3e439d7',
}


def read(file,folder=R4):
    path=folder/(file+'.csv')
    if (folder,file) in HASHES:
        h=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        if h!=HASHES[folder,file]:
            raise ValueError(f'Unexpected archive content: {path.name}')
    with path.open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)


def save(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:f'{x:.10g}' if isinstance(x,(np.floating,float)) else x for k,x in r.items()})


def gm(x,axis=None):
    return np.exp(np.log(x).mean(axis=axis))


@lru_cache(None)
def weights(n):
    # Bootstrap whole input matrices. Equal probability per matrix, not per row.
    return np.random.default_rng(4060).multinomial(n,[1/n]*n,size=20000)


def interval(names,y):
    ids,indices=np.unique(names,return_inverse=True)
    if len(ids)==1:
        return '',''
    totals=np.bincount(indices,weights=np.log(y))
    counts=np.bincount(indices)
    draws=weights(len(ids))
    den=np.einsum('ij,j->i',draws,counts)
    num=np.einsum('ij,j->i',draws,totals)
    return np.percentile(np.exp(num/den),[2.5,97.5])


def grouped():
    meta={r['matrix']:r for r in read('test_matrices')}
    keys=list(product(sorted(meta),WIDTH,N))
    positions={key:i for i,key in enumerate(keys)}
    raw={}
    chosen={}
    for r in read('test_raw'):
        m=r['method']
        if m not in raw:
            raw[m]=np.full((len(keys),9,3),np.nan)
            chosen[m]=['']*len(keys)
        i=positions[r['matrix'],int(r['k']),int(r['N'])]
        t=int(r['trial'])
        assert np.isnan(raw[m][i,t,0]) and 0<=t<9
        raw[m][i,t]=[float(r[s]) for s in ('total_ms','prepare_ms','call_ms')]
        assert chosen[m][i] in ('',r['chosen'])
        chosen[m][i]=r['chosen']
    assert len(meta)==31 and len(raw)==22
    n=np.array([a[2] for a in keys])[:,None]
    for a in raw.values():
        assert np.isfinite(a).all() and np.min(a)>0
        assert np.allclose(a[:,:,0],a[:,:,1]+n*a[:,:,2],rtol=1e-10,atol=1e-12)
    indices=defaultdict(list)
    for i,(name,k,repeat) in enumerate(keys):
        r=meta[name]
        tail=float(r['longest'])>=256 and float(r['cv'])>=1.5
        big=int(r['rows'])>=196608
        if k==1:
            scopes=['single','single_large' if big else 'single_old']
        else:
            cohort='large' if big else 'legacy_128' if k==128 else 'legacy'
            orig='synthetic' if name in SYNTH else 'public'
            scopes=['multi',cohort,orig,cohort+'_'+orig,'tail' if tail else 'non_tail',
                    'k'+str(k),'N'+str(repeat),'kind_'+r['kind4'],
                    'same' if chosen[V][i]==chosen[W][i] else 'switched']
            if big:
                scopes+=['matrix_'+name,'large_N'+str(repeat),'large_k'+str(k)]
                if int(r['rows'])>=1000000:
                    scopes+=['million']
            else:
                scopes+=['old_all']
            if k==128:
                scopes+=['all128']
            scopes.append('tail_N'+str(repeat) if tail else 'non_tail_N'+str(repeat))
            scopes.append('case_'+name)
        for scope in scopes:
            indices[scope].append(i)
    return keys,raw,chosen,{s:np.array(v) for s,v in indices.items()}


def check_row(r, names, x, paired):
    """Check counts, percentile endpoints and both definitions of the speedup."""
    assert len(x)==int(r['eligible'])==int(r['matched']) and len(set(names))==int(r['matrices'])
    assert sum(x>1)==int(r['wins']) and sum(x>1.05)==int(r['wins_5pct'])
    assert sum(x<1/1.05)==int(r['losses_5pct'])
    expected=[gm(x),gm(paired),*interval(names,x)]
    saved=[r[k] for k in ('speedup','paired_median_gm','ci_low','ci_high')]
    assert all((v=='')==(w=='') for v,w in zip(expected,saved))
    return max(abs(v-float(w)) for v,w in zip(expected,saved) if w!='')


def verify_published(raw,med,keys,groups):
    # Recompute all published central estimates including warm CUDA event windows.
    delta=[]
    fields={'total_ms':0,'prepare_ms':1,'call_ms':2}
    for r in read('round4_operators'):
        ix=groups[r['scope']]
        j=fields[r['metric']]
        x=med[r['baseline']][ix,j]/med[r['candidate']][ix,j]
        paired=np.median(raw[r['baseline']][ix,:,j]/raw[r['candidate']][ix,:,j],axis=1)
        delta.append(check_row(r,[keys[i][0] for i in ix],x,paired))
    print('R4 checked operator cells',len(delta),'max rounding difference',max(delta))
    assert max(delta)<5.01e-7
    event={}
    for r in read('test_events'):
        key=r['matrix'],int(r['k']),r['method']
        assert key not in event
        event[key]=np.median(json.loads(r['windows_ms']))
    assert len(event)==2790
    delta=[]
    for r in read('round4_device'):
        held=sorted({keys[i][:2] for i in groups[r['scope']]})
        assert len(held)==int(r['matched'])
        ratios=[event[a,k,r['baseline']]/event[a,k,r['candidate']] for a,k in held]
        delta.append(check_row(r,[i[0] for i in held],np.array(ratios),ratios))
    print('R4 checked event cells',len(delta),'max rounding difference',max(delta))
    assert max(delta)<5.01e-7


def summarize(keys,raw,med,groups):
    labels=np.array([x[0] for x in keys])
    result=[]
    pairs=[(x,V) for x in sorted(raw) if x!=V]
    pairs+=list(product((C,P),('tile','stripe','balance','compact','csr','packed_csr','csr4','packed_csr4')))
    pairs+=[(C,OLD),(C,W),(C,P),(C,'v4_custom'),(W,'budget_v4'),('width_v3',OLD),
            ('tile','compact'),('stripe','balance'),('split','balance'),
            ('tile','balance'),('balance','compact'),('csr','packed_csr'),('csr4','packed_csr4')]
    seen=set()
    for a,b in pairs:
        if (a,b) in seen:
            continue
        seen.add((a,b))
        ratio=med[a]/med[b]
        paired=np.median(raw[a][:,:,0]/raw[b][:,:,0],axis=1)
        for scope,idx in sorted(groups.items()):
            if scope.startswith('case_') and b!=V and a!=C:
                continue
            r=ratio[idx,0]
            lo,hi=interval(labels[idx],r)
            t0,t1=med[a][idx,0].sum(),med[b][idx,0].sum()
            result.append(dict(scope=scope,base=a,candidate=b,groups=len(idx),
                matrices=len(set(labels[idx])),wins=int(sum(r>1)),over5=int(sum(r>1.05)),
                loss5=int(sum(r<1/1.05)),atleast15=int(sum(r>=1.5)),atleast2=int(sum(r>=2)),
                speedup=gm(r),ci_low=lo,ci_high=hi,median_ratio=np.median(r),
                paired_median_gm=gm(paired[idx]),base_sum_ms=t0,candidate_sum_ms=t1,
                sum_ratio=t0/t1,prep_gm=gm(ratio[idx,1]),call_gm=gm(ratio[idx,2]),
                worst=min(r),best=max(r)))
    save('overview',result)


def nested_ci(a,b):
    # Balanced 31 x 5 x 3 grid, common trial ID draw within (matrix, k).
    # Keep both methods and N=1,8,32 together in each resampled block.
    x,y=(u.reshape(-1,5,3,9) for u in (a,b))
    count=x.shape[0]
    rng=np.random.default_rng(40604)
    out=[]
    for _ in range(100):
        size=(50,count,5)
        ids=rng.integers(count,size=(50,count,1,1,1))
        trial=rng.integers(9,size=(*size,1,9))
        def resample(z):
            return np.median(z[ids,np.arange(5)[None,None,:,None,None],
                               np.arange(3)[None,None,None,:,None],trial],axis=-1)
        out.extend(gm(resample(x)/resample(y),axis=(1,2,3)))
    return np.percentile(out,[2.5,50,97.5])


def stability(keys,raw,groups):
    rows=[]
    for scope in ('multi','legacy','large','tail','non_tail'):
        ix=groups[scope]
        matrices=np.array([keys[i][0] for i in ix])
        for a,b in [(C,V),(W,V),(OLD,V),('v4_no_new',V),('v4_custom',V),('budget_v4',V),
                    (C,'tile'),(C,'balance'),(C,'compact'),(P,V)]:
            x,y=(raw[m][ix,:,0] for m in (a,b))
            v=np.median(x,axis=1)/np.median(y,axis=1)
            leave=[gm(v[matrices!=z]) for z in set(matrices)]
            by_trial=gm(x/y,axis=0)
            q1,mid,q3=np.percentile(y,[25,50,75],axis=1)
            iqr=(q3-q1)/mid
            low,center,high=('','','')
            if scope=='multi' or (scope=='large' and (b==V and a in (C,W,OLD))):
                low,center,high=nested_ci(x,y)
            rows.append(dict(scope=scope,base=a,candidate=b,speedup=gm(v),
                paired_gm=gm(np.median(x/y,axis=1)),loo_min=min(leave),loo_max=max(leave),
                trial_min=min(by_trial),trial_max=max(by_trial),wins_7of9=int(np.sum((x>y).sum(1)>=7)),
                losses_7of9=int(np.sum((x<y).sum(1)>=7)),iqr50=np.median(iqr),
                iqr90=np.percentile(iqr,90),noisy=int(np.sum(iqr>.25)),
                nested_low=low,nested_center=center,nested_high=high))
    save('stability',rows)


def match_and_cost(keys,raw,med,groups,chosen):
    # Isolate the algorithm change from repetition of R3 and expansion of the grid.
    old=defaultdict(list)
    paths={}
    common=(C,OLD,'width_v3','tile','stripe')
    for r in read('test_raw',R3):
        if r['method'] in common and int(r['k'])>1:
            key=r['matrix'],int(r['k']),int(r['N']),r['method']
            assert paths.setdefault(key,r['chosen'])==r['chosen']
            old[key].append(float(r['total_ms']))
    idx=groups['legacy']
    assert len(old)==len(common)*288 and len(idx)==288 and all(len(v)==9 for v in old.values())
    history=[]
    for i in idx:
        for m in common:
            k=keys[i]+(m,)
            t3,t4=np.median(old[k]),med[m][i,0]
            history.append(dict(matrix=k[0],k=k[1],N=k[2],method=m,
                                r3_choice=paths[k],r4_choice=chosen[m][i],
                                changed=int(paths[k]!=chosen[m][i]),r3_ms=t3,r4_ms=t4,
                                r3_over_r4=t3/t4))
    save('history',history)
    prev=gm([np.median(old[keys[i]+(C,)])/np.median(old[keys[i]+(OLD,)]) for i in idx])
    data=[('R3_V3_original',prev,288)]
    for m,scope in [(OLD,'legacy'),(V,'legacy'),(V,'old_all'),(V,'multi')]:
        ids=groups[scope]
        data.append(('R4_'+m+'_'+scope,gm(med[C][ids,0]/med[m][ids,0]),len(ids)))
    save('comparison_bridge',[dict(stage=s,groups=n,gm=v,
        factor_vs_previous=v/data[i-1][1] if i else '',
        share_of_log_change=np.log(v/data[i-1][1])/np.log(data[-1][1]/prev) if i else '')
        for i,(s,v,n) in enumerate(data)])
    cal=json.loads((R4/'routes.json').read_text())['calibration_wall_seconds']
    cost=[]
    for scope in ('multi','legacy','legacy_128','large','million','tail','non_tail',
                  'large_N1','large_N8','large_N32','N1','N8','N32'):
        ids=groups[scope]
        for a in (C,W,OLD,P):
            x,y=med[a][ids,0],med[V][ids,0]
            delta=x.sum()-y.sum()
            cost.append(dict(scope=scope,base=a,groups=len(ids),base_sum_ms=x.sum(),
                        v4_sum_ms=y.sum(),sum_ratio=x.sum()/y.sum(),ms_saved=delta,
                        v4_median_prep_share=np.median(raw[V][ids,:,1]/raw[V][ids,:,0]),
                        against_default_full_calibration_replays=int(np.ceil(cal*1000/delta))
                                if delta>0 and a==C else ''))
    save('workload',cost)


def attainable(keys,raw,med,groups):
    # Optimistic, retrospective and free of dispatch overhead. Even the separate
    # minima for preparation and call need not be jointly realizable.
    pool=('csr','csr4','warp_row','packed_csr','packed_csr4','tile','stripe',
          'balance','compact','packed_cusparse')
    rows=[]
    n=np.array([x[2] for x in keys])
    best=np.min([med[m][:,0] for m in pool],axis=0)
    # Minimize each phase independently within the same trial ID, then take
    # the median across trials. Always <= min of the full medians.
    p=np.min([raw[m][:,:,1] for m in pool],axis=0)
    c=np.min([raw[m][:,:,2] for m in pool],axis=0)
    mix=np.median(p+n[:,None]*c,axis=1)
    assert np.all(mix<=best+1.e-9)
    for scope in ('multi','legacy','legacy_128','large','million','tail','non_tail',
                  'N1','N8','N32','large_N1','large_N8','large_N32'):
        ix=groups[scope]
        for base in (W,C,V):
            b=med[base][ix,0]
            for name,ref in [('live_v4',med[V][:,0]),('best_fixed_per_case',best),
                             ('trialwise_free_mix',mix)]:
                ratios=b/ref[ix]
                rows.append(dict(scope=scope,base=base,scenario=name,groups=len(ix),
                      speedup=gm(ratios),wins=sum(ratios>1),atleast2=sum(ratios>=2),
                      sum_ratio=b.sum()/ref[ix].sum()))
    save('opportunity',rows)


def main():
    keys,raw,choices,groups=grouped()
    med={k:np.median(x,axis=1) for k,x in raw.items()}
    verify_published(raw,med,keys,groups)
    summarize(keys,raw,med,groups)
    match_and_cost(keys,raw,med,groups,choices)
    attainable(keys,raw,med,groups)
    stability(keys,raw,groups)
    print('Complete. Archived inputs and benchmark code left unchanged.')


if __name__=='__main__':
    main()
