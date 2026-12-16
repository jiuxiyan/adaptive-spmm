"""Read-only verification of R4 projection timings, with R3 controls and cost bounds."""
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R4 = ROOT/'benchmarks/rtx4060/RTX4060_R4_20261215T180053Z-431'
R3 = ROOT/'benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421'
OUT = ROOT/'docs/round4-audit'
DIGESTS = {
    (R4, 'solve_raw.csv'): '35a09fdc85b6c110290102c0e0fe0039ef7bf0702a8677f1f2c3cf9c53a37a8f',
    (R4, 'solve_diagnostics.csv'): 'd49c6fcfc9df9988b838b57d16b17e2cf89e9edb5e0e50b810aaedc07b6eefab',
    (R4, 'projection_guarded.csv'): '6cbe6964dd47ba99ce15f8cc00707f7fdd3000ce0582b2a694d8c1eef291cac8',
    (R4, 'projection_hybrid.csv'): 'd99ebdbc21c4a13804453c2af5ff9b7d4d4b36722ab8f5f13ccf21b0f356c16e',
    (R4, 'projection_svd.csv'): 'de964f1b5f6774c240142fa6f278f5c5a04aa2354624f5f0c6ca35e00435d6e7',
    (R4, 'solve_run.json'): 'f16e275f247c979a11111cea68507ecec9ef6333d6326be5c2301cd6d61b148c',
    (R3, 'solve_raw.csv'): '875f550bf8b9f83ea84c1327cabd80986b9a49da1be4d25e0866c42ba03a30ad',
    (R3, 'solve_run.json'): '01ab50478837ffdd8c889c846ac536a1b9e415f0a06f2fab96d6794a01a7fd8a',
}
C, V3, W, V = ('cusparse','adaptive_v3','width_v4','adaptive_v4')
LS = ('svd','hybrid','guarded')
BIG = 'screened_upwind_448'
METHODS = [m+':'+ls for m,ls in product((C,V3,W,V),LS)]
RHS = (1,4,16,32)


def require(value, msg):
    if not value:
        raise ValueError(msg)


def read(path):
    return list(csv.DictReader(path.read_text(encoding='utf8').splitlines()))


def save(name, rows):
    with (OUT/(name+'.csv')).open('w', encoding='utf8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.10g') if isinstance(v,(np.floating,float)) else v
                             for k,v in row.items()})


def med(x):
    return np.median(x,axis=1)


def gm(x):
    return np.exp(np.mean(np.log(x)))


@lru_cache(maxsize=None)
def draws(n):
    return np.random.default_rng(4060).multinomial(n,[1/n]*n,size=20000)


def interval(labels,values):
    names=sorted(set(labels))
    if len(names)==1:
        return '',''
    x=np.log(values)
    sums=[x[labels==n].sum() for n in names]
    counts=[np.sum(labels==n) for n in names]
    w=draws(len(names))
    samples=np.exp((w*sums).sum(axis=1)/(w*counts).sum(axis=1))
    return tuple(np.percentile(samples,[2.5,97.5]))


def data(folder,diag=False):
    spec=json.loads((folder/'solve_run.json').read_text())
    combos=sorted(product(spec['matrices'],RHS))
    trials=range(3 if diag else 9)
    records={}
    for row in read(folder/('solve_diagnostics.csv' if diag else 'solve_raw.csv')):
        key=row['matrix'],int(row['rhs']),row['method'],int(row['trial'])
        name,s,method,_=key
        errors=json.loads(row['residuals'])
        require(key not in records and row['ok']=='True' and row['ls_mode']==method.split(':')[1]
                and len(errors)==s and all(0<=v<=1e-5 for v in errors)
                and max(errors)==float(row['residual']) and int(row['steps'])==int(row['calls'])
                and int(row['rank_min'])==int(row['rank_last'])==s and int(row['ls_fallbacks'])==0
                and spec['matrices'][name]['pc']==row['pc'] and ('ls_ms' in row)==diag,
                f'Invalid timing, rank or convergence status {key}')
        records[key]=row
    require(set(records)==set(product(spec['matrices'],RHS,spec['methods'],trials)),'Unmatched trials')
    samples={}
    for method in spec['methods']:
        fields=['total_ms','prepare_ms','av_ms','verify_ms','residual','solution_rel','steps','ls_fallbacks']
        if diag:
            fields.append('ls_ms')
        run={k:np.array([[float(records[c+(method,t)][k]) for t in trials] for c in combos])
             for k in fields}
        run['plan_av_ms']=run['av_ms']+run['prepare_ms']
        run['unattributed_ms']=run['total_ms']-run['plan_av_ms']-run['verify_ms']-run.get('ls_ms',0)
        require(all(np.all(np.isfinite(v) & (v>=0)) for v in run.values()),'Invalid values')
        run['chosen']=np.array([records[c+(method,0)]['chosen'] for c in combos])
        require(all(records[c+(method,t)]['chosen']==run['chosen'][i]
                    for i,c in enumerate(combos) for t in trials),'Inconsistent route')
        samples[method]=run
    return spec,combos,samples


def case_table(cases,main,diag):
    rows=[]
    for i,(name,s) in enumerate(cases):
        for method in METHODS:
            x,y=main[method],diag[method]
            require(np.all(x['steps'][i]==main['cusparse:svd']['steps'][i,0]) and
                    np.all(y['steps'][i]==x['steps'][i,0]) and x['chosen'][i]==y['chosen'][i],
                    'Timing substitution requires matched steps and stable paths')
            t=x['total_ms'][i]
            row=dict(matrix=name,rhs=s,method=method,chosen=x['chosen'][i],steps=int(x['steps'][i,0]),
                     max_residual=x['residual'][i].max(),max_solution_rel=x['solution_rel'][i].max(),
                     total_iqr_pct=100*np.ptp(np.percentile(t,[25,75]))/np.median(t))
            for tag,o,fields in [
                    ('',x,('total_ms','prepare_ms','av_ms','plan_av_ms','verify_ms')),
                    ('diag_',y,('total_ms','prepare_ms','av_ms','verify_ms','ls_ms','unattributed_ms'))]:
                for field in fields:
                    row[tag+field]=np.median(o[field][i])
                    if field!='total_ms':
                        row[tag+field[:-2]+'pct']=100*np.median(o[field][i]/o['total_ms'][i])
            rows.append(row)
    save('solve_cases',rows)


def effects(cases,main,diag):
    names=np.array([name for name,s in cases])
    rhs=np.array([s for _,s in cases])
    masks=dict(single=rhs==1,multi=rhs>1,legacy=(names!=BIG)&(rhs>1),large=(names==BIG)&(rhs>1))
    for name in sorted(set(names)):
        masks['system_'+name]=(names==name)&(rhs>1)
    for n in RHS[1:]:
        masks[f'rhs{n}']=rhs==n
    pairs=[(m+':'+ls,V+':'+ls) for m,ls in product((C,V3,W),LS)]
    pairs.extend((m+':'+ls,m+':guarded') for m,ls in product((C,V3,W,V),LS[:2]))
    pairs.extend([('cusparse:svd','adaptive_v4:guarded'),('adaptive_v3:hybrid','adaptive_v4:guarded')])
    extra=[('cusparse:svd','adaptive_v3:hybrid'),('cusparse:svd','adaptive_v4:hybrid')]
    published={(r['scope'],r['baseline'],r['candidate'],r['metric']):r
               for r in read(R4/'round4_solvers.csv')}
    checked=set()
    rows=[]
    bounds=[]
    for a,b in pairs+extra:
        x,y=main[a],main[b]
        t=x['total_ms']
        other=t-x['plan_av_ms']
        sub=med(t)/med(other+y['plan_av_ms'])
        free=med(t)/med(other)
        same_ls=a.split(':')[1]==b.split(':')[1]
        if same_ls:
            for i,(name,s) in enumerate(cases):
                bounds.append(dict(matrix=name,rhs=s,baseline=a,candidate=b,base_ms=med(t)[i],
                                   candidate_ms=med(y['total_ms'])[i],measured=med(t)[i]/med(y['total_ms'])[i],
                                   replace_plan_av=sub[i],eliminate_plan_av=free[i]))
        for metric in ('total_ms','plan_av_ms','av_ms','ls_ms'):
            left,right=(diag[a],diag[b]) if metric=='ls_ms' else (x,y)
            ta,tb=left[metric],right[metric]
            ma,mb=med(ta),med(tb)
            for scope,mask in masks.items():
                r=ma[mask]/mb[mask]
                lo,hi=interval(names[mask],r)
                paired=gm(med(ta[mask]/tb[mask]))
                stats=dict(speedup=gm(r),ci_low=lo,ci_high=hi,paired_median_gm=paired,
                           wins=int(sum(r>1)),wins_5pct=int(sum(r>1.05)),losses_5pct=int(sum(r<1/1.05)))
                index=scope,a,b,metric
                if (a,b) in pairs:
                    stored=published[index]
                    for k,v in stats.items():
                        require((v=='' and stored[k]=='') or
                                (v!='' and abs(float(stored[k])-float(v))<5.01e-7),f'Mismatch {index} {k}')
                    checked.add(index)
                model=same_ls and metric=='total_ms'
                rows.append(dict(scope=scope,baseline=a,candidate=b,metric=metric,cases=int(mask.sum()),
                            **stats,sum_med_ms_ratio=ma[mask].sum()/mb[mask].sum(),
                            replace_plan_av=gm(sub[mask]) if model else '',
                            eliminate_plan_av=gm(free[mask]) if model else ''))
    require(checked==set(published),'Unverified published rows')
    save('solve_effects',rows)
    save('solve_bounds',bounds)
    print('Checked summary rows:',len(checked))


def projection():
    rows=[]
    expect={(m,q,s) for m in ('bcsstk17','sherman3','bar')
            for q,s in ((1,1),(4,4),(8,16),(16,16),(32,32))}
    for ls in LS:
        raw=read(R4/f'projection_{ls}.csv')
        require(len(raw)==len(expect) and {(r['matrix'],int(r['q']),int(r['rhs'])) for r in raw}==expect
                and all(r['rank']==r['q'] for r in raw),'Projection coverage/rank')
        rows.append(dict(mode=ls,groups=len(raw),**{
            k:max(float(r[k]) for r in raw) for k in ('orthogonality','residual_ratio','relative_to_fp64')}))
    save('solve_projection',rows)


def check_hints(cases,main,spec):
    # Replay route lookups only. A hypothetical different plan is never timed.
    manifest=json.loads((R4/'routes.json').read_text(encoding='utf8'))['v4']
    routes={(r['k'],r['reuse'],r['scale']):r for r in manifest}
    horizons=(1,8,16,32)
    rows=[]
    for i,(m,k) in enumerate(cases):
        pc=spec['matrices'][m]['pc']
        hint=spec['reuse_hint'][pc]
        f=spec['features'][m]
        size='large' if f['rows']>=196608 else 'mid'
        methods=[V+':'+s for s in LS]
        steps=int(main[methods[0]]['steps'][i,0])
        horizon=max(h for h in horizons if h<=steps)
        by_n={n:routes[k,n,size][f['kind4']] for n in horizons}
        require(all(by_n[hint]==main[method]['chosen'][i] and
                    (main[method]['steps'][i]==steps).all() for method in methods),
                'Joint LS/hint consistency')
        rows.append(dict(matrix=m,rhs=k,pc=pc,hint=hint,observed_calls=steps,
                         observed_bucket=horizon,actual=by_n[hint],replayed=by_n[horizon],
                         changed=int(by_n[hint]!=by_n[horizon]),
                         **{'if_hint_'+str(n):v for n,v in by_n.items()}))
    save('solve_hints',rows)


def history(cases,main,spec):
    old_spec,old_cases,old=data(R3)
    require(all(old_spec['matrices'][m]==v for m,v in spec['matrices'].items() if m!=BIG)
            and all(old_spec[k]==spec[k] for k in
                    ('widths','tol','refresh','seed','initial','ilu_params','AV','LS','maxiter','reuse_hint')),
            'Historical inputs or stopping criterion changed')
    rows=[]
    for i,(m,s) in enumerate(old_cases):
        j=cases.index((m,s))
        c='cusparse:svd'
        a='adaptive_v3:hybrid'
        b='adaptive_v4:guarded'
        u,v=[np.median(old[method]['total_ms'][i]) for method in (c,a)]
        x,y,z=[np.median(main[method]['total_ms'][j]) for method in (c,a,b)]
        rows.append(dict(matrix=m,rhs=s,r3_v3_route=old[a]['chosen'][i],r4_v3_route=main[a]['chosen'][j],
                     r4_v4_route=main[b]['chosen'][j],r3_base_ms=u,r3_v3_ms=v,r3_base_over_v3=u/v,
                     r4_base_ms=x,r4_v3_ms=y,r4_v4_ms=z,r4_base_over_v3=x/y,
                     r4_base_over_v4=x/z,r4_v3_over_v4=y/z))
    save('solve_history',rows)


if __name__=='__main__':
    for (folder,name),digest in DIGESTS.items():
        require(sha256((folder/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,
                'Archive hash mismatch '+name)
    OUT.mkdir(parents=True,exist_ok=True)
    spec,cases,main=data(R4)
    _,_,diag=data(R4,True)
    require(set(main)==set(METHODS)==set(diag),'Method grid')
    case_table(cases,main,diag)
    effects(cases,main,diag)
    projection()
    history(cases,main,spec)
    check_hints(cases,main,spec)
