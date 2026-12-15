"""Counterfactual path comparison. No new GPU execution, no timing predictions."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from statistics import median
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spmm.dispatch_v2 import calibrated, default
from spmm.datasets import tests
from spmm.experiment import write_rows
from spmm.cpu_backend import analyze
from spmm.stats import read, geomean

RUN=ROOT/'benchmarks/rtx4060/RTX4060_20261214T173400Z-418'
OUT=ROOT/'docs/round1-audit'


def replay():
    # Freeze decisions *before* opening any test timing.
    routes=calibrated(RUN,allow_warp=False)
    decisions={}
    features={r['matrix']:r for r in read(RUN/'test_matrices.csv')}
    for name,a in tests():
        ref=features[name]
        if (int(ref['rows']),int(ref['cols']),int(ref['nnz']))!=(*a.shape,a.nnz):
            raise ValueError('nonmatching structure: '+name)
        if any(abs(float(ref[f])-v)>1e-8 for f,v in analyze(a).items()):
            raise ValueError('nonmatching features: '+name)
        for k in (1,4,16,32,64):
            for n in (1,8,32):
                decisions[name,k,n]=routes.select(a,k,n)
    costs=defaultdict(lambda:defaultdict(list))
    old={}
    for row in read(RUN/'test_raw.csv'):
        key=row['matrix'],int(row['k']),int(row['N'])
        costs[key][row['method']].append(float(row['total_ms']))
        if row['method']=='adaptive':
            old[key]=row['chosen']
    if decisions.keys()!=old.keys():
        raise ValueError('unpaired test set')
    detail=[]
    for (m,k,n),new in sorted(decisions.items()):
        key=(m,k,n)
        v1=old[key]
        fixed={j:median(t) for j,t in costs[key].items()}
        detail.append(dict(matrix=m,k=k,N=n,original=v1,replay=new,changed=int(new!=v1),
             original_fixed_ms=fixed[v1],replay_fixed_ms=fixed[new],
             original_over_replay=fixed[v1]/fixed[new],csr_over_replay=fixed['csr']/fixed[new],
             default_over_replay=fixed[default(k)]/fixed[new]))
    # Compare paths on exactly the same fixed-method timings for BOTH policies.
    # The extra budget is a sensitivity check, NOT an estimate of actual overhead.
    sums=[]
    for label,subset in [('all',detail),('multi',[r for r in detail if r['k']>1]),
                         ('k64',[r for r in detail if r['k']==64]),
                         ('public_multi',[r for r in detail if r['k']>1 and r['matrix'] not in ('zipf','upwind','coupled4')])]:
        for extra_us in (0,5,10,25,50):
            ratio=[r['original_fixed_ms']/(r['replay_fixed_ms']+extra_us/1000) for r in subset]
            sums.append(dict(scope=label,extra_us=extra_us,cases=len(subset),
                         changes=sum(r['changed'] for r in subset),faster=sum(x>1 for x in ratio),
                         slower=sum(x<1 for x in ratio),ratio=geomean(ratio),
                         vs_csr=geomean(r['csr_over_replay']/(1+extra_us/1000/r['replay_fixed_ms']) for r in subset),
                         vs_width_only=geomean(r['default_over_replay']/(1+extra_us/1000/r['replay_fixed_ms']) for r in subset)))
    OUT.mkdir(exist_ok=True)
    write_rows(OUT/'replay_paths.csv',detail)
    write_rows(OUT/'replay_sensitivity.csv',sums)
    write_rows(OUT/'replay_calibration.csv',routes.manifest())
    print('Archived fixed-path proxy only. No new CUDA timings.')
    print('V2 without warp_row',Counter(decisions.values()))


if __name__=='__main__':
    replay()
