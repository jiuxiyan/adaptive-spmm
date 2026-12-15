"""Time host decision code only on reconstructed CSR structures, without GPU calls."""
import json
import platform
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spmm import policy
from spmm.datasets import tests
from spmm.dispatch_v2 import calibrated
from spmm.cpu_backend import analyze
from spmm.experiment import write_rows
from spmm.stats import read

RUN=ROOT/'benchmarks/rtx4060/RTX4060_20261214T173400Z-418'
OUT=ROOT/'docs/round1-audit'
REPS=50
BLOCKS=11


def main():
    # Reuse the archived calibration only. Host-only routing has no device plan.
    meta=json.loads((RUN/'cal_run.json').read_text())
    host=SimpleNamespace(name=meta['backend'],metadata=lambda:meta['device'])
    policy.load_profile(host,RUN)
    routes=calibrated(RUN,allow_warp=False)
    rows=[]
    ref={(r['matrix'],int(r['k']),int(r['N'])):r['chosen'] for r in read(RUN/'test_median.csv')
         if r['method']=='adaptive'}
    inputs={r['matrix']:r for r in read(RUN/'test_matrices.csv')}
    for name,a in tests():
        if any(abs(v-float(inputs[name][key]))>1e-8 for key,v in analyze(a).items()):
            raise ValueError('Structure mismatch: '+name)
        for k in (1,4,16,32,64):
            for n in (1,8,32):
                choices=[lambda:policy.choose(host,a,k,n),lambda:routes.select(a,k,n)]
                old,new=[fn() for fn in choices]
                if old!=ref[name,k,n]:
                    raise ValueError('V1 route does not match the archive')
                samples=[[],[]]
                for seq in range(BLOCKS):
                    for idx in ((0,1) if seq%2==0 else (1,0)):
                        fn=choices[idx]
                        start=time.perf_counter_ns()
                        for _ in range(REPS):
                            fn()
                        samples[idx].append((time.perf_counter_ns()-start)/(1000.*REPS))
                rows.append(dict(measurement='host_dispatch_only',matrix=name,k=k,N=n,
                                 v1=old,v2_no_warp=new,v1_us=median(samples[0]),
                                 v2_us=median(samples[1]),blocks=BLOCKS,reps=REPS))
    OUT.mkdir(parents=True,exist_ok=True)
    write_rows(OUT/'host_dispatch.csv',rows)
    print(platform.system(),platform.machine(),platform.python_version())
    for n in (1,8,32):
        block=[r for r in rows if r['N']==n and r['k']>1]
        print(n,*[median(r[f] for r in block) for f in ('v1_us','v2_us')])


if __name__=='__main__':
    main()
