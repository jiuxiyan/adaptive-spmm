import csv
import statistics as stats
from pathlib import Path
import numpy as np
from .experiment import write_rows


def read(path):
    with open(path,encoding='utf8') as f:
        return list(csv.DictReader(f))


def aggregate(folder,phase):
    groups={}
    for r in read(folder/f'{phase}_raw.csv'):
        key=(r['matrix'],int(r['k']),int(r['N']),r['method'])
        groups.setdefault(key,[]).append(r)
    out=[]
    for (name,k,n,method),rs in sorted(groups.items()):
        selected='+'.join(sorted({r['chosen'] for r in rs}))
        times=[float(x['total_ms']) for x in rs]
        item=dict(matrix=name,k=k,N=n,method=method,chosen=selected,trials=len(rs))
        for key in ['total_ms','prepare_ms','call_ms','gflops','rel','component']:
            rule=max if key in ('rel','component') else stats.median
            item[key]=rule(float(x[key]) for x in rs)
        item['iqr_ms']=float(np.percentile(times,75)-np.percentile(times,25))
        out.append(item)
    write_rows(folder/f'{phase}_median.csv',out)


def geomean(vals):
    return float(np.exp(np.log(list(vals)).mean()))


def comparisons(folder):
    table=read(folder/'test_median.csv')
    import json
    metadata=json.loads((folder/'test_run.json').read_text())
    methods=metadata['methods']
    candidates=['reg','csr','split','bsr','sell','scipy'] if metadata['backend']=='cpu' else ['csr','csr4','split','bsr','sell','cusparse','cusparse2']
    raw={}
    for row in table:
        key=(row['matrix'],int(row['k']),int(row['N']))
        raw.setdefault(key,{})[row['method']]=row
    runs=[]
    for (mat,k,n),data in raw.items():
        if 'adaptive' not in data:
            raise ValueError('missing adaptive run')
        record=data['adaptive']
        t=float(record['total_ms'])
        fastest=min((j for j in candidates if j in data),key=lambda j:float(data[j]['total_ms']))
        out=dict(matrix=mat,k=k,N=n,chosen=record['chosen'],total_ms=t,best=fastest,
                 regret=t/float(data[fastest]['total_ms']))
        for met in methods:
            out['vs_'+met]=float(data[met]['total_ms'])/t if met in data else ''
        runs.append(out)
    write_rows(folder/'test_comparison.csv',runs)
    summaries=[]
    subsets={'all':runs,'multi':[r for r in runs if r['k']>1],
             'public':[r for r in runs if r['matrix'] not in ('coupled4','zipf','upwind')],
             'public_multi':[r for r in runs if r['matrix'] not in ('coupled4','zipf','upwind') and r['k']>1]}
    for key in ['N','k','matrix']:
        for v in sorted({x[key] for x in runs}):
            subsets[f'{key}={v}']=[x for x in runs if x[key]==v]
    for group,sub in subsets.items():
        for met in methods:
            values=[x['vs_'+met] for x in sub if x['vs_'+met]!='']
            if not values:
                continue
            summaries.append(dict(group=group,baseline=met,cases=len(values),speedup=geomean(values),
                                  faster=sum(x>1 for x in values),over_5pct=sum(x>1.05 for x in values),
                                  slower_5pct=sum(x<1/1.05 for x in values),worst=min(values),best=max(values)))
    write_rows(folder/'test_summary.csv',summaries)
    return runs,summaries
