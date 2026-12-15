"""Measure headroom independently of the online policy. Never feeds dispatch."""
from itertools import product
from statistics import median, geometric_mean as gm

from .dispatch_v3 import POOL
from .round2_report import _read
from .stats import read
from .experiment import write_rows


def evaluate(data, keys, trials, pool=POOL):
    """Absolute ratios use measured totals. Fold-specific oracle uses unseen rounds.

    The set of matrices is the same on both sides of each split. No runtime
    profiling cost is charged to the artificial hindsight choices.
    """
    records=[]
    for key in keys:
        cases=data[key]
        methods=pool+('adaptive_v3','width_v3','budget_v3','width_only')
        if any(set(cases.get(m,{})) != set(range(trials)) for m in methods):
            continue
        def cost(m,ids):
            return median(float(cases[m][t]['total_ms']) for t in ids)
        full=range(trials)
        best = min(pool,key=lambda m:cost(m,full))
        w = cost('width_v3',full)
        empirical = w/cost(best,full)
        v3 = cost('adaptive_v3',full)
        folds=[]
        for split in range(3):
            fit=[t for t in full if t%3!=split]
            held=[t for t in full if t%3==split]
            selected=min(pool,key=lambda m:cost(m,fit))
            folds.append(cost('width_v3',held)/cost(selected,held))
        mode=cases['adaptive_v3'][0]['chosen']
        narrow=cases['width_v3'][0]['chosen']
        records.append(dict(matrix=key[0],k=key[1],N=key[2],
                            v3=mode,width=narrow,budget=cases['budget_v3'][0]['chosen'],
                            hindsight_kernel=best,width_over_v3=w/v3,
                            legacy_over_v3=cost('width_only',full)/v3,
                            budget_over_v3=cost('budget_v3',full)/v3,
                            width_over_hindsight=empirical,
                            width_over_crossfit=gm(folds),v3_over_hindsight=v3/cost(best,full),
                            width_ms=w,v3_ms=v3))
    return records


def audit(folder, meta):
    names=[x['matrix'] for x in read(folder/'test_matrices.csv')]
    keys=list(product(names,[x for x in meta['widths'] if x>1],meta['counts']))
    rows=evaluate(_read(folder/'test_raw.csv'),keys,meta['rounds'])
    if not rows:
        (folder/'selection.csv').write_text('matrix,k,N\n',encoding='utf8')
        return ['候选缺失，没有完整组可供事后诊断。']
    write_rows(folder/'selection.csv',rows)
    changed=sum(r['v3']!=r['width'] for r in rows)
    value=lambda field:gm(r[field] for r in rows)
    lines=[f"在候选齐全的 {len(rows)}/{len(keys)} 组中，V3 相对同池列宽基线改变选核 {changed} 次。"
           f"实测几何平均 {value('width_over_v3'):.3f}×，"
           f"{sum(r['width_over_v3']>=2 for r in rows)} 组达到 2×。", '',
           f"若事后逐组取七个固定候选中位耗时的最小值，相对 width_v3 为 {value('width_over_hindsight'):.3f}×。"
           f"按轮次三折分开选择和评估后为 {value('width_over_crossfit'):.3f}×。"
           "这是对当前候选和测量噪声的诊断。事后选择没有计入决策成本，折间仍共享矩阵。"
           "两者均不代表在线实测加速。[逐组记录](selection.csv)"]
    return lines
