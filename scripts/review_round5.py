"""Recompute the R5 errata as Markdown on stdout. No CUDA, refitting or archive writes."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from spmm import round5_report as r
from spmm import round5_design as design


def review(folder):
    folder=Path(folder)
    data,meta,rounds=r._load(folder)
    widths=sorted(k for group in design.WIDTHS.values() for k in group)
    keys=sorted(product(meta,widths,design.REUSE))
    if rounds!=design.REPEATS or set(data)!=set(keys) or any(
            sum(m['phase']==phase for m in meta.values())!=size for phase,size in design.TEST.items()):
        raise ValueError('expected the complete formal R5 test and hold5 grid')
    keys=[key for key in keys if key[1]>1]
    pairs=[(r.W5,m) for m in (r.V5,*r.NEW_SCHEDULES)]
    pairs+=[(m,r.V5) for m in (*r.NEW_SCHEDULES,r.LIB,'simple_v5',r.A4)]
    pairs+=[('v5_initial',m) for m in r.ABLATIONS]
    rows=[r.pair(data,keys,'multi',b,c,'total_ms',rounds) for b,c in pairs]
    rows.extend(r._upload_rows(data,meta,rounds,keys))
    if any(row['matched']!=row['eligible'] for row in rows):
        raise ValueError('incomplete paired scores. Check the full archive with spmm.round5_verify')
    ops={(row['scope'],row['baseline'],row['candidate'],row['metric']):row for row in rows}
    choices=[dict(matrix=name,k=k,N=n,**r._oracle(data[name,k,n],k,rounds)) for name,k,n in keys]
    space=r._space(choices)
    if not space or any(row['common_groups']!=row['eligible'] for row in space):
        raise ValueError('incomplete comparison pools')
    text=['# 第五轮归档复核','',
          f'正式算子 {len(keys)} 组多列，每组 {rounds} 轮。以下均由原始计时复算，归档保持不变。','',
          '## 调度与原规则消融','',*r._schedule_text(ops),'',
          '## 逐组最快与三折择优','',*r._space_text(space),'',
          '## 同核上传方式','',*r._upload_text(ops,r._transfer(folder)),'']
    solves,note,_,_=r._solve(folder)
    info=json.loads((folder/'solve_run.json').read_text())
    index=r._solve_index(solves)
    text+=['## 多右端项求解','',note,'',
           '两边固定 guarded。正式主表取 solve_raw.csv，累计 AV 的诊断列单独使用 solve_diagnostics.csv。','',
           '| 对照 → V5 | 匹配 / 应测 | 正式 AV | 正式准备加 AV | 正式完整求解 | 诊断 AV |',
           '|---|---:|---:|---:|---:|---:|']
    for base in (r.LIB,r.W5,r.A4):
        key='multi',base+':guarded',r.V5+':guarded'
        raw=[index[('raw',info['rounds'],*key,m)] for m in ('av_ms','plan_av_ms','total_ms')]
        diag=index[('diagnostics',info['diagnostic_rounds'],*key,'av_ms')]
        if any(t['matched']!=t['eligible'] for t in (*raw,diag)):
            raise ValueError('incomplete solver comparison')
        scores=' | '.join(r._format(t) for t in (*raw,diag))
        text.append(f'| {base} → V5 | {r._cover(raw[-1])} | {scores} |')
    return '\n'.join(text)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(review(cli.parse_args().folder))
