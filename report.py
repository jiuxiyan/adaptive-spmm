"""Build a compact Markdown summary and an offline, filterable HTML table."""
import json
import argparse
from pathlib import Path
from spmm.stats import read,geomean
from spmm.experiment import write_rows
from verify import check_phase,check_solver,invariant

LABEL={'scipy':'SciPy CSR','spmv':'逐列 SpMV','reg':'固定优化 CSR','csr':'普通 CSR',
       'apple':'Apple Accelerate','bsr':'固定 BSR4','sell':'固定 SELL32','split':'固定分段归约',
       'scipy_bsr':'SciPy BSR4','v0':'初版结构规则','adaptive':'自适应','no_cost':'关闭准备成本判断',
       'no_width':'决策宽度固定为 16','cusparse':'cuSPARSE 默认','cusparse2':'cuSPARSE CSR ALG2',
       'csr4':'固定 CSR 四列复用','ge_crc':'GE-SpMM 行缓存机制复现'}


def asnum(row):
    out={}
    for key,x in row.items():
        try:
            out[key]=float(x)
        except ValueError:
            out[key]=x
    return out


def build(folder):
    cal=check_phase(folder,'cal')
    test=check_phase(folder,'test')
    invariant(not cal.intersection(test),'overlapping inputs')
    check_solver(folder)
    meta=json.loads((folder/'test_run.json').read_text())
    info=json.loads((folder/'solve_run.json').read_text())
    if meta['backend']!=info['backend'] or meta['device']!=info['device']:
        raise ValueError('inconsistent measurement sources')
    cpu=meta['backend']=='cpu'
    base='scipy' if cpu else 'cusparse'
    strong='reg' if cpu else 'csr4'
    if cpu:
        device=meta['device']['system']+' · CPU'
    else:
        device=meta['device']['device']+' · CUDA'
    tests=[asnum(r) for r in read(folder/'test_median.csv')]
    cases={}
    for row in tests:
        key=(row['matrix'],row['k'],row['N'])
        cases.setdefault(key,{})[row['method']]=row
    solves={}
    for row in read(folder/'solve_median.csv'):
        row=asnum(row)
        key=(row['matrix'],row['rhs'])
        solves.setdefault(key,{})[row['method']]=row
    opdata=[]
    for (mat,k,N),vs in cases.items():
        a=vs['adaptive']
        opdata.append(dict(m=mat,k=k,n=N,c=a['chosen'],t=a['total_ms'],p=a['prepare_ms'],
                           b={z:v['total_ms'] for z,v in vs.items() if z!='adaptive'}))
    table=[]
    for (mat,k),vs in solves.items():
        a=vs['adaptive']
        for method,b in vs.items():
            if method=='adaptive':
                continue
            ok=all(x['success']==x['trials'] for x in (a,b))
            table.append(dict(matrix=mat,rhs=int(k),baseline=method,chosen=a['chosen'],success=ok,
                              baseline_ms=b['total_ms'],adaptive_ms=a['total_ms'],
                              baseline_av_ms=b['av_ms'],adaptive_av_ms=a['av_ms'],
                              speedup=b['total_ms']/a['total_ms'] if ok else None,
                              av_speedup=b['av_ms']/a['av_ms'] if ok else None,
                              av_prep_speedup=(b['av_ms']+b['prepare_ms'])/(a['av_ms']+a['prepare_ms']) if ok else None,
                              steps=a['steps'],previous_steps=b['steps'],max_residual=a['residual']))
    write_rows(folder/'solve_comparison.csv',table)
    def speed(z):
        return [row['b'][z]/row['t'] for row in opdata if row['k']>1 and z in row['b']]
    def g(vals):
        return f'{geomean(vals):.3f}×' if vals else '无匹配'
    sr=[r for r in table if r['rhs']>1 and r['baseline']==base and r['success']]
    sr_all=[r for r in table if r['rhs']>1 and r['baseline']==base]
    n_ok=int(sum(group['adaptive']['success'] for group in solves.values()))
    n=int(sum(group['adaptive']['trials'] for group in solves.values()))
    intro='此表来自本机 CPU 实测，不包含 NVIDIA GPU 性能。' if cpu else '此表来自 CUDA 真机实测。完整时间含主机端调度、数据准备与同步。'
    sname=LABEL[base]
    md=['# 自适应 SpMM 与多右端项投影实测', '',device,'',intro,'',
        f'独立评测使用 {len(test)} 组输入，计时重复 {meta["rounds"]} 次后取中位数。下表仅统计宽度大于 1 的输入。加速比为对照耗时除以自适应耗时，跨输入取几何平均。','',
        '| 对照 | 组合数 | 自适应更快 | 加速比 |','|---|---:|---:|---:|']
    for meth in [base,strong,'spmv','v0','no_cost','no_width']+[z for z in meta['methods'] if z not in {base,strong,'spmv','v0','no_cost','no_width','adaptive'}]:
        vals=speed(meth)
        md.append(f'| {LABEL.get(meth,meth)} | {len(vals)} | {sum(v>1 for v in vals)} | {g(vals)} |')
    md+=['','## 式（3.12）的完整求解','',
         f'自适应方案通过 {n_ok}/{n} 次逐列真残差检查。下表对照 {sname}，只对双方全部收敛的 {len(sr)}/{len(sr_all)} 组多右端项任务计算加速比。','',
         f'累计 AV 加速 {g([r["av_speedup"] for r in sr])}，计入乘法准备后为 {g([r["av_prep_speedup"] for r in sr])}，完整求解为 {g([r["speedup"] for r in sr])}。','',
         '| 系统 | 右端项 | 对照 ms | 自适应 ms | 完整加速 | 最大相对残差 |','|---|---:|---:|---:|---:|---:|']
    for r in sr_all:
        score=f'{r["speedup"]:.3f}×' if r['success'] else '未收敛'
        md.append(f'| {r["matrix"]} | {r["rhs"]} | {r["baseline_ms"]:.3f} | {r["adaptive_ms"]:.3f} | {score} | {r["max_residual"]:.3e} |')
    md+=['','所有右端项均由已知解制造。shifted_bcsstk17 经过行归一化和平移，sherman3 为原矩阵，其他两个系统由离散模板生成。实际使用的输入见本次运行记录。','']
    (folder/'summary.md').write_text('\n'.join(md),encoding='utf8')
    values=dict(ops=opdata,solves=table,names=LABEL,base=base,methods=meta['methods'],
                device=device,rounds=meta['rounds'],note=intro,ok=n_ok,total=n)
    html=Path(__file__).with_name('viewer.html.in').read_text()
    (folder/'view.html').write_text(html.replace('__DATA__',json.dumps(values,ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('folder',type=Path,nargs='?',default=Path('results/cpu'))
    build(arg.parse_args().folder)
