"""Optional visual for the archived operator and projection comparisons."""
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

out=Path(__file__).resolve().parents[1]/'docs/round1-audit'
fontfile=os.environ.get('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc')
font=FontProperties(fname=fontfile) if Path(fontfile).is_file() else FontProperties(family='Noto Sans CJK SC')
def records(name):
    with (out/name).open(encoding='utf8') as f:
        return { (r['scope'],r['baseline'],r.get('part','')):r for r in csv.DictReader(f)}
ops=records('operators.csv')
solves=records('solvers.csv')
groups=[
 ('01   多列 SpMM  ·  与不同基线比较',[
    ('cuSPARSE 默认',ops['multi','cusparse','']),('普通 CSR',ops['multi','csr','']),
    ('四列复用 CSR',ops['multi','csr4','']),('GE-SpMM 行缓存复现',ops['multi','ge_crc',''])]),
 ('02   复用同一稀疏矩阵  ·  与 cuSPARSE 默认比较',[
    (f'调用 {n} 次',ops[f'multi_N{n}','cusparse','']) for n in (1,8,32)]),
 ('03   多右端项斜投影  ·  与 cuSPARSE 默认比较',[
    ('仅累计 AV',solves['multi','cusparse','av']),('乘法准备 + AV',solves['multi','cusparse','plan_and_av']),
    ('完整求解',solves['multi','cusparse','total'])])]
fig=plt.figure(figsize=(11,8),dpi=140)
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1100);ax.set_ylim(800,0);ax.axis('off')
ink='#112f46';muted='#51677d';accent='#08756c';warm='#b34f25'
def label(x,y,t,sz=11,c=ink,align='left'):
    ax.text(x,y,t,fontproperties=font,fontsize=sz,color=c,va='center',ha=align)
def loc(x): return 325+(x-.8)*515
label(35,40,'RTX 4060 Laptop GPU   /   首轮自适应 SpMM 实测',18)
label(35,77,'横轴为对照耗时除以自适应耗时。圆点是几何平均，横线是按矩阵重采样的 95% 区间。',11,muted)
label(1047,39,'WSL2  ·  FP32 SpMM',10,muted,'right')
for tick in (.8,1.,1.2,1.4,1.6,1.8):
    x=loc(tick)
    ax.plot([x,x],[132,724],color='#6c879a' if tick==1 else '#e1e8ec',lw=1.2 if tick==1 else .8,zorder=0)
    label(x,116,f'{tick:.1f}×',10,muted,'center')
label(955,116,'加速比',10,muted,'center');label(1045,116,'胜 / 总数',10,muted,'center')
y=151
for g,rows in groups:
    ax.add_patch(plt.Rectangle((23,y-16),1055,32,color='#edf3f6',ec='none'))
    label(36,y,g,11.5)
    y+=41
    for name,d in rows:
        a,b,v=[float(d[k]) for k in ('ci_low','ci_high','speedup')]
        color=accent if a>1 else warm if b<1 else muted
        ax.plot([loc(a),loc(b)],[y,y],lw=3,color=color,solid_capstyle='round')
        ax.scatter([loc(v)],[y],s=69,color=color,edgecolor='white',linewidth=1,zorder=3)
        label(43,y,name);label(955,y,f'{v:.3f}×',11,color,'center')
        label(1045,y,d['wins']+' / '+d['cases'],10,ink,'center')
        y+=44
    y+=10
label(35,752,'大于 1 表示自适应更快。加速比跨越 1 的区间用灰色表示。每组 5 轮，先取中位数。',10,muted)
label(35,777,'算子共 14 个矩阵，求解共 4 个系统。区间反映本批输入构成的敏感度，未覆盖所有计时波动。',10,muted)
fig.savefig(out/'rtx4060.png',dpi=140,facecolor='white')
