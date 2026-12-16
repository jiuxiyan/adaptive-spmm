"""Plot paired R4 contrasts. Run after audit_round4.py and audit_r4_solver.py."""
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FixedLocator

OUT = Path(__file__).resolve().parents[1]/'docs/round4-audit'
font = Path(os.environ.get('CJK_FONT', '/System/Library/Fonts/STHeiti Medium.ttc'))
cjk = FontProperties(fname=font) if font.exists() else FontProperties(family='Noto Sans CJK SC')
ink, gray, teal, blue, orange, line = '#112F46','#50697F','#00776F','#215BA7','#BC4C1F','#DBE5EC'


def records(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r.get('metric','total_ms')=='total_ms' and r['ci_low']:
                yield ((r['scope'],r.get('base',r.get('baseline')),r['candidate']),
                       tuple(float(r[k]) for k in ('speedup','ci_low','ci_high')))


def draw():
    op,sol = dict(records('overview')),dict(records('solve_effects'))
    lib,v,w,old='cusparse','adaptive_v4','width_v4','adaptive_v3'
    fig=plt.figure(figsize=(14.6,8.6),facecolor='white')

    def note(x,y,txt,size=12,color=ink):
        fig.text(x,y,txt,fontproperties=cjk,fontsize=size,color=color,va='center')

    def panel(x,y,title,subtitle,rows,limits,ticks,goal=None):
        note(x,y,title,17)
        note(x,y-.044,subtitle,11,gray)
        ax=fig.add_axes([x+.108,y-.29,.258,.212])
        ax.set_xlim(*limits)
        ax.set_ylim(-.55,len(rows)-.45)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f'{a:g}×' for a in ticks],fontsize=10,color=gray)
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',color=line,lw=.85,zorder=0)
        ax.axvline(1,color=gray,lw=1.2,alpha=.9)
        if goal:
            ax.axvline(goal,color=orange,ls='--',lw=1.3,zorder=1)
        for i,(label,col,(v0,lo,hi)) in enumerate(reversed(rows)):
            ax.text(-.033,i,label,ha='right',va='center',transform=ax.get_yaxis_transform(),
                    fontproperties=cjk,fontsize=12.5,color=ink)
            ax.hlines(i,lo,hi,color=col,lw=3,alpha=.66,zorder=2)
            ax.scatter([v0],[i],s=92,color=col,edgecolors='white',lw=1.1,zorder=3)
            ax.text(1.02,i,f'{v0:.3f}×',va='center',color=col,fontsize=12.3,
                    fontweight='bold',transform=ax.get_yaxis_transform())
    note(.04,.943,'第四轮   |   自研核、调度与斜投影分别带来多少加速',24)
    note(.04,.886,'RTX 4060 Laptop GPU     /     31 个矩阵，465 组多列任务     /     每组 9 轮，含准备时间     /     大于 1× 表示提速',13,gray)
    fig.add_artist(plt.Line2D([.04,.957],[.851,.851],transform=fig.transFigure,color=line,lw=1))
    panel(.04,.801,'01    固定自研核对默认 cuSPARSE','三个点估计达到 1.5×，区间下限均低于目标。',
          [(k.title(),teal if k!='stripe' else gray,op['multi',lib,k]) for k in ('tile','compact','balance','stripe')],
          (.96,1.84),[1.,1.25,1.5,1.75],1.5)
    panel(.525,.801,'02    V4 在同一批任务上更换对照','相对同池列宽策略的收益为调度贡献，虚线标出 2× 目标。',
          [('默认库',blue,op['multi',lib,v]),('打包版库',blue,op['multi','packed_cusparse',v]),
           ('同池列宽策略',teal,op['multi',w,v]),('同场 V3',gray,op['multi',old,v])],
          (.875,2.065),[1.,1.25,1.5,1.75,2.],2.)
    panel(.04,.41,'03    新增大矩阵的复用收益','V4 对默认 cuSPARSE，每个调用次数各 35 组。',
          [(f'调用 {n} 次',orange if n==1 else teal,op['large_N'+str(n),lib,v]) for n in (1,8,32)],
          (.65,1.94),[.75,1.,1.25,1.5,1.75])
    cg,vg,cs=lib+':guarded',v+':guarded',lib+':svd'
    panel(.525,.41,'04    多右端项完整求解的加速来源','5 个系统，15 组。依次替换最小二乘方法和 SpMM。',
          [('仅改最小二乘',blue,sol['multi',cs,cg]),('再换 SpMM',teal,sol['multi',cg,vg]),
           ('两项合计',ink,sol['multi',cs,vg])],(.78,4.06),[1.,1.5,2.,2.5,3.,3.5,4.])
    note(.04,.037,'点为各组加速比的几何平均，横线为按矩阵或系统整组重采样的 95% 区间。各图横轴范围不同。',11,gray)
    fig.savefig(OUT/'rtx4060.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw()
