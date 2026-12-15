"""Generate an R3 forest plot from audit_round3.py tables."""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parents[1]/'docs/round3-audit'
FONTFILE = Path(os.environ.get('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc'))
FONT = (FontProperties(fname=FONTFILE) if FONTFILE.exists()
        else FontProperties(family='Noto Sans CJK SC'))


def load(file, metric):
    with (OUT/(file+'.csv')).open(encoding='utf8') as f:
        return {(r['scope'],r['baseline'],r['candidate']):
                (int(r['groups']),float(r[metric]),float(r['low']),float(r['high']))
                for r in csv.DictReader(f) if r['low']}


def draw():
    ops=load('operators','speedup')
    ls=load('solvers','total_ms')
    lib='cusparse'
    pack='packed_cusparse'
    v='adaptive_v3'
    w='width_v3'
    groups=[
        ('01   自研核的总时间', '固定核目标 1.5×',1.5,[
            ('Tile','默认库',ops['multi',lib,'tile']),
            ('Stripe','默认库',ops['multi',lib,'stripe']),
            ('Tile','同样打包的库',ops['multi',pack,'tile']),
            ('Stripe','同样打包的库',ops['multi',pack,'stripe'])]),
        ('02   V3 整体效果和调度贡献', '同池调度目标 2×',2.,[
            ('V3 整体','默认库',ops['multi',lib,v]),
            ('V3 调度','仅按列宽',ops['multi',w,v]),
            ('其中长尾矩阵','仅按列宽',ops['tail',w,v]),
            ('其余矩阵','仅按列宽',ops['other',w,v]),
            ('至少 5 万行','仅按列宽',ops['rows_ge50k',w,v])]),
        ('03   多右端项斜投影完整求解', '相同的 4 个系统与 3 种多右端项数',None,[
            ('只换乘法','两端用混合求解',ls['multi',lib+':hybrid',v+':hybrid']),
            ('只换最小二乘','两端用默认库',ls['multi',lib+':svd',lib+':hybrid']),
            ('两项同时替换','默认库与 SVD',ls['multi',lib+':svd',v+':hybrid'])])]

    ink, slate, pale = '#122F43','#50697A','#EAF2F6'
    teal, orange, gray = '#007367','#B7550F','#758DA0'
    fig=plt.figure(figsize=(12.0,9.4),dpi=150)
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1200)
    ax.set_ylim(940,0)
    ax.axis('off')

    def text(x,y,t,sz=11,c=ink,ha='left'):
        ax.text(x,y,t,va='center',ha=ha,fontproperties=FONT,fontsize=sz,color=c)
    def x(v):
        return 366+(v-.80)*258

    text(35,40,'第三轮 GPU 实测   /   乘法、调度与完整求解的收益',19)
    text(1164,41,'RTX 4060 Laptop GPU   ·   WSL2',11,slate,'right')
    text(35,83,'圆点为几何平均，横线为按矩阵重采样的 95% 区间。大于 1 表示候选更快。',11,slate)
    ax.plot([856,887],[83,83],color=orange,ls='--',lw=1.5)
    text(897,83,'目标',11,orange)
    ax.plot([994,1025],[83,83],color=gray,lw=2.4)
    text(1034,83,'区间包含 1',11,slate)
    for xx,label,align in ((40,'测量范围','left'),(185,'对照或固定项','left'),(329,'组数','center'),
                           (962,'加速比','center'),(1097,'95% 区间','center')):
        text(xx,125,label,10.5,slate,align)
    for tick in (1,1.5,2,2.5):
        text(x(tick),125,f'{tick:g}×',10.6,slate,'center')
    top=148
    for heading,note,target,lines in groups:
        ax.add_patch(plt.Rectangle((25,top),1150,39,fc=pale,ec='none'))
        text(40,top+20,heading,12.5)
        text(1158,top+20,note,11.3,orange if target else slate,'right')
        for tick in (1,1.5,2,2.5):
            guide=orange if tick==target else '#A6B8C5' if tick==1 else '#DEE7ED'
            ax.plot([x(tick)]*2,[top+39,top+44+len(lines)*43],lw=1.2 if tick in (target,1) else .8,
                    ls='--' if tick==target else '-',color=guide,zorder=0)
        y=top+65
        for name,ref,(n,v,a,b) in lines:
            color=gray if a<=1<=b else teal if a>1 else orange
            text(40,y,name,11.1)
            text(185,y,ref,10.4,slate)
            text(329,y,str(n),10.8,slate,'center')
            ax.plot([x(a),x(b)],[y]*2,lw=3,color=color,solid_capstyle='round')
            ax.scatter(x(v),y,s=64,color=color,ec='white',lw=1,zorder=4)
            text(962,y,f'{v:.3f}×',11.2,color,'center')
            text(1097,y,f'{a:.3f} – {b:.3f}',10.5,slate,'center')
            y+=43
        top=y-9
    ax.plot([34,1167],[838,838],color='#DCE6EC',lw=1.)
    text(36,863,'算子含准备与 N 次调用。仅按列宽的对照可选同样的七种方案。长尾要求最长行至少 256 项且行长变异系数至少 1.5。',10.3,slate)
    text(36,892,'长尾组和至少 5 万行组存在交集。至少 5 万行的四个矩阵全部为合成输入，最大 131,072 行。',10.3,slate)
    text(36,921,'完整求解中，乘法由 cuSPARSE 默认切换到 V3，最小二乘由直接 SVD 切换到 GPU 薄 QR 与 CPU 小矩阵求解。',10.3,slate)
    fig.savefig(OUT/'rtx4060.png',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
