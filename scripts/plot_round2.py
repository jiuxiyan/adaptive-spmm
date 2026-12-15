"""Draw the archived second-round measurements and hindsight estimates."""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


OUT = Path(__file__).resolve().parents[1] / 'docs/round2-audit'
FONTFILE = Path(os.environ.get('CJK_FONT', '/System/Library/Fonts/STHeiti Medium.ttc'))
FONT = (FontProperties(fname=FONTFILE) if FONTFILE.is_file() else
        FontProperties(family='Noto Sans CJK SC'))


def record(name, **filters):
    with (OUT / (name + '.csv')).open(encoding='utf8', newline='') as f:
        row, = (r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items()))
    return row


def data():
    def item(title, row, field, estimate=False):
        return title, int(row['cases']), float(row[field]), estimate

    def fixed(title, metric):
        row = record('fixed', scope='multi', method='csr4', metric=metric)
        return item(title, row, 'vs_cusparse')

    def offline(title, fold):
        return item(title, record('selection', scope='multi', fold=fold), 'over_width_only', True)

    solver = record('projection_summary', ls='svd')
    return [
        ('01   四列复用 CSR  /  对照 cuSPARSE 默认', '目标 1.5×，争取超过 2×', (1.5, 2.0), [
            fixed('CUDA 事件 · 连续调用', 'event'),
            fixed('交错试验 · 仅调用段', 'call'),
            fixed('交错试验 · 准备与调用', 'total')]),
        ('02   选核策略  /  对照仅看列宽的 width_only', '调度净收益目标 2×', (2.0,), [
            item('V2 在线调度', record('preparation', scope='multi'), 'v2_vs_width_only'),
            offline('逐例最优 · 同轮选取与评估', 'same'),
            offline('逐例选核 · 留出轮次评估', 'cross')]),
        ('03   多右端项斜投影  /  V2 对照 cuSPARSE 默认', '两端均使用 SVD', (), [
            item('累计 AV 乘法', solver, 'av_speedup'),
            item('乘法计划准备与 AV', solver, 'plan_av_speedup'),
            item('完整求解', solver, 'solve_speedup')])
    ]


def draw():
    ink, muted, teal = '#132e45', '#4b6274', '#00766b'
    grid, neutral, amber = '#dce6ec', '#8a9faf', '#a95818'
    fig = plt.figure(figsize=(12, 8.6), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1200)
    ax.set_ylim(860, 0)
    ax.axis('off')

    def label(x, y, text, size=12, color=ink, align='left'):
        ax.text(x, y, text, fontproperties=FONT, fontsize=size, color=color,
                ha=align, va='center')

    def loc(v):
        return 406 + (v - 1) * 450

    def mark(x, y, hollow):
        ax.scatter(x, y, s=64, marker='D' if hollow else 'o',
                   facecolor='white' if hollow else teal,
                   edgecolor=muted if hollow else 'white', linewidth=1.3, zorder=4)

    label(39, 39, '第二轮 GPU 实验   /   从 SpMM 到斜投影求解', 19)
    label(1160, 39, 'RTX 4060 Laptop GPU   ·   WSL2', 12, muted, 'right')
    label(40, 82, '加速比为对照耗时除以候选耗时，跨组取几何平均。大于 1 表示候选更快。', 11, muted)
    mark(816, 82, False)
    label(835, 82, '实测', 11, muted)
    mark(915, 82, True)
    label(934, 82, '离线诊断', 11, muted)
    ax.plot([1050, 1082], [82, 82], color=amber, lw=1.4, ls='--')
    label(1092, 82, '目标', 11, muted)
    ticks = (1., 1.25, 1.5, 1.75, 2., 2.25)
    for tick in ticks:
        label(loc(tick), 127, f'{tick:g}×', 10.5, muted, 'center')
    label(47, 127, '测量或估计范围', 10.5, muted)
    label(315, 127, '组数', 10.5, muted, 'center')
    label(1116, 127, '加速比', 10.5, muted, 'center')
    for i, (heading, note, targets, rows) in enumerate(data()):
        top = 153 + i*197
        ax.add_patch(plt.Rectangle((28, top), 1144, 40, color='#edf3f6', ec='none'))
        label(44, top+20, heading, 12.5)
        label(1154, top+20, note, 11.5, amber if targets else muted, 'right')
        for tick in ticks:
            color = amber if tick in targets else neutral if tick == 1 else grid
            ax.plot([loc(tick)]*2, [top+40, top+180], color=color,
                    lw=1.1 if tick in targets or tick == 1 else .7,
                    ls='--' if tick in targets else '-', zorder=0)
        for j, (name, count, speed, diagnostic) in enumerate(rows):
            y = top + 65 + j*46
            color = muted if diagnostic else teal
            label(45, y, name, 11.5, muted if diagnostic else ink)
            label(315, y, str(count), 11, muted, 'center')
            ax.plot([loc(1.), loc(speed)], [y, y], lw=3.2,
                    color=color, alpha=.68, solid_capstyle='round')
            mark(loc(speed), y, diagnostic)
            label(1116, y, f'{speed:.3f}×', 12, color, 'center')
    ax.plot([36, 1164], [749, 749], color=grid, lw=1)
    label(41, 775, '算子覆盖 20 个矩阵与 4 种多列宽度。事件计时可能包含发射间隙。交错试验另含 3 种复用次数，每组取 9 轮中位数。', 10.4, muted)
    label(41, 805, '离线诊断从 10 种固定方法中选取。同轮最优为乐观上界。留出试验每折用 6 轮选核、3 轮评估，共 3 折，矩阵相同。', 10.4, muted)
    label(41, 835, '斜投影覆盖 4 个系统与 3 种多右端项数。完整求解计入预条件、最小二乘及逐列真残差复核。', 10.4, muted)
    fig.savefig(OUT / 'rtx4060.png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
