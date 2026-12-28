# 第七轮校准与数据隔离

## 修复与复现

[调度实现](../../spmm/dispatch_v6.py) 中，外层每次留出整个同源单元。训练折只保留其余输入，内层参数搜索、默认路、列宽表、决策费用、切分阈值、叶子统计和最终模型均从该折重建。外层留出的矩阵特征只供冻结后的路由使用。改变留出单元的计时允许改变该单元的验证得分，不能改变这一折的路由、费用估计或参数。

内层逐个留出训练单元，对每个收缩参数 λ 分别估计默认耗时。以该叶训练样本的默认路径单位非零元耗时对数，经父节点收缩得到 ℓ，令 $\widehat T_d=nnz\exp(\ell)$。比较候选与默认路径的预测耗时差，扣除决策费用、标准误惩罚与换路门槛。先完成所有参数组合的选择，再用留出的真实耗时计算 $\log(T_d/(T_j+\widehat C))$。每折都重新计算同源组，独立单元不足三个的叶子回退到父节点。

同一批第六轮归档计时的 40 个校准矩阵、33 个独立单元、960 个组合可用于检查修复。下表为离线嵌套留一。两列分子分别是各外层训练折的仅列宽时间、三因素默认时间，分母为实际选路耗时加模型预测费用。均含单列与 N=16，不能替代正式任务的全局固定核对照。

| 校准方法 | 对仅列宽 | 对三因素默认 | 相对原校准记录改变选路 |
|---|---:|---:|---:|
| 第六轮原始归档，存在泄漏 | 1.078214× | 0.996736× | 0/960 |
| 隔离两层留出，保留原全折费用估计 | 1.070454× | 0.996796× | 142/960 |
| 再将付费模式按训练折内同规模估计 | 1.071210× | 0.997500× | 165/960 |

第一项仅供追溯。第二项用全部 40 个矩阵重训，705 组原正式任务的模式和选路与历史记录全部一致。第三项同时改动代价估计，重训后有 612/705 组与原正式模式和路径同时一致。它是另一项离线敏感性分析，不给变更后的路径套用原调度计时。

在仓库根目录可以运行下列回归测试和离线复算。不会写入历史归档，也无需 CUDA。

```bash
python3 -m unittest discover -s tests -p 'test_round7_calibration.py' -v
python3 - <<'PY'
from pathlib import Path
from spmm import dispatch_v6 as d

root = Path('benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251')
rec = d.records(root)
def key(r):
    return r['matrix'], int(r['k']), int(r['N'])
old = {key(r): r for r in d.read(root/'calibration_nested.csv')}
print('archive', d.summary([{**r, 'ratio': float(r['ratio']), 'default_ratio': float(r['default_ratio']),
                             'k': int(r['k']), 'N': int(r['N'])} for r in old.values()])['all'])
for local in (False, True):
    rows, _ = d.nested(rec, class_costs=local)
    print(local, d.summary(rows)['all'], sum(r['choice'] != old[key(r)]['choice'] for r in rows))
PY
```

[原记录校验](../../spmm/round6_verify.py)只在已锁定的原始 routes.json 内容摘要下复现历史算法。仍逐项核对摘要、清单、模式与全部选路。跨平台重拟合浮点统计量允许最后几位舍入差异，不更改矩阵乘法误差或求解收敛阈值。禁止将历史模式用于新校准。

## 第七轮接口

[校准入口](../../spmm/round7_calibration.py)读取 cal、train、tune、fit5、fit6、fit7 的 base 和 wide 共 12 个矩形。要求 48 个校准矩阵、39 个独立单元、全候选 9 轮固定计时和独立设备事件，输入指纹须与清单一致。每个矩阵的元数据沿用 `dispatch_v6.extra(A)`，真实决策的测量与估计费用分开。第七轮应以在线校准诊断检查模型成本偏差，查表、抽样、扫描和真正的选路逻辑都要计时，不能再把代表性空操作的开销当成已验证的上线费用。

```bash
python3 -m spmm.round7_calibration "$RUN_DIR"
```

在新校准数据上，这条命令会重训修复后的 V6 决策机制，允许使用第七轮候选池，输出 1,152 组离线留一结果。它用于研究候选池和决策逻辑各自的作用。第七轮完整调度与同场历史 V6 应按任务书分别实测，不能用此结果代替。

```python
from spmm import round7_calibration as cal

rec = cal.records(folder)
control, info = cal.fit(rec)
control_manifest = control.manifest()
outer_predictions = info['nested']
outer_parameters = info['nested_parameters']
```

复用底层 `dispatch_v6.search` 和 `nested` 时必须传 `unit_groups=round7_design.calibration_units()` 和 `class_costs=True`。D0 的费用在训练折上估计，DP、DT、DPT 的费用使用训练折内同规模矩阵。单独拟合子折时，先按原分组移除整个留出单元，再将剩余分组同时传给搜索与 Model。保存每折训练与留出名、参数、预测、计分时间和模型摘要。任何新增特征或门槛必须在相同隔离条件下重训。
