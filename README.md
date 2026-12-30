# Adaptive SpMM

面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速方法。研究同一稀疏矩阵在多次调用中，何时值得支付格式转换成本，以及算子加速能给多右端项斜投影求解带来多少收益。

## 第七轮 RTX 4060 结果

[回传分析](benchmarks/rtx4060/RTX4060_R7_20261229T164554Z-521/analysis.md) · [摘要与全部表](benchmarks/rtx4060/RTX4060_R7_20261229T164554Z-521/summary.md) · [主指标](benchmarks/rtx4060/RTX4060_R7_20261229T164554Z-521/round7_endpoints.csv) · [正式归档](benchmarks/rtx4060/RTX4060_R7_20261229T164554Z-521/) · [4060 开发记录](docs/round7/development_4060.md) · [实验协议](docs/round7/protocol.md) · [4060 端任务书](ROUND7_4060.md) · [第六轮修复清单](docs/round7/fixes.md) · [校准隔离](docs/round7/calibration.md) · [300 万行输入](docs/round7/large.md) · [斜投影求解](docs/round7/solver.md)

**完整 V7 相对全局固定自研核（stream7）加速 1.080×，相对默认 cuSPARSE 加速 1.554×。** 48 个校准矩阵、55 个评估矩阵，主范围 819 组多列任务，计入选路、决策、准备、上传和 N 次调用；九轮中位总时间，区间按独立单元重采样。

| 指标 | 对照耗时 ÷ 候选耗时 | 几何平均和 95% 区间 | 目标 | 胜场 |
|---|---|---:|---:|---:|
| 固定核（历史可比） | 默认库 ÷ 原 Compact | 1.343× [1.235, 1.463] | 1.5× | 623/819 |
| 结构调度净收益 | 全局固定核 stream7 ÷ 完整 V7 | **1.080× [1.041, 1.125]** | 1.3× | 480/819 |
| 整体算子 | 默认库 ÷ 完整 V7 | **1.554× [1.500, 1.609]** | 2.0× | 797/819 |

三个点估计均低于目标。全局固定核 stream7 由 48 个校准矩阵的 720 组主任务选出并在评估前冻结。四条新 CUDA 路径里只有 stream7 扩大了可达最优集合（校准集候选空间 +5.5%）；split_tail7、wide7、bucket7 没有可测的边际价值。两种强查表对照：V7 对规模–列宽查表 1.042× [1.023, 1.064]，对规模–列宽–复用三因素查表 1.006× [0.993, 1.018]——结构信息的增量不显著。V6 同场对照 1.049× [1.009, 1.093]，其中约 4.2% 来自新核。调度的收益集中在尾部输入（tail 1.18×、tail_wide 1.27×、ultra 1.21×），非尾部 1.003×；151 组比 stream7 慢 5% 以上，最大单组损失 65 ms。

两例 300 万行公开矩阵（2,999,349 行与 3,148,440 行）：默认库 ÷ stream7 1.415×（24/24），默认库 ÷ V7 1.395×（24/24），V7 对 stream7 0.986×（6/24），wikipedia 16/8 退化到 0.874×。128 列压力块 V7 对 cuSPARSE 1.14–1.47×，对同块最快固定路径 0.96–1.00×；`spmv` 在两例上被预检拒绝（需 7.3–7.8 GiB，可用 6.9 GiB）。

完整求解（24 个系统 × 右端 4/16/32，正式九轮，全部收敛）：优化流程的 V7 对主机流程 cuSPARSE 全程 1.231× [1.077, 1.429]（新增系统 1.578×、大系统 1.465×），对优化流程 cuSPARSE 1.022× [1.007, 1.036]，AV 段 1.907×；四项单变量消融各自只有 −2% 到 +13%。

被测提交 `3578839`，运行 `RTX4060_R7_20261229T164554Z-521` 通过核验与评分对账，状态 review（压力块两项预检拒绝、时钟核对三项标注：单调时钟 ÷ 墙钟四个时刻均为 1.0000，被标注的是经 interop 读取的主机时钟与末尾的设备事件对比）。27 轮诊断在 876 个单元上复现 cuSPARSE ÷ V7 1.580（九轮 1.584）。第一次正式运行因三处正式路径缺陷作废并保留为故障记录，修复后以新编号完整重跑；报告表由 `ef0dbd2` 在原始数据上离线重建（只改派生表）。

### 复算与复现

以下命令从公开归档重建评分，无需 GPU。复现实测请检出 `3578839`，WSL 上先把时钟源设为 acpi_pm，再参考[任务书](ROUND7_4060.md)。

```bash
RUN=benchmarks/rtx4060/RTX4060_R7_20261229T164554Z-521
python3 -m spmm.round7_verify "$RUN"
python3 -m spmm.round7_score "$RUN"
```

```bash
python3 -m spmm.round7_design
python3 -m spmm.round7_inputs
python3 -m spmm.round7_solver
python3 scripts/round7_pilot.py --dry-run
```

上述命令仅查看计划，不下载数据，也不启动 GPU 计时。

## 第六轮 RTX 4060 结果

[新口径分析与消融](docs/round6-audit/README.md) · [主指标](docs/round6-audit/endpoints.csv) · [47 个矩阵](docs/round6-audit/matrices.csv) · [705 组明细](docs/round6-audit/cases.csv) · [正式归档](benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251/) · [实验协议](docs/round6/protocol.md)

**完整 V6 相对全局固定自研核加速 1.154×，相对默认 cuSPARSE 加速 1.572×。** 2026-12-21 复算把按列宽选核计入调度总收益。原仅列宽对照继续衡量列宽以外的增量。第六轮的 47 个评估矩阵共 705 组多列任务，计入选路、准备、上传和 N 次调用。

| 指标 | 对照耗时 ÷ 候选耗时 | 几何平均和 95% 区间 | 目标 | 单组达到目标 |
|---|---|---:|---:|---:|
| 固定自研核 | 默认库 ÷ 预指定 Compact | 1.427× [1.308, 1.563] | 1.5× | 316/705 |
| 调度总收益 | 固定 tail_cta ÷ 完整 V6 | **1.154× [1.079, 1.246]** | 1.3× | 184/705 |
| 整体算子 | 默认库 ÷ 完整 V6 | **1.572× [1.480, 1.678]** | 2.0× | 168/705 |

三个点估计均低于目标。仅用 40 个校准矩阵的 600 组主任务在 15 条全宽自研路径中选出 tail_cta，所有评估组共用。原运行没有预先冻结该核名，本次为事后复算。若用评估集事后最优的单个固定核 Compact，V6 为 **1.101×**。相对仅列宽的 1.091× 保留在[消融表](docs/round6-audit/ablations.csv)。

按规模和列宽查表已达到相对固定核 **1.165×**。在此基础上加入复用次数和结构扫描，平均收益没有增加。小矩阵贡献了 184 组达标任务中的 174 组，大矩阵贡献了累计净省时间的 95.1%。相对固定核，逐组最快路径在同样本上为 1.269×，三折留出为 1.231×。继续提高调度收益仍需要更有优势的候选路径。

被测提交 `e987c62`，运行通过核验，3,888 次正式求解全部收敛。固定 guarded 后，在 18 组多右端项任务上，V6 对默认库的累计 AV 为 1.900×，完整求解为 1.029×。求解实验没有单独测量固定 tail_cta 后端。

### 复算与复现

以下命令从原始计时重建表格，无需 GPU。原目录内的[回传分析](benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251/analysis.md)按当时的列宽对照保留。复现实测请检出 `e987c62` 并参考[任务书](ROUND6_4060.md)。

```bash
RUN=benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251
mkdir -p results/r6-audit
python3 -m spmm.round6_score "$RUN" --out results/r6-audit > results/r6-audit/score.json
```

## 第五轮复核

[纠偏结果](docs/round5-audit/README.md) · [正式归档](benchmarks/rtx4060/RTX4060_R5_20261217T024239Z-461/) · [原方案](docs/round5/protocol.md)

37 张矩阵、555 组多列任务，Compact 对默认库 1.587×，Tile 1.583×，Balance 1.509×。三者的 95% 区间下限都低于 1.5×。V5 对默认库 **1.656×**，对同池列宽 **1.045×**，对简单三分支 0.970×。同池逐组最快相对列宽为 1.187×，相对 V5 为 1.136×。直传 Compact 胜 231/555，大矩阵上胜 186/195。固定 guarded 后，正式累计 AV **1.828×**，诊断轮为 1.884×，正式完整求解 1.039×。2,592 次正式求解均收敛，含多右端项 1,944 次。归档内原始说明保留历史版本，方法方向和计时来源以纠偏结果为准。

**第四轮 RTX 4060 复核完成。** [详细报告](docs/round4-audit/README.md) · [离线交互页](docs/round4-audit/explorer.html) · [原始记录](benchmarks/rtx4060/RTX4060_R4_20261215T180053Z-431/)

在 31 个矩阵、465 组多列任务中，固定 Tile、Compact 和 Balance 对默认 cuSPARSE 的平均加速分别为 **1.542×、1.530×、1.509×**。三者的 95% 区间下限都低于 1.5×。V4 整体为 **1.651×**，相对同池列宽策略为 **1.048×**。新增 7 个大矩阵最大 1,088,092 行，对库总时间加速由单次的 0.903× 提升至复用 32 次的 1.646×。多右端项斜投影组合加速 **2.725×**，固定 guarded 只换乘法时，累计 AV 为 **1.815×**，完整求解为 **1.045×**。

[调度误选与优化空间](docs/round4-audit/scheduling.md) · [大矩阵与内存](docs/round4-audit/scale.md) · [斜投影完整求解](docs/round4-audit/solver.md)

![第四轮 RTX 4060 实测](docs/round4-audit/rtx4060.png)

[第三轮原始记录](benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421/)已通过核验。在 288 个多列组合中，Tile、Stripe 相对默认 cuSPARSE 的含准备加速分别为 **1.805×** 和 **1.705×**。V3 整体为 **1.896×**，相对具有相同候选的列宽策略为 **1.027×**。斜投影的组合加速为 **2.146×**，固定混合求解路径后仅换乘法为 **1.049×**。

[第三轮复核](docs/round3-audit/README.md) · [大规模输入与内存](docs/round3-audit/large_inputs.md) · [第四轮求解器](docs/round3-audit/guarded.md) · [第二轮复核](docs/round2-audit/README.md) · [首轮复核](docs/round1-audit/README.md)

[第三轮 RTX 4060 实测图](docs/round3-audit/rtx4060.png)

| 内容 | 入口 |
|---|---|
| 第六轮复现 | [任务书](ROUND6_4060.md) · [正式入口](execute_round6.py) · [导出](scripts/export_round6.py) · [实验组合](spmm/round6_design.py) · [输入清单](docs/round6/inputs.csv) · [预实验](scripts/round6_pilot.py) · [开发记录](docs/round6/development_4060.md) |
| 第五轮复现 | [任务书](ROUND5_4060.md) · [正式入口](execute_round5.py) · [导出](scripts/export_round5.py) · [实验组合](spmm/round5_design.py) · [输入清单](docs/round5/inputs.csv) · [预实验](scripts/round5_pilot.py) |
| 第四轮复现 | [第四轮复测任务书](ROUND4_4060.md) · [Agent 协作约定](AGENTS.md) |
| 双机同步 | [Git 分支和合并](docs/git-sync.md) · [实验归档](benchmarks/rtx4060/) |
| 首轮协议和环境 | [首轮运行说明](START_4060.md) · [第 3–6 章实验设计](docs/protocol.md) |
| 结果分析 | [分析要求](docs/analysis.md) · [CPU 早期实验](benchmarks/cpu-m4pro/README.md) |

## 仅复现第四轮时使用

在此前跑通 CUDA 的 Linux 或 WSL2 Ubuntu 工作区中，确认无未保存改动并激活原环境。新电脑可先参照 [首次配置](START_4060.md) 准备依赖。

```bash
git switch rtx4060
git fetch origin
git merge --ff-only origin/rtx4060
git merge --ff-only origin/main
python3 execute_round4.py
```

第四轮被测提交为 `bb5549c`。入口会执行强制 GPU 单测、试跑、20 个输入的独立校准、31 个矩阵的算子实验、5 个求解系统的交叉对照和诊断。没有 GPU 时不会回退到 CPU。实验记录与错误日志分开，执行程序不会自动推送。按[第四轮复测任务书](ROUND4_4060.md)使用对应的校验、导出和回传命令。前三轮复现分别检出被测提交 `a9fcf74`、`35cdd91` 和 `5c98ac9`。

## 在 Mac 或普通 Linux 机器上检查

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 run.py all --backend cpu --no-public --out results/cpu_smoke --trials 1
python3 verify.py results/cpu_smoke
```

CPU 完整实验用 `python3 run.py all --backend cpu --out results/cpu --trials 5`。首次使用公开输入时脚本按固定来源下载和校验文件。缓存仅留本地。CPU 测量不能代替 GPU 对比，离线 CUDA 核逻辑检查也不能证明 GPU 性能。

## 代码导航

| 章节 | 要回答的问题 | 主要代码 |
|---|---|---|
| 第 3 章 | 哪类输入适合行划分、长行分段、分块或切片？ | [CUDA 核](spmm/cuda_kernels.cu)、[CUDA 接口](spmm/cuda_backend.py)、[CPU 实现](spmm/native.cpp) |
| 第 4 章 | 宽度、准备开销和复用次数会改变选核结果吗？ | [V4 调度](spmm/dispatch_v4.py)、[计划缓存](spmm/policy.py) |
| 第 5 章 | 与通用库、固定强核及消融方法相比表现如何？ | [大矩阵](spmm/large_inputs.py)、[分块校验与计时](spmm/bounded.py)、[第四轮统计](spmm/round4_report.py) |
| 第 6 章 | 式（3.12）中的 AV 能加速多少，收益能否传递给完整求解？ | [投影求解器](spmm/projection.py)、[应用实验](spmm/application.py)、[单步校验](spmm/check_projection.py) |

第二轮起生成原始 CSV、JSON 及 Markdown，详见[第二轮协议](ROUND2_4060.md)、[第三轮协议](ROUND3_4060.md)和[第四轮协议](ROUND4_4060.md)。第一轮另生成交互 HTML，运行 `python3 report.py <结果目录>` 可从已有记录重建报告。项目没有捆绑第三方数据，来源及校验方式见[实验设计](docs/protocol.md)。
