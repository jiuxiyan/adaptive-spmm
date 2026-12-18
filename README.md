# Adaptive SpMM

面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速方法。研究同一稀疏矩阵在多次调用中，何时值得支付格式转换成本，以及算子加速能给多右端项斜投影求解带来多少收益。

## 第六轮 RTX 4060 结果

[正式归档](benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251/) · [结果分析](benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251/analysis.md) · [任务书](ROUND6_4060.md) · [优化与实验方案](docs/round6/protocol.md) · [开发记录](docs/round6/development_4060.md) · [固定试验清单](spmm/round6_design.py)

第六轮检验两个问题。长行协作、四行列复用和排序是否在不同输入上形成互补优势？在计入抽样、扫描和选核时间后，能否按低成本特征找到这些机会？

47 张矩阵、705 组多列任务（原 37 张 555 组、新 8 张合成留出 120 组、新 2 张公开图 30 组），被测提交 `e987c62`，归档状态 verified，**三个目标按点估计都没有达到**。预先指定的固定路径 Compact 对默认 cuSPARSE **1.427× [1.308, 1.563]**，Tile 1.424×，Balance 1.407×，新核 tail_cta 1.362×，区间上限覆盖 1.5×。完整 V6 对同池仅列宽的 width_v6 **1.091× [1.057, 1.129]**，对默认库 **1.572× [1.480, 1.678]**，两项的区间都不含目标。三条新核只把校准三折候选空间扩大 1.8%，事后逐组择优相对列宽也只有 1.11×（校准）到 1.16×（评估）。结构扫描相对不读结构的规模加列宽策略是 0.991×，调度的收益全部来自按行数规模档取默认路。固定 guarded 后累计 AV **1.656×**，完整求解 **1.024× [0.989, 1.061]**；设备端真残差复核 1.052×。3,888 次正式求解全部收敛。归档内的分析另外说明两项测量现象：小输入上同一组合的计时呈两档，WSL 的单调时钟在运行期间偏快 3–5%，两者都不影响比例。

复现：在含 CUDA 的环境检出被测提交 `e987c62`，运行 `python3 execute_round6.py`，约 6 小时。校验、独立计分和导出命令见[任务书](ROUND6_4060.md)第 F 节。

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
