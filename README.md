# Adaptive SpMM

面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速方法。研究同一稀疏矩阵在多次调用中，何时值得支付格式转换成本，以及算子加速能给多右端项斜投影求解带来多少收益。

**第五轮 RTX 4060 实测完成。** [中文分析](benchmarks/rtx4060/RTX4060_R5_20261217T024239Z-461/analysis.md) · [原始记录](benchmarks/rtx4060/RTX4060_R5_20261217T024239Z-461/) · [研究方案（第 8 节记录开发阶段调整）](docs/round5/protocol.md)

在 37 个矩阵、555 组多列任务中，固定 Tile、Compact、Balance 对默认 cuSPARSE 的含准备加速分别为 **1.583×、1.587×、1.509×**，95% 区间下限都低于 1.5×，新增 6 个留出矩阵上只有 1.22–1.24×。完整 V5 对同池列宽策略为 **1.045× [1.018, 1.077]**（原 465 组 1.047×，留出 90 组 1.034×），对默认库 **1.656×**，低于简单三分支规则的 0.970×。2× 的自适应目标没有达到：扩展候选池对旧十条路径只扩大 1–3%，逐组事后最优也只有 1.136×。固定 guarded 后累计 AV 为 **1.884×**，完整求解为 **1.039×**；1,944 次求解全部收敛，18 项秩压力校验 0 异常。开发阶段相对原计划的调整只用了校准数据，记录在研究方案第 8 节。

**第四轮 RTX 4060 复核完成。** [详细报告](docs/round4-audit/README.md) · [离线交互页](docs/round4-audit/explorer.html) · [原始记录](benchmarks/rtx4060/RTX4060_R4_20261215T180053Z-431/)

在 31 个矩阵、465 组多列任务中，固定 Tile、Compact 和 Balance 对默认 cuSPARSE 的平均加速分别为 **1.542×、1.530×、1.509×**。三者的 95% 区间下限都低于 1.5×。V4 整体为 **1.651×**，相对同池列宽策略为 **1.048×**。新增 7 个大矩阵最大 1,088,092 行，对库总时间加速由单次的 0.903× 提升至复用 32 次的 1.646×。多右端项斜投影组合加速 **2.725×**，固定 guarded 只换乘法时，累计 AV 为 **1.815×**，完整求解为 **1.045×**。

[调度误选与优化空间](docs/round4-audit/scheduling.md) · [大矩阵与内存](docs/round4-audit/scale.md) · [斜投影完整求解](docs/round4-audit/solver.md)

![第四轮 RTX 4060 实测](docs/round4-audit/rtx4060.png)

[第三轮原始记录](benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421/)已通过核验。在 288 个多列组合中，Tile、Stripe 相对默认 cuSPARSE 的含准备加速分别为 **1.805×** 和 **1.705×**。V3 整体为 **1.896×**，相对具有相同候选的列宽策略为 **1.027×**。斜投影的组合加速为 **2.146×**，固定混合求解路径后仅换乘法为 **1.049×**。

[第三轮复核](docs/round3-audit/README.md) · [大规模输入与内存](docs/round3-audit/large_inputs.md) · [第四轮求解器](docs/round3-audit/guarded.md) · [第二轮复核](docs/round2-audit/README.md) · [首轮复核](docs/round1-audit/README.md)

[第三轮 RTX 4060 实测图](docs/round3-audit/rtx4060.png)

| 内容 | 入口 |
|---|---|
| 第五轮执行 | [任务书](ROUND5_4060.md) · [正式入口](execute_round5.py) · [导出](scripts/export_round5.py) · [实验组合](spmm/round5_design.py) · [输入清单](docs/round5/inputs.csv) · [预实验](scripts/round5_pilot.py) |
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
