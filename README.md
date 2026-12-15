# Adaptive SpMM

面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速方法。研究同一稀疏矩阵在多次调用中，何时值得支付格式转换成本，以及算子加速能给多右端项斜投影求解带来多少收益。

**当前任务是 RTX 4060 第三轮复测。** [第二轮原始数据](benchmarks/rtx4060/RTX4060_R2_20261215T032522Z-418/)已经通过核验。V2 在 240 组多列任务上，含准备总时间相对默认 cuSPARSE 为 **1.411×**，相对仅按列宽选核为 **1.009×**。固定 SVD 时，斜投影中的 AV 为 **1.562×**，完整求解为 **1.030×**。

第三轮的自研核目标为 **1.5×**，力争超过 **2×**。自适应调度的目标为 **2×**，重点比较拥有相同候选的列宽基线。V3 已加入向量化和长行协作核、一次打包上传、特征与复用分档、GPU 薄 QR 配合 CPU 小矩阵求解。GPU 效果待第三轮同机复测。[第二轮复核](docs/round2-audit/README.md) · [首轮复核](docs/round1-audit/README.md)

![第二轮实测与第三轮优化空间](docs/round2-audit/rtx4060.png)

| 内容 | 入口 |
|---|---|
| 当前 GPU 执行任务 | [第三轮复测任务书](ROUND3_4060.md) · [Agent 协作约定](AGENTS.md) |
| 双机同步 | [Git 分支和合并](docs/git-sync.md) · [实验归档](benchmarks/rtx4060/) |
| 首轮协议和环境 | [首轮运行说明](START_4060.md) · [第 3–6 章实验设计](docs/protocol.md) |
| 结果分析 | [分析要求](docs/analysis.md) · [CPU 早期实验](benchmarks/cpu-m4pro/README.md) |

## 在原 RTX 4060 工作区复测

在此前跑通 CUDA 的 Linux 或 WSL2 Ubuntu 工作区中，确认无未保存改动并激活原环境。新电脑可先参照 [首次配置](START_4060.md) 准备依赖。

```bash
git switch rtx4060
git fetch origin
git merge --ff-only origin/rtx4060
git merge --ff-only origin/main
python3 execute_round3.py
```

新入口会执行强制 GPU 单测、试跑、12 个矩阵的校准、24 个矩阵的算子实验、交叉求解实验和独立图回放诊断。没有 GPU 时不会回退到 CPU。实验记录与错误日志分开，执行程序不会自动推送。按[第三轮复测任务书](ROUND3_4060.md)使用对应的校验、导出和回传命令。首轮和第二轮复现分别检出被测提交 `a9fcf74` 与 `35cdd91`。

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
| 第 4 章 | 宽度、准备开销和复用次数会改变选核结果吗？ | [V3 调度](spmm/dispatch_v3.py)、[计划缓存](spmm/policy.py) |
| 第 5 章 | 与通用库、固定强核及消融方法相比表现如何？ | [公开矩阵](spmm/public_data.py)、[计时](spmm/experiment.py)、[第三轮统计](spmm/round3_report.py)、[常驻诊断](spmm/resident.py) |
| 第 6 章 | 式（3.12）中的 AV 能加速多少，收益能否传递给完整求解？ | [投影求解器](spmm/projection.py)、[应用实验](spmm/application.py)、[单步校验](spmm/check_projection.py) |

后两轮生成原始 CSV、JSON 及 Markdown，详见[第二轮协议](ROUND2_4060.md)和[第三轮协议](ROUND3_4060.md)。第一轮另生成交互 HTML，运行 `python3 report.py <结果目录>` 可从已有记录重建报告。项目没有捆绑第三方数据，来源及校验方式见[实验设计](docs/protocol.md)。
