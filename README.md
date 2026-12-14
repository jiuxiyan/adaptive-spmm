# Adaptive SpMM

面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速方法。研究同一稀疏矩阵在多次调用中，何时值得支付格式转换成本，以及算子加速能给多右端项斜投影求解带来多少收益。

**首次使用 RTX 4060 的电脑请从 [GPU 执行任务书](START_4060.md) 开始。** 当前已完成 Apple M4 Pro CPU 原型评测。NVIDIA CUDA 的性能以实际提交的 [4060 实验记录](benchmarks/rtx4060/) 为准。

| 内容 | 入口 |
|---|---|
| 另一台电脑上的 Agent 工作范围、验收与回传 | [AGENTS.md](AGENTS.md) · [START_4060.md](START_4060.md) |
| 双机分支、首次克隆、结果合并与冲突 | [双机 Git 操作](docs/git-sync.md) |
| 第 3–6 章方法、基线、计算公式、数据和计时协议 | [实验设计](docs/protocol.md) |
| 首轮结果解读和下一版优化方向 | [实验分析要求](docs/analysis.md) |
| Mac 端已有的实测摘要 | [M4 Pro CPU 初步实验](benchmarks/cpu-m4pro/README.md) |

## 在 RTX 4060 上运行

在 Linux 或 Windows 的 WSL2 Ubuntu 中打开终端。以下示例假定已有 Git、Python 3.11 或 3.12、venv、C++17 编译器，且 NVIDIA 驱动支持 CUDA 12.x。已配置其他 CUDA 版本时按[任务书](START_4060.md)选择匹配的 CuPy 包。

```bash
git clone --branch rtx4060 https://github.com/jiuxiyan/adaptive-spmm.git
cd adaptive-spmm
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt 'cupy-cuda12x[ctk]'
python3 execute_4060.py
```

入口会依次执行 CUDA 真机测试、小规模试跑、公开数据校验、独立校准、完整算子对比、斜投影求解与数据复核。它会记录源代码的 Git 提交和校验和。缺少 CUDA 时任务中止。正式结果和本机诊断分开存放，执行程序不会自动推送。

要提交结果，使用 [结果导出与回传步骤](START_4060.md#4-导出并同步)，只暂存经校验和人工检查的本次实验目录。仓库为公开仓库，下载无需写权限，推送须使用有权限的 GitHub 账号。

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
| 第 4 章 | 宽度、准备开销和复用次数会改变选核结果吗？ | [调度与计划缓存](spmm/policy.py) |
| 第 5 章 | 与通用库、固定强核及消融方法相比表现如何？ | [公开矩阵](spmm/public_data.py)、[计时](spmm/experiment.py)、[汇总](spmm/stats.py) |
| 第 6 章 | 式（3.12）中的 AV 能加速多少，收益能否传递给完整求解？ | [投影求解器](spmm/projection.py)、[应用实验](spmm/application.py)、[单步校验](spmm/check_projection.py) |

全量实验生成原始 CSV、JSON、Markdown 和可离线查看的 HTML。运行 `python3 report.py <结果目录>` 可从已有记录重建报告。项目没有捆绑第三方数据，来源及校验方式见[实验设计](docs/protocol.md)。
