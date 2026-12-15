# RTX 4060 首轮实验执行任务书

> 第一轮已完成。当前版本请按 [第二轮任务书](ROUND2_4060.md) 复测，基础系统配置可参考下文。

首轮任务是取得一份可复核的真实 GPU 基线。保持原始配置并完成全部可运行的对照，避免把优化目标当成验收条件。若遇到问题，按下面的故障处理步骤保留证据，修复后另起新一轮。

## 1. 首次准备

原生 Linux 直接执行。Windows 使用 WSL2 Ubuntu，在 Linux 文件系统中克隆和运行。GPU 驱动由 Windows 主机提供，WSL 内不需要安装 Linux 显示驱动。参考 [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 和 [CuPy 安装文档](https://docs.cupy.dev/en/stable/install.html)。

```bash
git clone --branch rtx4060 https://github.com/jiuxiyan/adaptive-spmm.git
cd adaptive-spmm
nvidia-smi
python3 -V
c++ --version
git status --short --branch
git rev-parse HEAD
```

已有 Git 工作区时按[同步说明](docs/git-sync.md)更新即可。确认实际型号为 RTX 4060 或 RTX 4060 Laptop GPU。多卡机器先选择正确设备。保持同一电源和散热条件，笔记本接电。记录驱动及实际显存，关闭其他占用 GPU 的计算任务。原始终端输出留在本地。

建议使用 Python 3.11 或 3.12 及 C++17 编译器。已有可用环境时可以复用。下面的示例适用于支持 CUDA 12.x 的驱动。仅有驱动时加上 `[ctk]` 安装所需 CUDA 组件。已有完整 12.x Toolkit 可用 `cupy-cuda12x`，13.x 环境使用匹配的 `cupy-cuda13x`。同一环境只装一种 CuPy。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt 'cupy-cuda12x[ctk]'
python3 -c 'import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)["name"]); cp.show_config()'
```

首次运行会按 [public_data.py](spmm/public_data.py) 里的固定地址获取 11 个输入并检查 SHA-256、尺寸和非零数。网络受限时可以把先前交接包里的 `data/public/` 原样拷入仓库同名路径，再执行 `python3 -m spmm.public_data` 核验。使用本仓库的源码和入口。数据缓存不进 Git。

## 2. 启动

```bash
python3 execute_4060.py
```

入口会为每次执行生成单独的 `results/RTX4060_<UTC时间>-<进程号>/`。先执行 CUDA 预检、实际设备测试和一轮合成试跑，再重新校准并执行完整五轮实验。只有 `full/` 代表正式协议。不要把 `smoke/`、`results/cuda/` 中的日志或本地诊断 ZIP 当作正式数据。

| 阶段 | 完整协议无跳过时的检查项 |
|---|---|
| 硬件与正确性 | CUDA 可见，NVRTC 编译通过，cuSPARSE 及各核通过参考结果检查 |
| 校准 | 4 个合成校准矩阵，2,000 条独立计时 |
| 算子 | 14 个输入，宽度 1、4、16、32、64，复用 1、8、32 次，13 种方法共 13,650 条计时 |
| 设备事件 | 9 条固定路径各测量 14 × 5 个输入与宽度组合，共 630 条事件均值 |
| 求解 | 4 个系统 × 4 种右端项数 × 5 个后端 × 5 次，共 400 次，每列真残差阈值 1e-5 |
| 式（3.12）单步 | 3 个原始公开矩阵，各 5 组试探空间及右端项数，共 15 组 |

## 3. 检查结果

运行编号以脚本输出和实际目录为准。下列命令中的 RUN_ID 用实际值替换。保持同一终端中的变量一致。

```bash
ls -dt results/RTX4060_*/
RUN_ID='替换为实际的RTX4060_目录名'
RUN="results/$RUN_ID"
cat "$RUN/status.json"
python3 verify.py "$RUN/full"
```

- `verified` 表示预检、结果计数、来源和自动校验通过。仍应核对所选 GPU、版本、跳过项、样本规模、收敛和波动。
- `review` 表示采集结束但有待复核项，如工作区有修改、源码变化、样本跳过或未收敛。先找出原因，导出时保留待复核标记，不能混为正常结论。
- `incomplete` 表示运行中断。检查 `console.log` 中最早的错误。设备不可见时检查主机驱动及 WSL2。动态库加载失败时检查当前 Python 环境、CuPy 与 CUDA 版本、cuSPARSE 共享库搜索路径。数据校验失败时检查原始来源及缓存。修复后重新运行，保留失败记录在本机。

如果首次运行必须修改源码，先确认改动必要且没有放宽实验标准，说明修复，单独提交后重跑。不要在已有执行目录中混入重跑结果。

## 4. 导出并同步

用下面的命令从已完成的运行中导出允许公开的文件。导出程序验证版本、GPU、数据完整性与敏感字段，不会自动提交或覆盖已有目录。

```bash
python3 scripts/export_results.py "$RUN"
PUB="benchmarks/rtx4060/$RUN_ID"
python3 verify.py "$PUB"
cat "$PUB/summary.md"
```

按 [分析要求](docs/analysis.md) 在本次导出目录补充 `analysis.md`。人工复核该目录的文件和 Git 作者邮箱。暂存区已有其他改动时先分开处理。确认当前分支是 `rtx4060`，只提交本次目录。

```bash
git status --short --branch
git add -- "$PUB"
git diff --cached --stat
git diff --cached --name-only
git commit -m "Record RTX 4060 benchmark $RUN_ID"
git push -u origin rtx4060
git log -1 --oneline
```

把运行编号、被测代码的 Git SHA、结果提交 SHA、状态和主要结论交给 Mac 端。日常同步使用 Git。诊断 ZIP 仅在故障排查时私下使用。若没有推送权限，保留本地提交，由仓库所有者在该机完成授权后再推送。
