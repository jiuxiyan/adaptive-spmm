# Adaptive SpMM · RTX 3080

本分支使用 RTX 3080 桌面版 10 GiB，开展面向输入特征的 GPU 稀疏矩阵与稠密矩阵乘自适应加速实验。**第一轮已提供方案、工作量检查、环境配置、GPU 预检和旧核预实验入口，正式实现与实测待 3080 端完成。**

**[从第一轮任务书开始](ROUND1_3080.md)** · [WSL2 与断点](docs/rtx3080/r1/runbook.md) · [四条 CUDA 路径](docs/rtx3080/r1/kernels.md) · [调度与评估](docs/rtx3080/r1/protocol.md) · [斜投影](docs/rtx3080/r1/solver.md)

```bash
# 安装 NumPy、SciPy 后即可离线运行。两条命令均不启动 GPU。
python3 scripts/rtx3080_r1.py plan
python3 scripts/rtx3080_r1.py dev
```

计划 8 个独立开发矩阵、48 个校准矩阵、55 个评估矩阵。主表 819 组，两例约 300 万行矩阵的 128 列压力项另计。完整求解 8 个系统、24 组多右端主任务。以同一张卡上预先选定的全局固定自研核与默认 cuSPARSE 为对照。

本分支从 [主线快照](https://github.com/jiuxiyan/adaptive-spmm/tree/368eb974e54c9f7fc3cd36f169d8b326db1dd169) 派生。保留[4060 第六轮复核](docs/round6-audit/README.md)和[第七轮共用实验设计](docs/round7/protocol.md)用于对齐，既有成绩均属于其他设备。3080 的配置、训练、运行编号与公开归档独立。
