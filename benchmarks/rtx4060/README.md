# RTX 4060 实验归档

第六轮按[任务书](../../ROUND6_4060.md)执行，正式结果待 GPU 端回传。[第五轮](RTX4060_R5_20261217T024239Z-461/)已通过校验，主结果请使用[独立纠偏表](../../docs/round5-audit/README.md)。原归档里的说明保持回传时原貌。

首轮见 [RTX4060_20261214T173400Z-418](RTX4060_20261214T173400Z-418/)，解释以[复核报告](../../docs/round1-audit/README.md)为准。[第二轮](RTX4060_R2_20261215T032522Z-418/)已完成，参阅[结果复核和优化空间](../../docs/round2-audit/README.md)。[第三轮数据](RTX4060_R3_20261215T101134Z-421/)已通过[独立复核](../../docs/round3-audit/README.md)。[第四轮原始记录](RTX4060_R4_20261215T180053Z-431/)已通过[独立复核](../../docs/round4-audit/README.md)。复现步骤见 [ROUND4_4060.md](../../ROUND4_4060.md)。

每轮生成一个 `RTX4060_<UTC时间>-<进程号>` 子目录。先查看其中的 `provenance.json`、`summary.md` 和 `analysis.md`。没有实验子目录时表示尚无回传的正式 GPU 结果。

- `verified` 表示设备、覆盖度、源码状态和自动检查通过。
- `review` 表示有待检查的变化、跳过或数值问题。保留原始数据和异常说明。
- `incomplete` 的本地诊断不进入此目录。

复现第一轮请读 [START_4060.md](../../START_4060.md)。Mac 复核方法见[双机同步](../../docs/git-sync.md)。CPU 保留的历史摘要在[独立目录](../cpu-m4pro/)。
