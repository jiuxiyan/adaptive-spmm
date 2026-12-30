> **待复核 · review** 本轮有待检查项目，详见 provenance.json 与 failures.csv。

# 第七轮 RTX 4060 实验摘要

## 调度器

- 参数：lam=3.0，kappa=0.0，tau=0.0，费用基准=median
- 读取特征的单元（规模档、k、复用档索引 → 模式，索引 0、1、2、3 对应 N=1、8、16、32）：(0, 1, 1)→DB, (0, 128, 1)→DB, (0, 128, 2)→DT, (0, 128, 3)→DT, (0, 16, 0)→DB, (0, 16, 1)→DT, (0, 16, 2)→DT, (0, 16, 3)→DT, (0, 32, 1)→DT, (0, 32, 2)→DT, (0, 4, 0)→DB, (0, 4, 2)→DT, (0, 64, 0)→DT, (0, 64, 1)→DT, (0, 64, 2)→DT, (0, 64, 3)→DT, (1, 1, 0)→DB, (1, 4, 2)→DB, (2, 1, 1)→DT, (2, 1, 2)→DT, (2, 1, 3)→DT, (2, 128, 1)→DP, (2, 128, 2)→DPT, (2, 128, 3)→DPT, (2, 16, 1)→DT, (2, 16, 3)→DP, (2, 32, 1)→DT, (2, 32, 2)→DT, (2, 4, 1)→DT, (2, 4, 2)→DT, (2, 4, 3)→DT, (2, 64, 1)→DP, (2, 64, 2)→DP, (2, 64, 3)→DP
- 外层整组留一回放（校准）：{"all": {"cells": 1152, "geomean": 1.021260271432214, "vs_width": 1.0924812218467765, "paid": 0.4861111111111111, "switched": 0.2725694444444444, "worst": 0.5213718968949792, "lcb": 0.010455893480036234}, "N1": {"cells": 288, "geomean": 0.9919556035314353, "vs_width": 1.0994728114993604, "paid": 0.041666666666666664, "switched": 0.07291666666666667, "worst": 0.650243161436604, "lcb": -0.015787494634955237}, "N8+": {"cells": 864, "geomean": 1.031219630338521, "vs_width": 1.090160585913691, "paid": 0.6342592592592593, "switched": 0.33912037037037035, "worst": 0.5213718968949792, "lcb": 0.017682014909990492}, "k1": {"cells": 192, "geomean": 1.022812161944642, "vs_width": 1.142468524660067, "paid": 0.4114583333333333, "switched": 0.22916666666666666, "worst": 0.6370462692207304, "lcb": -0.0005950204554960627}, "k4+": {"cells": 960, "geomean": 1.0209501760020736, "vs_width": 1.0827493412888083, "paid": 0.5010416666666667, "switched": 0.28125, "worst": 0.5213718968949792, "lcb": 0.01148617060514388}}
- 同场 V6 对照参数：{"lam": 3.0, "kappa": 0.0, "tau": 0.0}
- 用时：校准 9982 s，建表 17 s，留一回放 204 s
- 在线费用核对：预测费用与在线中位数偏差超过 25%，已按校准实测重拟合一次
- 冻结：metadata7.json 摘要 9ee30db1eed8f37d…，G7 = stream7

## 三个目标（主复用档 N=1、8、32，多列）

调度主对照为 G7 = stream7。在 48 个校准矩阵的 720 组主任务中，按九轮中位总时间的几何平均选出一个全宽自研核，所有评估组共用。评估前写入了 metadata7.json。

| 指标 | 目标 | 对照 → 候选 | 加速比 | 95% 区间 | 下限判定 |
|---|---:|---|---:|---:|---|
| fixed_vs_default | 1.5× | cusparse → compact | 1.343 | [1.235, 1.463] | below_target |
| adaptive_vs_global_fixed | 1.3× | stream7 → adaptive_v7 | 1.080 | [1.041, 1.125] | below_target |
| adaptive_vs_default | 2.0× | cusparse → adaptive_v7 | 1.554 | [1.500, 1.609] | below_target |

主表覆盖 819 组。在评估集上事后选择的全局最优固定自研核为 stream7，V7 相对它为 1.080×，仅作敏感性分析。

### 两种强查表净收益（对照 ÷ adaptive_v7，在线含决策开销）

| 对照 | 加速比 | 95% 区间 | 组数 | 胜场 | 累计净省 ms |
|---|---:|---|---:|---:|---:|
| scale_v7 | 1.042 | [1.023, 1.064] | 819 | 410 | 1767.279 |
| scale_budget_v7 | 1.006 | [0.993, 1.018] | 819 | 353 | 192.284 |

### 调度消融（主表范围，在线实测）

| 策略 | G7 ÷ 策略 | 95% 区间 | 胜场 / 组数 | ≥1.3× 组数 | 默认库 ÷ 策略 |
|---|---:|---|---:|---:|---:|
| scale_only_v7 | 1.044 | [1.007, 1.088] | 475 / 819 | 79 | - |
| width_v7 | 0.985 | [0.964, 1.008] | 334 / 819 | 36 | 1.417 |
| reuse_only_v7 | 0.999 | [0.959, 1.044] | 350 / 819 | 77 | - |
| scale_v7 | 1.037 | [1.004, 1.076] | 441 / 819 | 92 | - |
| scale_reuse_v7 | 1.073 | [1.034, 1.118] | 492 / 819 | 126 | - |
| budget_v7 | 1.016 | [0.986, 1.051] | 381 / 819 | 62 | - |
| scale_budget_v7 | 1.074 | [1.034, 1.122] | 480 / 819 | 136 | - |
| adaptive_v7 | 1.080 | [1.041, 1.125] | 480 / 819 | 130 | 1.554 |
| adaptive_v6 | 1.030 | [0.980, 1.084] | 408 / 819 | 168 | - |

## 分层加速比（对照 ÷ 候选，几何平均）

按来源、规模、结构、列宽和复用次数划分主组合。单列归入 single，多列复用 16 次归入 reuse16。large_wide_reuse 与 tail_wide 两个旧大矩阵层有交集，不合计。

| 范围 | 对照 → 候选 | 加速比 | 下限 | 上限 | 组数 | 至少 7/9 轮获胜组 | 最差组 | 最大损失 ms |
|---|---|---:|---:|---:|---:|---:|---|---:|
| N=1 | width_v7 → adaptive_v7 | 1.129 | 1.081 | 1.183 | 273 | 143 | 0.640（cube8 128/1） | 1.648 |
| N=1 | cusparse → adaptive_v7 | 1.315 | 1.258 | 1.372 | 273 | 241 | 0.768（hold7_bands 32/1） | 0.466 |
| N=1 | scale_budget_v7 → adaptive_v7 | 0.973 | 0.959 | 0.986 | 273 | 22 | 0.722（sherman3 64/1） | 3.222 |
| N=1 | stream7 → adaptive_v7 | 1.048 | 1.007 | 1.091 | 273 | 95 | 0.601（cube8 4/1） | 3.070 |
| N=32 | width_v7 → adaptive_v7 | 1.087 | 1.043 | 1.135 | 273 | 103 | 0.506（carex20 64/32） | 65.787 |
| N=32 | cusparse → adaptive_v7 | 1.865 | 1.767 | 1.974 | 273 | 263 | 0.875（com-youtube 16/32） | 14.359 |
| N=32 | scale_budget_v7 → adaptive_v7 | 1.023 | 1.000 | 1.048 | 273 | 57 | 0.465（bcsstk16 4/32） | 37.603 |
| N=32 | stream7 → adaptive_v7 | 1.127 | 1.060 | 1.205 | 273 | 141 | 0.464（bcsstk16 4/32） | 65.275 |
| N=8 | width_v7 → adaptive_v7 | 1.074 | 1.039 | 1.112 | 273 | 112 | 0.624（cube8 4/8） | 7.252 |
| N=8 | cusparse → adaptive_v7 | 1.530 | 1.475 | 1.586 | 273 | 262 | 0.726（zipf 128/8） | 0.617 |
| N=8 | scale_budget_v7 → adaptive_v7 | 1.022 | 1.002 | 1.045 | 273 | 71 | 0.532（carex20 4/8） | 13.754 |
| N=8 | stream7 → adaptive_v7 | 1.068 | 1.025 | 1.118 | 273 | 120 | 0.570（cora 32/8） | 14.024 |
| hold7 | cusparse → stream7 | 1.138 | 0.858 | 1.357 | 90 | 61 | 0.546（hold7_bands 32/32） | 7.699 |
| hold7 | width_v7 → adaptive_v7 | 1.099 | 1.012 | 1.224 | 90 | 36 | 0.800（hold7_bands 32/1） | 2.418 |
| hold7 | cusparse → adaptive_v7 | 1.339 | 1.283 | 1.369 | 90 | 81 | 0.768（hold7_bands 32/1） | 0.212 |
| hold7 | cusparse → width_v7 | 1.219 | 1.048 | 1.351 | 90 | 67 | 0.578（hold7_bands 64/32） | 7.738 |
| hold7 | width_v7 → scale_budget_v7 | 1.099 | 1.011 | 1.277 | 90 | 33 | 0.810（hold7_bursts_shared 16/8） | 3.750 |
| hold7 | scale_budget_v7 → adaptive_v7 | 0.999 | 0.959 | 1.023 | 90 | 16 | 0.702（hold7_pulse 4/32） | 1.036 |
| hold7 | scale_v7 → adaptive_v7 | 1.062 | 1.015 | 1.124 | 90 | 33 | 0.859（hold7_bands 32/1） | 2.404 |
| hold7 | adaptive_v6 → adaptive_v7 | 1.234 | 1.055 | 1.688 | 90 | 43 | 0.950（hold7_pulse 4/1） | 0.742 |
| hold7 | stream7 → adaptive_v7 | 1.177 | 1.006 | 1.494 | 90 | 46 | 0.814（hold7_irregular_shared 64/1） | 2.370 |
| k=128 | width_v7 → adaptive_v7 | 1.091 | 1.056 | 1.132 | 159 | 75 | 0.640（cube8 128/1） | 65.787 |
| k=128 | cusparse → adaptive_v7 | 1.390 | 1.328 | 1.457 | 159 | 146 | 0.726（zipf 128/8） | 14.359 |
| k=128 | scale_budget_v7 → adaptive_v7 | 1.016 | 0.998 | 1.036 | 159 | 32 | 0.741（zipf 128/8） | 12.143 |
| k=128 | stream7 → adaptive_v7 | 1.081 | 1.048 | 1.120 | 159 | 74 | 0.607（cora 128/32） | 65.275 |
| k=16 | width_v7 → adaptive_v7 | 1.123 | 1.081 | 1.169 | 165 | 87 | 0.566（com-youtube 16/32） | 38.020 |
| k=16 | cusparse → adaptive_v7 | 1.614 | 1.540 | 1.692 | 165 | 157 | 0.875（com-youtube 16/32） | 10.960 |
| k=16 | scale_budget_v7 → adaptive_v7 | 0.986 | 0.966 | 1.006 | 165 | 31 | 0.571（com-youtube 16/32） | 37.603 |
| k=16 | stream7 → adaptive_v7 | 1.087 | 1.043 | 1.139 | 165 | 74 | 0.629（cube8 16/1） | 26.245 |
| k=32 | width_v7 → adaptive_v7 | 1.110 | 1.071 | 1.152 | 165 | 65 | 0.800（rect_mixed 32/1） | 2.094 |
| k=32 | cusparse → adaptive_v7 | 1.462 | 1.389 | 1.546 | 165 | 155 | 0.768（hold7_bands 32/1） | 0.399 |
| k=32 | scale_budget_v7 → adaptive_v7 | 1.018 | 1.002 | 1.037 | 165 | 25 | 0.847（hold7_pulse 32/8） | 12.722 |
| k=32 | stream7 → adaptive_v7 | 1.086 | 1.044 | 1.132 | 165 | 82 | 0.519（carex20 32/32） | 17.722 |
| k=4 | width_v7 → adaptive_v7 | 1.106 | 1.033 | 1.186 | 165 | 67 | 0.524（hold6_block_scatter 4/32） | 7.252 |
| k=4 | cusparse → adaptive_v7 | 1.990 | 1.915 | 2.065 | 165 | 163 | 0.992（rect_mixed 4/1） | 0.018 |
| k=4 | scale_budget_v7 → adaptive_v7 | 1.004 | 0.979 | 1.028 | 165 | 28 | 0.465（bcsstk16 4/32） | 4.541 |
| k=4 | stream7 → adaptive_v7 | 1.101 | 1.028 | 1.181 | 165 | 66 | 0.464（bcsstk16 4/32） | 8.106 |
| k=64 | width_v7 → adaptive_v7 | 1.053 | 1.011 | 1.100 | 165 | 64 | 0.506（carex20 64/32） | 2.503 |
| k=64 | cusparse → adaptive_v7 | 1.382 | 1.319 | 1.449 | 165 | 145 | 0.788（zipf 64/1） | 0.172 |
| k=64 | scale_budget_v7 → adaptive_v7 | 1.004 | 0.981 | 1.028 | 165 | 34 | 0.722（sherman3 64/1） | 2.748 |
| k=64 | stream7 → adaptive_v7 | 1.048 | 1.007 | 1.093 | 165 | 60 | 0.491（carex20 64/32） | 2.813 |
| large_wide_reuse | cusparse → stream7 | 1.289 | 1.214 | 1.362 | 48 | 48 | 1.077（web-NotreDame 64/32） | 0.000 |
| large_wide_reuse | width_v7 → adaptive_v7 | 1.090 | 1.024 | 1.178 | 48 | 27 | 0.742（hold5_overlap 128/32） | 65.787 |
| large_wide_reuse | cusparse → adaptive_v7 | 1.405 | 1.329 | 1.485 | 48 | 47 | 0.944（hold5_overlap 128/32） | 14.359 |
| large_wide_reuse | cusparse → width_v7 | 1.288 | 1.213 | 1.361 | 48 | 48 | 1.081（web-NotreDame 64/32） | 0.000 |
| large_wide_reuse | width_v7 → scale_budget_v7 | 1.081 | 1.006 | 1.176 | 48 | 32 | 0.745（hold5_overlap 128/32） | 64.993 |
| large_wide_reuse | scale_budget_v7 → adaptive_v7 | 1.009 | 0.992 | 1.025 | 48 | 10 | 0.831（block256k 128/32） | 12.143 |
| large_wide_reuse | scale_v7 → adaptive_v7 | 1.090 | 1.024 | 1.177 | 48 | 27 | 0.746（hold5_overlap 128/32） | 64.771 |
| large_wide_reuse | adaptive_v6 → adaptive_v7 | 1.009 | 0.992 | 1.025 | 48 | 10 | 0.820（block256k 128/32） | 12.936 |
| large_wide_reuse | stream7 → adaptive_v7 | 1.090 | 1.024 | 1.177 | 48 | 27 | 0.744（hold5_overlap 128/32） | 65.275 |
| million_rows | width_v7 → adaptive_v7 | 1.063 | 1.011 | 1.119 | 114 | 34 | 0.566（com-youtube 16/32） | 60.916 |
| million_rows | cusparse → adaptive_v7 | 1.470 | 1.389 | 1.549 | 114 | 113 | 0.875（com-youtube 16/32） | 10.960 |
| million_rows | scale_budget_v7 → adaptive_v7 | 1.014 | 0.989 | 1.035 | 114 | 27 | 0.571（com-youtube 16/32） | 37.603 |
| million_rows | stream7 → adaptive_v7 | 1.064 | 0.992 | 1.135 | 114 | 34 | 0.826（com-youtube 128/32） | 60.702 |
| no_overlap | width_v7 → adaptive_v7 | 1.121 | 1.078 | 1.167 | 372 | 171 | 0.566（com-youtube 16/32） | 60.916 |
| no_overlap | cusparse → adaptive_v7 | 1.472 | 1.404 | 1.546 | 372 | 343 | 0.726（zipf 128/8） | 10.960 |
| no_overlap | scale_budget_v7 → adaptive_v7 | 0.997 | 0.984 | 1.010 | 372 | 61 | 0.571（com-youtube 16/32） | 37.603 |
| no_overlap | stream7 → adaptive_v7 | 1.119 | 1.054 | 1.194 | 372 | 171 | 0.570（cora 32/8） | 60.702 |
| no_tail | width_v7 → adaptive_v7 | 1.084 | 1.044 | 1.130 | 555 | 234 | 0.506（carex20 64/32） | 65.787 |
| no_tail | cusparse → adaptive_v7 | 1.652 | 1.596 | 1.711 | 555 | 528 | 0.898（cube8 128/1） | 14.359 |
| no_tail | scale_budget_v7 → adaptive_v7 | 1.008 | 0.993 | 1.024 | 555 | 99 | 0.465（bcsstk16 4/32） | 12.143 |
| no_tail | stream7 → adaptive_v7 | 1.035 | 1.003 | 1.073 | 555 | 199 | 0.464（bcsstk16 4/32） | 65.275 |
| no_ultra | width_v7 → adaptive_v7 | 1.082 | 1.044 | 1.124 | 645 | 272 | 0.506（carex20 64/32） | 65.787 |
| no_ultra | cusparse → adaptive_v7 | 1.599 | 1.539 | 1.661 | 645 | 601 | 0.726（zipf 128/8） | 14.359 |
| no_ultra | scale_budget_v7 → adaptive_v7 | 1.002 | 0.987 | 1.017 | 645 | 108 | 0.465（bcsstk16 4/32） | 12.143 |
| no_ultra | stream7 → adaptive_v7 | 1.047 | 1.013 | 1.088 | 645 | 252 | 0.464（bcsstk16 4/32） | 65.275 |
| overlap | width_v7 → adaptive_v7 | 1.076 | 1.032 | 1.124 | 447 | 187 | 0.506（carex20 64/32） | 65.787 |
| overlap | cusparse → adaptive_v7 | 1.626 | 1.565 | 1.689 | 447 | 423 | 0.822（email-enron 64/1） | 14.359 |
| overlap | scale_budget_v7 → adaptive_v7 | 1.013 | 0.994 | 1.032 | 447 | 89 | 0.465（bcsstk16 4/32） | 12.143 |
| overlap | stream7 → adaptive_v7 | 1.049 | 1.011 | 1.090 | 447 | 185 | 0.464（bcsstk16 4/32） | 65.275 |
| primary | cusparse → stream7 | 1.438 | 1.356 | 1.517 | 819 | 726 | 0.481（fanout8192 64/32） | 13.755 |
| primary | width_v7 → adaptive_v7 | 1.096 | 1.063 | 1.132 | 819 | 358 | 0.506（carex20 64/32） | 65.787 |
| primary | cusparse → adaptive_v7 | 1.554 | 1.500 | 1.609 | 819 | 766 | 0.726（zipf 128/8） | 14.359 |
| primary | cusparse → width_v7 | 1.417 | 1.355 | 1.479 | 819 | 710 | 0.485（fanout8192 64/32） | 13.520 |
| primary | width_v7 → scale_budget_v7 | 1.090 | 1.053 | 1.131 | 819 | 350 | 0.531（hold6_block_scatter 4/32） | 64.993 |
| primary | scale_budget_v7 → adaptive_v7 | 1.006 | 0.993 | 1.018 | 819 | 150 | 0.465（bcsstk16 4/32） | 37.603 |
| primary | scale_v7 → adaptive_v7 | 1.042 | 1.023 | 1.064 | 819 | 234 | 0.500（bcsstk16 4/32） | 64.771 |
| primary | adaptive_v6 → adaptive_v7 | 1.049 | 1.009 | 1.093 | 819 | 306 | 0.472（bcsstk16 4/32） | 36.286 |
| primary | scale_only_v7 → adaptive_v7 | 1.034 | 1.012 | 1.059 | 819 | 238 | 0.444（bcsstk16 4/32） | 64.978 |
| primary | reuse_only_v7 → adaptive_v7 | 1.081 | 1.048 | 1.119 | 819 | 359 | 0.571（com-youtube 16/32） | 61.138 |
| primary | scale_reuse_v7 → adaptive_v7 | 1.007 | 0.988 | 1.027 | 819 | 185 | 0.506（1138_bus 32/8） | 60.903 |
| primary | budget_v7 → adaptive_v7 | 1.064 | 1.040 | 1.088 | 819 | 327 | 0.489（bcsstk16 4/32） | 63.041 |
| primary | v7_repeat → adaptive_v7 | 1.002 | 0.997 | 1.007 | 819 | 66 | 0.463（bcsstk16 4/32） | 3.486 |
| primary | v7_no_new → adaptive_v7 | 1.042 | 1.023 | 1.063 | 819 | 264 | 0.484（bcsstk16 4/32） | 37.381 |
| primary | v7_no_tail → adaptive_v7 | 1.021 | 1.012 | 1.030 | 819 | 139 | 0.474（bcsstk16 4/32） | 14.232 |
| primary | v7_no_locality → adaptive_v7 | 1.004 | 0.997 | 1.011 | 819 | 102 | 0.463（bcsstk16 4/32） | 37.692 |
| primary | v7_no_library → adaptive_v7 | 1.001 | 0.996 | 1.005 | 819 | 76 | 0.479（bcsstk16 4/32） | 1.443 |
| primary | v7_always_probe → adaptive_v7 | 1.040 | 1.027 | 1.055 | 819 | 260 | 0.515（bcsstk16 4/32） | 3.311 |
| primary | stream7 → adaptive_v7 | 1.080 | 1.041 | 1.125 | 819 | 356 | 0.464（bcsstk16 4/32） | 65.275 |
| public7 | cusparse → stream7 | 1.415 | 1.387 | 1.444 | 24 | 24 | 1.193（wikipedia-20061104 64/32） | 0.000 |
| public7 | width_v7 → adaptive_v7 | 1.026 | 1.023 | 1.028 | 24 | 7 | 0.913（wikipedia-20061104 4/8） | 7.252 |
| public7 | cusparse → adaptive_v7 | 1.395 | 1.344 | 1.448 | 24 | 24 | 1.056（Freescale2 32/1） | 0.000 |
| public7 | cusparse → width_v7 | 1.360 | 1.307 | 1.416 | 24 | 24 | 1.062（wikipedia-20061104 32/1） | 0.000 |
| public7 | width_v7 → scale_budget_v7 | 1.050 | 1.049 | 1.051 | 24 | 9 | 0.966（wikipedia-20061104 4/8） | 2.813 |
| public7 | scale_budget_v7 → adaptive_v7 | 0.977 | 0.975 | 0.978 | 24 | 1 | 0.862（Freescale2 32/1） | 13.754 |
| public7 | scale_v7 → adaptive_v7 | 1.001 | 0.972 | 1.031 | 24 | 6 | 0.875（wikipedia-20061104 16/8） | 26.380 |
| public7 | adaptive_v6 → adaptive_v7 | 1.044 | 1.037 | 1.051 | 24 | 11 | 0.959（Freescale2 4/8） | 1.808 |
| public7 | stream7 → adaptive_v7 | 0.986 | 0.969 | 1.003 | 24 | 6 | 0.868（Freescale2 32/1） | 26.245 |
| regression | cusparse → stream7 | 1.483 | 1.402 | 1.559 | 705 | 641 | 0.481（fanout8192 64/32） | 13.755 |
| regression | width_v7 → adaptive_v7 | 1.099 | 1.062 | 1.138 | 705 | 315 | 0.506（carex20 64/32） | 65.787 |
| regression | cusparse → adaptive_v7 | 1.589 | 1.535 | 1.646 | 705 | 661 | 0.726（zipf 128/8） | 14.359 |
| regression | cusparse → width_v7 | 1.447 | 1.382 | 1.510 | 705 | 619 | 0.485（fanout8192 64/32） | 13.520 |
| regression | width_v7 → scale_budget_v7 | 1.091 | 1.050 | 1.135 | 705 | 308 | 0.531（hold6_block_scatter 4/32） | 64.993 |
| regression | scale_budget_v7 → adaptive_v7 | 1.007 | 0.993 | 1.022 | 705 | 133 | 0.465（bcsstk16 4/32） | 37.603 |
| regression | scale_v7 → adaptive_v7 | 1.041 | 1.021 | 1.064 | 705 | 195 | 0.500（bcsstk16 4/32） | 64.771 |
| regression | adaptive_v6 → adaptive_v7 | 1.028 | 0.990 | 1.066 | 705 | 252 | 0.472（bcsstk16 4/32） | 36.286 |
| regression | stream7 → adaptive_v7 | 1.072 | 1.034 | 1.115 | 705 | 304 | 0.464（bcsstk16 4/32） | 65.275 |
| reuse16 | cusparse → stream7 | 1.536 | 1.419 | 1.650 | 265 | 244 | 0.507（fanout8192 64/16） | 6.797 |
| reuse16 | width_v7 → adaptive_v7 | 1.069 | 1.029 | 1.115 | 265 | 110 | 0.423（cora 16/16） | 35.002 |
| reuse16 | cusparse → adaptive_v7 | 1.675 | 1.608 | 1.748 | 265 | 258 | 0.576（cora 16/16） | 8.062 |
| reuse16 | cusparse → width_v7 | 1.566 | 1.472 | 1.663 | 265 | 252 | 0.507（fanout8192 64/16） | 6.812 |
| reuse16 | width_v7 → scale_budget_v7 | 1.057 | 1.015 | 1.107 | 265 | 105 | 0.551（bar 32/16） | 34.467 |
| reuse16 | scale_budget_v7 → adaptive_v7 | 1.011 | 0.988 | 1.033 | 265 | 69 | 0.334（cora 16/16） | 5.452 |
| reuse16 | scale_v7 → adaptive_v7 | 1.035 | 0.999 | 1.077 | 265 | 92 | 0.403（cora 16/16） | 36.115 |
| reuse16 | adaptive_v6 → adaptive_v7 | 1.034 | 0.989 | 1.091 | 265 | 71 | 0.376（cora 16/16） | 5.452 |
| reuse16 | stream7 → adaptive_v7 | 1.090 | 1.032 | 1.158 | 265 | 127 | 0.288（cora 16/16） | 36.061 |
| scale=0 | width_v7 → adaptive_v7 | 1.166 | 1.113 | 1.215 | 345 | 201 | 0.506（carex20 64/32） | 1.648 |
| scale=0 | cusparse → adaptive_v7 | 1.615 | 1.514 | 1.718 | 345 | 306 | 0.726（zipf 128/8） | 0.617 |
| scale=0 | scale_budget_v7 → adaptive_v7 | 0.998 | 0.974 | 1.024 | 345 | 61 | 0.465（bcsstk16 4/32） | 0.943 |
| scale=0 | stream7 → adaptive_v7 | 1.127 | 1.062 | 1.195 | 345 | 206 | 0.464（bcsstk16 4/32） | 1.683 |
| scale=1 | width_v7 → adaptive_v7 | 0.986 | 0.912 | 1.132 | 105 | 20 | 0.524（hold6_block_scatter 4/32） | 2.536 |
| scale=1 | cusparse → adaptive_v7 | 1.531 | 1.399 | 1.686 | 105 | 95 | 0.916（fanout8192 64/1） | 0.172 |
| scale=1 | scale_budget_v7 → adaptive_v7 | 1.000 | 0.994 | 1.006 | 105 | 10 | 0.869（interp6 16/32） | 0.320 |
| scale=1 | stream7 → adaptive_v7 | 1.028 | 0.929 | 1.260 | 105 | 31 | 0.520（stencil19 4/32） | 2.381 |
| scale=2 | width_v7 → adaptive_v7 | 1.067 | 1.040 | 1.097 | 369 | 137 | 0.566（com-youtube 16/32） | 65.787 |
| scale=2 | cusparse → adaptive_v7 | 1.505 | 1.446 | 1.559 | 369 | 365 | 0.875（com-youtube 16/32） | 14.359 |
| scale=2 | scale_budget_v7 → adaptive_v7 | 1.015 | 1.002 | 1.026 | 369 | 79 | 0.571（com-youtube 16/32） | 37.603 |
| scale=2 | stream7 → adaptive_v7 | 1.053 | 1.015 | 1.097 | 369 | 119 | 0.744（hold5_overlap 128/32） | 65.275 |
| single | cusparse → stream7 | 1.058 | 0.949 | 1.170 | 212 | 135 | 0.208（com-youtube 1/32） | 59.422 |
| single | width_v7 → adaptive_v7 | 1.185 | 1.120 | 1.258 | 212 | 128 | 0.567（hold7_bands 1/32） | 1.734 |
| single | cusparse → adaptive_v7 | 1.234 | 1.139 | 1.350 | 212 | 135 | 0.694（web-Google-in 1/32） | 6.101 |
| single | cusparse → width_v7 | 1.042 | 1.006 | 1.084 | 212 | 60 | 0.706（web-Google-in 1/32） | 5.899 |
| single | width_v7 → scale_budget_v7 | 1.181 | 1.115 | 1.260 | 212 | 121 | 0.526（com-youtube 1/8） | 11.044 |
| single | scale_budget_v7 → adaptive_v7 | 1.003 | 0.988 | 1.019 | 212 | 39 | 0.765（bar 1/8） | 1.288 |
| single | scale_v7 → adaptive_v7 | 1.056 | 1.009 | 1.111 | 212 | 35 | 0.736（bar 1/8） | 1.383 |
| single | adaptive_v6 → adaptive_v7 | 1.047 | 1.017 | 1.082 | 212 | 75 | 0.773（web-NotreDame 1/8） | 1.780 |
| single | stream7 → adaptive_v7 | 1.167 | 1.090 | 1.257 | 212 | 96 | 0.627（cube8 1/1） | 1.395 |
| source=hold5 | width_v7 → adaptive_v7 | 1.072 | 1.039 | 1.123 | 90 | 38 | 0.742（hold5_overlap 128/32） | 65.787 |
| source=hold5 | cusparse → adaptive_v7 | 1.516 | 1.432 | 1.608 | 90 | 89 | 0.944（hold5_overlap 128/32） | 14.359 |
| source=hold5 | scale_budget_v7 → adaptive_v7 | 1.023 | 1.002 | 1.047 | 90 | 20 | 0.870（hold5_overlap 16/1） | 5.250 |
| source=hold5 | stream7 → adaptive_v7 | 1.035 | 0.977 | 1.119 | 90 | 27 | 0.744（hold5_overlap 128/32） | 65.275 |
| source=hold6 | width_v7 → adaptive_v7 | 1.036 | 0.901 | 1.174 | 120 | 41 | 0.524（hold6_block_scatter 4/32） | 39.714 |
| source=hold6 | cusparse → adaptive_v7 | 1.578 | 1.460 | 1.622 | 120 | 119 | 1.039（hold6_scatter_shared 128/32） | 0.000 |
| source=hold6 | scale_budget_v7 → adaptive_v7 | 1.023 | 0.994 | 1.049 | 120 | 26 | 0.903（hold6_scatter_disjoint 16/8） | 1.099 |
| source=hold6 | stream7 → adaptive_v7 | 1.019 | 0.920 | 1.195 | 120 | 36 | 0.553（hold6_block_scatter 4/32） | 40.487 |
| source=hold7 | width_v7 → adaptive_v7 | 1.099 | 1.012 | 1.224 | 90 | 36 | 0.800（hold7_bands 32/1） | 2.418 |
| source=hold7 | cusparse → adaptive_v7 | 1.339 | 1.283 | 1.369 | 90 | 81 | 0.768（hold7_bands 32/1） | 0.212 |
| source=hold7 | scale_budget_v7 → adaptive_v7 | 0.999 | 0.959 | 1.023 | 90 | 16 | 0.702（hold7_pulse 4/32） | 1.036 |
| source=hold7 | stream7 → adaptive_v7 | 1.177 | 1.006 | 1.494 | 90 | 46 | 0.814（hold7_irregular_shared 64/1） | 2.370 |
| source=public6 | width_v7 → adaptive_v7 | 1.063 | 1.048 | 1.078 | 30 | 10 | 0.566（com-youtube 16/32） | 60.916 |
| source=public6 | cusparse → adaptive_v7 | 1.431 | 1.297 | 1.578 | 30 | 29 | 0.875（com-youtube 16/32） | 10.960 |
| source=public6 | scale_budget_v7 → adaptive_v7 | 1.017 | 0.986 | 1.049 | 30 | 5 | 0.571（com-youtube 16/32） | 37.603 |
| source=public6 | stream7 → adaptive_v7 | 1.081 | 1.015 | 1.151 | 30 | 9 | 0.826（com-youtube 128/32） | 60.702 |
| source=public7 | width_v7 → adaptive_v7 | 1.026 | 1.023 | 1.028 | 24 | 7 | 0.913（wikipedia-20061104 4/8） | 7.252 |
| source=public7 | cusparse → adaptive_v7 | 1.395 | 1.344 | 1.448 | 24 | 24 | 1.056（Freescale2 32/1） | 0.000 |
| source=public7 | scale_budget_v7 → adaptive_v7 | 0.977 | 0.975 | 0.978 | 24 | 1 | 0.862（Freescale2 32/1） | 13.754 |
| source=public7 | stream7 → adaptive_v7 | 0.986 | 0.969 | 1.003 | 24 | 6 | 0.868（Freescale2 32/1） | 26.245 |
| source=test | width_v7 → adaptive_v7 | 1.123 | 1.075 | 1.171 | 465 | 226 | 0.506（carex20 64/32） | 4.117 |
| source=test | cusparse → adaptive_v7 | 1.618 | 1.544 | 1.693 | 465 | 424 | 0.726（zipf 128/8） | 0.617 |
| source=test | scale_budget_v7 → adaptive_v7 | 1.000 | 0.982 | 1.020 | 465 | 82 | 0.465（bcsstk16 4/32） | 12.143 |
| source=test | stream7 → adaptive_v7 | 1.093 | 1.046 | 1.145 | 465 | 232 | 0.464（bcsstk16 4/32） | 2.380 |
| tail | width_v7 → adaptive_v7 | 1.123 | 1.070 | 1.171 | 264 | 124 | 0.566（com-youtube 16/32） | 60.916 |
| tail | cusparse → adaptive_v7 | 1.366 | 1.327 | 1.404 | 264 | 238 | 0.726（zipf 128/8） | 10.960 |
| tail | scale_budget_v7 → adaptive_v7 | 1.001 | 0.979 | 1.021 | 264 | 51 | 0.571（com-youtube 16/32） | 37.603 |
| tail | stream7 → adaptive_v7 | 1.182 | 1.102 | 1.272 | 264 | 157 | 0.690（rect_mixed 4/1） | 60.702 |
| tail_wide | cusparse → stream7 | 1.019 | 0.912 | 1.114 | 34 | 25 | 0.481（fanout8192 64/32） | 13.755 |
| tail_wide | width_v7 → adaptive_v7 | 1.267 | 1.156 | 1.396 | 34 | 28 | 0.826（com-youtube 128/32） | 60.916 |
| tail_wide | cusparse → adaptive_v7 | 1.291 | 1.197 | 1.396 | 34 | 32 | 0.980（hold7_pulse 64/32） | 0.064 |
| tail_wide | cusparse → width_v7 | 1.019 | 0.912 | 1.114 | 34 | 25 | 0.485（fanout8192 64/32） | 13.520 |
| tail_wide | width_v7 → scale_budget_v7 | 1.271 | 1.159 | 1.400 | 34 | 30 | 0.827（com-youtube 128/32） | 60.225 |
| tail_wide | scale_budget_v7 → adaptive_v7 | 0.997 | 0.991 | 1.003 | 34 | 1 | 0.941（web-NotreDame 64/32） | 2.175 |
| tail_wide | scale_v7 → adaptive_v7 | 1.140 | 1.053 | 1.237 | 34 | 20 | 0.829（com-youtube 128/32） | 59.683 |
| tail_wide | adaptive_v6 → adaptive_v7 | 1.137 | 1.026 | 1.298 | 34 | 11 | 0.931（web-NotreDame 64/32） | 2.474 |
| tail_wide | stream7 → adaptive_v7 | 1.266 | 1.156 | 1.395 | 34 | 28 | 0.826（com-youtube 128/32） | 60.702 |
| ultra | width_v7 → adaptive_v7 | 1.153 | 1.105 | 1.204 | 174 | 86 | 0.566（com-youtube 16/32） | 60.916 |
| ultra | cusparse → adaptive_v7 | 1.396 | 1.348 | 1.443 | 174 | 165 | 0.768（hold7_bands 32/1） | 10.960 |
| ultra | scale_budget_v7 → adaptive_v7 | 1.020 | 0.999 | 1.036 | 174 | 42 | 0.571（com-youtube 16/32） | 37.603 |
| ultra | stream7 → adaptive_v7 | 1.212 | 1.122 | 1.331 | 174 | 104 | 0.826（com-youtube 128/32） | 60.702 |
| under_million | width_v7 → adaptive_v7 | 1.102 | 1.064 | 1.143 | 705 | 324 | 0.506（carex20 64/32） | 65.787 |
| under_million | cusparse → adaptive_v7 | 1.568 | 1.508 | 1.629 | 705 | 653 | 0.726（zipf 128/8） | 14.359 |
| under_million | scale_budget_v7 → adaptive_v7 | 1.004 | 0.990 | 1.018 | 705 | 123 | 0.465（bcsstk16 4/32） | 12.143 |
| under_million | stream7 → adaptive_v7 | 1.083 | 1.040 | 1.133 | 705 | 322 | 0.464（bcsstk16 4/32） | 65.275 |
| primary_without_two_largest_gains | stream7 → adaptive_v7 | 1.077 | 1.040 | 1.119 | 817 | 354 | 0.464（bcsstk16 4/32） | 65.275 |
| primary_without_two_largest_gains | width_v7 → adaptive_v7 | 1.093 | 1.061 | 1.128 | 817 | 356 | 0.506（carex20 64/32） | 65.787 |
| primary_without_two_largest_gains | cusparse → adaptive_v7 | 1.549 | 1.495 | 1.605 | 817 | 764 | 0.726（zipf 128/8） | 14.359 |
| primary_without_two_largest_gains | scale_budget_v7 → adaptive_v7 | 1.004 | 0.991 | 1.016 | 817 | 148 | 0.465（bcsstk16 4/32） | 37.603 |

## 四条新核在校准集上的价值（同轮同样本，相对 R6 池最快路径）

| 路径 | 范围 | N | 组数 | 快 5% 以上 | 可省 ms | 全池最快 | 接近最优 | 最差比 | 三折被选 / 保持 | 获益输入 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| stream7 | all | 1 | 288 | 143 | 252.791 | 163 | 191 | 2.209 | 424 / 420 | fit5_extreme512|fit5_extreme768|fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5 |
| stream7 | all | 8 | 288 | 74 | 154.954 | 112 | 140 | 3.945 | 222 / 219 | fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5_pair256|fit5_pair640|fit5_scatt |
| stream7 | all | 16 | 288 | 60 | 125.953 | 90 | 113 | 5.576 | 178 / 174 | fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5_pair256|fit5_pair640|fit5_scatt |
| stream7 | all | 32 | 288 | 37 | 99.097 | 73 | 105 | 7.680 | 111 / 108 | fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5_pair256|fit5_pair640|fit5_scatt |
| stream7 | all | all | 1152 | 314 | 632.795 | 438 | 549 | 7.680 | 935 / 921 | fit5_extreme512|fit5_extreme768|fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5 |
| stream7 | narrow | all | 768 | 248 | 451.811 | 320 | 369 | 7.680 | 738 / 725 | fit5_extreme512|fit5_extreme768|fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5 |
| stream7 | wide | all | 384 | 66 | 180.984 | 118 | 180 | 4.826 | 197 / 196 | fit5_extreme512|fit5_extreme768|fit5_graph1m|fit5_graph640|fit5_local1m|fit5_local512|fit5 |
| split_tail7 | all | 1 | 288 | 2 | 0.754 | 4 | 27 | 3.208 | 5 / 4 | tune_fan|tune_ultra |
| split_tail7 | all | 8 | 288 | 3 | 1.279 | 9 | 65 | 3.115 | 8 / 5 | fit_tail|tune_hubs|tune_ultra |
| split_tail7 | all | 16 | 288 | 1 | 1.515 | 9 | 69 | 3.269 | 3 / 3 | tune_hubs |
| split_tail7 | all | 32 | 288 | 1 | 0.670 | 8 | 76 | 3.016 | 2 / 1 | fit_block |
| split_tail7 | all | all | 1152 | 7 | 4.217 | 30 | 237 | 3.269 | 18 / 13 | fit_block|fit_tail|tune_fan|tune_hubs|tune_ultra |
| split_tail7 | narrow | all | 768 | 6 | 3.746 | 29 | 164 | 3.269 | 15 / 10 | fit_block|fit_tail|tune_fan|tune_hubs|tune_ultra |
| split_tail7 | wide | all | 384 | 1 | 0.472 | 1 | 73 | 3.115 | 3 / 3 | tune_ultra |
| wide7 | all | 1 | 96 | 0 | 0.251 | 2 | 8 | 2.397 | 0 / 0 |  |
| wide7 | all | 8 | 96 | 0 | 1.138 | 0 | 15 | 3.375 | 0 / 0 |  |
| wide7 | all | 16 | 96 | 0 | 2.379 | 0 | 21 | 3.546 | 0 / 0 |  |
| wide7 | all | 32 | 96 | 0 | 2.786 | 2 | 31 | 4.392 | 0 / 0 |  |
| wide7 | all | all | 384 | 0 | 6.553 | 4 | 75 | 4.392 | 0 / 0 |  |
| wide7 | wide | all | 384 | 0 | 6.553 | 4 | 75 | 4.392 | 0 / 0 |  |
| bucket7 | all | 1 | 96 | 0 | 0.045 | 1 | 5 | 2.625 | 0 / 0 |  |
| bucket7 | all | 8 | 96 | 0 | 0.050 | 1 | 9 | 3.750 | 0 / 0 |  |
| bucket7 | all | 16 | 96 | 0 | 0.141 | 0 | 14 | 3.871 | 0 / 0 |  |
| bucket7 | all | 32 | 96 | 0 | 0.091 | 2 | 21 | 4.511 | 0 / 0 |  |
| bucket7 | all | all | 384 | 0 | 0.327 | 4 | 49 | 4.511 | 0 / 0 |  |
| bucket7 | wide | all | 384 | 0 | 0.327 | 4 | 49 | 4.511 | 0 / 0 |  |

## 特征屏蔽（离线，冻结模型不重训，仅统计读取特征的单元）

| 策略 | 屏蔽 | 单元 | 换路 | 时间比（不含决策费） | 时间比（完整策略含决策费） |
|---|---|---:|---:|---:|---:|
| adaptive_v7 | without_DP_features | 175 | 64 | 1.0274 | 1.0263 |
| adaptive_v7 | without_DT_features | 491 | 254 | 1.0901 | 1.0649 |
| adaptive_v7 | without_features | 616 | 306 | 1.0783 | 1.0582 |

## 回放归因（独立固定路径中位时间回放；在线差额含决策费与噪声，不当作纯扫描费）

| 范围 | 组数 | 付费组 | 换路组 | 默认 ÷ 最终路回放 | 回放 ÷ 在线 | 默认 ÷ 同样本最优 | 在线 ÷ 最优 | 在线 ÷ G7 | 理想回退 ÷ 在线 | 累计在线 ms | 累计 G7 ms | 累计节省 ms | 最大损失 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | 819 | 382 | 203 | 1.0329 | 0.9669 | 1.1124 | 1.1138 | 0.9257 | 0.9612 | 18052.9 | 19885.7 | 1832.8 | -162.702 |
| reuse16 | 265 | 207 | 111 | 1.0536 | 0.9600 | 1.1470 | 1.1340 | 0.9171 | 0.9557 | 5704.8 | 6363.3 | 658.5 | -79.972 |
| single | 212 | 69 | 34 | 1.0334 | 0.9734 | 1.0998 | 1.0933 | 0.8572 | 0.9672 | 966.2 | 1264.5 | 298.3 | -53.321 |
| regression | 1128 | 588 | 323 | 1.0399 | 0.9654 | 1.1255 | 1.1211 | 0.9227 | 0.9585 | 18720.0 | 21106.8 | 2386.8 | -162.702 |
| unseen | 168 | 70 | 25 | 1.0190 | 0.9744 | 1.0639 | 1.0715 | 0.8458 | 0.9787 | 6003.9 | 6406.7 | 402.8 | -66.774 |
| all | 1296 | 658 | 348 | 1.0372 | 0.9665 | 1.1173 | 1.1145 | 0.9124 | 0.9611 | 24723.9 | 27513.5 | 2789.6 | -162.702 |

## 两例约 300 万行公开矩阵（主复用档）

| 矩阵 | k/N | cuSPARSE ms | G7 ms | tail_cta ms | scale_v7 ms | 三因素默认 ms | adaptive_v6 ms | adaptive_v7 ms | 模式 | 最终路 | V7 ÷ cuSPARSE | V7 ÷ G7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| Freescale2 | 4/1 | 21.753 | 15.866 | 18.848 | 16.879 | 16.128 | 18.710 | 16.279 | D0 | stream7 | 1.336 | 0.975 |
| Freescale2 | 4/8 | 50.897 | 28.070 | 26.430 | 28.060 | 27.994 | 26.987 | 28.133 | DT | tail_cta | 1.809 | 0.998 |
| Freescale2 | 4/32 | 151.143 | 69.683 | 53.728 | 69.318 | 54.005 | 57.299 | 54.919 | DT | tail_cta | 2.752 | 1.269 |
| Freescale2 | 16/1 | 22.779 | 17.500 | 20.706 | 17.815 | 17.572 | 20.604 | 17.850 | D0 | stream7 | 1.276 | 0.980 |
| Freescale2 | 16/8 | 59.550 | 39.237 | 40.754 | 39.252 | 39.402 | 40.754 | 42.313 | DT | tail_cta | 1.407 | 0.927 |
| Freescale2 | 16/32 | 183.632 | 114.456 | 109.589 | 114.310 | 109.173 | 113.594 | 109.314 | DP | tail_cta | 1.680 | 1.047 |
| Freescale2 | 32/1 | 24.636 | 20.267 | 22.926 | 22.973 | 20.115 | 24.514 | 23.337 | D0 | stream7 | 1.056 | 0.868 |
| Freescale2 | 32/8 | 73.723 | 58.292 | 59.529 | 58.642 | 61.131 | 59.217 | 60.479 | DT | tail_cta | 1.219 | 0.964 |
| Freescale2 | 32/32 | 242.527 | 190.030 | 183.596 | 190.036 | 183.778 | 183.378 | 183.201 | D0 | tail_cta | 1.324 | 1.037 |
| Freescale2 | 64/1 | 30.693 | 23.995 | 27.891 | 26.314 | 23.699 | 27.530 | 24.425 | D0 | stream7 | 1.257 | 0.982 |
| Freescale2 | 64/8 | 120.371 | 87.631 | 99.806 | 90.698 | 88.026 | 89.496 | 89.544 | DP | sorted_vec | 1.344 | 0.979 |
| Freescale2 | 64/32 | 429.195 | 307.604 | 344.980 | 307.561 | 291.975 | 291.430 | 291.331 | DP | sorted_vec | 1.473 | 1.056 |
| wikipedia-20061104 | 4/1 | 55.969 | 42.122 | 49.530 | 42.200 | 41.829 | 49.473 | 41.251 | D0 | stream7 | 1.357 | 1.021 |
| wikipedia-20061104 | 4/8 | 130.054 | 75.563 | 81.881 | 75.051 | 79.128 | 81.861 | 83.669 | DT | tail_cta | 1.554 | 0.903 |
| wikipedia-20061104 | 4/32 | 385.289 | 192.271 | 193.570 | 192.293 | 193.592 | 197.676 | 195.425 | DT | tail_cta | 1.972 | 0.984 |
| wikipedia-20061104 | 16/1 | 56.496 | 44.373 | 52.650 | 44.037 | 44.804 | 52.575 | 44.697 | D0 | stream7 | 1.264 | 0.993 |
| wikipedia-20061104 | 16/8 | 143.542 | 97.919 | 110.558 | 97.919 | 98.188 | 110.380 | 111.943 | DT | tail_cta | 1.282 | 0.875 |
| wikipedia-20061104 | 16/32 | 440.513 | 282.015 | 308.832 | 281.880 | 308.928 | 312.150 | 308.261 | DP | tail_cta | 1.429 | 0.915 |
| wikipedia-20061104 | 32/1 | 59.139 | 47.624 | 55.975 | 47.954 | 47.433 | 56.094 | 47.883 | D0 | stream7 | 1.235 | 0.995 |
| wikipedia-20061104 | 32/8 | 160.822 | 121.945 | 132.341 | 121.686 | 121.662 | 132.612 | 134.384 | DT | tail_cta | 1.197 | 0.907 |
| wikipedia-20061104 | 32/32 | 511.333 | 379.760 | 397.375 | 380.055 | 398.148 | 397.342 | 397.482 | D0 | tail_cta | 1.286 | 0.955 |
| wikipedia-20061104 | 64/1 | 70.875 | 58.785 | 66.920 | 61.018 | 59.312 | 67.474 | 59.938 | D0 | stream7 | 1.182 | 0.981 |
| wikipedia-20061104 | 64/8 | 257.860 | 215.125 | 222.691 | 215.824 | 216.191 | 210.110 | 210.023 | DP | sorted_vec | 1.228 | 1.024 |
| wikipedia-20061104 | 64/32 | 897.054 | 751.706 | 754.924 | 750.502 | 684.759 | 684.539 | 684.932 | DP | sorted_vec | 1.310 | 1.097 |

### 超大矩阵 128 列压力块（独立清单，不计入主表）

| 类型 | 矩阵 | N | 方法 | 总时间 ms | 原因 |
|---|---|---|---|---:|---|
| 实测 | Freescale2 | 1 | adaptive_v6 | 37.14 | |
| 实测 | Freescale2 | 1 | adaptive_v7 | 32.62 | |
| 实测 | Freescale2 | 1 | balance | 51.11 | |
| 实测 | Freescale2 | 1 | bucket7 | 36.64 | |
| 实测 | Freescale2 | 1 | budget_v7 | 32.59 | |
| 实测 | Freescale2 | 1 | compact | 47.16 | |
| 实测 | Freescale2 | 1 | csr | 39.43 | |
| 实测 | Freescale2 | 1 | csr4 | 37.05 | |
| 实测 | Freescale2 | 1 | cusparse | 43.09 | |
| 实测 | Freescale2 | 1 | cusparse2 | 43.16 | |
| 实测 | Freescale2 | 1 | direct_compact | 37.10 | |
| 实测 | Freescale2 | 1 | direct_tile | 36.82 | |
| 实测 | Freescale2 | 1 | direct_vec | 37.29 | |
| 实测 | Freescale2 | 1 | direct_wide | 37.10 | |
| 实测 | Freescale2 | 1 | ge_crc | 39.50 | |
| 实测 | Freescale2 | 1 | merge4 | 40.24 | |
| 实测 | Freescale2 | 1 | packed_csr | 49.41 | |
| 实测 | Freescale2 | 1 | packed_csr4 | 47.00 | |
| 实测 | Freescale2 | 1 | packed_cusparse | 53.31 | |
| 实测 | Freescale2 | 1 | packed_wide | 47.25 | |
| 实测 | Freescale2 | 1 | reuse_only_v7 | 32.36 | |
| 实测 | Freescale2 | 1 | scale_budget_v7 | 32.59 | |
| 实测 | Freescale2 | 1 | scale_only_v7 | 32.53 | |
| 实测 | Freescale2 | 1 | scale_reuse_v7 | 32.60 | |
| 实测 | Freescale2 | 1 | scale_v7 | 32.24 | |
| 实测 | Freescale2 | 1 | sorted_compact | 39.23 | |
| 实测 | Freescale2 | 1 | sorted_tile | 41.84 | |
| 实测 | Freescale2 | 1 | sorted_vec | 39.11 | |
| 实测 | Freescale2 | 1 | sorted_wide | 39.08 | |
| 实测 | Freescale2 | 1 | split | 130.72 | |
| 实测 | Freescale2 | 1 | split_tail7 | 38.48 | |
| 实测 | Freescale2 | 1 | stream7 | 36.12 | |
| 实测 | Freescale2 | 1 | stripe | 64.16 | |
| 实测 | Freescale2 | 1 | tail_cta | 38.26 | |
| 实测 | Freescale2 | 1 | tile | 47.21 | |
| 实测 | Freescale2 | 1 | union2 | 81.36 | |
| 实测 | Freescale2 | 1 | union4 | 108.92 | |
| 实测 | Freescale2 | 1 | v7_always_probe | 32.57 | |
| 实测 | Freescale2 | 1 | v7_no_library | 32.50 | |
| 实测 | Freescale2 | 1 | v7_no_locality | 32.38 | |
| 实测 | Freescale2 | 1 | v7_no_new | 38.22 | |
| 实测 | Freescale2 | 1 | v7_no_tail | 32.30 | |
| 实测 | Freescale2 | 1 | v7_repeat | 33.78 | |
| 实测 | Freescale2 | 1 | warp_row | 40.24 | |
| 实测 | Freescale2 | 1 | wide7 | 35.82 | |
| 实测 | Freescale2 | 1 | width_v7 | 32.36 | |
| 实测 | Freescale2 | 8 | adaptive_v6 | 157.06 | |
| 实测 | Freescale2 | 8 | adaptive_v7 | 156.85 | |
| 实测 | Freescale2 | 8 | balance | 194.70 | |
| 实测 | Freescale2 | 8 | bucket7 | 164.51 | |
| 实测 | Freescale2 | 8 | budget_v7 | 194.28 | |
| 实测 | Freescale2 | 8 | compact | 180.58 | |
| 实测 | Freescale2 | 8 | csr | 188.26 | |
| 实测 | Freescale2 | 8 | csr4 | 170.63 | |
| 实测 | Freescale2 | 8 | cusparse | 220.43 | |
| 实测 | Freescale2 | 8 | cusparse2 | 220.15 | |
| 实测 | Freescale2 | 8 | direct_compact | 170.46 | |
| 实测 | Freescale2 | 8 | direct_tile | 171.00 | |
| 实测 | Freescale2 | 8 | direct_vec | 169.16 | |
| 实测 | Freescale2 | 8 | direct_wide | 169.76 | |
| 实测 | Freescale2 | 8 | ge_crc | 188.43 | |
| 实测 | Freescale2 | 8 | merge4 | 194.57 | |
| 实测 | Freescale2 | 8 | packed_csr | 198.52 | |
| 实测 | Freescale2 | 8 | packed_csr4 | 180.47 | |
| 实测 | Freescale2 | 8 | packed_cusparse | 230.44 | |
| 实测 | Freescale2 | 8 | packed_wide | 179.58 | |
| 实测 | Freescale2 | 8 | reuse_only_v7 | 178.31 | |
| 实测 | Freescale2 | 8 | scale_budget_v7 | 157.12 | |
| 实测 | Freescale2 | 8 | scale_only_v7 | 159.68 | |
| 实测 | Freescale2 | 8 | scale_reuse_v7 | 157.28 | |
| 实测 | Freescale2 | 8 | scale_v7 | 158.30 | |
| 实测 | Freescale2 | 8 | sorted_compact | 156.95 | |
| 实测 | Freescale2 | 8 | sorted_tile | 178.46 | |
| 实测 | Freescale2 | 8 | sorted_vec | 156.78 | |
| 实测 | Freescale2 | 8 | sorted_wide | 156.49 | |
| 实测 | Freescale2 | 8 | split | 290.63 | |
| 实测 | Freescale2 | 8 | split_tail7 | 178.39 | |
| 实测 | Freescale2 | 8 | stream7 | 157.34 | |
| 实测 | Freescale2 | 8 | stripe | 317.12 | |
| 实测 | Freescale2 | 8 | tail_cta | 177.93 | |
| 实测 | Freescale2 | 8 | tile | 180.73 | |
| 实测 | Freescale2 | 8 | union2 | 232.38 | |
| 实测 | Freescale2 | 8 | union4 | 272.78 | |
| 实测 | Freescale2 | 8 | v7_always_probe | 157.07 | |
| 实测 | Freescale2 | 8 | v7_no_library | 156.76 | |
| 实测 | Freescale2 | 8 | v7_no_locality | 156.49 | |
| 实测 | Freescale2 | 8 | v7_no_new | 156.12 | |
| 实测 | Freescale2 | 8 | v7_no_tail | 156.30 | |
| 实测 | Freescale2 | 8 | v7_repeat | 156.67 | |
| 实测 | Freescale2 | 8 | warp_row | 194.03 | |
| 实测 | Freescale2 | 8 | wide7 | 161.48 | |
| 实测 | Freescale2 | 8 | width_v7 | 157.31 | |
| 实测 | Freescale2 | 32 | adaptive_v6 | 560.00 | |
| 实测 | Freescale2 | 32 | adaptive_v7 | 560.89 | |
| 实测 | Freescale2 | 32 | balance | 684.92 | |
| 实测 | Freescale2 | 32 | bucket7 | 603.76 | |
| 实测 | Freescale2 | 32 | budget_v7 | 684.97 | |
| 实测 | Freescale2 | 32 | compact | 638.48 | |
| 实测 | Freescale2 | 32 | csr | 700.17 | |
| 实测 | Freescale2 | 32 | csr4 | 629.23 | |
| 实测 | Freescale2 | 32 | cusparse | 825.57 | |
| 实测 | Freescale2 | 32 | cusparse2 | 825.62 | |
| 实测 | Freescale2 | 32 | direct_compact | 628.96 | |
| 实测 | Freescale2 | 32 | direct_tile | 629.30 | |
| 实测 | Freescale2 | 32 | direct_vec | 623.44 | |
| 实测 | Freescale2 | 32 | direct_wide | 623.38 | |
| 实测 | Freescale2 | 32 | ge_crc | 702.08 | |
| 实测 | Freescale2 | 32 | merge4 | 724.46 | |
| 实测 | Freescale2 | 32 | packed_csr | 709.44 | |
| 实测 | Freescale2 | 32 | packed_csr4 | 638.70 | |
| 实测 | Freescale2 | 32 | packed_cusparse | 836.51 | |
| 实测 | Freescale2 | 32 | packed_wide | 634.23 | |
| 实测 | Freescale2 | 32 | reuse_only_v7 | 657.66 | |
| 实测 | Freescale2 | 32 | scale_budget_v7 | 559.70 | |
| 实测 | Freescale2 | 32 | scale_only_v7 | 586.01 | |
| 实测 | Freescale2 | 32 | scale_reuse_v7 | 658.40 | |
| 实测 | Freescale2 | 32 | scale_v7 | 585.81 | |
| 实测 | Freescale2 | 32 | sorted_compact | 561.93 | |
| 实测 | Freescale2 | 32 | sorted_tile | 648.89 | |
| 实测 | Freescale2 | 32 | sorted_vec | 559.88 | |
| 实测 | Freescale2 | 32 | sorted_wide | 558.74 | |
| 实测 | Freescale2 | 32 | split | 829.23 | |
| 实测 | Freescale2 | 32 | split_tail7 | 657.56 | |
| 实测 | Freescale2 | 32 | stream7 | 585.83 | |
| 实测 | Freescale2 | 32 | stripe | 1183.28 | |
| 实测 | Freescale2 | 32 | tail_cta | 657.71 | |
| 实测 | Freescale2 | 32 | tile | 639.28 | |
| 实测 | Freescale2 | 32 | union2 | 749.08 | |
| 实测 | Freescale2 | 32 | union4 | 835.62 | |
| 实测 | Freescale2 | 32 | v7_always_probe | 561.55 | |
| 实测 | Freescale2 | 32 | v7_no_library | 560.91 | |
| 实测 | Freescale2 | 32 | v7_no_locality | 559.49 | |
| 实测 | Freescale2 | 32 | v7_no_new | 558.99 | |
| 实测 | Freescale2 | 32 | v7_no_tail | 559.67 | |
| 实测 | Freescale2 | 32 | v7_repeat | 561.61 | |
| 实测 | Freescale2 | 32 | warp_row | 723.87 | |
| 实测 | Freescale2 | 32 | wide7 | 590.68 | |
| 实测 | Freescale2 | 32 | width_v7 | 585.60 | |
| 实测 | wikipedia-20061104 | 1 | adaptive_v6 | 98.70 | |
| 实测 | wikipedia-20061104 | 1 | adaptive_v7 | 93.14 | |
| 实测 | wikipedia-20061104 | 1 | balance | 114.13 | |
| 实测 | wikipedia-20061104 | 1 | bucket7 | 97.32 | |
| 实测 | wikipedia-20061104 | 1 | budget_v7 | 89.92 | |
| 实测 | wikipedia-20061104 | 1 | compact | 104.77 | |
| 实测 | wikipedia-20061104 | 1 | csr | 98.13 | |
| 实测 | wikipedia-20061104 | 1 | csr4 | 98.56 | |
| 实测 | wikipedia-20061104 | 1 | cusparse | 106.46 | |
| 实测 | wikipedia-20061104 | 1 | cusparse2 | 105.62 | |
| 实测 | wikipedia-20061104 | 1 | direct_compact | 97.84 | |
| 实测 | wikipedia-20061104 | 1 | direct_tile | 99.85 | |
| 实测 | wikipedia-20061104 | 1 | direct_vec | 96.78 | |
| 实测 | wikipedia-20061104 | 1 | direct_wide | 96.95 | |
| 实测 | wikipedia-20061104 | 1 | ge_crc | 96.95 | |
| 实测 | wikipedia-20061104 | 1 | merge4 | 99.98 | |
| 实测 | wikipedia-20061104 | 1 | packed_csr | 104.82 | |
| 实测 | wikipedia-20061104 | 1 | packed_csr4 | 105.21 | |
| 实测 | wikipedia-20061104 | 1 | packed_cusparse | 119.71 | |
| 实测 | wikipedia-20061104 | 1 | packed_wide | 105.68 | |
| 实测 | wikipedia-20061104 | 1 | reuse_only_v7 | 88.51 | |
| 实测 | wikipedia-20061104 | 1 | scale_budget_v7 | 91.36 | |
| 实测 | wikipedia-20061104 | 1 | scale_only_v7 | 88.75 | |
| 实测 | wikipedia-20061104 | 1 | scale_reuse_v7 | 88.75 | |
| 实测 | wikipedia-20061104 | 1 | scale_v7 | 98.22 | |
| 实测 | wikipedia-20061104 | 1 | sorted_compact | 97.52 | |
| 实测 | wikipedia-20061104 | 1 | sorted_tile | 100.18 | |
| 实测 | wikipedia-20061104 | 1 | sorted_vec | 96.99 | |
| 实测 | wikipedia-20061104 | 1 | sorted_wide | 98.21 | |
| 实测 | wikipedia-20061104 | 1 | split | 214.39 | |
| 实测 | wikipedia-20061104 | 1 | split_tail7 | 96.42 | |
| 实测 | wikipedia-20061104 | 1 | stream7 | 89.28 | |
| 实测 | wikipedia-20061104 | 1 | stripe | 122.54 | |
| 实测 | wikipedia-20061104 | 1 | tail_cta | 96.69 | |
| 实测 | wikipedia-20061104 | 1 | tile | 105.25 | |
| 实测 | wikipedia-20061104 | 1 | union2 | 273.91 | |
| 实测 | wikipedia-20061104 | 1 | union4 | 394.84 | |
| 实测 | wikipedia-20061104 | 1 | v7_always_probe | 93.00 | |
| 实测 | wikipedia-20061104 | 1 | v7_no_library | 89.22 | |
| 实测 | wikipedia-20061104 | 1 | v7_no_locality | 88.73 | |
| 实测 | wikipedia-20061104 | 1 | v7_no_new | 96.45 | |
| 实测 | wikipedia-20061104 | 1 | v7_no_tail | 88.34 | |
| 实测 | wikipedia-20061104 | 1 | v7_repeat | 89.44 | |
| 实测 | wikipedia-20061104 | 1 | warp_row | 97.61 | |
| 实测 | wikipedia-20061104 | 1 | wide7 | 97.86 | |
| 实测 | wikipedia-20061104 | 1 | width_v7 | 89.20 | |
| 实测 | wikipedia-20061104 | 8 | adaptive_v6 | 413.92 | |
| 实测 | wikipedia-20061104 | 8 | adaptive_v7 | 423.96 | |
| 实测 | wikipedia-20061104 | 8 | balance | 479.77 | |
| 实测 | wikipedia-20061104 | 8 | bucket7 | 471.71 | |
| 实测 | wikipedia-20061104 | 8 | budget_v7 | 488.16 | |
| 实测 | wikipedia-20061104 | 8 | compact | 482.93 | |
| 实测 | wikipedia-20061104 | 8 | csr | 474.88 | |
| 实测 | wikipedia-20061104 | 8 | csr4 | 476.50 | |
| 实测 | wikipedia-20061104 | 8 | cusparse | 535.13 | |
| 实测 | wikipedia-20061104 | 8 | cusparse2 | 541.20 | |
| 实测 | wikipedia-20061104 | 8 | direct_compact | 473.74 | |
| 实测 | wikipedia-20061104 | 8 | direct_tile | 473.83 | |
| 实测 | wikipedia-20061104 | 8 | direct_vec | 473.18 | |
| 实测 | wikipedia-20061104 | 8 | direct_wide | 480.00 | |
| 实测 | wikipedia-20061104 | 8 | ge_crc | 472.55 | |
| 实测 | wikipedia-20061104 | 8 | merge4 | 480.42 | |
| 实测 | wikipedia-20061104 | 8 | packed_csr | 486.75 | |
| 实测 | wikipedia-20061104 | 8 | packed_csr4 | 483.76 | |
| 实测 | wikipedia-20061104 | 8 | packed_cusparse | 552.78 | |
| 实测 | wikipedia-20061104 | 8 | packed_wide | 489.10 | |
| 实测 | wikipedia-20061104 | 8 | reuse_only_v7 | 465.86 | |
| 实测 | wikipedia-20061104 | 8 | scale_budget_v7 | 421.87 | |
| 实测 | wikipedia-20061104 | 8 | scale_only_v7 | 468.24 | |
| 实测 | wikipedia-20061104 | 8 | scale_reuse_v7 | 470.22 | |
| 实测 | wikipedia-20061104 | 8 | scale_v7 | 467.24 | |
| 实测 | wikipedia-20061104 | 8 | sorted_compact | 418.19 | |
| 实测 | wikipedia-20061104 | 8 | sorted_tile | 446.46 | |
| 实测 | wikipedia-20061104 | 8 | sorted_vec | 421.25 | |
| 实测 | wikipedia-20061104 | 8 | sorted_wide | 417.48 | |
| 实测 | wikipedia-20061104 | 8 | split | 582.97 | |
| 实测 | wikipedia-20061104 | 8 | split_tail7 | 459.54 | |
| 实测 | wikipedia-20061104 | 8 | stream7 | 467.65 | |
| 实测 | wikipedia-20061104 | 8 | stripe | 627.15 | |
| 实测 | wikipedia-20061104 | 8 | tail_cta | 463.66 | |
| 实测 | wikipedia-20061104 | 8 | tile | 483.04 | |
| 实测 | wikipedia-20061104 | 8 | union2 | 662.23 | |
| 实测 | wikipedia-20061104 | 8 | union4 | 808.10 | |
| 实测 | wikipedia-20061104 | 8 | v7_always_probe | 421.72 | |
| 实测 | wikipedia-20061104 | 8 | v7_no_library | 415.43 | |
| 实测 | wikipedia-20061104 | 8 | v7_no_locality | 413.93 | |
| 实测 | wikipedia-20061104 | 8 | v7_no_new | 421.68 | |
| 实测 | wikipedia-20061104 | 8 | v7_no_tail | 412.13 | |
| 实测 | wikipedia-20061104 | 8 | v7_repeat | 412.45 | |
| 实测 | wikipedia-20061104 | 8 | warp_row | 476.87 | |
| 实测 | wikipedia-20061104 | 8 | wide7 | 468.45 | |
| 实测 | wikipedia-20061104 | 8 | width_v7 | 464.81 | |
| 实测 | wikipedia-20061104 | 32 | adaptive_v6 | 1499.72 | |
| 实测 | wikipedia-20061104 | 32 | adaptive_v7 | 1504.77 | |
| 实测 | wikipedia-20061104 | 32 | balance | 1765.10 | |
| 实测 | wikipedia-20061104 | 32 | bucket7 | 1754.01 | |
| 实测 | wikipedia-20061104 | 32 | budget_v7 | 1757.82 | |
| 实测 | wikipedia-20061104 | 32 | compact | 1746.60 | |
| 实测 | wikipedia-20061104 | 32 | csr | 1759.74 | |
| 实测 | wikipedia-20061104 | 32 | csr4 | 1759.00 | |
| 实测 | wikipedia-20061104 | 32 | cusparse | 2047.03 | |
| 实测 | wikipedia-20061104 | 32 | cusparse2 | 2044.10 | |
| 实测 | wikipedia-20061104 | 32 | direct_compact | 1741.04 | |
| 实测 | wikipedia-20061104 | 32 | direct_tile | 1756.24 | |
| 实测 | wikipedia-20061104 | 32 | direct_vec | 1746.03 | |
| 实测 | wikipedia-20061104 | 32 | direct_wide | 1764.45 | |
| 实测 | wikipedia-20061104 | 32 | ge_crc | 1761.59 | |
| 实测 | wikipedia-20061104 | 32 | merge4 | 1789.38 | |
| 实测 | wikipedia-20061104 | 32 | packed_csr | 1755.87 | |
| 实测 | wikipedia-20061104 | 32 | packed_csr4 | 1759.73 | |
| 实测 | wikipedia-20061104 | 32 | packed_cusparse | 2045.20 | |
| 实测 | wikipedia-20061104 | 32 | packed_wide | 1776.52 | |
| 实测 | wikipedia-20061104 | 32 | reuse_only_v7 | 1716.59 | |
| 实测 | wikipedia-20061104 | 32 | scale_budget_v7 | 1504.24 | |
| 实测 | wikipedia-20061104 | 32 | scale_only_v7 | 1747.69 | |
| 实测 | wikipedia-20061104 | 32 | scale_reuse_v7 | 1727.33 | |
| 实测 | wikipedia-20061104 | 32 | scale_v7 | 1749.40 | |
| 实测 | wikipedia-20061104 | 32 | sorted_compact | 1510.64 | |
| 实测 | wikipedia-20061104 | 32 | sorted_tile | 1601.88 | |
| 实测 | wikipedia-20061104 | 32 | sorted_vec | 1502.81 | |
| 实测 | wikipedia-20061104 | 32 | sorted_wide | 1506.70 | |
| 实测 | wikipedia-20061104 | 32 | split | 1884.09 | |
| 实测 | wikipedia-20061104 | 32 | split_tail7 | 1720.31 | |
| 实测 | wikipedia-20061104 | 32 | stream7 | 1744.63 | |
| 实测 | wikipedia-20061104 | 32 | stripe | 2342.83 | |
| 实测 | wikipedia-20061104 | 32 | tail_cta | 1714.74 | |
| 实测 | wikipedia-20061104 | 32 | tile | 1762.62 | |
| 实测 | wikipedia-20061104 | 32 | union2 | 2014.33 | |
| 实测 | wikipedia-20061104 | 32 | union4 | 2168.33 | |
| 实测 | wikipedia-20061104 | 32 | v7_always_probe | 1506.72 | |
| 实测 | wikipedia-20061104 | 32 | v7_no_library | 1508.38 | |
| 实测 | wikipedia-20061104 | 32 | v7_no_locality | 1499.09 | |
| 实测 | wikipedia-20061104 | 32 | v7_no_new | 1506.11 | |
| 实测 | wikipedia-20061104 | 32 | v7_no_tail | 1490.12 | |
| 实测 | wikipedia-20061104 | 32 | v7_repeat | 1511.99 | |
| 实测 | wikipedia-20061104 | 32 | warp_row | 1777.38 | |
| 实测 | wikipedia-20061104 | 32 | wide7 | 1743.60 | |
| 实测 | wikipedia-20061104 | 32 | width_v7 | 1744.51 | |
| 拒绝 | Freescale2 | - | spmv | - | precheck: need 7804836720, available 7387217920 |
| 拒绝 | wikipedia-20061104 | - | spmv | - | precheck: need 8387666044, available 7387217920 |

## 完整求解（固定算法后的后端比较，正式九轮）

| 范围 | 对照 → 候选 | 指标 | 加速比 | 95% 区间 | 组数 / 应有 | 完整 |
|---|---|---|---:|---|---:|---|
| all_24 | cusparse+host → adaptive_v7+optimized | full | 1.231 | [1.077, 1.429] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v7+optimized | av | 1.907 | [1.671, 2.142] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v7+optimized | prepare_av | 1.669 | [1.562, 1.783] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v7+host | full | 1.044 | [1.023, 1.064] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v7+host | av | 1.913 | [1.650, 2.166] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v7+host | prepare_av | 1.661 | [1.556, 1.774] | 24 / 24 | True |
| all_24 | cusparse+optimized → adaptive_v7+optimized | full | 1.022 | [1.007, 1.036] | 24 / 24 | True |
| all_24 | cusparse+optimized → adaptive_v7+optimized | av | 1.895 | [1.652, 2.135] | 24 / 24 | True |
| all_24 | cusparse+optimized → adaptive_v7+optimized | prepare_av | 1.668 | [1.575, 1.766] | 24 / 24 | True |
| all_24 | adaptive_v7+host → adaptive_v7+optimized | full | 1.180 | [1.030, 1.368] | 24 / 24 | True |
| all_24 | adaptive_v7+host → adaptive_v7+optimized | av | 0.997 | [0.969, 1.017] | 24 / 24 | True |
| all_24 | adaptive_v7+host → adaptive_v7+optimized | prepare_av | 1.005 | [0.993, 1.015] | 24 / 24 | True |
| all_24 | adaptive_v6+host → adaptive_v7+optimized | full | 1.201 | [1.048, 1.392] | 24 / 24 | True |
| all_24 | adaptive_v6+host → adaptive_v7+optimized | av | 0.968 | [0.925, 1.004] | 24 / 24 | True |
| all_24 | adaptive_v6+host → adaptive_v7+optimized | prepare_av | 0.995 | [0.943, 1.035] | 24 / 24 | True |
| all_24 | tail_cta+host → adaptive_v7+optimized | full | 1.218 | [1.074, 1.399] | 24 / 24 | True |
| all_24 | tail_cta+host → adaptive_v7+optimized | av | 1.028 | [0.961, 1.106] | 24 / 24 | True |
| all_24 | tail_cta+host → adaptive_v7+optimized | prepare_av | 1.170 | [1.050, 1.357] | 24 / 24 | True |
| all_24 | scale_v7+host → adaptive_v7+optimized | full | 1.192 | [1.044, 1.381] | 24 / 24 | True |
| all_24 | scale_v7+host → adaptive_v7+optimized | av | 1.058 | [0.995, 1.146] | 24 / 24 | True |
| all_24 | scale_v7+host → adaptive_v7+optimized | prepare_av | 1.030 | [0.997, 1.069] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v6+host | full | 1.026 | [1.002, 1.049] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v6+host | av | 1.971 | [1.686, 2.257] | 24 / 24 | True |
| all_24 | cusparse+host → adaptive_v6+host | prepare_av | 1.678 | [1.545, 1.828] | 24 / 24 | True |
| all_24 | adaptive_v7+host → cusparse+host | full | 0.958 | [0.939, 0.977] | 24 / 24 | True |
| all_24 | adaptive_v7+host → cusparse+host | av | 0.523 | [0.462, 0.606] | 24 / 24 | True |
| all_24 | adaptive_v7+host → cusparse+host | prepare_av | 0.602 | [0.564, 0.642] | 24 / 24 | True |
| old_18 | cusparse+host → adaptive_v7+optimized | full | 1.134 | [1.025, 1.312] | 18 / 18 | True |
| old_18 | cusparse+host → adaptive_v7+optimized | av | 1.864 | [1.584, 2.178] | 18 / 18 | True |
| old_18 | cusparse+host → adaptive_v7+optimized | prepare_av | 1.664 | [1.529, 1.817] | 18 / 18 | True |
| old_18 | adaptive_v7+host → adaptive_v7+optimized | full | 1.084 | [0.975, 1.257] | 18 / 18 | True |
| old_18 | adaptive_v7+host → adaptive_v7+optimized | av | 0.994 | [0.957, 1.021] | 18 / 18 | True |
| old_18 | adaptive_v7+host → adaptive_v7+optimized | prepare_av | 1.005 | [0.989, 1.018] | 18 / 18 | True |
| new_6 | cusparse+host → adaptive_v7+optimized | full | 1.578 | [1.461, 1.703] | 6 / 6 | True |
| new_6 | cusparse+host → adaptive_v7+optimized | av | 2.041 | [1.972, 2.112] | 6 / 6 | True |
| new_6 | cusparse+host → adaptive_v7+optimized | prepare_av | 1.686 | [1.657, 1.714] | 6 / 6 | True |
| new_6 | adaptive_v7+host → adaptive_v7+optimized | full | 1.521 | [1.448, 1.598] | 6 / 6 | True |
| new_6 | adaptive_v7+host → adaptive_v7+optimized | av | 1.006 | [1.003, 1.008] | 6 / 6 | True |
| new_6 | adaptive_v7+host → adaptive_v7+optimized | prepare_av | 1.007 | [1.004, 1.010] | 6 / 6 | True |
| large_12 | cusparse+host → adaptive_v7+optimized | full | 1.465 | [1.255, 1.651] | 12 / 12 | True |
| large_12 | cusparse+host → adaptive_v7+optimized | av | 2.157 | [2.019, 2.326] | 12 / 12 | True |
| large_12 | cusparse+host → adaptive_v7+optimized | prepare_av | 1.692 | [1.611, 1.783] | 12 / 12 | True |
| large_12 | adaptive_v7+host → adaptive_v7+optimized | full | 1.415 | [1.232, 1.559] | 12 / 12 | True |
| large_12 | adaptive_v7+host → adaptive_v7+optimized | av | 1.003 | [0.993, 1.011] | 12 / 12 | True |
| large_12 | adaptive_v7+host → adaptive_v7+optimized | prepare_av | 1.012 | [1.004, 1.023] | 12 / 12 | True |
| single_8 | cusparse+host → adaptive_v7+optimized | full | 1.078 | [1.018, 1.136] | 8 / 8 | True |
| single_8 | cusparse+host → adaptive_v7+optimized | av | 1.123 | [0.973, 1.290] | 8 / 8 | True |
| single_8 | cusparse+host → adaptive_v7+optimized | prepare_av | 1.304 | [1.096, 1.678] | 8 / 8 | True |
| single_8 | adaptive_v7+host → adaptive_v7+optimized | full | 1.004 | [0.936, 1.076] | 8 / 8 | True |
| single_8 | adaptive_v7+host → adaptive_v7+optimized | av | 1.028 | [1.002, 1.071] | 8 / 8 | True |
| single_8 | adaptive_v7+host → adaptive_v7+optimized | prepare_av | 1.024 | [0.981, 1.075] | 8 / 8 | True |

### 求解消融（adaptive_v7，单项改动 ÷ 同系统同列数的 host 正式九轮，跨阶段诊断）

| 比较 | 指标 | 加速比 | 95% 区间 | 组数 / 应有 | 完整 |
|---|---|---:|---|---:|---|
| host_vs_device_only | full | 1.129 | [0.983, 1.307] | 24 / 24 | True |
| host_vs_device_only | av | 0.981 | [0.939, 1.014] | 24 / 24 | True |
| host_vs_device_only | prepare_av | 0.997 | [0.983, 1.009] | 24 / 24 | True |
| host_vs_gram_only | full | 0.998 | [0.961, 1.026] | 24 / 24 | True |
| host_vs_gram_only | av | 0.980 | [0.941, 1.010] | 24 / 24 | True |
| host_vs_gram_only | prepare_av | 0.979 | [0.940, 1.012] | 24 / 24 | True |
| host_vs_inplace_only | full | 0.993 | [0.960, 1.023] | 24 / 24 | True |
| host_vs_inplace_only | av | 0.975 | [0.939, 1.005] | 24 / 24 | True |
| host_vs_inplace_only | prepare_av | 0.981 | [0.963, 0.998] | 24 / 24 | True |
| host_vs_fused_only | full | 0.977 | [0.940, 1.008] | 24 / 24 | True |
| host_vs_fused_only | av | 0.948 | [0.892, 1.018] | 24 / 24 | True |
| host_vs_fused_only | prepare_av | 0.957 | [0.931, 0.983] | 24 / 24 | True |
| formal_vs_diagnostic_host | full | 0.953 | [0.911, 0.993] | 24 / 24 | True |
| formal_vs_diagnostic_host | av | 0.981 | [0.941, 1.019] | 24 / 24 | True |
| formal_vs_diagnostic_host | prepare_av | 0.981 | [0.944, 1.013] | 24 / 24 | True |
| formal_vs_diagnostic_optimized | full | 0.970 | [0.961, 0.978] | 24 / 24 | True |
| formal_vs_diagnostic_optimized | av | 1.005 | [0.984, 1.029] | 24 / 24 | True |
| formal_vs_diagnostic_optimized | prepare_av | 1.001 | [0.980, 1.024] | 24 / 24 | True |

## 求解时间构成（诊断轮，多列）

| 后端 | 流程 | 记录 | 步数 | 总时间中位数 ms | 预条件/总 | 最小二乘/总 | 更新/总 | 设备复核 | 主机回退 | 回退 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v6 | host | 72 | 1401 | 115.468 | 0.023 | 0.232 | 0.159 | 0 | 0 | 0.000 |
| adaptive_v6 | optimized | 72 | 1401 | 110.697 | 0.037 | 0.381 | 0.216 | 63 | 0 | 0.000 |
| adaptive_v7 | host | 72 | 1401 | 118.119 | 0.023 | 0.232 | 0.159 | 0 | 0 | 0.000 |
| adaptive_v7 | optimized | 72 | 1401 | 105.741 | 0.037 | 0.379 | 0.216 | 63 | 0 | 0.000 |
| cusparse | host | 72 | 1401 | 119.838 | 0.022 | 0.225 | 0.154 | 0 | 0 | 0.000 |
| cusparse | optimized | 72 | 1401 | 116.408 | 0.037 | 0.372 | 0.210 | 63 | 0 | 0.000 |
| global_fixed | host | 72 | 1401 | 114.942 | 0.023 | 0.238 | 0.162 | 0 | 0 | 0.000 |
| global_fixed | optimized | 72 | 1401 | 109.256 | 0.038 | 0.380 | 0.215 | 63 | 0 | 0.000 |
| scale_v7 | host | 72 | 1401 | 122.610 | 0.023 | 0.229 | 0.157 | 0 | 0 | 0.000 |
| scale_v7 | optimized | 72 | 1401 | 106.941 | 0.037 | 0.379 | 0.214 | 63 | 0 | 0.000 |
| tail_cta | host | 72 | 1401 | 123.514 | 0.023 | 0.232 | 0.159 | 0 | 0 | 0.000 |
| tail_cta | optimized | 72 | 1401 | 110.010 | 0.037 | 0.376 | 0.214 | 63 | 0 | 0.000 |

## 决策代价

| 模式 | 单元 | 在线中位数 ms | 90% 分位 ms | 门控假设 ms |
|---|---:|---:|---:|---:|
| D0 | 454 | 0.0028 | 0.0050 | 0.0025 |
| DB | 82 | 0.0127 | 0.0381 | 0.0122 |
| DP | 125 | 0.0245 | 0.0335 | 0.0246 |
| DT | 441 | 0.1085 | 0.4301 | 0.2184 |
| DPT | 50 | 0.2473 | 0.4863 | 0.2341 |
| always_probe | 1152 | 0.0306 | 0.2900 | 0.0212 |

## 切换四类（含单列与复用 16 次，相对列宽、三因素默认、规模列宽查表分别统计）

| 策略 | 参照 | 组数 | 未扫同路 | 未扫换路 | 已扫同路 | 已扫换路 |
|---|---|---:|---:|---:|---:|---:|
| adaptive_v7 | width | 1296 | 214 | 424 | 199 | 459 |
| adaptive_v7 | scale_default | 1296 | 628 | 10 | 320 | 338 |
| adaptive_v7 | scale_width | 1296 | 413 | 225 | 287 | 371 |
| v7_no_new | width | 1296 | 388 | 605 | 29 | 274 |
| v7_no_new | scale_default | 1296 | 714 | 279 | 85 | 218 |
| v7_no_new | scale_width | 1296 | 317 | 676 | 73 | 230 |
| v7_no_tail | width | 1296 | 294 | 697 | 117 | 188 |
| v7_no_tail | scale_default | 1296 | 953 | 38 | 150 | 155 |
| v7_no_tail | scale_width | 1296 | 658 | 333 | 134 | 171 |
| v7_no_locality | width | 1296 | 239 | 541 | 142 | 374 |
| v7_no_locality | scale_default | 1296 | 765 | 15 | 227 | 289 |
| v7_no_locality | scale_width | 1296 | 412 | 368 | 230 | 286 |
| v7_no_library | width | 1296 | 214 | 424 | 198 | 460 |
| v7_no_library | scale_default | 1296 | 600 | 38 | 300 | 358 |
| v7_no_library | scale_width | 1296 | 412 | 226 | 281 | 377 |

## 回退层次（决策证据到达的最深链级；-1 为未读取）

| 策略 | 层次 | 单元 | 付费 | 换路 |
|---|---|---:|---:|---:|
| adaptive_v7 | -1 | 532 | 0 | 0 |
| adaptive_v7 | 0 | 14 | 0 | 0 |
| adaptive_v7 | 1 | 138 | 46 | 48 |
| adaptive_v7 | 2 | 612 | 612 | 300 |
| v7_no_new | -1 | 818 | 0 | 0 |
| v7_no_new | 0 | 14 | 0 | 0 |
| v7_no_new | 1 | 161 | 0 | 23 |
| v7_no_new | 2 | 303 | 303 | 188 |
| v7_no_tail | -1 | 839 | 0 | 0 |
| v7_no_tail | 0 | 14 | 0 | 0 |
| v7_no_tail | 1 | 146 | 8 | 45 |
| v7_no_tail | 2 | 297 | 297 | 148 |
| v7_no_locality | -1 | 674 | 0 | 0 |
| v7_no_locality | 0 | 14 | 0 | 0 |
| v7_no_locality | 1 | 138 | 46 | 53 |
| v7_no_locality | 2 | 470 | 470 | 251 |
| v7_no_library | -1 | 509 | 0 | 0 |
| v7_no_library | 0 | 14 | 0 | 0 |
| v7_no_library | 1 | 162 | 47 | 54 |
| v7_no_library | 2 | 611 | 611 | 299 |

## 主任务长尾信号覆盖

真值为最长行至少 256 项且行长变异系数至少 1.5。DP 用抽样最长行至少 128 项作代理信号，DT/DPT 读取精确行指针统计，D0/DB 不读结构。下表衡量可见信息，不以换核推断检出率。

| 策略 | 长尾组 | 可见正信号 | 已读无信号 | 长尾未读 | 非长尾误报 | 已读组触发比 | 长尾检出比 | 已读长尾检出比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v7 | 264 | 132 | 7 | 125 | 0 | 0.3455 | 0.5000 | 0.9496 |
| v7_no_new | 264 | 61 | 3 | 200 | 0 | 0.2891 | 0.2311 | 0.9531 |
| v7_no_tail | 264 | 48 | 13 | 203 | 6 | 0.3234 | 0.1818 | 0.7869 |
| v7_no_locality | 264 | 95 | 0 | 169 | 0 | 0.3322 | 0.3598 | 1.0000 |
| v7_no_library | 264 | 134 | 5 | 125 | 0 | 0.3508 | 0.5076 | 0.9640 |

## 最低检查集

| 矩阵 | k/N | 付费 | 模式 | 默认路 | 最终路 | adaptive_v7 总时间 ms | width_v7 | scale_v7 | 三因素默认 | adaptive_v6 | cuSPARSE | G7 (stream7) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| zipf | 16/32 | 1 | DT | balance | tail_cta | 1.970 | 1.896 | 1.623 | 1.603 | 6.180 | 3.452 | 3.354 |
| zipf | 32/32 | 0 | D0 | tail_cta | tail_cta | 2.461 | 2.547 | 2.531 | 2.479 | 5.439 | 3.415 | 3.415 |
| com-youtube | 4/8 | 1 | DT | stream7 | tail_cta | 13.768 | 24.589 | 23.629 | 23.305 | 21.896 | 22.888 | 23.529 |
| com-youtube | 64/32 | 1 | DP | sorted_vec | stream7 | 170.395 | 169.938 | 170.139 | 177.125 | 176.578 | 187.422 | 170.061 |
| com-youtube | 128/32 | 1 | DPT | sorted_vec | sorted_vec | 349.165 | 288.249 | 289.482 | 348.474 | 347.949 | 381.245 | 288.463 |
| hold5_overlap | 128/32 | 1 | DPT | sorted_vec | sorted_vec | 255.379 | 189.592 | 190.608 | 254.585 | 254.745 | 241.020 | 190.104 |
| hold6_scatter_shared | 128/32 | 1 | DPT | sorted_vec | sorted_vec | 229.752 | 190.038 | 190.000 | 230.050 | 230.094 | 238.667 | 189.265 |
| block256k | 128/32 | 1 | DPT | sorted_vec | stream7 | 71.737 | 71.419 | 71.242 | 59.594 | 58.801 | 100.485 | 70.892 |
| web-Google-in | 128/32 | 1 | DPT | sorted_vec | sorted_vec | 213.223 | 375.621 | 375.831 | 212.608 | 212.567 | 425.698 | 375.924 |
| local_dg | 64/32 | 1 | DT | balance | compact | 0.605 | 0.722 | 0.624 | 0.645 | 0.753 | 1.124 | 0.715 |

## 时钟核对（WSL 单调时钟 ÷ 墙钟 / 主机时钟 / 设备事件）

偏差超过 2% 的项：['after_operators: monotonic_over_host=1.0388', 'end: monotonic_over_host=1.0569', 'end: monotonic_over_event=1.0438']。偏差只标注绝对时间不确定，不做事后缩放。

| 时刻 | 时钟源 | 单调÷墙钟 | 单调÷主机 | 单调÷事件 | 事件 ms | 单调 ms |
|---|---|---:|---:|---:|---:|---:|
| start | acpi_pm | 1.0000 | 0.9951 | 0.9978 | 48.751 | 48.644 |
| middle | acpi_pm | 1.0000 | 0.9952 | 0.9811 | 46.436 | 45.557 |
| after_operators | acpi_pm | 1.0000 | 1.0388 | 0.9837 | 50.694 | 49.869 |
| end | acpi_pm | 1.0000 | 1.0569 | 1.0438 | 48.862 | 51.003 |

## 计时抖动（主任务 IQR ÷ 中位数；重复策略差异）

- adaptive_v7 主任务 819 组，IQR/中位数 > 15% 的 167 组；cuSPARSE 同口径 155 组；重复策略与正式差 > 10% 的 57 组。
- IQR/中位数的中位数：V7 0.0626，cuSPARSE 0.0335。
- 27 轮诊断：已执行，见 diagnostic27_* 文件。

## 峰值显存（public7 矩形，每 50 ms 轮询）

| 矩形 | 峰值已用 MiB | 样本数 |
|---|---:|---:|
| public7_base | 4862 | 21388 |
| public7_stress | 8188 | 76636 |
| public7_wide | 5938 | 29975 |

## 核资源（cuFuncGetAttribute；硬件计数器不可用）

| 核 | 寄存器 | 局部内存 B | 共享内存 B |
|---|---:|---:|---:|
| bucket7_128_1_4 | 42 | 0 | 0 |
| bucket7_128_2_4 | 40 | 0 | 0 |
| bucket7_128_2_8 | 40 | 0 | 0 |
| bucket7_128_4_4 | 40 | 0 | 0 |
| bucket7_64_1_4 | 42 | 0 | 0 |
| bucket7_64_1_8 | 42 | 0 | 0 |
| bucket7_64_2_4 | 40 | 0 | 0 |
| bucket7_64_2_8 | 40 | 0 | 0 |
| bucket7_map_128 | 30 | 0 | 160 |
| bucket7_map_512 | 40 | 0 | 640 |
| compact | 52 | 0 | 0 |
| compact_sorted | 54 | 0 | 0 |
| merge4_128_32_1_4 | 39 | 0 | 0 |
| merge4_128_32_4_4 | 51 | 0 | 0 |
| merge4_16_16_1_4 | 40 | 0 | 0 |
| merge4_1_1_1_4 | 40 | 0 | 0 |
| merge4_32_32_1_4 | 39 | 0 | 0 |
| merge4_4_4_1_4 | 42 | 0 | 0 |
| merge4_64_32_1_4 | 39 | 0 | 0 |
| merge4_64_32_2_4 | 46 | 0 | 0 |
| split7_build | 38 | 0 | 0 |
| split7_count | 22 | 0 | 2048 |
| split7_main_1024_256_8 | 62 | 0 | 1024 |
| split7_main_1024_512_8 | 62 | 0 | 1024 |
| split7_main_4096_256_8 | 62 | 0 | 1024 |
| split7_main_4096_512_8 | 62 | 0 | 1024 |
| split7_offsets | 24 | 0 | 2048 |
| split7_reduce_256 | 40 | 0 | 0 |
| split7_reduce_512 | 40 | 0 | 0 |
| stream7_128_1_4 | 40 | 0 | 0 |
| stream7_128_2_4 | 39 | 0 | 0 |
| stream7_128_2_8 | 39 | 0 | 0 |
| stream7_128_4_4 | 42 | 0 | 0 |
| stream7_128_4_8 | 42 | 0 | 0 |
| stream7_16_1_4 | 40 | 0 | 0 |
| stream7_16_1_8 | 40 | 0 | 0 |
| stream7_16_2_4 | 39 | 0 | 0 |
| stream7_16_4_4 | 42 | 0 | 0 |
| stream7_1_1_4 | 38 | 0 | 0 |
| stream7_32_1_4 | 40 | 0 | 0 |
| stream7_32_1_8 | 40 | 0 | 0 |
| stream7_32_2_4 | 39 | 0 | 0 |
| stream7_32_4_4 | 42 | 0 | 0 |
| stream7_4_1_4 | 40 | 0 | 0 |
| stream7_4_2_4 | 39 | 0 | 0 |
| stream7_64_1_4 | 40 | 0 | 0 |
| stream7_64_2_4 | 39 | 0 | 0 |
| stream7_64_2_8 | 39 | 0 | 0 |
| stream7_64_4_4 | 42 | 0 | 0 |
| tail_cta_128_4 | 62 | 0 | 512 |
| tail_cta_128_8 | 62 | 0 | 1024 |
| tail_cta_256_4 | 62 | 0 | 512 |
| tail_cta_256_8 | 62 | 0 | 1024 |
| tail_cta_512_4 | 62 | 0 | 512 |
| tail_cta_512_8 | 62 | 0 | 1024 |
| wide7_128_1_4 | 42 | 0 | 0 |
| wide7_128_2_4 | 40 | 0 | 0 |
| wide7_128_2_8 | 40 | 0 | 0 |
| wide7_128_4_4 | 40 | 0 | 0 |
| wide7_64_1_4 | 42 | 0 | 0 |
| wide7_64_1_8 | 42 | 0 | 0 |
| wide7_64_2_4 | 40 | 0 | 0 |
| wide7_64_2_8 | 40 | 0 | 0 |

## 摊销（校准与建表用时 ÷ 主组合的净节省）

| 项目 | 秒 | 净节省 ms | 需要的完整评估次数 |
|---|---:|---:|---:|
| calibration | 9982.1 | - | - |
| fit | 17.4 | - | - |
| nested_replay | 204.4 | - | - |
| adaptive_v7 over width_v7 | - | 1559.754 | 6411.0 |
| adaptive_v7 over cusparse | - | 7977.061 | 1253.5 |
| adaptive_v7 over scale_budget_v7 | - | 192.284 | 52004.3 |
| adaptive_v7 over stream7 | - | 1832.813 | 5455.9 |

## 校准三折候选空间诊断（每池最优耗时 ÷ 该池列宽路径耗时）

| 池 | 同样本 | 三折 | 相对 R6 池增益（同样本） | 相对 R6 池增益（三折） |
|---|---:|---:|---:|---:|
| old 全部 | 0.881 | 0.902 | 1.000 | 1.000 |
| old 窄列 | 0.881 | 0.903 | 1.000 | 1.000 |
| old 宽列 | 0.882 | 0.900 | 1.000 | 1.000 |
| plus_stream7 全部 | 0.841 | 0.860 | 1.055 | 1.055 |
| plus_stream7 窄列 | 0.834 | 0.854 | 1.067 | 1.067 |
| plus_stream7 宽列 | 0.857 | 0.872 | 1.031 | 1.031 |
| plus_split_tail7 全部 | 0.880 | 0.903 | 0.999 | 0.999 |
| plus_split_tail7 窄列 | 0.880 | 0.904 | 0.999 | 0.999 |
| plus_split_tail7 宽列 | 0.881 | 0.900 | 1.000 | 1.000 |
| full 全部 | 0.841 | 0.860 | 1.055 | 1.055 |
| full 窄列 | 0.833 | 0.854 | 1.067 | 1.067 |
| full 宽列 | 0.856 | 0.872 | 1.031 | 1.031 |
| without_stream7 全部 | 0.880 | 0.903 | 1.000 | 1.000 |
| without_stream7 窄列 | 0.880 | 0.904 | 0.999 | 0.999 |
| without_stream7 宽列 | 0.881 | 0.900 | 1.001 | 1.001 |
| without_split_tail7 全部 | 0.841 | 0.860 | 1.055 | 1.055 |
| without_split_tail7 窄列 | 0.834 | 0.854 | 1.067 | 1.067 |
| without_split_tail7 宽列 | 0.857 | 0.872 | 1.031 | 1.031 |
| plus_wide7 全部 | 0.881 | 0.900 | 1.001 | 1.001 |
| plus_wide7 宽列 | 0.881 | 0.900 | 1.001 | 1.001 |
| plus_bucket7 全部 | 0.882 | 0.900 | 1.000 | 1.000 |
| plus_bucket7 宽列 | 0.882 | 0.900 | 1.000 | 1.000 |
| without_wide7 全部 | 0.857 | 0.872 | 1.031 | 1.031 |
| without_wide7 宽列 | 0.857 | 0.872 | 1.031 | 1.031 |
| without_bucket7 全部 | 0.856 | 0.872 | 1.031 | 1.031 |
| without_bucket7 宽列 | 0.856 | 0.872 | 1.031 | 1.031 |

## 未完成项

| 类型 | 块 | 矩阵 | k | 右端 | 方法 | 状态 | 原因 | 误差 rel / comp |
|---|---|---|---|---|---|---|---|---|
| skip | public7_stress | Freescale2 | 128 |  | spmv | skipped | precheck_insufficient_device_memory: need 7804836720, available 7387217920 |  /  |
| skip | public7_stress | wikipedia-20061104 | 128 |  | spmv | skipped | precheck_insufficient_device_memory: need 8387666044, available 7387217920 |  /  |
