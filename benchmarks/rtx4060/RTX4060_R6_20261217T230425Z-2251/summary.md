# 第六轮 RTX 4060 实验摘要

## 调度器

- 参数：lam=1.0，kappa=0.0，tau=0.0
- 读取特征的单元（规模,k,N → 模式）：(0, 16, 3)→DP, (2, 128, 0)→DP, (2, 128, 3)→DT, (2, 16, 3)→DT, (2, 4, 0)→DP, (2, 4, 1)→DP, (2, 4, 2)→DPT, (2, 4, 3)→DPT
- 外层整组留一回放（校准）：{"all": {"cells": 960, "geomean": 1.0782139247782017, "default": 0.9967361112424333, "paid": 0.184375, "switched": 0.09895833333333333, "worst": 0.348992844975989, "lcb": 0.06711849443575676}, "N1": {"cells": 240, "geomean": 1.1098832914255206, "default": 0.9965607179811827, "paid": 0.18333333333333332, "switched": 0.14583333333333334, "worst": 0.8100274120683, "lcb": 0.0915830554504434}, "N8+": {"cells": 720, "geomean": 1.0678595695862216, "default": 0.9967945825223515, "paid": 0.18472222222222223, "switched": 0.08333333333333333, "worst": 0.348992844975989, "lcb": 0.056964491272676665}, "k1": {"cells": 160, "geomean": 1.0833419413787475, "default": 0.9943700826948063, "paid": 0.05625, "switched": 0.0, "worst": 0.41657566343490765, "lcb": 0.06093288138555373}, "k4+": {"cells": 800, "geomean": 1.0771912379686626, "default": 0.9972099920981147, "paid": 0.21, "switched": 0.11875, "worst": 0.348992844975989, "lcb": 0.06655603503198432}}
- 用时：校准 6914 s，建表 199 s

## 三个目标（主复用档 N=1、8、32，多列）

| 目标 | 对照 → 候选 | 加速比 | 95% 区间 | 下限判定 |
|---|---|---:|---|---|
| fixed_vs_default | cusparse → csr | 1.277 | [1.229, 1.322] | below_target |
| fixed_vs_default | cusparse → csr4 | 1.270 | [1.170, 1.366] | below_target |
| fixed_vs_default | cusparse → warp_row | 1.215 | [1.173, 1.256] | below_target |
| fixed_vs_default | cusparse → packed_csr | 1.391 | [1.290, 1.512] | below_target |
| fixed_vs_default | cusparse → packed_csr4 | 1.375 | [1.240, 1.528] | below_target |
| fixed_vs_default | cusparse → tile | 1.424 | [1.285, 1.585] | below_target |
| fixed_vs_default | cusparse → stripe | 1.176 | [1.078, 1.302] | below_target |
| fixed_vs_default | cusparse → balance | 1.407 | [1.330, 1.499] | below_target |
| fixed_vs_default | cusparse → compact | 1.427 | [1.308, 1.563] | below_target |
| fixed_vs_default | cusparse → direct_tile | 1.313 | [1.211, 1.412] | below_target |
| fixed_vs_default | cusparse → direct_compact | 1.320 | [1.239, 1.399] | below_target |
| fixed_vs_default | cusparse → sorted_tile | 1.028 | [0.932, 1.123] | below_target |
| fixed_vs_default | cusparse → sorted_compact | 0.974 | [0.859, 1.090] | below_target |
| fixed_vs_default | cusparse → tail_cta | 1.362 | [1.314, 1.409] | below_target |
| fixed_vs_default | cusparse → merge4 | 1.084 | [0.963, 1.201] | below_target |
| adaptive_vs_width | width_v6 → adaptive_v6 | 1.091 | [1.057, 1.129] | below_target |
| adaptive_vs_default | cusparse → adaptive_v6 | 1.572 | [1.480, 1.678] | below_target |

覆盖：705 个单元；目标 {'fixed_vs_default': 1.5, 'adaptive_vs_width': 1.3, 'adaptive_vs_default': 2.0}

## 分层加速比（对照 ÷ 候选，几何平均）

| 范围 | 对照 → 候选 | 加速比 | 下限 | 上限 | 组数 | 7/9 轮获胜组 | 最差组 | 最大损失 ms |
|---|---|---:|---:|---:|---:|---:|---|---:|
| N=1 | width_v6 → adaptive_v6 | 1.154 | 1.102 | 1.219 | 282 | 138 | 0.751（interp6 64/1） | 0.863 |
| N=1 | cusparse → adaptive_v6 | 1.249 | 1.164 | 1.355 | 282 | 218 | 0.782（hold6_block_scatter 1/1） | 0.670 |
| N=16 | width_v6 → adaptive_v6 | 1.081 | 1.044 | 1.121 | 282 | 105 | 0.419（zipf 16/16） | 26.826 |
| N=16 | cusparse → adaptive_v6 | 1.661 | 1.559 | 1.778 | 282 | 243 | 0.590（zipf 32/16） | 7.598 |
| N=32 | width_v6 → adaptive_v6 | 1.039 | 1.002 | 1.077 | 282 | 92 | 0.328（zipf 16/32） | 57.219 |
| N=32 | cusparse → adaptive_v6 | 1.761 | 1.629 | 1.913 | 282 | 238 | 0.549（zipf 32/32） | 14.028 |
| N=8 | width_v6 → adaptive_v6 | 1.113 | 1.069 | 1.163 | 282 | 119 | 0.475（zipf 16/8） | 11.460 |
| N=8 | cusparse → adaptive_v6 | 1.553 | 1.452 | 1.670 | 282 | 246 | 0.645（zipf 64/8） | 4.161 |
| k=1 | width_v6 → adaptive_v6 | 1.154 | 1.082 | 1.244 | 188 | 68 | 0.485（zipf 1/32） | 1.760 |
| k=1 | cusparse → adaptive_v6 | 1.231 | 1.114 | 1.386 | 188 | 77 | 0.675（zipf 1/32） | 6.035 |
| k=128 | width_v6 → adaptive_v6 | 1.045 | 1.009 | 1.087 | 188 | 74 | 0.726（sherman5 128/32） | 57.219 |
| k=128 | cusparse → adaptive_v6 | 1.451 | 1.352 | 1.566 | 188 | 170 | 0.649（zipf 128/16） | 14.028 |
| k=16 | width_v6 → adaptive_v6 | 1.117 | 1.042 | 1.204 | 188 | 71 | 0.328（zipf 16/32） | 4.142 |
| k=16 | cusparse → adaptive_v6 | 1.684 | 1.570 | 1.805 | 188 | 179 | 0.603（zipf 16/32） | 2.450 |
| k=32 | width_v6 → adaptive_v6 | 1.132 | 1.055 | 1.224 | 188 | 58 | 0.423（zipf 32/32） | 3.792 |
| k=32 | cusparse → adaptive_v6 | 1.553 | 1.425 | 1.703 | 188 | 171 | 0.549（zipf 32/32） | 2.962 |
| k=4 | width_v6 → adaptive_v6 | 1.089 | 1.053 | 1.133 | 188 | 104 | 0.632（1138_bus 4/32） | 6.163 |
| k=4 | cusparse → adaptive_v6 | 1.997 | 1.938 | 2.063 | 188 | 181 | 0.969（com-youtube 4/1） | 0.380 |
| k=64 | width_v6 → adaptive_v6 | 1.044 | 0.998 | 1.096 | 188 | 79 | 0.407（local_dg 64/32） | 19.614 |
| k=64 | cusparse → adaptive_v6 | 1.448 | 1.340 | 1.574 | 188 | 167 | 0.593（zipf 64/32） | 2.585 |
| million_rows | width_v6 → adaptive_v6 | 1.048 | 1.009 | 1.086 | 144 | 58 | 0.732（com-youtube 4/8） | 10.213 |
| million_rows | cusparse → adaptive_v6 | 1.311 | 1.235 | 1.375 | 144 | 117 | 0.753（com-youtube 1/32） | 5.525 |
| no_overlap | width_v6 → adaptive_v6 | 1.101 | 1.043 | 1.162 | 480 | 217 | 0.328（zipf 16/32） | 6.163 |
| no_overlap | cusparse → adaptive_v6 | 1.444 | 1.309 | 1.608 | 480 | 388 | 0.549（zipf 32/32） | 6.035 |
| no_tail | width_v6 → adaptive_v6 | 1.117 | 1.074 | 1.170 | 840 | 341 | 0.407（local_dg 64/32） | 57.219 |
| no_tail | cusparse → adaptive_v6 | 1.668 | 1.556 | 1.806 | 840 | 740 | 0.782（hold6_block_scatter 1/1） | 14.028 |
| overlap | width_v6 → adaptive_v6 | 1.092 | 1.046 | 1.145 | 648 | 237 | 0.407（local_dg 64/32） | 57.219 |
| overlap | cusparse → adaptive_v6 | 1.621 | 1.506 | 1.754 | 648 | 557 | 0.670（email-enron 64/8） | 14.028 |
| primary | width_v6 → adaptive_v6 | 1.091 | 1.057 | 1.129 | 705 | 298 | 0.328（zipf 16/32） | 57.219 |
| primary | cusparse → adaptive_v6 | 1.572 | 1.480 | 1.678 | 705 | 644 | 0.549（zipf 32/32） | 14.028 |
| primary | cusparse → width_v6 | 1.440 | 1.378 | 1.510 | 705 | 567 | 0.495（fanout8192 64/32） | 26.727 |
| primary | width_v6 → scale_budget_v6 | 1.102 | 1.066 | 1.141 | 705 | 308 | 0.336（zipf 16/32） | 56.888 |
| primary | scale_budget_v6 → adaptive_v6 | 0.991 | 0.984 | 0.997 | 705 | 50 | 0.410（local_dg 64/32） | 12.030 |
| primary | adaptive_v5 → adaptive_v6 | 1.033 | 1.008 | 1.057 | 705 | 255 | 0.287（zipf 16/32） | 11.212 |
| primary | v5_fixed → adaptive_v6 | 1.032 | 1.006 | 1.057 | 705 | 254 | 0.299（zipf 16/32） | 11.612 |
| primary | budget_v6 → adaptive_v6 | 1.098 | 1.058 | 1.143 | 705 | 297 | 0.347（zipf 16/32） | 57.270 |
| primary | scale_v6 → adaptive_v6 | 0.990 | 0.981 | 0.999 | 705 | 87 | 0.394（local_dg 64/32） | 10.795 |
| primary | v6_no_overlap → adaptive_v6 | 0.999 | 0.992 | 1.005 | 705 | 63 | 0.390（local_dg 64/32） | 3.248 |
| primary | v6_no_tail → adaptive_v6 | 1.004 | 0.997 | 1.011 | 705 | 71 | 0.364（local_dg 64/32） | 10.957 |
| primary | v6_always_probe → adaptive_v6 | 1.048 | 1.031 | 1.069 | 705 | 223 | 0.622（bar 64/32） | 2.625 |
| primary | v6_repeat → adaptive_v6 | 0.998 | 0.991 | 1.005 | 705 | 65 | 0.384（local_dg 64/32） | 2.052 |
| primary | v6_no_new → adaptive_v6 | 1.029 | 1.012 | 1.048 | 705 | 207 | 0.374（local_dg 64/32） | 24.628 |
| primary | v6_no_sort → adaptive_v6 | 1.011 | 0.999 | 1.023 | 705 | 126 | 0.366（local_dg 64/32） | 62.082 |
| primary | width_v5 → adaptive_v6 | 1.086 | 1.054 | 1.123 | 705 | 381 | 0.290（zipf 16/32） | 57.350 |
| primary | simple_v5 → adaptive_v6 | 1.012 | 0.981 | 1.043 | 705 | 222 | 0.282（zipf 16/32） | 62.233 |
| primary | width_v6 → adaptive_v5 | 1.057 | 1.025 | 1.092 | 705 | 258 | 0.487（ca-GrQc 16/32） | 129.680 |
| primary | width_v6 → v5_fixed | 1.057 | 1.026 | 1.092 | 705 | 252 | 0.456（email-enron 4/32） | 129.547 |
| reuse16 | width_v6 → adaptive_v6 | 1.065 | 1.029 | 1.103 | 235 | 88 | 0.419（zipf 16/16） | 26.826 |
| reuse16 | cusparse → adaptive_v6 | 1.750 | 1.642 | 1.864 | 235 | 224 | 0.590（zipf 32/16） | 7.598 |
| reuse16 | cusparse → width_v6 | 1.642 | 1.558 | 1.735 | 235 | 220 | 0.533（fanout8192 64/16） | 13.995 |
| reuse16 | width_v6 → scale_budget_v6 | 1.074 | 1.036 | 1.115 | 235 | 96 | 0.419（zipf 16/16） | 26.832 |
| reuse16 | scale_budget_v6 → adaptive_v6 | 0.992 | 0.979 | 1.003 | 235 | 20 | 0.622（carex20 32/16） | 1.573 |
| reuse16 | adaptive_v5 → adaptive_v6 | 1.049 | 1.012 | 1.094 | 235 | 80 | 0.517（bar 64/16） | 5.025 |
| reuse16 | v5_fixed → adaptive_v6 | 1.039 | 1.008 | 1.071 | 235 | 98 | 0.402（zipf 32/16） | 5.422 |
| reuse16 | simple_v5 → adaptive_v6 | 1.001 | 0.957 | 1.042 | 235 | 77 | 0.379（zipf 16/16） | 31.677 |
| reuse16 | width_v6 → adaptive_v5 | 1.015 | 0.964 | 1.068 | 235 | 82 | 0.411（zipf 16/16） | 65.056 |
| reuse16 | width_v6 → v5_fixed | 1.025 | 0.996 | 1.056 | 235 | 83 | 0.537（email-enron 4/16） | 65.195 |
| scale=0 | width_v6 → adaptive_v6 | 1.159 | 1.089 | 1.225 | 504 | 222 | 0.328（zipf 16/32） | 4.142 |
| scale=0 | cusparse → adaptive_v6 | 1.795 | 1.608 | 1.972 | 504 | 446 | 0.549（zipf 32/32） | 2.962 |
| scale=1 | width_v6 → adaptive_v6 | 1.004 | 0.962 | 1.112 | 120 | 16 | 0.679（stencil19 4/32） | 1.723 |
| scale=1 | cusparse → adaptive_v6 | 1.484 | 1.363 | 1.598 | 120 | 93 | 0.782（hold6_block_scatter 1/1） | 0.670 |
| scale=2 | width_v6 → adaptive_v6 | 1.058 | 1.032 | 1.092 | 504 | 216 | 0.732（com-youtube 4/8） | 57.219 |
| scale=2 | cusparse → adaptive_v6 | 1.339 | 1.304 | 1.376 | 504 | 406 | 0.708（web-Google-in 1/32） | 14.028 |
| single | width_v6 → adaptive_v6 | 1.154 | 1.082 | 1.244 | 188 | 68 | 0.485（zipf 1/32） | 1.760 |
| single | cusparse → adaptive_v6 | 1.231 | 1.114 | 1.386 | 188 | 77 | 0.675（zipf 1/32） | 6.035 |
| single | cusparse → width_v6 | 1.067 | 1.022 | 1.121 | 188 | 36 | 0.598（bar 1/1） | 6.247 |
| single | width_v6 → scale_budget_v6 | 1.173 | 1.091 | 1.275 | 188 | 72 | 0.474（zipf 1/32） | 1.645 |
| single | scale_budget_v6 → adaptive_v6 | 0.984 | 0.962 | 1.002 | 188 | 7 | 0.412（local_dg 1/32） | 0.900 |
| single | adaptive_v5 → adaptive_v6 | 1.073 | 1.034 | 1.115 | 188 | 74 | 0.409（zipf 1/32） | 1.495 |
| single | v5_fixed → adaptive_v6 | 1.030 | 1.003 | 1.056 | 188 | 61 | 0.345（local_dg 1/32） | 1.802 |
| single | simple_v5 → adaptive_v6 | 1.047 | 1.021 | 1.073 | 188 | 72 | 0.358（bar 1/32） | 1.270 |
| single | width_v6 → adaptive_v5 | 1.075 | 0.997 | 1.169 | 188 | 65 | 0.467（com-youtube 1/16） | 18.072 |
| single | width_v6 → v5_fixed | 1.120 | 1.046 | 1.212 | 188 | 63 | 0.729（web-NotreDame 1/16） | 2.134 |
| source=hold5 | width_v6 → adaptive_v6 | 1.046 | 1.029 | 1.072 | 144 | 61 | 0.779（hold5_overlap 128/32） | 57.219 |
| source=hold5 | cusparse → adaptive_v6 | 1.303 | 1.269 | 1.339 | 144 | 112 | 0.901（hold5_hubs 1/32） | 14.028 |
| source=hold6 | width_v6 → adaptive_v6 | 1.021 | 0.965 | 1.107 | 192 | 62 | 0.723（hold6_block_scatter 4/32） | 40.890 |
| source=hold6 | cusparse → adaptive_v6 | 1.373 | 1.304 | 1.485 | 192 | 157 | 0.775（hold6_hubs_shared 1/32） | 4.903 |
| source=public6 | width_v6 → adaptive_v6 | 1.060 | 1.028 | 1.092 | 48 | 24 | 0.732（com-youtube 4/8） | 6.163 |
| source=public6 | cusparse → adaptive_v6 | 1.281 | 1.154 | 1.423 | 48 | 38 | 0.753（com-youtube 1/32） | 5.525 |
| source=test | width_v6 → adaptive_v6 | 1.129 | 1.077 | 1.179 | 744 | 307 | 0.328（zipf 16/32） | 10.213 |
| source=test | cusparse → adaptive_v6 | 1.663 | 1.530 | 1.802 | 744 | 638 | 0.549（zipf 32/32） | 6.035 |
| tail | width_v6 → adaptive_v6 | 1.036 | 0.964 | 1.099 | 288 | 113 | 0.328（zipf 16/32） | 6.163 |
| tail | cusparse → adaptive_v6 | 1.229 | 1.138 | 1.298 | 288 | 205 | 0.549（zipf 32/32） | 6.035 |
| under_million | width_v6 → adaptive_v6 | 1.103 | 1.061 | 1.151 | 984 | 396 | 0.328（zipf 16/32） | 57.219 |
| under_million | cusparse → adaptive_v6 | 1.580 | 1.473 | 1.705 | 984 | 828 | 0.549（zipf 32/32） | 14.028 |
| primary_without_two_largest_gains | width_v6 → adaptive_v6 | 1.089 | 1.055 | 1.125 | 703 | 296 | 0.328（zipf 16/32） | 57.219 |
| primary_without_two_largest_gains | cusparse → adaptive_v6 | 1.566 | 1.477 | 1.670 | 703 | 642 | 0.549（zipf 32/32） | 14.028 |

## 新核在校准集上的价值（同轮同样本，相对旧池最快路径）

| 路径 | 范围 | N | 组数 | 快 5% 以上 | 可省 ms | 全池最快 | 接近最优 | 最差比 | 三折被选 / 保持 | 获益输入 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| tail_cta | all | 1 | 240 | 13 | 10.499 | 53 | 139 | 3.960 | 37 / 34 | fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|tune_fan|tune_hubs|tune_ultra |
| tail_cta | all | 8 | 240 | 37 | 45.366 | 50 | 114 | 4.955 | 106 / 101 | fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|fit6_tail_disjoint|fit6_tail_shar |
| tail_cta | all | 16 | 240 | 33 | 61.913 | 45 | 127 | 3.254 | 94 / 93 | cal_hubs|fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|fit6_tail_disjoint|fit6_ |
| tail_cta | all | 32 | 240 | 29 | 86.496 | 42 | 110 | 2.786 | 84 / 80 | cal_hubs|fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|fit6_tail_disjoint|fit6_ |
| tail_cta | all | all | 960 | 112 | 204.274 | 190 | 490 | 4.955 | 321 / 308 | cal_hubs|fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|fit6_tail_disjoint|fit6_ |
| tail_cta | narrow | all | 640 | 107 | 191.018 | 174 | 362 | 4.955 | 316 / 303 | cal_hubs|fit5_extreme512|fit5_extreme768|fit5_tail1m|fit5_tail512|fit6_tail_disjoint|fit6_ |
| tail_cta | wide | all | 320 | 5 | 13.256 | 16 | 128 | 3.273 | 5 / 5 | tune_fan|tune_hubs |
| merge4 | all | 1 | 240 | 1 | 1.374 | 14 | 79 | 3.588 | 3 / 3 | tune_band |
| merge4 | all | 8 | 240 | 0 | 1.565 | 8 | 33 | 6.908 | 0 / 0 |  |
| merge4 | all | 16 | 240 | 0 | 1.958 | 5 | 33 | 11.084 | 0 / 0 |  |
| merge4 | all | 32 | 240 | 0 | 3.987 | 7 | 26 | 18.328 | 0 / 0 |  |
| merge4 | all | all | 960 | 1 | 8.884 | 34 | 171 | 18.328 | 3 / 3 | tune_band |
| merge4 | narrow | all | 640 | 1 | 1.728 | 12 | 78 | 18.328 | 3 / 3 | tune_band |
| merge4 | wide | all | 320 | 0 | 7.156 | 22 | 93 | 6.374 | 0 / 0 |  |
| sorted_vec | all | 1 | 80 | 0 | 0.868 | 3 | 20 | 5.329 | 0 / 0 |  |
| sorted_vec | all | 8 | 80 | 5 | 13.155 | 12 | 44 | 4.759 | 12 / 12 | fit_tail|tune_fan|tune_hubs |
| sorted_vec | all | 16 | 80 | 4 | 24.994 | 15 | 50 | 3.320 | 12 / 11 | fit_tail|tune_fan |
| sorted_vec | all | 32 | 80 | 5 | 52.627 | 17 | 53 | 2.417 | 15 / 14 | fit_tail|tune_fan|tune_hubs |
| sorted_vec | all | all | 320 | 14 | 91.643 | 47 | 167 | 5.329 | 39 / 37 | fit_tail|tune_fan|tune_hubs |
| sorted_vec | wide | all | 320 | 14 | 91.643 | 47 | 167 | 5.329 | 39 / 37 | fit_tail|tune_fan|tune_hubs |

## 特征屏蔽（离线，冻结模型不重训，仅统计读取特征的单元）

| 策略 | 屏蔽 | 单元 | 换路 | 时间比（不含决策费） | 时间比（完整策略含决策费） |
|---|---|---:|---:|---:|---:|
| adaptive_v6 | without_DP_features | 129 | 70 | 1.0178 | 1.0018 |
| adaptive_v6 | without_DT_features | 92 | 54 | 1.0332 | 1.0125 |
| adaptive_v6 | without_features | 175 | 106 | 1.0285 | 1.0146 |
| v6_no_tail | without_DP_features | 129 | 65 | 1.0259 | 1.0211 |
| v6_no_tail | without_features | 129 | 65 | 1.0259 | 1.0211 |
| v6_no_overlap | without_DP_features | 175 | 77 | 1.0146 | 1.0026 |
| v6_no_overlap | without_DT_features | 92 | 54 | 1.0332 | 1.0125 |
| v6_no_overlap | without_features | 221 | 113 | 1.0238 | 1.0127 |

## 固定求解算法后的后端比较

| 最小二乘 | 对照 → adaptive_v6 | 指标 | 加速比 | 组数 |
|---|---|---|---:|---:|
| svd | cusparse → adaptive_v6 | av | 1.648 | 6 |
| svd | cusparse → adaptive_v6 | prepare_av | 1.644 | 6 |
| svd | cusparse → adaptive_v6 | full | 0.997 | 6 |
| svd | adaptive_v5 → adaptive_v6 | av | 1.027 | 6 |
| svd | adaptive_v5 → adaptive_v6 | prepare_av | 0.996 | 6 |
| svd | adaptive_v5 → adaptive_v6 | full | 0.984 | 6 |
| svd | v5_fixed → adaptive_v6 | av | 0.984 | 6 |
| svd | v5_fixed → adaptive_v6 | prepare_av | 1.019 | 6 |
| svd | v5_fixed → adaptive_v6 | full | 0.973 | 6 |
| svd | width_v6 → adaptive_v6 | av | 1.019 | 6 |
| svd | width_v6 → adaptive_v6 | prepare_av | 1.196 | 6 |
| svd | width_v6 → adaptive_v6 | full | 1.025 | 6 |
| svd | scale_budget_v6 → adaptive_v6 | av | 0.995 | 6 |
| svd | scale_budget_v6 → adaptive_v6 | prepare_av | 0.989 | 6 |
| svd | scale_budget_v6 → adaptive_v6 | full | 0.991 | 6 |
| hybrid | cusparse → adaptive_v6 | av | 1.654 | 6 |
| hybrid | cusparse → adaptive_v6 | prepare_av | 1.631 | 6 |
| hybrid | cusparse → adaptive_v6 | full | 0.985 | 6 |
| hybrid | adaptive_v5 → adaptive_v6 | av | 1.030 | 6 |
| hybrid | adaptive_v5 → adaptive_v6 | prepare_av | 1.015 | 6 |
| hybrid | adaptive_v5 → adaptive_v6 | full | 0.993 | 6 |
| hybrid | v5_fixed → adaptive_v6 | av | 1.005 | 6 |
| hybrid | v5_fixed → adaptive_v6 | prepare_av | 1.026 | 6 |
| hybrid | v5_fixed → adaptive_v6 | full | 0.965 | 6 |
| hybrid | width_v6 → adaptive_v6 | av | 0.986 | 6 |
| hybrid | width_v6 → adaptive_v6 | prepare_av | 1.187 | 6 |
| hybrid | width_v6 → adaptive_v6 | full | 0.980 | 6 |
| hybrid | scale_budget_v6 → adaptive_v6 | av | 1.008 | 6 |
| hybrid | scale_budget_v6 → adaptive_v6 | prepare_av | 1.005 | 6 |
| hybrid | scale_budget_v6 → adaptive_v6 | full | 1.003 | 6 |
| guarded | cusparse → adaptive_v6 | av | 1.655 | 6 |
| guarded | cusparse → adaptive_v6 | prepare_av | 1.637 | 6 |
| guarded | cusparse → adaptive_v6 | full | 1.024 | 6 |
| guarded | adaptive_v5 → adaptive_v6 | av | 1.058 | 6 |
| guarded | adaptive_v5 → adaptive_v6 | prepare_av | 1.016 | 6 |
| guarded | adaptive_v5 → adaptive_v6 | full | 1.023 | 6 |
| guarded | v5_fixed → adaptive_v6 | av | 1.015 | 6 |
| guarded | v5_fixed → adaptive_v6 | prepare_av | 1.029 | 6 |
| guarded | v5_fixed → adaptive_v6 | full | 0.997 | 6 |
| guarded | width_v6 → adaptive_v6 | av | 1.002 | 6 |
| guarded | width_v6 → adaptive_v6 | prepare_av | 1.184 | 6 |
| guarded | width_v6 → adaptive_v6 | full | 1.003 | 6 |
| guarded | scale_budget_v6 → adaptive_v6 | av | 1.005 | 6 |
| guarded | scale_budget_v6 → adaptive_v6 | prepare_av | 1.020 | 6 |
| guarded | scale_budget_v6 → adaptive_v6 | full | 0.989 | 6 |
| svd | cusparse:svd → cusparse:svd | av | 1.000 | 6 |
| svd | cusparse:svd → cusparse:svd | prepare_av | 1.000 | 6 |
| svd | cusparse:svd → cusparse:svd | full | 1.000 | 6 |
| hybrid | cusparse:svd → cusparse:hybrid | av | 1.010 | 6 |
| hybrid | cusparse:svd → cusparse:hybrid | prepare_av | 1.027 | 6 |
| hybrid | cusparse:svd → cusparse:hybrid | full | 1.883 | 6 |
| guarded | cusparse:svd → cusparse:guarded | av | 1.018 | 6 |
| guarded | cusparse:svd → cusparse:guarded | prepare_av | 1.026 | 6 |
| guarded | cusparse:svd → cusparse:guarded | full | 2.274 | 6 |
| svd | adaptive_v5:svd → adaptive_v5:svd | av | 1.000 | 6 |
| svd | adaptive_v5:svd → adaptive_v5:svd | prepare_av | 1.000 | 6 |
| svd | adaptive_v5:svd → adaptive_v5:svd | full | 1.000 | 6 |
| hybrid | adaptive_v5:svd → adaptive_v5:hybrid | av | 1.012 | 6 |
| hybrid | adaptive_v5:svd → adaptive_v5:hybrid | prepare_av | 1.000 | 6 |
| hybrid | adaptive_v5:svd → adaptive_v5:hybrid | full | 1.843 | 6 |
| guarded | adaptive_v5:svd → adaptive_v5:guarded | av | 0.994 | 6 |
| guarded | adaptive_v5:svd → adaptive_v5:guarded | prepare_av | 1.002 | 6 |
| guarded | adaptive_v5:svd → adaptive_v5:guarded | full | 2.246 | 6 |
| svd | v5_fixed:svd → v5_fixed:svd | av | 1.000 | 6 |
| svd | v5_fixed:svd → v5_fixed:svd | prepare_av | 1.000 | 6 |
| svd | v5_fixed:svd → v5_fixed:svd | full | 1.000 | 6 |
| hybrid | v5_fixed:svd → v5_fixed:hybrid | av | 0.993 | 6 |
| hybrid | v5_fixed:svd → v5_fixed:hybrid | prepare_av | 1.013 | 6 |
| hybrid | v5_fixed:svd → v5_fixed:hybrid | full | 1.875 | 6 |
| guarded | v5_fixed:svd → v5_fixed:guarded | av | 0.992 | 6 |
| guarded | v5_fixed:svd → v5_fixed:guarded | prepare_av | 1.012 | 6 |
| guarded | v5_fixed:svd → v5_fixed:guarded | full | 2.277 | 6 |
| svd | width_v6:svd → width_v6:svd | av | 1.000 | 6 |
| svd | width_v6:svd → width_v6:svd | prepare_av | 1.000 | 6 |
| svd | width_v6:svd → width_v6:svd | full | 1.000 | 6 |
| hybrid | width_v6:svd → width_v6:hybrid | av | 1.048 | 6 |
| hybrid | width_v6:svd → width_v6:hybrid | prepare_av | 1.027 | 6 |
| hybrid | width_v6:svd → width_v6:hybrid | full | 1.945 | 6 |
| guarded | width_v6:svd → width_v6:guarded | av | 1.041 | 6 |
| guarded | width_v6:svd → width_v6:guarded | prepare_av | 1.033 | 6 |
| guarded | width_v6:svd → width_v6:guarded | full | 2.387 | 6 |
| svd | scale_budget_v6:svd → scale_budget_v6:svd | av | 1.000 | 6 |
| svd | scale_budget_v6:svd → scale_budget_v6:svd | prepare_av | 1.000 | 6 |
| svd | scale_budget_v6:svd → scale_budget_v6:svd | full | 1.000 | 6 |
| hybrid | scale_budget_v6:svd → scale_budget_v6:hybrid | av | 1.001 | 6 |
| hybrid | scale_budget_v6:svd → scale_budget_v6:hybrid | prepare_av | 1.003 | 6 |
| hybrid | scale_budget_v6:svd → scale_budget_v6:hybrid | full | 1.839 | 6 |
| guarded | scale_budget_v6:svd → scale_budget_v6:guarded | av | 1.013 | 6 |
| guarded | scale_budget_v6:svd → scale_budget_v6:guarded | prepare_av | 0.991 | 6 |
| guarded | scale_budget_v6:svd → scale_budget_v6:guarded | full | 2.341 | 6 |
| svd | adaptive_v6:svd → adaptive_v6:svd | av | 1.000 | 6 |
| svd | adaptive_v6:svd → adaptive_v6:svd | prepare_av | 1.000 | 6 |
| svd | adaptive_v6:svd → adaptive_v6:svd | full | 1.000 | 6 |
| hybrid | adaptive_v6:svd → adaptive_v6:hybrid | av | 1.014 | 6 |
| hybrid | adaptive_v6:svd → adaptive_v6:hybrid | prepare_av | 1.019 | 6 |
| hybrid | adaptive_v6:svd → adaptive_v6:hybrid | full | 1.860 | 6 |
| guarded | adaptive_v6:svd → adaptive_v6:guarded | av | 1.023 | 6 |
| guarded | adaptive_v6:svd → adaptive_v6:guarded | prepare_av | 1.022 | 6 |
| guarded | adaptive_v6:svd → adaptive_v6:guarded | full | 2.335 | 6 |

## 求解时间构成（诊断轮，多列，guarded）

| 后端 | 记录 | 步数 | 总时间中位数 ms | 预条件 | 最小二乘 | 更新 | AV | 真残差 | 传输与控制 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v5 | 54 | 1158 | 67.568 | 0.034 | 0.325 | 0.182 | 0.020 | 0.230 | 0.209 |
| adaptive_v6 | 54 | 1158 | 72.265 | 0.034 | 0.330 | 0.185 | 0.020 | 0.219 | 0.212 |
| cusparse | 54 | 1158 | 72.863 | 0.033 | 0.327 | 0.182 | 0.037 | 0.211 | 0.209 |
| scale_budget_v6 | 54 | 1158 | 69.605 | 0.035 | 0.330 | 0.185 | 0.020 | 0.215 | 0.214 |
| v5_fixed | 54 | 1158 | 62.989 | 0.034 | 0.328 | 0.185 | 0.020 | 0.221 | 0.213 |
| width_v6 | 54 | 1158 | 70.020 | 0.036 | 0.328 | 0.184 | 0.020 | 0.214 | 0.218 |

## 应用消融（V6 + guarded，相对两种开关都关闭）

| 配置 | 几何平均 | 最好 | 最差 | 全部收敛的单元 |
|---|---:|---:|---:|---:|
| baseline | 1.000 | 1.000 | 1.000 | 18/18 |
| device_residual | 1.052 | 1.725 | 0.901 | 18/18 |
| fused_update | 0.960 | 1.075 | 0.814 | 18/18 |
| both | 1.043 | 1.778 | 0.786 | 18/18 |

## 决策代价

| 模式 | 单元 | 在线中位数 ms | 90% 分位 ms | 门控假设 ms |
|---|---:|---:|---:|---:|
| D0 | 785 | 0.0012 | 0.0024 | 0.0048 |
| DP | 83 | 0.0539 | 0.1583 | 0.0220 |
| DT | 46 | 0.3017 | 0.6799 | 0.3148 |
| DPT | 46 | 0.3944 | 0.8197 | 0.3420 |

## 切换四类（相对列宽路径与相对规模默认分别统计）

| 策略 | 参照 | 组数 | 未扫同路 | 未扫换路 | 已扫同路 | 已扫换路 |
|---|---|---:|---:|---:|---:|---:|
| adaptive_v6 | width | 1128 | 391 | 569 | 9 | 159 |
| adaptive_v6 | scale_default | 1128 | 960 | 0 | 74 | 94 |
| v6_no_tail | width | 1128 | 412 | 590 | 0 | 126 |
| v6_no_tail | scale_default | 1128 | 1002 | 0 | 64 | 62 |
| v6_no_overlap | width | 1128 | 349 | 569 | 33 | 177 |
| v6_no_overlap | scale_default | 1128 | 918 | 0 | 107 | 103 |
| v6_no_sort | width | 1128 | 370 | 548 | 30 | 180 |
| v6_no_sort | scale_default | 1128 | 855 | 63 | 87 | 123 |
| v6_no_new | width | 1128 | 120 | 651 | 22 | 335 |
| v6_no_new | scale_default | 1128 | 533 | 238 | 30 | 327 |

## 最低检查集

| 矩阵 | k/N | 付费 | 模式 | 默认路 | 最终路 | adaptive_v6 总时间 ms | width_v6 | cuSPARSE |
|---|---|---|---|---|---|---:|---:|---:|
| block256k | 16/1 | 0 | D0 | tail_cta | tail_cta | 10.064 | 10.535 | 12.062 |
| block256k | 64/32 | 0 | D0 | sorted_vec | sorted_vec | 47.454 | 50.385 | 89.336 |
| poisson1m | 32/32 | 0 | D0 | tail_cta | tail_cta | 54.042 | 53.799 | 93.926 |
| poisson1m | 64/32 | 0 | D0 | sorted_vec | sorted_vec | 95.477 | 90.472 | 137.210 |
| fanout8192 | 32/32 | 0 | D0 | tail_cta | tail_cta | 8.953 | 8.695 | 11.964 |
| fanout8192 | 64/32 | 0 | D0 | balance | balance | 12.082 | 29.226 | 14.461 |
| web-Google-in | 128/32 | 1 | DT | sorted_vec | sorted_vec | 226.790 | 402.080 | 452.592 |
| hold5_overlap | 128/32 | 1 | DT | sorted_vec | sorted_wide | 258.896 | 201.677 | 244.868 |
| web-NotreDame | 64/32 | 0 | D0 | sorted_vec | sorted_vec | 36.084 | 39.675 | 42.604 |

## 受控 2×2 的对数交互项（N=32；散列共享÷散列不共享，再除以局部共享÷局部不共享）

| 阶段 | 路径 | k=1 | k=4 | k=16 | k=32 | k=64 | k=128 |
|---|---|---:|---:|---:|---:|---:|---:|
| fit6 | balance | -0.024 | -0.060 | -0.206 | -0.436 | -0.607 | -0.681 |
| fit6 | compact | -0.053 | -0.038 | -0.249 | -0.464 | -0.606 | -0.674 |
| fit6 | csr | -0.052 | -0.062 | -0.241 | -0.456 | -0.599 | -0.671 |
| fit6 | csr4 | -0.086 | -0.259 | -0.322 | -0.472 | -0.621 | -0.685 |
| fit6 | direct_compact | -0.047 | -0.058 | -0.275 | -0.473 | -0.601 | -0.675 |
| fit6 | direct_tile | +0.015 | -0.085 | -0.246 | -0.468 | -0.603 | -0.675 |
| fit6 | direct_vec | - | - | - | - | -0.604 | -0.681 |
| fit6 | direct_wide | - | - | - | - | -0.736 | -0.686 |
| fit6 | merge4 | -0.109 | -0.096 | -0.124 | -0.210 | -0.425 | -0.655 |
| fit6 | packed_csr | -0.011 | -0.075 | -0.223 | -0.468 | -0.607 | -0.628 |
| fit6 | packed_csr4 | -0.061 | -0.227 | -0.332 | -0.471 | -0.629 | -0.683 |
| fit6 | packed_cusparse | -0.055 | -0.026 | -0.153 | -0.292 | -0.500 | -0.591 |
| fit6 | packed_wide | - | - | - | - | -0.694 | -0.674 |
| fit6 | sorted_compact | -0.046 | -0.035 | -0.262 | -0.333 | -0.409 | -0.422 |
| fit6 | sorted_tile | -0.033 | -0.067 | -0.233 | -0.328 | -0.367 | -0.397 |
| fit6 | sorted_vec | - | - | - | - | -0.391 | -0.438 |
| fit6 | sorted_wide | - | - | - | - | -0.489 | -0.423 |
| fit6 | stripe | -0.003 | -0.018 | -0.189 | -0.295 | -0.390 | -0.429 |
| fit6 | tail_cta | -0.041 | -0.032 | -0.257 | -0.486 | -0.604 | -0.663 |
| fit6 | tile | -0.013 | -0.093 | -0.242 | -0.481 | -0.599 | -0.681 |
| fit6 | union4 | - | - | - | - | -0.327 | -0.501 |
| fit6 | warp_row | -0.030 | -0.049 | -0.223 | -0.427 | -0.579 | -0.635 |
| hold6 | adaptive_v5 | +0.059 | -0.023 | -0.134 | -0.271 | -0.225 | -0.164 |
| hold6 | adaptive_v6 | -0.040 | -0.041 | -0.112 | -0.267 | -0.158 | -0.170 |
| hold6 | balance | -0.042 | -0.018 | -0.094 | -0.267 | -0.347 | -0.390 |
| hold6 | budget_v6 | -0.017 | -0.025 | -0.116 | -0.265 | -0.340 | -0.390 |
| hold6 | compact | -0.035 | -0.043 | -0.119 | -0.275 | -0.347 | -0.377 |
| hold6 | csr | +0.000 | +0.005 | -0.098 | -0.250 | -0.313 | -0.356 |
| hold6 | csr4 | -0.021 | -0.140 | -0.193 | -0.281 | -0.354 | -0.392 |
| hold6 | cusparse | -0.053 | -0.005 | -0.082 | -0.208 | -0.291 | -0.332 |
| hold6 | cusparse2 | -0.038 | -0.028 | -0.106 | -0.209 | -0.286 | -0.330 |
| hold6 | direct_compact | -0.029 | -0.057 | -0.152 | -0.281 | -0.342 | -0.391 |
| hold6 | direct_tile | +0.009 | -0.029 | -0.127 | -0.261 | -0.357 | -0.391 |
| hold6 | direct_vec | - | - | - | - | -0.363 | -0.394 |
| hold6 | direct_wide | - | - | - | - | -0.437 | -0.415 |
| hold6 | ge_crc | -0.002 | -0.023 | -0.085 | -0.292 | -0.339 | -0.391 |
| hold6 | merge4 | -0.090 | -0.163 | -0.065 | -0.093 | -0.190 | -0.402 |
| hold6 | packed_csr | -0.032 | -0.016 | -0.101 | -0.274 | -0.315 | -0.356 |
| hold6 | packed_csr4 | -0.029 | -0.104 | -0.154 | -0.287 | -0.350 | -0.394 |
| hold6 | packed_cusparse | -0.023 | -0.003 | -0.092 | -0.219 | -0.289 | -0.328 |
| hold6 | packed_wide | - | - | - | - | -0.438 | -0.409 |
| hold6 | scale_budget_v6 | -0.048 | -0.035 | -0.115 | -0.258 | -0.149 | -0.139 |
| hold6 | scale_v6 | -0.050 | -0.018 | -0.129 | -0.274 | -0.148 | -0.146 |
| hold6 | simple_v5 | +0.017 | -0.115 | -0.165 | -0.281 | -0.350 | -0.395 |
| hold6 | sorted_compact | +0.032 | +0.026 | -0.079 | -0.125 | -0.138 | -0.144 |
| hold6 | sorted_tile | +0.024 | -0.032 | -0.077 | -0.111 | -0.116 | -0.143 |
| hold6 | sorted_vec | - | - | - | - | -0.151 | -0.146 |
| hold6 | sorted_wide | - | - | - | - | -0.232 | -0.163 |
| hold6 | split | -0.008 | -0.000 | -0.098 | -0.245 | -0.285 | -0.372 |
| hold6 | spmv | +0.012 | -0.056 | -0.111 | -0.141 | -0.141 | -0.118 |
| hold6 | stripe | +0.002 | +0.006 | -0.132 | -0.174 | -0.235 | -0.247 |
| hold6 | tail_cta | -0.038 | -0.022 | -0.148 | -0.257 | -0.341 | -0.385 |
| hold6 | tile | -0.013 | -0.028 | -0.121 | -0.266 | -0.353 | -0.385 |
| hold6 | union2 | - | - | - | - | -0.199 | -0.307 |
| hold6 | union4 | - | - | - | - | -0.155 | -0.281 |
| hold6 | v5_fixed | -0.014 | +0.004 | -0.127 | -0.294 | -0.216 | -0.171 |
| hold6 | v6_always_probe | -0.014 | -0.022 | -0.129 | -0.257 | -0.143 | -0.169 |
| hold6 | v6_no_new | -0.023 | -0.008 | -0.141 | -0.288 | -0.132 | -0.161 |
| hold6 | v6_no_overlap | -0.036 | -0.027 | -0.135 | -0.285 | -0.139 | -0.165 |
| hold6 | v6_no_sort | -0.020 | -0.019 | -0.139 | -0.289 | -0.383 | -0.384 |
| hold6 | v6_no_tail | -0.022 | -0.020 | -0.130 | -0.276 | -0.147 | -0.145 |
| hold6 | v6_repeat | -0.012 | -0.022 | -0.132 | -0.270 | -0.154 | -0.162 |
| hold6 | warp_row | -0.004 | +0.037 | -0.064 | -0.239 | -0.311 | -0.367 |
| hold6 | width_v5 | -0.026 | -0.034 | -0.089 | -0.287 | -0.344 | -0.392 |
| hold6 | width_v6 | -0.065 | -0.034 | -0.115 | -0.263 | -0.347 | -0.389 |

## 摊销（校准与建表用时 ÷ 705 个主组合的净节省）

| 项目 | 秒 | 净节省 ms | 需要的完整评估次数 |
|---|---:|---:|---:|
| calibration | 6913.8 | - | - |
| fit | 199.0 | - | - |
| nested_replay | 64.6 | - | - |
| adaptive_v6 over width_v6 | - | 1463.816 | 4859.0 |
| adaptive_v6 over cusparse | - | 6051.018 | 1175.5 |
| adaptive_v6 over scale_budget_v6 | - | -46.337 | - |

## 校准三折候选空间（每池最优 / 该池 width_v6 路径）

| 池 | 同样本 | 三折 | 相对旧池增益（同样本） | 相对旧池增益（三折） |
|---|---:|---:|---:|---:|
| old 全部 | 0.862 | 0.894 | 1.000 | 1.000 |
| old 窄列 | 0.848 | 0.880 | 1.000 | 1.000 |
| old 宽列 | 0.891 | 0.922 | 1.000 | 1.000 |
| plus_tail_cta 全部 | 0.870 | 0.905 | 1.016 | 1.016 |
| plus_tail_cta 窄列 | 0.861 | 0.897 | 1.022 | 1.023 |
| plus_tail_cta 宽列 | 0.889 | 0.920 | 1.002 | 1.001 |
| plus_merge4 全部 | 0.862 | 0.894 | 1.000 | 1.000 |
| plus_merge4 窄列 | 0.848 | 0.880 | 1.000 | 1.000 |
| plus_merge4 宽列 | 0.890 | 0.921 | 1.001 | 1.000 |
| full 全部 | 0.869 | 0.903 | 1.018 | 1.017 |
| full 窄列 | 0.861 | 0.897 | 1.023 | 1.023 |
| full 宽列 | 0.884 | 0.916 | 1.007 | 1.006 |
| without_tail_cta 全部 | 0.860 | 0.892 | 1.002 | 1.002 |
| without_tail_cta 窄列 | 0.848 | 0.880 | 1.000 | 1.000 |
| without_tail_cta 宽列 | 0.885 | 0.916 | 1.006 | 1.006 |
| without_merge4 全部 | 0.869 | 0.904 | 1.017 | 1.017 |
| without_merge4 窄列 | 0.861 | 0.897 | 1.022 | 1.023 |
| without_merge4 宽列 | 0.885 | 0.916 | 1.007 | 1.006 |
| plus_sorted_vec 全部 | 0.886 | 0.917 | 1.006 | 1.005 |
| plus_sorted_vec 宽列 | 0.886 | 0.917 | 1.006 | 1.005 |
| without_sorted_vec 全部 | 0.888 | 0.920 | 1.003 | 1.002 |
| without_sorted_vec 宽列 | 0.888 | 0.920 | 1.003 | 1.002 |
