# 第七轮斜投影完整求解实验

## 1　问题与判据

在[第六轮归档](../../benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251/)中，固定 guarded 后，多右端的 AV 加速为 1.900×，完整求解为 1.029×，95% 区间为 [0.999, 1.065]。默认库正式计时中 AV 占累计时间约 3.86%。即使 AV 时间降为零，其他阶段不变时累计加速也只有约 1.040×。因此本轮同时优化最小二乘、FP64 真残差复核和稠密更新，并分别计分。

**主要应用指标**为 8 个系统 × 3 档多右端的完整求解时间比，分子为默认 cuSPARSE + host，分母为 adaptive_v7 + optimized。按系统整组重采样，区间下限超过 1 且 24 组完整通过，才报告稳定提升。另列耗时之和的比值和净节省，若与几何平均方向不一致须解释。**算子 2.0× 目标独立判定**。不把求解器的改进计入算子，也不把 AV 的加速当作完整求解加速。

同时在相同的 host、相同的 optimized 下各比较一次 cuSPARSE 与 adaptive_v7。前者可与 R6 的 18 组旧系统复测对账，后者反映优化求解器中仅切换乘法的增量。在相同后端上分别比较 host 与 optimized，衡量求解器改动的净影响。再比较 adaptive_v6 + host 和 adaptive_v7 + optimized，说明从旧系统升级的实际收益。

## 2　输入、数值语义与内存

```bash
python3 -m spmm.round7_solver
python3 -m spmm.round7_solver --check-inputs
SPMM_REQUIRE_CUDA=1 python3 -m unittest discover -s tests -p 'test_round7_solver.py' -v
```

首条只读仓库元数据。第二条按已有校验规则获取缺失的公开图缓存，重建并核对 8 个规范 CSR 的指纹。第三条在目标机验证 CUDA 数值路径。先对微型矩阵、独立开发系统做试验，正式系统不参与调参。

| 分组 | 系统 | 行数 | 非零元数 | 预条件 |
|---|---|---:|---:|---|
| 原系统 | screened_upwind | 7,056 | 34,944 | Jacobi |
| 原系统 | coupled4 | 6,400 | 222,784 | Jacobi |
| 原系统 | shifted_bcsstk17 | 10,974 | 428,650 | Jacobi |
| 原系统 | sherman3 | 5,005 | 20,033 | ILU |
| 原系统 | screened_upwind_448 | 200,704 | 1,001,728 | Jacobi |
| 原系统 | solve5_irregular | 262,144 | 3,231,772 | Jacobi |
| 新派生 | shift7_web-Stanford | 281,903 | 2,594,400 | Jacobi |
| 新派生 | shift7_roadNet-PA | 1,088,092 | 4,171,888 | Jacobi |

前六个使用 [round5.systems(False)](../../spmm/round5.py)，与原 solve_run.json 逐个核对。新增系统由已锁定的 [web-Stanford](../round6/public.csv) 和 [roadNet-PA](../../spmm/large_inputs.py) 公开图构造。去掉自环得到 B，令 D 的第 i 个对角元为 max(1, Σⱼ |Bᵢⱼ|)，构造 A = I − 0.5 D⁻¹B，再转为规范 FP32 CSR。每行非对角绝对值之和至多约 0.5，空行保留单位对角。公开图提供真实稀疏结构，系数和右端为构造值。两图过去用于算子测试，单列为新增求解压力样本。约 300 万行的额外矩阵用于算子评测，完整求解主表最大为 **1,088,092 行**。

- 按 [application.loadcase](../../spmm/application.py) 以 103 + rhs 生成 FP64 真解，F = A64 X★，其中 A64 是实际 FP32 输入提升至 FP64。所有方法共享同一主机 A 和 F，初值为零，禁止跨求解复用执行计划、Gram 缓冲或预条件。
- 方向块 V 和 W = AV 采用 FP32。拟合与更新采用 FP64。guarded 的条件数、舍入风险、逐列正交性检查保持原样，失败回退到完整高瘦矩阵 SVD，截断阈值 1e−7。不能另调容差换速度。
- Jacobi 的预计复用次数为 16，ILU 为 1，ILU 的 drop_tol 为 1e−9、fill_factor 为 20。只在求解开始选一次核，禁止用实际收敛步数反推。每 12 步、拟收敛、秩为零或到达 160 步时重新计算 FP64 真残差，并用它替换递推残差。逐列相对真残差最大值 ≤ 1e−5 才算收敛。零右端的分母取 1。
- 逐系统、逐宽度运行，避免缓存其他系统的设备数据。百万行系统 32 列的单个 FP64 稠密块约 266 MiB，需另计 X、R、F、方向块、类型转换、双精度 CSR、SVD 回退工作区和 CUDA 上下文。预检记录空闲显存、进程峰值、内存池高水位与主机 RSS。按目标机实测预留空间。若整组无法执行，逐项记 oom 或 skipped 和原因，保留小宽度原结果，禁止降低列数后覆盖原格。未覆盖项不能计为达标。

## 3　两个求解流程及四个独立消融

[projection.solve](../../spmm/projection.py) 已提供以下开关。先在 4060 上验证数值和实测开销，不预设哪个开关一定变快。

| 配置 | 真残差 | 小矩阵缓冲 | FP64 更新 |
|---|---|---|---|
| host | 主机 | 原版 | 原版 |
| optimized | 至少 196,608 行用设备，其余主机 | 复用 | 两次原位 GEMM |
| device_only | 设备 | 原版 | 原版 |
| gram_only | 主机 | 复用 | 原版 |
| inplace_only | 主机 | 原版 | 两次原位 GEMM |
| fused_only | 主机 | 原版 | 第六轮单次堆叠 GEMM，修正回传 |

1. **最小二乘。** 在一次求解内预分配连续的 2 × s × s FP64 缓冲。WᵀW 与 WᵀR 分别直接写入两个连续视图，整块传给主机，避免每步另做拼接。s=1 保留单列拟合逻辑。验证回退次数、秩与原版一致性，并记录诊断轮 ls_ms。
2. **真残差。** 仅在大系统上默认上传 A64 和 F，保留主机初始数据。设备误差非有限或距阈值不超过相对 1e−9 时退到主机复算，记录 host_fallbacks 与 fallback_ms。每个设备配置额外做不计时的镜像检查，逐次与主机 FP64 结果比较，最大绝对差除以 max(max|F|, 1e−300) 应小于 1e−9。另对每个正式返回解用主机计算最终逐列真残差，确认判停与返回值一致。若镜像不符，保留故障并停止该实现的正式计分。
3. **稠密更新。** 重用已算出的 V、W、Y，分别执行 X ← X + VY 和 R ← R − WY，cuBLAS FP64 GEMM 取 β=1，α 分别为 +1、−1。避免堆叠 [V; −W]，也避免显式生成两个矩阵乘积再加减。R 独占存储，F 不可被覆盖。测量额外的连续化开销和峰值显存。
4. **统一最终解回传。** 每次更新后使先前主机解失效。末次主机复核或设备复核回退若已取回当前 X，直接返回它。纯设备复核则在总计时结束前取回最终解一次。正常迭代无需预分配无用的主机零解，两个流程共用这项修复。主机复核配合融合更新不再重复取回 X。复现历史 R6 原始计时实现请检出 e987c62，历史归档不改写。

## 4　执行与验收

使用 [round7_solver](../../spmm/round7_solver.py) 生成交叉网格并接入 4060 端的 R7 runner。相同系统和列宽内先逐配置预热。正式与诊断分别遍历，消融只在多列执行。将 global_fixed 映射到冻结的 G7 核名，若与 tail_cta 一致则作为同路径重复性检查，不能静默复用一份计时。每条路径在 1、4、16、32 列都要合法。

| 阶段 | 配置 | 次数 |
|---|---|---:|
| formal | 8 系统 × 4 RHS × 6 后端 × 2 流程 × 9 轮 | 3,456 |
| diagnostic | 同网格 × 3 轮，增加同步分时 | 1,152 |
| ablation | 8 系统 × 3 多列 × adaptive_v7 × 4 单项改动 × 9 轮 | 864 |

六个后端为 cusparse、tail_cta、global_fixed、scale_v7、adaptive_v6 和 adaptive_v7。每轮按 trials 给出的固定乱序独立执行。四个消融分别配对同系统、同列数的 adaptive_v7 + host 正式九轮中位数，属于跨阶段诊断，另报阶段漂移，不能将消融行加入正式主表。

```python
from spmm import projection, round7_solver as s

# backend 已绑定同一批冻结调度表。A、pc 由 s.systems() 生成。
for trial, label, profile in s.trials(name, rhs, stage):
    method = frozen_fixed if label == "global_fixed" else label
    opts = s.options(profile, A.shape[0], pc, stage)
    x, rec = projection.solve(A, F, backend, method, pc, **opts)
    # 对返回解再做独立参考检查，将下面规定的字段和状态交给 runner 写入。
```

保留原 45 项投影校验与 18 项秩压力，包括重复方向、零列和阈值两侧。q=8 无宽度表时显式记录 Tile 回退。另对 optimized 做重复及近秩亏方向、单列、零右端、主机回退、最大步退出检查。各配置运行前后记录自由显存、时钟、温度与同步情况，不能将预热、镜像、主机独立验算和额外诊断混入正式时间。

- **计时边界。** 从规范主机 CSR 和 FP64 F 出发，计入预条件构造、A64 建立、分配、上传、选路和计划、每步预条件与 AV、拟合、更新、所有真残差复核和回退、最终主机解返回及同步。保持各配置相同的 AV 计时同步。额外分时仅在 diagnostic，分别报告初始化、pc_ms、av_ms、ls_ms、update_ms、verify_ms、传输、未细分部分。重叠子项须标识，禁止重复相加。
- **原始文件。** 保存 solve_run.json、solve_raw.csv、solve_diagnostics.csv、solve_ablation.csv、solve_mirror.csv、solve_failures.csv、投影与秩压力记录。原始行含 matrix、rhs、stage、trial、backend、profile、status、pc、实际 chosen、复用提示、steps、calls、rank_min、rank_last、ls_fallbacks、device_checks、host_fallbacks、fallback_ms、prepare_ms、av_ms、verify_ms、total_ms、residuals（逐列 JSON 数组）、solution_rel 和独立参考复核结果。另写主机解回传次数 solution_copies、各阶段路径、阈值、输入和冻结表 SHA-256。禁止从诊断复制正式 AV。
- **失败处理。** 只接受所有轮次均收敛且独立检查合格的配对单元。status 为 ok、oom、nonconverged、invalid、skipped 或 error。失败原因、已运行轮次和可用数值照存，不填虚构时间。方法间步数、秩或路径变化须列出，不能全归于计算速度。缺失、重复、错用诊断、非有限值、残差超标、篡改核名都要有拒绝测试。
- **计分。** 调用 s.compare(formal_rows, ('cusparse','host'), ('adaptive_v7','optimized'))，另传 metric='av_ms' 和 'prepare_av_ms' 分别报告累计 AV 及同轮准备加 AV。先在任务内取九轮中位数，再对任务等权取几何平均。95% 区间按系统重采样 20,000 次，种子 4060。另报旧 18 组、新派生 6 组、4 个大系统的 12 组及单列 8 组。只要 complete 为假，必须标出失败单元和部分覆盖，禁止将 observed 当作全量成绩。主程序另核对全部方法清单、设备、数值轨迹、消融和源数据，配对函数不代替这些检查。
