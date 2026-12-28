# 研究方法与实验协议

第七轮以[第七轮协议](round7/protocol.md)及[执行任务书](../ROUND7_4060.md)为准，后文保留最初实验边界。

算子先校准、后测试，再接入多右端项求解器。Mac 端的既有结果见 [CPU 初步实验](../benchmarks/cpu-m4pro/README.md)。本协议固定首轮 GPU 实验设置，实际表现由各设备独立测量。

## 第 3 章　实现和基线

统一输入为实数、非转置、零基 CSR。值为 FP32，列号及行指针为 int32，稠密矩阵按行连续。canonical 会合并重复项、排序、消除显式零并检查范围。输入与工作量生成、通用规范化及编译不纳入设备算法的准备时间。测试的每次实际调用都返回新输出。

| 模块 | 作用 |
|---|---|
| spmm/native.cpp 和 cpu_backend.py | CPU 校验与独立实测，包含通用 CSR、按宽度展开的寄存器优化 CSR、分段、BSR4、SELL32 和特征提取 |
| spmm/cuda_kernels.cu 和 cuda_backend.py | CUDA 行与列映射、四列复用、最长 128 个非零元的行内分段与独立归约、4×4 BSR、32 行 SELL，以及 GPU 对照 |
| spmm/apple.py 和 apple_sparse.cpp | 系统 Accelerate SparseMultiply。用隐式转置借用 CSR 及行主序数据 |
| spmm/datasets.py 和 public_data.py | 受控输入、数据获取、结构规范化与来源 |
| spmm/policy.py | 初版、校准策略、准备成本和宽度消融、执行计划及显式失效 |
| spmm/experiment.py 和 stats.py | 预热、正确性、乱序计时、汇总与逐例比较 |
| spmm/projection.py、application.py、check_projection.py | 式（3.12）单步校正、重复投影、应用评测和独立检查 |
| verify.py、report.py、viewer.html.in | 从原始数据校验覆盖度及时间口径，生成离线报告 |

CPU 对照有 SciPy CSR、SciPy BSR4、逐列 SciPy SpMV、macOS Accelerate 及各固定核。GPU 对照有 cuSPARSE 默认和 CSR ALG2、逐列 cuSPARSE SpMV、各固定核及 ge_crc。后者独立实现 GE-SpMM 论文 Algorithm 2 的行缓存机制，未实现 CWM 或作者完整调优，不能标成官方 GE-SpMM 跑分。逐列基线含必要的列打包和输出重排。GPU 路径复用稀疏数据、描述符和工作区，未显式调用可选的 cuSPARSE SpMM preprocess。

CUDA 核逻辑离线检查直接将核体编译成主机 C++。五条路径执行 400 次数值对照，CRC 用 32 个主机线程模拟同一 warp 的同步另做 16 次。此测试不覆盖 CUDA 编译器、设备调度、cuSPARSE 或设备性能。

## 第 4 章　选择规则和缓存

1. 提取行长均值、变异系数、最长行、空行比例、带宽、列跨度与 SELL32 的存储膨胀。按等距分层采样最多 48 个四行组，统计 4×4 块内占用率。带宽和跨度仅用于记录分析。
2. 初版 v0 只按结构挑选。改进版先走低开销路径。CPU 对短任务或小矩阵跳过结构扫描，单列优先 SciPy，多列对齐宽度优先寄存器优化 CSR。GPU 单次调用使用免转换 CSR 或四列复用。未加载设备校准数据时保守使用默认路径。复用未知按一次处理。
3. 块密度至少 0.74 且列宽合适时考虑 BSR。最长行至少 256、变异系数至少 1.5 时考虑分段。规则输入的切片膨胀不超过 1.15 时考虑 SELL。GPU 候选还包含两条库 SpMM 路径。这些阈值属于原型规则。
4. 用四个合成校准族中相近结构和最近列宽的 8 次复用测量估算时间。设 $s$ 为输入与校准非零数之比，$p$ 为补零惩罚，$N$ 为预计剩余次数。估计总成本为 $\hat T_j=P_j(0.15+0.85sp)+Nt_j(0.10+0.90sp)$。$P_j$、$t_j$ 分别取准备与单次耗时中位数。常数为经验权重。预测开销比默认路径低 8% 以上才切换，内存预算不足回退 CSR。校准时间为离线成本，未对单个测试输入分摊。计时中包含实际特征扫描、调度和准备。
5. no_cost 关闭准备代价和短任务免扫描，反映两者共同作用。no_width 把策略看到的列数固定为 16，实际计算仍为真实宽度。v0 没有寄存器优化 CSR，不能据其差距单独估算调度的贡献。离线最优按同一输入的候选固定方法中位总时间取最小，仅供分析。

Operator 拥有矩阵副本，按 k 缓存计划。用 update_values 更新规范 CSR 顺序的值，用 replace 更换矩阵，二者都会清除旧计划。低层 prepare 借用不可变矩阵，若输入变化须重新建立计划。一次运行限同一设备和流，工作区不跨并发调用共享。

## 第 5 章　测试协议

测试矩阵包括 HB 系列 bcsstk17、bcsstk14、sherman3、sherman5、1138_bus，PyAMG 的 bar 与 local_dg，Cora、ca-GrQc，SciPy 的 illc1850 与 carex20，以及 upwind、coupled4、zipf 三个合成输入。校准矩阵不进入正式测试。输入尺寸从数百行至 12,544 行，最大 440,896 个非零元。小规模输入无法代表大型 GPU 饱和负载。

- 固定宽度 1、4、16、32、64，调用数 1、8、32。两份不同的稠密输入交替使用。不同方法及调用次数在每轮内随机排列。预热时每个计划对两个输入均检查，随后独立计时。误差列来源于预热校验，不声称逐次检查每一次计时输出。
- 以 FP64 SciPy CSR 为参考。相对 Frobenius 误差和逐元素最大缩放误差均须不超过 2e-5。后者采用绝对误差除以 $10^{-6}+(|A||B|)_{ij}$。非有限值判失败。
- 计时从规范主机 CSR 开始，GPU 的 B 已在设备上，准备包含 A 上传。CPU 与 GPU 均含输出分配。CUDA 先同步，再分别在准备和 N 次调用后同步，另存预热后连续 10 次的 CUDA 事件平均。有效 GFLOP/s 按 $2\,nnz\,k$ 和单次时间计算，包含调用开销。中位总时间独立计算，通常不等于两个分项中位数之和。
- 五次试验的中位数用于成对速度比，跨案例取等权几何均值。原始数据保留四分位距。每个输入的绝对大小和重复次数均不作为汇总权重。结果是特定设备与本组输入的描述统计。

## 第 6 章　图 2 的式（3.12）

给定 $AX=F$ 和 $R_0=F-AX_0$，使用试探空间 $V\in\mathbb R^{n\times q}$。先算 $W=AV$，再解 $Y=\arg\min_Y\|R_0-WY\|_F$，取 $X=X_0+VY$。满列秩时这和图中逆矩阵表达式等价，秩亏时使用数值秩判定。残差满足 $W^T R_{new}\approx0$。解误差上的校正投影为 $V(AV)^+A$，一般为斜投影。残差上的 $WW^+$ 是正交投影。一次乘法的列宽是 q，右端项数 s 可以与 q 不同。

projection_step 接收任意给定的 V 和非零初值。重复求解采用块最小残量校正，每轮用当轮的 $V=M^{-1}R$，故此处 $q=s$。V 改变才重算 AV，每轮一次，缓存稀疏执行计划。FP32 计算 AV，FP64 执行最小二乘和更新。CPU 采用 LAPACK GELSY，GPU 由 CuPy 求最小二乘。单步示例和测试允许秩亏。

零初值，最多 160 轮，每 12 轮及拟收敛、终止时在主机重算 FP64 真残差。每列相对残差至多 $10^{-5}$，零右端项改为绝对误差。GPU 运行时也包含复核所需的传输与同步。完整耗时包括建立预条件、分配、计划准备、AV、稠密步骤、更新和真残差复核，不含生成右端项和另算解误差。所有基准只换乘法后端。

| 系统 | 系数与预条件 |
|---|---|
| screened_upwind | 84×84 网格迎风差分加 2I，Jacobi |
| coupled4 | 40×40 网格，每点四个未知量，九点耦合，Jacobi |
| shifted_bcsstk17 | 原矩阵先除以各行绝对值之和，再乘 0.70 并加 I，Jacobi |
| sherman3 | 原始系数，主机 SuperLU ILU，drop_tol 为 1e-9，fill_factor 为 20 |

ILU 参数参考 Mac CPU 端试跑确定。较弱预条件下三组多列任务未收敛，部分配置残差达标但解误差仍大。最终选用较强设置，所有对照都支付相同的构造成本。Jacobi 与 ILU 各自的预计复用次数为 16、1。所有右端项按 $F=A_{64}X_*$ 生成。CPU 端完成同机校准后可用 `python3 -m spmm.pilot` 复现参数扫描，输出到 `results/cpu/solver_pilot.csv`。

## 资料与接口

- [NVIDIA cuSPARSE](https://docs.nvidia.com/cuda/cusparse/index.html) 与 [CuPy 安装说明](https://docs.cupy.dev/en/stable/install.html)
- [Huang 等，GE-SpMM，SC 2020，算法 2](https://arxiv.org/pdf/2007.03179)
- [SciPy 稀疏矩阵接口](https://docs.scipy.org/doc/scipy/reference/sparse.html)
- [SuiteSparse 矩阵库](https://sparse.tamu.edu/)、[PyAMG 示例数据](https://github.com/pyamg/pyamg/tree/main/pyamg/gallery/example_data)、[Cora](https://linqs.org/datasets/)、[ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html)。逐文件固定下载地址和原始数据哈希见 spmm/public_data.py。
