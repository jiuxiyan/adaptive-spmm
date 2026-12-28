# 3080 工作区、依赖、续跑与交付

[任务书](../../../ROUND1_3080.md) · [环境脚本](../../../scripts/rtx3080_env.sh) · [预检和 pilot](../../../scripts/rtx3080_r1.py) · [作业脚本](../../../scripts/rtx3080_job.sh)

## 1　先取得正确版本

在 WSL2 Ubuntu 的 Bash 中独占一个新目录。调查时尚无项目工作区，GitHub 和 Raw 不通，PyPI 和两个 SuiteSparse 源可达。先复测。只使用本机已有的合规联网方式，禁止关闭 TLS 验证。不可达时直接走离线方案。授权推送与网络读取分别检查，缺推送认证时继续本地工作。

```bash
url=https://github.com/jiuxiyan/adaptive-spmm.git
GIT_TERMINAL_PROMPT=0 timeout 35s git ls-remote --exit-code "$url" refs/heads/rtx3080
# 仅在可达且目标目录尚不存在时运行
mkdir -p "$HOME/projects"
git clone --single-branch --branch rtx3080 "$url" "$HOME/projects/adaptive-spmm-3080"
cd "$HOME/projects/adaptive-spmm-3080"
git config --local push.default nothing
```

**离线入口。** 交接用的 `RTX3080_R1_Offline.zip` 是稀疏 Git 传输包，包含本次提交的 Git 对象、必要历史元数据和 18 份已校验输入。先核对包内 `REVISION` 与交接提交。用 WSL 的 `python3 -m zipfile -e "$ZIP" "$DEST"` 解压到空目录，在 `"$DEST/RTX3080_R1_Offline"` 内执行下列命令。恢复工具对已存在的目标目录直接退出。已有干净在线克隆时无需恢复第二份，从解压目录将 inputs 下缺失的文件逐项复制到在线工作区的 `data/public/`，先建目录并保留已有文件，随后用 cache 逐项复核。

```bash
bash restore.sh "$HOME/projects/adaptive-spmm-3080"
cd "$HOME/projects/adaptive-spmm-3080"
```

离线工作区只保留本轮所需内容，标记了浅历史与稀疏检出。不要对省略的历史归档运行全量校验。首次运行前确认 `git rev-parse HEAD` 为交接 SHA，记录为 `BASE`。后续若为同一工作区续跑，不切换分支、不重置，将本地进度与检查点核对。已有本地提交不得被新克隆覆盖。

```bash
test "$(git branch --show-current)" = rtx3080
git status --short --branch
git rev-parse HEAD
mkdir -p results/rtx3080
# 仅在首次接收任务时保存，不用后续提交覆盖
test -e results/rtx3080/base || git rev-parse HEAD > results/rtx3080/base
```

## 2　WSL2 专用依赖

Ubuntu 24.04、Python 3.12、C++17、WSL 提供的 GPU 驱动。工作区与热数据放 ext4。可用主存按 WSL 的约 31 GiB 及实时 MemAvailable，磁盘按 ext4 与承载盘可用量较小者。原始压缩文件可单独放大容量盘，复制到 ext4 校验。勿在计时中跨文件系统读取。保留原 Windows 环境、驱动、功耗与显示设置。

```bash
nvidia-smi
free -h
df -h . /mnt/c
/usr/bin/python3 -V
c++ --version
bash scripts/rtx3080_env.sh reference
source .venv-3080/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import cupy as cp; cp.show_config()'
python scripts/rtx3080_r1.py plan > results/rtx3080/plan.json
python scripts/rtx3080_r1.py dev > results/rtx3080/dev.json
python scripts/rtx3080_r1.py preflight > results/rtx3080/preflight.json
```

逐项检查退出码。`reference` 尝试 4060 R6 记录中的 Python 包版本，优先减少软件差异。缺少对应 wheel、依赖冲突时保留报错，用 `bash scripts/rtx3080_env.sh compatible` 切换到满足仓库约束的 NumPy、SciPy 和 CuPy 14 CUDA 12.x 组合。连通失败后先检查 PyPI 及文件域名。脚本在独立 venv 中补 pip，不要求 sudo。保留运行前后的精确版本，报告 runtime、驱动、NVRTC、cuSPARSE、CuPy 和 C++ 编译器的差异。求解另验证 cuBLAS、cuSOLVER 和实际 FP64 路径。

- [CuPy wheel 安装](https://docs.cupy.dev/en/stable/install.html)使用 `[ctk]` 组件。只装一种 CuPy。若某个库找不到，检查当前解释器和该 wheel 实装的 NVIDIA 组件及 .so 路径，只在当前项目进程增加对应的库路径或补齐同一 CUDA 大版本的组件。不要改系统库链接。参照 [WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 保留宿主驱动。无需为跑预实验强装系统 Toolkit。
- `preflight` 验证干净的 rtx3080 分支、实际 CC/SM/容量、旧核 NVRTC 编译、cuSPARSE 动态加载、原生特征库编译，及两份 B 在 4/128 列上经库、Compact、tail_cta 共 12 次计算的误差。失败不能以 PyTorch 可见、CPU 通过或 Windows DLL 可用替代。仅此项通过还不能证明四条新核正确。
- 多卡只暴露目标设备。对型号或 SM 数不符的机器停止 GPU 作业，并报告实物差异。不得通过删除校验绕过。计时前重新读取功耗、占用与空闲显存。

## 3　完整数据链

`python scripts/rtx3080_r1.py cache` 只核对原始文件和两个可由 SciPy 提供的夹具，退出 2 表示仍有缺失或不匹配。离线包按原摘要提供全部 16 个 Raw 来源和 2 个 public6 压缩包。尚需 4 个 SNAP 包及 2 个 SuiteSparse 包。按下列入口分别取数和核验，缓存留在 `data/public/`。按源逐项排错，下载失败不阻塞其他来源、合成开发和校准。

```bash
python -m spmm.public_data
python -m spmm.holdout
python -m spmm.holdout3
python -m spmm.large_inputs
python -m spmm.round6_public
python -m spmm.round7_inputs --fetch
python -m spmm.round7_inputs --verify
python scripts/rtx3080_r1.py cache > results/rtx3080/cache.json
python -m spmm.round6_inputs --check
python -m spmm.round7_synthetic
python -m spmm.round7_solver --check-inputs
```

- 4 个待取 SNAP 依次为 amazon0312、web-NotreDame、web-Google-in、roadNet-PA。后者还影响最大求解系统。两份大矩阵位于 `data/public/round7/`。若某站不可达，可从相同锁定版本的其他已授权缓存只读复制原始字节。两次延迟重试后记录未取到的名字、摘要与失败阶段，继续独立任务。不可重建输入锁、改变换行、截取矩阵或改用同名近似数据。
- 24 份原文件通过只表示来源合格。正式用 `round7_design.identities()` 逐项复核 103 个 CSR。未冻结前，评估输入只做来源、内容、资源和维度核对。预实验、阈值拟合、Profiler 与调度开发均不用这些矩阵。校准输入全为合成，网络故障不应阻断核开发或完整校准。
- 每个大矩阵依次载入，卸掉当前矩阵后再开下一个。读取磁盘、生成矩阵、编译、参考验证均在算子计时外。

## 4　长作业和断点

单条命令时限约 10 分钟。每次从项目根目录以 tmux 启动一项，保持一个 WSL 客户端在线，确认会话仍在。先查 `tmux ls` 和当前日志，已有活跃任务时接管巡检，不重复启动。以下命令分阶段执行，上一个作业核验成功后才发下一条。

```bash
tmux new-session -d -s a3080_test -c "$PWD" 'bash scripts/rtx3080_job.sh test env SPMM_REQUIRE_CUDA=1 python -m unittest discover -s tests -v'
# 全部强制 GPU 测试完成后，再执行
tmux new-session -d -s a3080_pilot -c "$PWD" 'bash scripts/rtx3080_job.sh pilot python scripts/rtx3080_r1.py pilot'
# 以下依赖后续实现的正式入口
tmux new-session -d -s a3080_full -c "$PWD" 'bash scripts/rtx3080_job.sh full python execute_3080_r1.py'
```

每 2–5 分钟查看最近作业的 `results/rtx3080/jobs/<时间-进程-标签>/{head,start,console.log,gpu.csv,monitor.log,end,exit}`、进程、磁盘和进度。监控按 5 秒采样。检查 GPU 采样是否持续，监控不支持的字段分开补测或记为缺失。脚本用 flock 防止本工作区重复计时。tmux 已退出却无 exit 文件时检查实际进程并按中断处理。退出码 0 后仍读阶段验收结果。不要在任务刚转入后台时结束工作。

正式入口须实现 `--resume RUN_ID`。检查点由执行版本、依赖版本、GPU、输入锁、运行参数、阶段、方法表和已完成分片摘要组成。校准与算子按“矩阵 × k 的整组混排”落盘，先写临时分片，完成键集合及摘要校验后原子改名。恢复时只读已完成分片，保留半写入文件并重做该分片，按阶段初始种子和顺序恢复 RNG。求解按单轮混排恢复。合并严格查重、查缺。冻结后不能重新选表。模型或执行代码有变更时另开 RUN_ID，原运行保留。正式计时期间不要 pull、切分支、提交或并跑其他探针任务。

## 5　归档和回传

实现与测试、兼容性修改、公开结果分别提交。只暂存明确路径，检查 `git diff --cached --stat` 和实际内容。结果归档位于 `benchmarks/rtx3080/RTX3080_R1_<UTC>-<pid>/`。校验器须可从导出副本独立重建。大表按矩阵或阶段分片并提供索引。只含可公开的代码、测试、协议、数值表、去标识环境版本与报告。排除绝对路径、用户标识、设备唯一标识、机名、凭据、私人机器报告、日志、缓存、完整本地运行目录和离线包。每次推送前检查分支、远端项目以及对 `BASE` 的完整变更，不得触及 4060 归档和控制文件。

```bash
BASE=$(cat results/rtx3080/base)
git branch --show-current
git diff --name-status "$BASE" HEAD
git diff --check "$BASE" HEAD
git status --porcelain
# 在线且有现成写权限才运行，确认远端仍为本次起点或本地 HEAD 的祖先
git ls-remote --exit-code origin refs/heads/rtx3080
git push origin HEAD:refs/heads/rtx3080
git ls-remote --exit-code origin refs/heads/rtx3080
```

推送被拒、认证缺失、远端有他人新提交或网络不通时，不强推也不影响本地继续。保存 `git format-patch --binary --stdout "$BASE"..HEAD > results/rtx3080/return.mbox`，只对本轮自己线性提交的内容生成。另存起点和末端 SHA、差异路径、归档摘要与报告。先检查补丁邮件头及内容是否可公开。离线包工作区回传时若 Git 请求补取历史对象，可在联网机器对应分支起点用 `git am` 应用已核验补丁。保留原被测 SHA 与转交后提交的映射。绝不声称未验证的推送已完成。
