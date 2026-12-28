# 双机 Git 同步

[jiuxiyan/adaptive-spmm](https://github.com/jiuxiyan/adaptive-spmm) 是两台机器的共同远端。Mac 负责主线代码和结果复核，GPU 机器负责 CUDA 兼容性及实验。两端都保留各自的本地环境和缓存。

| 机器 | 默认分支 | 提交内容 |
|---|---|---|
| Mac | `main` | 方法设计、代码、测试、实验协议和已复核结果 |
| RTX 4060 | `rtx4060` | 必要的兼容性修复、逐轮实验记录及分析 |

## 首次连接

Mac 已有绑定 origin 的 Git 工作区时直接在那个目录操作。新电脑任选对应的一条命令，在目标目录的上一级执行。

```bash
# 4060 电脑
git clone --branch rtx4060 https://github.com/jiuxiyan/adaptive-spmm.git

# 仅在另一台开发机还没有工作区时使用
git clone --branch main https://github.com/jiuxiyan/adaptive-spmm.git
```

公开仓库可匿名拉取。提交前检查 `git remote -v`、`git branch -vv` 和 `git config user.email`。如需保护个人邮箱，在仓库内将 Git 作者邮箱设为本人 GitHub 设置中显示的 noreply 地址。推送使用有写权限的账号。在已有 GitHub CLI 的机器可运行 `gh auth login` 和 `gh auth setup-git`，也可沿用已配置的 SSH。不要将令牌写入远端 URL 或提交凭据。

## 一轮实验

**Mac 发布开发版本。** 在 main 上执行 `git pull --ff-only origin main`，完成开发和单测后逐项暂存、检查并提交，然后 `git push origin main`。避免用整个磁盘目录覆盖已有克隆。

**4060 同步代码并执行。** 从干净工作区开始。下列命令会先接收 GPU 分支已有的提交，再检查主线。可快进时，它会把最新主线带到实验分支。

```bash
git status --short --branch
git switch rtx4060
git fetch origin
git merge --ff-only origin/rtx4060
git merge --ff-only origin/main
git rev-parse HEAD
```

第七轮按[任务书](../ROUND7_4060.md)先预实验，再开发、提交实现和测试，从干净版本正式运行。兼容性修复单独提交。实现和正式结果分开提交，只回传经检查的代码和本次公开记录。记录中 `provenance.json` 的 git_head 是执行实验时的版本，存放结果的提交会更晚。

**Mac 复核 GPU 结果。** 先接收远端引用，检查变更和数据，再合入主线。

```bash
git switch main
git fetch origin
git merge --ff-only origin/main
git log --oneline main..origin/rtx4060
git diff --stat main...origin/rtx4060
git diff main...origin/rtx4060 -- spmm/ tests/ scripts/ run.py execute_4060.py execute_round2.py execute_round3.py execute_round4.py execute_round5.py execute_round6.py execute_round7.py docs/round7 ROUND7_4060.md
git ls-tree --name-only origin/rtx4060:benchmarks/rtx4060
```

可以先在独立工作区核验，不打断当前开发。下面的目录名应尚未被占用，RUN_ID 取自 GPU 端本轮记录。

```bash
RUN_ID='替换为实际的RTX4060_目录名'
git worktree add --detach ../spmm-review origin/rtx4060
# 第七轮校验器由 4060 端交付，复现第六轮使用 round6_verify。
(cd ../spmm-review && python3 -m spmm.round7_verify "benchmarks/rtx4060/$RUN_ID")
cat "../spmm-review/benchmarks/rtx4060/$RUN_ID/summary.md"
git worktree remove ../spmm-review
```

确认数据和代码后，若 main 能快进，则执行以下两条命令。也可以从 rtx4060 向 main 发起 Pull Request，保留共同历史。

```bash
git merge --ff-only origin/rtx4060
git push origin main
```

## 遇到分叉

若两边在同一时期各自提交，快进会失败。先执行 `git fetch origin` 和 `git log --oneline --graph --all -20`。在工作区干净且已复核差异时，将 rtx4060 经普通合并提交合到 main，处理冲突、重跑测试后再推送。推荐合并提交，避免长期分支因反复 squash 产生不同历史。下一轮 GPU 端再快进到已合并的 main。不要强制推送或用 reset 清除另一台机器的工作。

Git 仅在执行 fetch、pull、push 或合并时同步。断网时可以本地提交，恢复网络后先拉取再推送。下载失败也可以从旧交接包只拷贝数据缓存。每轮用新运行编号保存结果，不修改已归档的实验。
