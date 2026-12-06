#!/usr/bin/env bash
# 把 /data1/MDeCUR-Surv-ldt 的远程 origin 从 MDeCUR-Surv-ldt 换成 HistoOmics-MI-Surv。
#
# 前置条件（已与用户确认的决策）：
#   - 只换远程指向，本地历史与文件全部保留
#   - 旧库 MDeCUR-Surv-ldt 不加 legacy 远程，直接丢弃旧远程配置（仓库本体不动）
#   - 新库原有 MIIB 项目（3 提交 / 9 文件）彻底丢弃，不留备份分支
#   - GitHub 仓库本体不删除，只把 main 清干净并换成当前项目内容
#
# 详见 REPO_MIGRATION_RUNBOOK_20261203.md
#
# 用法：  bash scripts/migrate_to_histoomics_repo.sh [--force]
#   --force  跳过「五折是否跑完」的前置校验（仅用于人已确认的紧急场景）
#
set -euo pipefail

REPO=/data1/MDeCUR-Surv-ldt
NEW_URL=git@github.com:LDT-von/HistoOmics-MI-Surv.git
OLD_URL=git@github.com:LDT-von/MDeCUR-Surv-ldt.git
RUNS=/data1/decur_runs/MULTICANCER_5FOLD_RUNS
EXPECT_FOLDS=25

cd "$REPO"

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31m[ABORT] %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- Step 0
log "Step 0  前置校验"
if [ "${1:-}" != "--force" ]; then
  N=$(ls -d "$RUNS"/*_fold*/summary.json 2>/dev/null | wc -l)
  echo "五折完成度: $N / $EXPECT_FOLDS"
  [ "$N" -eq "$EXPECT_FOLDS" ] || fail "五折未完成 ($N/$EXPECT_FOLDS)，中止。换库会打断正在运行的训练。"
  if pgrep -f "comparison_fold0|summarize_multicancer_miib|monitor_arm6" >/dev/null 2>&1; then
    pgrep -af "comparison_fold0|summarize_multicancer_miib|monitor_arm6"
    fail "仍有依赖本仓库源码的任务在运行，中止。"
  fi
  echo "无活跃任务，通过。"
else
  echo "!! --force：跳过前置校验"
fi

PRE_SHA=$(git rev-parse HEAD)
echo "迁移前 HEAD: $PRE_SHA"

# ---------------------------------------------------------------- Step 1
log "Step 1  提交未跟踪内容"
if [ -n "$(git status --porcelain)" ]; then
  git add -A
  git commit -m "Add arm-6 rerun report, curve plots and monitoring scripts"
else
  echo "工作树干净，无需提交。"
fi
git status --porcelain
[ -z "$(git status --porcelain)" ] || fail "仍有未提交内容，中止。"
echo "提交后 HEAD: $(git rev-parse HEAD)"

# ---------------------------------------------------------------- Step 2
log "Step 2  丢弃旧远程配置，指向新库"
git remote remove origin
git remote add origin "$NEW_URL"
git remote -v
git remote get-url origin | grep -q "HistoOmics-MI-Surv" || fail "origin 设置异常"

# ---------------------------------------------------------------- Step 3
log "Step 3  拉取新库 main（建立对象库）"
git fetch origin main
echo "origin/main = $(git log --oneline -1 origin/main)"

# ---------------------------------------------------------------- Step 4
log "Step 4  用当前项目内容覆盖新库 main（force push）"
git push --force origin main:main

# ---------------------------------------------------------------- Step 5
log "Step 5  重建 upstream 绑定"
git branch --set-upstream-to=origin/main main

# ---------------------------------------------------------------- Step 6
log "Step 6  复核"
echo "--- ls-remote origin ---"
git ls-remote origin
echo "--- 本地分支 ---"
git branch -vv
echo "--- worktree ---"
git worktree list
echo "--- status -sb ---"
git status -sb
echo "--- 结果目录计数 ---"
ls -d "$RUNS"/*_fold*/summary.json 2>/dev/null | wc -l

cat <<EOF

============================================================
换库完成。

  本地 HEAD        : $(git rev-parse HEAD)
  远端 main        : $(git ls-remote origin refs/heads/main | cut -f1)
  迁移前 HEAD      : $PRE_SHA
  旧库 URL（仅记录）: $OLD_URL

  回滚远端 main（还原 MIIB 3 提交）:
    git push --force origin b9c2ed798f6c11f5c0039a75f5b9abdf73c8512d:main
============================================================
EOF
