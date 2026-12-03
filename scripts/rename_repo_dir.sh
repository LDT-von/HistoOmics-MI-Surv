#!/usr/bin/env bash
# 把仓库目录从 /data1/MDeCUR-Surv-ldt 改名为 /data1/HistoOmics-MI-Surv-1，
# 并修复所有依赖旧绝对路径的位置。
#
# 前置条件：多癌种五折任务已跑完（25/25 summary.json）且无进程在读本仓库。
# 详见 REPO_MIGRATION_RUNBOOK_20261203.md。
#
# 用法： bash scripts/rename_repo_dir.sh [--force]
set -euo pipefail

OLD=/data1/MDeCUR-Surv-ldt
NEW=/data1/HistoOmics-MI-Surv-1
RUNS=/data1/decur_runs/MULTICANCER_5FOLD_RUNS
EXPECT_FOLDS=25

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31m[ABORT] %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- Step 0
log "Step 0  前置校验"
if [ "${1:-}" != "--force" ]; then
  N=$(ls -d "$RUNS"/*_fold*/summary.json 2>/dev/null | wc -l)
  echo "五折完成度: $N / $EXPECT_FOLDS"
  [ "$N" -eq "$EXPECT_FOLDS" ] || fail "五折未完成 ($N/$EXPECT_FOLDS)，中止。"

  BUSY=$(pgrep -af "train_pathway_parity|comparison_fold0|run_multicancer_fivefold|monitor_arm6|summarize_multicancer|legacy_miib_repro" 2>/dev/null || true)
  if [ -n "$BUSY" ]; then
    echo "$BUSY"
    fail "仍有进程在运行，中止。"
  fi
  echo "无活跃任务，通过。"
fi

[ -d "$OLD" ] || fail "源目录不存在: $OLD"
[ ! -e "$NEW" ] || fail "目标已存在: $NEW"

# ---------------------------------------------------------------- Step 1
log "Step 1  记录改名前的 worktree 清单"
WORKTREES=$(git -C "$OLD" worktree list --porcelain | grep '^worktree ' | sed 's/^worktree //')
echo "$WORKTREES"
git -C "$OLD" worktree list

# ---------------------------------------------------------------- Step 2
log "Step 2  执行改名"
mv "$OLD" "$NEW"
[ -d "$NEW" ] || fail "改名失败"
echo "已改名: $OLD -> $NEW"

# ---------------------------------------------------------------- Step 3
log "Step 3  修复关联 worktree 的 gitdir 指针"
# 本仓库是主 worktree，其余 worktree 的 .git 文件指向本仓库的 .git/worktrees/<name>。
# 改名后这些绝对路径失效，需要重写。
FIXED=0
for wt in $WORKTREES; do
  case "$wt" in
    "$OLD"|"$NEW") continue ;;   # 主 worktree 本身
  esac
  [ -f "$wt/.git" ] || continue
  if grep -q "$OLD" "$wt/.git"; then
    sed -i "s#$OLD#$NEW#g" "$wt/.git"
    echo "  修复: $wt/.git"
    FIXED=$((FIXED + 1))
  fi
done
echo "共修复 $FIXED 个 worktree 指针"

# ---------------------------------------------------------------- Step 4
log "Step 4  修复仓库内部的绝对路径引用"
cd "$NEW"
# 只改脚本/配置里的路径字面量；文档里的历史路径保留（那是事实记录）。
if grep -rl "$OLD" scripts/ search_harness/ 2>/dev/null | grep -v __pycache__ | grep -vE '\.pyc$'; then
  grep -rl "$OLD" scripts/ search_harness/ 2>/dev/null | grep -v __pycache__ | while read -r f; do
    sed -i "s#$OLD#$NEW#g" "$f"
    echo "  修复: $f"
  done
fi

# ---------------------------------------------------------------- Step 5
log "Step 5  复核"
cd "$NEW"
echo "--- git 状态 ---"
git status -sb | head -5
echo "--- git 能否正常工作 ---"
git log --oneline -1
git worktree list
echo "--- worktree 各自 git 是否可用 ---"
for wt in $WORKTREES; do
  printf '  %-40s ' "$wt"
  (cd "$wt" && git log --oneline -1 2>&1 | head -1) || echo "FAIL"
done
echo "--- 旧目录是否残留 ---"
ls -d "$OLD" 2>&1 || echo "  旧目录已不存在 ✓"
echo "--- 残留旧路径引用（应只剩文档） ---"
grep -rn "$OLD" --include="*.py" --include="*.sh" . 2>/dev/null | grep -v __pycache__ | head -10 || echo "  无 ✓"

cat <<EOF

============================================================
目录改名完成。

  旧路径: $OLD
  新路径: $NEW

  注意：Cursor IDE 的工作区根目录、已打开终端的 cwd 仍指向旧路径，
  需要重新打开工作区或 cd 到新路径。
============================================================
EOF
