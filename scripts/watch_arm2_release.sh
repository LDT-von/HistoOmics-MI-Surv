#!/usr/bin/env bash
# 只读观察：对方（Arm2 会话）占用的资源是否释放。
#
# 本脚本不启动任何训练，只把状态写进日志，供人工决定何时重启本项目的队列。
# 触发条件是"对方的训练进程消失"，而不是"目录变化"，避免在对方折与折之间抢跑。
set -uo pipefail

LOG=/data1/decur_runs/ARM2_WAIT_WATCHDOG.log
OTHER_RE='comparison_fold0|run_multicancer_fivefold_arm2|MULTICANCER_ARM2_RU_AUX'
MINE_RE='MULTICANCER_5FOLD_RUNS|run_multicancer_fivefold_queue|run_multicancer_fivefold_miib|monitor_arm6'

note() { printf '[%s] %s\n' "$(date -Is)" "$*" >> "$LOG"; }

note "watchdog started (read-only, launches nothing)"

while true; do
  other=$(pgrep -af "$OTHER_RE" 2>/dev/null | grep -v watchdog | grep -v "$OTHER_RE" || true)
  # 只统计真正的训练进程（python），忽略 shell 包装
  other_py=$(pgrep -af "comparison_fold0.py" 2>/dev/null || true)
  mine=$(pgrep -af "$MINE_RE" 2>/dev/null | grep -v watchdog || true)
  load=$(cut -d' ' -f1 /proc/loadavg)
  gpu=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ' ')

  if [[ -z "$other_py" ]]; then
    note "OTHER-IDLE: no comparison_fold0.py running; load=$load; gpu=[$gpu]"
  else
    note "OTHER-BUSY: load=$load; gpu=[$gpu]"
  fi
  if [[ -n "$mine" ]]; then
    note "WARN: this project's processes are running: $mine"
  fi

  sleep 120
done
