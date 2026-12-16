# 给 5090 服务器端 AI 的执行指令

请在 Linux RTX 5090 服务器上实际执行 HistoOmics-MI-Surv 的 BLCA DSS 八组实验。授权范围是拉取指定版本、校验、预检、串行训练 16 个任务、监控、验收和汇报。预检通过后直接启动，持续跟进到结束。只使用原 train 和 val，禁止外测、改划分、改超参数、覆盖旧结果、上传数据或推送代码。不要切换现有仓库分支或结束其他人的进程。

## 1. 拉取并预检

在同一个 Bash 会话执行下列命令。先看 GPU、磁盘和现有队列，若已有本实验在运行，转为监控，禁止重复启动。若资源被占用则等待。保留 WORK 路径用于恢复。分支后续包含说明文档，训练必须取下方指定提交的原始包。

~~~bash
set -euo pipefail
umask 077
PY=/data1/venv_cu128/bin/python
NAME=BLCA_Fold13_SynergyAblation8_B16_E50_ValEvery1
PIN=b6e4b7b5dbbd642354da76e956b51a0ee72825d8
SHA=c78f2269533fedd8f2cd8ff6c45bcd1fa6b63554252b367002ee86e0209639a8
BRANCH=experiment/v1-synergy-transfer
BASE=/data1/decur_runs
OUT="$BASE/$NAME"
nvidia-smi
df -h /data1
test -x "$PY" && test -d "$BASE" && test -w "$BASE" || exit 1
mkdir -p "$BASE/${NAME}_logs"
WORK=$(mktemp -d "$BASE/${NAME}_logs/run.XXXXXXXX")
echo "$WORK"
APP="$WORK/$NAME.pyz"
git init --bare -q "$WORK/src.git"
git -C "$WORK/src.git" fetch --no-tags https://github.com/LDT-von/HistoOmics-MI-Surv.git "refs/heads/$BRANCH"
git -C "$WORK/src.git" merge-base --is-ancestor "$PIN" FETCH_HEAD
git -C "$WORK/src.git" show "$PIN:$NAME.pyz" > "$APP"
printf '%s  %s\n' "$SHA" "$APP" | sha256sum -c -
export CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg
"$PY" -I -B - <<'PY'
import sys, torch, scipy, numpy, threadpoolctl, matplotlib
print(sys.version, torch.__version__, torch.version.cuda, matplotlib.__version__)
assert torch.cuda.is_available()
p = torch.cuda.get_device_properties(0)
free = torch.cuda.mem_get_info(0)[0] / 2**30
print(p.name, free, "GiB free")
assert "5090" in p.name and p.total_memory > 30*2**30
assert torch.cuda.is_bf16_supported() and free >= 25
PY
"$PY" -I -B -u "$APP" --preflight 2>&1 | tee "$WORK/preflight.log"
grep -Fq 'Preflight OK. No GPU updates.' "$WORK/preflight.log"
~~~

确认输出路径等于 OUT，SHA 与 PIN 对应，GPU 0 是目标 5090。若目标卡物理编号不同，仅调整 CUDA_VISIBLE_DEVICES 并重做检查。预检可能核对原五折训练与验证清单，实际只训练 fold 1、3。若数据、版本、依赖、显存或磁盘不满足条件，保留日志，报告具体阻塞。不得绕过校验或修改共享环境。若只缺绘图库，可使用已有兼容的独立绘图环境离线生成图，先确认训练依赖和预检通过。

## 2. 启动一次完整队列

确认没有同名任务或冲突作业。程序使用共享锁 .blca234.lock，禁止删除锁。以下命令仅在预检成功后运行一次。

~~~bash
printf '%s  %s\n' "$SHA" "$APP" | sha256sum -c -
nohup bash -c '
  "$1" -I -B -u "$2" --run
  rc=$?
  printf "%s\n" "$rc" > "$3/exit.code"
  exit "$rc"
' _ "$PY" "$APP" "$WORK" > "$WORK/train.log" 2>&1 < /dev/null &
echo $! > "$WORK/launcher.pid"
echo "$WORK"
tail -n 5 "$WORK/train.log"
~~~

记录启动 PID、日志和输出目录。确认日志出现 Starting fresh 或 Verified，再向用户报告启动状态。定期检查进程、GPU、日志、磁盘和 exit.code，每完成一组两折就汇报进度、耗时和剩余时间估计。禁止只启动后就宣称完成。

- 固定顺序 E4、E2、E1、E3、E5、E6、E7、E8，每组先 fold 1 后 fold 3。每折 50 轮、seed 13、batch 16、UNI 4096、原双视图增强。保留无标签预训练和新分支输入梯度隔离。
- E1 为 MIIB + Transfer。E2 完全删除旧协同网络和 diversity、synergy_alignment、synergy_entropy，保留病理、RNA、融合的对齐与熵项，加入完整 Transfer。E3 在 E1 上加 Geometry。E4 在 E3 上加 0.25 Offdiag。
- E5–E8 以 E4 为基础，依次使用 Product Only（保留 D−V）、Individual HSIC、Joint Augmentation HSIC、Scale-Matched HSIC。必须通过 E4–E8 同折所有轮次主干哈希一致性检查。
- 每个第一阶段快照都冻结后重新拟合 Four 头，仅在训练折内部选参，记录验证 C-index 和 NLL。E4 额外用同一快照的旧协同读出生成 Baseline。曲线横轴是预训练轮次。不要混用历史五折 E100 分数。

遇到中断，保留临时目录、日志、已完成结果和报错。确认旧进程已退出、故障已解决后，用新 WORK 按相同 PIN、SHA、OUT 重新预检并启动。程序复核并跳过完整任务，未完成的单折从头开始。校验失败、主干不一致或数值异常时停下报告，不得删改结果强行继续。

## 3. 验收并回报

等待 exit.code 出现并确认为 0，再执行以下只读复核及汇总导出。若缺少 Matplotlib，使用独立绘图环境运行同一 PIN 的 scripts/synergy8_reports.py，两个参数依次为 "$OUT/summary/summary.json" 和 "$OUT/figures"。图未齐时如实报告。

~~~bash
test "$(cat "$WORK/exit.code")" = 0
"$PY" -I -B -u "$APP" --report 2>&1 | tee "$WORK/report.log"
"$PY" -I -B - "$OUT" "$SHA" <<'PY'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
for i in range(1, 9):
    for f in (1, 3):
        assert (root/f"E{i}"/f"fold{f}"/"report.json").is_file()
s = root/"summary"
d = json.loads((s/"summary.json").read_text())
assert d["complete"] is True and d["bundle"] == sys.argv[2]
for key, n in dict(epochs=450, diagnostics=400, deltas=450, summary=36).items():
    with (s/(key+".csv")).open(newline="") as fp:
        assert len(list(csv.DictReader(fp))) == len(d[key]) == n, key
def stems(ext):
    return {p.stem for p in (root/"figures").glob("*."+ext) if p.stat().st_size}
assert len(stems("png")) == 14 and stems("png") == stems("pdf")
print("Verified 16 jobs, 900 validation scores and 14 figure pairs")
PY
~~~

最后用中文报告提交号、包 SHA、GPU、完成数、异常、总耗时和结果路径。给出 E1–E8 与 Baseline 的 fold 1、fold 3 和两折均值表。优先列第 50 轮 C-index 和同轮 NLL，另列末 10 轮均值、每 5 轮选峰和逐轮选峰。展示两折均值走势图和逐折差值，解释 E2 对 E1、E4 对 Baseline、E4 对 E5–E8 的结果，明确每折是否同向。区分逐折选峰后平均与均值曲线峰值。仅对两折验证做探索性结论。仅展示汇总数据和图，不披露患者标识、逐患者预测或权重。
