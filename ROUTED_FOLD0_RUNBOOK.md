# BLCA fold0 四条 routed 臂与独立 MIIB 开发验证

> 历史归档。当前版本已移除本文对应的模型及运行入口。当前主方法及复现入口见 [README](README.md)。

## 五臂逐轮验证曲线

在服务器仓库根目录运行以下命令。脚本从上一次正式四臂 plan 读取输入路径，核对患者、标签、
分箱及文件哈希，创建本次的 plan 和共享 stage-0，然后在 `cuda:0` 上依次训练四条 routed 臂
和独立的 `miib_full_query`。

```bash
bash scripts/run_routed_five_arm_curves.sh
```

默认读取 `/data1/decur_runs/ROUTED_MATCHED_FOUR_ARM_FOLD0_20261130_1125/plan.json`。
若其位置已调整，可将新路径作为脚本的第一个参数。输出写入新建的
`/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_*`。在其中打开 `summary_curves.png`
看五臂逐轮验证 Harrell C 和 NLL，`summary_curves.csv` 包含五臂 × 30 轮的数据。
横轴为生存训练轮次。四条 routed 臂从 stage-0 后的第一轮续训开始计数。
独立 MIIB 从随机权重预训练 30 轮，冻结融合编码器后，从生存线性探针的第一轮开始计数。
`summary.json` 的主比较取预先规定的第 30 轮。每臂最高 C 和最低 NLL 的轮次另列，
各自附该轮的另一项指标，平局取最早一轮。每臂目录的 `checkpoint_best_c.pt`、
`checkpoint_min_nll.pt` 和 `checkpoint_last.pt` 分别保存对应权重。
验证集峰值用于描述这 77 名开发验证患者上的训练过程。

## 仅做五臂末轮比较

从仓库根目录运行。以下命令使用服务器现有的 CUDA 12.8 虚拟环境与 V2 输入。
`DATA` 存放 manifest 和生存标签，`REF` 指向原始 30 轮 DSS aux-off 回执目录。
如果服务器的目录布局有变，以已完成四臂 plan 的 `manifest`、`survival_reference`、
`reference_run` 三个绝对路径为准。每次运行使用新的 `OUT`。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
DATA=/data1/decur_runs/PARITY_DCT_FOLD0
REF="$DATA/run_fold0_30ep"
for input in "$DATA/manifest.csv" "$DATA/survival_reference.csv" "$REF/report.json" "$REF/checkpoint.pt"; do
  [[ -r "$input" ]] || { echo "Missing input: $input" >&2; exit 1; }
done
OUT=/data1/decur_runs/ROUTED_MATCHED_FIVE_ARM_FOLD0_$(date +%Y%m%d_%H%M%S)
mkdir "$OUT"

"$PY" comparison_fold0.py plan \
  --manifest "$DATA/manifest.csv" \
  --survival-reference "$DATA/survival_reference.csv" \
  --reference-run "$REF" --out "$OUT/plan.json"
PLAN_SHA=$(sha256sum "$OUT/plan.json" | cut -d ' ' -f 1)
common=(--plan "$OUT/plan.json" --plan-sha256 "$PLAN_SHA" --device cuda:0)

"$PY" comparison_fold0.py run "${common[@]}" --model routed_stage0 \
  --out "$OUT/stage0" | tee "$OUT/stage0.log"
STAGE0="$OUT/stage0/checkpoint.pt"
STAGE0_SHA=$(sha256sum "$STAGE0" | cut -d ' ' -f 1)

for arm in routed_ru_nll routed_ru_aux routed_s_nll routed_s_miib; do
  "$PY" comparison_fold0.py run "${common[@]}" --model "$arm" \
    --stage0 "$STAGE0" --stage0-sha256 "$STAGE0_SHA" \
    --out "$OUT/$arm" | tee "$OUT/$arm.log"
done

"$PY" comparison_fold0.py run "${common[@]}" --model miib_full_query \
  --out "$OUT/miib_full_query" | tee "$OUT/miib_full_query.log"

"$PY" comparison_fold0.py summary \
  --runs "$OUT/routed_ru_nll" "$OUT/routed_ru_aux" "$OUT/routed_s_nll" "$OUT/routed_s_miib" \
         "$OUT/miib_full_query" \
  --out "$OUT/summary.json"
```

五臂正式运行须用本版源码重新生成 plan 和共享 stage-0，历史三臂与四臂结果单独存档。
若先做 smoke，在单独的输出目录为 stage-0 和五个臂的 `run` 都加 `--smoke`。
新 plan 的汇总要求五个完整正式臂，并核验共同的 plan、患者批次、patch 行及调度哈希。
四条 routed 臂额外核验共享 stage-0 的 SHA256，独立 MIIB 直接从随机权重开始。
单臂失败后可换一个新输出路径重跑。

- Stage-0 在训练折预留 8 名 RNA 供体。R/U 用 NLL 加 8 个辅助项训练 5 轮，
  冻结后拟合 5 轮 teacher，保存一个含两套权重及共享学生初始权重的文件。
  R/U 第 5 轮的验证分数单独保存，供记录起点。
- 四臂共用训练患者顺序、尾批合并、固定等间隔 patch 行及 30 轮更新步数。
  每阶段使用新建 AdamW，学习率和权重衰减均为 5e-4。`routed_ru_nll` 续训只用 NLL，
  `routed_ru_aux` 保留起点阶段原权重的 8 个辅助项及逐患者 NLL。两个学生冻结 R/U
  并共用学生初始权重。只有 S-MIIB 查询冻结的 teacher。
- `routed_ru_aux` 在相同的固定 patch 行上生成双视图。第 \(k\) 轮续训的视图种子为
  `3000 + 5 + k`，正式运行覆盖 3006–3035。`feature_noise` 扰动的是已编码 UNI 特征。
- `miib_full_query` 用相同的 295 名模型拟合患者、固定 patch 行和 77 名验证患者。
  保留完整 UNI 宽度，按基因顺序打包所有 RNA 列。预训练采用双噪声视图、融合和协同
  两个全查询注意力分支，以及 MIIB 的完整对齐、vMF 熵与余弦 hinge 目标。
  预训练 30 轮后冻结编码器，用融合 CLS 训练带 L2 的离散生存线性头 30 轮。
  此臂只用病理和 RNA，未接入共同／独有划分、供体库、R/U 或 teacher。
  自监督预训练步数单列。CUDA 预训练使用 BF16 自动混合精度，对全尺寸输入的耗时和显存需实测。
- 五臂使用 V2 plan 的分箱和同一评估口径，在第 30 轮 checkpoint 上报告 Harrell C、
  逐患者 NLL 和相对两条 R/U 对照的 ΔC。`primary_comparison` 记录 S-MIIB 对
  `routed_ru_aux` 的主比较，`delta_Harrell_C_vs_RU_aux` 记录各臂相对后者的 ΔC。
  `delta_Harrell_C_vs_RU` 继续以 `routed_ru_nll` 为基准。`direct_student_comparison`
  记录 S-MIIB 对 S-NLL 的直接比较（共享冻结 R/U 与学生初始权重）。
  `updated_parameter_tensors` 是参与更新的参数张量数，`updated_scalar_parameters`
  是参与更新的标量参数个数（`numel()`），两者是不同的量。汇总单列 teacher 的
  额外步数和耗时。`standalone_miib_comparisons` 给出独立 MIIB 相对 R/U＋8 项和
  S-MIIB 的 ΔC 与 ΔNLL，比较范围包含预训练方式和 RNA 使用范围。
- 77 名验证患者此前已用于开发。结果用于评估同等续训步数下的训练方案差异。
  Teacher、冻结策略和训练目标的差异限制了对协同头的单独归因。
