# BLCA fold0 routed 三臂开发验证

从仓库根目录运行。以下命令使用服务器现有的 CUDA 12.8 虚拟环境与 V2 输入。
`REF` 指向提供 V2 输入身份的原始 30 轮 DSS aux-off 回执目录，其中应有
`report.json` 和 `checkpoint.pt`。每次运行使用新的 `OUT`。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
REF=/data1/decur_runs/PARITY_DCT_FOLD0
OUT=/data1/decur_runs/ROUTED_MATCHED_FOLD0_$(date +%Y%m%d_%H%M%S)
mkdir "$OUT"

"$PY" comparison_fold0.py plan \
  --manifest "$REF/manifest.csv" \
  --survival-reference "$REF/survival_reference.csv" \
  --reference-run "$REF" --out "$OUT/plan.json"
PLAN_SHA=$(sha256sum "$OUT/plan.json" | cut -d ' ' -f 1)
common=(--plan "$OUT/plan.json" --plan-sha256 "$PLAN_SHA" --device cuda:0)

"$PY" comparison_fold0.py run "${common[@]}" --model routed_stage0 \
  --out "$OUT/stage0" | tee "$OUT/stage0.log"
STAGE0="$OUT/stage0/checkpoint.pt"
STAGE0_SHA=$(sha256sum "$STAGE0" | cut -d ' ' -f 1)

for arm in routed_ru_nll routed_s_nll routed_s_miib; do
  "$PY" comparison_fold0.py run "${common[@]}" --model "$arm" \
    --stage0 "$STAGE0" --stage0-sha256 "$STAGE0_SHA" \
    --out "$OUT/$arm" | tee "$OUT/$arm.log"
done

"$PY" comparison_fold0.py summary \
  --runs "$OUT/routed_ru_nll" "$OUT/routed_s_nll" "$OUT/routed_s_miib" \
  --out "$OUT/summary.json"
```

新源码需要重新生成 plan。若先做 smoke，在单独的输出目录为 stage-0 和三个
`run` 都加 `--smoke`。正式臂会拒绝 smoke 的 stage-0，汇总也会拒绝 smoke、
混合旧臂或缺少任一 routed 臂。单臂失败后保留原输出，换一个输出路径，
继续使用同一个已锁定的 stage-0 文件及 SHA256。

- Stage-0 在训练折预留 8 名 RNA 供体。R/U 用 NLL 加 8 个辅助项训练 5 轮，
  冻结后拟合 5 轮 teacher，保存一个含两套权重及共享学生初始权重的文件。
  R/U 第 5 轮的验证分数单独保存，供记录起点。
- 三臂共用训练患者顺序、尾批合并、固定等间隔 patch 行及 30 轮更新步数。
  每阶段使用新建 AdamW，学习率和权重衰减均为 5e-4。R/U 续训只用 NLL，
  两个学生冻结 R/U 且共用学生初始权重；只有 S-MIIB 查询冻结的 teacher。
- `feature_noise` 扰动已编码 UNI 特征。三臂使用 V2 plan 的分箱和同一评估口径，
  在第 30 轮 checkpoint 上报告 Harrell C、逐患者 NLL 和相对 R/U 的 ΔC。
  各臂报告记录参与更新的参数，汇总单列 teacher 的额外步数和耗时。
- 77 名验证患者此前已用于开发。结果用于评估同等续训步数下的训练方案差异。
  Teacher、冻结策略和训练目标的差异限制了对协同头的单独归因。
