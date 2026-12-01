# BLCA fold0 冻结 MIIB checkpoint 读出对照（臂 6–9）

使用五臂正式跑留下的 `miib_full_query/checkpoint_last.pt` 和 `stage0/checkpoint.pt`。以归档
`results/routed_five_arm_curves_fold0_20261130.json`（`8d470fc`）和同一次运行的计划核对输入与权重。
四个新臂共用原来的拟合患者、验证患者、patch 采样、生存分箱和患者级评估。预训练权重冻结，四臂在
同一套 30 轮批次上分别用生存 NLL 和第 5 臂的权重 L2 拟合线性生存头，并按第 30 轮比较
Harrell C-index 和逐患者验证 NLL。程序先重放第 5 臂的原线性头和冻结 stage-0 的起点分数。

| 臂 | 模型输入和输出 |
|---|---|
| 6 · Fusion CLS | 取现有 MIIB 的 Fusion CLS，按第 5 臂的线性头配置重新拟合，提供同 checkpoint 的对照。 |
| 7 · Synergy CLS | 取同一 MIIB checkpoint 的原版 Synergy CLS，单独拟合线性生存头。 |
| 8 · Fusion + Synergy CLS | 拼接同一 checkpoint 的两个 CLS，拟合线性生存头。输入宽度为单 CLS 的两倍。 |
| 9 · R/U + Synergy 残差 | 取第 5 轮 stage-0 R/U 的冻结生存 logits，加上 `0.2 × Linear(Synergy CLS)`。只更新线性修正头。 |

在已检出本次提交的 5090 服务器仓库根目录执行。输出目录使用新路径。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
SOURCE=/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11
OUT="/data1/decur_runs/BLCA_MIIB_READOUT_6_9_$(date +%Y%m%d_%H%M%S)"
"$PY" -u comparison_miib_readout.py --source-run "$SOURCE" --out "$OUT" --device cuda:0
```

查看 `scores.csv` 的第 1–9 臂末轮表、`summary.json` 的末轮对照，以及各臂目录的
`report.json` 逐轮 C-index、NLL。每臂保存对应线性头 checkpoint。汇总列出
第 6 臂与第 5 臂的复跑差值、第 7/8 臂与第 6 臂的差值，以及第 9 臂相对同一个冻结 stage-0 R/U
的差值。增量统一按“新臂减参考臂”，C-index 为正和 NLL 为负表示分别改善。提交只需包含代码，权重与逐患者输出留在服务器。
这批 77 名患者是已使用的 fold0 开发验证集，分数用于当前方法对照。
