# 5090 单折实验 · 四个 CLS 分支对生存预测有多少贡献

本实验已完成。当前交接见[五折双读出](FIVEFOLD_5090.md)。

仅评估现有 MIIB 模型。**一次真实配对重放，UNI / BLCA / DSS / fold 0 / seed 13**。不训练错配对照，不运行固定 RNA 候选，不扩大病理袋、不补折、不触碰外部测试。旧配对实验和预测头实验都已完成。

## 1. 在服务器获取代码

先确认没有同名任务或已完成的新报告。保留原目录的分箱修复和两份原始报告。只用 `fetch` 与 `archive` 生成新的独立目录，不在旧仓库拉取合并。若消息中指定了提交，核对打印的 SHA 与指定值一致。

```bash
set -euo pipefail
cd /data1/HistoOmics-5090-pair
git fetch --no-tags origin refs/heads/explore/regularized-survival-readout
REV=$(git rev-parse FETCH_HEAD)
printf '%s\n' "$REV"
RUN_DIR=$(mktemp -d /data1/HistoOmics-interpret.XXXXXXXX)
git archive "$REV" | tar -x -C "$RUN_DIR"
cd "$RUN_DIR"
pwd
```

## 2. 预检

保留以下两个文件的服务器原版。不要使用仓库中的脱敏摘录代替。

- `/data1/decur_runs/MIIB_PAIR_5090_uni/blca_fold0/s13/report.json`
- `/data1/decur_runs/MIIB_HEADS_5090_uni/blca_fold0/s13/head_audit.json`

```bash
/data1/venv_cu128/bin/python -B scripts/blca_head_audit.py --interpret --preflight
```

核对原始队列、输入哈希、折内分箱、协议字段和 11 个分数，两份旧报告的七个共用参照须完全一致。仅要求预检时到此停止。默认不训练、不写结果。

## 3. 单次真实配对重放

当用户要求运行解释实验时，预检通过、GPU 0 空闲、没有同名任务和已有结果后，在同一独立目录执行一次并监控至完成。

```bash
/data1/venv_cu128/bin/python -B -u scripts/blca_head_audit.py --interpret --replay-matched
```

原报告没有逐患者特征或权重。需要 20 轮两视图 SSL 和 15 轮原始头恢复特征，沿用相似度约束权重 1。每位患者使用同一首袋，最多 256 个真实 patch。诊断共用一个冻结编码器，另行拟合的读出仅用训练折。训练后核验上次全部 11 个参照，C 和加权 NLL 的绝对误差上限为 1e−10、1e−5。出错即停，不放宽阈值，不反复重跑挑分。

新报告为 `/data1/decur_runs/MIIB_INTERPRET_5090_uni/blca_fold0/s13/interpret.json`。已有报告直接读取。回报实际提交、用时、`reference_abs_errors`、`scores`、`comparisons`、`attribution`、`alignment`。只回传汇总，不回传患者标识、逐患者数据、特征、模型或原始日志。任务完成后停止。

## 4. 怎么看结果

[上轮结果](HEAD_AUDIT_5090.md)里 `independent` 是相同四路特征上的正则化独立离散头，C 0.70840、加权 NLL 0.86651。选它做本轮诊断，是因为它保留四个时间箱的独立斜率，且能直接拆分每一箱的预测。原始 15 轮头 `probe` 与含原始模态的联合 Cox `joint` 都保留为参照。这里只解释 `independent`，不能把其贡献分配移植给另两个头。

**预先固定主比较 `independent_vs_without_synergy`**。差值为完整头减去对照，ΔC 正、ΔNLL 负表示保留该分支更好。两项分别计算 2000 次同患者配对 bootstrap 的 95% 区间。区间条件于这一折的固定预测，不含训练波动、验证集复用和多重比较的影响。

| 诊断 | 回答的问题 |
|---|---|
| `without_synergy`、`without_fusion`、`without_wsi_cls`、`without_rna_cls` | 固定头，把相应 CLS 换成训练均值，模型依赖该分支多少？其他分支仍能看到原本的输入。 |
| `without_joint_cls` | 固定头，同时拿掉 Fusion 和 Synergy 的直接贡献。 |
| `refit_no_synergy`、`refit_modal_only` | 移除相应分支后，仅在训练折重拟合其余斜率与截距，能补回多少？保留每块原有的有效正则化惩罚。 |
| `additive` | 去掉 Fusion、Synergy 相对于缺失单模态输入的中心化混合差分后，排序变化多少？ |
| `attribution` | 验证集每个分支在四个时间箱对危险率 logit 的平均贡献、平均绝对贡献和正值比例。截距加四项应复原原预测，最大误差不超过 1e−8。 |
| `alignment` | 相似度高出随机行排列的期望多少？检查训练和验证整组及每 8 人小组的 `observed`、`permutation_expectation` 和 `excess`。 |

[分支分解](scripts/miib_branches.py)对混合分支计算 D = z(W,R) − z(W) − z(R)，再减去训练折的 D 均值。常量空输入项在中心化时抵消。Fusion 的两个单输入输出就是 WSI 和 RNA CLS。Synergy 在推理时额外使用同一患者各自的 token 单独前向。此时可能偏离训练分布，所得差值依赖所选参照。仅在 logit 尺度上分解，分支贡献不能直接当作风险百分比或生物学协同。与历史跨患者背景分解的基准不同。

[几何检查](scripts/miib_alignment.py)用冻结后的首袋特征，分开核算训练集与验证集。按原顺序每 8 人作诊断，余数仅计入整组。它不复原训练期间每个批次的随机视图。对两个中心化、单位 Frobenius 范数的相似度矩阵 A、B，随机排列期望为 tr(A)tr(B)/(n−1)，直接用公式求得，不打乱训练患者。零范数时无定义的结果输出 null。超过随机期望不能单独证明有预后价值。

## 5. 可选的历史复算与反例

```bash
/data1/venv_cu128/bin/python -B scripts/audit_miib_method.py
```

此命令读取仓库中的历史脱敏汇总并运行 CPU 合成反例，不读取患者输入。两个模态重复同一标量、Synergy 取平方时，几何损失接近零。另对每组 8 行的独立高斯特征检查高维下的随机对齐。它们检验数学目标的局限，不产生新的患者分数。
