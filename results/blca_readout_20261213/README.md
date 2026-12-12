# BLCA 五折排查与服务器复核

## 先看结论

本地 BLCA 同一批 379 人上，按原方案跑完 20 轮自监督、15 轮四路生存头，五折平均 Harrell C 为 **0.5914**。让病理统计和逐基因 RNA 直接参与预后学习，得到 **0.6841**。保留四路 CLS 再加入这两条直连，得到 **0.6692**。两种改动在五折都高于原模型。现有结果支持优先保留原始预后信息，尚不足以证明冻结的 MIIB 能给直连模型增加价值。

本次是本地开发实验。患者与端点来自既有 BLCA DSS 清单，127 个事件。五个开发验证集互斥且覆盖全队列，每折 23 至 27 个验证事件。本地使用 4168 个基因、1024 维病理特征和 SlotSPE 划分。每个患者固定等距取 256 个 patch，在 RTX 3060 Laptop 上对等长袋批量执行注意力。批量化改变浮点归约顺序。服务器 BLCA 快照有 380 人，使用 4096 个 patch，划分与 RNA 输入未确认相同。**不能用本地新分数减去服务器的 0.5726 或十癌 0.5581。**

## 同折配对结果

| 折 | 验证人数 / 事件 | 原四路 | 四路 Cox | 直连 Cox | 直连较原四路 | 四路加直连 Cox | 直连 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 76 / 26 | 0.5990 | 0.6258 | 0.7181 | +0.1191 | 0.6921 | 0.7106 |
| 1 | 75 / 26 | 0.6447 | 0.6658 | 0.7377 | +0.0931 | 0.7132 | 0.7377 |
| 2 | 76 / 27 | 0.6125 | 0.5829 | 0.6541 | +0.0416 | 0.6445 | 0.6557 |
| 3 | 76 / 23 | 0.5180 | 0.5279 | 0.6077 | +0.0896 | 0.6109 | 0.6066 |
| 4 | 76 / 25 | 0.5827 | 0.5018 | 0.7028 | +0.1201 | 0.6851 | 0.7082 |
| 均值 | 379 / 127 合计 | 0.5914 | 0.5808 | **0.6841** | **+0.0927** | 0.6692 | 0.6838 |

所有差值从未舍入的分数计算。最后一列单独改变直连路径的采样预算，原四路没有在本地重训 4096 版。按原始文件重新提取时，379 人的 256 个 patch 均与缓存逐值一致。18 人不足 4096 个 patch，统计时只使用真实行。4096 相对 256 的直连模型 ΔC 为 −0.0003。

| 同一 256 预算下的对照 | 验证 C | 验证加权 NLL |
|---|---:|---:|
| 原四路，末轮 | 0.5914 | 0.9902 |
| 四路，分块缩放和全折离散风险拟合 | 0.5834 | 0.8380 |
| 四路，分块缩放和 Cox | 0.5808 | 0.8328 |
| 四路，每路去掉训练折第一主成分再拟合 Cox | 0.5779 | 0.8361 |
| 仅 WSI CLS，Cox | 0.5380 | 0.8428 |
| 仅病理均值和标准差，Cox | 0.6504 | 0.8274 |
| 仅 RNA CLS，Cox | 0.6011 | 0.8275 |
| 仅 RNA 逐基因直连，Cox | 0.6656 | 0.8107 |
| 两路直连，全折离散风险拟合 | 0.6592 | 0.8361 |
| 两路直连，Cox | **0.6841** | 0.8130 |
| 四路 CLS 加两路直连，Cox | 0.6692 | 0.8156 |

直连 Cox 的训练 C 为 0.8375，仍有泛化差距。两路直连相对原四路的折内配对 bootstrap 95% 区间为 [+0.0373, +0.1463]，加入 CLS 相对纯直连为 [−0.0327, +0.0018]。直连相对单 RNA 为 [−0.0062, +0.0443]，相对单病理为 [−0.0114, +0.0810]。每折按患者有放回抽样 2000 次，取等权折均值，不把患者对当作独立样本。区间以固定预测为条件，未覆盖重新训练、折间训练集重叠或探索多个方案的选择偏差。这批患者以前也用于开发，尚无外部验证。不能据此宣称协同或多模态优势已成立。

## 排序信号在哪里变弱

对照使用完全相同的 Cox 求解器与特征分块规则。随机初始化指保留已有 UNI 特征，只将上层 MIIB 置于种子 3 的初始状态。20 轮后，四路 Cox 在 **5/5 折均低于初始化对照**。训练折内，中心化 Fusion 表示的第一主成分解释方差从 10.4% 升至 87.2%，参与率从 33.89 降到 1.32。参与率按协方差特征值之和的平方除以平方和计算，描述患者差异集中程度，不能直接视为剩余预后信息量。

| Cox 的 L2 系数 | 初始四路 | 归档 10 轮四路 | 新训 20 轮四路 | 直连 | 新训四路加直连 |
|---|---:|---:|---:|---:|---:|
| 0.0003 | 0.6473 | 0.6517 | 0.6123 | 0.6607 | 0.6591 |
| 0.003 | 0.6550 | 0.6295 | 0.5967 | 0.6730 | 0.6748 |
| **0.03，主比较** | **0.6589** | **0.6171** | **0.5808** | **0.6841** | **0.6692** |
| 0.3 | 0.6538 | 0.5960 | 0.5764 | 0.6630 | 0.6209 |

10 轮为历史检查点，推理重放校验通过，但其训练采用逐患者计算，与新训 20 轮并非同一条训练轨迹。正则强度扫描与去第一主成分属于后续诊断，未按折挑选最高分。去掉主成分未改善总体排序，无法把损失归因于一个方向。数据支持预训练后现有线性头更难提取预测信息，仍不能区分对齐、熵项、增强和冻结各自的因果作用。

当前实现的 [ssl_view 与 miib_loss](../../comparison_miib.py) 在投影后的表示上施加约束，生存头却读取投影前的四路 CLS，默认又冻结整个编码器。预训练不使用 DSS 监督，抑制单模态差异可能影响预后。实现里 RNA 是按基因顺序打包，Fusion 与 WSI、RNA 共用一套池化权重，Synergy 有独立权重。分支名称本身不能验证信息分解。后续若保留自监督，建议固定直连作为主效应，只把联合表示作为可收缩的附加项，逐癌比较增量。可在投影前 CLS 上试验协方差约束并观察训练折谱，也可单独验证训练折生存监督，每次只改一个因素。

[MMP 附录 H 表 9](https://arxiv.org/html/2407.00224v1#A8) 提供了生存损失和批量大小的对照依据。[Jing 等关于维度坍缩的研究](https://arxiv.org/abs/2110.09348) 提供了检查表示谱的动机。这里的 Cox、L2 和统计池化是实验基线，论文中的收益不能直接外推至本队列。

## 新路径如何训练

1. 在本折训练患者上估计 RNA 的逐基因均值和标准差，沿用 clamp 下限，再截到 ±5。每位患者的 UNI patch 沿行取均值和总体标准差，去除所有补零行。
2. 每个特征块在训练折中心化，按患者平方范数均值缩放。直连时 RNA、病理均值、病理标准差的目标能量分别为 1/2、1/4、1/4。联合时给直连总共 2/3，其余 1/3 由四路 CLS 均分。这些是正则化尺度，模型系数由训练折估计。
3. 用全训练折的精确随访时间拟合单一线性风险。Breslow 处理并列事件，目标为每事件平均负部分对数似然加 0.03 × 权重平方和 / 2。用 L-BFGS-B 求解。对照的离散风险模型使用相同归一化和求解器，保留四箱和删失权重 0.5。
4. 为和原四箱输出对齐，固定 Cox 风险的系数为 1，用训练折估计四个单独的逻辑截距，每箱加入半个成功和失败计数。使用原来的负生存概率和评估 Harrell C，方向与 Cox 风险单调一致。这里的 NLL 是四箱的加权评分，与 Cox 训练损失不同。它不能证明绝对生存概率已经校准。

## 服务器复核

从本仓库根目录执行。原始输入与运行目录只读，输出必须是新目录。脚本根据报告的 SHA256 寻找原始 manifest 和 survival_reference，校验队列内容、末轮权重与每位患者的验证生存曲线。每个癌种五折互斥且完整时才汇总。不读取 best 权重，不用验证集选轮。

```bash
QUEUE=/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210
INPUTS=/data1/decur_runs/MULTICANCER_5FOLD_INPUTS
python -B scripts/replay_survival_queue.py \
  --runs "$QUEUE" --inputs "$QUEUE" "$INPUTS" \
  --features uni --device cuda:0 \
  --cancers blca brca coadread hnsc kirc luad lusc skcm stad ucec \
  --out /data1/decur_runs/READOUT_UNI_20261213
```

服务器实际的输入目录需要包含快照对应清单。如果另存于其他目录，在 `--inputs` 后追加相应目录。目录内需要保留 `report.json`、`checkpoint_last.pt`、`four_val_predictions.csv` 和原始特征。可先用 `--cancers blca` 和独立输出目录检查一癌。若只验单折，使用 `--single` 并把 `--runs` 指向含该折报告的目录。UNI2-h 单独运行并使用独立输出目录。不同划分不能配对。

逐折检查 `scores.original` 与既有结果，一致后比较 `cox_direct`、`cox_combined`、`cox_four` 和单模态。总文件 `summary.json` 中的 `macro_c` 按癌种等权。各癌种另有折均值、事件数、有效比较对、训练表示谱和配对区间。重点检验低分癌种是否受益，以及 KIRC、UCEC 是否下降。新方案保持固定读出，不用同一验证结果为每个癌种事后挑最好的方法。

无旧检查点也可使用 CPU 直接训练单折。此路径只需原始特征、RNA 和标签。示例沿用原项目的输入位置。

```bash
FOLD=/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0
python -B scripts/train_direct_cox.py --manifest "$FOLD/manifest.csv" \
  --survival-reference "$FOLD/survival_reference.csv" --patches 4096 \
  --out /data1/decur_runs/DIRECT_BLCA_F0_20261213
```

`direct_cox.npz` 保存训练折 RNA 变换、分箱、各块中心、系数和截距。用 [predict_saved](../../scripts/train_direct_cox.py) 可从相同基因顺序的原始 RNA 和相同采样规则的病理均值、标准差重放 logits。导出前自动检查重新载入的预测一致性。服务器回放脚本保存的单头系数须配合原训练折的 RNA 变换与编码器使用。保留逐患者输出在本地，汇报只使用聚合结果。

## 本地复现

本地环境为 Python 3.10、PyTorch 2.6.0+cu124、NumPy 2.2.6、SciPy 1.15.3、scikit-survival 0.25.0 和 threadpoolctl。以下脚本使用本机已有的去标识化开发数据缓存、归档检查点和 SlotSPE 划分，仓库中不分发这些输入。此前已使用的输出目录请改用新名称。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
python -B scripts/local_dss_cache.py --out outputs/repro20
python -B scripts/compare_survival_readouts.py --cache outputs/repro20 --out outputs/repro20_results
python -B scripts/dss_encoder_controls.py --cache outputs/repro20 --out outputs/repro20_ridge.json
python -B scripts/local_dss_cache.py --archived-ssl --out outputs/repro10
python -B scripts/dss_encoder_controls.py --cache outputs/repro10 --out outputs/repro10_ridge.json
python -B scripts/check_patch_budget.py --manifest "$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\manifest.csv" --out outputs/repro_budget.json
python -B -m pytest -q --ignore=outputs
```

[逐折和配对结果](summary.json) · [20 轮表示与正则对照](dss20_ridge.json) · [归档 10 轮对照](dss10_ridge.json) · [采样预算](dss_patch_budget.json) · [独立入口第 0 折校验](fold0_replay.json)
