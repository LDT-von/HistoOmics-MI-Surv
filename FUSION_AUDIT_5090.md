# 5090 单折交接 · 固定 RNA 风险后，病理与四路 CLS 能否补充预后信息

**本方案已暂停。本页命令仅供存档。** 当前交接为[四路解释实验](INTERPRET_5090.md)，不要执行下方命令。

[上一轮](HEAD_AUDIT_5090.md)已完成。以下是待验证的研究方案。只在明确启动时执行一次真实配对重放。UNI、BLCA、DSS、第 0 折、种子 13、首袋上限 256 个 patch。禁止补折、错配预训练、大袋扫描、选轮和外部测试。保留原始服务器工作区的未提交分箱修复、旧副本和已有报告。

## 服务器操作

### 获取独立副本并预检

在原仓库只取提交，不合并。若交接指定了提交，核对打印的完整 SHA 后再继续。沿用生成原报告的虚拟环境。禁止把仓库中的脱敏摘录代替服务器原始 JSON。

```bash
set -euo pipefail
cd /data1/HistoOmics-5090-pair
git fetch --no-tags origin refs/heads/explore/regularized-survival-readout
REV=$(git rev-parse FETCH_HEAD)
printf '%s\n' "$REV"
RUN_DIR=$(mktemp -d /data1/HistoOmics-fusion.XXXXXXXX)
git archive "$REV" | tar -x -C "$RUN_DIR"
cd "$RUN_DIR"
pwd
/data1/venv_cu128/bin/python -B scripts/blca_head_audit.py --fusion --preflight
```

预检核对原始队列、输入哈希和分箱、首轮 `report.json`、上次的 `head_audit.json` 的协议字段和 11 个分数。7 个共用参照须在两份旧报告中完全一致。仅做预检时到此停止。

### 已获单次运行授权时执行

在刚才的独立副本内，确认 GPU 0 空闲且没有相同任务。若新报告已存在，直接读取。否则运行一次并监控至结束。

```bash
/data1/venv_cu128/bin/python -B -u scripts/blca_head_audit.py --fusion --replay-matched
```

两个旧报告只有汇总数，无法恢复患者特征。这条命令只重建一次真实配对的 20 轮 SSL 与 15 轮原头，其他读出共用同一份特征，在 CPU 上拟合。新模式校验上轮全部 11 个首袋参照，C 和 NLL 的绝对误差上限分别为 1e−10、1e−5。失败即停，报告原因，不能放宽阈值或挑选重跑。

读取 `/data1/decur_runs/MIIB_FUSION_5090_uni/blca_fold0/s13/fusion_audit.json`。回报实际提交、用时、`reference_abs_errors`、`scores`、`decomposition` 与 `comparisons`。只回传汇总数据，不上传患者标识、风险、特征、权重或原始日志。任务完成后停止。

## 预先固定的主比较

**只用 `frozen_joint_vs_rna` 判断新候选是否超过 RNA。** ΔC 为正、ΔNLL 为负表示两项点估计同时改善。两项方向不一致时分别报告。2000 次同一验证患者配对抽样分别计算两个差值的 95% 百分位区间。C 忽略无可比对的抽样，NLL 使用全部抽样。仅描述该折固定预测的不确定性。其余差值仅定位原因，不从 21 个读出中挑赢家。

先在训练集上拟合原始 RNA Cox，固定其对数风险系数为 1。再用病理均值、标准差和四路 CLS 联合拟合一个加性修正，在 Cox 风险集中使用两者之和。最终按训练集总风险重估四个时间箱的截距。原始 RNA 权重保持不动，附加分支仍可能抵消部分 RNA 信号。四路 CLS 中含 RNA，因此四路增量不能全算成病理增量。

按块引入固定风险的思路可参照 [Klau 等的 Priority-Lasso](https://doi.org/10.1186/s12859-018-2344-6)。这里沿用仓库的 [L2 Cox 固定风险求解器](scripts/residual_gain.py)，两个阶段使用同一训练集。第一阶段的训练内拟合可能让后续修正的作用偏小。本轮不引入其他划分，不能据此断言模态互补的上限。

## 如何分清缩放和模态变化

旧首袋上 RNA → 直连 → 联合的 C 为 0.73772 → 0.72425 → 0.70602。原分块缩放使加入特征时已有特征的有效惩罚也一起改变。对照保留原分组方式。RNA、病理、四路 CLS 三组分别按训练均方范数归一，病理组内均值和标准差各占一半，四路组内各占四分之一。下表为组级惩罚相对 0.03 的倍数，空位表示不输入。

| 读出 | RNA | 病理 | 四路 CLS | RNA 系数拟合方式 |
|---|---:|---:|---:|---|
| rna / rna_2 / rna_3 | 1 / 2 / 3 | — | — | 单独拟合 |
| direct | 2 | 2 | — | 联合拟合 |
| direct_aligned | 1 | 2 | — | 联合拟合 |
| no_cls_strong | 3 | 3 | — | 联合拟合 |
| no_cls_aligned | 1 | 3 | — | 联合拟合 |
| joint | 3 | 3 | 3 | 联合拟合 |
| joint_aligned | 1 | 3 | 3 | 联合拟合 |
| frozen_no_cls | 1 | 3 | — | 固定 |
| frozen_joint | 1 | 3 | 3 | 固定 |

若各组目标惩罚倍数为 m，取 s = 1 / Σ(1/m)，分组权重 s/m，整体 ridge = 0.03 × s。这样只改变 RNA 的惩罚时，其他组维持原值。固定 RNA 后，附加项分别使用单位训练平均迹的病理与 CLS 线性核，核相加，ridge 固定 0.09。详见[实现](scripts/blca_fusion.py)。

- `decomposition` 把历史融合减原 RNA 的差值按两条路径分解。先提高 RNA 惩罚，再加特征，或先加特征，再提高 RNA 惩罚。两条路径总和应相等。两种惩罚下新增特征收益之差是统计交互项，归因依赖所选路径。
- `joint_vs_no_cls_strong` 在相同惩罚下检验四路 CLS 增量。`no_cls_strong_vs_direct` 只改变已有 RNA 和病理两组的惩罚。两项相加应等于 `joint_vs_direct`。
- `frozen_no_cls_vs_rna` 检查固定 RNA 后病理统计的增量。`frozen_joint_vs_frozen_no_cls` 再加入四路并重拟合修正项。`frozen_joint_vs_joint_aligned` 在相同组级惩罚下比较固定和联合拟合 RNA。
- `rna_cls_only_vs_rna` 和 `wsi_cls_only_vs_wsi` 使用相同的单组 Cox 预算，检查相应表示能否读出预后信号。不同表示的差值仍受建模方式影响，不能直接认定编码器丢失了多少信息。
