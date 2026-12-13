# 复现双袋编码器分支晚融合与站点内置换

本轮基于本地提交 `e66e385` 的[大袋实验](../blca_coverage_20261213/REPRODUCE.md)。沿用其固定 BLCA DSS 输入、UNI 特征、折分、20 个双视图编码器、训练折 RNA 和特征清单。需先完成该实验的提取阶段。下例中的 `$f` 要指向有原模型整袋前向核验结果的那次提取。当前实例使用 `outputs/coverage_checked_20261213`。每次复现使用新的输出目录。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$m="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\manifest.csv"
$b='outputs/miib_subbags_20261213'
$r='outputs/region_views_20261213'
$v='outputs/patch_mass_20261213'
$f='outputs/coverage_checked_20261213'
$o='outputs/repro_pairing'
python -B -m pytest -q test_paired_modalities.py test_pairing_expectation.py test_pairing_randomization.py test_branch_late.py
if ($LASTEXITCODE) { throw 'Synthetic tests failed' }
python -B -u scripts/pairing_features.py --manifest $m --bags $b --experiment $r --mass $v --features $f --out $o
if ($LASTEXITCODE) { throw 'Grid construction failed' }
python -B -u scripts/paired_modalities.py --bags $b --experiment $r --mass $v --features $f --grids $o --out "$o/summary.json"
if ($LASTEXITCODE) { throw 'Scoring failed' }
```

## 实验边界

- [特征重算](../../scripts/pairing_features.py)只对验证折内同一站点的有序患者组合做前向。每个组合的行是 RNA 受者，列是病理供体。每个供体只使用一次原始文件读取，整袋采用原来的行顺序和计数修正，所有 RNA 保持对应模型训练折的标准化。原始配对对应对角线。每个模型的对角线 Fusion 和 Synergy 必须与原归档逐值相同。运行目录含个体特征及配对矩阵，仅保留在本机，不能对外分发。
- [生存比较](../../scripts/paired_modalities.py)先用已有的原配对特征拟合并评估各模型，之后单独加载置换矩阵。站点不进入预测器。模型输出以真实患者为单位，附有训练折四箱截距。两种子的直连和单模态预测必须完全相同，五个历史对照的每折 C 和加权 NLL 须在 1e−8 内与上一轮一致。重组对角线的 logits 与独立真实预测误差须不超过 1e−11。
- [分支晚融合](../../scripts/branch_late.py)使用常规 `Readout` 输出格式，`fit_branch_late` 只接收训练特征、时间、事件和离散标签。对个例直接调用返回对象的 `predict`，无需任何置换。两支 Cox 保持 0.03 岭系数。对照 `BRANCH_JOINT` 使用相同五块特征和模态预算，只有一次联合拟合。
- [置换统计](../../scripts/pairing_randomization.py)与[精确期望](../../scripts/pairing_expectation.py)独立计算。Harrell C 同时间事件与删失可比，风险差绝对值不超过 1e−8 计半分。对真实患者对 i、j，同站点时枚举 m(m−1) 种有序供体组合，异站点时枚举 mᵢmⱼ 种。按每个真实患者对等权平均一致性，再按折和种子等权。NLL 使用受者的时间和事件，各自穷举站点内所有供体。模拟均值与理论值的差须在 8 个模拟标准误加数值容差以内。

## 本机核验

在 `outputs/pairing_20261213` 中生成 20 组矩阵，历时 8 分 4 秒，峰值已分配显存 2122.5 MiB。原五折 4426 次、站点互斥 19350 次，共 23776 次病理与 RNA 组合前向，包含两个种子。1516 次真实组合的两个联合分支均与原输出逐值一致。两次独立 CPU 读出拟合与统计运行的完整 JSON 逐字节相同。所有数值均来自本机的授权开发队列。

新增 43 项合成测试，包括用显式注意力检查混合输入、用 scikit-survival 穷举小组全部合法置换检查精确期望、验证单模态不变性和不同验证患者的预测隔离。运行 `python -B -m pytest -q --ignore=outputs --disable-warnings -rs`，405 项通过，3 项因缺少外部参考仓库跳过，137 条警告。新增 9 个 Python 文件均通过 Ruff 检查和 105 字符行宽格式校验。

## 结果字段

`original` 和 `disjoint` 分别对应原五折与站点互斥五折，患者相同。每个划分内各字段含义如下。

| 字段 | 含义 |
|---|---|
| `summaries.mean.macro`、`folds` | 真实预测的平均和逐折 C、NLL。另存按种子、按种子生存曲线集成的分数 |
| `summaries.mean.paired`、`sites` | 真实配对方法差及条件于固定模型的患者和站点重采样区间、站点分解 |
| `randomization.coverage` | 各折分组数、可交换人数、预期及模拟中实际被换比例 |
| `randomization.methods` | 原配对与置换分布、配对损失、相对 `late` 的额外配对损失。置换分位数描述固定人群内更换病理的范围，模拟标准误只反映随机数精度 |
| `exact` | 精确平均 C、NLL 及置换损失，站点内、站点间对整体 ΔC 的贡献 |
| `excess_over_site_additive` | 全模型相对站点加性投影的额外置换损失分布，采用同一组置换 |

`joint` 是完整双袋 MIIB 加原始输入，`branch_joint` 与 `branch_late` 分别是只用模态专用 CLS 加原始输入的联合与独立拟合。原始信号的四个对照为 `rna`、`wsi`、`direct`、`late`。评估中的 `site_additive` 仅用于分析联合模型的非加性部分，借用了同组验证输入，严禁作为模型成绩。
