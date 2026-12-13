# 训练与推理覆盖对照的复现

默认从子仓库根目录运行，沿用既有 Python、PyTorch CUDA 和 BF16 环境。使用已有授权的本机 BLCA 开发数据、清单与 UNI 文件。不得分发患者输入、模型、验证预测或工作目录中的派生向量。

## 输入

- [原始无指导几何约束模型与分折](../blca_guidance_20261213/REPRODUCE.md)和归档 `../dss_crossfold_20261206/sampled_cohort.pt`。本次代码基点为 `f6a3310`。
- [每患者 K 个完整袋的统计](../blca_bagging_20261213/REPRODUCE.md)，默认示例 `outputs/miib_subbags_20261213`，需要 `manifest.json` 与 `stats.pt`。
- [原模型的整袋特征](../blca_patch_mass_20261213/REPRODUCE.md)，默认示例 `outputs/patch_mass_20261213`，需要原五折和站点互斥五折各自两种子的 20 组派生特征及清单。
- [双视图训练](../blca_region_views_20261213/REPRODUCE.md)的 `training.json`、`regions.pt` 及 20 组候选检查点，示例 `outputs/region_views_20261213`。若需重建，三个实验要共用对应的原模型、分袋缓存和分折。每次生成自己的文件清单。不能混用此前运行与重新训练的权重。

## 命令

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
$f='outputs/repro_coverage'
python -B -m pytest -q test_coverage_intervals.py test_paired_coverage.py
if ($LASTEXITCODE) { throw 'Synthetic checks failed' }
python -B -u scripts/coverage_features.py --manifest $m --bags $b --experiment $r --mass $v --out $f
if ($LASTEXITCODE) { throw 'Feature extraction incomplete' }
python -B -u scripts/paired_coverage.py --bags $b --experiment $r --mass $v --features $f --out "$f/summary.json"
if ($LASTEXITCODE) { throw 'Survival evaluation incomplete' }
```

[提取程序](../../scripts/coverage_features.py)按原归档顺序核对首袋、训练时第二袋、额外验证袋与全量统计，复用上一轮经[显式重复检验](../../scripts/miib_mass.py)的注意力实现，仅为双视图模型生成此前没有的整袋表示。计算时一次读取一位患者，各折分别使用自己的标准化 RNA 和编码器。检查首袋重放、RNA 单路不变和仅有一袋时大小输入的同一性。新提取须使用新目录，所有输出完成后才有 `manifest.json`。

[评估程序](../../scripts/paired_coverage.py)核对每个训练和特征文件的哈希与既有汇总中 A、B、C 及简单对照的逐折 C 和 NLL，指标容差为 1e−8。所有生存头仅使用训练患者估计参数，不在验证集调参或选轮。

## 本轮实际核验

首次提取保存在本机 `outputs/coverage_20261213`。增加独立的原模型前向检查后，在 `outputs/coverage_checked_20261213` 重新提取并以这次结果做最终评估。每个验证患者都用未改动的 `four_cls` 对同样的整袋输入做一次前向，与未减 log K 的四路结果逐元素比较。两种划分、两种子共 1516 次对照，BF16 的最大绝对误差为 0。FP32 下用首袋显式重复检查计数调节时，跨 20 个模型最大误差约为 2.04×10⁻⁶。前向对照未直接检验减 log K 后的结果。

两次特征提取的 20 组派生文件 SHA-256 一致，重新评估后的汇总 JSON 逐字节相同。最终运行的 GPU 峰值已分配显存约 2722 MiB。[清单](manifest.json)保留检查点、来源、特征哈希与数值核验，未包含任何个体的向量、预测或标识。

本次执行 `python -B -m pytest -q --ignore=outputs --disable-warnings -rs`，362 项通过，3 项因缺少外部参考仓库跳过，记录 137 条警告。新增检查覆盖同袋回放、跨折配对、替换其他验证患者和验证结局对预测的影响、相同输入下的条件等价性、可比对重采样与交互差。新增 5 个 Python 文件通过 Ruff 格式与静态检查。

## JSON 字段

- `original` 和 `disjoint` 对应原始划分和站点互斥划分。每个划分的 `summaries.mean` 为主结果，按折与种子等权。另有两个种子和先平均生存曲线再评估的集成。主表与逐折原始值分别保存在 `macro` 和 `folds`。配对差在 `paired` 中，按后者减前者排列。
- `old` 和 `new` 分别对应同袋和双袋训练。`small` 为 256 行，`large` 是 256K 行并减 log K，`whole` 是 256K 行且不作计数修正。默认联合 Cox 使用首袋直连。后缀 `four` 仅使用四路 CLS。前缀 `matched_` 表示所有读取病理的路径都使用相同的 256K 行。`matched_old` 和 `matched_new` 对整袋计数做修正。
- [交互差](../../scripts/coverage_intervals.py)在 `interaction` 中，分别对应主联合模型、四路头和保留原 softmax 的联合模型。程序先计算每个模型的 Harrell 一致性得分与患者 NLL，随后做 D−C−B+A。重采样患者时，同一折的每个可比对按两端出现次数之积加权。站点重采样对所有折使用同一组站点重数。两种抽样都固定训练模型、特征和患者分折，所有条件及种子使用相同抽样。任一折没有可比对的重复不进入 C 区间，任一折为空的重复不进入 NLL 区间。
- `sites` 复用[站点敏感性程序](../../scripts/patch_mass_sites.py)。站点在训练和推理中不作为输入。所有区间均为固定训练结果下的描述，未校正反复开发。
