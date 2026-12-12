# 复现两项交互实验

在子仓库根目录运行。使用既有 Python、支持 BF16 的 PyTorch CUDA、SciPy、NumPy、scikit-survival 和 threadpoolctl。需有本机获准使用的 BLCA 开发资料。下列新输出路径用于复跑，私有缓存、模型、患者标识和预测不要提交。先检查是否已有完成的缓存，避免重复占用显存。

## 先决条件

本机使用 Python 3.10.11，torch 2.6.0+cu124，NumPy 2.2.6，SciPy 1.15.3，scikit-survival 0.25.0，threadpoolctl 3.6.0，pytest 8.4.2，RTX 3060 Laptop GPU。原始代码基点为 `5d19cca`。在本机从已生成的特征再次运行交互、条件查询、分袋三份主评估，所得 JSON 与相应首次评估逐字节一致。这一核对没有重复训练。全套 `python -B -m pytest -q --ignore=outputs --disable-warnings -rs` 得到 264 项通过，3 项因缺失对照仓库跳过，137 条警告。

- 默认患者归档在 `../dss_crossfold_20261206/sampled_cohort.pt`，划分在 `E:/SlotSPE/dataset_csv/splits/5fold/blca`。使用 `--archive` 和 `--splits` 可更换目录。按原始 SHA256 核对。
- [原五折无指导几何约束模型](../blca_multiseed_20261213/REPRODUCE.md) 需种子 13、29，默认根目录 `--controls outputs`，包含 `geometry20_s13` 和 `geometry20_s29`。另需[站点互斥实验](../blca_guidance_20261213/REPRODUCE.md)中的无指导模型和站点划分，默认 `--site-root outputs/geometry_tss_20261213`，其下有 `runs` 和 `splits`。
- 已完成的私有工作目录为 `outputs/interaction_20261213`、`outputs/rna_query_20261213` 和 `outputs/miib_subbags_20261213`。有完整缓存时仅运行对应评估脚本并指定新 JSON 路径。检查点、派生向量与训练史的哈希仅绑定本次运行。新建训练目录后需用它自己产生的清单。

## 计算顺序

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$x='outputs/repro_interaction'
$q='outputs/repro_rna_query'
python -B -u scripts/interaction_features.py --out $x
if ($LASTEXITCODE) { throw 'Feature extraction failed' }
python -B -u scripts/paired_interactions.py --features $x --out "$x/summary.json"
if ($LASTEXITCODE) { throw 'Interaction analysis failed' }
python -B -u scripts/train_rna_query.py --out $q
if ($LASTEXITCODE) { throw 'Training incomplete' }
python -B -u scripts/paired_rna_query.py --experiment $q --out "$q/query_summary.json"
if ($LASTEXITCODE) { throw 'Query analysis failed' }
python -B -u scripts/audit_rna_routing.py --experiment $q --out "$q/routing.json"
if ($LASTEXITCODE) { throw 'Routing audit failed' }
python -B -m pytest -q test_factorized_miib.py test_interaction_readout.py test_rna_query.py test_miib_subbags.py test_paired_variants.py
```

- [快速前向](../../scripts/factorized_miib.py) 利用固定查询，把每个头的病理及 RNA 分别归约为加权值和对数配分函数，CLS 键仅在病理侧计入一次。再依据两侧的对数配分函数之差求混合权重，之后仍经过原投影、残差、MLP 和输出归一化。[生成特征](../../scripts/interaction_features.py) 对每个患者使用完整训练背景，按块计算。原始维度的全部两两表示无需落盘。该分解只适用于原固定 CLS 查询网络。
- [统计分析](../../scripts/paired_interactions.py) 的 `original` 与 `disjoint` 分别对应原五折和站点互斥。两套结果都包含 `folds` 和 `summaries`。主结果为 `summaries.mean.macro`。另有每个种子、先集成生存曲线再评估的结果。差值键为 `候选_minus_参照`。折内配对患者区间见 `lower` 与 `upper`，均值差的站点区间见 `site_bootstrap`，患者 NLL 区间见 `patient_nll_bootstrap`。错配对照只在 `shuffle` 中，先计算每次错配的指标，再跨次平均。
- [查询层](../../scripts/rna_query.py)只装到 Synergy。[训练](../../scripts/train_rna_query.py) 使用单进程临时替换以复用既有训练，不改变默认入口。已完成的折只有在代码、基线文件、候选文件哈希都一致时才能跳过。单折中断若留下无标记文件则应保留现场并使用新目录。完成标志是 20 折全部写入后生成的 `training.json`。
- [配对评估](../../scripts/paired_rna_query.py) 校验模型、探针输出、训练顺序及历史对照指标。原模型记为 `geometry`，条件查询为 `query`，同一新模型关掉条件查询并重拟合 Cox 为 `off`。后缀 `head` 是原离散头，`four` 是四路 Cox，`joint` 联合四路和原始输入，`residual` 固定直连风险后拟合四路残差，`synergy` 只用该单路。
- [机制诊断](../../scripts/audit_rna_routing.py) 不访问验证结局来选择 RNA。将第 j 个验证病例的真实 RNA 换成训练顺序中第 j 个病例的 RNA，验证病理不变。分头统计换入前后的变化，再对折和种子等权。这项追加诊断只描述模型敏感性。
- 报告中的 `numerics.json` 取自第一步 `manifest.json`，`query_training.json` 对应训练的 `training.json`，其余 JSON 与上面各步输出同名。另见[真实 patch 复核](../blca_bagging_20261213/README.md)。
