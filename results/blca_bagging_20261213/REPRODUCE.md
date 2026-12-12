# 分袋实验复现

按[交互实验的输入说明](../blca_interaction_20261213/REPRODUCE.md)准备同一份患者缓存、原始与站点互斥五折、两个种子的几何约束权重。无需重新训练条件查询，也不使用它的权重。另需原 BLCA 开发清单和其中列出的 UNI 文件。默认从子仓库根目录运行，使用原有环境。以下命令只读取本地训练及开发验证病例。工作目录中的统计量和表示含患者信息，应保留在本机。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$m="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\manifest.csv"
$b='outputs/repro_miib_subbags'
python -B -u scripts/miib_subbags.py --manifest $m --out $b
if ($LASTEXITCODE) { throw 'Feature extraction incomplete' }
python -B -u scripts/paired_subbags.py --features $b --out "$b/summary.json"
if ($LASTEXITCODE) { throw 'Evaluation incomplete' }
python -B -u scripts/paired_subbags.py --features $b --whole-intervals --out "$b/whole_intervals.json"
if ($LASTEXITCODE) { throw 'Secondary intervals incomplete' }
python -B -m pytest -q test_miib_subbags.py test_paired_variants.py
```

[特征提取](../../scripts/miib_subbags.py) 逐人核对原始首袋，依次应用 20 个已训练模型。不同折的 RNA 只使用各自训练折的归一化参数。一次只送入一个患者的全部袋，模型在推理模式运行，移除仅训练期使用的投影层。RNA 单路沿用原缓存值，消除不同批量的舍入影响。每折特征按该折训练患者在前、验证患者在后的顺序保存。病理均值和标准差按患者归档顺序保存，评估时对齐。只有全部成功后才有 `manifest.json`，重新提取须使用新目录。已有本次 `outputs/miib_subbags_20261213` 目录时可直接做第二步。

[生存读出](../../scripts/paired_subbags.py) 核对缓存、特征、分折和编码器身份，并与[前次对照](../blca_guidance_20261213/README.md)逐折核对原有模型的 C 与 NLL，容差 1e−8。按[事先约定](PROTOCOL.md)，固定风险头的输入扰动诊断和重新拟合头的生存比较分开进行。

- `original` 与 `disjoint` 分别表示原始五折、站点互斥五折。每组的 `folds` 保留逐折汇总。主要结论使用 `summaries.mean`。另列种子 13、29，以及平均两个种子生存曲线后的集成。
- `validation_stability` 仅用有至少两个完整袋的验证患者。先在折内统计，再按折、种子等权。使用同一已拟合头和同一 RNA。对联合头还固定原始病理直连输入。对数风险取各箱共享的斜率部分。相对 RMS 的分母是当前折和种子下第 0 袋的验证对数风险总体标准差。
- `cached` 为原单患者推理缓存，`first` 为批量重算的第 0 袋，`average` 为每袋 CLS 的等权均值，`whole` 为相同全部 patch 一次性输入注意力。`four` 只用四路，`joint` 同时使用原 256 个 patch 的统计和 RNA。加 `large_` 前缀时，所有病理路径均使用相同新预算。`large_average` 和 `large_whole` 均含直连。
- `paired` 中差值按 `候选_minus_参照` 排列。`lower` 与 `upper` 为患者区间，`site_bootstrap` 为站点抽样，`patient_nll_bootstrap` 为 NLL 差的患者区间。统计方法与[上一次](../blca_interaction_20261213/REPRODUCE.md)一致。
