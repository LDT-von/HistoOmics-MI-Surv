# 多种子和站点检验的复核步骤

所有命令均以当前子仓库根目录为起点。公开归档只含代码与汇总，不含患者输入、预测或权重。来源缓存和五折划分沿用[上一轮的说明](../blca_geometry_20261213/REPRODUCE.md)。新运行请使用空路径。

## 服务器十癌 CPU 复核

先在原始 UNI 队列上评估，不需要占用 GPU、运行 SSL 或加载检查点。脚本按报告里的输入哈希定位清单和 DSS 参考表。每折必须保留原始病理特征、RNA、报告和第 15 轮四路预测文件 `four_val_predictions.csv`。脚本核对输入内容指纹、终点、分箱、病例名册、验证集互斥性、跨折结局一致性、保存的曲线与风险、末轮 C。原模型 NLL 引用报告，有逐轮记录时校验第 15 轮。没有原检查点时，无法独立证明曲线由该权重产生。需要重新计算原模型曲线时，使用[带权重复算的脚本](../blca_readout_20261213/README.md)。

```bash
QUEUE=/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210
INPUTS=/data1/decur_runs/MULTICANCER_5FOLD_INPUTS
python -B scripts/compare_cpu_queue.py \
  --runs "$QUEUE" --inputs "$QUEUE" "$INPUTS" --features uni \
  --cancers blca brca coadread hnsc kirc luad lusc skcm stad ucec \
  --out /data1/decur_runs/CPU_FUSION_UNI_20261213
```

每组只从训练患者拟合变换和 Cox。新目录下各癌种 JSON 含所有五折完成后的汇总，总文件 `summary.json` 的 `macro_c` 在癌种间等权。主比较为直连对原末轮，等权晚融合与单模态是固定对照。不要为每个癌种事后挑最好方案。UNI2-h 用独立输出目录，仅选择五折完整的癌种，单独对其自身原末轮比较。该入口在生成的五折数据上做过端到端测试，尚未访问服务器真实输入。

## 本机复核

本机已有 seed 3 的原缓存与带约束缓存。本轮为 seed 13、29 各自追加两组完整五折。下面给出在新的根目录从头重跑全部三种子的方法。默认路径为 `../dss_crossfold_20261206/sampled_cohort.pt` 和 `E:/SlotSPE/dataset_csv/splits/5fold/blca`，也可在命令中传入对应的 `--archive` 和 `--splits`。本机等长病理袋为 256 行，使用 CUDA 和 BF16。每条命令的输出都应该是新路径。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$root='outputs/repro_multiseed'
foreach ($seed in 3,13,29) {
  python -B scripts/local_dss_cache.py --seed $seed --geometry-weight 0 --out "$root/dss20_s$seed"
  if ($LASTEXITCODE) { throw 'Original fit failed' }
  python -B scripts/local_dss_cache.py --seed $seed --geometry-weight 1 --out "$root/geometry20_s$seed"
  if ($LASTEXITCODE) { throw 'Geometry fit failed' }
}
python -B scripts/multiseed_survival.py --root $root --out "$root/multiseed.json"
python -B scripts/site_survival.py --out "$root/site.json"
python -B scripts/site_projection.py --out "$root/site_projection.json"
python -B scripts/crossfit_modal.py --out "$root/cross_prediction.json"
$inputsDir="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs"
python -B scripts/check_patch_budget.py --manifest "$inputsDir\manifest.csv" --out "$root/budget.json"
python -B scripts/train_direct_cox.py --manifest "$inputsDir\manifest.csv" --survival-reference "$inputsDir\survival_reference.csv" --fusion late_equal --patches 4096 --out "$root/late_fold0"
python -B -m pytest -q --ignore=outputs --disable-warnings -rs
```

`scripts/multiseed_survival.py` 对照本地原始名册验证每折患者、时间和事件，跨条件核对标准化 RNA、病理均值和标准差并校验直连预测。上层随机初始化对照在设备上重建相同初值，保留已有 UNI 编码。各组只输出汇总。四路 Cox 特征块等权。联合模型的直连和四路分别占标度的 2/3 和 1/3。固定直连对数风险的辅助项使用 0.12 的惩罚强度，同一训练集内拟合基线和额外项，不包含交叉拟合。所有 Cox 风险都用训练集拟合四箱截距。加权 NLL 使用原来的 0.5 删失样本权重。

独立拟合单折时 `--fusion joint` 为默认直连，`--fusion late_equal` 先独立拟合病理和 RNA 模型，取两路中心化对数风险的算术平均，再从训练结局估计四个截距。均可用 [predict_saved](../../scripts/train_direct_cox.py) 加载 `direct_cox.npz`，要求原始 RNA 基因顺序相同、WSI 采样和去补零规则相同。站点投影目前仅用于诊断。

## 结果字段

- [多种子结果](multiseed.json) 的 `summaries.replication_mean` 是两个新种子的主比较，`all_mean` 加入种子 3。`replication_ensemble` 和 `all_ensemble` 对每位患者同一训练分箱的生存曲线求均值后重新评估。集成是一套预测，故其差值数组只有一个元素。
- [站点实验](site.json) 和 [训练站点方向投影](site_projection.json) 中 `original` 为原始五折，`disjoint` 为来源站点互斥的五折。站点分组实验与原 MIIB 不能直接配对。后者的 `leave_one_out` 只含同站点可比患者对。
- [4096 预算复核](budget.json) 中 `paired_c` 的差值按直连 4096 减各列计算。独立命令的 [第 0 折](late_fold0.json) 另存模型并重载预测。
- [跨模态负对照](CROSS_PREDICTION.md) 另有完整实验约定与结果。所有条件均限当前开发数据。
