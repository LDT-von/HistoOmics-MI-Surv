# BLCA 监督引导的复核

本次训练与对照都在本机完成。所需原始材料为既有的 BLCA DSS 开发缓存、五个原始划分 CSV，以及上轮的无指导模型。患者材料、逐患者预测、日志和权重不随代码分发。

## 输入

- 需要 CUDA、支持 BF16 的 GPU 和原 [BLCA 运行环境](../blca_readout_20261213/README.md)。当前脚本从仓库根目录运行，使用现有的 Python、PyTorch、NumPy、SciPy、scikit-survival 和 threadpoolctl。
- 默认读取 `../dss_crossfold_20261206/sampled_cohort.pt` 和 `E:/SlotSPE/dataset_csv/splits/5fold/blca`。如已移动原文件，可分别传 `--archive` 和 `--splits` 指向对应目录。严格核对原始数据及划分的 SHA256。训练源码核对时允许 Git 检出造成的统一 LF 与 CRLF 变换。
- 对照使用 [上轮复核](../blca_multiseed_20261213/REPRODUCE.md) 的两个原始模型目录与两个无监督相似度约束模型目录。当前实际路径为 `outputs/dss20_s13`、`outputs/dss20_s29`、`outputs/geometry20_s13` 和 `outputs/geometry20_s29`。若需重建，沿用该文档的 `local_dss_cache.py` 训练命令，只需种子 13 与 29。评估时把 `--root` 改为这四个目录的共同父目录。
- [训练脚本](../../scripts/train_guided_blca.py) 按顺序运行十折，检查训练源文件、划分与缓存，全部完成后才写 `training.json`。新输出目录必须不存在。已有的 `outputs/guided_20261213` 可以直接用于评估。

## 命令

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$run='outputs/reproduce_guided'
python -B scripts/train_guided_blca.py --out $run
if ($LASTEXITCODE) { throw 'Training incomplete' }
python -B scripts/paired_guided_blca.py --root outputs --experiment $run --out "$run/summary.json"
if ($LASTEXITCODE) { throw 'Evaluation incomplete' }
python -B -m pytest -q test_guided_geometry_boundary.py test_paired_guided_blca.py test_multiseed_survival.py test_seed_bootstrap.py test_prognosis_guidance.py test_cls_geometry.py
```

## 结果约定

[评估脚本](../../scripts/paired_guided_blca.py) 按训练签名、患者顺序、特征、时间和事件核对三组缓存，在相同折内重拟合 Cox。每折的原始模型、相似度模型、单模态和直连等已有对照的 C 和 NLL 还需通过与 [既有汇总](../blca_multiseed_20261213/multiseed.json) 的绝对误差核对，容差为 1e-8。若迁移环境更改了数值归约，应先排查偏差。

[结果文件](summary.json) 的 `summaries.mean` 是两个训练种子和五折等权的主结果。`summaries.13` 和 `summaries.29` 是单次运行的五折汇总。`summaries.ensemble` 是先等权平均两个种子的四箱生存概率再重新评估。`folds` 仅保存折级统计、损失历史和梯度诊断。

| 字段 | 含义 |
|---|---|
| `original` | 原始 MIIB |
| `geometry` | MIIB 加投影前相似度约束 |
| `guided` | 同样的相似度约束再加训练折 DSS 辅助损失 |
| `head` | 冻结编码器后独立训练的 15 轮原生存头 |
| `four` | 以四个 CLS 为输入的正则化 Cox |
| `joint` | 四个 CLS 和原始病理统计、RNA 联合拟合 Cox |
| `residual` | 将训练折内直连风险固定，四路拟合额外风险 |
| `swap_synergy` | 联合模型中只有 Synergy 来自有监督的表示 |
| `swap_other` | 联合模型中只有 Synergy 来自无监督的相似度表示 |
| `branch_*` | 对单个 CLS 重新拟合的 Cox |

`summaries.mean.paired` 的每项为后者减前者，字段名按 `后者_minus_前者` 排列。`lower` 与 `upper` 是折内同步患者抽样的 C 差区间。`site_bootstrap` 在所有折与种子共用来源站点重采样次数，先平均种子间同一对患者的一致性得分，再计算加权差值。这里仍使用原五折，**没有把站点从训练集中留出**。`patient_nll_bootstrap` 则先对同一患者的两种子加权 NLL 差取平均，再在折内配对重采样。所有 95% 区间均为固定已拟合模型的 2000 次百分位估计。

## 追加的站点互斥实验

站点互斥时重新训练十次未经 DSS 引导的编码器。只需要相同的患者缓存。由训练脚本在本地新输出目录下生成含患者编号的 CSV。这些输入只应保留在本机。训练和评估都会按存档患者顺序重新计算站点划分，逐值核对。通过 [上次的原始输入对照](../blca_multiseed_20261213/site.json) 和 [投影对照](../blca_multiseed_20261213/site_projection.json) 检验当前环境的分折与预处理结果。

```powershell
$siteRun='outputs/reproduce_geometry_tss'
python -B scripts/site_geometry_queue.py --out $siteRun
if ($LASTEXITCODE) { throw 'Site training incomplete' }
python -B scripts/paired_site_geometry.py --experiment $siteRun --out "$siteRun/summary.json"
if ($LASTEXITCODE) { throw 'Site evaluation incomplete' }
python -B -m pytest -q test_site_geometry_queue.py test_paired_site_geometry.py test_site_projection.py
```

[站点互斥汇总](site_summary.json) 使用相同统计字段。每个验证患者的来源站点在对应训练折内完全不存在。按站点重采样时，一次抽样若使任一折没有可比患者对，则该次不计算区间。原五折与站点互斥五折的可比患者对、事件构成和分箱不同，不能直接把两张表的均值差解释为来源站点的因果作用。
