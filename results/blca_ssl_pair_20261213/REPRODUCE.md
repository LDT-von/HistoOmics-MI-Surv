# 训练折内配对干预复现

本次代码基点为 `afe6c68`。仅使用已有本机授权开发输入和 RTX 3060 Laptop。需要[双袋训练](../blca_region_views_20261213/REPRODUCE.md)的 20 个真实训练检查点、`regions.pt` 和清单，以及[相同预算大袋](../blca_coverage_20261213/REPRODUCE.md)归档和[分支对照](../blca_pairing_20261213/README.md)汇总。所有原始患者文件、个体表示、权重、逐患者预测和训练目录保留在本机。以下命令从子仓库根目录串行执行。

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
$o='outputs/repro_ssl_pair'
$z='outputs/repro_ssl_pair_features'
python -B -m pytest -q test_ssl_pair_control.py test_ssl_matching.py test_paired_ssl_control.py
if ($LASTEXITCODE) { throw 'Synthetic tests failed' }
python -B -u scripts/train_ssl_control.py --experiment $r --out $o
if ($LASTEXITCODE) { throw 'Incomplete training' }
python -B -u scripts/ssl_control_features.py --manifest $m --bags $b --experiment $r --mass $v --features $f --trained $o --out $z
if ($LASTEXITCODE) { throw 'Incomplete paired feature extraction' }
python -B -u scripts/paired_ssl_control.py --bags $b --experiment $r --mass $v --features $f --trained $o --control-features $z --out "$o/summary.json"
if ($LASTEXITCODE) { throw 'Scoring failed' }
```

## 训练与数值校验

- [训练干预](../../scripts/ssl_pair_control.py)在单进程临时上下文中更换自监督阶段的训练字典。仅传入两组原病理袋和按供体行号重新排列的训练 RNA，不向自监督损失传入结局。实际调用两次病理增强时用同一份 RNA 对应关系。几何约束的干净输入也遵循该对应关系。进入冻结生存头前，恢复原来的训练字典和真实 RNA。异常退出后恢复函数。该上下文仅供当前单进程实验。
- [训练程序](../../scripts/train_ssl_control.py)在每折训练集上先复现原始 RNA 变换，随后重训。主种子分别是 13、29，训练批次顺序种子为 3，20 轮自监督、15 轮首袋诊断头。第一项恒等置换对照核对原五折第 0 折种子 13 的完整自监督历史、四路表示、额外视图、模型与探针参数、验证 logits 等。实际耗时排除在数值比较之外。训练因意外中断后可向同一目录续跑，只跳过代码、训练引用、映射和结果哈希均通过的完整折。存在无标记的输出时程序拒绝覆盖。若已生成 `training.json`，直接运行提取或评估。
- [特征提取](../../scripts/ssl_control_features.py)仅将患者自己的真实配对送入冻结模型。每人按既有次序取 K 个完整的 256 行病理袋，K 最高 16，病理注意力 logits 减 log K。重新核对每位患者行数、均值、标准差、第二袋、额外视图、首袋重放、RNA 分支和单袋等价性。每个验证样本额外核验未经计数修正的整袋前向与原模型输出逐值一致。重新提取时需用新目录。
- [生存评价](../../scripts/paired_ssl_control.py)在两种输入预算上对真实和错配自监督模型使用同一训练折和读出。按原协议以训练折估计时间分箱、特征中心、固定正则化 Cox 和四个截距。以原配对完整联合、单模态、直连、晚融合及相关历史读出逐折检查 C 与 NLL，绝对容差 1e−8。无 MIIB 的四个对照在更换种子或预训练方式后要求预测完全相同。完整联合中四路表示占特征块预算的三分之一，原始双模态输入占三分之二，岭系数固定为 0.03。
- [同站点配对诊断](../../scripts/ssl_matching.py)与生存评价分开。训练好的共享投影头以 CPU FP32 推理，读取冻结的训练期归一化统计。对验证患者的两个专用向量做余弦匹配，不训练额外识别器。配对计数与生存可比患者对数定义不同，不将这些患者对视为独立样本。

## 结果字段

`original` 与 `disjoint` 对应同一批患者的原始与站点互斥五折。`large` 为 256K 行的主比较，`small` 为 256 行的补充。以下字段在两种预算下分别提供。

| 字段 | 含义 |
|---|---|
| `folds` | 本折验证人数、事件数、训练人数、实际错配人数及各方法分数 |
| `summaries.mean.macro` | 折与种子等权的 C 和加权 NLL。单种子、平均生存曲线的集成结果另列 |
| `summaries.mean.paired` | 真实配对预训练减错配预训练，或方法减简单对照，含折、种子和重采样范围 |
| `sites` | 同站点和跨站点生存可比对的贡献，逐站点删除敏感性 |
| `matching.pre`、`matching.post` | 投影前、投影后匹配率与余弦差，含按站点同步抽样的差值区间 |

`matched` 指真实配对预训练，`control` 指自监督阶段在站点内错配，两者的生存训练与验证配对均真实。`joint` 为原始输入加四路 CLS，`four` 仅用四路 CLS，`branch_late` 为模态专用 CLS 加各自原始输入后独立拟合，`branch_joint` 对同样五个特征块联合拟合。原始信号对照为 `wsi`、`rna`、`direct` 与 `late`。
