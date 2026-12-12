# 病理双视图实验复现

在子仓库根目录执行，使用与[前次覆盖实验](../blca_patch_mass_20261213/REPRODUCE.md)相同的本机 Python、PyTorch、CUDA 和 BF16 环境。基点为 `5dc222f`。默认读取 `../dss_crossfold_20261206/sampled_cohort.pt`、原 SlotSPE BLCA 划分、原五折和来源站点互斥五折各自种子 13、29 的几何约束编码器。各输入及对照目录参数与[交互实验](../blca_interaction_20261213/REPRODUCE.md)相同。另需本地真实 UNI 特征和[分袋实验](../blca_bagging_20261213/REPRODUCE.md)生成的 `manifest.json` 与 `stats.pt`，用于核对取样。清单、逐患者表示、预测和模型权重均留在本机。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$m="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\manifest.csv"
$b='outputs/miib_subbags_20261213'
$r='outputs/repro_region_views'
python -B -m pytest -q test_region_views.py test_paired_region_views.py test_region_intervals.py
if ($LASTEXITCODE) { throw 'Synthetic checks failed' }
python -B -u scripts/train_region_views.py --manifest $m --bags $b --out $r
if ($LASTEXITCODE) { throw 'Training incomplete' }
python -B scripts/audit_region_rows.py --experiment $r --out "$r/rows.json"
if ($LASTEXITCODE) { throw 'Feature audit failed' }
python -B -u scripts/paired_region_views.py --experiment $r --analysis stability --out "$r/stability.json"
if ($LASTEXITCODE) { throw 'Stability analysis incomplete' }
python -B -u scripts/paired_region_views.py --experiment $r --analysis survival --out "$r/summary.json"
if ($LASTEXITCODE) { throw 'Survival analysis incomplete' }
python -B -u scripts/paired_region_views.py --experiment $r --analysis sensitivity --out "$r/sensitivity.json"
if ($LASTEXITCODE) { throw 'Sensitivity analysis incomplete' }
```

本次私有工作目录为 `outputs/region_views_20261213`。若已有完成标记 `training.json`，无需重新训练，在其余命令中换成实际路径并指定新的输出 JSON。训练脚本会拒绝覆盖已结束的任务。中断后同一目录只跳过训练源码、输入、原检查点及候选文件哈希全部匹配的完整折。有未验证的残缺文件时应保留现场，使用新目录。原工程默认训练入口保持不变。

## 程序核对

- [取样与训练](../../scripts/train_region_views.py)严格复用前次每人等距取样位置，按清单核对原始首袋逐值相同。用每折训练 RNA 检查变换。每折固定首袋训练离散头和验证，额外取样仅在编码器冻结后独立推理。共用同一批验证患者的两袋输入分别计算新旧编码器输出。
- [第二视图替换](../../scripts/region_views.py)只在单进程自监督训练的临时上下文内工作。两次视图都必须被读取，原几何目标仍对首袋计算。无梯度及验证路径不接收第二袋。重复首袋时，用合成数据检验两次视图、随机数状态、完整训练历史、模型和探针输出与基线一致。实测更换第二袋可改变参数。合成测试也覆盖异常退出后的恢复。
- [重复向量检查](../../scripts/audit_region_rows.py)在 float32 中把带符号零归一后按行比较哈希，只保留汇总，不导出哈希列表。跳过未用的占位行和单袋患者的显式回退副本。不同向量不能证明组织空间独立。
- [稳定性分析](../../scripts/region_stability.py)只使用训练结局拟合首袋生存头。固定患者间比较的两次额外视图数量，使用同一训练折估计的变换。风险是四箱共享的线性部分。相对 RMS 越小表示两次取袋的风险越接近。每个分支同时报告两视图患者内的向量 RMS 差、跨患者不同配对的每维 RMS 距离及有效秩。跨患者距离等于两次视图各自所有不同患者对每维平方距离的均值再开方。有效秩使用每次视图的中心化 Gram 矩阵，迹的平方除以各元素平方和，再平均两次结果。
- [稳定性区间](../../scripts/region_intervals.py)每次以折内患者或全局站点为单位，同步重采样两种方法、两个种子和两个视图，按每个样本重新计算 RMS 与标准差。任一折无法计算则该次无效。只报告 2000 次抽样中有效部分的百分位区间。
- [配对读出](../../scripts/paired_region_views.py)独立支持 `stability`、`survival` 和追加的 `sensitivity` 分析。核对原始输入、模型、步数、RNA 单路和额外视图的患者顺序。验证首袋离散探针重放。对既有读出逐折核对前次指标，C 和 NLL 绝对误差不超过 1e−8。每折仅在训练患者拟合 Cox 和分箱，站点标签不进入预测。追加核对的统计口径见[补充说明](SENSITIVITY.md)。

两份主要评估从同一批私有检查点独立重跑，稳定性与生存结果的 JSON 各自逐字节一致。没有重复训练。全量测试 `python -B -m pytest -q --ignore=outputs --disable-warnings -rs` 得到 327 项通过，3 项因缺少参考仓库跳过，137 条警告。

## 结果索引

`original` 与 `disjoint` 为原始五折、站点互斥五折。主结果使用 `summaries.mean`，每种子、每折等权。另列种子 13、29。生存结果中的 `ensemble` 先平均两个种子的生存曲线再评价。稳定性结果中的 `intervals` 配对差和生存结果中的 `paired` 差值均为候选减参照。患者、站点区间条件于已有模型、患者划分和选定区域，不含重训、重新取样或历次开发的不确定性。

`geometry` 是原始同袋两次增强，`region` 是不同袋增强。`head` 为第 15 轮原离散头，`four` 为四个投影前 CLS 的 Cox，`joint` 为四路和首袋病理统计、RNA 输入联合 Cox，`residual` 为固定直连对数风险后拟合的四路残差。其他单模态及简单融合对照见[上一轮说明](../blca_guidance_20261213/REPRODUCE.md)。
