# 复现病理覆盖与计数实验

从子仓库根目录开始，使用与[前次实验](../blca_bagging_20261213/REPRODUCE.md)相同的本地 Python、PyTorch、真实 UNI 文件、BLCA 开发清单、RNA 归档与 20 个已有几何约束编码器。还需要该实验的私有分袋工作目录和 `manifest.json`，默认示例为 `outputs/miib_subbags_20261213`。整个流程不更新网络权重，默认只使用本机 CUDA 设备 0。患者缓存、模型和派生向量保留在本机。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$m="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\manifest.csv"
$b='outputs/miib_subbags_20261213'
$f='outputs/repro_patch_mass'
python -B -m pytest -q test_miib_mass.py test_paired_patch_mass.py test_patch_mass_sites.py
if ($LASTEXITCODE) { throw 'Synthetic checks failed' }
python -B -u scripts/patch_mass_features.py --manifest $m --bags $b --out $f
if ($LASTEXITCODE) { throw 'Feature extraction incomplete' }
python -B -u scripts/paired_patch_mass.py --bags $b --features $f --out "$f/summary.json"
if ($LASTEXITCODE) { throw 'Evaluation incomplete' }
python -B -u scripts/paired_patch_mass.py --bags $b --features $f --site-diagnostic --out "$f/sites.json"
if ($LASTEXITCODE) { throw 'Site diagnostic incomplete' }
```

- [注意力实现](../../scripts/miib_mass.py)将同一组 Q、K、V 复用于原 softmax 与调整后的 softmax，避免重复计算投影。只更新病理键对应的 logits，CLS 和 RNA 的权重仍随归一化分母联动。支持纯病理分支。主计算的注意力以 FP32 进行，后续逐 token MLP 沿用 BF16 自动混合精度。
- [特征提取](../../scripts/patch_mass_features.py)逐人核对首袋和既有 K，再用各折自己的 RNA 变换和冻结权重提取四组表示。抽取清单中首位 K=16 的患者，在全部 20 个模型的三个分支上做不带自动混合精度的独立前向，检查重复 16 次与 logit 偏移等价。该抽查仅为数值核验。清单中的 `validation_mass` 只统计该模型的验证患者。每个数组元素顺序为 CLS、病理、RNA。`both_modalities_above_1pct` 记录病理和 RNA 各占 1% 以上的患者与头组合比例，用于描述分布，不影响模型。
- [评估脚本](../../scripts/paired_patch_mass.py)核对训练源文件及已派生表示的 SHA256、患者顺序、标签、单模态与原始对照。已有本次 `outputs/patch_mass_20261213` 时可仅复跑最后一步，将 `--features` 指向该目录并给出新的输出文件。新提取须另用空路径。前向成功后才会写入最终 `manifest.json`。
- 读出字段 `first / repeat / neutral / whole` 分别对应[方案](PROTOCOL.md)的 A / B / C / D。`four` 只使用四个 CLS，`joint` 还使用原首袋病理均值、标准差和 RNA。`fixed_` 固定 A 的生存头，仅换入新表示，其余读出逐折重新拟合。`large_` 使用同一套 256K 行病理直连统计。`large_neutral` 和 `large_whole` 均为联合读出。单模态、直连和等权晚融合定义沿用[前次说明](../blca_bagging_20261213/REPRODUCE.md)。
- `original` 为原始分折，`disjoint` 为站点互斥。主表使用 `summaries.mean.macro`。另保留各随机种子、平均两条生存曲线的集成结果和全部折级指标。`paired` 按后者减前者命名。患者和站点抽样均跨种子同步。`validation_stability` 记录同一训练折 A 头的风险变化，RMS 为验证患者对数风险差的均方根，相对 RMS 除以 A 的对数风险标准差。先在折内统计，再按折与种子等权。
- A 在一个患者一个袋上计算，与上次的 `cached` 对照逐值相同。上次另有合批计算的 `first`，BF16 舍入使两者的 NLL 有微小差异。此处按相同计算路径核对单患者缓存、整袋和全部简单对照，C 和 NLL 的绝对容差均为 1e−8。
- [站点复核](../../scripts/patch_mass_sites.py)使用原有的站点对矩阵，分别提取对角与非对角部分。核对每折贡献相加后恢复 Harrell C 差，容差 1e−12。仅在验证集删去一个站点重新统计，训练样本和头不随之改变。

在基点 `7237129` 上实施。直接从相同私有特征重跑主分析，JSON 逐字节一致。全量测试 `python -B -m pytest -q --ignore=outputs --disable-warnings -rs` 共 288 项通过，3 项因缺少参考仓库跳过，137 条警告。
