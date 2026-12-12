# 复核输入与实验命令

本地实验在子仓库根目录执行。沿用 [直连基线的输入](../blca_readout_20261213/README.md)，本机既有开发队列缓存和五折划分不随源码包分发。每条命令使用新的输出目录或文件。所有 `outputs/` 下的患者数据、模型与预测只留在本机。

```powershell
$env:PYTHONUTF8='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'

# old 是原先的 20+15 结果，本机现存的旧路径为 outputs/dss20_s3
$old='outputs/repro_old20'
$new='outputs/repro_geo20'
python -B scripts/local_dss_cache.py --out $old
python -B scripts/local_dss_cache.py --out $new --geometry-weight 1 --seed 3
python -B scripts/compare_survival_readouts.py --cache $new --out outputs/repro_geo_scores
python -B scripts/paired_pretraining.py --before $old --after $new --out outputs/repro_paired.json
python -B scripts/residual_gain.py --cache $old --out outputs/repro_offset_old
python -B scripts/residual_gain.py --cache $new --out outputs/repro_offset_new
$genes="$env:USERPROFILE\Desktop\DeCUR-main\tmp\blca_routed_local_20261130\inputs\genes.txt"
$gmt='E:\CVPR2026\Related-2026-Code\ICLR2026_HistoPrism\data\Gene_Ontology\h.all.v2025.1.Hs.symbols.gmt'
python -B scripts/structured_survival.py --cache $old --genes $genes --gmt $gmt --out outputs/repro_structured_old.json
python -B scripts/structured_survival.py --cache $new --genes $genes --gmt $gmt --out outputs/repro_structured_new.json
python -B -m pytest --ignore=outputs -q
```

核对旧、新缓存时，程序逐折比较患者顺序、事件、时间、标准化 RNA、WSI 均值与标准差，并要求直接分支预测完全一致。两个缓存必须来自相同的开发队列。结构特征对照固定本地基因顺序与 GMT 哈希。每折仅从训练患者等距取 32 个病理 patch 拟合 16 个聚类中心，再用该折中心将所有患者各自的 256 个 patch 编为开方后的频率。通路特征是截断标准化 RNA 在 50 个 Hallmark 基因集中的均值。组合权重见 [structured_survival.py](../../scripts/structured_survival.py)。

## 服务器可选训练

下列命令只示范一折。新损失需要从头预训练才能生效。原训练入口不传 `--geometry-weight` 时权重为零。使用与原组相同的 manifest 和 survival_reference，独立保存新组。不要用不同患者名册的服务器分数替代配对结果。

```bash
FOLD=/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0
RUN=/data1/decur_runs/MIIB_GEOMETRY_20261213/blca_fold0/uni
python -B scripts/train_four_cls.py --manifest "$FOLD/manifest.csv" \
  --survival-reference "$FOLD/survival_reference.csv" --fold-label blca_fold0 \
  --pathology-features uni --seed 3 --geometry-weight 1 --out "$RUN"
python -B scripts/replay_survival_queue.py --single --runs "$RUN" --inputs "$FOLD" \
  --out /data1/decur_runs/MIIB_GEOMETRY_F0_REPLAY_20261213
```

五折全部完成后，批量回放沿用 [原回放命令](../blca_readout_20261213/README.md)，把 `--runs` 指向新组根目录，指定对应癌种并加 `--geometry-weight 1`。批量入口拒绝混合不同预训练配置。单折回放按该报告与检查点校验权重，允许小规模输入验证。
