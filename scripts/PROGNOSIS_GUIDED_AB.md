# 第一阶段引入 DSS 的配对实验

问题是让训练患者的预后结局参与第一阶段，能否改善冻结表示对新患者的风险排序。正式方案 A 为 20 轮 MIIB、冻结编码器、15 轮四路 CLS 生存头。研究组 B 只改第一阶段。

## 两组如何训练

| 设置 | A | B |
|---|---|---|
| 第一阶段 20 轮 | 原始 MIIB | 原始 MIIB 加 0.1 倍训练折 DSS 损失 |
| 监督信号 | 第一阶段无结局标签 | 使用训练患者的 DSS 分箱和删失状态，沿用原加权离散危险率 NLL，alpha=0.5 |
| 第二阶段 | 冻结第 20 轮编码器，新建零初始化线性头训练 15 轮 | 丢弃临时头及其优化器状态，执行与 A 相同的第二阶段 |

B 给现有两份增强视图各取一次投影前的 Fusion、WSI、RNA、Synergy CLS。按此顺序拼接后送入同一个临时线性头，对两份视图的 DSS 损失取平均。模型每个批次仍只做一次优化器更新。临时头从零开始，沿用第一阶段 AdamW 的学习率 0.0003 和权重衰减 0.01，创建临时头时保护原随机数流。MIIB 投影器和两份增强视图沿用原实现。第二阶段在无增强的冻结特征上训练，学习率、正则、分箱和批序都与 A 一致。

0.1 是看结果前固定的实验值。本轮所有癌种共用，不调权。零初始化使辅助损失在第一次更新前传给编码器的梯度为零。实现从第二个训练步起检查，另在第 10 和第 20 轮首批检查。报告的 `ssl.prognosis_guidance.gradient_checks` 分别记录 Fusion 和 Synergy 模块的可学习 CLS 参数上，原 MIIB 梯度、加权 DSS 梯度的范数及二者之比。这里的比值只代表抽查的参数和批次。每轮 `ssl.history` 中的 `loss` 保持原 MIIB 的口径，`auxiliary_dss_nll` 和 `combined_loss` 单列。

## 服务器任务

请在现有实验分支记录当前提交号。在 UNI 的 BLCA、BRCA、COADREAD 上各跑 fold 0–4。A 复用 `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210/uni/` 下对应的 15 个原样 20+15 结果。核对运行参数、设备与软件环境，使用原折的真实 manifest 和 survival_reference。B 使用相同的初始化 seed 3、批序 seed 3、每批 8 名患者、最多 4096 个 patch，以及训练折拟合的 RNA 预处理和分箱。验证患者仅用于第二阶段评分。

每折在新的独立输出根目录下运行以下命令。把变量替换为原训练的路径、折标签及设备，OUT 必须为新目录。原 100 组队列和 5/10 轮消融继续保持停止。

```bash
HISTOOMICS_SOURCE_COMMIT="$(git rev-parse HEAD)" python -B -u scripts/train_four_cls.py \
  --manifest "$MANIFEST" --survival-reference "$SURVIVAL_REFERENCE" \
  --fold-label "$FOLD_LABEL" --pathology-features uni --device "$DEVICE" \
  --seed 3 --patches 4096 --ssl-epochs 20 --probe-epochs 15 \
  --prognosis-guided --out "$OUT"
```

每完成一折，配对核对报告里 manifest、survival_reference 和 cohort_input 的 SHA-256、训练/验证人数与事件数（训练事件数可从原参考表统计）、分箱与预算。B 应记录 `stage_one_method=miib_with_train_dss`。检查训练端辅助梯度是否有限、是否实际到达两个分支。对齐失败的折先排查并标明，不能当作合格配对。第一阶段的目标已经改变，A 与 B 的完整 SSL 损失轨迹允许分开。

## 预先约定如何判断

主结果为新生存头第 15 轮验证 Harrell C。每折同时报告第 15 轮 NLL。差值一律按 B 减 A 计算，C 越高越好，NLL 越低越好。逐折列出 A、B、两个差值；每癌种列五折平均差及改善折数，再把三个癌种等权平均。验证峰值只用于解释训练过程。

作为进入下一轮的实用标准，预先约定三癌种等权平均 ΔC 至少 +0.01、至少两个癌种的平均 ΔC 为正，且等权平均 ΔNLL 不大于 0。若 C 和 NLL 给出不同方向，按癌种报告权衡。这些门槛用于决定是否值得花算力复核，没有统计显著性含义。

这三个癌种都参与过前期诊断。若达到标准，再把同一规则锁定到此前未用于本设计的 LUSC / UNI，独立训练和验证 A/B。首批仅做上述 15 个 B。

若要追问引导是否增强了 Synergy 的增量预测价值，分别在 A、B 的冻结编码器上拟合三路（Fusion、WSI、RNA）、三路加 Synergy、三路加重复 Fusion 三种头。按折比较 (B 四路 C − B 三路 C) − (A 四路 C − A 三路 C)，并对比真实第四路和重复第四路。NLL 同列。它衡量读出这条分支带来的增益；正式估计共有、独有和协同各占多少 bit 还需要指定信息分解定义与结局。
