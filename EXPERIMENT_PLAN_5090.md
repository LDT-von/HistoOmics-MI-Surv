# BLCA 协同模块消融实验计划 · 5090

**状态　已同意按下表实现、审核、打包和推送。5090 训练尚未启动。**

拟在 5090 上做 BLCA DSS 的 fold 1、fold 3，每组每折 50 轮。保留 v1.0.0 基线、数据划分和已有成绩。下表记录本轮打包配置。

## 1. 八组实验

$M$ 表示完整的 $L_{\mathrm{MIIB}}$，包含旧协同相关项。$G$ 表示 $L_{\mathrm{Geometry}}$，$O$ 表示 $L_{\mathrm{Offdiag}}$，$L_0=M+G+0.25O$。$T$ 表示完整的 $L_{\mathrm{Transfer}}$。$S$ 是旧协同表征，$C$ 是新协同表征。

| 组别 | 第一阶段旧协同网络 | 第一阶段拟用目标 | 主要比较 | 我的修改意见 |
|---|---|---|---|---|
| E1 | 保留 | $M+T$ | 在 MIIB 上增加新分支 | |
| **E2** | **完全删除** | **$M_{\mathrm{W,R,F}}+T$** | 和 E1 比较，检查旧协同分支是否还有价值 | |
| E3 | 保留 | $M+G+T$ | 和 E1 比较 Geometry 的影响。MIIB 计一次 | |
| E4 | 保留 | $L_0+T$ | 和 E3 比较 Offdiag 的影响。采用完整 Transfer Loss | |
| E5 · Product Only | 保留 | $L_0+D-V$ | 保留乘积网络和跨视图学习，移除 HSIC | |
| E6 · Individual HSIC | 保留 | $L_0+T_{\mathrm{individual}}$ | 和 E5 比较各表征单独约束的作用 | |
| E7 · Joint Augmentation HSIC | 保留 | $L_0+T_{\mathrm{joint}}$ | 和 E6 比较两次增强联合约束的作用 | |
| E8 · Scale-Matched HSIC | 保留 | $L_0+T_{\mathrm{scaled}}$ | 和 E4 比较，检查核尺度是否能解释增益 | |

八组拟在冻结后统一用 $[F,W,R,C]$ 拟合原 Four 生存头。仅 E2 在第一阶段彻底删除旧协同网络。其余各组的旧协同网络仍参与第一阶段，第二阶段第四路换成 $C$。

## 2. 第 2 组具体删除什么

**已提出的要求**　彻底删除旧协同网络及其三个损失，用新协同网络和完整 Transfer Loss，保持新模块梯度隔离。

| 删除的项 | 原来约束什么 |
|---|---|
| `diversity` | 同一视图中，旧协同 $S$ 分别与病理 $W$、RNA $R$ 的余弦相似度惩罚 |
| `synergy_alignment` | $S_1$ 与另一视图的融合 $F_2$ 对齐，$S_2$ 与 $F_1$ 对齐 |
| `synergy_entropy` | 两个视图的旧协同表征 $S_1,S_2$ 的熵梯度代理项 |

保留病理 $W$、RNA $R$、融合 $F$ 的原有跨视图对齐和熵项。旧协同网络不创建、不前向、不进入冻结读出。按 E1 和 E2 的配对设计，两组都不加 Geometry 和 Offdiag，这两项不计入上面三个旧协同损失。

$$
L_{\mathrm{E2}}=
\underbrace{-\mathrm{alignment}_{W,R,F}-0.01\,\mathrm{entropy}_{W,R,F}}_{M_{\mathrm{W,R,F}}}
+L_{\mathrm{Transfer}}.
$$

**梯度隔离**　新协同网络读取停止梯度后的输入。Transfer Loss 更新新协同网络，保留的 MIIB 项更新原主干。第一阶段不使用生存时间或删失标签。第二阶段冻结编码器后才用生存标签拟合 Four 头。

**第 2 组修改意见**　______

## 3. 第 5–8 组怎样区分

$C$ 为干净输入的表征，$A,B$ 为两次随机增强的表征。$D$ 约束干净表征与增强表征的一致性，$V$ 鼓励不同患者的表征保留差异。记 $K_C,K_A,K_B$ 为对应核矩阵，$\odot$ 表示逐元素乘法。

除 E5 外，拟统一使用 $T(K)=D-V+2[\widehat{\mathrm{HSIC}}(K,K_X)+\widehat{\mathrm{HSIC}}(K,K_Y)]$，其中 $K_X,K_Y$ 分别来自病理和 RNA 输入。

| 组别 | 用于 HSIC 的核 $K$ |
|---|---|
| E1–E4 · 完整 Transfer | $K_C+K_A\odot K_B+K_C\odot K_A\odot K_B$ |
| E5 · Product Only | 不计算 HSIC 训练项，只用 $D-V$ 训练新模块 |
| E6 · Individual | $K_C+K_A+K_B$ |
| E7 · Joint Augmentation | $K_C+K_A\odot K_B$ |
| E8 · Scale-Matched | $1.5(K_C+K_A\odot K_B)$ |

E8 的 1.5 只匹配完整核的对角线尺度，不能保证梯度大小相同。有限批次的 HSIC 降低也不能单独证明提取到了纯协同信息。详细推导见 [原协同模块说明](SYNERGY_TRANSFER.md)。

## 4. 5090 运行与评分草案

- 拟沿用 v1 的双视图增强、UNI 4096、batch 16、seed 13、数据划分和 Four 评分流程。八组两折共 16 个训练任务，不访问外测。
- 每个第一阶段 epoch 保存一次编码器快照。第二阶段对每个快照分别冻结并拟合 Four 头，记录验证 C-index 和 NLL。曲线横轴是第一阶段的第 1–50 轮。Four 头采用数值优化，当前方案没有独立的 50 个生存头训练 epoch。
- 拟在 E4 的同一快照上额外用 $[F,W,R,S]$ 拟合旧四路头，和 $[F,W,R,C]$ 逐轮配对比较。该对照单独标注，保留原 v1.0.0 五折 100 轮历史成绩。
- 输出每组 fold 1、fold 3 和两折均值曲线，保留逐轮表格。分别报告固定第 50 轮、末 10 轮均值、每 5 轮选峰和逐轮选峰。两折验证结果只用于探索。

## 5. 打包与复核

- 独立分支为 `experiment/v1-synergy-transfer`。原版说明见 [BASELINE_V1.md](BASELINE_V1.md)，本分支早期五折 E100 实验见 [VARIANT.md](VARIANT.md)。
- 用 `python -B build_synergy8.py` 从固定哈希的 E100 协同迁移包构建，替换入口并添加实验队列、模型和绘图三个脚本。八组共用一个包，使用独立的输出目录。
- 包名为 `BLCA_Fold13_SynergyAblation8_B16_E50_ValEvery1.pyz`，SHA-256 为 `c78f2269533fedd8f2cd8ff6c45bcd1fa6b63554252b367002ee86e0209639a8`。
- `python -I -B test_synergy8.py --all-arms` 使用合成输入，核对全部 50 轮 E4–E8 主干权重摘要和冻结读出。队列测试见 `test_synergy8_queue.py`。合成测试不用于估计患者分数。
- 以第 50 轮两折平均验证 C-index 作为固定轮次比较建议，另列同轮 NLL、末 10 轮均值和选峰结果。主指标仍可在真实训练前确定。
