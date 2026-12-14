# UNI BLCA DSS 五折 · 只比较第二阶段四路和 Single Fusion

在 5090 上执行。旧配对、头比较、分支解释均已结束。只用 seed 13，fold 0–4。保留原目录的分箱修复和历史报告，不 pull、不覆盖。确认无重复任务、GPU 0 空闲，核对下方 SHA 与交接指定提交一致后，在新副本预检。预检通过后直接运行并监控至五折结束。若用户仅要求预检则停在预检。

```bash
set -euo pipefail
cd /data1/HistoOmics-5090-pair
git fetch --no-tags origin refs/heads/explore/regularized-survival-readout
REV=$(git rev-parse FETCH_HEAD)
printf '%s\n' "$REV"
nvidia-smi
RUN_DIR=$(mktemp -d /data1/HistoOmics-two.XXXXXXXX)
git archive "$REV" | tar -x -C "$RUN_DIR"
cd "$RUN_DIR"
pwd
PY=/data1/venv_cu128/bin/python
"$PY" -B -u scripts/blca_two_heads.py --preflight
"$PY" -B -u scripts/blca_two_heads.py --run | tee training.log
```

- 预检检查原队列输入哈希、DSS、训练折分箱、验证集合互斥且覆盖队列。正式运行另查实际载入的特征指纹、人数和事件数。只使用 train/val，禁止外测。
- 每折从头训练一次完整双视图真实配对 MIIB，保留四路和几何损失权重 1。沿用首袋与中间袋策略，每袋最多 256 个真实 patch。只在训练集估计 RNA 标准化。AdamW 初始学习率 0.0003。训练总损失按患者加权，EMA 新值权重 0.3，改善超过 0.001 才更新最佳权重。连续 4、8 轮无改善各减半学习率，最低 1e-6。至少训练 20 轮，连续 12 轮无改善判为平台，最多 60 轮。平台仅描述训练损失。
- 加载该折最佳 EMA 检查点并冻结，一次提取首袋特征。four 使用 Fusion、WSI、RNA、Synergy 四个 CLS，single_fusion 只使用同一 Fusion CLS。两者均采用之前 independent 的四箱独立线性离散危险头，alpha 0.5。每块训练集中心化后平均平方范数归一至 0.25，截距免罚，斜率 ridge 0.0075。两组 Fusion 尺度一致。无额外预测头、错配或原始 RNA 旁路。
- 全批 L-BFGS-B 最多 300 步，以训练正则目标最低步计分。最大绝对梯度 ≤ 1e-7 才标记收敛。每步验证指标在拟合结束后计算，禁止根据验证 C 选轮。两阶段均保存 best/last。旧版固定 20+15 的分数只作历史背景。

输出位于 `/data1/decur_runs/MIIB_TWO_HEADS_5090_uni/blca/`。运行时日志在独立副本 training.log，各折临时目录成功后改名为 fold0 至 fold4。重启同一命令会校验并跳过完整折，未完成折从头重跑，保留旧临时目录。代码或数据改变时用新的 --out。模型、RNA 统计量、抽样数组和原始数据留在服务器。

回传 summary.json 的每折 C、NLL、四路减单 Fusion 差值、均值 ± 样本标准差、配对 ΔC 的 95% 区间、ssl_limit 和 heads_above_tolerance，以及每折最佳轮、实际步数、梯度和耗时。区间采用折内配对患者重采样 2000 次，固定预测，不含重新训练方差。只有五折齐全才报告总均。C 越大越好，NLL 越小越好。该比较衡量额外三个 CLS 的联合预测增益，不能单独证明 Synergy 的作用或生物学机制。
