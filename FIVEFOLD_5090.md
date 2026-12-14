# 5090 上的 UNI BLCA DSS 五折实验

仅运行 `scripts/blca_two_heads.py`。每折从头训练一次完整 MIIB，第二阶段比较四路和单 Fusion，共 5 个共享编码器和 10 个生存头。固定 fold 0–4、初始化种子 13 和原始患者顺序打乱种子 3。禁用错配、其他模型、其他癌种和外测。旧配对、头比较、解释实验和 V1 单独留存。

## 运行

在 5090 上确认 GPU 0 空闲、无同名任务。检查 `/data1/decur_runs/MIIB_TWO_HEADS_V2_5090_uni/blca/` 是否已有结果。保留原仓库的未提交分箱修复。只 fetch，禁止在原仓库中 pull、checkout 或清理。把交接消息的完整 40 位提交号放入环境变量 `EXPECTED_REV`，核对一致才导出。若用户只要求预检，到预检即停。

```bash
set -euo pipefail
cd /data1/HistoOmics-5090-pair
git fetch --no-tags origin refs/heads/explore/regularized-survival-readout
REV=$(git rev-parse FETCH_HEAD)
printf '%s\n' "$REV"
test "$REV" = "${EXPECTED_REV:?Set EXPECTED_REV from the handoff}"
RUN_DIR=$(mktemp -d /data1/HistoOmics-two-v2.XXXXXXXX)
git archive "$REV" | tar -x -C "$RUN_DIR"
cd "$RUN_DIR"
pwd
PY=/data1/venv_cu128/bin/python
"$PY" -B -u scripts/blca_two_heads.py --preflight
```

预检通过且用户要求正式运行时，在同一目录和环境直接启动一次并监控至完成。正常结束后再用只读预检复核结果。

```bash
nvidia-smi
"$PY" -B -u scripts/blca_two_heads.py --run | tee -a training.log
"$PY" -B -u scripts/blca_two_heads.py --preflight
```

预检核对原始队列、输入文件哈希、训练折分箱和验证集互斥覆盖，校验既有 V2 折报告及文件。正式运行加载实际特征时核对队列指纹、人数、事件数。仅用 train 和 val。RNA 缩放、分箱、所有参数与停止规则仅使用训练折。既有折通过校验后直接复用。

## 第一阶段稳定性

本次给 `miib_loss` 新增可选分量记录，默认调用仍返回原损失，代码指纹会变化。复现 V1 及更早实验请使用各自原始提交，勿混用检查点或更改校验值。

保留真实配对的双视图 MIIB 和权重 1 的几何损失。病理采用首袋和中间袋，每袋至多 256 个真实 patch，只有一袋时两个视图共享底层 patch。每轮记录优化步数、学习率、总损失、对齐、协同对齐、多样性、两项熵代理量、几何损失和梯度范数。

- 每轮结束固定训练折分组和扰动重测总损失 `fixed_train_loss`，计算 EMA（新值权重 0.3）。使用相同的训练批统计量计算方式，测后恢复随机数状态和 BatchNorm 缓冲区。无反向传播或参数更新。另取训练折按位置均匀选取的至多 16 人，计算固定干净首袋的四路 CLS 方差和漂移。
- 第 20 轮起保存最低 EMA 权重。EMA 相对上次显著改善点下降超过 0.001 才重置等待计数。AdamW 初始学习率 0.0003，等待 4、8 轮以及第 60、75、90 轮末各减半，同轮最多一次，最低 0.000001。
- 至少等待 12 轮，最早第 32 轮才可能提前停止。最近 12 轮 EMA 线性拟合首尾变化绝对值 ≤ 0.005、极差 ≤ 0.015、复测损失标准差 ≤ 0.02、当前 EMA 高出最佳值 ≤ 0.01。四路当前方差均须大于 1e-10。每路按患者中心化后，相对上轮和 12 轮前的变化均须 ≤ 5%，变化量为差矩阵的 Frobenius 范数除以两矩阵范数均值。
- 同时通过时记为 `stable`，冻结通过检查的当前轮。上限 100 轮，未通过记为 `max_epochs`，冻结第 20 轮起最低 EMA 轮。两者都保存 best 和 last。以上是预设的训练稳定性判据，不能证明数学收敛或验证集表现最佳。

## 第二阶段与汇总

从同一冻结模型一次提取训练和验证首袋的投影前 CLS。四路按 Fusion、WSI、RNA、Synergy 拼接，单 Fusion 只取相同张量的第一块。两组都是四箱独立线性离散危险头，alpha 0.5，截距免罚，ridge 0.0075。训练均值中心化后，两组总平均平方范数统一为 1。四路每块为 0.25，单 Fusion 为 1。单 Fusion 缩放相对 V1 加倍，避免四路完全重复时获得四倍的正则化优势。真实特征相关性仍会影响有效收缩。

全批 L-BFGS-B 至多 300 步，必须成功退出，终点及重算的最大绝对梯度均 ≤ 1e-7，且终点目标与最低接受值相差不超过 1e-12。零步仅允许已满足条件的初值。best 和 last 均保存通过检查的终点。每步验证指标在拟合结束后计算。禁止用验证 C 选轮。

- 每折临时目录成功后改名为 fold0 至 fold4。每折 `report.sha256` 校验报告，报告内的文件哈希校验权重、历史、缩放器及抽样数组。用于发现意外改动，非数字签名。已有总表须与重新汇总一致。中断后同一提交和同一输出目录重启，未完成折从头重跑。遇到校验失败不得覆盖旧文件。
- 生存头失败或非有限数值会中止，训练异常记录在临时目录 `failure.json`。禁止把失败折当作 0.5，禁止少折平均。五折完整后写 `summary.json`。有任意编码器达到上限仍未稳定时，整份结果标记 `descriptive_only`，列出 `ssl_limit`。其余为 `all_stable`。
- 回传各折 C、NLL、四路减单 Fusion 的差值、五折均值 ± 样本标准差、ΔC 的条件 95% 区间及有效抽样次数。另报每折 `ssl.stop`、`epochs`、`best_epoch`、`selected_epoch`、`final`、优化步数、梯度和耗时。保留全部原始数据、检查点及逐患者信息在服务器，不提交或上传。
- 折内配对患者重采样 2000 次，等权平均折内 ΔC，固定预测，不含重训不确定性。此前第 0 折参与方法探索，五折为开发集比较。只能解释这两种读出的预测差异，无法单独证明 Synergy 或生物机制。
