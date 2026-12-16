# BLCA 五折服务器执行提示词

请在 Linux RTX 5090 32 GB 服务器上执行一次 BLCA_5Fold_Shared4096_B16_E100，先预检再正式训练，持续监测到五折结束。从 GitHub 取得下方指定的训练包，直接运行。保留已有仓库、旧实验、未提交的分箱兼容修改和运行中的任务。无需切换分支或启动其他入口。

## 固定实验

使用原始 UNI / BLCA / DSS Fold 0–4，初始化 seed 13，患者顺序种子 3。每折从头预训练，不加载旧实验的编码器。每轮每位患者从全部切片均匀无放回抽一次，最多 4096 个 Patch，少于上限全取。两个视图共享相同行号和顺序，分别对原始 UNI 特征和训练折标准化后的 RNA 独立加入标准差 0.20 的高斯噪声。禁用聚类和第二组抽样。

每轮打乱后分 19 批，每人恰好一次。前 18 批各 16 人，303、304、305 名训练患者对应末批 15、16、17 人。病理池化每组 4 人并启用梯度检查点，BatchNorm、MIIB 和几何损失都使用当批全部患者。保留原始几何项及权重 0.25 的 offdiag 项。AdamW 初始学习率 0.0003，权重衰减 0.01，BF16 混合精度，显式注意力仍为 FP32。最多 100 轮，第 20 轮起记录训练损失 EMA 最低点。满足原稳定判据时采用当轮，否则采用本折训练 EMA 最低的检查点。固定监测和生存阶段使用每人最多 4096 行等间距特征。冻结后只拟合一个可分解 Four CLS 生存头，在训练折内进行事件分层四折选参。原验证集只用于最终评分，禁止外测、挑折或根据验证分数改配置。

## 执行顺序

1. 检查磁盘空间和 GPU 0 占用，检查同名任务与 /data1/decur_runs/.blca234.lock。若已有同名任务，接管日志监测即可。若其他任务占用，等待释放，不杀进程、不删锁、不并发抢卡。缺文件或哈希不符时报告并停止。
2. 在 Bash 中执行以下预检。依赖已配置的 /data1/venv_cu128 环境与原始 HISTOOMICS_10CANCER_5FOLD_20261210 和 MULTICANCER_5FOLD_INPUTS 数据。检查五折人数、Patch、Batch、seed、共享索引和输出目录。如每折 304 人训练，应为每轮 19 次更新。预检只检查清单、标签、分箱和已有结果。正式训练前程序还会逐折校验输入内容指纹。

~~~bash
set -euo pipefail
umask 077
REPO=/data1/HistoOmics-5090-pair
BRANCH=explore/blca5-shared4096-b16
git -C "$REPO" fetch --no-tags origin "refs/heads/$BRANCH"
REV=$(git -C "$REPO" rev-parse FETCH_HEAD)
echo "$REV"
if [[ -n "${EXPECTED_REV:-}" ]]; then test "$REV" = "$EXPECTED_REV"; fi
RUN_DIR=$(mktemp -d /data1/BLCA5Shared.XXXXXXXX)
FILE=BLCA_5Fold_Shared4096_B16_E100.pyz
APP="$RUN_DIR/$FILE"
git -C "$REPO" show "$REV:$FILE" > "$APP"
echo "$APP"
PY=/data1/venv_cu128/bin/python
echo "353ecaaaddf0977bc300bd8ccf8bc597ce954db02d872d7e65406e5ee6dbece7  $APP" | sha256sum -c -
nvidia-smi
df -h /data1
"$PY" -I -B -u "$APP" --preflight
~~~

3. 在同一 Bash 会话保留 APP 和 PY 变量，预检通过后直接运行，使用可跨 SSH 断线保持的终端会话，记录真实退出状态。每折要求至少 25 GiB 空闲显存。程序使用全局互斥锁，每折先以本折最大批量对应的最长训练袋做一次完整显存试跑，丢弃状态并重新初始化。启动后核对首折峰值显存和每轮更新数，第一折结束后更新剩余时间估计。

~~~bash
set -euo pipefail
umask 077
cd /data1
CUDA_VISIBLE_DEVICES=0 "$PY" -I -B -u "$APP" --run 2>&1 | tee -a /data1/BLCA_5Fold_Shared4096_B16_E100.log
~~~

4. 如果中断，保留现场。再次执行同一命令会核对已完成折并跳过，从头重跑未完成折。遇到 OOM、数据不匹配或数值异常，报告脱敏错误、失败折和峰值，不得自行降 Batch、Patch 或更改验证划分。无须导出或上传患者 ID、预测文件、原始数据、特征或权重。
5. 确认成功退出并核对 /data1/decur_runs/BLCA_5Fold_Shared4096_B16_E100/summary.json。回传逐折训练人数、验证人数及事件数、实际轮数、选中轮次、停止原因、更新数、峰值显存、耗时、Four 的 factor 与 alpha、C-index 和 NLL。汇报五折等权均值、样本标准差和 0.68 减去宏均值 C。与旧三折比较时只取同一 Fold 2、3、4，并注明批量、采样机制同时变化。禁止把五折均值与旧三折均值直接相减作为增益。
