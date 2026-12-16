# BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer

**实验问题**　保持 v1 的双视图自监督学习和 Four 生存头，冻结后将原协同表征 S 换成联合泄漏约束下的协同表征 C，BLCA 五折验证 C-index 能否提高？

已完成本地打包和合成验证。未运行真实患者实验，未读取外测，未发布。没有本版本的患者 C-index 或 NLL。旧 E100、E300 和早期单折原型的分数不用于估计本版本的增益。

## 独立副本

- 从标签 `histoomics-mi-surv-v1.0.0` 使用 `python -X utf8 -B new_variant.py synergy-transfer` 创建。标签对应提交 `f576a4dba150c9f1e7761d32a1e9fbd339afc61f`，训练源码见 [BASELINE_V1.md](BASELINE_V1.md)。
- Git 根目录为 `E:\HistoOmics-MI-Surv\variants\v1-synergy-transfer`，分支为 `experiment/v1-synergy-transfer`，无远端。后续只在本副本工作，不重复创建版本。
- 新包为 [BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer.pyz](BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer.pyz)，SHA256 为 `d5be1bfe183920b3097272bb08a1b951d87c35a16a8bf823e05f3676f431ff62`。
- 原始 ValPeak5 包 SHA256 为 `170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12`，副本内的这份文件仅供校验清单和隔离的合成对照使用。

## 相对 v1.0.0 的所有变化

| 文件 | 改动 |
|---|---|
| [scripts/synergy_transfer.py](scripts/synergy_transfer.py) | 独立引入上次实现的两个注意力因子池化器、归一化乘积、固定参考核和联合 HSIC 损失。与工作区原型的同名模块逐字节一致。 |
| [comparison_miib.py](comparison_miib.py) | 可选返回本次增强已生成的 token，抽出干净第四路接口。原 MIIB 损失和原协同 Transformer 保留。 |
| [scripts/region_views.py](scripts/region_views.py) | 透传返回 token 的选项。仍只消费两个视图。 |
| [scripts/shared4096.py](scripts/shared4096.py) | 注册交互模块，隔离初始化与反向梯度，复用固定干净输入，记录新增损失及梯度。冻结时第四路使用 C。新实验名、输出目录与严格快照校验。 |
| [build_shared4096.py](build_shared4096.py) | 按受保护包的清单构建，限制输出名及目录，核对额外文件和允许的差异。 |
| [test_shared4096.py](test_shared4096.py) | 验证包内容、原梯度路径、新梯度、参考核、联合泄漏反例、100 轮主干一致性、冻结预测重放及合成 CUDA。 |
| [compare_v1.py](compare_v1.py) 与 [test_compare_v1.py](test_compare_v1.py) | 训练结束后只读对比两套同口径报告，异常时拒绝比较。两者均不进入训练包。 |
| 本文件、[数学说明](SYNERGY_TRANSFER.md)、[合成审核记录](SYNTHETIC_AUDIT.json) | 记录设计、命令、证据和结论边界。合成日志单独保存在本地 `runs/synergy-transfer-synthetic/`。 |

新包中 65 个条目相对原包新增一个模块、改动三个源文件，其他 61 个条目内容一致。没有新增数据划分、额外训练入口或另一个生存头。

## 对照条件

| 环节 | v1.0.0 | 本副本 |
|---|---|---|
| 原协同 Transformer | 训练并供第四路读出 | 同样训练，作为自监督辅助分支保存在快照中 |
| 两次增强 | 同一次抽样、两次独立噪声 | 原样复用，另取固定参考计算 C |
| 自监督损失 | MIIB + 原几何 + 0.25 × offdiag | 以上全保留，另加 D − V + 2 × (HSIC_WSI + HSIC_RNA) |
| 学习率监测 | 固定训练集上的 v1 损失 | 相同。新增损失只更新新分支 |
| 冻结输入 | [F, W, R, S] | [F, W, R, C]，维度仍为 4096 |
| 生存与选轮 | 单个 rank234 Four 头、训练内四折选参、每 5 轮评分 | 完全沿用 |

固定 BLCA、UNI、DSS、原折 0–4、初始化 seed 13、顺序种子 3、训练折 RNA clamp 标准化、每轮最多 4096 行、噪声标准差 0.20、B16 及 15–17 人尾批、池化分组 4。每折从头训练 100 轮，每轮 19 次更新，AdamW 初始学习率 0.0003、权重衰减 0.01。每折 20 个快照全部训练结束后再依次冻结评分。验证 C 最高点并列取最早轮，NLL 取同轮，同时报告第 100 轮。两种口径各自做五折等权平均。

## 本地复核

在本副本根目录执行以下命令。测试使用合成输入，CUDA 项只运行一个合成批次。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$app = "BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer.pyz"
python -X utf8 -B build_shared4096.py $app
python -X utf8 -I -B test_shared4096.py $app
python -X utf8 -I -B test_shared4096.py $app --cuda
python -X utf8 -B -m pytest -q -p no:cacheprovider test_shared4096.py test_miib_alignment.py test_miib_branches.py test_region_views.py test_compare_v1.py
```

## 服务器启动说明

以下供获得真实训练授权后使用。当前未上传、未登录服务器。旧版 SHARED4096_SERVER.md 的包和地址不用于本版本。将新包和 compare_v1.py 放到独立工作目录，在 Linux RTX 5090 32 GB 上先校验文件，检查空闲显存、磁盘和全局互斥锁。原数据位置、权限、分箱及输入指纹检查全部沿用。预检需要训练和验证清单。

```bash
set -euo pipefail
umask 077
NAME=BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer
APP="$PWD/$NAME.pyz"
PY=/data1/venv_cu128/bin/python
echo "d5be1bfe183920b3097272bb08a1b951d87c35a16a8bf823e05f3676f431ff62  $APP" | sha256sum -c -
LOG_DIR="/data1/decur_runs/${NAME}_logs"
mkdir -p "$LOG_DIR"
nvidia-smi
df -h /data1
"$PY" -I -B -u "$APP" --preflight 2>&1 | tee -a "$LOG_DIR/preflight.log"
```

仅在获得授权且预检通过后，在同一 Bash 会话执行正式命令。每折至少 25 GiB 空闲显存，保留原有锁和其他任务。显存不足时保留日志，不降低样本、抽样、批量或轮数。

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -I -B -u "$APP" --run 2>&1 | tee -a "$LOG_DIR/train.log"
```

结果独立写入 `/data1/decur_runs/BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer/`。每折的 history.jsonl 中，v1_loss 是原损失，synergy_loss 是新增损失，loss 是二者之和。分别记录 spread、transfer_error、hsic_wsi、hsic_rna、transfer_grad_wsi、transfer_grad_rna。模型加载使用 `scripts.shared4096.frozen_encoder`。保留原脚本对已完成折的校验及跳过逻辑。

## 成绩比较

两套 ValPeak5 报告都齐全后，在新包旁执行。也可在本地用仅含两套同名结果目录的脱敏副本比较。每套只需 summary.json 和每折的 report.json、curve.csv，不需要上传患者预测、特征或权重。

```bash
"$PY" -I -B compare_v1.py /data1/decur_runs
```

脚本检查实验配置、包哈希、逐折数据指纹、PyTorch 版本、人数、事件数、更新次数和曲线摘要。分开报告 exploratory_val_peak 与 fixed_epoch100。所有差值按新版本减 v1 计算，C-index 差值为正、NLL 差值为负分别表示对应指标改善。验证峰值受选轮偏差影响。当前没有可据此宣称的真实提升。
