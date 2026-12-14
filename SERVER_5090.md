# UNI BLCA fold 0、seed 13 的历史运行说明

**服务器已报告完成这一组。** 当前只按 [TASK_5090.md](TASK_5090.md#只读复核) 读取已保存的报告。以下是复现实验用的记录，当前无需执行。

本轮范围见 [TASK_5090.md](TASK_5090.md)。只需要这一折的一份配对报告。真实配对与错配对照独立训练，各自预训练 20 轮，共两次预训练。

## 启动前

先检查已有任务和输出。若已经用旧提交启动本组，保留源码原状，跟进已有任务并取消本实验后续排队命令。已有该组有效报告就直接回报，不要重跑。脚本校验源码指纹，切勿在训练期间拉取新代码或将不同指纹的报告混合。

使用独立的实验仓库。首次从旧仓库根目录执行以下命令。若实验仓库已存在，先核对分支、远端和本地改动，在没有活动任务的情况下快进到最新实验提交。

```bash
set -e
git clone --single-branch --branch explore/regularized-survival-readout \
  "$(git remote get-url origin)" ../HistoOmics-5090-pair
cd ../HistoOmics-5090-pair
```

## 单折运行

在实验仓库根目录执行。即便旧版本默认运行多折，以下显式参数也只选一折和一个种子。

```bash
set -e
PY=/data1/venv_cu128/bin/python
"$PY" -B scripts/run_5090.py --encoder uni --cancers blca --folds 0 --seeds 13 --preflight
"$PY" -B -u scripts/run_5090.py --encoder uni --cancers blca --folds 0 --seeds 13
```

预检仍会核验原队列五折清单、DSS 参考表哈希及验证患者互斥性，不启动 GPU 训练。预期显示 `1 verified input pairs, 1 seed runs uni`。训练时只对第 0 折执行真实配对和错配对照。程序默认使用 `cuda:0`，可用 `--device cuda:1` 指定其他空闲设备。

默认读写位置如下。

| 选项 | 默认路径 |
|---|---|
| `--runs` | `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210` |
| `--inputs` | 上述队列及 `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS`，可传多个原始清单目录 |
| `--out` | `/data1/decur_runs/MIIB_PAIR_5090_uni` |
| 历史五折统计口径 | `/data1/decur_runs/MIIB_PAIR_5090_uni/summary.json` |
| 本轮交付报告 | `/data1/decur_runs/MIIB_PAIR_5090_uni/blca_fold0/s13/report.json` |

若找不到哈希对应的 CSV，显式传 `--inputs` 加当初生成该编码器报告所用的清单和 DSS 参考目录。不能把其他患者集合的文件直接换名。旧报告存放在其他位置时同时传 `--runs`。程序不读外部测试集。

## 结束条件

核对 `blca_fold0/s13/report.json` 的 `encoder`、`cancer`、`fold`、`seed` 和各方法的 `scores` 后回报并停止。单折指标以这份报告为准。`summary.json` 仅对完整五折、双种子计算宏均值，缺少其他九组符合当前安排。

## 具体比较

- 真实配对训练和同一训练折内、同一组织来源站点内循环错配训练。单人站点保持原配对。仅自监督阶段更换 RNA。两组使用相同初始化、批次、20 轮、几何约束权重 1、两份病理视图。其后恢复全部真实配对，冻结网络，用训练患者分别拟合生存读出。首袋离散头固定第 15 轮。训练折内估计 RNA 变换、时间分箱、特征中心及危险率截距。
- 自监督视图各 256 行。大袋评估取最多 16 个完整 256 行袋，合并后对病理注意力分数减 log K。患者不足 256 行时使用全部真实行并复用同袋，数量写入报告。与 Windows 本地实验的患者划分、可用病理行及设备不同。服务器使用旧十癌队列的第 0 折，不把它标记成站点互斥验证。
- `scores` 是同等大袋预算下的主比较。包括四路联合、仅四路、两路专用 CLS 加原始特征后联合或独立拟合，以及纯 WSI、纯 RNA、直接双模态 Cox 和等权晚融合。`small_scores` 和 `probe_scores` 只作为补充。
