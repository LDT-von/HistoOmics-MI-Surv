# 在 5090 上重训和比较 MIIB

先读[本轮任务交接](TASK_5090.md)，明确要验证的假设、比较基线和回传内容。以下是具体操作步骤。

使用 Linux 服务器已有的十癌五折 DSS 队列和配对的 WSI、RNA 文件。脚本从旧报告按哈希定位原始输入，在新的输出目录从头训练。不需要 Windows 缓存、本地权重或原始服务器检查点。当前默认只处理 UNI 的 BLCA，5 折 × 2 个种子 × 2 种预训练，共 20 次自监督训练。每个种子的两臂完成后写一次汇总。脚本不自动推送任何内容。

## 先拉取代码并跑一折

在服务器已有仓库根目录执行。以下使用单独的远端跟踪引用，支持原先只克隆单个分支的环境。先确认当前工作区没有未保存的本地改动。若分支已经存在，第二条命令改为 `git switch explore/regularized-survival-readout`，再执行 `git merge --ff-only origin/explore/regularized-survival-readout`。

```bash
git fetch origin refs/heads/explore/regularized-survival-readout:refs/remotes/origin/explore/regularized-survival-readout
git switch -c explore/regularized-survival-readout origin/explore/regularized-survival-readout
PY=/data1/venv_cu128/bin/python
"$PY" -B scripts/run_5090.py --preflight
"$PY" -B -u scripts/run_5090.py --folds 0 --seeds 13
```

预检只扫描队列报告、核对清单和生存参考表哈希、检查五折患者集合与验证折互斥性。预检不加载显卡。实际开跑前还要核验 RNA、病理特征、折内样本及分箱边界。首个任务依次训练真实配对和预训练错配两臂。若环境不是上述虚拟环境，使用原十癌运行环境，需 PyTorch CUDA、NumPy、SciPy、pandas、h5py、scikit-survival 和 threadpoolctl。

## 继续 BLCA 全部五折

```bash
/data1/venv_cu128/bin/python -B -u scripts/run_5090.py
```

也可以省略单折试跑，一次启动默认完整实验。脚本串行使用 `cuda:0`，同一输出目录有运行锁，重启时核对协议和输入后跳过完整的折与种子组合。未完整写出 `report.json` 的组合将重新运行。程序只留汇总，不保存训练权重或患者预测。可用 `--device cuda:1` 指定其他设备。

默认读写位置如下。

| 选项 | 默认路径 |
|---|---|
| `--runs` | `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210` |
| `--inputs` | 上述队列及 `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS`，可传多个原始清单目录 |
| `--out` | `/data1/decur_runs/MIIB_PAIR_5090_uni`，UNI2-h 自动分开 |
| 汇总文件 | `/data1/decur_runs/MIIB_PAIR_5090_uni/summary.json` |
| 单组报告示例 | `/data1/decur_runs/MIIB_PAIR_5090_uni/blca_fold0/s13/report.json` |

若找不到哈希对应的 CSV，显式传 `--inputs` 加当初生成该编码器报告所用的清单和 DSS 参考目录。不能把其他患者集合的文件直接换名。旧报告存放在其他位置时同时传 `--runs`。程序不读外部测试集。汇总只使用五折和两个种子均齐全的癌种，进度在 `progress` 中。若仅需从已有单组报告重新汇总，运行以下命令。

```bash
/data1/venv_cu128/bin/python -B scripts/summarize_5090.py --root /data1/decur_runs/MIIB_PAIR_5090_uni
```

## 扩展到其他癌种

```bash
/data1/venv_cu128/bin/python -B -u scripts/run_5090.py --cancers blca brca coadread hnsc kirc luad lusc skcm stad ucec
```

这个命令会复用已完成的 BLCA。完整 UNI 十癌需要 200 次自监督训练。UNI2-h 另用 `--encoder uni2-h` 并传原始输入目录。不同编码器的队列可能不包含相同患者，结果分开汇报。

## 具体比较

- 真实配对训练和同一训练折内、同一组织来源站点内循环错配训练。单人站点保持原配对。仅自监督阶段更换 RNA。两组使用相同初始化、批次、20 轮、几何约束权重 1、两份病理视图。其后恢复全部真实配对，冻结网络，用训练患者分别拟合生存读出。首袋离散头固定第 15 轮。训练折内估计 RNA 变换、时间分箱、特征中心及危险率截距。
- 自监督视图各 256 行。大袋评估取最多 16 个完整 256 行袋，合并后对病理注意力分数减 log K。患者不足 256 行时使用全部真实行并复用同袋，数量写入报告。与 Windows 本地实验的患者划分、可用病理行及设备不同。服务器默认使用旧十癌原五折，不把它标记成站点互斥验证。
- `scores` 是同等大袋预算下的主比较。包括四路联合、仅四路、两路专用 CLS 加原始特征后联合或独立拟合，以及纯 WSI、纯 RNA、直接双模态 Cox 和等权晚融合。读取 `comparisons` 中真实减错配以及真实减简单对照的 C、NLL、胜折和分种子结果。C 越高越好，NLL 越低越好。`small_scores` 和 `probe_scores` 在各组报告中保留。
- [旧队列最终结果](results/fivefold_100_20261212/README.md)已覆盖 100/100 组。新训练使用新种子、训练视图和生存头，需要同折、同种子、同输入预算比较。保留 `summary.json` 和各组汇总报告即可复核，不需要传原始输入或权重。
