# BLCA 单折读出对照

本实验始终比较两条读出。主方法使用 HistoOmics-MI-Surv 的冻结联合 Fusion CLS 和原零初始化线性头。唯一候选使用同一个冻结 MIIB 编码器的 RNA CLS，减去训练患者的均值，线性头的初始截距按训练折风险集计算。每条头按相同患者顺序和相同评价口径训练与评分。

默认试跑使用服务器 BLCA fold 2 的开发划分，seed 3，每人 256 个病理 patch，共享 10 轮预训练，各训练 10 轮预测头。它检查本地低分折上的结果。服务器如果使用不同的患者或 RNA 来源，两条服务器分数按本次同条件对比解释。

## 服务器执行

获取 `explore/blca-server-readout-pair` 分支，进入对应 checkout 后执行。

```bash
bash explorations/server_blca_pair/run_server.sh
```

默认 Python 为 `/data1/venv_cu128/bin/python`，数据从 `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold2` 读取。可通过 `PY`、`INPUT_DIR`、`DEVICE` 和 `OUT` 指定服务器实际位置、空闲 GPU 与新的输出目录。输入只接受显式训练和开发验证清单。

有同一划分的服务器归档时，也可以复用其中冻结的 MIIB 编码器。该模式核对归档的训练计划、输入清单、结局和队列指纹，以及 patch 预算。原版头和候选头在本次任务内重新训练。

```bash
ARCHIVED_RUN=/path/to/archived-run-root PATCHES=4096 \
  bash explorations/server_blca_pair/run_server.sh
```

`report.json` 中的 `results` 给出两条的 Harrell C-index 和 NLL。报告还记录提交号、患者计数、种子、分箱和输入哈希。权重和逐患者预测写在服务器输出目录内。
