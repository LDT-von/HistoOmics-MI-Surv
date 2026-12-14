# HistoOmics-MI-Surv

## 5090 服务器运行

**四路生存头候选已单独实现，尚无新患者成绩。** [同一折的读出对照与预检](HEAD_AUDIT_5090.md)解释如何比较原离散头、部分共享斜率、完全共享斜率和 Cox。新入口默认只核验已有输入，原实验脚本和默认训练模型保持不变。

**服务器端接手请先读 [TASK_5090.md](TASK_5090.md)。** 本轮先检验真实配对预训练的价值，再比较 MIIB 和简单融合的同折增益。交接文档说明已有证据、运行顺序、判读方式和结果回传路径。

**UNI BLCA fold 0、seed 13 已报告完成，停止训练。** 只需[读取现有单折报告](TASK_5090.md#只读复核)，无需更新服务器训练目录、重跑或补折。历史资料见[服务器启动说明](SERVER_5090.md)、[配对自监督对照交接记录](results/blca_ssl_pair_20261213/README.md)与[原始十癌完整结果](results/fivefold_100_20261212/README.md)。

## BLCA 五折诊断与可选生存模型

[患者配对负对照与分支晚融合](results/blca_pairing_20261213/README.md) 在站点互斥五折中，站点内置换病理使完整模型 C 下降 0.03312，保留边际预测的加性诊断也下降 0.03359。专用分支晚融合的 C 为 0.66521，原五折为 0.68126，尚未稳定超过原始信号等权晚融合。

[双视图训练与扩大病理覆盖的组合实验](results/blca_coverage_20261213/README.md) 在站点互斥五折将联合 C 从 0.6481 提至 0.6625，在原五折从 0.6874 降至 0.6791。同等病理覆盖下，组合模型相对等权晚融合的站点互斥 C 仅高 0.00473，NLL 高 0.00040，暂不替换默认模型。

[不同病理区域的双视图训练](results/blca_region_views_20261213/README.md) 在两套五折中均将联合模型的跨取样相对风险波动降低约 32%。站点互斥五折的联合 C 从 0.6481 升到 0.6584，原五折从 0.6874 降到 0.6840，两个差值区间均跨零。原方法保持默认。

[组织覆盖和病理 token 数量的分离实验](results/blca_patch_mass_20261213/README.md) 表明，在站点互斥五折，补充真实病理区域、抵消计数变化后联合 C 提高 0.00978，单纯重复原内容仅提高 0.00081。原五折未改善，同预算也未稳定优于等权晚融合。

[交互分解与 RNA 条件查询](results/blca_interaction_20261213/README.md) 显示，固定联合头拿掉非加性项后，两套五折的 C 变化均小于 0.0014。让 RNA 重排病理 patch 后重训 20 次，联合 C 在两个种子、两个划分下均下降。[同一患者换取样的实验](results/blca_bagging_20261213/README.md) 显示，分袋均值降低了风险波动，未稳定提高排序。两项改动均保留为实验选项。

[训练折 DSS 辅助监督实验](results/blca_guidance_20261213/README.md) 在相同联合 Cox 下，两个种子的训练 C 提高，验证 C 从 0.6874 降至 0.6673。该选项保持关闭。[站点互斥实验](results/blca_guidance_20261213/SITE_RESULTS.md) 从头重训无指导模型。联合与直连的五折 C 为 0.6481 和 0.6472，尚未观察到稳定增量。

[多种子与站点复核](results/blca_multiseed_20261213/README.md) 在两个新种子下，投影前约束将四路 Cox 从 0.6034 提到 0.6775。新四路联合直连为 0.6874，相对直连的差值区间跨零。[十癌 CPU 复核命令](results/blca_multiseed_20261213/REPRODUCE.md) 使用原末轮保存的曲线，无需加载 MIIB 权重。独立训练入口加入可选的 `--fusion late_equal`。

[预训练约束实验与下一轮复核](results/blca_geometry_20261213/README.md) 使用相同的五折划分。可选的 `--geometry-weight 1` 在投影前增加患者相似度约束，默认关闭。

[实验报告和十癌复核命令](results/blca_readout_20261213/README.md) 记录了本地 379 人开发五折的匹配对照。[直接训练入口](scripts/train_direct_cox.py) 用 RNA 和病理统计拟合正则化 Cox 模型。[回放入口](scripts/replay_survival_queue.py) 复用原末轮检查点，比较原模型、四路读出、两路直连和联合模型。服务器十癌效果尚待同折验证。

## 原始两阶段方法

HistoOmics-MI-Surv 对配对的病理全切片（WSI）和 RNA 做 **20 轮 MIIB 自监督预训练**。随后冻结编码器，拼接 Fusion、WSI、RNA 和 Synergy 四个 CLS，用 **15 轮训练线性离散危险率头**。现有实验记录见 [results/](results/)。MIIB 原方法见 [论文](https://arxiv.org/abs/2611.07718) 和 [作者实现](https://github.com/wanglingzaishi/MIIB)。

## 服务器输入

**保留的数据基础设施**（跑动必需，勿删）：

| 路径 | 内容 |
|---|---|
| `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/` | 各癌种各折的 manifest、RNA、基因顺序、生存参考 |
| `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/*/reference/` | 已完成的 30 轮 seed3 参考运行。**只用于证明输入身份**（权重不参与训练） |
| `/data/CPathPatchFeature/<癌种>/uni/pt_files/` | 真正的病理 patch 特征（manifest 的 `feature_source`） |
| `/data1/decur_runs/PARITY_DCT_FOLD0/` | 原始 parity 输入，含 `manifest.csv` 与 `survival_reference.csv` |

**已删除的目录清单**存档在 `/data1/decur_runs/_DELETED_20261206/DELETED_LIST.txt`。

## 带输入指纹的训练入口

- [comparison_fold0.py](comparison_fold0.py) 提供 `plan` / `run` / `summary`。命令行沿用 `miib_full_query` 作为模型标识，训练固定的四路 CLS 生存头。
- [comparison_miib.py](comparison_miib.py) 是 MIIB 编码器（`FullQueryMIIB`）与自监督损失的独立实现，不依赖本仓库其它模块。
- [comparison_miib_runner.py](comparison_miib_runner.py) 是该臂的训练运行器；[comparison_batching.py](comparison_batching.py) 负责患者级批次、供体预留和配置校验。
- 复用旧数据时**必须重新生成计划**，以记录当前源码哈希；计划与运行时的源码不一致会被拒绝。

```bash
# 1) 生成计划（记录输入、源码哈希与随机状态）
python comparison_fold0.py plan \
  --manifest /data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0/manifest.csv \
  --survival-reference /data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0/survival_reference.csv \
  --reference-run /data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold0/reference \
  --out out/plan.json

# 2) 运行（plan_sha256 必须与计划文件一致）
python comparison_fold0.py run --plan out/plan.json --plan-sha256 <sha256> \
  --device cuda:0 --model miib_full_query --out out/run

# 3) 汇总（单臂，逐个运行单独汇总）
python comparison_fold0.py summary --runs out/run --out out/summary.json
```

- [多癌种 MIIB 队列](scripts/run_multicancer_fivefold_queue.sh) 运行同一两阶段方法。每折通过 `REFERENCE_ROOT` 读取已有参考产物，用来校验样本、数据与生存分箱。

## 服务器多癌种运行

默认在 BLCA、KIRC、LUAD、HNSC、SKCM 的 DSS fold 0 上分别使用 UNI 和 UNI2-h 特征。每位患者最多用 4096 个病理 patch。每组运行一次 20 轮自监督预训练和 15 轮四路 CLS 生存头训练，以第 15 轮为主结果。

```bash
bash scripts/run_multicancer_readouts.sh --prepare-only
bash scripts/run_multicancer_readouts.sh
```

脚本用 `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS` 下的现有 `manifest.csv` 和 `survival_reference.csv`。UNI 使用原清单中的特征。UNI2-h 按相同切片文件名匹配 `.pt`，沿用同一批患者、划分、RNA 和 DSS 标签。预检会报告缺失的特征目录或切片。若特征目录在其他位置，两个命令都加上 `--uni2-dir-template '/你的特征目录/{cancer}/pt_files'`，其中 `{cancer}` 会换成癌种名。

脚本按顺序使用 `cuda:0`，可通过 `--device cuda:1` 换卡，或用 `--cancers blca` 只运行一个癌种的两套特征。`summary.csv` 汇总末轮 C-index、NLL 和最高 C-index 对应轮次。各运行目录的 `report.json` 还记录逐轮 C-index、NLL 和输入哈希，同时保存末轮权重、最高 C-index 对应的权重以及逐患者验证预测。

`bash scripts/run_blca_readouts.sh 0` 可单独运行服务器的 BLCA UNI 特征，采用同一个 20＋15 轮的四路 CLS 方案。

## 目录结构

| 路径 | 内容 |
|---|---|
| `comparison_fold0.py` | 单折 BLCA 驱动：`plan` / `run` / `summary` |
| `comparison_miib.py` | MIIB 编码器与自监督目标（自包含） |
| `comparison_miib_runner.py` | `miib_full_query` 训练运行器 |
| `comparison_batching.py` | 患者级批次、供体预留、配置校验 |
| `cancer_parity*.py` / `cancer_rna.py` / `cancer_metrics.py` | 标签分箱、患者 bag、RNA 标准化、指标 |
| `cancer_single_view.py` / `cancer_stream_data.py` | WSI 特征读取与患者级流式数据 |
| `uni_views/` | UNI v1 特征提取与校验 |
| `scripts/` | 队列脚本、输入构建、审计脚本 |

## 确定性

- `torch.use_deterministic_algorithms(True, warn_only=False)`，**不是** `warn_only=True`。`warn_only` 会保留非确定的 Flash Attention 反向核，使注意力梯度按线程调度顺序归约；前向与损失逐位相同，但梯度约 1e-6 的差异经训练预算放大后使验证 C-index 偏移约 0.11。详见 [MIIB_ATTENTION_NONDETERMINISM_20261201.md](MIIB_ATTENTION_NONDETERMINISM_20261201.md)。
- 运行需设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `PYTHONHASHSEED=0`。
- 补丁抽样种子由 SHA-256 派生，不依赖 `hash()` 状态，因此跨进程可复现。

**可复现的含义**：固定 `init_seed` 与固定源码哈希时，重复运行逐位相同。**换种子则分数会变** —— 历史实测同一份代码跨种子跨度约 0.086（C-index 0.573–0.659）。这不是缺陷，是小样本 + 强随机性的必然结果；报告分数时须同时给出种子数与分布，不能只报单次值。

## 测试

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q --ignore=outputs
```

测试覆盖：计划与输入锁定、MIIB 目标与梯度、验证曲线保持 last、单臂训练与产物、摘要守卫、跨解释器哈希种子一致性、严格确定性、标签分箱与离散 NLL、指标参考一致性、尾部批次合并。

## 已知边界

- 协议标识符 `blca_fold0_full_dense_patientwise_v3` **未随代码删除而改名**，历史结果需要它才能对齐。
- 五折协议锁死 `FOLDS = (0,)`；`comparison_5fold.py` / `comparison_outer_test.py` 已删除，多癌种队列脚本按折逐个调用单折入口。
- 单折验证选择的 C-index 不是独立测试结果，不做显著性或整体优越性声明。
- **不要**引用历史归档数字（0.713946 / 0.702060 等）：它们来自已删除的归档权重与旧代码，其中 0.713946 的"三次重复"实为同一轨迹重复三次。
