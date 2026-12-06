# HistoOmics-MI-Surv

HistoOmics-MI-Surv 是本项目的主方法。它将 MIIB 用于配对的病理全切片（WSI）和 RNA，固定融合编码器，只训练线性离散时间生存预测头。MIIB 原方法见 [论文](https://arxiv.org/abs/2611.07718) 和 [作者实现](https://github.com/wanglingzaishi/MIIB)。

**本仓库目前只有一个方法：`miib_full_query`（独立 MIIB）。** 其余对照臂、项目主方法和相关记录已在 2026-12-06 删除，历史代码见 Git 提交 `3359d15` 与其父提交。

## 主实验

BLCA fold 0 的 77 名开发验证患者上，从归档 MIIB 权重 `cafaa2a1` 出发，冻结 Fusion，在 FP32 注意力下训练预测头 10 轮。三次重复的 Harrell C-index 均为 **0.713946**。实验使用上游整队列 RNA 标准化，评价范围为该开发验证折。 [实验报告](MIIB_UNIMODAL_READOUT_FOLD0_20261204.md) · [FP32 汇总](results/miib_continuation_frozen_vs_unfrozen_20261205/fp32/summary.json)

```bash
python scripts/miib_continuation_frozen_vs_unfrozen.py --archive-run /path/to/archive --attention explicit_fp32 --epochs 10 --repeats 3 --out out/blca-fold0-frozen
```

归档目录需要有 `plan.json` 和 `miib_full_query/checkpoint_last.pt`。计划引用的原始折划分、病理特征、RNA、结局标签及参考运行也必须可访问。输出目录须为新目录。入口默认只执行冻结方案。

## 唯一的方法：`miib_full_query`

- [comparison_fold0.py](comparison_fold0.py) 提供 `plan` / `run` / `summary` 三个子命令。**臂清单只有一项**，即 `miib_full_query`；先做 MIIB 自监督训练，再冻结 Fusion 并训练患者级离散 NLL 生存头。
- [comparison_miib.py](comparison_miib.py) 是 MIIB 编码器（`FullQueryMIIB`）与自监督损失的独立实现，不依赖本仓库其它模块。
- [comparison_miib_runner.py](comparison_miib_runner.py) 是该臂的训练运行器；[comparison_batching.py](comparison_batching.py) 负责患者级批次、供体预留和配置校验。
- 复用旧数据时**必须重新生成计划**，以记录当前源码哈希；计划与运行时的源码不一致会被拒绝。

```bash
# 1) 生成计划（记录输入、源码哈希与随机状态）
python comparison_fold0.py plan \
  --manifest <fold>/manifest.csv \
  --survival-reference <fold>/survival_reference.csv \
  --reference-run <completed reference run> \
  --out out/plan.json

# 2) 运行（plan_sha256 必须与计划文件一致）
python comparison_fold0.py run --plan out/plan.json --plan-sha256 <sha256> \
  --device cuda:0 --model miib_full_query --out out/run

# 3) 汇总（单臂，逐个运行单独汇总）
python comparison_fold0.py summary --runs out/run --out out/summary.json
```

- [多癌种 MIIB 队列](scripts/run_multicancer_fivefold_queue.sh) 运行同一两阶段方法。每折通过 `REFERENCE_ROOT` 读取已有参考产物，用来校验样本、数据与生存分箱。

## 目录结构

| 路径 | 内容 |
|---|---|
| `comparison_fold0.py` | 单折 BLCA 驱动：`plan` / `run` / `summary` |
| `comparison_miib.py` | MIIB 编码器与自监督目标（自包含） |
| `comparison_miib_runner.py` | `miib_full_query` 训练运行器 |
| `comparison_miib_readout.py` | 三个冻结 MIIB 读出臂的重放 |
| `comparison_batching.py` | 患者级批次、供体预留、配置校验 |
| `cancer_parity*.py` / `cancer_rna.py` / `cancer_metrics.py` | 标签分箱、患者 bag、RNA 标准化、指标 |
| `cancer_single_view.py` / `cancer_stream_data.py` | WSI 特征读取与患者级流式数据 |
| `uni_views/` | UNI v1 特征提取与校验 |
| `scripts/` | 队列脚本、审计脚本、冻结读出分析 |
| `results/` | 已归档的结果产物 |

## 确定性

- `torch.use_deterministic_algorithms(True, warn_only=False)`，**不是** `warn_only=True`。`warn_only` 会保留非确定的 Flash Attention 反向核，使注意力梯度按线程调度顺序归约；前向与损失逐位相同，但梯度约 1e-6 的差异经训练预算放大后使验证 C-index 偏移约 0.11。详见 [MIIB_ATTENTION_NONDETERMINISM_20261201.md](MIIB_ATTENTION_NONDETERMINISM_20261201.md)。
- 运行需设 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `PYTHONHASHSEED=0`。
- 补丁抽样种子由 SHA-256 派生，不依赖 `hash()` 状态，因此跨进程可复现。

## 测试

```bash
python -m pytest -q
```

当前 **138 项全部通过**（合成 CPU 夹具，不读患者数据）。测试覆盖：计划与输入锁定、MIIB 目标与梯度、验证曲线保持 last、单臂训练与产物、摘要守卫、跨解释器哈希种子一致性、严格确定性、标签分箱与离散 NLL、指标参考一致性、尾部批次合并。

## 已知边界

- 协议标识符 `blca_fold0_full_dense_patientwise_v3` **未随代码删除而改名**，历史结果需要它才能对齐。
- 五折协议锁死 `FOLDS = (0,)`；`comparison_5fold.py` / `comparison_outer_test.py` 已删除，多癌种队列脚本按折逐个调用单折入口。
- 单折验证选择的 C-index 不是独立测试结果，不做显著性或整体优越性声明。
