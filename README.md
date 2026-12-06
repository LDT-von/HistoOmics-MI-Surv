# HistoOmics-MI-Surv

HistoOmics-MI-Surv 是本项目的主方法。它将 MIIB 用于配对的病理全切片（WSI）和 RNA，固定融合编码器，只训练线性离散时间生存预测头。MIIB 原方法见 [论文](https://arxiv.org/abs/2611.07718) 和 [作者实现](https://github.com/wanglingzaishi/MIIB)。

## 主实验

BLCA fold 0 的 77 名开发验证患者上，从归档 MIIB 权重 `cafaa2a1` 出发，冻结 Fusion，在 FP32 注意力下训练预测头 10 轮。三次重复的 Harrell C-index 均为 **0.713946**。实验使用上游整队列 RNA 标准化，评价范围为该开发验证折。 [实验报告](MIIB_UNIMODAL_READOUT_FOLD0_20261204.md) · [FP32 汇总](results/miib_continuation_frozen_vs_unfrozen_20261205/fp32/summary.json)

```bash
python scripts/miib_continuation_frozen_vs_unfrozen.py --archive-run /path/to/archive --attention explicit_fp32 --epochs 10 --repeats 3 --out out/blca-fold0-frozen
```

归档目录需要有 `plan.json` 和 `miib_full_query/checkpoint_last.pt`。计划引用的原始折划分、病理特征、RNA、结局标签及参考运行也必须可访问。输出目录须为新目录。入口默认只执行冻结方案。

## 从头训练与其他对照

- [comparison_fold0.py](comparison_fold0.py) 提供 `plan` 和 `run`。默认模型为 `miib_full_query`，先做 MIIB 自监督训练，再冻结 Fusion 并训练生存预测头。复用旧数据时需重新生成计划，以记录当前源码哈希。
- [多癌种 MIIB 队列](scripts/run_multicancer_fivefold_queue.sh) 运行同一两阶段方法。每折通过 `REFERENCE_ROOT` 读取已有参考产物，用来校验样本、数据与生存分箱。
- [comparison_5fold.py](comparison_5fold.py) 保留 CAMR、PIBD、DeReF 和 DIMAF 外部对照。上游源码获取方式见 [fetch_upstream_comparators.sh](scripts/fetch_upstream_comparators.sh)。
- [MorphID-Surv](MORPHID_SURVIVAL_PROTOCOL_20261116.md) 作为候选方案保留。
- Routed common/private 和 PathwayLocalSurvival 的实现已从当前版本移除。过去的实验报告与结果保留，相关历史代码见 Git 提交 `eb5bbe3`。
