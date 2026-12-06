# BLCA fold0 冻结 MIIB checkpoint 读出对照（臂 6–9）

使用五臂正式跑留下的 `miib_full_query/checkpoint_last.pt` 和 `stage0/checkpoint.pt`。以归档
`results/routed_five_arm_curves_fold0_20261130.json`（`8d470fc`）和同一次运行的计划核对输入与权重。
四个新臂共用原来的拟合患者、验证患者、patch 采样、生存分箱和患者级评估。预训练权重冻结，四臂在
同一套 30 轮批次上分别用生存 NLL 和第 5 臂的权重 L2 拟合线性生存头，并按第 30 轮比较
Harrell C-index 和逐患者验证 NLL。程序先重放第 5 臂的原线性头和冻结 stage-0 的起点分数。

| 臂 | 模型输入和输出 |
|---|---|
| 6 · Fusion CLS | 取现有 MIIB 的 Fusion CLS，按第 5 臂的线性头配置重新拟合，提供同 checkpoint 的对照。 |
| 7 · Synergy CLS | 取同一 MIIB checkpoint 的原版 Synergy CLS，单独拟合线性生存头。 |
| 8 · Fusion + Synergy CLS | 拼接同一 checkpoint 的两个 CLS，拟合生存头。输入宽度为单 CLS 的两倍。 |
| 9 · R/U + Synergy 残差 | 取第 5 轮 stage-0 R/U 的冻结生存 logits，加上 `0.2 × Linear(Synergy CLS)`。只更新线性修正头。 |

**第 6 臂不是独立的比较臂。** 它取的是第 5 臂的同一个 Fusion CLS 和同一套线性头配置，
存在的意义是一致性检查：`comparison_miib_readout.py` 在跑之前强制 `check_replay('Arm 5
Fusion CLS', ...)`，要求重放第 5 臂的分数与归档一致到 C 的 1e-9、NLL 的 1e-5。
所以第 6 臂的结果应当复现第 5 臂、Δ≈0，它不提供新信息。
**真正新增的读出对照只有 3 条（第 7、8、9 臂）。** 写排名表时第 6 臂只能作为复现行出现，
不能与其它臂并列计入。第 1–5 臂的定义见 Git 历史提交 `3359d15` 的父提交
（`ROUTED_FOLD0_RUNBOOK.md` 已在 2026-12-06 的仓库精简中删除），九臂完整清单与计数口径见本文件末尾的
"臂的计数口径"一节。

在已检出本次提交的 5090 服务器仓库根目录执行。输出目录使用新路径。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
SOURCE=/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11
OUT="/data1/decur_runs/BLCA_MIIB_READOUT_6_9_$(date +%Y%m%d_%H%M%S)"
"$PY" -u comparison_miib_readout.py --source-run "$SOURCE" --out "$OUT" --device cuda:0
```

查看 `scores.csv` 的第 1–9 臂末轮表、`summary.json` 的末轮对照，以及各臂目录的
`report.json` 逐轮 C-index、NLL。每臂保存对应线性头 checkpoint。汇总列出
第 6 臂与第 5 臂的复跑差值、第 7/8 臂与第 6 臂的差值，以及第 9 臂相对同一个冻结 stage-0 R/U
的差值。增量统一按"新臂减参考臂"，C-index 为正和 NLL 为负表示分别改善。提交只需包含代码，权重与逐患者输出留在服务器。
这批 77 名患者是已使用的 fold0 开发验证集，分数用于当前方法对照。

---

## 两道闸与修复方案（2026-12-02 实测）

**当前 HEAD 上这条命令跑不通。** 下面是实际执行 `comparison_miib_readout.py` 得到的两个中止点，
以及各自的机制、实测证据和修复方案。两道闸都是**正确的保护**，不是待绕过的 bug。

### 闸 1 · 源码哈希闸（`verify_run_inputs`）

```
RuntimeError: Input, code or plan changed during run; refuse to publish comparison output
```

**机制。** `comparison_fold0.py:692` 的 `verify_run_inputs` 同时核对三样东西：输入文件哈希、
`plan['source_sha256']` 与当前源码的 `sources()`、plan 文件自身的 SHA256。归档 plan
（`c9fa46d5…`）记录的 35 个源码哈希里，**有 2 个在当前 HEAD 上已经变了**：

| 源码模块 | 归档时对应的提交 | 当前 HEAD | 变更原因 |
|---|---|---|---|
| `comparison_fold0` | `f2e3978` | `fe30f5b` | `376f4aa` 严格确定性 + `fe30f5b` 显式 fp32 注意力与 `--init-seed` |
| `comparison_miib` | `f2e3978` | `fe30f5b` | `fe30f5b` 用 `ExplicitMultiheadAttention` 替换了 `nn.MultiheadAttention` |

其余 33 个模块哈希未变，384 个输入文件哈希未变，plan 文件自身哈希未变——**闸 1 只由源码漂移触发**。

**修复方案（推荐做法）。** 闸 1 的语义是"plan 必须与产出它的源码一起被复用"。所以修复不是放宽
闸门，而是让闸门比较**正确的对象**：

1. **用归档提交重跑读出臂。** 在 `f2e3978` 上 checkout 一份工作树，跑 `comparison_miib_readout.py`。
   这样 `sources()` 与归档 plan 完全一致，闸 1 自然通过，读出结果与归档第 5 臂同口径。
   ⚠️ 但 `f2e3978` 的 `torch.use_deterministic_algorithms(True, warn_only=True)` 是**宽松模式**，
   而读出阶段只做前向、不做反向（见闸 2 的实测），所以宽松模式在这一步不引入不确定性。
   这是当前唯一能让第 6–9 臂与归档第 5 臂直接同口径比较的路径。
2. **在新口径下重跑全部对照。** 用当前 HEAD 重新生成 plan 并重训第 5 臂，再跑读出臂。
   代价是第 5 臂要重训。**四次重训已全部完成**（严格确定性 + 显式 fp32 注意力，协议种子固定为 3，
   初始化种子 3/3/17/29），结果见 `results/miib_arm5_retrain_20261202.json`：

   | 初始化种子 | 末轮 Harrell C | 末轮 NLL | 达到 0.68 阈值 |
   |---|---|---|---|
   | 3 | 0.659271 | 0.906706 | 否 |
   | 3（复现对） | 0.659271 | 0.906706 | 否 |
   | 17 | 0.593502 | 0.935519 | 否 |
   | 29 | 0.572900 | 0.894807 | 否 |

   两次 seed 3 运行**逐位一致**（权重、生存头、逐轮损失、逐患者预测全部相同），所以
   `reproducible=true`；但**四次全部未达到预设阈值 0.68**，`accepted=false`。
   归档口径的 0.702060 与这里的四个数字属于两套口径，**不能混进同一张表**。
3. **不要做的事。** 不要放宽 `verify_run_inputs` 的源码哈希比较，也不要为了跑通而重写归档 plan 的
   `source_sha256`。前者会让"plan 与源码绑定"这个保护失效；后者会污染归档，让归档不再描述它实际
   产出的那次运行。

### 闸 2 · 第 5 臂复现闸（`check_replay`）

即使绕过闸 1，`check_replay('Arm 5 Fusion CLS', ...)` 也会中止，因为它要求重放的第 5 臂分数
与归档一致到 C 的 1e-9、NLL 的 1e-5。

**机制。** 归档的第 5 臂权重是用 `nn.MultiheadAttention` 训练的；在本机 5090 上它会派发到
Flash Attention，运行在 **bfloat16 autocast** 下。当前 HEAD 的 `fe30f5b` 把注意力改写成
`ExplicitMultiheadAttention`：显式 matmul、只算 CLS 行、**float32**、不走 Flash 分派。
同一份权重在两种实现下算出的 Fusion CLS 不再相同，所以重放分数对不上。

**实测证据（77 名真实验证患者，归档权重，真实宽度与 token 数）：**

| 注意力实现 | Harrell C | 验证 NLL | 与归档的 ΔC | 复现闸（c 1e-9） |
|---|---|---|---|---|
| 归档（Flash Attention, bf16） | 0.7020602219 | 0.8861962557 | 0 | **通过** |
| 当前 HEAD（显式 fp32） | 0.7012678288 | 0.8862493038 | −7.92e-04 | **不通过** |

逐患者 logits 最大绝对差 2.94e-03，归档 logit 量级 5.92，即 5e-04 的相对差。归档 plan 的
`miib_settings` **没有记录注意力口径**（只有 `heads`/`view_noise`/`ssl_lr` 等），而当前重训 plan
的 `miib_settings` 已经记录了 `attention`、`attention_precision`、`attention_backend` 三项——
所以两种口径在 plan 里是可区分的，只是归档那次没有记录。

**同一份权重换实现能精确复现归档值**，这说明漂移纯粹来自注意力实现，不是数据、种子或
checkpoint 损坏。

**修复方案（推荐做法）。** 关键实测结论：**非确定性只在注意力反向，不在前向。**
读出阶段只做前向（冻结权重 + 线性头），从不调用注意力反向。实测：

```
warn_only=False (strict): OK  fusion_sum=-0.187147 synergy_sum=0.186602
warn_only=True (permissive): OK  fusion_sum=-0.187147 synergy_sum=0.186602
strict mode forward, two repetitions, max_abs_diff=0.000000e+00
```

即 Flash 前向在严格模式下可运行、且两次重复逐位相同。因此：

1. **给读出入口一个显式的"归档注意力"开关。** 让 `comparison_miib_readout.py` 能用
   `nn.MultiheadAttention` 重建归档 checkpoint 的注意力结构（参数名与 `ExplicitMultiheadAttention`
   一一对应，权重可原样载入），从而与归档第 5 臂同口径复现，并让 `check_replay` 通过。
   **同时保持 `torch.use_deterministic_algorithms(True, warn_only=False)`**——实测严格模式下
   Flash 前向可跑且逐位可复现，所以不需要为了复现归档而退回宽松模式。
2. **把这个开关记录进产物。** 读出产物必须写明本次用的是归档注意力还是显式 fp32 注意力，
   以及对应的 `check_replay` 是否通过。口径不写清楚，两个数字会被误当成可比的。
3. **不要做的事。** 不要放宽 `check_replay` 的容差，也不要删掉它。第 6 臂的全部价值就是
   "同一 checkpoint 的两种读出方式给出一致结果"这一复现检查；把它放松掉，第 6 臂就变成了
   一个没有对照的独立数字。

**两条修复合起来仍然要回答的一个问题：读出臂的最终数字用哪套口径。**
闸 1 修好后，读出臂是在归档口径下重放（第 5 臂 = 0.702060）还是在新口径下重训后重放
（第 5 臂 = 0.659271）？两条路的读出结论**不能互相比较**，因为参照系不同。建议：

- **当前阶段按归档口径出读出对照**（闸 1 方案 1 + 闸 2 方案 1），让第 7/8/9 臂相对第 5/6 臂
  在**同一份冻结 checkpoint、同一口径**下可比；报告中明确标注这是归档口径（`warn_only` 训练、
  Flash bf16 注意力），并与"新口径"（严格确定性 + 显式 fp32）第 5 臂重训结果**分表呈现**。
- **不要把归档口径的读出结论当作方法优劣的证据。** 归档第 5 臂（0.702060）与第 2 名
  `routed_ru_aux`（0.671157）只差 0.031，而同一份代码同一份数据实测的运行间波动是 0.119
  （`MIIB_ATTENTION_NONDETERMINISM_20261201.md`），差距小于波动本身。读出臂能回答的是
  "同一冻结表示下哪种读出方式更好"，不能回答"这个方法比别的方法好"。

### 与闸无关但必须一起记住的一条

即使两道闸都修好，第 6–9 臂也**只能在这 77 名已经反复使用过的 fold0 开发验证集上**报告分数。
这批患者已经参与过选轮、选阈值和口径判断，读出臂的数字是开发集读出，不是独立测试估计，
也不是多折估计。

---

## 臂的计数口径

| 臂 | 名称 | 性质 | 是否计入独立读出对照 |
|---|---|---|---|
| 1 | `routed_ru_nll` | R/U 从共同起点续训，只用生存 NLL | 训练路线 |
| 2 | `routed_ru_aux` | R/U 续训，NLL + 8 个辅助损失 | 训练路线 |
| 3 | `routed_s_nll` | 冻结 R/U，训练 S 分支，只用生存 NLL | 训练路线 |
| 4 | `routed_s_miib` | 冻结 R/U，训练 S 分支，加 MIIB 风格辅助目标与 teacher | 训练路线 |
| 5 | `miib_full_query` | 独立 MIIB：自监督预训练 → 冻结编码器 → Fusion CLS 线性生存头 | 训练路线 |
| 6 | `miib_fusion_cls` | 第 5 臂同一 checkpoint 的 Fusion CLS 重新拟合 | **复现检查，不计** |
| 7 | `miib_synergy_cls` | 同一 checkpoint 的 Synergy CLS 单独拟合 | 读出对照 |
| 8 | `miib_fusion_plus_synergy_cls` | 同一 checkpoint 的两个 CLS 拼接 | 读出对照 |
| 9 | `routed_ru_plus_miib_synergy_cls` | 冻结 stage-0 R/U + Synergy CLS 线性残差（×0.2） | 读出对照 |

- **总臂数 9**，其中第 1–5 是训练路线对照，第 7–9 是 **3 条**读出对照，第 6 是第 5 臂的复现检查。
- 共享的 stage-0 是训练起点，不计为独立臂。
- 第 5 臂的多种子重训是对第 5 臂的重复性检查，不额外算新臂。
- 第 1–5 臂与第 6–9 臂**不是同条件训练的独立模型**：前者改变训练路线与参数更新范围，
  后者改变冻结表示的读出方式，训练参数只有线性头。报告里必须分开陈述，不能拼成一张
  "九个模型的排名表"。
