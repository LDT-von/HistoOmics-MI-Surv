# BLCA fold0 第 6 臂分数的 legacy 口径复刻（2026-12-03）

## 一句话结论

**0.699683（以及归档的 0.702060）不是 legacy 口径的可复现量。** 在**完全相同的 legacy 口径**
（`nn.MultiheadAttention` + BF16 autocast + `use_deterministic_algorithms(True, warn_only=True)`）
下，用**同一个种子 seed=3** 跑两个独立进程，末轮 Harrell C 分别是 **0.620444** 和 **0.602219**
（相差 0.0182），曲线是**震荡型**而非平台型，且都落在 0.60 一带，**远离归档的 0.702060**。

因此归档 0.702060（以及第 6 臂 0.699683）是**一次特定随机轨迹的产物**，不是该口径下的稳定水平。

---

## 1. 目标数字与实验设计

| 项 | 值 |
|---|---|
| 要判定的对象 | 第 6 臂 `miib_fusion_cls` 末轮 **0.699683**（35 轮）、归档第 5 臂 `miib_full_query` 末轮 **0.702060**（30 轮，最高 0.721870 @ ep11，平台型） |
| 第 1 步 | 从随机初始化训练 MIIB 编码器 30 轮 SSL（legacy 注意力 = `nn.MultiheadAttention`，派发 Flash Attention；BF16 autocast；`warn_only=True`） |
| 第 2 步 | 冻结编码器（`model.eval().requires_grad_(False)`），只训一个 `nn.init.zeros_` 的 `nn.Linear(width→4)` 线性探针，patientwise discrete NLL，35 轮 |
| 种子 | seed=3（归档 plan 的 `settings.seed`） |
| 数据 | 归档输入：`/data1/decur_runs/PARITY_DCT_FOLD0/{manifest.csv,survival_reference.csv,run_fold0_30ep}` |
| 解释器 | `/data1/venv_cu128/bin/python`（torch 2.8.0+cu128），GPU RTX 5090 sm_120 |
| 环境变量 | `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| 范围 | **只读 BLCA fold0 开发验证折（303 train / 77 val）；outer test 从未被读**（`load_stream_manifest(..., include_test=False)` 在任何输入 I/O 之前拒绝 test） |

代码放在**新目录 `/data1/legacy_miib_repro/`**（`f2e3978` 的独立只读拷贝 + 两个新脚本），
**没有改动** `/data1/MDeCUR-Surv-ldt`（HEAD）、`/data1/arms6-14-release/` 或任何正在被多癌队列使用的源码。
所有输出写入新目录，`/data1/decur_runs` 下的已有产物一个字节未动。

---

## 2. 结果

### 2.1 主表

| 运行 | 末轮 Harrell C | 末轮 NLL | ep2~35 C 区间 | ep2~35 C span | 曲线形态 |
|---|---|---|---|---|---|
| 归档 2026-11-30（arm 5，30 轮） | **0.702060** | 0.886196 | 0.70048 ~ 0.72187 | 0.02139 | **平台型** |
| **run A**（同种子 legacy 重训，35 轮） | **0.620444** | 0.884865 | 0.53170 ~ 0.62837 | 0.09667 | **震荡型** |
| **run B**（同种子 legacy 重训，独立进程，35 轮） | **0.602219** | 0.878758 | 0.58082 ~ 0.62044 | 0.03962 | **震荡型** |
| 归档第 6 臂（35 轮，同权重换预算） | 0.699683 | 0.871878 | — | — | 平台型 |

差值：

- run A − 归档(ep30) = **−0.081616**（NLL −0.001331）
- run B − 归档(ep30) = **−0.099842**（NLL −0.007438）
- **run B − run A = −0.018226**（同种子、同代码、同数据、同计划，仅换进程）

### 2.2 逐轮对照（前 30 轮与归档重叠）

| epoch | 归档 C | run A C | run B C |
|---|---|---|---|
| 1 | 0.603803 | 0.425515 | 0.424973 |
| 2 | 0.706022 | 0.531696 | 0.580824 |
| 5 | 0.716323 | 0.571315 | 0.597465 |
| 11 | 0.721870 | 0.615689 | 0.610935 |
| 20 | 0.705230 | 0.593502 | 0.593502 |
| 30 | 0.702060 | 0.610935 | 0.610143 |

A/B 两跑在第 20 轮就撞到同一个值 0.593502 —— 说明这不是"两跑各自的噪声"，而是**同一个 0.60 附近的吸引子**，
归档那次的 0.70 轨迹整体抬高了约 0.08~0.10。

### 2.3 SSL 阶段就已分叉（机制证据）

| epoch | 归档 SSL loss | run A | run B | A−B |
|---|---|---|---|---|
| 1 | −1.0222974429696292 | −1.0229982703419056 | −1.022761676271083 | 2.37e-04 |
| 2 | −1.079655629093364 | −1.0844878827111195 | −1.0849828073533916 | −4.95e-04 |
| 5 | −1.297200877787703 | −1.3898785134493294 | −1.2213141473673157 | **0.16856** |
| 10 | −1.637843132019043 | −1.6382673756550934 | −1.6194010265802934 | 0.01887 |
| 30 | −1.6897546881336276 | −1.6911008762100996 | −1.6886694229255288 | 0.00243 |

SSL loss 在 ep1 就已逐位不同（差 2.4e-04）；到 ep5 差 0.169。
**权重摘要三个互不相同**：归档 `2058d552…`、A `f9bbf131…`、B `012d5bd8…`。

### 2.4 归因：我的 legacy 前向路径与归档**逐位一致**

为了排除"是我的重实现写错了"，我把**归档权重**（它本来就是 `nn.MultiheadAttention` 训出来的）
载回我这套 legacy 代码重新编码 CLS 并重放归档探针：

| | C-index | validation NLL |
|---|---|---|
| 重放值 | 0.7020602218700476 | 0.8861962556838989 |
| 归档值 | 0.7020602218700476 | 0.8861962556838989 |
| 差 | **0.0** | **0.0** |

**逐位相同。** 同时核对了归档的契约字段，全部 MATCH：
`train_fit_patients=295`、`donor_patients=8`、`train_fit_ids_sha256`、
`donor_ids_sha256`、`training_sampling_sha256` 全部一致；
`training_schedule_sha256` 在**前 30 轮**上与归档 `e6c08673…` **逐位一致**
（我多算了 5 轮，所以整体哈希自然不同）。

⇒ 结论：**队列、RNA 变换、patch 抽样行、分箱、指标口径、legacy 前向全部与归档同源**；
A/B 与归档的全部差异**只可能来自注意力反向的非确定性**。

### 2.5 非确定性告警（运行时确实出现）

```
UserWarning: Flash Attention defaults to a non-deterministic algorithm.
To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False).
(Triggered internally at .../aten/native/transformers/cuda/attention_backward.cu:110.)
```

`warn_only=True` 的语义就是"允许使用非确定性内核，只警告"。

---

## 3. 对三条判定标准的逐条回答

| 判定标准 | 结果 |
|---|---|
| legacy 重训得到末轮 ≈ 0.702060，且曲线平台型 | ❌ **不成立**。两次重训末轮 0.6204 / 0.6022，都不是 0.702060。 |
| 得到 0.65 附近的**震荡型**曲线 | ⚠️ **部分成立但偏低**：曲线确是震荡型，但中心在 **0.60 一带**（A: 0.5317~0.6284，B: 0.5808~0.6204），不是 0.65。 |
| **同种子重跑两次给出不同分数** | ✅ **完全成立**：0.620444 vs 0.602219，差 0.0182；SSL ep1 就分叉；权重摘要三个互不相同。 |

**综合判定：0.702060 / 0.699683 是 legacy 口径下一次特定随机轨迹的产物，不是可复现的量。**
且比"震荡型"更强：即使重跑同一 legacy 口径，也**回不到** 0.70。

---

## 4. 与已有量级参考的一致性

| 来源 | 口径 | 末轮 C |
|---|---|---|
| 归档 2026-11-30 | legacy（Flash） | 0.702060 |
| `MIIB_ATTENTION_NONDETERMINISM_20261201.md` 复现 ×2 | legacy（Flash） | 0.589540 / 0.583201 |
| 本次 run A / run B | legacy（Flash） | 0.620444 / 0.602219 |
| `MIIB_ARM5_RETRAIN_ACCEPTANCE_20261202.md` 五次跨度 | legacy（Flash） | 0.572900 ~ 0.702060 |
| explicit FP32 严格：seed3 / seed17 / seed29 | 严格确定性 | 0.659271 / 0.593502 / 0.572900 |

legacy 口径的实测跨度现在是 **0.5729 ~ 0.7021（0.129）**，归档的 0.702060 **落在跨度上沿**，
而我这次两次重训落在 **0.60 一带**。所有 legacy 数字（含 0.702060 与第 6 臂 0.699683）
**不能混排成一张排名表**。

---

## 5. 外推限制（必须随数字一起引用）

1. **只覆盖 BLCA fold0 的开发验证折（77 名 val 患者）。** 不能外推到 fold1~4。
2. **只覆盖 BLCA。** 不能外推到 HNSC 等其它癌种；RNA 矩阵、patch 特征、生存分布都不同。
3. **不覆盖 outer test。** outer test 从未被读取；本报告的任何数字都不是独立测试结果。
4. **结论是关于"这个口径下的可复现性"，不是关于 MIIB 方法优劣。** 本实验没有比较任何方法，
   只检验同一段代码在同机同数据下能否重现自己的分数。
5. 归档的五臂排名（arm5 0.702060 vs arm2 0.671157，差 0.031）**小于实测的运行间波动 0.129**，
   因此该排名**不构成有效证据**（这一点在 `MIIB_ATTENTION_NONDETERMINISM_20261201.md` 已提出，
   本次用两个新的独立同种子运行再次确认）。
6. 第 6 臂 0.699683 是**同一份归档权重**换 35 轮预算的读出，不是独立重训；
   它继承归档权重的全部不可复现性。

---

## 6. 产物

| 路径 | 内容 |
|---|---|
| `/data1/legacy_miib_repro/legacy_miib_repro.py` | legacy 口径两阶段复刻驱动（SSL 30 + 冻结探针 35） |
| `/data1/legacy_miib_repro/legacy_miib_replay.py` | 归档权重重放（逐位一致性核对） |
| `/data1/decur_runs/LEGACY_MIIB_REPRO_RUN_A_20261203/` | run A：`summary.json`、`validation_curve.csv`、`checkpoint_last.pt`、`val_predictions_last.csv` |
| `/data1/decur_runs/LEGACY_MIIB_REPRO_RUN_B_20261203/` | run B（同上） |
| `/data1/decur_runs/LEGACY_MIIB_REPLAY_20261203/` | 重放结果 `replay.json` |
| `/data1/decur_runs/LEGACY_MIIB_REPRO_RUN_A_20261203.log` / `..._B_....log` | 完整运行日志（含 Flash Attention 告警原文） |

未改动任何仓库源码；`/data1/MDeCUR-Surv-ldt` 的工作区状态与本次实验前一致。
