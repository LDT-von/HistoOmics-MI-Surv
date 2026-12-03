# 14 臂里"既高分又可复现、且可逐折独立训练"的臂（2026-12-03 实测）

## 一句话结论

**没有一个 14 臂里的数字同时满足"高分"和"可复现"。**

- **5/6 臂（0.702060 / 0.699683）：高分但不可复现** —— legacy Flash Attention 口径，已实测同种子重跑两次给出 0.620444 / 0.602219（`LEGACY_MIIB_REPRO_20261203.md`）。
- **1/2 臂（0.577655 / 0.671157）：可复现（逐位一致）但不是高分** —— 且它们是 14 臂里唯一**不依赖 MIIB 编码器、可以逐折从头独立训练**的臂。
- **3/4 臂（0.583994 / 0.647385）：可复现但依赖 fold0 的 stage0**，跨折会带泄漏。
- **7–14 臂：全部消费 fold0 归档的 MIIB 编码器**，跨折泄漏 **100%**（实测）。

**⇒ 五折要能站住的，是"把 MIIB 编码器逐折重训 + strict 口径"的第 6 臂**：
它是唯一同时满足"逐折可训 + 可复现 + 机制干净"的臂。当前队列正在跑的正是它（BLCA 五折已完）。

---

## 1. 跨折泄漏：实测 100%，不是"部分"

用 `MULTICANCER_5FOLD_INPUTS/blca_fold{0..4}/manifest.csv` 实测：

| 折 | fold0-train ∩ 该折-val |
|---|---|
| fold1 | **75 / 75 = 100%** |
| fold2 | **76 / 76 = 100%** |
| fold3 | **76 / 76 = 100%** |
| fold4 | **76 / 76 = 100%** |

fold0 的 303 名训练患者里，**每一折的验证患者 100% 都在 fold0 的训练集内**。
把 fold0 归档的 MIIB 权重带到其它折，**该折全部验证患者都参与过这份编码器的自监督预训练**
（用户判断正确，而且比"部分"更严重）。

同一癌种五折的 val 集互不相交（fold0-val ∩ fold1-val = 0），每折 train ∩ val = 0，
所以**跨折泄漏的唯一载体就是被复用的 MIIB 编码器权重**（以及 stage-0 R/U 权重）。

---

## 2. 逐臂依赖与可复现性表

| 臂 | 模型 | 依赖 MIIB 编码器 | 依赖 stage0 | 注意力 | 跨运行可复现 | 末轮 C |
|---|---|---|---|---|---|---|
| 1 | `routed_ru_nll` | ❌ 否 | ❌ **否** | `TokenTransformer` | ✅ **逐位一致** | 0.577655 |
| 2 | `routed_ru_aux` | ❌ 否 | ❌ **否** | `TokenTransformer` | ✅ **逐位一致** | 0.671157 |
| 3 | `routed_s_nll` | ❌ 否 | ✅ 是 | `TokenTransformer` | ✅ 同 stage0 下逐位一致 | 0.583994 |
| 4 | `routed_s_miib` | ❌ 否（只是损失项） | ✅ 是 | `TokenTransformer` | ✅ 同 stage0 下逐位一致 | 0.647385 |
| **5** | `miib_full_query` | ✅ **是（自训）** | ❌ 否 | **legacy Flash** | ❌ **不可复现** | **0.702060** |
| **6** | `miib_fusion_cls` | ✅ **是（复用归档）** | ❌ 否 | legacy Flash | ❌ **不可复现** | **0.699683** |
| 7 | `miib_synergy_cls` | ✅ 是（复用归档） | ❌ 否 | legacy Flash | ❌ 不可复现 | 0.582409 |
| 8 | `miib_fusion_plus_synergy_cls` | ✅ 是（复用归档） | ❌ 否 | legacy Flash | ❌ 不可复现 | 0.593502 |
| 9 | `routed_ru_plus_miib_synergy_cls` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.632330 |
| 10 | `routed_ru_aux_miib_interaction` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.664025 |
| 11 | `routed_ru_aux_miib_trainable_s` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.672742 |
| 12 | `..._cut_aux` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.668780 |
| 13 | `..._no_miib_loss` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.668780 |
| 14 | `..._additive` | ✅ 是（复用归档） | ✅ 是 | legacy Flash | ❌ 不可复现 | 0.673534 |

**注意第 3/4 臂的"依赖 MIIB"是误读**：`routed_s_miib` 里的 "MIIB" 只是一个**损失项**
（`routed_head_objective` 的 align/hsic/entropy 权重），**不是 MIIB 编码器**。
臂 3/4 用的是 `RoutedSynergy`（`TokenTransformer`），与 `dense_routed_baseline` 同族。

---

## 3. 可复现性的实测证据

### 3.1 臂 1/2：跨三次独立运行逐位一致

三次运行的 plan、stage0 **都不同**，但臂 1/2 的权重与逐患者预测**逐位一致**：

| 臂 | 运行 1 | 运行 2 | 运行 3 | 唯一摘要数 |
|---|---|---|---|---|
| `routed_ru_nll` | `775a2c65…` | `775a2c65…` | `775a2c65…` | **1** |
| `routed_ru_aux` | `65de650f…` | `65de650f…` | (缺) | **1** |
| `routed_s_nll` | `4bb4852a…` | `ef6c31c1…` | `9ae97d4f…` | **3** |
| `routed_s_miib` | `1ef3d61f…` | `95d9c126…` | `b6d0be58…` | **3** |

机制解释（源码核实）：
- 臂 1/2 走 `fit_baseline(...)`，**从随机初始化直接训 baseline**，**不消费 stage0**
  （`comparison_routed.py:301-307`），所以 stage0 变不影响它们；
- 臂 3/4 走 `baseline.load_state_dict(shared['model_state'])`（`comparison_routed.py:268`），
  **消费 stage0**，三次的 stage0 摘要本来就不同（`491c95ce…` / `f8fc12fc…` / `36fd21d5…`），
  所以权重不同是**输入不同**造成的，不是非确定性。

⇒ 臂 3/4 的三次末轮 C 反而**相同**（0.583994 三次一致，NLL 只差 1e-6）：
stage0 虽有微小差异，但学生头的输出几乎不受影响。

### 3.2 注意力机制实测：为什么 1–4 臂可复现、5/6 臂不可

`TokenTransformer`（`nn.TransformerEncoderLayer`，nhead=2）派发到 **Memory-Efficient** 注意力，
不是 Flash。跨进程探针（`/data1/legacy_miib_repro/probe_token_transformer_determinism.py`）：

| 配置 | 4 次重复（shape 20×17×16 等 4 种） | 跨 3 个独立进程 |
|---|---|---|
| `warn_only=True` | 全部逐位一致 | **3 个进程摘要完全相同** |
| `warn_only=False` | 全部逐位一致 | — |

即 **`TokenTransformer` 在宽松模式下也是逐位确定的**（其 backward 走定序归约）。
非确定性只发生在 **MIIB 的 `nn.MultiheadAttention` + Flash Attention** 那条路上。

### 3.3 MIIB 侧：strict 口径逐位可复现，legacy 口径不可

- strict（`warn_only=False` + 显式 FP32 CLS-row 注意力）：
  `ARM5_RETRAIN_20261202/seed3_run1` 与 `seed3_run2` 的编码器摘要**逐位相同**
  （`6c9789924c71e4586bd8d3b5`），探针摘要也相同（`6d27b2fc976e82098083dde5`），
  末轮 C 都是 `0.659270998415214`。
- legacy（`warn_only=True` + `nn.MultiheadAttention`）：本次两次独立进程
  SSL ep1 就分叉，末轮 0.620444 / 0.602219，**权重摘要三个互不相同**。

---

## 4. 那"既高分又可复现"的臂到底选哪个？

### 选项 A：臂 2 `routed_ru_aux`（0.671157）
- ✅ 逐位可复现（跨三次运行验证）
- ✅ **不依赖任何 MIIB 编码器** ⇒ **每折可以用自己的训练患者从头独立训**，跨折零泄漏
- ✅ 是 14 臂里可复现臂中分数最高的（0.671157 > 0.647385 > 0.583994 > 0.577655）
- ⚠️ 但它**比 5/6 臂低 0.03**，而且这个差距本身落在 legacy 的运行间波动 0.129 之内，
  所以**不能宣称它"更好"**，只能说它是**唯一一个分数可信、且能逐折独立训练**的臂。
- ⚠️ 臂 1/2 的 NLL 数值（2.506 / 1.937）明显高于其它臂，是它自身目标函数（8 个辅助项
  与 stage-0 加性残差结构）的量纲，不是训练失败。

### 选项 B：臂 6 的"逐折重训"版本（= 当前五折队列在跑的）
- ✅ 每折用本折训练患者从随机初始化训自己的 MIIB 编码器 ⇒ **跨折零泄漏**
- ✅ strict 口径 ⇒ **逐位可复现**（seed3_run1 == seed3_run2 已验证）
- ✅ 分数不低：BLCA 五折 mean **0.640476**，sd 0.031933，范围 0.612022~0.691201
- ⚠️ **五折均值 0.640 低于归档的 0.702/0.699** —— 这正是把 0.70 打回真实水平的修正，
  不是退化。归档的 0.70 是 legacy 口径的上沿抽样。
- ✅ 这才是"五折评估同一套训练流程"的正确形态：**流程相同，权重每折重训**。

### 推荐：**选项 B 做主结果，选项 A 做对照基线**
- 主结果用臂 6 逐折重训版（strict、零泄漏、可复现）。
- 对照用臂 2 `routed_ru_aux`（可复现、零泄漏、且与臂 6 的差异只来自"有无 MIIB 编码器"）。
- 臂 5/6 的 0.702060 / 0.699683 **只作为历史归档记录**，不进入排名。
- 臂 7–14 **本轮不参与五折**（全部复用 fold0 权重，跨折泄漏 100%）；
  若要保留，必须改成"每折重训 MIIB 编码器 + strict 口径"，否则数字无意义。

---

## 5. 跨折泄漏之外的两个附带风险（顺带核实）

1. **RNA 矩阵的输入侧转导泄漏**：上游对整张队列矩阵做了 z-score，验证折参与了输入统计。
   所有臂共享，**不影响同一癌种内的排名**（`RNA_MATRIX_PROVENANCE_AUDIT_20261117.md`）。
2. **BLCA fold0 归档的 stage0 R/U 权重**若带到其它折，同样是 100% 泄漏载体
   （stage0 也在 fold0 的训练患者上训出来）。臂 3/4 因此必须逐折重训 stage0。

---

## 6. 本次核实用到的证据（只读）

| 证据 | 来源 |
|---|---|
| 跨折重叠 100% | `MULTICANCER_5FOLD_INPUTS/blca_fold{0..4}/manifest.csv` 实测 |
| 臂 1/2 跨三次运行逐位一致 | `ROUTED_{MATCHED_FOUR_ARM,FIVE_ARM_CURVES,MATCHED}_FOLD0_20261130_*/` 的 `val_predictions_last.csv` 与 `checkpoint_last.pt` 摘要 |
| 臂 3/4 消费 stage0 | `comparison_routed.py:258-268, 300-320` 源码核实 |
| `TokenTransformer` 跨进程逐位确定 | `/data1/legacy_miib_repro/probe_token_transformer_determinism.py`，3 进程 × 4 形状 × 4 重复 |
| MIIB legacy 不可复现 | `LEGACY_MIIB_REPRO_20261203.md`（本次，同种子两次 0.620444 / 0.602219） |
| MIIB strict 逐位可复现 | `ARM5_RETRAIN_20261202/seed3_run1` vs `seed3_run2` 摘要与末轮 C |
| 五折当前成绩 | `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold{0..4}/miib_full_query/report.json`（`stage0_sha256=None`，每折 ssl 30 + 探针 35） |

**未修改任何仓库源码**；本次新增脚本在 `/data1/legacy_miib_repro/`，
新输出在 `/data1/decur_runs/TT_PROBE_20261203_warn_p{1,2,3}.json`。
